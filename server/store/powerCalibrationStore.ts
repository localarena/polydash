import crypto from "node:crypto";
import fs from "node:fs";
import fsp from "node:fs/promises";
import path from "node:path";
import {
  getNodeStaleThresholdMs,
  NODE_STALE_MS,
  type NodeConfig,
  type NodeSnapshot,
  type PowerCalibrationDiskState,
  type PowerMeterCalibrationSnapshot,
  type PowerMeterCalibrationState,
  type PowerMeterConfig,
  type PowerMeterSnapshot,
} from "../../shared/types.ts";
import {
  addPairedSample,
  buildCalibrationHardwareDescriptor,
  buildPowerMeterCalibrationSnapshot,
  buildSensorBasisSignature,
  CALIBRATION_MAX_METERS,
  CALIBRATION_MIN_MACTOP_PROGRESS_MS,
  createEmptyCalibrationState,
  getEffectiveSensorObservedAt,
  getMaxCalibrationSkewMs,
  getNodeSensorPowerReading,
  isCalibrationModelExpired,
  sanitizePersistedCalibrationState,
} from "../../shared/powerCalibration.ts";
import { isUsablePowerMeterReading } from "../../shared/powerMeterHealth.ts";
import { DEFAULT_HTTP_ENDPOINT_API_PORT } from "../collectors/httpInferenceCollector.ts";
import {
  DEFAULT_LUCEBOX_API_PORT,
  DEFAULT_LUCEBOX_WEBUI_PORT,
} from "../collectors/luceboxCollector.ts";
import { getConfigDir } from "../config.ts";

const SCHEMA_VERSION = 1 as const;

function ensurePrivateDirSync(dir: string): void {
  const created = fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
  if (created) {
    let cur = dir;
    while (cur && cur.length >= created.length) {
      try {
        fs.chmodSync(cur, 0o700);
      } catch {
        // Ignore chmod failures on filesystems without POSIX modes
      }
      if (cur === created) break;
      const parent = path.dirname(cur);
      if (parent === cur) break;
      cur = parent;
    }
  }
}

async function ensurePrivateDirAsync(dir: string): Promise<void> {
  const created = await fsp.mkdir(dir, { recursive: true, mode: 0o700 });
  if (created) {
    let cur = dir;
    while (cur && cur.length >= created.length) {
      await fsp.chmod(cur, 0o700).catch(() => undefined);
      if (cur === created) break;
      const parent = path.dirname(cur);
      if (parent === cur) break;
      cur = parent;
    }
  }
}

function sha256Hex(input: string): string {
  return crypto.createHash("sha256").update(input, "utf8").digest("hex");
}

/**
 * Computes a private opaque SHA-256 hardware fingerprint over covered nodes'
 * canonical GPU/chip/core descriptor (`buildCalibrationHardwareDescriptor`).
 * Returns `null` when any covered node lacks verified hardware identity evidence.
 * NEVER persists raw GPU/chip strings or emits this hash on the wire.
 */
export function computeHardwareHash(
  nodes: ReadonlyArray<
    Pick<NodeSnapshot, "id" | "platform" | "gpu" | "cpu" | "staticInfo">
  >,
): string | null {
  const descriptor = buildCalibrationHardwareDescriptor(nodes);
  if (!descriptor) return null;
  return sha256Hex(descriptor);
}

/**
 * Computes a private opaque SHA-256 config identity binding hash covering:
 * - Meter target fields (type, host, port, scheme, path, jsonPath, wattsScale, channel, entityId, SHA-256 of secret)
 * - Sorted covered member collector target identities (nodeId, platform, connection, host, ssh/api/webUi ports, isLocal)
 *
 * Strictly ignores display names, notes, enabled flags, and order-only `nodeIds` permutations.
 * Kept separate from `hardwareHash` so offline config changes invalidate deterministically on boot.
 * NEVER emitted on wire `PowerMeterSnapshot`.
 */
export function computeMeterBindingHash(
  meter: PowerMeterConfig,
  coveredNodeConfigs: readonly NodeConfig[],
): string {
  const sortedMembers = [...coveredNodeConfigs].sort((a, b) =>
    a.id.localeCompare(b.id),
  );

  const payload = {
    v: 1,
    meter: {
      type: meter.type,
      host: meter.host,
      port: meter.port ?? null,
      scheme: meter.scheme ?? "http",
      path: meter.path ?? "",
      jsonPath: meter.jsonPath ?? "",
      wattsScale: meter.wattsScale ?? null,
      channel: meter.channel ?? null,
      entityId: meter.entityId ?? "",
      secretHash:
        typeof meter.secret === "string" && meter.secret.length > 0
          ? sha256Hex(meter.secret)
          : "",
    },
    members: sortedMembers.map((n) => ({
      id: n.id,
      platform: n.platform,
      connection: n.connection ?? "ssh",
      host: n.host,
      sshUser: n.sshUser ?? "",
      sshPort: n.sshPort ?? null,
      apiPort:
        n.apiPort ??
        (n.platform === "http-endpoint"
          ? DEFAULT_HTTP_ENDPOINT_API_PORT
          : DEFAULT_LUCEBOX_API_PORT),
      webUiPort:
        n.webUiPort ??
        (n.platform === "http-endpoint" ? null : DEFAULT_LUCEBOX_WEBUI_PORT),
      apiKeyHash:
        typeof n.apiKey === "string" && n.apiKey.length > 0
          ? sha256Hex(n.apiKey)
          : "",
      isLocal: Boolean(n.isLocal),
    })),
  };
  return sha256Hex(JSON.stringify(payload));
}

interface MeterWatermark {
  pollSeq: number;
  observedAt: number;
}

interface MemberWatermark {
  sampleSeq: number | null;
  effectiveObservedAt: number;
}

export interface PowerCalibrationStoreOptions {
  filePath?: string;
  readOnly?: boolean;
  nowFn?: () => number;
}

export interface ObserveCalibrationPollInput {
  meterConfig: PowerMeterConfig;
  meterSnapshot: PowerMeterSnapshot;
  pollSeq: number;
  coveredNodeConfigs: readonly NodeConfig[];
  coveredNodeSnapshots: readonly NodeSnapshot[];
  nowMs?: number;
  pollIntervalMs: number;
}

export interface BuildCalibrationSnapshotInput {
  meterConfig: PowerMeterConfig;
  meterSnapshot: PowerMeterSnapshot;
  coveredNodeConfigs: readonly NodeConfig[];
  coveredNodeSnapshots: readonly NodeSnapshot[];
  nowMs?: number;
  pollIntervalMs: number;
}

/**
 * Durable per-meter linear wall-power calibration store (`config/power-calibration.json`).
 *
 * Key invariants:
 * - Persists ONLY safe sufficient statistics + opaque SHA-256 `bindingHash` + bounded
 *   recent sensor support ring (atomic `0600` writes / `0700` new dir / `0600` `.corrupt.*`
 *   backup, max 64 meters, 30-day max model age). Zero hosts, URLs, credentials, or raw errors.
 * - Learns strictly from fresh, usable, synchronized paired meter + ALL-member node sensor
 *   observations (deduped by monotonic `pollSeq` + per-member observation progression,
 *   accounting for cached `mactop` `metricsAgeMs` and sensor basis consistency).
 * - Never mutates measured wall watts, `FleetSummary.totalPowerW`, `EnergyStore`, or `ComparisonStore`.
 */
export class PowerCalibrationStore {
  private readonly filePath: string;
  private readonly readOnly: boolean;
  private readonly nowFn: () => number;

  private meters = new Map<string, PowerMeterCalibrationState>();

  // Strictly in-memory anti-repeat watermarks & hardware-drift confirmation (never persisted)
  private lastMeterAccepted = new Map<string, MeterWatermark>();
  private lastMemberAccepted = new Map<string, Map<string, MemberWatermark>>();
  private pendingHardwareDrift = new Map<
    string,
    { hash: string; count: number }
  >();

  private persistTimer: NodeJS.Timeout | null = null;
  private dirty = false;
  private saveVersion = 0;
  private savedVersion = 0;
  private writeQueue: Promise<void> = Promise.resolve();
  private saveSeq = 0;

  constructor(opts?: PowerCalibrationStoreOptions | string) {
    if (typeof opts === "string") {
      this.filePath = opts;
      this.readOnly = false;
      this.nowFn = () => Date.now();
    } else {
      this.filePath =
        opts?.filePath ?? path.join(getConfigDir(), "power-calibration.json");
      this.readOnly = opts?.readOnly ?? false;
      this.nowFn = opts?.nowFn ?? (() => Date.now());
    }

    if (!this.readOnly) {
      this.loadFromDisk();
      this.persistTimer = setInterval(() => {
        if (this.dirty) void this.save();
      }, 30_000);
      this.persistTimer.unref();
    }
  }

  private markDirty(): void {
    this.saveVersion += 1;
    this.dirty = true;
  }

  private loadFromDisk(): void {
    if (!fs.existsSync(this.filePath)) return;
    try {
      const rawText = fs.readFileSync(this.filePath, "utf8");
      const parsed = JSON.parse(rawText) as Partial<PowerCalibrationDiskState>;
      if (
        !parsed ||
        typeof parsed !== "object" ||
        parsed.version !== SCHEMA_VERSION ||
        !parsed.meters ||
        typeof parsed.meters !== "object" ||
        Array.isArray(parsed.meters)
      ) {
        this.backupCorruptFile();
        return;
      }

      const nowMs = this.nowFn();
      let loadedCount = 0;
      let droppedExpiredOrInvalid = false;

      for (const rawState of Object.values(parsed.meters)) {
        if (loadedCount >= CALIBRATION_MAX_METERS) {
          droppedExpiredOrInvalid = true;
          break;
        }
        const sanitized = sanitizePersistedCalibrationState(rawState, nowMs);
        if (!sanitized) {
          droppedExpiredOrInvalid = true;
          continue;
        }
        this.meters.set(sanitized.meterId, sanitized);
        loadedCount += 1;
      }

      if (droppedExpiredOrInvalid) {
        this.markDirty();
      }
    } catch {
      this.backupCorruptFile();
    }
  }

  private backupCorruptFile(): void {
    try {
      const dir = path.dirname(this.filePath);
      ensurePrivateDirSync(dir);
      const base = path.basename(this.filePath);
      const nonce = crypto.randomBytes(4).toString("hex");
      const backupPath = path.join(dir, `${base}.corrupt.${Date.now()}.${nonce}`);
      fs.renameSync(this.filePath, backupPath);
      try {
        fs.chmodSync(backupPath, 0o600);
      } catch {
        // Ignore chmod failures
      }
    } catch {
      // Ignore backup failures
    }
  }

  private pruneExpired(nowMs = this.nowFn(), markOnPrune = false): void {
    let pruned = false;
    for (const [id, state] of Array.from(this.meters.entries())) {
      if (isCalibrationModelExpired(state, nowMs)) {
        this.meters.delete(id);
        this.clearRuntimeWatermarks(id);
        pruned = true;
      }
    }
    if (pruned && markOnPrune) {
      this.markDirty();
    }
  }

  private clearRuntimeWatermarks(meterId: string): void {
    this.lastMeterAccepted.delete(meterId);
    this.lastMemberAccepted.delete(meterId);
    this.pendingHardwareDrift.delete(meterId);
  }

  /**
   * Reconciles persisted calibration bindings strictly against current configured meters & nodes
   * BEFORE serving any estimate (catches offline target/host/secret/apiKey/member edits across restarts).
   * Preserves valid models across display-name renames, order-only `nodeIds` reordering,
   * and stale boot snapshots (runtime hardware drift is evaluated solely on verified fresh polls).
   */
  reconcileWithConfig(
    allMeters: readonly PowerMeterConfig[],
    allNodes: readonly NodeConfig[],
    _liveNodeSnapshots?: ReadonlyMap<string, NodeSnapshot>,
    nowMs = this.nowFn(),
  ): void {
    this.pruneExpired(nowMs, true);
    const nodeCfgById = new Map<string, NodeConfig>();
    for (const n of allNodes) nodeCfgById.set(n.id, n);

    const meterIdsInConfig = new Set(allMeters.map((m) => m.id));
    for (const existingId of Array.from(this.meters.keys())) {
      if (!meterIdsInConfig.has(existingId)) {
        this.deleteMeter(existingId);
      }
    }

    for (const meter of allMeters) {
      const state = this.meters.get(meter.id);
      if (!state) continue;

      const uniqueIds = [...new Set(meter.nodeIds)].sort();
      const memberConfigs: NodeConfig[] = [];
      let allConfigsFound = uniqueIds.length > 0;
      for (const nid of uniqueIds) {
        const cfg = nodeCfgById.get(nid);
        if (!cfg) {
          allConfigsFound = false;
          break;
        }
        memberConfigs.push(cfg);
      }
      if (!allConfigsFound) {
        this.invalidateMeter(meter.id);
        continue;
      }

      // Check member node ID set equality and deterministic config bindingHash
      if (
        state.memberNodeIds.length !== uniqueIds.length ||
        state.memberNodeIds.some((id, idx) => id !== uniqueIds[idx])
      ) {
        this.invalidateMeter(meter.id);
        continue;
      }

      const expectedBindingHash = computeMeterBindingHash(meter, memberConfigs);
      if (
        state.bindingHash !== expectedBindingHash ||
        (state.sampleCount > 0 && state.hardwareHash === null)
      ) {
        this.invalidateMeter(meter.id);
      }
    }
  }

  /** Removes a deleted meter's calibration state permanently. */
  deleteMeter(meterId: string): void {
    const existed = this.meters.delete(meterId);
    this.clearRuntimeWatermarks(meterId);
    if (existed) this.markDirty();
  }

  /** Invalidates a retargeted/edited meter's calibration model cleanly. */
  invalidateMeter(meterId: string): void {
    const existed = this.meters.delete(meterId);
    this.clearRuntimeWatermarks(meterId);
    if (existed) this.markDirty();
  }

  /** Invalidates every meter whose covered member set includes `nodeId`. */
  invalidateMetersForNode(nodeId: string): void {
    for (const [id, state] of Array.from(this.meters.entries())) {
      if (state.memberNodeIds.includes(nodeId)) {
        this.meters.delete(id);
        this.clearRuntimeWatermarks(id);
        this.markDirty();
      }
    }
  }

  /** Clears a meter's in-memory poll/member watermarks without erasing its learned model. */
  clearMeterRuntimeWatermarks(meterId: string): void {
    this.clearRuntimeWatermarks(meterId);
  }

  /** Clears per-node runtime watermarks (e.g. after collector restart/reset without erasing valid model). */
  clearNodeRuntimeWatermarks(nodeId: string): void {
    for (const memMap of this.lastMemberAccepted.values()) {
      memMap.delete(nodeId);
    }
  }

  /**
   * Ingests a paired meter + ALL-covered-node sensor observation strictly from a completed
   * meter poll (`applyCompletedMeterPoll`).
   * Requires genuine new observations from BOTH the meter AND every covered member,
   * synchronized within `getMaxCalibrationSkewMs(pollIntervalMs)`.
   */
  observeMeterPoll(input: ObserveCalibrationPollInput): boolean {
    const {
      meterConfig,
      meterSnapshot,
      pollSeq,
      coveredNodeConfigs,
      coveredNodeSnapshots,
      pollIntervalMs,
    } = input;
    const nowMs = input.nowMs ?? this.nowFn();

    if (!Number.isSafeInteger(pollSeq) || pollSeq <= 0) return false;
    if (!isUsablePowerMeterReading(meterSnapshot)) return false;

    // Valid 0 W reading is usable (never triggers fallback), skip for regression training
    const wallWatts = meterSnapshot.watts as number;
    if (!Number.isFinite(wallWatts) || wallWatts <= 0) return false;

    const meterObs = meterSnapshot.observedAt;
    if (typeof meterObs !== "number" || !Number.isFinite(meterObs) || meterObs <= 0) {
      return false;
    }

    const maxMeterAgeMs = Math.max(15_000, pollIntervalMs * 4);
    if (nowMs - meterObs > maxMeterAgeMs || meterObs > nowMs + 5_000) {
      return false;
    }

    // Strict monotonic meter progression
    const prevMeter = this.lastMeterAccepted.get(meterConfig.id);
    if (
      prevMeter &&
      (pollSeq <= prevMeter.pollSeq || meterObs <= prevMeter.observedAt)
    ) {
      return false;
    }

    const uniqueIds = [...new Set(meterConfig.nodeIds)].sort();
    if (uniqueIds.length === 0) return false;

    const cfgById = new Map<string, NodeConfig>();
    for (const c of coveredNodeConfigs) cfgById.set(c.id, c);
    const snapById = new Map<string, NodeSnapshot>();
    for (const s of coveredNodeSnapshots) snapById.set(s.id, s);

    const staleThresholdMs = Math.max(
      NODE_STALE_MS,
      getNodeStaleThresholdMs(pollIntervalMs),
    );
    const maxSkewMs = getMaxCalibrationSkewMs(pollIntervalMs);
    const prevMemberMap = this.lastMemberAccepted.get(meterConfig.id);

    const memberConfigs: NodeConfig[] = [];
    const memberSnapshots: NodeSnapshot[] = [];
    const basisEntries: Array<{
      nodeId: string;
      basis: "system" | "package" | "gpu";
    }> = [];
    const nextMemberWatermarks = new Map<string, MemberWatermark>();
    let sensorSumW = 0;

    for (const nid of uniqueIds) {
      const cfg = cfgById.get(nid);
      const snap = snapById.get(nid);
      if (!cfg || !snap) return false;
      if (
        snap.status !== "online" ||
        snap.stale === true ||
        snap.initializing === true
      ) {
        return false;
      }

      const reading = getNodeSensorPowerReading(snap);
      if (!reading) return false;

      const effObs = getEffectiveSensorObservedAt(snap);
      if (effObs === null) return false;

      // Freshness & meter-to-sensor synchronization skew guards
      if (nowMs - effObs > staleThresholdMs || effObs > nowMs + 5_000) {
        return false;
      }
      if (Math.abs(meterObs - effObs) > maxSkewMs) {
        return false;
      }

      const curSeq =
        typeof snap.sampleSeq === "number" && snap.sampleSeq > 0
          ? snap.sampleSeq
          : null;
      const prevMem = prevMemberMap?.get(nid);
      if (prevMem) {
        // Strictly monotonic sampleSeq across all platforms (including mactop) when present
        if (
          curSeq !== null &&
          prevMem.sampleSeq !== null &&
          curSeq <= prevMem.sampleSeq
        ) {
          return false;
        }
        if (snap.metricsSource === "mactop") {
          // Require meaningful effective timestamp progression to defeat cached mactop repeats & metricsAgeMs jitter
          if (
            effObs <
            prevMem.effectiveObservedAt + CALIBRATION_MIN_MACTOP_PROGRESS_MS
          ) {
            return false;
          }
        } else {
          // Require strictly newer sensor observation
          if (effObs <= prevMem.effectiveObservedAt) {
            return false;
          }
        }
      }

      memberConfigs.push(cfg);
      memberSnapshots.push(snap);
      basisEntries.push({ nodeId: nid, basis: reading.basis });
      nextMemberWatermarks.set(nid, {
        sampleSeq: curSeq,
        effectiveObservedAt: effObs,
      });
      sensorSumW += reading.watts;
    }

    const hardwareHash = computeHardwareHash(memberSnapshots);
    if (!hardwareHash) {
      // Fail closed when any covered member lacks verified GPU/chip identity evidence
      return false;
    }

    const bindingHash = computeMeterBindingHash(meterConfig, memberConfigs);
    const sensorBasisSignature = buildSensorBasisSignature(basisEntries);

    let state = this.meters.get(meterConfig.id);
    if (state && state.bindingHash !== bindingHash) {
      // Runtime config binding change detected -> reset immediately
      state = createEmptyCalibrationState(
        meterConfig.id,
        bindingHash,
        uniqueIds,
        hardwareHash,
      );
      this.meters.set(meterConfig.id, state);
      this.clearRuntimeWatermarks(meterConfig.id);
      this.markDirty();
    } else if (
      state &&
      state.hardwareHash !== null &&
      state.hardwareHash !== hardwareHash
    ) {
      // Confirm hardware drift across 2 consecutive fresh paired observations with the same new hash
      // so a 1-tick transient GPU-count flicker never wipes a trained model, while genuine swaps reset cleanly.
      const prevDrift = this.pendingHardwareDrift.get(meterConfig.id);
      const nextCount =
        prevDrift && prevDrift.hash === hardwareHash ? prevDrift.count + 1 : 1;
      if (nextCount < 2) {
        this.pendingHardwareDrift.set(meterConfig.id, {
          hash: hardwareHash,
          count: nextCount,
        });
        this.lastMeterAccepted.set(meterConfig.id, {
          pollSeq,
          observedAt: meterObs,
        });
        this.lastMemberAccepted.set(meterConfig.id, nextMemberWatermarks);
        return false;
      }
      this.pendingHardwareDrift.delete(meterConfig.id);
      state = createEmptyCalibrationState(
        meterConfig.id,
        bindingHash,
        uniqueIds,
        hardwareHash,
      );
      this.meters.set(meterConfig.id, state);
      this.markDirty();
    } else if (!state) {
      if (this.meters.size >= CALIBRATION_MAX_METERS) {
        return false;
      }
      this.pendingHardwareDrift.delete(meterConfig.id);
      state = createEmptyCalibrationState(
        meterConfig.id,
        bindingHash,
        uniqueIds,
        hardwareHash,
      );
    } else {
      this.pendingHardwareDrift.delete(meterConfig.id);
    }

    const outcome = addPairedSample(state, {
      sensorSumW,
      wallWatts,
      sensorBasisSignature,
      observedAt: meterObs,
      hardwareHash,
    });

    if (outcome.accepted || outcome.state !== state) {
      this.meters.set(meterConfig.id, outcome.state);
      this.markDirty();
    }

    if (outcome.accepted || outcome.reason === "residual-outlier") {
      this.lastMeterAccepted.set(meterConfig.id, {
        pollSeq,
        observedAt: meterObs,
      });
      this.lastMemberAccepted.set(meterConfig.id, nextMemberWatermarks);
    }

    return outcome.accepted;
  }

  /**
   * Builds a compact read-only `PowerMeterCalibrationSnapshot` for wire snapshots.
   * NEVER learns or mutates measured wall watts; evaluates current full-member sensors
   * strictly when the meter is offline/unusable (and not initializing).
   */
  buildSnapshotForMeter(
    input: BuildCalibrationSnapshotInput,
  ): PowerMeterCalibrationSnapshot | null {
    const {
      meterConfig,
      meterSnapshot,
      coveredNodeConfigs,
      coveredNodeSnapshots,
      pollIntervalMs,
    } = input;
    const nowMs = input.nowMs ?? this.nowFn();

    const uniqueIds = [...new Set(meterConfig.nodeIds)].sort();
    if (uniqueIds.length === 0) return null;

    const cfgById = new Map<string, NodeConfig>();
    for (const c of coveredNodeConfigs) cfgById.set(c.id, c);
    const snapById = new Map<string, NodeSnapshot>();
    for (const s of coveredNodeSnapshots) snapById.set(s.id, s);

    const staleThresholdMs = Math.max(
      NODE_STALE_MS,
      getNodeStaleThresholdMs(pollIntervalMs),
    );

    const memberConfigs: NodeConfig[] = [];
    const memberSnapshots: NodeSnapshot[] = [];
    const basisEntries: Array<{
      nodeId: string;
      basis: "system" | "package" | "gpu";
    }> = [];
    let allMembersFreshOnline = true;
    let sensorSumW = 0;

    for (const nid of uniqueIds) {
      const cfg = cfgById.get(nid);
      const snap = snapById.get(nid);
      if (cfg) memberConfigs.push(cfg);
      if (
        !cfg ||
        !snap ||
        snap.status !== "online" ||
        snap.stale === true ||
        snap.initializing === true
      ) {
        allMembersFreshOnline = false;
        continue;
      }
      memberSnapshots.push(snap);

      const effObs = getEffectiveSensorObservedAt(snap);
      const reading = getNodeSensorPowerReading(snap);
      if (
        effObs === null ||
        nowMs - effObs > staleThresholdMs ||
        effObs > nowMs + 5_000 ||
        !reading
      ) {
        allMembersFreshOnline = false;
        continue;
      }
      basisEntries.push({ nodeId: nid, basis: reading.basis });
      sensorSumW += reading.watts;
    }

    // Strictly read-only evaluation (never mutates store state during snapshot assembly)
    let state = this.meters.get(meterConfig.id);
    if (state && memberConfigs.length === uniqueIds.length) {
      const expectedBindingHash = computeMeterBindingHash(
        meterConfig,
        memberConfigs,
      );
      if (state.bindingHash !== expectedBindingHash) {
        state = undefined;
      }
    }

    const effectiveState =
      state ??
      createEmptyCalibrationState(
        meterConfig.id,
        "0".repeat(64),
        uniqueIds,
        null,
      );

    const currentSensorSumW = allMembersFreshOnline ? sensorSumW : null;
    const currentSensorBasisSignature =
      allMembersFreshOnline && basisEntries.length === uniqueIds.length
        ? buildSensorBasisSignature(basisEntries)
        : null;

    let hardwareMatch = false;
    if (
      allMembersFreshOnline &&
      memberSnapshots.length === uniqueIds.length &&
      effectiveState.hardwareHash !== null
    ) {
      const currentHwHash = computeHardwareHash(memberSnapshots);
      hardwareMatch =
        currentHwHash !== null && currentHwHash === effectiveState.hardwareHash;
    }

    return buildPowerMeterCalibrationSnapshot(effectiveState, {
      meter: meterSnapshot,
      currentSensorSumW,
      currentSensorBasisSignature,
      allMembersFreshOnline,
      hardwareMatch,
      nowMs,
    });
  }

  /** Seeds a pre-trained state (used in readOnly synthetic demo mode). */
  seedMeterState(state: PowerMeterCalibrationState): void {
    this.meters.set(state.meterId, structuredClone(state));
  }

  /** Diagnostic/test helper for inspecting tracked meter count. */
  getMeterCount(): number {
    return this.meters.size;
  }

  /** Diagnostic/test helper for reading a meter's cloned persisted state. */
  getMeterState(meterId: string): PowerMeterCalibrationState | null {
    const s = this.meters.get(meterId);
    return s ? structuredClone(s) : null;
  }

  private buildSerializedPayload(): string {
    this.pruneExpired(this.nowFn(), false);
    const meters: Record<string, PowerMeterCalibrationState> = {};
    for (const id of Array.from(this.meters.keys()).sort()) {
      const state = this.meters.get(id);
      if (state && state.sampleCount > 0) {
        meters[id] = state;
      }
    }
    const payload: PowerCalibrationDiskState = {
      version: SCHEMA_VERSION,
      updatedAt: this.nowFn(),
      meters,
    };
    return JSON.stringify(payload);
  }

  save(): Promise<void> {
    if (this.readOnly) return Promise.resolve();
    const targetVersion = this.saveVersion;
    const serialized = this.buildSerializedPayload();
    const seq = ++this.saveSeq;
    const nonce = crypto.randomBytes(6).toString("hex");
    const tmp = `${this.filePath}.tmp.${process.pid}.${seq}.${nonce}`;

    this.writeQueue = this.writeQueue
      .catch(() => undefined)
      .then(async () => {
        let createdTmp = false;
        try {
          await ensurePrivateDirAsync(path.dirname(this.filePath));
          await fsp.writeFile(tmp, serialized, {
            encoding: "utf8",
            mode: 0o600,
            flag: "wx",
          });
          createdTmp = true;
          await fsp.chmod(tmp, 0o600).catch(() => undefined);
          await fsp.rename(tmp, this.filePath);
          createdTmp = false;
          if (targetVersion > this.savedVersion) {
            this.savedVersion = targetVersion;
          }
          if (this.savedVersion >= this.saveVersion) {
            this.dirty = false;
          }
        } catch (err) {
          this.dirty = true;
          if (createdTmp) {
            await fsp.unlink(tmp).catch(() => undefined);
          }
          console.error(
            "[powerCalibrationStore] Failed to save power-calibration.json:",
            err instanceof Error ? err.message : "write error",
          );
        }
      });

    return this.writeQueue;
  }

  isDirty(): boolean {
    return this.dirty;
  }

  async dispose(timeoutMs = 3000): Promise<boolean> {
    if (this.persistTimer) {
      clearInterval(this.persistTimer);
      this.persistTimer = null;
    }
    if (this.readOnly) return true;
    this.pruneExpired(this.nowFn(), true);
    const pending = this.dirty ? this.save() : this.writeQueue;
    let timer: NodeJS.Timeout | undefined;
    await Promise.race([
      pending.catch(() => undefined),
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, timeoutMs);
        timer.unref();
      }),
    ]);
    if (timer) clearTimeout(timer);
    return !this.dirty;
  }
}
