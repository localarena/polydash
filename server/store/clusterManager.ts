import path from "node:path";
import {
  getNodeStaleThresholdMs,
  MAX_PLAUSIBLE_DECODE_TPS,
  MAX_PLAUSIBLE_PREFILL_TPS,
  NODE_STALE_MS,
  type AchievementBadgeDefinition,
  type AchievementsReportResponse,
  type ActivityEvent,
  type AlertSeverity,
  type ClusterSnapshot,
  type DisposeResult,
  type EngineSnapshot,
  type FleetHistoryPoint,
  type FleetSummary,
  type HealthAlert,
  type HistoryPoint,
  type LivePricingState,
  type NodeConfig,
  type NodeModelInventory,
  type NodeSnapshot,
  type PowerMeterConfig,
  type PowerMeterSnapshot,
  type TokenSummary,
  type TokenTotalRow,
} from "../../shared/types.ts";
import {
  collectMeterSensitiveValues,
  PowerMeterHealthTracker,
  resolvePublicSnapshotMeterName,
  resolveSafeMeterLabel,
  sameNodeIdSet,
} from "../../shared/powerMeterHealth.ts";
import { getNodeSensorPowerReading } from "../../shared/powerCalibration.ts";
import { APP_VERSION } from "../../shared/version.ts";
import { ConfigValidationError, type ConfigStore } from "../config.ts";
import type { NodeCollector } from "../collectors/collectorInterface.ts";
import { DgxCollector } from "../collectors/dgxCollector.ts";
import { EngineProbe } from "../collectors/engineProbe.ts";
import {
  DEFAULT_HTTP_ENDPOINT_API_PORT,
  HttpInferenceCollector,
} from "../collectors/httpInferenceCollector.ts";
import {
  DEFAULT_LUCEBOX_API_PORT,
  DEFAULT_LUCEBOX_WEBUI_PORT,
  LuceboxCollector,
} from "../collectors/luceboxCollector.ts";
import { MacCollector } from "../collectors/macCollector.ts";
import {
  ModelCacheScanner,
  type ModelRefreshResult,
  type ModelScanExecFn,
} from "../collectors/modelCacheScanner.ts";
import {
  computeMeterOverhead,
  pollPowerMeter,
} from "../collectors/powerMeterCollector.ts";
import { AchievementStore } from "./achievementStore.ts";
import { ActivityStore } from "./activityStore.ts";
import { ComparisonStore } from "./comparisonStore.ts";
import { EnergyStore, type QueryEnergyReportOptions } from "./energyStore.ts";
import { HealthEvaluator } from "./healthEvaluator.ts";
import { HistoryStore } from "./historyStore.ts";
import { PowerCalibrationStore } from "./powerCalibrationStore.ts";
import { PricingStore, type PricingRefreshResult } from "./pricingStore.ts";
import { TokenStore } from "./tokenStore.ts";
import {
  buildClusterTopology,
  findCompatibleHeadEngine,
} from "./topologyBuilder.ts";
import {
  classifyMount,
  redactMountForDisplay,
} from "../../shared/storage.ts";

const GiB = 1024 ** 3;
const MB = 1024 * 1024;

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

function severityRank(sev: AlertSeverity): number {
  if (sev === "critical") return 3;
  if (sev === "warning") return 2;
  return 1;
}

interface NodeSchedulerEntry {
  nodeId: string;
  generation: number;
  config: NodeConfig;
  collector: NodeCollector;
  inFlight: boolean;
  timer: NodeJS.Timeout | null;
  wakeRequested: boolean;
  waiters: Array<() => void>;
}

interface TrackedAlertMeta {
  severity: AlertSeverity;
  title: string;
  category: HealthAlert["category"];
  nodeId: string;
  nodeName: string;
}

function detectAneEngines(node: NodeSnapshot): {
  capableEngine: string | null;
  activeEngine: string | null;
} {
  let capableEngine: string | null = null;
  let activeEngine: string | null = null;

  for (const eng of node.engines) {
    if (eng.status === "offline") continue;
    let label: string | null = null;
    if (eng.backend === "anemll-forge") {
      label = "anemll-forge";
    } else if (eng.backend === "omlx") {
      const anePrefill = eng.extra?.anePrefill;
      if (
        anePrefill === true ||
        (typeof anePrefill === "string" &&
          anePrefill.trim() !== "" &&
          anePrefill.trim().toLowerCase() !== "false" &&
          anePrefill.trim().toLowerCase() !== "off") ||
        (typeof anePrefill === "object" &&
          anePrefill !== null &&
          (anePrefill as Record<string, unknown>).enabled !== false)
      ) {
        label = "omlx (ane_prefill)";
      }
    } else if (eng.backend === "splash") {
      const aneState =
        typeof eng.extra?.aneFfnState === "string"
          ? eng.extra.aneFfnState.trim().toLowerCase()
          : "";
      if (
        aneState === "active" ||
        aneState === "enabled" ||
        aneState === "running"
      ) {
        label = "splash (ane_ffn)";
      }
    }
    if (!label) continue;

    if (!capableEngine) {
      capableEngine = label;
    }

    // Only attribute ANE activity to a capable engine when that engine itself is
    // actually active (never blame an idle engine for unrelated macOS/CoreML ANE power).
    const engActive =
      (eng.activeRequests ?? 0) > 0 ||
      (eng.slots.running ?? 0) > 0 ||
      (eng.slots.prefilling ?? 0) > 0 ||
      (eng.slots.decoding ?? 0) > 0 ||
      (eng.decodeTps ?? 0) > 0 ||
      (eng.prefillTps ?? 0) > 0 ||
      (eng.currentlyActiveModels?.length ?? 0) > 0;

    if (engActive) {
      activeEngine = label;
      break;
    }
  }

  return { capableEngine, activeEngine };
}

function getNodeObservedAt(node: NodeSnapshot): number | null {
  const observed = node.observedAt;
  if (typeof observed === "number" && Number.isFinite(observed) && observed > 0) {
    return observed;
  }
  const seen = node.lastSeenTs;
  if (typeof seen === "number" && Number.isFinite(seen) && seen > 0) {
    return seen;
  }
  return null;
}

export function isNodeInitializing(node: NodeSnapshot): boolean {
  if (node.initializing === true) return true;
  const observedAt = getNodeObservedAt(node);
  if (observedAt !== null) return false;
  if (
    node.status === "online" ||
    node.status === "degraded" ||
    node.status === "sleeping"
  ) {
    return false;
  }
  const err = (node.error ?? "").trim();
  return err.length === 0 || /^initializing\b/i.test(err);
}

export function isNodeStale(
  node: NodeSnapshot,
  nowMs: number = Date.now(),
  pollIntervalMs: number = 2500,
): boolean {
  if (isNodeInitializing(node)) return false;
  if (node.stale === true) return true;
  const observedAt = getNodeObservedAt(node);
  if (observedAt === null) return false;
  const thresholdMs = Math.max(
    NODE_STALE_MS,
    getNodeStaleThresholdMs(pollIntervalMs),
  );
  return nowMs - observedAt > thresholdMs;
}

export function isNodeFreshOnline(
  node: NodeSnapshot,
  nowMs: number = Date.now(),
  pollIntervalMs: number = 2500,
): boolean {
  return (
    node.status === "online" &&
    !isNodeInitializing(node) &&
    !isNodeStale(node, nowMs, pollIntervalMs)
  );
}

function isLoopbackTarget(addr: string): boolean {
  return (
    addr === "localhost" ||
    addr === "::1" ||
    addr === "127.0.0.1" ||
    addr.startsWith("127.")
  );
}

function nodeMatchesPeerIp(node: NodeSnapshot, peerIp: string): boolean {
  const target = peerIp.trim().toLowerCase();
  if (!target || isLoopbackTarget(target)) return false;
  if (node.host.trim().toLowerCase() === target) return true;
  if (node.staticInfo.hostname?.trim().toLowerCase() === target) return true;
  if (node.staticInfo.lanIp?.trim().toLowerCase() === target) return true;
  if (node.staticInfo.ringIp?.trim().toLowerCase() === target) return true;
  if (node.staticInfo.tailscaleIp?.trim().toLowerCase() === target) return true;
  for (const port of node.rdma) {
    if (port.ip?.trim().toLowerCase() === target) return true;
  }
  for (const nic of node.network) {
    if (nic.ip?.trim().toLowerCase() === target) return true;
  }
  return false;
}

function defaultNodeApiPort(platform: NodeConfig["platform"]): number {
  return platform === "http-endpoint"
    ? DEFAULT_HTTP_ENDPOINT_API_PORT
    : DEFAULT_LUCEBOX_API_PORT;
}

function defaultNodeWebUiPort(platform: NodeConfig["platform"]): number | null {
  return platform === "http-endpoint" ? null : DEFAULT_LUCEBOX_WEBUI_PORT;
}

function stripModelScanFields(config: NodeConfig): NodeConfig {
  const copy = structuredClone(config);
  delete copy.scanModelCaches;
  delete copy.modelDirs;
  return copy;
}

export function collectorIdentityChanged(
  prev: NodeConfig,
  next: NodeConfig,
): boolean {
  return (
    prev.platform !== next.platform ||
    prev.host !== next.host ||
    (prev.sshUser ?? "") !== (next.sshUser ?? "") ||
    (prev.sshPort ?? null) !== (next.sshPort ?? null) ||
    (prev.apiPort ?? defaultNodeApiPort(prev.platform)) !==
      (next.apiPort ?? defaultNodeApiPort(next.platform)) ||
    (prev.webUiPort ?? defaultNodeWebUiPort(prev.platform)) !==
      (next.webUiPort ?? defaultNodeWebUiPort(next.platform)) ||
    (prev.apiKey ?? "") !== (next.apiKey ?? "") ||
    prev.connection !== next.connection ||
    Boolean(prev.isLocal) !== Boolean(next.isLocal)
  );
}

const MIN_POWER_METER_POLL_INTERVAL_MS = 3000;

interface MeterSchedulerEntry {
  meterId: string;
  config: PowerMeterConfig;
  inFlight: boolean;
  timer: NodeJS.Timeout | null;
  wakeRequested: boolean;
  waiters: Array<() => void>;
  /** Strictly internal monotonic poll counter (0 = initializing, +=1 per completed poll; never exposed on wire). */
  pollSeq: number;
  lastSnapshot: PowerMeterSnapshot;
}

function computeMeterDisplayNames(meter: PowerMeterConfig): {
  publicName: string;
  safeLabel: string;
  safeName?: string;
} {
  const publicName = resolvePublicSnapshotMeterName(
    meter.name,
    meter.id,
    meter.secret,
  );
  const sensitiveValues = collectMeterSensitiveValues(meter);
  const safeLabel = resolveSafeMeterLabel(
    meter.name,
    meter.id,
    sensitiveValues,
  );
  return safeLabel !== publicName
    ? { publicName, safeLabel, safeName: safeLabel }
    : { publicName, safeLabel };
}

function makeInitialMeterSnapshot(meter: PowerMeterConfig): PowerMeterSnapshot {
  const { publicName, safeName } = computeMeterDisplayNames(meter);
  return {
    id: meter.id,
    name: publicName,
    ...(safeName !== undefined ? { safeName } : {}),
    type: meter.type,
    host: meter.host,
    nodeIds: meter.nodeIds.slice(),
    status: "offline",
    healthState: "initializing",
    scope: "wall-ac",
    watts: null,
    voltageV: null,
    currentA: null,
    sensorPowerW: null,
    overheadW: null,
    observedAt: null,
    pollLatencyMs: null,
    error: "Initializing...",
  };
}

function makeFailedMeterPollSnapshot(
  meter: PowerMeterConfig,
): PowerMeterSnapshot {
  const { publicName, safeName } = computeMeterDisplayNames(meter);
  return {
    id: meter.id,
    name: publicName,
    ...(safeName !== undefined ? { safeName } : {}),
    type: meter.type,
    host: meter.host,
    nodeIds: meter.nodeIds.slice(),
    status: "offline",
    scope: "wall-ac",
    watts: null,
    voltageV: null,
    currentA: null,
    sensorPowerW: null,
    overheadW: null,
    observedAt: null,
    pollLatencyMs: null,
    error: "Power meter poll failed",
  };
}

function meterTargetChanged(
  prev: PowerMeterConfig,
  next: PowerMeterConfig,
): boolean {
  return (
    prev.type !== next.type ||
    prev.host !== next.host ||
    (prev.port ?? null) !== (next.port ?? null) ||
    (prev.scheme ?? "http") !== (next.scheme ?? "http") ||
    (prev.path ?? "") !== (next.path ?? "") ||
    (prev.jsonPath ?? "") !== (next.jsonPath ?? "") ||
    (prev.wattsScale ?? null) !== (next.wattsScale ?? null) ||
    (prev.channel ?? null) !== (next.channel ?? null) ||
    (prev.entityId ?? "") !== (next.entityId ?? "") ||
    (prev.secret ?? "") !== (next.secret ?? "") ||
    !sameNodeIdSet(prev.nodeIds, next.nodeIds)
  );
}

export function getNodeSensorPowerW(node: NodeSnapshot): number | null {
  return getNodeSensorPowerReading(node)?.watts ?? null;
}

export interface ClusterManagerOptions {
  historyFilePath?: string;
  tokensFilePath?: string;
  activityFilePath?: string;
  pricingFilePath?: string;
  energyFilePath?: string;
  comparisonsFilePath?: string;
  calibrationFilePath?: string;
  achievementsFilePath?: string;
  pollPowerMeterFn?: (meter: PowerMeterConfig) => Promise<PowerMeterSnapshot>;
  modelScanExecFn?: ModelScanExecFn;
  modelScanIntervalMs?: number;
  modelRefreshCooldownMs?: number;
}

export class ClusterManager {
  private configStore: ConfigStore;
  private schedulers = new Map<string, NodeSchedulerEntry>();
  private meterSchedulers = new Map<string, MeterSchedulerEntry>();
  private pollMeterFn: (meter: PowerMeterConfig) => Promise<PowerMeterSnapshot>;
  private lastKnownConfigs = new Map<string, NodeConfig>();
  private lastKnownMeterConfigs = new Map<string, PowerMeterConfig>();
  private generationCounter = 0;

  private engineProbe = new EngineProbe();
  private historyStore: HistoryStore;
  private pricingStore: PricingStore;
  private tokenStore: TokenStore;
  private activityStore: ActivityStore;
  private energyStore: EnergyStore;
  private comparisonStore: ComparisonStore;
  private calibrationStore: PowerCalibrationStore;
  private achievementStore: AchievementStore;
  private modelCacheScanner: ModelCacheScanner;
  private healthEvaluator = new HealthEvaluator();
  private powerMeterHealth = new PowerMeterHealthTracker();

  private prevNodeStatus = new Map<string, NodeSnapshot["status"]>();
  private prevEngineKeys = new Map<string, Set<string>>();
  private prevAlerts = new Map<string, TrackedAlertMeta>();
  private lastRecordedObs = new Map<string, string | number>();
  private pendingFleetHistoryUpdate = false;

  private snapshotListeners = new Set<(snap: ClusterSnapshot) => void>();
  private broadcastTimer: NodeJS.Timeout | null = null;
  private running = false;
  private bootstrapped = false;
  private lastSnapshot: ClusterSnapshot | null = null;

  constructor(configStore: ConfigStore, options?: ClusterManagerOptions) {
    this.configStore = configStore;
    this.pollMeterFn =
      options?.pollPowerMeterFn ?? ((meter) => pollPowerMeter(meter));
    const configNodesFile = (configStore as unknown as { nodesFile?: unknown })
      .nodesFile;
    const baseDir =
      typeof configNodesFile === "string" && configNodesFile.length > 0
        ? path.dirname(configNodesFile)
        : undefined;
    const historyFilePath =
      options?.historyFilePath ??
      (baseDir ? path.join(baseDir, "history.json") : undefined);
    const tokensFilePath =
      options?.tokensFilePath ??
      (baseDir ? path.join(baseDir, "tokens.json") : undefined);
    const activityFilePath =
      options?.activityFilePath ??
      (baseDir ? path.join(baseDir, "activity.json") : undefined);
    const pricingFilePath =
      options?.pricingFilePath ??
      (baseDir ? path.join(baseDir, "pricing-cache.json") : undefined);
    const energyFilePath =
      options?.energyFilePath ??
      (baseDir ? path.join(baseDir, "energy.json") : undefined);
    const comparisonsFilePath =
      options?.comparisonsFilePath ??
      (baseDir ? path.join(baseDir, "comparisons.json") : undefined);
    const calibrationFilePath =
      options?.calibrationFilePath ??
      (baseDir ? path.join(baseDir, "power-calibration.json") : undefined);
    const achievementsFilePath =
      options?.achievementsFilePath ??
      (baseDir ? path.join(baseDir, "achievements.json") : undefined);

    this.historyStore = new HistoryStore(
      historyFilePath ? { filePath: historyFilePath } : undefined,
    );
    this.pricingStore = new PricingStore(
      pricingFilePath ? { filePath: pricingFilePath } : undefined,
    );
    this.tokenStore = new TokenStore({
      ...(tokensFilePath ? { filePath: tokensFilePath } : {}),
      getPricingOverrides: () => this.pricingStore.getRates(),
    });
    this.activityStore = new ActivityStore(
      activityFilePath ? { filePath: activityFilePath } : undefined,
    );
    this.comparisonStore = new ComparisonStore(
      comparisonsFilePath ? { filePath: comparisonsFilePath } : undefined,
    );
    this.calibrationStore = new PowerCalibrationStore(
      calibrationFilePath ? { filePath: calibrationFilePath } : undefined,
    );
    this.achievementStore = new AchievementStore(
      achievementsFilePath ? { filePath: achievementsFilePath } : undefined,
    );
    this.modelCacheScanner = new ModelCacheScanner({
      execFn: options?.modelScanExecFn,
      scanIntervalMs: options?.modelScanIntervalMs,
      refreshCooldownMs: options?.modelRefreshCooldownMs,
    });
    this.energyStore = new EnergyStore({
      ...(energyFilePath ? { filePath: energyFilePath } : {}),
      pollIntervalMs: configStore.getPollIntervalMs(),
      meterPollIntervalMs: Math.max(
        configStore.getPollIntervalMs(),
        MIN_POWER_METER_POLL_INTERVAL_MS,
      ),
      getPricingOverrides: () => this.pricingStore.getRates(),
      onAlignedInterval: (interval) => {
        this.comparisonStore.observeAlignedEnergyInterval(interval);
      },
    });
    this.seedFleetPeaksFromHistory();
    this.syncCollectors();
    this.achievementStore.bootstrapFromHistory({
      configuredNodes: this.configStore.getNodes(),
      tokenRows: this.tokenStore.getRows(),
      tokenSummary: this.tokenStore.getSummary(),
      pricingOverrides: this.pricingStore.getRates(),
      lifetimeEnergy: this.energyStore.getLifetimeMeasuredKwh(),
    });
    this.bootstrapped = true;
  }

  private seedFleetPeaksFromHistory(): void {
    const fleetHistory = this.historyStore.getFleetHistory();
    if (fleetHistory.length === 0) return;
    const activeNodeCount = Math.max(
      1,
      this.configStore.getNodes().length,
      this.historyStore.getTrackedNodeCount(),
    );
    for (const pt of fleetHistory) {
      if (pt.decodeTps > 0 || pt.prefillTps > 0) {
        this.tokenStore.recordFleetThroughput(
          pt.decodeTps > 0 ? pt.decodeTps : null,
          pt.prefillTps > 0 ? pt.prefillTps : null,
          activeNodeCount,
          pt.ts,
        );
      }
    }
  }

  onSnapshot(listener: (snap: ClusterSnapshot) => void): () => void {
    this.snapshotListeners.add(listener);
    return () => this.snapshotListeners.delete(listener);
  }

  onActivity(listener: (event: ActivityEvent) => void): () => void {
    return this.activityStore.onEvent(listener);
  }

  private createCollector(node: NodeConfig): NodeCollector {
    if (node.platform === "http-endpoint" && node.connection === "http") {
      return new HttpInferenceCollector(node, this.engineProbe);
    }
    if (node.platform === "lucebox" && node.connection === "http") {
      return new LuceboxCollector(node);
    }
    if (node.platform === "lucebox" && node.connection === "ssh") {
      return new DgxCollector(node, this.engineProbe);
    }
    if (
      node.platform === "lucebox" ||
      node.platform === "http-endpoint" ||
      node.connection === "http"
    ) {
      throw new ConfigValidationError(
        `Invalid platform/connection pair for node '${node.id}': platform '${node.platform}' cannot use connection '${node.connection}' (lucebox supports http or ssh, http-endpoint supports http only, and http requires lucebox or http-endpoint)`,
      );
    }
    if (node.platform === "apple-silicon") {
      return new MacCollector(node, this.engineProbe);
    }
    return new DgxCollector(node, this.engineProbe);
  }

  private disposeSchedulerEntry(
    entry: NodeSchedulerEntry,
    clearPersistentStores: boolean,
  ): void {
    if (entry.timer) {
      clearTimeout(entry.timer);
      entry.timer = null;
    }
    try {
      entry.collector.dispose();
    } catch (err) {
      console.error(
        `[clusterManager] Failed to dispose collector '${entry.nodeId}':`,
        err,
      );
    }
    // Resolve any pending pollAll waiters so they never hang on disposed nodes
    const waiters = entry.waiters.splice(0, entry.waiters.length);
    for (const resolve of waiters) resolve();

    this.prevNodeStatus.delete(entry.nodeId);
    this.prevEngineKeys.delete(entry.nodeId);
    this.lastRecordedObs.delete(entry.nodeId);
    this.healthEvaluator.removeNode(entry.nodeId);
    this.engineProbe.removeNode(entry.nodeId);
    this.energyStore.resetNodeBaseline(entry.nodeId);
    this.comparisonStore.resetNodeState(entry.nodeId);
    this.achievementStore.resetNodeState(entry.nodeId);

    for (const [alertId, meta] of Array.from(this.prevAlerts.entries())) {
      if (meta.nodeId === entry.nodeId) {
        this.prevAlerts.delete(alertId);
      }
    }

    if (clearPersistentStores) {
      this.historyStore.removeNode(entry.nodeId);
      this.tokenStore.removeNode(entry.nodeId);
      this.calibrationStore.invalidateMetersForNode(entry.nodeId);
    } else {
      this.calibrationStore.clearNodeRuntimeWatermarks(entry.nodeId);
    }
  }

  /**
   * Reconcile collectors with current ConfigStore.
   * - Removed/disabled nodes are disposed and cleaned up across all stores (M11).
   * - Nodes whose target identity changed (platform/host/sshUser/sshPort/connection/isLocal)
   *   are disposed & recreated cleanly so telemetry from different machines never mixes (H11).
   */
  syncCollectors(): void {
    const allConfigNodes = this.configStore.getNodes();
    const allConfigIds = new Set(allConfigNodes.map((n) => n.id));
    const desiredNodes = allConfigNodes.filter((n) => n.enabled);
    const desiredIds = new Set(desiredNodes.map((n) => n.id));

    // Handle completely deleted nodes (including nodes that were disabled before deletion):
    // archive their historical token rows into archivedTotals + clear live baselines.
    for (const prevId of Array.from(this.lastKnownConfigs.keys())) {
      if (!allConfigIds.has(prevId)) {
        this.lastKnownConfigs.delete(prevId);
        const existingSched = this.schedulers.get(prevId);
        if (existingSched) {
          this.schedulers.delete(prevId);
          this.disposeSchedulerEntry(existingSched, true);
        } else {
          this.historyStore.removeNode(prevId);
          this.tokenStore.removeNode(prevId);
          this.calibrationStore.invalidateMetersForNode(prevId);
        }
      }
    }

    // Handle disabled nodes (still configured, so keep historical stores intact)
    for (const [id, entry] of Array.from(this.schedulers.entries())) {
      if (!desiredIds.has(id)) {
        this.schedulers.delete(id);
        const completelyRemoved = !allConfigIds.has(id);
        this.disposeSchedulerEntry(entry, completelyRemoved);
      }
    }

    // Detect identity changes even on disabled nodes (invalidate baselines without erasing history)
    for (const node of allConfigNodes) {
      const prevCfg = this.lastKnownConfigs.get(node.id);
      if (prevCfg && collectorIdentityChanged(prevCfg, node)) {
        this.historyStore.removeNode(node.id);
        this.tokenStore.invalidateNodeBaselines(node.id);
        this.calibrationStore.invalidateMetersForNode(node.id);
      }
      this.lastKnownConfigs.set(node.id, structuredClone(node));
    }

    for (const node of desiredNodes) {
      const existing = this.schedulers.get(node.id);
      if (existing) {
        if (collectorIdentityChanged(existing.config, node)) {
          // Target machine or transport changed: dispose old collector & invalidate baselines
          // without erasing historical token totals.
          this.schedulers.delete(node.id);
          this.disposeSchedulerEntry(existing, false);
          this.historyStore.removeNode(node.id);
          this.tokenStore.invalidateNodeBaselines(node.id);
          const recreated = this.registerScheduler(node);
          if (this.running) {
            void this.runNodeLoop(recreated);
          }
        } else if (
          JSON.stringify(stripModelScanFields(existing.config)) !==
          JSON.stringify(stripModelScanFields(node))
        ) {
          existing.config = structuredClone(node);
          existing.collector.updateConfig(stripModelScanFields(node));
        } else {
          existing.config = structuredClone(node);
        }
      } else {
        const created = this.registerScheduler(node);
        if (this.running) {
          void this.runNodeLoop(created);
        }
      }
    }

    if (this.bootstrapped) {
      const newlyUnlocked = this.achievementStore.observeConfiguredNodeCount(
        allConfigNodes.length,
      );
      if (newlyUnlocked.length > 0) {
        this.emitAchievementUnlockActivity(newlyUnlocked);
      }
    }
    this.syncPowerMeters();
    this.modelCacheScanner.syncNodes(allConfigNodes);
    // Reads show the saved config at once; clients and fleet history keep the broadcast cadence
    if (this.lastSnapshot !== null) {
      this.safePublishSnapshot(false);
    }
  }

  private emitAchievementUnlockActivity(
    newlyUnlocked: readonly AchievementBadgeDefinition[],
  ): void {
    if (newlyUnlocked.length === 0) return;
    if (newlyUnlocked.length === 1) {
      const b = newlyUnlocked[0];
      this.activityStore.push({
        severity: "info",
        nodeId: null,
        nodeName: null,
        category: "system",
        message: `Badge unlocked: ${b.name}`,
        detail: `${b.tier.toUpperCase()} · +${b.xp} XP`,
      });
      return;
    }
    const preview = newlyUnlocked
      .slice(0, 3)
      .map((b) => b.name)
      .join(", ");
    const suffix =
      newlyUnlocked.length > 3 ? ` +${newlyUnlocked.length - 3} more` : "";
    const totalXp = newlyUnlocked.reduce((sum, b) => sum + b.xp, 0);
    this.activityStore.push({
      severity: "info",
      nodeId: null,
      nodeName: null,
      category: "system",
      message: `${newlyUnlocked.length} badges unlocked: ${preview}${suffix}`,
      detail: `+${totalXp} XP`,
    });
  }

  syncPowerMeters(): void {
    const allMeters = this.configStore.getPowerMeters();
    const allMeterIds = new Set(allMeters.map((m) => m.id));
    const desiredMeters = allMeters.filter((m) => m.enabled);
    const desiredIds = new Set(desiredMeters.map((m) => m.id));

    // Handle completely deleted meters (including meters that were disabled before deletion)
    for (const prevId of Array.from(this.lastKnownMeterConfigs.keys())) {
      if (!allMeterIds.has(prevId)) {
        this.lastKnownMeterConfigs.delete(prevId);
        this.calibrationStore.deleteMeter(prevId);
      }
    }

    // Detect target/secret/member changes even on disabled meters (invalidate calibration)
    for (const meter of allMeters) {
      const prevCfg = this.lastKnownMeterConfigs.get(meter.id);
      if (prevCfg && meterTargetChanged(prevCfg, meter)) {
        this.calibrationStore.invalidateMeter(meter.id);
      }
      this.lastKnownMeterConfigs.set(meter.id, structuredClone(meter));
    }

    for (const [id, entry] of Array.from(this.meterSchedulers.entries())) {
      if (!desiredIds.has(id)) {
        this.meterSchedulers.delete(id);
        this.powerMeterHealth.clearMeter(id);
        this.energyStore.resetMeterBaseline(id);
        if (allMeterIds.has(id)) {
          // Disabled (not deleted): preserve learned model, reset pollSeq watermarks
          this.calibrationStore.clearMeterRuntimeWatermarks(id);
        } else {
          this.calibrationStore.deleteMeter(id);
        }
        if (entry.timer) {
          clearTimeout(entry.timer);
          entry.timer = null;
        }
        const waiters = entry.waiters.splice(0, entry.waiters.length);
        for (const resolve of waiters) resolve();
      }
    }

    for (const meter of desiredMeters) {
      const existing = this.meterSchedulers.get(meter.id);
      if (existing) {
        if (meterTargetChanged(existing.config, meter)) {
          if (existing.timer) {
            clearTimeout(existing.timer);
            existing.timer = null;
          }
          const waiters = existing.waiters.splice(0, existing.waiters.length);
          for (const resolve of waiters) resolve();
          this.meterSchedulers.delete(meter.id);
          this.powerMeterHealth.clearMeter(meter.id);
          this.energyStore.resetMeterBaseline(meter.id);
          this.calibrationStore.invalidateMeter(meter.id);
          const recreated = this.registerMeterScheduler(meter);
          if (this.running) {
            void this.runMeterLoop(recreated);
          }
        } else if (JSON.stringify(existing.config) !== JSON.stringify(meter)) {
          existing.config = structuredClone(meter);
          const { publicName, safeName } = computeMeterDisplayNames(meter);
          const { safeName: _prevSafeName, ...restSnap } = existing.lastSnapshot;
          existing.lastSnapshot = {
            ...restSnap,
            name: publicName,
            ...(safeName !== undefined ? { safeName } : {}),
            nodeIds: meter.nodeIds.slice(),
          };
        }
      } else {
        const created = this.registerMeterScheduler(meter);
        if (this.running) {
          void this.runMeterLoop(created);
        }
      }
    }

    this.calibrationStore.reconcileWithConfig(
      allMeters,
      this.configStore.getNodes(),
    );
  }

  private registerMeterScheduler(meter: PowerMeterConfig): MeterSchedulerEntry {
    const entry: MeterSchedulerEntry = {
      meterId: meter.id,
      config: structuredClone(meter),
      inFlight: false,
      timer: null,
      wakeRequested: false,
      waiters: [],
      pollSeq: 0,
      lastSnapshot: makeInitialMeterSnapshot(meter),
    };
    this.meterSchedulers.set(meter.id, entry);
    return entry;
  }

  private applyCompletedMeterPoll(
    entry: MeterSchedulerEntry,
    rawSnap: PowerMeterSnapshot,
  ): void {
    // Discard completions from superseded, disabled, removed, or retargeted entries
    if (this.meterSchedulers.get(entry.meterId) !== entry) return;

    entry.pollSeq += 1;
    const { publicName, safeLabel, safeName } = computeMeterDisplayNames(
      entry.config,
    );
    const { safeName: _rawSafeName, ...restRaw } = rawSnap;
    const normalized: PowerMeterSnapshot = {
      ...restRaw,
      id: entry.config.id,
      name: publicName,
      ...(safeName !== undefined ? { safeName } : {}),
      nodeIds: entry.config.nodeIds.slice(),
    };
    const outcome = this.powerMeterHealth.observe(normalized, entry.pollSeq, {
      safeLabel,
    });
    entry.lastSnapshot = {
      ...normalized,
      healthState: outcome.healthState,
    };

    const freshNodes = Array.from(this.schedulers.values()).map((s) =>
      structuredClone(s.collector.getLastSnapshot()),
    );
    const topologyForMeter =
      freshNodes.length > 0
        ? buildClusterTopology(freshNodes)
        : this.lastSnapshot?.topology;
    const allCurrentNodes =
      freshNodes.length > 0 ? freshNodes : (this.lastSnapshot?.nodes ?? []);
    const coveredSet = new Set(entry.config.nodeIds);
    const coveredNodes = allCurrentNodes.filter((n) => coveredSet.has(n.id));
    const meterNowMs = Date.now();
    const meterPollIntervalMs = Math.max(
      this.configStore.getPollIntervalMs(),
      MIN_POWER_METER_POLL_INTERVAL_MS,
    );
    this.energyStore.observeMeterPoll(entry.lastSnapshot, entry.pollSeq, {
      nowMs: meterNowMs,
      pollIntervalMs: meterPollIntervalMs,
      coveredNodes,
      allNodes: allCurrentNodes,
      tpGroups: topologyForMeter?.tpGroups ?? [],
      safeMeterName: safeLabel,
    });
    this.calibrationStore.observeMeterPoll({
      meterConfig: entry.config,
      meterSnapshot: entry.lastSnapshot,
      pollSeq: entry.pollSeq,
      coveredNodeConfigs: this.configStore
        .getNodes()
        .filter((n) => coveredSet.has(n.id)),
      coveredNodeSnapshots: coveredNodes,
      nowMs: meterNowMs,
      pollIntervalMs: meterPollIntervalMs,
    });
    if (outcome.event) {
      this.activityStore.push({
        severity: outcome.event.severity,
        nodeId: outcome.event.nodeId,
        nodeName: outcome.event.nodeName,
        meterId: outcome.event.meterId,
        meterName: outcome.event.meterName,
        meterNodeIds: outcome.event.meterNodeIds,
        category: outcome.event.category,
        message: outcome.event.message,
        detail: outcome.event.detail,
      });
    }
  }

  private async runMeterLoop(entry: MeterSchedulerEntry): Promise<void> {
    if (!this.running) return;
    if (this.meterSchedulers.get(entry.meterId) !== entry) return;

    if (entry.inFlight) {
      entry.wakeRequested = true;
      return;
    }

    if (entry.timer) {
      clearTimeout(entry.timer);
      entry.timer = null;
    }

    entry.inFlight = true;
    entry.wakeRequested = false;

    try {
      const snap = await this.pollMeterFn(structuredClone(entry.config));
      if (this.meterSchedulers.get(entry.meterId) === entry) {
        this.applyCompletedMeterPoll(entry, snap);
        if (this.running) {
          this.safePublishSnapshot(false);
        }
      }
    } catch {
      // Never log raw target hosts/URLs, credentials, or raw error strings
      console.error(
        `[clusterManager] Power meter poll failed for '${entry.meterId}'`,
      );
      if (this.meterSchedulers.get(entry.meterId) === entry) {
        this.applyCompletedMeterPoll(
          entry,
          makeFailedMeterPollSnapshot(entry.config),
        );
        if (this.running) {
          this.safePublishSnapshot(false);
        }
      }
    } finally {
      entry.inFlight = false;

      const waiters = entry.waiters.splice(0, entry.waiters.length);
      for (const resolve of waiters) resolve();

      if (this.running && this.meterSchedulers.get(entry.meterId) === entry) {
        const delay = entry.wakeRequested
          ? 0
          : Math.max(
              this.configStore.getPollIntervalMs(),
              MIN_POWER_METER_POLL_INTERVAL_MS,
            );
        entry.wakeRequested = false;
        entry.timer = setTimeout(() => {
          entry.timer = null;
          void this.runMeterLoop(entry);
        }, delay);
      }
    }
  }

  triggerPowerMeterRefresh(meterId?: string): void {
    if (!this.running) return;
    const targets = meterId
      ? [this.meterSchedulers.get(meterId)].filter(
          (e): e is MeterSchedulerEntry => Boolean(e),
        )
      : Array.from(this.meterSchedulers.values());

    for (const entry of targets) {
      if (entry.inFlight) {
        entry.wakeRequested = true;
      } else {
        if (entry.timer) {
          clearTimeout(entry.timer);
          entry.timer = null;
        }
        void this.runMeterLoop(entry);
      }
    }
  }

  private registerScheduler(node: NodeConfig): NodeSchedulerEntry {
    const entry: NodeSchedulerEntry = {
      nodeId: node.id,
      generation: ++this.generationCounter,
      config: structuredClone(node),
      collector: this.createCollector(node),
      inFlight: false,
      timer: null,
      wakeRequested: false,
      waiters: [],
    };
    this.schedulers.set(node.id, entry);
    return entry;
  }

  /**
   * Single authoritative per-node scheduler loop (H1).
   * Guarantee: every enabled entry in `this.schedulers` while `this.running`
   * ALWAYS has either `inFlight === true` or a scheduled successor `timer`.
   */
  private async runNodeLoop(entry: NodeSchedulerEntry): Promise<void> {
    if (!this.running) return;
    if (this.schedulers.get(entry.nodeId) !== entry) return;

    if (entry.inFlight) {
      entry.wakeRequested = true;
      return;
    }

    if (entry.timer) {
      clearTimeout(entry.timer);
      entry.timer = null;
    }

    entry.inFlight = true;
    entry.wakeRequested = false;

    try {
      await entry.collector.poll();
      if (this.running && this.schedulers.get(entry.nodeId) === entry) {
        // Refresh assembled snapshot after each node completes so fast nodes appear immediately
        this.safePublishSnapshot(false);
      }
    } catch (err) {
      console.error(
        `[clusterManager] Uncaught poll error on node '${entry.nodeId}':`,
        err instanceof Error ? err.message : err,
      );
    } finally {
      entry.inFlight = false;

      // Notify any pollAll() callers awaiting this node's iteration
      const waiters = entry.waiters.splice(0, entry.waiters.length);
      for (const resolve of waiters) resolve();

      if (this.running && this.schedulers.get(entry.nodeId) === entry) {
        const delay = entry.wakeRequested
          ? 0
          : this.configStore.getPollIntervalMs();
        entry.wakeRequested = false;
        entry.timer = setTimeout(() => {
          entry.timer = null;
          void this.runNodeLoop(entry);
        }, delay);
      }
    }
  }

  /**
   * Signal one node (or all nodes) to run an accelerated poll iteration through the
   * single authoritative per-node scheduler (never races or drops successor timers).
   */
  triggerRefresh(nodeId?: string): void {
    if (!this.running) return;
    const targets = nodeId
      ? [this.schedulers.get(nodeId)].filter(
          (e): e is NodeSchedulerEntry => Boolean(e),
        )
      : Array.from(this.schedulers.values());

    for (const entry of targets) {
      if (entry.inFlight) {
        entry.wakeRequested = true;
      } else {
        if (entry.timer) {
          clearTimeout(entry.timer);
          entry.timer = null;
        }
        void this.runNodeLoop(entry);
      }
    }
  }

  private safePublishSnapshot(broadcastToClients: boolean): ClusterSnapshot {
    try {
      return this.publishSnapshot(broadcastToClients);
    } catch (err) {
      console.error("[clusterManager] Snapshot assembly failed:", err);
      if (this.lastSnapshot) return this.lastSnapshot;
      const now = Date.now();
      const allConfigured = this.configStore.getNodes();
      return {
        version: APP_VERSION,
        generatedAt: now,
        pollIntervalMs: this.configStore.getPollIntervalMs(),
        summary: {
          nodesOnline: 0,
          nodesTotal: 0,
          nodesConfigured: allConfigured.length,
          nodesDisabled: allConfigured.filter((n) => !n.enabled).length,
          enginesOnline: 0,
          totalDecodeTps: 0,
          totalPrefillTps: 0,
          totalPowerW: null,
          totalSensorPowerW: null,
          totalWallMeterPowerW: null,
          wallMeteredNodeCount: 0,
          totalMemoryBytes: 0,
          usedMemoryBytes: 0,
          availableMemoryBytes: 0,
          activeRequests: 0,
          waitingRequests: 0,
          totalOutputTokens: 0,
          totalPromptTokens: 0,
          totalRoceThroughputMBps: 0,
          alertCounts: { critical: 0, warning: 0, info: 0 },
          recentHistory: [],
        },
        nodes: [],
        powerMeters: [],
        topology: { links: [], tpGroups: [] },
        alerts: [],
        tokenTotals: [],
        tokenSummary: this.tokenStore.getSummary(),
        pricingState: this.pricingStore.getClientPricingState(),
        activity: this.activityStore.getEvents(100),
        achievementsSummary: this.achievementStore.getCompactSummary(),
      };
    }
  }

  private collectActiveModelNames(
    nodes?: readonly NodeSnapshot[],
    tokenRows?: readonly TokenTotalRow[],
  ): string[] {
    const names = new Set<string>();
    if (tokenRows) {
      for (const row of tokenRows) {
        if (row.model) names.add(row.model);
      }
    }
    if (nodes) {
      for (const node of nodes) {
        for (const eng of node.engines) {
          if (eng.model) names.add(eng.model);
          if (eng.servedModel) names.add(eng.servedModel);
          for (const m of eng.models) if (m) names.add(m);
          if (eng.activeModels) {
            for (const m of eng.activeModels) if (m) names.add(m);
          }
          if (eng.servedModels) {
            for (const m of eng.servedModels) if (m) names.add(m);
          }
        }
      }
    }
    return Array.from(names);
  }

  isPricingSyncEnabled(): boolean {
    return this.pricingStore.isSyncEnabled();
  }

  getPricingState(): LivePricingState {
    const activeModels = this.collectActiveModelNames(
      this.lastSnapshot?.nodes,
      this.tokenStore.getRows(),
    );
    return this.pricingStore.getClientPricingState(activeModels);
  }

  async refreshPricing(force = false): Promise<PricingRefreshResult> {
    const res = await this.pricingStore.refresh(force);
    if (res.ok && this.running) {
      this.safePublishSnapshot(true);
    } else if (res.ok) {
      this.safePublishSnapshot(false);
    }
    return {
      ...res,
      state: this.getPricingState(),
    };
  }

  private publishSnapshot(broadcastToClients: boolean): ClusterSnapshot {
    // Deep-clone collector-owned snapshots so downstream enrichment (TP linking,
    // topology peerNodeId, alerts, recentHistory) NEVER mutates collector internals (H11).
    const nodes = this.configStore
      .getNodes()
      .filter((n) => n.enabled)
      .map((n) => this.schedulers.get(n.id)?.collector.getLastSnapshot())
      .filter((s): s is NodeSnapshot => Boolean(s))
      .map((s) => structuredClone(s));

    const powerMeters = this.configStore
      .getPowerMeters()
      .filter((m) => m.enabled)
      .map((m) => this.meterSchedulers.get(m.id)?.lastSnapshot)
      .filter((s): s is PowerMeterSnapshot => Boolean(s))
      .map((s) => structuredClone(s));

    const clusterSnapshot = this.assembleSnapshot(
      nodes,
      broadcastToClients,
      powerMeters,
    );
    this.lastSnapshot = clusterSnapshot;

    if (broadcastToClients) {
      for (const listener of this.snapshotListeners) {
        try {
          listener(clusterSnapshot);
        } catch (err) {
          console.warn(
            "[clusterManager] Snapshot listener error:",
            err instanceof Error ? err.message : err,
          );
        }
      }
    }
    return clusterSnapshot;
  }

  start(): void {
    if (this.running) return;
    this.running = true;
    this.activityStore.push({
      severity: "info",
      nodeId: null,
      nodeName: null,
      category: "system",
      message: "polydash telemetry server started",
    });

    for (const entry of this.schedulers.values()) {
      void this.runNodeLoop(entry);
    }
    for (const entry of this.meterSchedulers.values()) {
      void this.runMeterLoop(entry);
    }

    this.pricingStore.start();
    this.modelCacheScanner.start(() => this.getFreshOnlineNodeIds());

    const intervalMs = this.configStore.getPollIntervalMs();
    this.broadcastTimer = setInterval(() => {
      try {
        this.safePublishSnapshot(true);
      } catch (err) {
        console.error("[clusterManager] Broadcast interval error:", err);
      }
    }, intervalMs);
  }

  stop(): void {
    this.running = false;
    if (this.broadcastTimer) {
      clearInterval(this.broadcastTimer);
      this.broadcastTimer = null;
    }
    for (const entry of this.schedulers.values()) {
      if (entry.timer) {
        clearTimeout(entry.timer);
        entry.timer = null;
      }
      try {
        entry.collector.dispose();
      } catch {
        // Ignore dispose error on shutdown
      }
      const waiters = entry.waiters.splice(0, entry.waiters.length);
      for (const resolve of waiters) resolve();
    }
    for (const entry of this.meterSchedulers.values()) {
      if (entry.timer) {
        clearTimeout(entry.timer);
        entry.timer = null;
      }
      const waiters = entry.waiters.splice(0, entry.waiters.length);
      for (const resolve of waiters) resolve();
    }
    this.pricingStore.dispose();
    this.modelCacheScanner.dispose();
    void this.historyStore.dispose();
    void this.tokenStore.dispose();
    void this.activityStore.dispose();
    void this.energyStore.dispose();
    void this.comparisonStore.dispose();
    void this.calibrationStore.dispose();
    void this.achievementStore.dispose();
  }

  async dispose(timeoutMs = 3000): Promise<DisposeResult> {
    this.running = false;
    if (this.broadcastTimer) {
      clearInterval(this.broadcastTimer);
      this.broadcastTimer = null;
    }
    this.pricingStore.dispose();
    this.modelCacheScanner.dispose();
    for (const entry of this.schedulers.values()) {
      if (entry.timer) {
        clearTimeout(entry.timer);
        entry.timer = null;
      }
      try {
        entry.collector.dispose();
      } catch {
        // Ignore dispose error on shutdown
      }
      const waiters = entry.waiters.splice(0, entry.waiters.length);
      for (const resolve of waiters) resolve();
    }
    for (const entry of this.meterSchedulers.values()) {
      if (entry.timer) {
        clearTimeout(entry.timer);
        entry.timer = null;
      }
      const waiters = entry.waiters.splice(0, entry.waiters.length);
      for (const resolve of waiters) resolve();
    }
    const [
      historyRes,
      tokenRes,
      activityRes,
      energyRes,
      comparisonRes,
      calibrationRes,
      achievementRes,
    ] = await Promise.allSettled([
      this.historyStore.dispose(timeoutMs),
      this.tokenStore.dispose(timeoutMs),
      this.activityStore.dispose(timeoutMs),
      this.energyStore.dispose(timeoutMs),
      this.comparisonStore.dispose(timeoutMs),
      this.calibrationStore.dispose(timeoutMs),
      this.achievementStore.dispose(timeoutMs),
    ]);
    const dirtyStores: string[] = [];
    if (
      historyRes.status !== "fulfilled" ||
      !historyRes.value ||
      this.historyStore.isDirty()
    ) {
      dirtyStores.push("historyStore");
    }
    if (
      tokenRes.status !== "fulfilled" ||
      !tokenRes.value ||
      this.tokenStore.isDirty()
    ) {
      dirtyStores.push("tokenStore");
    }
    if (
      activityRes.status !== "fulfilled" ||
      !activityRes.value ||
      this.activityStore.isDirty()
    ) {
      dirtyStores.push("activityStore");
    }
    if (
      energyRes.status !== "fulfilled" ||
      !energyRes.value ||
      this.energyStore.isDirty()
    ) {
      dirtyStores.push("energyStore");
    }
    if (
      comparisonRes.status !== "fulfilled" ||
      !comparisonRes.value ||
      this.comparisonStore.isDirty()
    ) {
      dirtyStores.push("comparisonStore");
    }
    if (
      calibrationRes.status !== "fulfilled" ||
      !calibrationRes.value ||
      this.calibrationStore.isDirty()
    ) {
      dirtyStores.push("calibrationStore");
    }
    if (
      achievementRes.status !== "fulfilled" ||
      !achievementRes.value ||
      this.achievementStore.isDirty()
    ) {
      dirtyStores.push("achievementStore");
    }
    return {
      clean: dirtyStores.length === 0,
      dirtyStores,
    };
  }

  getEnergyReport(options?: QueryEnergyReportOptions) {
    return this.energyStore.queryReport(options);
  }

  getComparisonReport(rawQuery: Record<string, unknown> = {}, nowMs?: number) {
    return this.comparisonStore.queryReport(rawQuery, nowMs);
  }

  getAchievementsReport(nowMs?: number): AchievementsReportResponse {
    return this.achievementStore.getReport(nowMs);
  }

  private getFreshOnlineNodeIds(nowMs = Date.now()): Set<string> {
    const out = new Set<string>();
    const pollIntervalMs = this.configStore.getPollIntervalMs() || 2500;
    const staleMs = Math.max(
      NODE_STALE_MS,
      getNodeStaleThresholdMs(pollIntervalMs),
    );
    // Read live collector snapshots directly so a freshly swapped/recreated
    // collector (initializing: true, observedAt: null) is NEVER treated as
    // online using a stale pre-swap ClusterSnapshot.
    for (const [nodeId, entry] of this.schedulers.entries()) {
      const node = entry.collector.getLastSnapshot();
      const obs = node.observedAt ?? node.lastSeenTs;
      if (
        node.status === "online" &&
        !node.stale &&
        !node.initializing &&
        typeof obs === "number" &&
        nowMs - obs <= staleMs
      ) {
        out.add(nodeId);
      }
    }
    return out;
  }

  getModelInventories(): Map<string, NodeModelInventory> {
    return this.modelCacheScanner.getAllInventories();
  }

  refreshModelInventories(nowMs = Date.now()): ModelRefreshResult {
    return this.modelCacheScanner.triggerManualRefresh({
      onlineNodeIds: this.getFreshOnlineNodeIds(nowMs),
      nowMs,
    });
  }

  async scanNodeModelCachesNow(nodeId: string): Promise<NodeModelInventory | null> {
    return this.modelCacheScanner.scanNodeNow(nodeId);
  }

  getTokenSummary(): TokenSummary {
    return this.tokenStore.getSummary();
  }

  getNodeHistory(nodeId: string, range: "2h" | "24h"): HistoryPoint[] {
    return this.historyStore.getNodeHistory(nodeId, range);
  }

  getLastSnapshot(): ClusterSnapshot {
    if (this.lastSnapshot) return this.lastSnapshot;
    return this.safePublishSnapshot(false);
  }

  /**
   * Trigger an accelerated poll on all enabled nodes through the single authoritative
   * per-node scheduler and await one completion cycle (bounded by 10s safety cap).
   */
  async pollAll(): Promise<ClusterSnapshot> {
    const entries = Array.from(this.schedulers.values());
    const meterEntries = Array.from(this.meterSchedulers.values());
    if (!this.running) {
      // If called before start(), run node and meter polls concurrently, then apply completed
      // meter polls once fresh node snapshots are available so Poll 1 sees live node state.
      const meterResults: Array<{
        entry: MeterSchedulerEntry;
        snap: PowerMeterSnapshot;
      }> = [];
      await Promise.allSettled([
        ...entries.map((e) => e.collector.poll()),
        ...meterEntries.map(async (m) => {
          try {
            const snap = await this.pollMeterFn(structuredClone(m.config));
            meterResults.push({ entry: m, snap });
          } catch {
            console.error(
              `[clusterManager] Power meter poll failed for '${m.meterId}'`,
            );
            meterResults.push({
              entry: m,
              snap: makeFailedMeterPollSnapshot(m.config),
            });
          }
        }),
      ]);
      for (const { entry, snap } of meterResults) {
        this.applyCompletedMeterPoll(entry, snap);
      }
      return this.safePublishSnapshot(true);
    }

    const promises = entries.map(
      (entry) =>
        new Promise<void>((resolve) => {
          const timeout = setTimeout(resolve, 10_000);
          timeout.unref();
          entry.waiters.push(() => {
            clearTimeout(timeout);
            resolve();
          });
          if (entry.inFlight) {
            entry.wakeRequested = true;
          } else {
            if (entry.timer) {
              clearTimeout(entry.timer);
              entry.timer = null;
            }
            void this.runNodeLoop(entry);
          }
        }),
    );

    const meterPromises = meterEntries.map(
      (entry) =>
        new Promise<void>((resolve) => {
          const timeout = setTimeout(resolve, 10_000);
          timeout.unref();
          entry.waiters.push(() => {
            clearTimeout(timeout);
            resolve();
          });
          if (entry.inFlight) {
            entry.wakeRequested = true;
          } else {
            if (entry.timer) {
              clearTimeout(entry.timer);
              entry.timer = null;
            }
            void this.runMeterLoop(entry);
          }
        }),
    );

    await Promise.allSettled([...promises, ...meterPromises]);
    return this.safePublishSnapshot(true);
  }

  /**
   * Match TP followers to heads strictly by explicit `peerNodeId`, explicit peer IP,
   * or unambiguous `clusterGroup` (P1-11: collect ALL candidate heads per group and
   * refuse ambiguous matches when 2+ unrelated heads share a group key).
   */
  private linkTpPeers(nodes: NodeSnapshot[]): void {
    const nodeById = new Map(nodes.map((n) => [n.id, n]));
    const headsByGroup = new Map<string, NodeSnapshot[]>();

    const registerHead = (key: string, node: NodeSnapshot) => {
      let list = headsByGroup.get(key);
      if (!list) {
        list = [];
        headsByGroup.set(key, list);
      }
      if (!list.some((existing) => existing.id === node.id)) {
        list.push(node);
      }
    };

    for (const node of nodes) {
      if (node.role === "head" && node.clusterGroup) {
        registerHead(node.clusterGroup, node);
      }
    }

    // Index all nodes running an HTTP head/standalone engine with explicit clusterGroup / containerName
    for (const node of nodes) {
      for (const eng of node.engines) {
        if (eng.role === "follower" || eng.role === "sidecar") continue;
        if (eng.port !== null && eng.clusterGroup) {
          registerHead(eng.clusterGroup, node);
        }
        if (eng.port !== null && eng.containerName) {
          registerHead(eng.containerName, node);
        }
      }
    }

    const linkedFollowersByHead = new Map<
      string,
      { head: NodeSnapshot; headEngine: EngineSnapshot; followers: NodeSnapshot[] }
    >();

    const recordLinkedFollower = (
      headNode: NodeSnapshot,
      matchedHeadEngine: EngineSnapshot,
      followerNode: NodeSnapshot,
    ) => {
      let entry = linkedFollowersByHead.get(headNode.id);
      if (!entry) {
        entry = {
          head: headNode,
          headEngine: matchedHeadEngine,
          followers: [],
        };
        linkedFollowersByHead.set(headNode.id, entry);
      }
      if (!entry.followers.some((f) => f.id === followerNode.id)) {
        entry.followers.push(followerNode);
      }
    };

    for (const node of nodes) {
      if (node.role !== "follower") continue;
      const followerEngine = node.engines.find((e) => e.role === "follower");
      const followerBackend = followerEngine?.backend ?? null;
      const explicitPeerId =
        node.peerNodeId ?? followerEngine?.peerNodeId ?? null;
      const groupKey =
        node.clusterGroup ?? followerEngine?.clusterGroup ?? null;
      const rawPeerIp =
        (typeof followerEngine?.extra?.headIp === "string"
          ? followerEngine.extra.headIp
          : null) ??
        (typeof followerEngine?.extra?.masterAddr === "string"
          ? followerEngine.extra.masterAddr
          : null) ??
        (typeof followerEngine?.extra?.peerIp === "string"
          ? followerEngine.extra.peerIp
          : null);

      let head: NodeSnapshot | undefined;
      let headEngine: EngineSnapshot | null = null;

      // Priority 1: Explicit peerNodeId (exact node ID match + backend ownership verification)
      if (explicitPeerId && explicitPeerId !== node.id) {
        const direct = nodeById.get(explicitPeerId);
        if (direct) {
          const matchedEng = findCompatibleHeadEngine(
            direct,
            followerBackend,
            groupKey,
          );
          if (matchedEng) {
            head = direct;
            headEngine = matchedEng;
          }
        }
      }

      // Priority 2: Explicit peer IP match (`masterAddr` / `headIp` / `peerIp` or IP-valued `peerNodeId`).
      // Resolves uniquely across ALL non-follower nodes even when worker and head have
      // different `clusterGroup` labels, while requiring backend ownership verification (P1-10).
      const effectivePeerIp =
        rawPeerIp ??
        (explicitPeerId && !nodeById.has(explicitPeerId)
          ? explicitPeerId
          : null);
      if (!head && effectivePeerIp) {
        const allIpMatches = nodes.filter(
          (c) =>
            c.id !== node.id &&
            c.role !== "follower" &&
            nodeMatchesPeerIp(c, effectivePeerIp) &&
            findCompatibleHeadEngine(c, followerBackend, groupKey) !== null,
        );
        let chosen: NodeSnapshot | undefined;
        if (allIpMatches.length === 1) {
          chosen = allIpMatches[0];
        } else if (allIpMatches.length > 1 && groupKey) {
          const groupPool = headsByGroup.get(groupKey) ?? [];
          const narrowed = allIpMatches.filter((c) =>
            groupPool.some((g) => g.id === c.id),
          );
          if (narrowed.length === 1) {
            chosen = narrowed[0];
          }
        }
        if (chosen) {
          head = chosen;
          headEngine = findCompatibleHeadEngine(
            chosen,
            followerBackend,
            groupKey,
          );
        }
      }

      // Priority 3: Unambiguous clusterGroup match with backend ownership verification
      // (refuse if 2+ candidate heads exist or if candidate lacks matching backend!).
      if (!head && groupKey) {
        const candidates = (headsByGroup.get(groupKey) ?? []).filter(
          (c) =>
            c.id !== node.id &&
            c.role !== "follower" &&
            findCompatibleHeadEngine(c, followerBackend, groupKey) !== null,
        );
        if (candidates.length === 1) {
          head = candidates[0];
          headEngine = findCompatibleHeadEngine(
            head,
            followerBackend,
            groupKey,
          );
        }
      }

      if (!head || head.id === node.id || !headEngine) {
        // Never leave an unresolved or unverified peerNodeId on the follower node/engines
        node.peerNodeId = null;
        for (const eng of node.engines) {
          if (eng.role === "follower" || eng.role === "sidecar") {
            eng.peerNodeId = null;
          }
        }
        continue;
      }

      node.peerNodeId = head.id;
      head.role = "head";
      if (!head.clusterGroup) {
        head.clusterGroup =
          headEngine.clusterGroup ?? headEngine.containerName ?? groupKey ?? null;
      }
      if (!head.tpSize && node.tpSize) {
        head.tpSize = node.tpSize;
      }

      if (headEngine) {
        headEngine.role = "head";
        if (!headEngine.peerNodeId) {
          headEngine.peerNodeId = node.id;
        }
        headEngine.clusterGroup =
          headEngine.clusterGroup ??
          head.clusterGroup ??
          headEngine.containerName ??
          null;
        headEngine.tpSize = Math.max(
          headEngine.tpSize ?? 0,
          head.tpSize ?? 0,
          node.tpSize ?? 2,
        );
        head.tpSize = Math.max(head.tpSize ?? 0, headEngine.tpSize);
        recordLinkedFollower(head, headEngine, node);
      }

      for (const eng of node.engines) {
        if (eng.role === "follower") {
          eng.peerNodeId = head.id;
          if (headEngine) {
            eng.model = headEngine.model;
            eng.models = headEngine.models.slice();
            eng.version = headEngine.version;
            eng.contextLength = headEngine.contextLength;
            eng.modalities = headEngine.modalities.slice();
            eng.vision = headEngine.vision ?? eng.vision;
            eng.drafter = headEngine.drafter ?? eng.drafter;
            eng.tpSize = headEngine.tpSize;
            if (eng.parallelSlots === null && headEngine.parallelSlots !== null) {
              eng.parallelSlots = headEngine.parallelSlots;
            }
          }
        } else if (eng.role === "sidecar") {
          eng.peerNodeId = head.id;
          if (headEngine?.model && eng.model === "Vision Encoder Sidecar") {
            eng.extra = {
              ...(eng.extra ?? {}),
              parentModel: headEngine.model,
            };
          }
        }
      }
    }

    // Harmonize TP size across each head and all of its linked followers so
    // followers that omit `--tensor-parallel N` (e.g. Hyperflare `--rank K --rendezvous ...`)
    // inherit the true cluster TP size regardless of node ordering.
    for (const { head, headEngine, followers } of linkedFollowersByHead.values()) {
      const resolvedTp = Math.max(
        head.tpSize ?? 0,
        headEngine.tpSize ?? 0,
        1 + followers.length,
        ...followers.map((f) => f.tpSize ?? 0),
      );
      if (resolvedTp > 1) {
        head.tpSize = resolvedTp;
        headEngine.tpSize = resolvedTp;
        for (const follower of followers) {
          follower.tpSize = resolvedTp;
          for (const eng of follower.engines) {
            if (eng.role === "follower") {
              eng.tpSize = resolvedTp;
            }
          }
        }
      }
    }

    // Clear any stale head-side `peerNodeId` that points to a rejected or
    // backend-mismatched peer in the current cluster so neither `topologyBuilder`
    // nor `agentApi` can reattach it.
    for (const node of nodes) {
      if (node.role === "follower") continue;
      if (node.peerNodeId) {
        const peer = nodeById.get(node.peerNodeId);
        if (peer && (peer.role !== "follower" || peer.peerNodeId !== node.id)) {
          node.peerNodeId = null;
        }
      }
      for (const eng of node.engines) {
        if (eng.role === "follower" || eng.role === "sidecar") continue;
        if (eng.peerNodeId) {
          const peer = nodeById.get(eng.peerNodeId);
          if (
            peer &&
            (peer.role !== "follower" || peer.peerNodeId !== node.id)
          ) {
            eng.peerNodeId = null;
          }
        }
      }
    }
  }

  private assembleSnapshot(
    nodes: NodeSnapshot[],
    isBroadcastTick = true,
    powerMeters: PowerMeterSnapshot[] = [],
  ): ClusterSnapshot {
    const now = Date.now();
    const pollIntervalMs = this.configStore.getPollIntervalMs();
    const staleThresholdMs = getNodeStaleThresholdMs(pollIntervalMs);
    const configById = new Map(
      this.configStore.getNodes().map((cfg) => [cfg.id, cfg]),
    );

    // 0. Annotate per-node freshness / initializing / sleepTolerant metadata (H5, P1-6)
    // and sanitize storage volumes defense-in-depth so credentials or private /Users/<name>
    // paths can never enter snapshots, WS frames, alerts, activity, or agent responses.
    for (const node of nodes) {
      if (Array.isArray(node.storage) && node.storage.length > 0) {
        const hasStorageObs = node.storageObservation !== undefined;
        node.storage = node.storage.map((vol) => {
          const classified = classifyMount(vol.device, vol.fsType);
          // Preserve `scope: undefined` for display-only fallback volumes (e.g. macOS mactop.volumes)
          // when `storageObservation` is present so they are never promoted to authoritative `local`.
          const scope =
            vol.scope !== undefined
              ? vol.scope
              : hasStorageObs
                ? undefined
                : classified.scope;
          return {
            ...vol,
            mount: redactMountForDisplay(vol.mount),
            device: classified.sanitizedDevice,
            ...(scope !== undefined ? { scope } : {}),
            poolLabel: scope === "network" ? classified.poolLabel : null,
          };
        });
      }
      const cfg = configById.get(node.id);
      if (cfg?.sleepTolerant === true) {
        node.sleepTolerant = true;
      } else {
        delete node.sleepTolerant;
      }
      const collectorStale = Boolean(node.stale);
      const isInit =
        Boolean(node.initializing) ||
        (node.status === "offline" &&
          node.lastSeenTs === null &&
          node.error === "Initializing...");
      if (isInit) {
        node.initializing = true;
        node.stale = false;
      } else {
        const obsTs = node.observedAt ?? node.lastSeenTs;
        let ageStale = false;
        if (node.status === "offline") {
          ageStale = true;
        } else if (obsTs !== null && Number.isFinite(obsTs)) {
          ageStale = now - obsTs > staleThresholdMs;
        }
        // Preserve collector-reported staleness via logical OR (never promote stale -> fresh)
        node.stale = collectorStale || ageStale;
      }
    }

    // 0b. Annotate ANE capable vs active engine context (P2-10)
    for (const node of nodes) {
      if (node.platform !== "apple-silicon") continue;
      const { capableEngine, activeEngine } = detectAneEngines(node);
      if (capableEngine) {
        if (node.ane) {
          node.ane.capableEngine = capableEngine;
          node.ane.activeEngine = activeEngine;
          if (node.ane.source === "unavailable") {
            node.ane.source = "engine";
          }
        } else {
          node.ane = {
            utilPct: null,
            powerW: null,
            capableEngine,
            activeEngine,
            source: "engine",
          };
        }
      } else if (node.ane) {
        node.ane.capableEngine = node.ane.capableEngine ?? null;
        if (!node.ane.activeEngine) {
          node.ane.activeEngine = null;
        }
      }
    }

    // 1. Link TP head/follower pairs across cloned snapshots (M17)
    this.linkTpPeers(nodes);

    // 2. Build topology (annotates cloned RdmaPort.peerNodeId) (M17)
    const topology = buildClusterTopology(nodes);

    // 2b. Record passive inference performance comparisons & active-owner spans BEFORE
    // EnergyStore reconciliation (so aligned intervals match same-tick owner spans cleanly)
    // and BEFORE stripping collector-internal fields (tokenCounterEpochId, perfHistoryEvents).
    this.comparisonStore.observeClusterSnapshot(nodes, topology.tpGroups, now);

    // 3. Evaluate health, record history & tokens ONLY on distinct observations (H5, M8, M9)
    const allAlerts: HealthAlert[] = [];
    const currentAlerts = new Map<string, TrackedAlertMeta>();
    const retiredAlertIds = new Set<string>();
    const activeNodeIds = new Set(nodes.map((n) => n.id));
    const specEpochByEngineKey = new Map<string, string>();
    let anyNewNodeObservation = false;

    for (const node of nodes) {
      const obsKey = node.sampleSeq ?? node.observedAt ?? node.lastSeenTs;
      const isDistinctObs =
        obsKey !== null &&
        obsKey !== undefined &&
        this.lastRecordedObs.get(node.id) !== obsKey;

      let nodeAlerts: HealthAlert[] = [];
      try {
        nodeAlerts = this.healthEvaluator.evaluate(node, obsKey);
        for (const retiredId of this.healthEvaluator.consumeRetiredAlertIds(
          node.id,
        )) {
          retiredAlertIds.add(retiredId);
        }
      } catch (err) {
        console.error(
          `[clusterManager] Health evaluation error for '${node.id}':`,
          err instanceof Error ? err.message : err,
        );
      }
      node.alerts = nodeAlerts;

      // Node online/offline state transition logging (single canonical event — M9)
      const prevStatus = this.prevNodeStatus.get(node.id);
      if (!node.initializing) {
        if (prevStatus && prevStatus !== node.status) {
          const isSleepTransition =
            node.status === "offline" && node.sleepTolerant === true;
          this.activityStore.push({
            severity: isSleepTransition
              ? "info"
              : node.status === "offline"
                ? "critical"
                : "info",
            nodeId: node.id,
            nodeName: node.name,
            category: "node",
            message:
              node.status === "online"
                ? `${node.name} is online`
                : isSleepTransition
                  ? `${node.name} is offline (sleep-tolerant)`
                  : `${node.name} went ${node.status}`,
            detail: node.error ?? undefined,
          });
        }
        this.prevNodeStatus.set(node.id, node.status);
      }

      // Alert lifecycle tracking: new / severity escalation / downgrade / recovery (M9)
      for (const alert of nodeAlerts) {
        allAlerts.push(alert);
        const meta: TrackedAlertMeta = {
          severity: alert.severity,
          title: alert.title,
          category: alert.category,
          nodeId: node.id,
          nodeName: node.name,
        };
        currentAlerts.set(alert.id, meta);

        // Avoid duplicate critical activity for offline nodes: handled once by node status transition
        const isOfflineAlert = alert.id === `${node.id}:node-offline`;
        const prev = this.prevAlerts.get(alert.id);
        const activityCategory =
          alert.category === "disk" || alert.category === "gpu"
            ? "node"
            : alert.category;

        if (!prev) {
          if (!isOfflineAlert) {
            this.activityStore.push({
              severity: alert.severity,
              nodeId: node.id,
              nodeName: node.name,
              category: activityCategory,
              message: `${node.name}: ${alert.title}`,
              detail: alert.detail,
            });
          } else if (!prevStatus) {
            // Node started directly offline after init without prior online status
            this.activityStore.push({
              severity: "critical",
              nodeId: node.id,
              nodeName: node.name,
              category: "node",
              message: `${node.name} is unreachable`,
              detail: alert.detail,
            });
          }
        } else if (prev.severity !== alert.severity && !isOfflineAlert) {
          const escalated =
            severityRank(alert.severity) > severityRank(prev.severity);
          this.activityStore.push({
            severity: alert.severity,
            nodeId: node.id,
            nodeName: node.name,
            category: activityCategory,
            message: escalated
              ? `${node.name}: escalated to ${alert.severity} — ${alert.title}`
              : `${node.name}: ${alert.title}`,
            detail: alert.detail,
          });
        }
      }

      // Engine start/stop activity detection (only when online and fresh so stale/offline cache doesn't flap)
      if (isNodeFreshOnline(node, now, pollIntervalMs) && isDistinctObs) {
        const curEngines = new Set(
          node.engines.map((e) => `${e.backend}:${e.port ?? e.role}`),
        );
        const modelByEngineKey = new Map(
          node.engines.map((e) => [
            `${e.backend}:${e.port ?? e.role}`,
            e.activeModels?.[0] ?? e.model ?? "unknown",
          ]),
        );
        const prevEngines = this.prevEngineKeys.get(node.id);
        if (prevEngines) {
          for (const k of curEngines) {
            if (!prevEngines.has(k)) {
              const [backend, portOrRole] = k.split(":");
              const model = modelByEngineKey.get(k) ?? "unknown";
              this.activityStore.push({
                severity: "info",
                nodeId: node.id,
                nodeName: node.name,
                category: "engine",
                message: `${node.name}: detected ${backend} (${portOrRole})`,
                detail: model !== "unknown" ? `Serving ${model}` : undefined,
              });
            }
          }
          for (const k of prevEngines) {
            if (!curEngines.has(k)) {
              const [backend, portOrRole] = k.split(":");
              this.activityStore.push({
                severity: "warning",
                nodeId: node.id,
                nodeName: node.name,
                category: "engine",
                message: `${node.name}: engine stopped ${backend} (${portOrRole})`,
              });
            }
          }
        }
        this.prevEngineKeys.set(node.id, curEngines);
      }

      // Record tokens & history ONLY when a fresh online observation arrives (H5, P1-6)
      if (isNodeFreshOnline(node, now, pollIntervalMs) && isDistinctObs) {
        this.lastRecordedObs.set(node.id, obsKey!);
        anyNewNodeObservation = true;
        this.pendingFleetHistoryUpdate = true;

        for (const eng of node.engines) {
          this.tokenStore.observeEngine(node.id, node.name, eng);
        }

        const primaryEngines = node.engines.filter(
          (e) => e.role !== "follower" && e.role !== "sidecar",
        );
        const decodeTps = this.sumNullable(
          primaryEngines.map((e) =>
            e.decodeTps !== null &&
            Number.isFinite(e.decodeTps) &&
            e.decodeTps >= 0 &&
            e.decodeTps <= MAX_PLAUSIBLE_DECODE_TPS
              ? e.decodeTps
              : null,
          ),
        );
        const prefillTps = this.sumNullable(
          primaryEngines.map((e) =>
            e.prefillTps !== null &&
            Number.isFinite(e.prefillTps) &&
            e.prefillTps >= 0 &&
            e.prefillTps <= MAX_PLAUSIBLE_PREFILL_TPS
              ? e.prefillTps
              : null,
          ),
        );
        const kvValues = primaryEngines
          .map((e) => e.kvCachePct)
          .filter((v): v is number => v !== null);
        const kvCachePct =
          kvValues.length > 0 ? Math.max(...kvValues) : null;

        const roceRxBps = this.sumNullable(
          node.rdma.map((r) => r.rdmaRxBytesPerSec ?? r.rxBytesPerSec),
        );
        const roceTxBps = this.sumNullable(
          node.rdma.map((r) => r.rdmaTxBytesPerSec ?? r.txBytesPerSec),
        );

        const systemPowerW =
          node.platform === "apple-silicon"
            ? (node.gpu?.systemPowerW ?? node.cpu?.packagePowerW ?? null)
            : (node.gpu?.systemPowerW ?? null);

        const pointTs = node.observedAt ?? node.lastSeenTs ?? now;
        const point: HistoryPoint = {
          ts: pointTs,
          gpuUtilPct: node.gpu?.utilPct ?? null,
          gpuTempC: node.gpu?.tempC ?? null,
          gpuPowerW: node.gpu?.powerW ?? null,
          systemPowerW,
          cpuUtilPct: node.cpu?.utilPct ?? null,
          cpuPowerW: node.cpu?.cpuPowerW ?? node.cpu?.powerW ?? null,
          anePowerW:
            node.ane?.powerW ??
            node.cpu?.anePowerW ??
            node.gpu?.anePowerW ??
            null,
          aneUtilPct: node.ane?.utilPct ?? node.gpu?.aneActivePct ?? null,
          memUsedPct:
            node.memory && node.memory.totalBytes > 0
              ? round1((node.memory.usedBytes / node.memory.totalBytes) * 100)
              : null,
          memAvailGiB:
            node.memory?.availableBytes != null
              ? round1(node.memory.availableBytes / GiB)
              : null,
          decodeTps,
          prefillTps,
          roceRxMBps: roceRxBps !== null ? round1(roceRxBps / MB) : null,
          roceTxMBps: roceTxBps !== null ? round1(roceTxBps / MB) : null,
          kvCachePct,
        };
        this.historyStore.pushNodePoint(node.id, point);
      }

      // Observe node energy & aligned tokens (deduped strictly by completed sample inside EnergyStore)
      this.energyStore.observeNodeSnapshot(node, {
        nowMs: now,
        pollIntervalMs,
        allNodes: nodes,
        tpGroups: topology.tpGroups,
        activeMeters: powerMeters,
      });

      // Strip collector-internal fields (perfHistoryEvents, tokenCounterEpochId)
      // from every engine after TokenStore ingestion (and unconditionally for
      // stale/offline/repeat ticks) so internal probe state never leaks into
      // client-facing snapshots (/api/snapshot, /ws, /api/agent/*) (P2-3).
      for (const eng of node.engines) {
        if (
          typeof eng.tokenCounterEpochId === "string" &&
          eng.tokenCounterEpochId.trim().length > 0
        ) {
          specEpochByEngineKey.set(
            `${node.id}::${eng.id}`,
            eng.tokenCounterEpochId.trim(),
          );
        }
        if ("perfHistoryEvents" in eng) {
          delete eng.perfHistoryEvents;
        }
        if ("tokenCounterEpochId" in eng) {
          delete eng.tokenCounterEpochId;
        }
      }

      node.recentHistory = this.historyStore.getRecentNodeHistory(node.id, 60);
    }

    // Emit clean recovery activity events for alerts that cleared (M9)
    // Skip alerts that were silently retired (e.g. deliberately unmounted removable local disk)
    // and suspend disk alert recovery while a node is offline/sleeping/initializing so going
    // offline never emits false "resolved — Disk ..." activity before a fresh storage poll confirms it.
    const offlineOrInitNodeIds = new Set(
      nodes
        .filter(
          (n) =>
            n.initializing === true ||
            n.status === "offline" ||
            n.status === "sleeping",
        )
        .map((n) => n.id),
    );
    for (const [alertId, prev] of this.prevAlerts.entries()) {
      if (currentAlerts.has(alertId)) continue;
      if (retiredAlertIds.has(alertId)) continue;
      if (!activeNodeIds.has(prev.nodeId)) continue;
      if (alertId === `${prev.nodeId}:node-offline`) continue;
      if (prev.category === "disk" && offlineOrInitNodeIds.has(prev.nodeId)) {
        // Carry forward suspended disk alert lifecycle state while the node is offline
        currentAlerts.set(alertId, prev);
        continue;
      }
      const activityCategory =
        prev.category === "disk" || prev.category === "gpu"
          ? "node"
          : prev.category;
      this.activityStore.push({
        severity: "info",
        nodeId: prev.nodeId,
        nodeName: prev.nodeName,
        category: activityCategory,
        message: `${prev.nodeName}: resolved — ${prev.title}`,
      });
    }

    this.prevAlerts = currentAlerts;

    // 4. Enrich powerMeters & compute FleetSummary (record fleet point only on broadcast ticks with fresh data)
    const recordFleetPoint =
      isBroadcastTick && (anyNewNodeObservation || this.pendingFleetHistoryUpdate);
    if (recordFleetPoint) {
      this.pendingFleetHistoryUpdate = false;
    }
    const { summary, enrichedPowerMeters } = this.computeFleetSummary(
      nodes,
      powerMeters,
      allAlerts,
      now,
      pollIntervalMs,
      recordFleetPoint,
    );

    // Record coincident fleet & single-vendor peak power + expected node counts
    this.energyStore.recordCoincidentSample(
      nodes,
      enrichedPowerMeters,
      now,
      pollIntervalMs,
    );

    const tokenRows = this.tokenStore.getRows();
    const tokenSummary = this.tokenStore.getSummary();
    const newlyUnlocked = this.achievementStore.observeClusterSnapshot({
      configuredNodes: this.configStore.getNodes(),
      nodes,
      powerMeters: enrichedPowerMeters,
      topology,
      tokenRows,
      tokenSummary,
      pricingOverrides: this.pricingStore.getRates(),
      lifetimeEnergy: this.energyStore.getLifetimeMeasuredKwh(),
      specEpochByEngineKey,
      nowMs: now,
      pollIntervalMs,
    });
    this.emitAchievementUnlockActivity(newlyUnlocked);
    const activeModels = this.collectActiveModelNames(nodes, tokenRows);
    return {
      version: APP_VERSION,
      generatedAt: now,
      pollIntervalMs,
      summary,
      nodes,
      powerMeters: enrichedPowerMeters,
      topology,
      alerts: allAlerts,
      tokenTotals: tokenRows,
      tokenSummary,
      pricingState: this.pricingStore.getClientPricingState(activeModels),
      activity: this.activityStore.getEvents(100),
      achievementsSummary: this.achievementStore.getCompactSummary(),
    };
  }

  private sumNullable(values: (number | null)[]): number | null {
    let hasAny = false;
    let sum = 0;
    for (const v of values) {
      if (v !== null && Number.isFinite(v)) {
        sum += v;
        hasAny = true;
      }
    }
    return hasAny ? round1(sum) : null;
  }

  private computeFleetSummary(
    nodes: NodeSnapshot[],
    powerMeters: PowerMeterSnapshot[],
    alerts: HealthAlert[],
    now: number,
    pollIntervalMs: number,
    recordFleetHistory = false,
  ): { summary: FleetSummary; enrichedPowerMeters: PowerMeterSnapshot[] } {
    // P1-6 / P2-2: Exclude stale/offline/degraded/sleeping/initializing nodes from live fleet summary and history
    const freshOnlineNodes = nodes.filter((n) =>
      isNodeFreshOnline(n, now, pollIntervalMs),
    );
    const freshOnlineById = new Map(freshOnlineNodes.map((n) => [n.id, n]));

    let enginesOnline = 0;
    let totalDecodeTps = 0;
    let totalPrefillTps = 0;
    let totalSensorPowerW = 0;
    let hasSensorPower = false;
    let totalMemoryBytes = 0;
    let usedMemoryBytes = 0;
    let availableMemoryBytes = 0;
    let activeRequests = 0;
    let waitingRequests = 0;
    let totalRoceBps = 0;

    // Enrich each power meter with sensorPowerW across covered fresh-online nodes, overheadW,
    // and read-only calibration fallback metadata (never altering measured wall/fleet power).
    const allConfigured = this.configStore.getNodes();
    const allMetersById = new Map(
      this.configStore.getPowerMeters().map((cfg) => [cfg.id, cfg]),
    );
    const meteredNodeIds = new Set<string>();
    let totalWallMeterPowerW = 0;
    let hasWallMeterPower = false;

    const enrichedPowerMeters: PowerMeterSnapshot[] = powerMeters.map((m) => {
      let coveredSensorSum = 0;
      let hasCoveredSensor = false;
      for (const nid of m.nodeIds) {
        const coveredNode = freshOnlineById.get(nid);
        if (!coveredNode) continue;
        const sensorW = getNodeSensorPowerW(coveredNode);
        if (sensorW !== null) {
          coveredSensorSum += sensorW;
          hasCoveredSensor = true;
        }
      }
      const sensorPowerW = hasCoveredSensor ? round1(coveredSensorSum) : null;
      const validOnlineWatts =
        m.status === "online" &&
        m.watts !== null &&
        Number.isFinite(m.watts) &&
        m.watts >= 0
          ? m.watts
          : null;
      const overheadW = computeMeterOverhead(validOnlineWatts, sensorPowerW);

      if (validOnlineWatts !== null) {
        totalWallMeterPowerW += validOnlineWatts;
        hasWallMeterPower = true;
        for (const nid of m.nodeIds) {
          meteredNodeIds.add(nid);
        }
      }

      const meterConfig =
        this.meterSchedulers.get(m.id)?.config ?? allMetersById.get(m.id);
      const coveredSet = new Set(m.nodeIds);
      const calibration = meterConfig
        ? this.calibrationStore.buildSnapshotForMeter({
            meterConfig,
            meterSnapshot: m,
            coveredNodeConfigs: allConfigured.filter((n) =>
              coveredSet.has(n.id),
            ),
            coveredNodeSnapshots: nodes.filter((n) => coveredSet.has(n.id)),
            nowMs: now,
            pollIntervalMs,
          })
        : null;

      return {
        ...m,
        sensorPowerW,
        overheadW,
        ...(calibration !== null ? { calibration } : {}),
      };
    });

    let totalUnmeteredSensorPowerW = 0;
    let hasUnmeteredSensorPower = false;
    let wallMeteredNodeCount = 0;

    for (const node of freshOnlineNodes) {
      const nodeSensorPower = getNodeSensorPowerW(node);
      if (nodeSensorPower !== null) {
        totalSensorPowerW += nodeSensorPower;
        hasSensorPower = true;
      }
      if (meteredNodeIds.has(node.id)) {
        wallMeteredNodeCount += 1;
      } else if (nodeSensorPower !== null) {
        totalUnmeteredSensorPowerW += nodeSensorPower;
        hasUnmeteredSensorPower = true;
      }

      if (node.memory) {
        totalMemoryBytes += node.memory.totalBytes;
        usedMemoryBytes += node.memory.usedBytes;
        availableMemoryBytes += node.memory.availableBytes ?? 0;
      }

      for (const rdma of node.rdma) {
        totalRoceBps +=
          (rdma.rdmaRxBytesPerSec ?? rdma.rxBytesPerSec ?? 0) +
          (rdma.rdmaTxBytesPerSec ?? rdma.txBytesPerSec ?? 0);
      }

      for (const eng of node.engines) {
        if (eng.role === "follower" || eng.role === "sidecar") continue;
        if (eng.status === "online" || eng.status === "warming") {
          enginesOnline += 1;
        }
        if (
          eng.decodeTps != null &&
          Number.isFinite(eng.decodeTps) &&
          eng.decodeTps >= 0 &&
          eng.decodeTps <= MAX_PLAUSIBLE_DECODE_TPS
        ) {
          totalDecodeTps += eng.decodeTps;
        }
        if (
          eng.prefillTps != null &&
          Number.isFinite(eng.prefillTps) &&
          eng.prefillTps >= 0 &&
          eng.prefillTps <= MAX_PLAUSIBLE_PREFILL_TPS
        ) {
          totalPrefillTps += eng.prefillTps;
        }
        if (eng.activeRequests != null) activeRequests += eng.activeRequests;
        if (eng.slots.waiting != null) waitingRequests += eng.slots.waiting;
      }
    }

    const hasTotalPower = hasWallMeterPower || hasUnmeteredSensorPower;
    const totalPowerW =
      (hasWallMeterPower ? totalWallMeterPowerW : 0) +
      (hasUnmeteredSensorPower ? totalUnmeteredSensorPowerW : 0);

    const roundedDecodeTps = round1(totalDecodeTps);
    const roundedPrefillTps = round1(totalPrefillTps);

    if (
      freshOnlineNodes.length > 0 &&
      (roundedDecodeTps > 0 || roundedPrefillTps > 0)
    ) {
      this.tokenStore.recordFleetThroughput(
        roundedDecodeTps > 0 ? roundedDecodeTps : null,
        roundedPrefillTps > 0 ? roundedPrefillTps : null,
        freshOnlineNodes.length,
        now,
      );
    }

    const lifetimeTotals = this.tokenStore.getLifetimeTotals();
    const totalOutputTokens = lifetimeTotals.outputTokens;
    const totalPromptTokens = lifetimeTotals.promptTokens;

    const alertCounts = { critical: 0, warning: 0, info: 0 };
    for (const a of alerts) {
      alertCounts[a.severity] += 1;
    }

    const roundedTotalPowerW = hasTotalPower ? round1(totalPowerW) : null;
    const fleetPoint: FleetHistoryPoint = {
      ts: now,
      decodeTps: roundedDecodeTps,
      prefillTps: roundedPrefillTps,
      powerW: roundedTotalPowerW ?? 0,
      memUsedPct:
        totalMemoryBytes > 0
          ? round1((usedMemoryBytes / totalMemoryBytes) * 100)
          : 0,
      activeRequests,
    };

    if (recordFleetHistory && freshOnlineNodes.length > 0) {
      this.historyStore.pushFleetPoint(fleetPoint, freshOnlineNodes.length);
    }

    const nodesConfigured = allConfigured.length;
    const nodesDisabled = allConfigured.filter((n) => !n.enabled).length;

    const summary: FleetSummary = {
      nodesOnline: freshOnlineNodes.length,
      nodesTotal: nodes.length,
      nodesConfigured,
      nodesDisabled,
      enginesOnline,
      totalDecodeTps: roundedDecodeTps,
      totalPrefillTps: roundedPrefillTps,
      totalPowerW: roundedTotalPowerW,
      totalSensorPowerW: hasSensorPower ? round1(totalSensorPowerW) : null,
      totalWallMeterPowerW: hasWallMeterPower
        ? round1(totalWallMeterPowerW)
        : null,
      wallMeteredNodeCount,
      totalMemoryBytes,
      usedMemoryBytes,
      availableMemoryBytes,
      activeRequests,
      waitingRequests,
      totalOutputTokens,
      totalPromptTokens,
      totalRoceThroughputMBps: round1(totalRoceBps / MB),
      alertCounts,
      recentHistory: this.historyStore.getRecentFleetHistory(60),
    };

    return { summary, enrichedPowerMeters };
  }
}
