import assert from "node:assert/strict";
import { spawn, type ChildProcess } from "node:child_process";
import fs from "node:fs";
import { createRequire } from "node:module";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import type {
  EnergyReportResponse,
  EngineSnapshot,
  NodeConfig,
  NodeSnapshot,
  PowerMeterConfig,
  PowerMeterSnapshot,
  TpGroup,
} from "../shared/types.ts";
import {
  classifyNodeEnergyActivity,
  combineEnergyActivities,
  computeDailyEnergyCostUsd,
  computeEntityDatedCostUsd,
  ENERGY_MAX_PENDING_PLATEAU_SEGMENTS,
  integrateWattsKwh,
  isCounterDeltaImplausible,
  partitionIntervalByExclusions,
  resolveTariffRateForDate,
  splitUtcInterval,
  sumMergedIntervalDurationMs,
  type TariffConfig,
} from "../shared/energyAccounting.ts";
import { ConfigStore } from "../server/config.ts";
import { createDemoCluster } from "../server/demoFixture.ts";
import { ClusterManager } from "../server/store/clusterManager.ts";
import { EnergyStore } from "../server/store/energyStore.ts";
import {
  buildDailyEnergyCostMap,
  buildEnergyApiUrl,
  buildEnergyNodeHref,
  buildEnergyViewModel,
  buildTokensEnergyApiUrl,
  createDefaultTariffConfig,
  fmtEnergyUsd,
  fmtKwh,
  resolveHeatmapCellByKey,
  upsertTariffScheduleEntry,
  validateCustomEnergyRange,
} from "../web/src/lib/energyView.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");
const GiB = 1024 ** 3;
const BASE_TS = Date.UTC(2026, 6, 15, 12, 0, 0);

function makeTempDir(prefix = "polydash-energy-test-"): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function unwrapReport(
  result:
    | { ok: true; report: EnergyReportResponse }
    | { ok: false; error: string },
): EnergyReportResponse {
  assert.equal(result.ok, true, result.ok ? undefined : result.error);
  return result.report;
}

function makeEngine(
  nodeId: string,
  overrides: Partial<EngineSnapshot> = {},
): EngineSnapshot {
  const model = overrides.model ?? "Qwen3-32B";
  return {
    id: overrides.id ?? `${nodeId}:vllm:8000`,
    nodeId,
    port: overrides.port ?? 8000,
    endpoint: "http://192.0.2.11:8000",
    bindAddress: "0.0.0.0",
    via: "direct",
    backend: overrides.backend ?? "vllm",
    version: null,
    role: overrides.role ?? "standalone",
    peerNodeId: overrides.peerNodeId ?? null,
    clusterGroup: overrides.clusterGroup ?? null,
    tpSize: overrides.tpSize ?? null,
    status: overrides.status ?? "online",
    model,
    models: [model],
    contextLength: 32_768,
    modalities: ["text"],
    vision: false,
    drafter: null,
    parallelSlots: 4,
    slots: {
      total: 4,
      running: 0,
      waiting: 0,
      prefilling: 0,
      decoding: 0,
      idle: 4,
    },
    decodeTps: 0,
    prefillTps: 0,
    cachedPrefillTps: null,
    kvCachePct: 5,
    kvCacheUsedBytes: null,
    kvCacheTotalBytes: null,
    kvPagesTotal: null,
    kvPagesFree: null,
    kvPagesCached: null,
    prefixCacheHitPct: null,
    mtpDraftedTotal: null,
    mtpAcceptedTotal: null,
    mtpAcceptPct: null,
    ttftMedianSec: null,
    ttftP95Sec: null,
    tpotMedianSec: null,
    promptTokensTotal: 0,
    cachedTokensTotal: 0,
    outputTokensTotal: 0,
    activeRequests: 0,
    deviceMemBytes: null,
    deviceMemPeakBytes: null,
    uptimeSec: 600,
    ...overrides,
  };
}

function makeNode(
  id: string,
  platform: NodeConfig["platform"],
  opts: {
    now?: number;
    sampleSeq?: number;
    status?: NodeSnapshot["status"];
    powerW?: number | null;
    systemPowerW?: number | null;
    utilPct?: number | null;
    engines?: EngineSnapshot[];
    role?: NodeSnapshot["role"];
    peerNodeId?: string | null;
    tpSize?: number | null;
    stale?: boolean;
    host?: string;
    clusterGroup?: string | null;
  } = {},
): NodeSnapshot {
  const now = opts.now ?? BASE_TS;
  const gpuName =
    platform === "apple-silicon"
      ? "Apple M3 Ultra GPU"
      : platform === "lucebox"
        ? "AMD Radeon AI PRO R9700"
        : "NVIDIA GB10";

  return {
    id,
    name: id,
    platform,
    host: opts.host ?? "192.0.2.10",
    status: opts.status ?? "online",
    role: opts.role ?? "standalone",
    peerNodeId: opts.peerNodeId ?? null,
    clusterGroup: opts.clusterGroup ?? null,
    tpSize: opts.tpSize ?? null,
    lastSeenTs: now,
    sampleSeq: opts.sampleSeq ?? 1,
    observedAt: now,
    stale: opts.stale ?? false,
    initializing: false,
    pollLatencyMs: 25,
    error: null,
    uptimeSec: 3600,
    staticInfo: {
      hostname: id,
      os: platform === "apple-silicon" ? "macOS 15.4" : "Ubuntu 24.04",
      kernel: "6.11",
      arch: platform === "lucebox" ? "x86_64" : "arm64",
      chipLabel: gpuName,
      cpuModel: "CPU",
      cpuCores: 20,
      gpuModel: gpuName,
      driverVersion: null,
      cudaVersion: null,
      lanIp: opts.host ?? "192.0.2.10",
      tailscaleIp: null,
      ringIp: null,
      totalMemoryBytes: 128 * GiB,
    },
    gpu: {
      name: gpuName,
      utilPct: opts.utilPct !== undefined ? opts.utilPct : 35,
      memUtilPct: 40,
      tempC: 56,
      powerW: opts.powerW !== undefined ? opts.powerW : 80,
      powerAvgW: opts.powerW !== undefined ? opts.powerW : 80,
      powerLimitW: 140,
      smClockMhz: 2000,
      maxSmClockMhz: 2400,
      graphicsClockMhz: 2000,
      pstate: "P0",
      throttleReasons: [],
      throttling: false,
      pcie: null,
      vramTotalBytes: 128 * GiB,
      vramUsedBytes: 40 * GiB,
      vramFreeBytes: 88 * GiB,
      systemPowerW: opts.systemPowerW !== undefined ? opts.systemPowerW : null,
      processes: [],
    },
    memory: {
      unified: true,
      totalBytes: 128 * GiB,
      availableBytes: 88 * GiB,
      freeBytes: 80 * GiB,
      usedBytes: 40 * GiB,
      gpuUsedBytes: 30 * GiB,
      cpuUsedBytes: 10 * GiB,
      cachedBytes: 5 * GiB,
      buffersBytes: null,
      wiredBytes: null,
      compressedBytes: null,
      swapUsedBytes: 0,
      swapTotalBytes: 0,
      pressureLevel: "normal",
    },
    cpu: {
      utilPct: 20,
      cores: 20,
      model: "CPU",
      loadAvg: [1, 1, 1],
      tempC: 50,
      powerW: null,
      packagePowerW: null,
    },
    thermals: null,
    storage: [],
    diskIo: [],
    network: [],
    rdma: [],
    engines: opts.engines ?? [],
    containers: [],
    listeningPorts: [],
    alerts: [],
    unavailable: [],
    recentHistory: [],
  };
}

function makeMeter(
  overrides: Partial<PowerMeterSnapshot> & { id: string; nodeIds: string[] },
): PowerMeterSnapshot {
  return {
    name: overrides.name ?? overrides.id,
    type: overrides.type ?? "meross-lan",
    host: overrides.host ?? "192.0.2.46",
    status: overrides.status ?? "online",
    scope: "wall-ac",
    watts: overrides.watts !== undefined ? overrides.watts : 100,
    voltageV: 230,
    currentA: 0.43,
    sensorPowerW: null,
    overheadW: null,
    observedAt:
      overrides.observedAt !== undefined ? overrides.observedAt : BASE_TS,
    pollLatencyMs: 18,
    error: null,
    healthState: "normal",
    ...overrides,
  };
}

function stubClusterCollectors(
  mgr: ClusterManager,
  getSnapshot: (nodeId: string) => NodeSnapshot,
): void {
  const schedulers = (
    mgr as unknown as {
      schedulers: Map<
        string,
        {
          collector: {
            poll: () => Promise<void>;
            getLastSnapshot: () => NodeSnapshot;
            updateConfig: () => void;
            dispose: () => void;
          };
        }
      >;
    }
  ).schedulers;
  for (const [id, entry] of schedulers.entries()) {
    entry.collector = {
      poll: async () => {},
      getLastSnapshot: () => getSnapshot(id),
      updateConfig: () => {},
      dispose: () => {},
    };
  }
}

// ---------------------------------------------------------------------------
// Live Loopback Helpers
// ---------------------------------------------------------------------------

async function canLoopbackConnect(): Promise<boolean> {
  const srv = net.createServer();
  return await new Promise((resolve) => {
    let settled = false;
    const finish = (ok: boolean) => {
      if (settled) return;
      settled = true;
      resolve(ok);
    };
    srv.once("error", () => {
      try {
        srv.close();
      } catch {
        // ignore
      }
      finish(false);
    });
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      if (!addr || typeof addr === "string") {
        srv.close(() => finish(false));
        return;
      }
      const sock = net.connect({ host: "127.0.0.1", port: addr.port });
      sock.once("connect", () => {
        sock.destroy();
        srv.close(() => finish(true));
      });
      sock.once("error", () => {
        sock.destroy();
        srv.close(() => finish(false));
      });
    });
  });
}

async function getFreePort(): Promise<number> {
  return await new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      if (!addr || typeof addr === "string") {
        srv.close(() => reject(new Error("No ephemeral port")));
        return;
      }
      const { port } = addr;
      srv.close(() => resolve(port));
    });
  });
}

async function waitForServer(child: ChildProcess, port: number): Promise<void> {
  const deadline = Date.now() + 10_000;
  let stderr = "";
  child.stderr?.on("data", (c) => {
    stderr += c.toString("utf8");
  });
  while (Date.now() < deadline) {
    if (child.exitCode !== null) {
      throw new Error(`Server exited early (${child.exitCode}): ${stderr}`);
    }
    try {
      const res = await fetch(`http://127.0.0.1:${port}/api/health`);
      if (res.ok) return;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error(`Timed out waiting for server on port ${port}: ${stderr}`);
}

async function stopServer(child: ChildProcess): Promise<void> {
  if (child.exitCode !== null) return;
  await new Promise<void>((resolve) => {
    const timer = setTimeout(() => {
      try {
        child.kill("SIGKILL");
      } catch {
        // ignore
      }
      resolve();
    }, 4_000);
    timer.unref();
    child.once("exit", () => {
      clearTimeout(timer);
      resolve();
    });
    child.kill("SIGTERM");
  });
}

// ---------------------------------------------------------------------------
// 1. Stage 1A: Pure Energy Accounting Math & Conservative Activity Guards
// ---------------------------------------------------------------------------

test("Stage 1A: UTC boundary splitting, interval clipping, spike guard, and strict conservative idle classification", () => {
  // 100 W over 30 min crossing UTC midnight (23:45Z -> 00:15Z) = 0.025 + 0.025 = 0.05 kWh
  const startMs = Date.UTC(2026, 6, 15, 23, 45, 0);
  const endMs = Date.UTC(2026, 6, 16, 0, 15, 0);
  const slices = splitUtcInterval(startMs, endMs);
  assert.equal(slices.length, 2);
  assert.equal(slices[0].dateKey, "2026-07-15");
  assert.equal(slices[0].hourKey, "2026-07-15T23");
  assert.equal(slices[0].durationMs, 15 * 60 * 1000);
  assert.equal(slices[1].dateKey, "2026-07-16");
  assert.equal(slices[1].hourKey, "2026-07-16T00");
  assert.equal(slices[1].durationMs, 15 * 60 * 1000);
  const totalKwh = integrateWattsKwh(100, 100, endMs - startMs);
  assert.ok(Math.abs(totalKwh - 0.05) < 1e-12);
  assert.ok(Math.abs(totalKwh * slices[0].fraction - 0.025) < 1e-12);
  assert.ok(Math.abs(totalKwh * slices[1].fraction - 0.025) < 1e-12);

  // Interval subtraction & union never double-count overlapping spans
  const part = partitionIntervalByExclusions(
    { startMs: 1000, endMs: 5000 },
    [
      { startMs: 2000, endMs: 3500 },
      { startMs: 3000, endMs: 4000 },
    ],
  );
  assert.deepEqual(part.covered, [{ startMs: 2000, endMs: 4000 }]);
  assert.deepEqual(part.uncovered, [
    { startMs: 1000, endMs: 2000 },
    { startMs: 4000, endMs: 5000 },
  ]);
  assert.equal(
    sumMergedIntervalDurationMs(
      [
        { startMs: 0, endMs: 1000 },
        { startMs: 500, endMs: 1500 },
        { startMs: 1200, endMs: 2000 },
      ],
      0,
      2000,
    ),
    2000,
  );

  // Counter spike guard
  assert.equal(isCounterDeltaImplausible(0.001, 12_000, 300), false);
  assert.equal(isCounterDeltaImplausible(10.0, 3_000, 100), true);
  assert.equal(isCounterDeltaImplausible(-0.001, 3_000, 100), true);

  // Strict conservative idle: warming, queued/waiting, degraded, and partial rate-only zero MUST return 'other-or-unknown'
  const t0 = BASE_TS;
  const idleOpts = { nowMs: t0 + 1000, pollIntervalMs: 2500 };

  const warmingNode = makeNode("n1", "dgx-spark", {
    now: t0,
    utilPct: 4,
    engines: [makeEngine("n1", { status: "warming", activeRequests: 0 })],
  });
  assert.equal(
    classifyNodeEnergyActivity(warmingNode, idleOpts),
    "other-or-unknown",
  );

  const queuedNode = makeNode("n2", "dgx-spark", {
    now: t0,
    utilPct: 4,
    engines: [
      makeEngine("n2", {
        status: "online",
        activeRequests: 0,
        slots: {
          total: 4,
          running: 0,
          waiting: 2,
          prefilling: 0,
          decoding: 0,
          idle: 4,
        },
      }),
    ],
  });
  assert.equal(
    classifyNodeEnergyActivity(queuedNode, idleOpts),
    "other-or-unknown",
  );

  const extraQueuedNode = makeNode("n2b", "dgx-spark", {
    now: t0,
    utilPct: 4,
    engines: [
      makeEngine("n2b", {
        status: "online",
        activeRequests: 0,
        extra: { queuedRequests: 2 },
      }),
    ],
  });
  assert.equal(
    classifyNodeEnergyActivity(extraQueuedNode, idleOpts),
    "other-or-unknown",
  );

  const degradedNode = makeNode("n3", "dgx-spark", {
    now: t0,
    utilPct: 4,
    engines: [
      makeEngine("n3", {
        status: "degraded",
        decodeTps: 0,
        activeRequests: null,
      }),
    ],
  });
  assert.equal(
    classifyNodeEnergyActivity(degradedNode, idleOpts),
    "other-or-unknown",
  );

  const partialRateZeroNode = makeNode("n4", "dgx-spark", {
    now: t0,
    utilPct: 4,
    engines: [
      makeEngine("n4", {
        status: "online",
        decodeTps: 0,
        prefillTps: null,
        activeRequests: null,
        slots: {
          total: null,
          running: null,
          waiting: null,
          prefilling: null,
          decoding: null,
          idle: null,
        },
      }),
    ],
  });
  assert.equal(
    classifyNodeEnergyActivity(partialRateZeroNode, idleOpts),
    "other-or-unknown",
  );

  // Auth-gated engine alongside an idle engine MUST keep node 'other-or-unknown'
  const authMixedNode = makeNode("n5", "dgx-spark", {
    now: t0,
    utilPct: 4,
    engines: [
      makeEngine("n5", {
        id: "n5:vllm:8000",
        status: "online",
        activeRequests: 0,
      }),
      makeEngine("n5", {
        id: "n5:strata:8080",
        status: "online",
        activeRequests: null,
        extra: { authRequired: true },
      }),
    ],
  });
  assert.equal(
    classifyNodeEnergyActivity(authMixedNode, idleOpts),
    "other-or-unknown",
  );

  // Positively verified idle -> 'idle'
  const verifiedIdleNode = makeNode("n6", "dgx-spark", {
    now: t0,
    utilPct: 4,
    engines: [
      makeEngine("n6", {
        status: "online",
        activeRequests: 0,
        decodeTps: 0,
        prefillTps: 0,
      }),
    ],
  });
  assert.equal(classifyNodeEnergyActivity(verifiedIdleNode, idleOpts), "idle");

  // Active inference -> 'active-inference'
  const activeNode = makeNode("n7", "dgx-spark", {
    now: t0,
    utilPct: 70,
    engines: [
      makeEngine("n7", { status: "online", activeRequests: 1, decodeTps: 85 }),
    ],
  });
  assert.equal(
    classifyNodeEnergyActivity(activeNode, idleOpts),
    "active-inference",
  );

  // Shared meter combining: unverified node prevents false idle
  assert.equal(
    combineEnergyActivities(["idle", "other-or-unknown"]),
    "other-or-unknown",
  );
  assert.equal(combineEnergyActivities(["idle", "idle"]), "idle");
  assert.equal(
    combineEnergyActivities(["active-inference", "other-or-unknown"]),
    "active-inference",
  );
});

// ---------------------------------------------------------------------------
// 2. Stage 1B: EnergyStore Integration, Plateau Anti-Double-Charge, Gaps,
//    Union Coverage, Same-Hour Retargets, Mixed-Vendor Exclusion & 0600 Persistence
// ---------------------------------------------------------------------------

test("Stage 1B: EnergyStore handles midnight split, zero wall/sensor double-counting, counter plateau flush with zero post-flush double-charge, resets, spikes, gaps, 0 W, union coverage, same-hour retargets, mixed-vendor exclusion, coincident peak, and 0600 persistence", async () => {
  const tmpDir = makeTempDir();
  const nestedDir = path.join(tmpDir, "private-energy-cfg");
  const energyPath = path.join(nestedDir, "energy.json");

  try {
    // --- A. 100 W × 30 min across UTC midnight with wall meter + node sensors -> exact 0.025 + 0.025 = 0.05 kWh, ZERO sensor double-counting ---
    const store = new EnergyStore({ filePath: energyPath });
    const tStart = Date.UTC(2026, 6, 15, 23, 45, 0);
    const tEnd = Date.UTC(2026, 6, 16, 0, 15, 0);

    let pollSeq = 0;
    let nodeSeq = 0;
    for (let t = tStart; t <= tEnd; t += 15_000) {
      pollSeq += 1;
      nodeSeq += 1;
      const n1 = makeNode("spark-1", "dgx-spark", {
        now: t,
        sampleSeq: nodeSeq,
        powerW: 60,
      });
      const n2 = makeNode("spark-2", "dgx-spark", {
        now: t,
        sampleSeq: nodeSeq,
        powerW: 40,
      });
      const meter = makeMeter({
        id: "plug-1",
        name: "DGX Plug",
        nodeIds: ["spark-1", "spark-2"],
        watts: 100,
        observedAt: t,
      });
      store.observeMeterPoll(meter, pollSeq, {
        nowMs: t,
        pollIntervalMs: 15_000,
        coveredNodes: [n1, n2],
        allNodes: [n1, n2],
      });
      store.observeNodeSnapshot(n1, {
        nowMs: t,
        pollIntervalMs: 15_000,
        allNodes: [n1, n2],
        activeMeters: [meter],
      });
      store.observeNodeSnapshot(n2, {
        nowMs: t,
        pollIntervalMs: 15_000,
        allNodes: [n1, n2],
        activeMeters: [meter],
      });
    }

    const repMidnight = unwrapReport(
      store.queryReport({
        period: "custom",
        fromDate: "2026-07-15",
        toDate: "2026-07-16",
        nowMs: tEnd,
      }),
    );
    assert.ok(
      Math.abs(repMidnight.summary.sources.wallIntegratedKwh - 0.05) < 1e-5,
      `Expected 0.05 kWh, got ${repMidnight.summary.sources.wallIntegratedKwh}`,
    );
    assert.equal(
      repMidnight.summary.sources.componentUnmeteredKwh,
      0,
      "Wall-covered sensors must NEVER double-count",
    );
    assert.ok(
      Math.abs(repMidnight.summary.sources.measuredTotalKwh - 0.05) < 1e-5,
    );
    const day1 = repMidnight.daily.find((d) => d.date === "2026-07-15")!;
    const day2 = repMidnight.daily.find((d) => d.date === "2026-07-16")!;
    assert.ok(Math.abs(day1.sources.measuredTotalKwh - 0.025) < 1e-5);
    assert.ok(Math.abs(day2.sources.measuredTotalKwh - 0.025) < 1e-5);
    // Estimated per-node allocations sum to 0.05 kWh and are strictly separate from measured totals
    const estAllocSum = repMidnight.nodes.reduce(
      (s, n) => s + n.estimatedWallAllocationKwh,
      0,
    );
    assert.ok(Math.abs(estAllocSum - 0.05) < 1e-5);
    // Drill-down rows expose bounded dailySeries for exact dated costs
    assert.equal(repMidnight.meters[0].dailySeries?.length, 2);
    assert.equal(repMidnight.nodes[0].dailySeries?.length, 2);
    assert.equal(repMidnight.vendors[0].dailySeries?.length, 2);

    // Atomic 0600 persistence + 0700 dir + reload conservation + post-restart non-billing of downtime
    assert.equal(await store.dispose(2000), true);
    assert.equal(fs.statSync(nestedDir).mode & 0o777, 0o700);
    assert.equal(fs.statSync(energyPath).mode & 0o777, 0o600);

    const reloaded = new EnergyStore({ filePath: energyPath });
    const repReloaded = unwrapReport(
      reloaded.queryReport({
        period: "custom",
        fromDate: "2026-07-15",
        toDate: "2026-07-16",
        nowMs: tEnd + 3_600_000,
      }),
    );
    assert.ok(
      Math.abs(repReloaded.summary.sources.measuredTotalKwh - 0.05) < 1e-5,
    );
    // First poll after 1h downtime is strictly an anchor (0 kWh billed across downtime)
    const afterBootT = tEnd + 3_600_000;
    const n1Boot = makeNode("spark-1", "dgx-spark", {
      now: afterBootT,
      sampleSeq: 1,
      powerW: 60,
    });
    reloaded.observeMeterPoll(
      makeMeter({
        id: "plug-1",
        nodeIds: ["spark-1", "spark-2"],
        watts: 200,
        observedAt: afterBootT,
      }),
      1,
      {
        nowMs: afterBootT,
        pollIntervalMs: 3000,
        coveredNodes: [n1Boot],
        allNodes: [n1Boot],
      },
    );
    const repAfterBoot = unwrapReport(
      reloaded.queryReport({
        period: "custom",
        fromDate: "2026-07-15",
        toDate: "2026-07-16",
        nowMs: afterBootT,
      }),
    );
    assert.ok(
      Math.abs(repAfterBoot.summary.sources.measuredTotalKwh - 0.05) < 1e-5,
      "Restart anchor must never bill downtime",
    );
    await reloaded.dispose(1000);

    // Corrupt energy.json creates 0600 .corrupt.* backup and starts clean
    fs.writeFileSync(energyPath, "{not valid json", { mode: 0o600 });
    const recovered = new EnergyStore({ filePath: energyPath });
    const backups = fs
      .readdirSync(nestedDir)
      .filter((f) => f.includes(".corrupt."));
    assert.equal(backups.length, 1);
    assert.equal(
      fs.statSync(path.join(nestedDir, backups[0])).mode & 0o777,
      0o600,
    );
    await recovered.dispose(1000);

    // --- B. Bounded Counter Plateau Flush -> Later Counter Step with ZERO Post-Flush Double-Charge ---
    const plateauStore = new EnergyStore({ readOnly: true });
    let pt = Date.UTC(2026, 6, 17, 10, 0, 0);
    const pNode = makeNode("spark-1", "dgx-spark", { now: pt, powerW: 50 });
    plateauStore.observeMeterPoll(
      makeMeter({
        id: "shelly-1",
        type: "shelly-gen2",
        nodeIds: ["spark-1"],
        watts: 3,
        energyKwh: 5.0,
        observedAt: pt,
      }),
      1,
      { nowMs: pt, pollIntervalMs: 3_000, coveredNodes: [pNode], allNodes: [pNode] },
    );
    for (let i = 2; i <= ENERGY_MAX_PENDING_PLATEAU_SEGMENTS + 1; i++) {
      pt += 3_000;
      plateauStore.observeMeterPoll(
        makeMeter({
          id: "shelly-1",
          type: "shelly-gen2",
          nodeIds: ["spark-1"],
          watts: 3,
          energyKwh: 5.0,
          observedAt: pt,
        }),
        i,
        { nowMs: pt, pollIntervalMs: 3_000, coveredNodes: [pNode], allNodes: [pNode] },
      );
    }
    const midRep = unwrapReport(
      plateauStore.queryReport({ period: "today", nowMs: pt }),
    );
    assert.ok(
      Math.abs(midRep.summary.sources.wallIntegratedKwh - 0.0003) < 1e-5,
      "120-segment plateau cap must flush 0.0003 kWh into wallIntegratedKwh",
    );
    assert.equal(midRep.summary.sources.wallCounterKwh, 0);

    // Next poll ticks counter 5.000 -> 5.001: flushedCounterCreditKwh (0.0003) deducted -> net counter = 0.0007, total = EXACT 0.001
    pt += 3_000;
    plateauStore.observeMeterPoll(
      makeMeter({
        id: "shelly-1",
        type: "shelly-gen2",
        nodeIds: ["spark-1"],
        watts: 3,
        energyKwh: 5.001,
        observedAt: pt,
      }),
      ENERGY_MAX_PENDING_PLATEAU_SEGMENTS + 2,
      { nowMs: pt, pollIntervalMs: 3_000, coveredNodes: [pNode], allNodes: [pNode] },
    );
    const postStepRep = unwrapReport(
      plateauStore.queryReport({ period: "today", nowMs: pt }),
    );
    assert.ok(
      Math.abs(postStepRep.summary.sources.wallCounterKwh - 0.0007) < 1e-5,
      `Expected net 0.0007 kWh counter delta after deducting flushed credit, got ${postStepRep.summary.sources.wallCounterKwh}`,
    );
    assert.ok(
      Math.abs(postStepRep.summary.sources.measuredTotalKwh - 0.001) < 1e-5,
      "Total measured energy must equal exact 0.001 kWh with ZERO post-flush double-charge",
    );

    // Counter reset (5.001 -> 0.000) & implausible spike (0.000 -> 12.000 in 3s) -> fall back cleanly to watt integration
    const beforeReset = postStepRep.summary.sources.measuredTotalKwh;
    pt += 3_000;
    plateauStore.observeMeterPoll(
      makeMeter({
        id: "shelly-1",
        type: "shelly-gen2",
        nodeIds: ["spark-1"],
        watts: 360,
        energyKwh: 0.0,
        observedAt: pt,
      }),
      ENERGY_MAX_PENDING_PLATEAU_SEGMENTS + 3,
      { nowMs: pt, pollIntervalMs: 3_000, coveredNodes: [pNode], allNodes: [pNode] },
    );
    pt += 3_000;
    plateauStore.observeMeterPoll(
      makeMeter({
        id: "shelly-1",
        type: "shelly-gen2",
        nodeIds: ["spark-1"],
        watts: 360,
        energyKwh: 12.0,
        observedAt: pt,
      }),
      ENERGY_MAX_PENDING_PLATEAU_SEGMENTS + 4,
      { nowMs: pt, pollIntervalMs: 3_000, coveredNodes: [pNode], allNodes: [pNode] },
    );
    const afterSpike = unwrapReport(
      plateauStore.queryReport({ period: "today", nowMs: pt }),
    );
    assert.ok(
      afterSpike.summary.sources.measuredTotalKwh - beforeReset < 0.01,
      "Counter reset and 12 kWh spike must NOT corrupt measuredTotalKwh",
    );

    // --- C. Unobserved Gap, Valid 0 W, Coincident Peak ---
    const gapStore = new EnergyStore({ readOnly: true });
    let gt = Date.UTC(2026, 6, 18, 8, 0, 0);
    const gn1 = (ts: number, seq: number, powerW: number | null) =>
      makeNode("spark-1", "dgx-spark", { now: ts, sampleSeq: seq, powerW });

    gapStore.observeNodeSnapshot(gn1(gt, 1, 100), { nowMs: gt, pollIntervalMs: 2500 });
    gt += 10_000;
    gapStore.observeNodeSnapshot(gn1(gt, 2, 100), { nowMs: gt, pollIntervalMs: 2500 });
    // 10-minute unobserved gap -> NEVER billed, avgPowerW stays 100 W
    gt += 600_000;
    gapStore.observeNodeSnapshot(gn1(gt, 3, 100), { nowMs: gt, pollIntervalMs: 2500 });
    gt += 10_000;
    gapStore.observeNodeSnapshot(gn1(gt, 4, 100), { nowMs: gt, pollIntervalMs: 2500 });

    const gapRep = unwrapReport(gapStore.queryReport({ period: "today", nowMs: gt }));
    const expectedGapKwh = integrateWattsKwh(100, 100, 20_000);
    assert.ok(
      Math.abs(gapRep.summary.sources.componentUnmeteredKwh - expectedGapKwh) < 1e-6,
    );
    assert.ok(
      Math.abs((gapRep.summary.avgPowerW ?? 0) - 100) < 0.2,
      `Unobserved gap must NOT dilute avgPowerW (got ${gapRep.summary.avgPowerW})`,
    );
    assert.ok((gapRep.summary.coveragePct ?? 0) <= 100);

    // Valid 0 W sensor -> covered with 0 kWh and avgPowerW === 0 (NOT null)
    const zeroStore = new EnergyStore({ readOnly: true });
    const zt = Date.UTC(2026, 6, 18, 9, 0, 0);
    zeroStore.observeNodeSnapshot(gn1(zt, 1, 0), { nowMs: zt, pollIntervalMs: 2500 });
    zeroStore.observeNodeSnapshot(gn1(zt + 10_000, 2, 0), {
      nowMs: zt + 10_000,
      pollIntervalMs: 2500,
    });
    const zRep = unwrapReport(
      zeroStore.queryReport({ period: "today", nowMs: zt + 10_000 }),
    );
    assert.equal(zRep.summary.sources.measuredTotalKwh, 0);
    assert.equal(zRep.summary.avgPowerW, 0);
    assert.ok(zRep.summary.coveredDurationMs > 0);
    assert.equal(zRep.summary.sourceQuality, "component");

    // Coincident fleet peak NEVER sums individual node peaks (200+50=250 at t1, 60+180=240 at t2 -> peak=250, NOT 380)
    const peakStore = new EnergyStore({ readOnly: true });
    const pT1 = Date.UTC(2026, 6, 18, 10, 0, 0);
    const pT2 = pT1 + 5_000;
    peakStore.recordCoincidentSample(
      [
        makeNode("spark-1", "dgx-spark", { now: pT1, powerW: 200 }),
        makeNode("spark-2", "dgx-spark", { now: pT1, powerW: 50 }),
      ],
      [],
      pT1,
      2500,
    );
    peakStore.recordCoincidentSample(
      [
        makeNode("spark-1", "dgx-spark", { now: pT2, powerW: 60 }),
        makeNode("spark-2", "dgx-spark", { now: pT2, powerW: 180 }),
      ],
      [],
      pT2,
      2500,
    );
    const peakRep = unwrapReport(peakStore.queryReport({ period: "today", nowMs: pT2 }));
    assert.equal(
      peakRep.summary.coincidentPeakPowerW,
      250,
      "Coincident fleet peak must be 250 W, never 200 + 180 = 380 W",
    );

    // --- D. Disjoint Union Covered Duration by Vendor: studio-1 0-10s @ 100 W + mini-ane 10-20s @ 100 W -> 20,000 ms & 100 W ---
    const unionStore = new EnergyStore({ readOnly: true });
    const uBase = Date.UTC(2026, 6, 18, 11, 0, 0);
    for (let i = 0; i <= 4; i++) {
      const ts = uBase + i * 2_500;
      const s = makeNode("studio-1", "apple-silicon", {
        now: ts,
        sampleSeq: i + 1,
        systemPowerW: 100,
      });
      unionStore.observeNodeSnapshot(s, { nowMs: ts, pollIntervalMs: 2_500, allNodes: [s] });
    }
    for (let i = 0; i <= 4; i++) {
      const ts = uBase + 10_000 + i * 2_500;
      const m = makeNode("mini-ane", "apple-silicon", {
        now: ts,
        sampleSeq: i + 1,
        systemPowerW: 100,
      });
      unionStore.observeNodeSnapshot(m, { nowMs: ts, pollIntervalMs: 2_500, allNodes: [m] });
    }
    const unionRep = unwrapReport(
      unionStore.queryReport({ period: "today", vendor: "apple", nowMs: uBase + 20_000 }),
    );
    assert.equal(
      unionRep.summary.coveredDurationMs,
      20_000,
      "Disjoint intervals must union to 20,000 ms, not max(10,000)",
    );
    assert.equal(
      unionRep.summary.avgPowerW,
      100,
      "Unrounded energy / union covered duration must equal 100 W (not 200 W)",
    );
    assert.equal(unionRep.daily[0].coveredDurationMs, 20_000);
    assert.equal(unionRep.daily[0].avgPowerW, 100);

    // --- E. Same-Hour Same-meterId Retarget (NVIDIA 100 W 10s -> resetMeterBaseline -> Apple 200 W 10s) & Node Vendor Swap ---
    const retargetStore = new EnergyStore({ readOnly: true });
    const rBase = Date.UTC(2026, 6, 18, 12, 0, 0);
    const nvNode = makeNode("spark-1", "dgx-spark", { now: rBase, powerW: 80 });
    const apNode = makeNode("studio-1", "apple-silicon", { now: rBase, systemPowerW: 150 });
    // NVIDIA 100 W for 10s = 0.000278 kWh
    retargetStore.observeMeterPoll(
      makeMeter({ id: "retarget-plug", nodeIds: ["spark-1"], watts: 100, observedAt: rBase }),
      1,
      { nowMs: rBase, pollIntervalMs: 3_000, coveredNodes: [nvNode], allNodes: [nvNode, apNode] },
    );
    retargetStore.observeMeterPoll(
      makeMeter({ id: "retarget-plug", nodeIds: ["spark-1"], watts: 100, observedAt: rBase + 10_000 }),
      2,
      { nowMs: rBase + 10_000, pollIntervalMs: 3_000, coveredNodes: [nvNode], allNodes: [nvNode, apNode] },
    );
    // Retarget same meterId to Apple 200 W for 10s = 0.000556 kWh within same UTC hour
    retargetStore.resetMeterBaseline("retarget-plug");
    retargetStore.observeMeterPoll(
      makeMeter({ id: "retarget-plug", nodeIds: ["studio-1"], watts: 200, observedAt: rBase + 20_000 }),
      3,
      { nowMs: rBase + 20_000, pollIntervalMs: 3_000, coveredNodes: [apNode], allNodes: [nvNode, apNode] },
    );
    retargetStore.observeMeterPoll(
      makeMeter({ id: "retarget-plug", nodeIds: ["studio-1"], watts: 200, observedAt: rBase + 30_000 }),
      4,
      { nowMs: rBase + 30_000, pollIntervalMs: 3_000, coveredNodes: [apNode], allNodes: [nvNode, apNode] },
    );
    const rtNv = unwrapReport(
      retargetStore.queryReport({ period: "today", vendor: "nvidia", nowMs: rBase + 30_000 }),
    );
    const rtAp = unwrapReport(
      retargetStore.queryReport({ period: "today", vendor: "apple", nowMs: rBase + 30_000 }),
    );
    assert.ok(
      Math.abs(rtNv.summary.sources.measuredTotalKwh - 100 * 10_000 / 3_600_000_000) < 2e-6,
      `Expected ~0.000278 kWh for NVIDIA slice, got ${rtNv.summary.sources.measuredTotalKwh}`,
    );
    assert.ok(
      Math.abs(rtAp.summary.sources.measuredTotalKwh - 200 * 10_000 / 3_600_000_000) < 2e-6,
      `Expected ~0.000556 kWh for Apple slice, got ${rtAp.summary.sources.measuredTotalKwh}`,
    );

    // Node vendor swap in same UTC hour preserves both NVIDIA and Apple node slices
    const swapStore = new EnergyStore({ readOnly: true });
    const swBase = Date.UTC(2026, 6, 18, 13, 0, 0);
    swapStore.observeNodeSnapshot(
      makeNode("lab-box", "dgx-spark", { now: swBase, sampleSeq: 1, powerW: 100 }),
      { nowMs: swBase, pollIntervalMs: 3_000 },
    );
    swapStore.observeNodeSnapshot(
      makeNode("lab-box", "dgx-spark", { now: swBase + 10_000, sampleSeq: 2, powerW: 100 }),
      { nowMs: swBase + 10_000, pollIntervalMs: 3_000 },
    );
    swapStore.resetNodeBaseline("lab-box");
    swapStore.observeNodeSnapshot(
      makeNode("lab-box", "apple-silicon", { now: swBase + 20_000, sampleSeq: 3, systemPowerW: 200 }),
      { nowMs: swBase + 20_000, pollIntervalMs: 3_000 },
    );
    swapStore.observeNodeSnapshot(
      makeNode("lab-box", "apple-silicon", { now: swBase + 30_000, sampleSeq: 4, systemPowerW: 200 }),
      { nowMs: swBase + 30_000, pollIntervalMs: 3_000 },
    );
    const swNv = unwrapReport(
      swapStore.queryReport({ period: "today", vendor: "nvidia", nowMs: swBase + 30_000 }),
    );
    const swAp = unwrapReport(
      swapStore.queryReport({ period: "today", vendor: "apple", nowMs: swBase + 30_000 }),
    );
    assert.ok(Math.abs(swNv.summary.sources.measuredTotalKwh - 100 * 10_000 / 3_600_000_000) < 2e-6);
    assert.ok(Math.abs(swAp.summary.sources.measuredTotalKwh - 200 * 10_000 / 3_600_000_000) < 2e-6);

    // --- F. Mixed NVIDIA + Apple Shared 300 W Meter with NO Sensor Intervals -> Single-Vendor Unknown (null / 0 ms) ---
    const mixedStore = new EnergyStore({ readOnly: true });
    const mBase = Date.UTC(2026, 6, 18, 14, 0, 0);
    const mSpark = makeNode("spark-1", "dgx-spark", { now: mBase, powerW: 120 });
    const mStudio = makeNode("studio-1", "apple-silicon", { now: mBase, systemPowerW: 60 });
    const mixedMeter = makeMeter({
      id: "mixed-plug",
      nodeIds: ["spark-1", "studio-1"],
      watts: 300,
      observedAt: mBase,
    });
    mixedStore.observeMeterPoll(mixedMeter, 1, {
      nowMs: mBase,
      pollIntervalMs: 3_000,
      coveredNodes: [mSpark, mStudio],
      allNodes: [mSpark, mStudio],
    });
    mixedStore.observeMeterPoll({ ...mixedMeter, observedAt: mBase + 10_000 }, 2, {
      nowMs: mBase + 10_000,
      pollIntervalMs: 3_000,
      coveredNodes: [mSpark, mStudio],
      allNodes: [mSpark, mStudio],
    });
    const mAll = unwrapReport(
      mixedStore.queryReport({ period: "today", vendor: "all", nowMs: mBase + 10_000 }),
    );
    assert.ok(Math.abs(mAll.summary.sources.measuredTotalKwh - 300 * 10_000 / 3_600_000_000) < 2e-6);
    for (const v of ["nvidia", "apple"] as const) {
      const mv = unwrapReport(
        mixedStore.queryReport({ period: "today", vendor: v, nowMs: mBase + 10_000 }),
      );
      assert.equal(mv.summary.coveredDurationMs, 0, `Excluded mixed meter must not add coveredDurationMs for ${v}`);
      assert.equal(mv.summary.measuredTotalKwh, null, `Excluded mixed meter must leave measuredTotalKwh null for ${v}`);
      assert.equal(mv.summary.avgPowerW, null, `Excluded mixed meter must leave avgPowerW null for ${v}`);
      assert.equal(mv.summary.sourceQuality, "unknown");
      // Estimated shared-wall allocation remains strictly separate on the node row
      const nodeRow = mv.nodes.find((n) => n.vendor === v);
      assert.ok(nodeRow && nodeRow.estimatedWallAllocationKwh > 0 && nodeRow.hasEstimatedAllocation);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 3. Stage 3: Counter Continuity, Exact Span Alignment (ClusterManager.pollAll
//    4-Spark TP4 & 10 W Quantization 6000/6000 Alignment), Zero-Engine Unaligned
// ---------------------------------------------------------------------------

test("Stage 3: Counter continuity, zero-engine unaligned, exact span alignment via ClusterManager.pollAll (4-Spark TP4 + 400 W meter & 10 W 6000/6000 quantization plateau), partial TP exclusion, and unmapped pricing", async (t) => {
  // --- A. Counter Continuity on 100 W studio-1 (2.5s samples) ---
  // 1) 10 -> 20 -> 9,000,100 (sample 3 switches tokenCounterSource) => 10 aligned tokens (NOT 9,000,090)
  {
    const store = new EnergyStore({ readOnly: true });
    let now = Date.UTC(2026, 6, 19, 10, 0, 0);
    const obs = (seq: number, out: number, source: string) => {
      const n = makeNode("studio-1", "apple-silicon", {
        now,
        sampleSeq: seq,
        systemPowerW: 100,
        engines: [
          makeEngine("studio-1", {
            id: "studio-1:mlx:8000",
            activeRequests: 1,
            decodeTps: 40,
            promptTokensTotal: out * 2,
            outputTokensTotal: out,
            tokenCounterSource: source,
          }),
        ],
      });
      store.observeNodeSnapshot(n, { nowMs: now, pollIntervalMs: 2_500, allNodes: [n] });
      now += 2_500;
    };
    obs(1, 10, "prometheus");
    obs(2, 20, "prometheus");
    obs(3, 9_000_100, "json-metrics");
    const rep = unwrapReport(store.queryReport({ period: "today", nowMs: now }));
    assert.equal(rep.economics.alignedOutputTokens, 10);
    assert.ok(rep.economics.unalignedEnergyKwh > 0, "Source-switch interval energy must stay unaligned");
  }

  // 2) 10 -> 20 -> null -> 1000 => 10 aligned tokens (never bridges across null)
  {
    const store = new EnergyStore({ readOnly: true });
    let now = Date.UTC(2026, 6, 19, 10, 10, 0);
    const obs = (seq: number, out: number | null) => {
      const n = makeNode("studio-1", "apple-silicon", {
        now,
        sampleSeq: seq,
        systemPowerW: 100,
        engines: [
          makeEngine("studio-1", {
            id: "studio-1:mlx:8000",
            activeRequests: 1,
            decodeTps: 40,
            promptTokensTotal: out === null ? null : out * 2,
            outputTokensTotal: out,
          }),
        ],
      });
      store.observeNodeSnapshot(n, { nowMs: now, pollIntervalMs: 2_500, allNodes: [n] });
      now += 2_500;
    };
    obs(1, 10);
    obs(2, 20);
    obs(3, null);
    obs(4, 1_000);
    const rep = unwrapReport(store.queryReport({ period: "today", nowMs: now }));
    assert.equal(rep.economics.alignedOutputTokens, 10);
  }

  // 3) Epoch / uptimeSec drop re-anchors cleanly without booking a jump
  {
    const store = new EnergyStore({ readOnly: true });
    let now = Date.UTC(2026, 6, 19, 10, 20, 0);
    const obs = (seq: number, out: number, uptimeSec: number, epochId: string) => {
      const n = makeNode("studio-1", "apple-silicon", {
        now,
        sampleSeq: seq,
        systemPowerW: 100,
        engines: [
          makeEngine("studio-1", {
            id: "studio-1:mlx:8000",
            activeRequests: 1,
            decodeTps: 40,
            promptTokensTotal: out * 2,
            outputTokensTotal: out,
            uptimeSec,
            tokenCounterEpochId: epochId,
          }),
        ],
      });
      store.observeNodeSnapshot(n, { nowMs: now, pollIntervalMs: 2_500, allNodes: [n] });
      now += 2_500;
    };
    obs(1, 10, 100, "epoch-a");
    obs(2, 20, 103, "epoch-a");
    obs(3, 500, 106, "epoch-b"); // epoch switch
    obs(4, 900, 5, "epoch-b"); // uptimeSec drop
    const rep = unwrapReport(store.queryReport({ period: "today", nowMs: now }));
    assert.equal(rep.economics.alignedOutputTokens, 10);
  }

  // 4) 10 -> 20 -> 1 (reset on interval 2): ONLY interval 1 energy aligns; interval 2 goes to unalignedEnergyKwh; kWh/1M NOT doubled
  {
    const store = new EnergyStore({ readOnly: true });
    let now = Date.UTC(2026, 6, 19, 10, 30, 0);
    const obs = (seq: number, out: number) => {
      const n = makeNode("studio-1", "apple-silicon", {
        now,
        sampleSeq: seq,
        systemPowerW: 100,
        engines: [
          makeEngine("studio-1", {
            id: "studio-1:mlx:8000",
            activeRequests: 1,
            decodeTps: 40,
            promptTokensTotal: out * 2,
            outputTokensTotal: out,
          }),
        ],
      });
      store.observeNodeSnapshot(n, { nowMs: now, pollIntervalMs: 2_500, allNodes: [n] });
      now += 2_500;
    };
    obs(1, 10);
    obs(2, 20);
    obs(3, 1);
    const rep = unwrapReport(store.queryReport({ period: "today", nowMs: now }));
    const oneIntervalKwh = integrateWattsKwh(100, 100, 2_500); // ~0.000069444 kWh
    assert.equal(rep.economics.alignedOutputTokens, 10);
    assert.ok(Math.abs(rep.economics.alignedEnergyKwh - oneIntervalKwh) < 2e-6);
    assert.ok(Math.abs(rep.economics.unalignedEnergyKwh - oneIntervalKwh) < 2e-6);
    const expectedKwhPer1M = (oneIntervalKwh / 10) * 1_000_000;
    assert.ok(
      rep.economics.kwhPer1MOutputTokens !== null &&
        Math.abs(rep.economics.kwhPer1MOutputTokens - expectedKwhPer1M) < 0.05,
      `Reset interval must not double kWh/1M (expected ~${expectedKwhPer1M.toFixed(3)}, got ${rep.economics.kwhPer1MOutputTokens})`,
    );
  }

  // 5) Missing prompt continuity & unmapped pricing omit hypotheticalHostedCostUsd; stale baseline keys stay bounded (<= 256)
  {
    const store = new EnergyStore({ readOnly: true });
    let now = Date.UTC(2026, 6, 19, 10, 40, 0);
    const mk = (seq: number, out: number, prompt: number | null, model: string) =>
      makeNode("studio-1", "apple-silicon", {
        now,
        sampleSeq: seq,
        systemPowerW: 100,
        engines: [
          makeEngine("studio-1", {
            id: `studio-1:e:${model}`,
            model,
            activeRequests: 1,
            decodeTps: 40,
            promptTokensTotal: prompt,
            outputTokensTotal: out,
          }),
        ],
      });
    // Mapped model but missing prompt counter -> aligned tokens recorded, hosted cost omitted (null)
    store.observeNodeSnapshot(mk(1, 100, null, "Qwen3-32B"), { nowMs: now, pollIntervalMs: 2_500 });
    now += 2_500;
    store.observeNodeSnapshot(mk(2, 200, null, "Qwen3-32B"), { nowMs: now, pollIntervalMs: 2_500 });
    const repNoPrompt = unwrapReport(store.queryReport({ period: "today", nowMs: now }));
    assert.equal(repNoPrompt.economics.alignedOutputTokens, 100);
    assert.equal(repNoPrompt.economics.hypotheticalHostedCostUsd, null);

    // Unmapped model pricing -> hosted cost null
    const unmappedStore = new EnergyStore({ readOnly: true });
    let ut = Date.UTC(2026, 6, 19, 10, 45, 0);
    const mkU = (seq: number, out: number) =>
      makeNode("spark-u", "dgx-spark", {
        now: ut,
        sampleSeq: seq,
        powerW: 100,
        engines: [
          makeEngine("spark-u", {
            model: "custom-internal-unmapped-xyz-99b",
            activeRequests: 1,
            decodeTps: 60,
            outputTokensTotal: out,
            promptTokensTotal: out,
          }),
        ],
      });
    unmappedStore.observeNodeSnapshot(mkU(1, 10_000), { nowMs: ut, pollIntervalMs: 10_000 });
    ut += 10_000;
    unmappedStore.observeNodeSnapshot(mkU(2, 20_000), { nowMs: ut, pollIntervalMs: 10_000 });
    const unmappedRep = unwrapReport(unmappedStore.queryReport({ period: "today", nowMs: ut }));
    assert.equal(unmappedRep.economics.alignedOutputTokens, 10_000);
    assert.equal(unmappedRep.economics.hypotheticalHostedCostUsd, null);

    // Stale engine baseline pruning bounds map size <= 256
    const pruneStore = new EnergyStore({ readOnly: true });
    let pt = Date.UTC(2026, 6, 19, 10, 50, 0);
    for (let i = 0; i < 310; i++) {
      pt += 1_000;
      const n = makeNode("spark-p", "dgx-spark", {
        now: pt,
        sampleSeq: i + 1,
        powerW: 80,
        engines: [
          makeEngine("spark-p", {
            id: `spark-p:ephemeral:${i}`,
            outputTokensTotal: 100,
            promptTokensTotal: 100,
          }),
        ],
      });
      pruneStore.observeNodeSnapshot(n, { nowMs: pt, pollIntervalMs: 2_500, allNodes: [n] });
    }
    assert.ok(
      pruneStore.getEngineBaselineCount() <= 256,
      `Expected engine baselines <= 256, got ${pruneStore.getEngineBaselineCount()}`,
    );
  }

  // --- B. Zero-Engine Node & Unpaired Meter / Missing Sensor Keep alignedEnergyKwh === 0 ---
  {
    const zeroEngStore = new EnergyStore({ readOnly: true });
    const zt = Date.UTC(2026, 6, 19, 11, 0, 0);
    zeroEngStore.observeNodeSnapshot(
      makeNode("spark-empty", "dgx-spark", { now: zt, sampleSeq: 1, powerW: 100, engines: [] }),
      { nowMs: zt, pollIntervalMs: 5_000 },
    );
    zeroEngStore.observeNodeSnapshot(
      makeNode("spark-empty", "dgx-spark", { now: zt + 5_000, sampleSeq: 2, powerW: 100, engines: [] }),
      { nowMs: zt + 5_000, pollIntervalMs: 5_000 },
    );
    const zRep = unwrapReport(zeroEngStore.queryReport({ period: "today", nowMs: zt + 5_000 }));
    assert.equal(zRep.economics.alignedEnergyKwh, 0, "Zero-engine node must NEVER align energy");
    assert.equal(zRep.economics.alignedOutputTokens, 0);
    assert.ok(zRep.economics.unalignedEnergyKwh > 0);
    assert.equal(zRep.economics.kwhPer1MOutputTokens, null);

    // Missing sensor / unpaired meter baseline -> 0 aligned tokens, 0 aligned energy, null hosted cost
    const noPowerStore = new EnergyStore({ readOnly: true });
    const nt = Date.UTC(2026, 6, 19, 11, 5, 0);
    const mkNoPower = (ts: number, seq: number, out: number) =>
      makeNode("spark-nopow", "dgx-spark", {
        now: ts,
        sampleSeq: seq,
        powerW: null,
        engines: [
          makeEngine("spark-nopow", {
            activeRequests: 1,
            decodeTps: 50,
            promptTokensTotal: out * 2,
            outputTokensTotal: out,
          }),
        ],
      });
    // Single unpaired meter anchor (no second meter poll -> no committed energy segment!)
    const np1 = mkNoPower(nt, 1, 100);
    const np2 = mkNoPower(nt + 2_500, 2, 200);
    noPowerStore.observeMeterPoll(
      makeMeter({ id: "unpaired-plug", nodeIds: ["spark-nopow"], watts: 150, observedAt: nt }),
      1,
      { nowMs: nt, pollIntervalMs: 3_000, coveredNodes: [np1], allNodes: [np1] },
    );
    noPowerStore.observeNodeSnapshot(np1, { nowMs: nt, pollIntervalMs: 2_500, allNodes: [np1] });
    noPowerStore.observeNodeSnapshot(np2, { nowMs: nt + 2_500, pollIntervalMs: 2_500, allNodes: [np2] });
    const npRep = unwrapReport(noPowerStore.queryReport({ period: "today", nowMs: nt + 2_500 }));
    assert.equal(npRep.economics.alignedOutputTokens, 0);
    assert.equal(npRep.economics.alignedEnergyKwh, 0);
    assert.equal(npRep.economics.hypotheticalHostedCostUsd, null);
  }

  // --- C. Partial TP Membership Excluded from Aligned Economics ---
  {
    const partialStore = new EnergyStore({ readOnly: true });
    let pt = Date.UTC(2026, 6, 19, 11, 15, 0);
    const tpGroup: TpGroup = {
      id: "tp:spark-1:ds41-fast",
      headNodeId: "spark-1",
      followerNodeIds: ["spark-2"],
      model: "Qwen3-32B",
      backend: "ds41-fast",
      tpSize: 2,
    };
    const mkPair = (ts: number, seq: number, headOut: number) => {
      const head = makeNode("spark-1", "dgx-spark", {
        now: ts,
        sampleSeq: seq,
        powerW: 100,
        role: "head",
        tpSize: 2,
        engines: [
          makeEngine("spark-1", {
            id: "spark-1:ds41:8000",
            backend: "ds41-fast",
            role: "head",
            tpSize: 2,
            activeRequests: 1,
            decodeTps: 100,
            promptTokensTotal: headOut * 2,
            outputTokensTotal: headOut,
          }),
        ],
      });
      const follower = makeNode("spark-2", "dgx-spark", {
        now: ts,
        sampleSeq: seq,
        powerW: null, // missing follower power -> partial TP
        role: "follower",
        peerNodeId: "spark-1",
        tpSize: 2,
        engines: [
          makeEngine("spark-2", {
            id: "spark-2:ds41:8000",
            backend: "ds41-fast",
            role: "follower",
            peerNodeId: "spark-1",
            tpSize: 2,
            activeRequests: 0,
            decodeTps: 100,
            promptTokensTotal: headOut * 2,
            outputTokensTotal: headOut,
          }),
        ],
      });
      return { head, follower };
    };
    const p0 = mkPair(pt, 1, 100_000);
    partialStore.observeNodeSnapshot(p0.head, { nowMs: pt, pollIntervalMs: 10_000, allNodes: [p0.head, p0.follower], tpGroups: [tpGroup] });
    partialStore.observeNodeSnapshot(p0.follower, { nowMs: pt, pollIntervalMs: 10_000, allNodes: [p0.head, p0.follower], tpGroups: [tpGroup] });
    pt += 10_000;
    const p1 = mkPair(pt, 2, 120_000);
    partialStore.observeNodeSnapshot(p1.head, { nowMs: pt, pollIntervalMs: 10_000, allNodes: [p1.head, p1.follower], tpGroups: [tpGroup] });
    partialStore.observeNodeSnapshot(p1.follower, { nowMs: pt, pollIntervalMs: 10_000, allNodes: [p1.head, p1.follower], tpGroups: [tpGroup] });
    const partialRep = unwrapReport(partialStore.queryReport({ period: "today", nowMs: pt }));
    assert.equal(partialRep.economics.alignedOutputTokens, 0);
    assert.equal(partialRep.economics.kwhPer1MOutputTokens, null);
    assert.ok(partialRep.economics.unalignedEnergyKwh > 0);
  }

  // --- D. Real ClusterManager.pollAll(): 4-Spark TP4 + Single 400 W Wall Meter (+50 output/2.5s) ---
  {
    const tmpDir = makeTempDir("polydash-tp4-cm-");
    let fakeNow = Date.UTC(2026, 6, 19, 12, 0, 0);
    const dateMock = t.mock.method(Date, "now", () => fakeNow);

    try {
      const sparkIds = ["spark-1", "spark-2", "spark-3", "spark-4"];
      const configStore = new ConfigStore({
        inMemoryConfig: {
          pollIntervalMs: 2500,
          nodes: sparkIds.map((id, idx) => ({
            id,
            name: id,
            platform: "dgx-spark" as const,
            host: `192.0.2.${11 + idx}`,
            connection: "ssh" as const,
            order: idx,
            enabled: true,
          })),
          powerMeters: [
            {
              id: "rack-meter",
              name: "Rack Wall Meter",
              type: "meross-lan" as const,
              host: "192.0.2.50",
              nodeIds: sparkIds,
              enabled: true,
            } satisfies PowerMeterConfig,
          ],
        },
      });

      let pollIndex = 0;
      const mgr = new ClusterManager(configStore, {
        historyFilePath: path.join(tmpDir, "history.json"),
        tokensFilePath: path.join(tmpDir, "tokens.json"),
        activityFilePath: path.join(tmpDir, "activity.json"),
        pricingFilePath: path.join(tmpDir, "pricing.json"),
        energyFilePath: path.join(tmpDir, "energy.json"),
        pollPowerMeterFn: async (meter) =>
          makeMeter({
            id: meter.id,
            name: meter.name,
            host: meter.host,
            nodeIds: meter.nodeIds.slice(),
            watts: 400,
            observedAt: fakeNow,
          }),
      });

      const buildTp4Snap = (id: string): NodeSnapshot => {
        const isHead = id === "spark-1";
        const tokens = 10_000 + (pollIndex - 1) * 50;
        return makeNode(id, "dgx-spark", {
          now: fakeNow,
          sampleSeq: pollIndex,
          powerW: 90,
          host: `192.0.2.${11 + sparkIds.indexOf(id)}`,
          role: isHead ? "head" : "follower",
          peerNodeId: isHead ? null : "spark-1",
          clusterGroup: "tp4-rack",
          tpSize: 4,
          engines: [
            makeEngine(id, {
              id: `${id}:ds41:8000`,
              backend: "ds41-fast",
              role: isHead ? "head" : "follower",
              peerNodeId: isHead ? null : "spark-1",
              clusterGroup: "tp4-rack",
              tpSize: 4,
              model: "Qwen3-32B",
              activeRequests: isHead ? 1 : 0,
              decodeTps: 20,
              promptTokensTotal: tokens * 2,
              outputTokensTotal: tokens,
            }),
          ],
        });
      };

      stubClusterCollectors(mgr, (id) => buildTp4Snap(id));

      // Poll 1 (baseline) + Poll 2 (1 interval = 2.5s @ 400 W = 0.000278 kWh, +50 tokens => 5.556 kWh/1M)
      for (let i = 1; i <= 2; i++) {
        pollIndex = i;
        if (i > 1) fakeNow += 2_500;
        await mgr.pollAll();
      }
      const rep2 = unwrapReport(mgr.getEnergyReport({ period: "today", nowMs: fakeNow }));
      assert.equal(rep2.economics.alignedOutputTokens, 50);
      assert.ok(
        Math.abs(rep2.economics.alignedEnergyKwh - 0.000278) < 2e-6,
        `Expected 0.000278 aligned kWh after 2 polls, got ${rep2.economics.alignedEnergyKwh}`,
      );
      assert.equal(rep2.economics.unalignedEnergyKwh, 0);
      assert.ok(
        rep2.economics.kwhPer1MOutputTokens !== null &&
          Math.abs(rep2.economics.kwhPer1MOutputTokens - 5.556) < 0.05,
        `Expected ~5.556 kWh/1M after 2 polls, got ${rep2.economics.kwhPer1MOutputTokens}`,
      );

      // Continue to Poll 25 (24 intervals = 60s @ 400 W = 0.006667 kWh, 1200 tokens => 5.556 kWh/1M exact)
      for (let i = 3; i <= 25; i++) {
        pollIndex = i;
        fakeNow += 2_500;
        await mgr.pollAll();
      }
      const rep25 = unwrapReport(mgr.getEnergyReport({ period: "today", nowMs: fakeNow }));
      assert.equal(rep25.economics.alignedOutputTokens, 1_200);
      assert.equal(rep25.economics.unalignedEnergyKwh, 0);
      assert.ok(
        Math.abs(rep25.economics.alignedEnergyKwh - 400 * 60_000 / 3_600_000_000) < 2e-5,
      );
      assert.ok(
        rep25.economics.kwhPer1MOutputTokens !== null &&
          Math.abs(rep25.economics.kwhPer1MOutputTokens - 5.556) < 0.05,
        `Expected ~5.556 kWh/1M after 25 polls, got ${rep25.economics.kwhPer1MOutputTokens}`,
      );

      await mgr.dispose(2000);
    } finally {
      dateMock.mock.restore();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  }

  // --- E. Real ClusterManager.pollAll(): 10 W Single studio-1, +50 tokens every 3s for 120 intervals (360s), kWh counter 1 -> 1.001 at t = 360s -> 6000 aligned tokens & 0.001 kWh aligned ---
  {
    const tmpDir = makeTempDir("polydash-quant-cm-");
    let fakeNow = Date.UTC(2026, 6, 19, 13, 0, 0);
    const dateMock = t.mock.method(Date, "now", () => fakeNow);

    try {
      const configStore = new ConfigStore({
        inMemoryConfig: {
          pollIntervalMs: 3000,
          nodes: [
            {
              id: "studio-1",
              name: "studio-1",
              platform: "apple-silicon",
              host: "192.0.2.21",
              connection: "ssh",
              order: 0,
              enabled: true,
            },
          ],
          powerMeters: [
            {
              id: "studio-plug",
              name: "Studio Plug",
              type: "shelly-gen2",
              host: "192.0.2.51",
              nodeIds: ["studio-1"],
              enabled: true,
            } satisfies PowerMeterConfig,
          ],
        },
      });
      let intervalIdx = 0;

      const mgr = new ClusterManager(configStore, {
        historyFilePath: path.join(tmpDir, "history.json"),
        tokensFilePath: path.join(tmpDir, "tokens.json"),
        activityFilePath: path.join(tmpDir, "activity.json"),
        pricingFilePath: path.join(tmpDir, "pricing.json"),
        energyFilePath: path.join(tmpDir, "energy.json"),
        pollPowerMeterFn: async (meter) =>
          makeMeter({
            id: meter.id,
            name: meter.name,
            type: "shelly-gen2",
            host: meter.host,
            nodeIds: meter.nodeIds.slice(),
            watts: 10,
            energyKwh: intervalIdx === 120 ? 1.001 : 1.0,
            observedAt: fakeNow,
          }),
      });

      stubClusterCollectors(mgr, () => {
        const outTokens = 1_000 + intervalIdx * 50;
        return makeNode("studio-1", "apple-silicon", {
          now: fakeNow,
          sampleSeq: intervalIdx + 1,
          systemPowerW: 8,
          engines: [
            makeEngine("studio-1", {
              id: "studio-1:mlx:8000",
              backend: "mlx-serve",
              model: "Qwen3-32B",
              activeRequests: 1,
              decodeTps: 16.7,
              promptTokensTotal: outTokens * 2,
              outputTokensTotal: outTokens,
            }),
          ],
        });
      });

      // Interval 0 (baseline at t = 0s) through interval 120 (t = 360s where counter steps 1.0 -> 1.001)
      for (let i = 0; i <= 120; i++) {
        intervalIdx = i;
        if (i > 0) fakeNow += 3_000;
        await mgr.pollAll();
      }

      const repQuant = unwrapReport(
        mgr.getEnergyReport({ period: "today", nowMs: fakeNow }),
      );
      assert.ok(
        Math.abs(repQuant.summary.sources.measuredTotalKwh - 0.001) < 1e-5,
        `Expected 0.001 kWh total measured, got ${repQuant.summary.sources.measuredTotalKwh}`,
      );
      assert.equal(
        repQuant.economics.alignedOutputTokens,
        6_000,
        `All 6,000 tokens across the 360s quantization plateau must align (got ${repQuant.economics.alignedOutputTokens})`,
      );
      assert.ok(
        Math.abs(repQuant.economics.alignedEnergyKwh - 0.001) < 1e-5,
        `Expected 0.001 kWh aligned energy, got ${repQuant.economics.alignedEnergyKwh}`,
      );
      assert.equal(repQuant.economics.unalignedEnergyKwh, 0);

      await mgr.dispose(2000);
    } finally {
      dateMock.mock.restore();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  }
});

// ---------------------------------------------------------------------------
// 4. Stage 2: Demo History, Dated Per-Entity Costs, UtcHourlyHeatmap Future vs Gap
//    & Key-Based Live Tariff Update, and Real React SSR + StrictMode EnergyPage
// ---------------------------------------------------------------------------

test("Stage 2: DemoCluster energy history, dated per-entity costs ($0.10 vs $0.40), UtcHourlyHeatmap future vs gap & key-based live tariff update, and rendered EnergyPage SSR + StrictMode + accessibility", async () => {
  let demoNow = Date.UTC(2026, 6, 20, 15, 30, 0);
  const { clusterManager } = createDemoCluster({ nowFn: () => demoNow });

  // All presets and vendor filters work deterministically on demo history
  for (const preset of ["today", "yesterday", "7d", "30d", "month"] as const) {
    const rep = unwrapReport(
      clusterManager.getEnergyReport({ period: preset, nowMs: demoNow }),
    );
    assert.equal(rep.period, preset);
    assert.ok(rep.daily.length >= 1);
    assert.ok(rep.summary.sources.measuredTotalKwh > 0);
    assert.ok(
      rep.summary.coveragePct !== null &&
        rep.summary.coveragePct > 0 &&
        rep.summary.coveragePct <= 100,
    );
  }
  const rep30 = unwrapReport(
    clusterManager.getEnergyReport({ period: "30d", nowMs: demoNow }),
  );
  assert.equal(rep30.daily.length, 30);
  assert.equal(rep30.hourly.length, 168);
  assert.equal(rep30.hourlyTruncated, true);
  assert.ok(rep30.meters.every((m) => (m.dailySeries?.length ?? 0) > 0));
  assert.ok(rep30.nodes.every((n) => (n.dailySeries?.length ?? 0) > 0));
  assert.ok(rep30.vendors.every((v) => (v.dailySeries?.length ?? 0) > 0));

  const repNv = unwrapReport(
    clusterManager.getEnergyReport({ period: "7d", vendor: "nvidia", nowMs: demoNow }),
  );
  const repApple = unwrapReport(
    clusterManager.getEnergyReport({ period: "7d", vendor: "apple", nowMs: demoNow }),
  );
  assert.ok(repNv.summary.sources.wallIntegratedKwh > 0);
  assert.equal(repApple.summary.sources.wallIntegratedKwh, 0);
  assert.ok(repApple.summary.sources.componentUnmeteredKwh > 0);

  // stepTick advances demo energy smoothly
  demoNow += 10_000;
  clusterManager.stepTick(demoNow);
  const repAfterTick = unwrapReport(
    clusterManager.getEnergyReport({ period: "today", nowMs: demoNow }),
  );
  assert.ok(repAfterTick.summary.sources.measuredTotalKwh > 0);

  // Flat vs Effective-UTC-Date tariff schedule (adding new effective date NEVER reprices earlier dates)
  let schedCfg: TariffConfig = {
    ...createDefaultTariffConfig(0.25),
    mode: "schedule",
    fallbackRatePerKwh: 0.15,
    schedule: [],
  };
  schedCfg = upsertTariffScheduleEntry(schedCfg, "2026-07-01", 0.2)!;
  schedCfg = upsertTariffScheduleEntry(schedCfg, "2026-07-15", 0.35)!;
  assert.equal(resolveTariffRateForDate("2026-06-25", schedCfg), 0.15);
  assert.equal(resolveTariffRateForDate("2026-07-10", schedCfg), 0.2);
  assert.equal(resolveTariffRateForDate("2026-07-15", schedCfg), 0.35);
  const beforeDay10Cost = computeDailyEnergyCostUsd(
    [{ date: "2026-07-10", measuredTotalKwh: 10 }],
    schedCfg,
  ).totalCostUsd;
  schedCfg = upsertTariffScheduleEntry(schedCfg, "2026-07-20", 0.5)!;
  const afterDay10Cost = computeDailyEnergyCostUsd(
    [{ date: "2026-07-10", measuredTotalKwh: 10 }],
    schedCfg,
  ).totalCostUsd;
  assert.equal(beforeDay10Cost, 2.0);
  assert.equal(
    afterDay10Cost,
    2.0,
    "Adding a future/today rate must NEVER silently reprice past dates",
  );

  // Exact Dated Per-Entity Costs: 1 kWh on entity A on $0.10 day + 1 kWh on entity B on $0.40 day -> $0.10 & $0.40 (NOT $0.25 each!)
  const splitTariff: TariffConfig = {
    mode: "schedule",
    flatRatePerKwh: 0.25,
    fallbackRatePerKwh: 0.1,
    schedule: [
      { effectiveDate: "2026-07-10", ratePerKwh: 0.1 },
      { effectiveDate: "2026-07-11", ratePerKwh: 0.4 },
    ],
  };
  const costA = computeEntityDatedCostUsd(
    [{ date: "2026-07-10", measuredKwh: 1, coveredDurationMs: 3_600_000 }],
    splitTariff,
  );
  const costB = computeEntityDatedCostUsd(
    [{ date: "2026-07-11", measuredKwh: 1, coveredDurationMs: 3_600_000 }],
    splitTariff,
  );
  assert.ok(Math.abs((costA.measuredCostUsd ?? 0) - 0.1) < 1e-9);
  assert.ok(Math.abs((costB.measuredCostUsd ?? 0) - 0.4) < 1e-9);

  // Verify exact dated per-entity costs through full EnergyStore -> buildEnergyViewModel pipeline
  const datedStore = new EnergyStore({ readOnly: true });
  const dayA0 = Date.UTC(2026, 7 - 1, 10, 12, 0, 0);
  const dayB0 = Date.UTC(2026, 7 - 1, 11, 12, 0, 0);
  // 1 kWh = 1000 W for 1 hour = 1000 W across 60 × 60s steps (within 3000s? No, use 10s steps × 360 = 1h -> 360 polls)
  const sparkA = makeNode("spark-a", "dgx-spark", { now: dayA0, powerW: 900 });
  const studioB = makeNode("studio-b", "apple-silicon", { now: dayB0, systemPowerW: 1000 });
  for (let i = 0; i <= 360; i++) {
    const tA = dayA0 + i * 10_000;
    datedStore.observeMeterPoll(
      makeMeter({ id: "meter-a", name: "Meter A", nodeIds: ["spark-a"], watts: 1000, observedAt: tA }),
      i + 1,
      { nowMs: tA, pollIntervalMs: 10_000, coveredNodes: [sparkA], allNodes: [sparkA, studioB] },
    );
  }
  for (let i = 0; i <= 360; i++) {
    const tB = dayB0 + i * 10_000;
    datedStore.observeNodeSnapshot(
      makeNode("studio-b", "apple-silicon", { now: tB, sampleSeq: i + 1, systemPowerW: 1000 }),
      { nowMs: tB, pollIntervalMs: 10_000, allNodes: [sparkA, studioB] },
    );
  }
  const datedRep = unwrapReport(
    datedStore.queryReport({
      period: "custom",
      fromDate: "2026-07-10",
      toDate: "2026-07-11",
      nowMs: dayB0 + 3_600_000,
    }),
  );
  const datedVm = buildEnergyViewModel(datedRep, splitTariff);
  assert.ok(Math.abs((datedVm.totalCostUsd ?? 0) - 0.5) < 1e-3);
  const meterAView = datedVm.meters.find((m) => m.meter.id === "meter-a")!;
  const nodeAView = datedVm.nodes.find((n) => n.node.nodeId === "spark-a")!;
  const nodeBView = datedVm.nodes.find((n) => n.node.nodeId === "studio-b")!;
  const vendorNvView = datedVm.vendors.find((v) => v.row.vendor === "nvidia")!;
  const vendorApView = datedVm.vendors.find((v) => v.row.vendor === "apple")!;
  assert.ok(Math.abs((meterAView.estimatedCostUsd ?? 0) - 0.1) < 1e-3, `Meter A must be ~$0.10, got ${meterAView.estimatedCostUsd}`);
  assert.ok(Math.abs((nodeAView.estimatedMeasuredCostUsd ?? 0) - 0.1) < 1e-3, `Node A must be ~$0.10, got ${nodeAView.estimatedMeasuredCostUsd}`);
  assert.ok(Math.abs((nodeBView.estimatedMeasuredCostUsd ?? 0) - 0.4) < 1e-3, `Node B must be ~$0.40, got ${nodeBView.estimatedMeasuredCostUsd}`);
  assert.ok(Math.abs((vendorNvView.estimatedCostUsd ?? 0) - 0.1) < 1e-3, `NVIDIA vendor must be ~$0.10, got ${vendorNvView.estimatedCostUsd}`);
  assert.ok(Math.abs((vendorApView.estimatedCostUsd ?? 0) - 0.4) < 1e-3, `Apple vendor must be ~$0.40, got ${vendorApView.estimatedCostUsd}`);
  assert.equal(meterAView.dailyTrend.length, 1);
  assert.equal(nodeBView.dailyTrend.length, 1);

  // UtcHourlyHeatmap: future UTC hours vs past unobserved gaps + key-based selection live tariff update
  const heatRep = unwrapReport(
    datedStore.queryReport({
      period: "today",
      nowMs: Date.UTC(2026, 7 - 1, 11, 15, 30, 0),
    }),
  );
  const vmRateLow = buildEnergyViewModel(heatRep, createDefaultTariffConfig(0.1));
  const vmRateHigh = buildEnergyViewModel(heatRep, createDefaultTariffConfig(0.4));
  const todayRowLow = vmRateLow.heatmapRows.find((r) => r.date === "2026-07-11")!;
  assert.ok(todayRowLow);
  // Hour 20Z on 2026-07-11 is strictly after generatedAt 15:30Z -> isFuture: true, isGap: false
  const futureCell = resolveHeatmapCellByKey(vmRateLow.heatmapRows, "2026-07-11T20")!;
  assert.equal(futureCell.isFuture, true);
  assert.equal(futureCell.isGap, false);
  assert.equal(futureCell.intensity, -2);
  // Hour 05Z on 2026-07-11 is in the past with zero coverage -> isFuture: false, isGap: true
  const gapCell = resolveHeatmapCellByKey(vmRateLow.heatmapRows, "2026-07-11T05")!;
  assert.equal(gapCell.isFuture, false);
  assert.equal(gapCell.isGap, true);
  assert.equal(gapCell.intensity, -1);
  // Hour 12Z has 1 kWh measured -> key-based lookup dynamically updates cost from $0.10 to $0.40 on tariff change
  const measuredLow = resolveHeatmapCellByKey(vmRateLow.heatmapRows, "2026-07-11T12")!;
  const measuredHigh = resolveHeatmapCellByKey(vmRateHigh.heatmapRows, "2026-07-11T12")!;
  assert.equal(measuredLow.isFuture, false);
  assert.equal(measuredLow.isGap, false);
  assert.ok(Math.abs((measuredLow.costUsd ?? 0) - 0.1) < 1e-3);
  assert.ok(Math.abs((measuredHigh.costUsd ?? 0) - 0.4) < 1e-3);

  // Query URL & custom range validation helpers
  assert.equal(
    buildEnergyApiUrl({ period: "7d", vendor: "nvidia" }),
    "/api/energy?period=7d&vendor=nvidia",
  );
  assert.equal(
    buildEnergyApiUrl({
      period: "custom",
      fromDate: "2026-07-01",
      toDate: "2026-07-10",
      vendor: "all",
    }),
    "/api/energy?period=custom&from=2026-07-01&to=2026-07-10",
  );
  assert.equal(
    buildEnergyNodeHref("spark-1", "nvidia"),
    "/node/spark-1?vendor=nvidia",
  );
  assert.equal(buildEnergyNodeHref("spark-1", "all"), "/node/spark-1");
  assert.equal(validateCustomEnergyRange("2026-07-10", "2026-07-01").ok, false);
  assert.equal(validateCustomEnergyRange("2026-01-01", "2026-06-01").ok, false);
  assert.equal(validateCustomEnergyRange("2026-07-01", "2026-07-15").ok, true);
  assert.equal(fmtKwh(null), "—");
  assert.equal(fmtKwh(0), "0.00 kWh");
  assert.equal(fmtEnergyUsd(null), "—");
  assert.equal(fmtEnergyUsd(0), "$0.00");

  // Cross-page daily energy cost lookup & URL builder for /tokens hover
  assert.equal(
    buildTokensEnergyApiUrl({
      range: "7d",
      isVendorFiltered: false,
      bucketDates: ["2026-07-05", "2026-07-11"],
    }),
    "/api/energy?period=7d",
  );
  assert.equal(
    buildTokensEnergyApiUrl({
      range: "30d",
      isVendorFiltered: false,
      bucketDates: ["2026-06-12", "2026-07-11"],
    }),
    "/api/energy?period=30d",
  );
  assert.equal(
    buildTokensEnergyApiUrl({
      range: "all",
      isVendorFiltered: false,
      bucketDates: ["2026-07-01", "2026-07-11"],
    }),
    "/api/energy?period=custom&from=2026-07-01&to=2026-07-11",
  );
  assert.equal(
    buildTokensEnergyApiUrl({
      range: "7d",
      isVendorFiltered: true,
      bucketDates: ["2026-07-05", "2026-07-11"],
    }),
    null,
  );
  assert.equal(
    buildTokensEnergyApiUrl({
      range: "all",
      isVendorFiltered: false,
      bucketDates: [],
    }),
    null,
  );
  assert.equal(
    buildTokensEnergyApiUrl({
      range: "all",
      isVendorFiltered: false,
      bucketDates: ["2026-01-01", "2026-07-11"],
    }),
    null,
  );

  const dailyCostMap = buildDailyEnergyCostMap(datedRep.daily, splitTariff);
  assert.equal(dailyCostMap["2026-07-10"]?.hasMeasuredData, true);
  assert.ok(Math.abs((dailyCostMap["2026-07-10"]?.costUsd ?? 0) - 0.1) < 1e-3);
  assert.equal(dailyCostMap["2026-07-10"]?.ratePerKwh, 0.1);
  assert.equal(dailyCostMap["2026-07-11"]?.hasMeasuredData, true);
  assert.ok(Math.abs((dailyCostMap["2026-07-11"]?.costUsd ?? 0) - 0.4) < 1e-3);
  assert.equal(dailyCostMap["2026-07-11"]?.ratePerKwh, 0.4);

  // Honest null & observed-zero preservation in buildDailyEnergyCostMap
  const gapAndZeroMap = buildDailyEnergyCostMap(
    [
      {
        ...datedRep.daily[0],
        key: "2026-07-08",
        date: "2026-07-08",
        measuredTotalKwh: null,
        coveragePct: 0,
        avgPowerW: null,
      },
      {
        ...datedRep.daily[0],
        key: "2026-07-09",
        date: "2026-07-09",
        measuredTotalKwh: 0,
        coveragePct: 100,
        avgPowerW: 0,
      },
    ],
    createDefaultTariffConfig(0.25),
  );
  assert.equal(gapAndZeroMap["2026-07-08"]?.hasMeasuredData, false);
  assert.equal(gapAndZeroMap["2026-07-08"]?.costUsd, null);
  assert.equal(gapAndZeroMap["2026-07-08"]?.measuredTotalKwh, null);
  assert.equal(gapAndZeroMap["2026-07-09"]?.hasMeasuredData, true);
  assert.equal(gapAndZeroMap["2026-07-09"]?.costUsd, 0);
  assert.equal(gapAndZeroMap["2026-07-09"]?.measuredTotalKwh, 0);

  // View model honors aligned economics & separates estimated allocations
  const vm = buildEnergyViewModel(rep30, schedCfg);
  assert.ok(vm.totalCostUsd !== null && vm.totalCostUsd > 0);
  assert.equal(vm.dailyRows.length, 30);
  // 168 rolling UTC hours ending mid-day (15:30Z) span 8 calendar UTC dates
  assert.equal(vm.heatmapRows.length, 8);

  // Real React SSR + React.StrictMode render of <EnergyPage />, <StackedDailyUsageChart />, and <DailyVolumeChart />
  const esbuildUrl = pathToFileURL(
    path.join(REPO_ROOT, "web/node_modules/esbuild/lib/main.js"),
  ).href;
  const esbuild = (await import(esbuildUrl)) as {
    build: (opts: Record<string, unknown>) => Promise<unknown>;
  };
  const tmpDir = makeTempDir("polydash-energy-ssr-");
  const outFile = path.join(tmpDir, "EnergyPage.ssr.cjs");

  try {
    await esbuild.build({
      stdin: {
        contents: `
          import React from 'react';
          import { renderToStaticMarkup } from 'react-dom/server';
          import { EnergyPage, StackedDailyUsageChart } from './src/pages/EnergyPage.tsx';
          import { DailyVolumeChart } from './src/pages/TokensPage.tsx';
          export function renderEnergyPage(initialReport) {
            return renderToStaticMarkup(
              React.createElement(
                React.StrictMode,
                null,
                React.createElement(EnergyPage, { initialReport }),
              ),
            );
          }
          export function renderStackedDaily(props) {
            return renderToStaticMarkup(
              React.createElement(
                React.StrictMode,
                null,
                React.createElement(StackedDailyUsageChart, props),
              ),
            );
          }
          export function renderTokensDaily(props) {
            return renderToStaticMarkup(
              React.createElement(
                React.StrictMode,
                null,
                React.createElement(DailyVolumeChart, props),
              ),
            );
          }
        `,
        resolveDir: path.join(REPO_ROOT, "web"),
        loader: "tsx",
      },
      outfile: outFile,
      bundle: true,
      platform: "node",
      format: "cjs",
      jsx: "automatic",
      nodePaths: [path.join(REPO_ROOT, "web/node_modules")],
      alias: {
        "@shared": path.join(REPO_ROOT, "shared"),
        "@": path.join(REPO_ROOT, "web/src"),
      },
    });

    const requireFromHere = createRequire(import.meta.url);
    const { renderEnergyPage, renderStackedDaily, renderTokensDaily } = requireFromHere(outFile) as {
      renderEnergyPage: (report: EnergyReportResponse) => string;
      renderStackedDaily: (props: Record<string, unknown>) => string;
      renderTokensDaily: (props: Record<string, unknown>) => string;
    };

    const html = renderEnergyPage(rep30);
    // Live projection strictly separated from measured history
    assert.match(html, /Live Projection/i);
    assert.match(html, /Measured/i);
    // Explicit non-bill disclaimer & hypothetical hosted label
    assert.match(html, /not a utility bill/i);
    assert.match(html, /Hypothetical/i);
    // Non-truncated chart headings rendered cleanly on dedicated lines
    assert.match(html, /Daily Energy by Measurement Source/);
    assert.match(html, /Power vs\. Output Activity/);
    assert.match(html, /Hourly Energy Heatmap \(UTC\)/);
    assert.match(html, /Cumulative Cost Curve/);
    assert.doesNotMatch(
      html,
      /<h[1-6][^>]*truncate[^>]*>Daily Energy by Measurement Source/i,
    );
    assert.doesNotMatch(
      html,
      /<h[1-6][^>]*truncate[^>]*>Power vs\. Output Activity/i,
    );
    // Daily Energy hover readout hint present in default unhovered state
    assert.match(html, /Hover any day for source breakdown, cost &amp; power/);
    // Future UTC hour vs unobserved gap distinction present in heatmap markup
    assert.match(html, /Future UTC hour/);
    assert.match(html, /Unobserved gap/);
    // Interactive drill-down controls & keyboard/touch accessible SVG chart elements
    assert.match(html, /aria-expanded="/i);
    assert.match(html, /tabindex="0"/i);
    assert.match(html, /aria-label="/i);
    // Hourly retention truncation notice visible for 30D period
    assert.match(html, /7.*day/i);

    // StackedDailyUsageChart floating hover popover on a measured day
    const measuredIdx = vm.dailyRows.findIndex((r) => r.hasMeasuredData);
    assert.ok(measuredIdx >= 0, "Expected at least one measured daily row in rep30");
    const hoveredEnergyHtml = renderStackedDaily({
      rows: vm.dailyRows,
      maxKwh: vm.maxDailyKwh,
      initialHoveredIdx: measuredIdx,
    });
    assert.match(hoveredEnergyHtml, /Counter /);
    assert.match(hoveredEnergyHtml, /Int\. /);
    assert.match(hoveredEnergyHtml, /Comp\. /);
    assert.match(hoveredEnergyHtml, /Est\. \$/);
    assert.match(hoveredEnergyHtml, /Coverage /);
    assert.match(hoveredEnergyHtml, /Avg /);

    // StackedDailyUsageChart floating hover popover on an unobserved gap day
    const gapRow = {
      ...vm.dailyRows[0],
      bucket: {
        ...vm.dailyRows[0].bucket,
        date: "2026-07-01",
        key: "2026-07-01",
        measuredTotalKwh: null,
        coveragePct: 0,
        avgPowerW: null,
        coincidentPeakPowerW: null,
        gapCount: 1,
      },
      costUsd: null,
      cumulativeCostUsd: null,
      hasMeasuredData: false,
    };
    const hoveredGapEnergyHtml = renderStackedDaily({
      rows: [gapRow],
      maxKwh: 0,
      initialHoveredIdx: 0,
    });
    assert.match(hoveredGapEnergyHtml, /2026-07-01 UTC · Unobserved gap/);
    assert.match(hoveredGapEnergyHtml, /No measured telemetry recorded/);

    // DailyVolumeChart hover popover in Tokens area showcases BOTH API equiv. and real measured energy cost
    const tokenBuckets = [
      {
        date: "2026-07-10",
        promptTokens: 500_000,
        uncachedPromptTokens: 200_000,
        cachedTokens: 300_000,
        outputTokens: 100_000,
        estimatedCostUsd: 1.25,
        cacheSavingsUsd: 0.3,
        peakDecodeTps: 120,
        peakPrefillTps: 1500,
        peakFleetDecodeTps: 240,
        peakFleetPrefillTps: 2000,
        models: [],
      },
      {
        date: "2026-07-08",
        promptTokens: 100_000,
        uncachedPromptTokens: 100_000,
        cachedTokens: 0,
        outputTokens: 20_000,
        estimatedCostUsd: 0.25,
        cacheSavingsUsd: 0,
        peakDecodeTps: 80,
        peakPrefillTps: 900,
        peakFleetDecodeTps: null,
        peakFleetPrefillTps: null,
        models: [],
      },
    ];
    const mergedEnergyMap = {
      ...dailyCostMap,
      ...gapAndZeroMap,
    };
    const hoveredTokensMeasuredHtml = renderTokensDaily({
      buckets: tokenBuckets,
      range: "7d",
      rangeLabel: "Last 7d",
      dailyEnergyByDate: mergedEnergyMap,
      initialHoveredIdx: 0,
    });
    assert.match(hoveredTokensMeasuredHtml, /API \$1\.25/);
    assert.match(hoveredTokensMeasuredHtml, /Real Cost \$0\.10/);
    assert.match(hoveredTokensMeasuredHtml, /1\.00 kWh/);

    // Unobserved energy day in Tokens hover honestly displays dash + "No energy data" (never $0.00)
    const hoveredTokensGapHtml = renderTokensDaily({
      buckets: tokenBuckets,
      range: "7d",
      rangeLabel: "Last 7d",
      dailyEnergyByDate: mergedEnergyMap,
      initialHoveredIdx: 1,
    });
    assert.match(hoveredTokensGapHtml, /API \$0\.25/);
    assert.match(hoveredTokensGapHtml, /Real Cost —/);
    assert.match(hoveredTokensGapHtml, /No energy data/);

    // Empty state renders cleanly when zero covered history exists
    const emptyStore = new EnergyStore({ readOnly: true });
    const emptyRep = unwrapReport(
      emptyStore.queryReport({ period: "7d", nowMs: demoNow }),
    );
    const emptyHtml = renderEnergyPage(emptyRep);
    assert.match(emptyHtml, /No measured energy/i);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 5. Live Loopback: GET /api/energy Auth Enforcement (POLYDASH_AUTH_READ)
//    & Strict 400 Query Validation
// ---------------------------------------------------------------------------

test("Live GET /api/energy enforces POLYDASH_AUTH_READ, Cache-Control: no-store, and strict 400 query validation", async (t) => {
  if (!(await canLoopbackConnect())) {
    t.skip(
      "Loopback TCP connect blocked by sandbox; re-run outside sandbox to execute live GET /api/energy auth tests",
    );
    return;
  }

  const port = await getFreePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  const adminToken = "energy-admin-token-123";
  const readToken = "energy-read-token-456";

  const child = spawn(process.execPath, ["server/index.ts"], {
    cwd: REPO_ROOT,
    env: {
      ...process.env,
      PORT: String(port),
      BIND_HOST: "127.0.0.1",
      POLYDASH_DEMO: "1",
      POLYDASH_TOKEN: adminToken,
      POLYDASH_READ_TOKEN: readToken,
      POLYDASH_AUTH_READ: "1",
    },
    stdio: ["ignore", "pipe", "pipe"],
  });

  try {
    await waitForServer(child, port);

    // Unauthenticated GET /api/energy -> 401
    const unauth = await fetch(`${baseUrl}/api/energy?period=7d`);
    assert.equal(unauth.status, 401);

    // Read-token authenticated GET /api/energy -> 200 with Cache-Control: no-store
    const authHeaders = { Authorization: `Bearer ${readToken}` };
    const okRes = await fetch(`${baseUrl}/api/energy?period=7d&vendor=nvidia`, {
      headers: authHeaders,
    });
    assert.equal(okRes.status, 200);
    assert.match(okRes.headers.get("cache-control") ?? "", /no-store/i);
    const body = (await okRes.json()) as EnergyReportResponse;
    assert.equal(body.period, "7d");
    assert.equal(body.vendor, "nvidia");
    assert.equal(body.daily.length, 7);
    assert.ok(body.summary.sources.measuredTotalKwh > 0);

    // Strict 400 validation on invalid query params
    for (const badQs of [
      "period=bogus",
      "period=custom",
      "period=custom&from=2026-07-10&to=2026-07-01",
      "period=custom&from=2026-02-30&to=2026-03-01",
      "period=custom&from=2026-01-01&to=2026-06-01",
      "period=7d&vendor=intel",
    ]) {
      const badRes = await fetch(`${baseUrl}/api/energy?${badQs}`, {
        headers: authHeaders,
      });
      assert.equal(badRes.status, 400, `Expected 400 for /api/energy?${badQs}`);
    }
  } finally {
    await stopServer(child);
  }
});
