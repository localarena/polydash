import assert from "node:assert/strict";
import fs from "node:fs";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import type {
  ClusterSnapshot,
  EngineBackend,
  EngineSnapshot,
  GpuDeviceMetrics,
  NodeConfig,
  NodeSnapshot,
} from "../shared/types.ts";
import {
  buildCollectorDiagnostics,
  diagnoseNodeCollector,
  diagnoseNodePerformance,
  filterCollectorDiagnostics,
} from "../shared/collectorDiagnostics.ts";
import { DgxCollector } from "../server/collectors/dgxCollector.ts";
import { EngineProbe } from "../server/collectors/engineProbe.ts";
import { LuceboxCollector } from "../server/collectors/luceboxCollector.ts";
import { MacCollector } from "../server/collectors/macCollector.ts";
import { createDemoCluster } from "../server/demoFixture.ts";
import {
  WS_OPEN_READY_STATE,
  WsSnapshotBroadcaster,
  type WsClientSocket,
} from "../server/wsStream.ts";
import { filterSnapshotByVendor } from "../web/src/lib/vendorFilter.ts";
import {
  applyHttpSnapshot,
  applyWsMessage,
  createInitialClusterStreamState,
  resetWsConnectionState,
} from "../web/src/lib/wsClientState.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");
const GiB = 1024 ** 3;
const BASE_TS = Date.UTC(2026, 6, 25, 14, 0, 0);

function makeEngine(
  nodeId: string,
  overrides: Partial<EngineSnapshot> = {},
): EngineSnapshot {
  const model = overrides.model ?? "Qwen3-32B";
  return {
    id: overrides.id ?? `${nodeId}:vllm:8000`,
    nodeId,
    port: overrides.port ?? 8000,
    endpoint: overrides.endpoint ?? "http://192.0.2.11:8000",
    bindAddress: "0.0.0.0",
    via: "direct",
    backend: overrides.backend ?? "vllm",
    version: null,
    role: "standalone",
    peerNodeId: null,
    clusterGroup: null,
    tpSize: null,
    status: "online",
    model,
    models: [model],
    contextLength: 32_768,
    modalities: ["text"],
    vision: false,
    drafter: null,
    parallelSlots: 4,
    slots: {
      total: 4,
      running: 1,
      waiting: 0,
      prefilling: 0,
      decoding: 1,
      idle: 3,
    },
    decodeTps: 85,
    prefillTps: 700,
    cachedPrefillTps: null,
    kvCachePct: 22,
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
    promptTokensTotal: 10_000,
    cachedTokensTotal: 2_000,
    outputTokensTotal: 4_000,
    activeRequests: 1,
    deviceMemBytes: null,
    deviceMemPeakBytes: null,
    uptimeSec: 600,
    ...overrides,
  };
}

function makeDevice(
  index: number,
  overrides: Partial<GpuDeviceMetrics> = {},
): GpuDeviceMetrics {
  return {
    index,
    name: `NVIDIA GPU ${index}`,
    utilPct: 60,
    memUtilPct: 50,
    tempC: 64,
    powerW: 120,
    powerLimitW: 250,
    smClockMhz: 2100,
    maxSmClockMhz: 2400,
    graphicsClockMhz: 2100,
    pstate: "P0",
    throttling: false,
    throttleReasons: [],
    vramTotalBytes: 80 * GiB,
    vramUsedBytes: 40 * GiB,
    vramFreeBytes: 40 * GiB,
    ...overrides,
  };
}

function makeNode(
  id: string,
  platform: NodeConfig["platform"],
  overrides: Partial<NodeSnapshot> = {},
): NodeSnapshot {
  const gpuName =
    platform === "apple-silicon"
      ? "Apple M3 Ultra GPU"
      : platform === "lucebox"
        ? "AMD Radeon AI PRO R9700"
        : "NVIDIA GB10";

  return {
    id,
    name: overrides.name ?? id,
    platform,
    host: overrides.host ?? "192.0.2.10",
    status: "online",
    role: "standalone",
    peerNodeId: null,
    clusterGroup: null,
    tpSize: null,
    lastSeenTs: BASE_TS,
    sampleSeq: 5,
    observedAt: BASE_TS,
    stale: false,
    initializing: false,
    collectorSource:
      platform === "apple-silicon"
        ? "mactop"
        : platform === "lucebox"
          ? "amdgpu-sysfs"
          : "nvidia-smi",
    pollLatencyMs: 32,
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
      lanIp: "192.0.2.10",
      tailscaleIp: null,
      ringIp: null,
      totalMemoryBytes: 128 * GiB,
    },
    gpu: {
      name: gpuName,
      utilPct: 45,
      memUtilPct: 40,
      tempC: 58,
      powerW: 90,
      powerAvgW: 90,
      powerLimitW: 140,
      smClockMhz: 2100,
      maxSmClockMhz: platform === "apple-silicon" ? null : 2400,
      graphicsClockMhz: 2100,
      pstate: "P0",
      throttleReasons: [],
      throttling: false,
      pcie: null,
      vramTotalBytes: 128 * GiB,
      vramUsedBytes: 40 * GiB,
      vramFreeBytes: 88 * GiB,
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
    engines: [],
    containers: [],
    listeningPorts: [],
    alerts: [],
    unavailable: [],
    recentHistory: [],
    ...overrides,
  };
}

function makeSnapshot(
  nodes: NodeSnapshot[],
  now = BASE_TS,
  pollIntervalMs = 2500,
): ClusterSnapshot {
  return {
    version: "0.1.0-test",
    generatedAt: now,
    pollIntervalMs,
    summary: {
      nodesOnline: nodes.filter((n) => n.status === "online").length,
      nodesTotal: nodes.length,
      enginesOnline: nodes.reduce((s, n) => s + n.engines.length, 0),
      totalDecodeTps: 0,
      totalPrefillTps: 0,
      totalPowerW: null,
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
    nodes,
    topology: { links: [], tpGroups: [] },
    alerts: [],
    tokenTotals: [],
    activity: [],
  };
}

class MockWsSocket implements WsClientSocket {
  readyState: number = WS_OPEN_READY_STATE;
  bufferedAmount = 0;
  sent: string[] = [];

  send(data: string, cb?: (err?: Error) => void): void {
    this.sent.push(data);
    cb?.();
  }

  lastMessage(): unknown {
    assert.ok(this.sent.length > 0);
    return JSON.parse(this.sent[this.sent.length - 1]);
  }
}

// ---------------------------------------------------------------------------
// 1. All Diagnostic States, Capability Limits vs. Faults, Ordering & Demo
// ---------------------------------------------------------------------------

test("Collector diagnostics differentiates all states, keeps static capability limits non-affected, sorts affected-first, and matches DemoCluster", () => {
  const now = BASE_TS + 2_000;

  // Normal healthy Spark with static GB10 capability limits (must NOT be marked affected!)
  const sparkLimited = makeNode("spark-gb10", "dgx-spark", {
    name: "Spark GB10",
    unavailable: [
      { metric: "gpu.vramTotalBytes", reason: "Unified memory" },
      { metric: "gpu.powerLimitW", reason: "Not supported" },
    ],
  });

  // Normal healthy Apple Silicon with mactop + standard OS capability limits
  const macHealthy = makeNode("studio-1", "apple-silicon", {
    name: "Mac Studio 1",
    metricsSource: "mactop",
    collectorSource: "mactop",
    metricsAgeMs: 400,
    unavailable: [
      { metric: "gpu.vramTotalBytes", reason: "Unified memory" },
      { metric: "gpu.processes[].gpuMemMiB", reason: "Not exposed" },
    ],
  });

  // Healthy HTTP LuceBox with static hardware limitations (must NOT be marked affected!)
  const luceHttpHealthy = makeNode("luce-http", "lucebox", {
    name: "LuceBox HTTP",
    collectorSource: "lucebox-http",
    gpu: null,
    cpu: null,
    memory: null,
    unavailable: [
      { metric: "gpu", reason: "HTTP-only appliance" },
      { metric: "cpu", reason: "HTTP-only appliance" },
    ],
  });

  // Booting node with Mac default metricsSource="fallback" -> MUST be 'initializing', NOT 'native-fallback'
  const macBoot = makeNode("mac-boot", "apple-silicon", {
    name: "Mac Boot",
    status: "offline",
    initializing: true,
    sampleSeq: 0,
    observedAt: null,
    lastSeenTs: null,
    metricsSource: "fallback",
    collectorSource: "unknown",
    pollLatencyMs: null,
    error: "Initializing...",
  });

  // Never-successful offline Mac with metricsSource="fallback" -> MUST stay source="unknown", NOT 'native-fallback'
  const macNeverOnline = makeNode("mac-dead", "apple-silicon", {
    name: "Mac Dead",
    status: "offline",
    initializing: false,
    sampleSeq: 0,
    observedAt: null,
    lastSeenTs: null,
    metricsSource: "fallback",
    collectorSource: "unknown",
    pollLatencyMs: null,
    error: "ssh connect ECONNREFUSED 192.0.2.88",
  });

  // Previously-online offline Spark -> neutral wording + last-known source & age
  const sparkOffline = makeNode("spark-down", "dgx-spark", {
    name: "Spark Down",
    status: "offline",
    sampleSeq: 4,
    observedAt: now - 45_000,
    lastSeenTs: now - 45_000,
    collectorSource: "nvidia-smi",
    error: "SSH exit 255",
  });

  // Delayed / stale Spark -> last-known source & age
  const sparkDelayed = makeNode("spark-slow", "dgx-spark", {
    name: "Spark Slow",
    status: "online",
    stale: true,
    observedAt: now - 18_000,
    lastSeenTs: now - 18_000,
    collectorSource: "nvidia-smi",
    pollLatencyMs: 6400,
  });

  // Online Mac using native fallback (deduplicates mactop from missingMetrics)
  const macFallback = makeNode("mac-fb", "apple-silicon", {
    name: "Mac Fallback",
    metricsSource: "fallback",
    collectorSource: "macos-fallback",
    unavailable: [
      { metric: "mactop", reason: "mactop missing" },
      { metric: "ane", reason: "requires mactop" },
    ],
  });

  // Online node with auth-gated engine
  const sparkRestricted = makeNode("spark-auth", "dgx-spark", {
    name: "Spark Auth",
    engines: [
      makeEngine("spark-auth", {
        backend: "strata",
        extra: { authRequired: true },
      }),
    ],
  });

  // Ambiguous unknown state: degraded with no specific fault evidence
  const sparkUnknown = makeNode("spark-unk", "dgx-spark", {
    name: "Spark Unknown",
    status: "degraded",
    unavailable: [],
  });

  const snap = makeSnapshot(
    [
      macHealthy,
      sparkLimited,
      luceHttpHealthy,
      sparkUnknown,
      macFallback,
      sparkRestricted,
      macBoot,
      sparkDelayed,
      sparkOffline,
      macNeverOnline,
    ],
    now,
  );

  const summary = buildCollectorDiagnostics(snap, now);
  assert.equal(summary.totalNodes, 10);
  assert.equal(summary.healthyCount, 3, "Healthy nodes with static capability limits must stay healthy");
  assert.equal(summary.affectedCount, 7);
  assert.equal(summary.capabilityLimitedCount, 4, "3 healthy limited + macFallback(ane)");

  // Affected nodes sorted strictly before healthy nodes
  const firstHealthyIdx = summary.nodes.findIndex((n) => !n.affected);
  assert.equal(firstHealthyIdx, 7);
  assert.ok(summary.nodes.slice(0, 7).every((n) => n.affected));
  assert.ok(summary.nodes.slice(7).every((n) => !n.affected && n.primaryState === "healthy"));

  // Check individual classifications
  const byId = new Map(summary.nodes.map((n) => [n.nodeId, n]));

  // Static capability limits are NOT affected
  for (const id of ["spark-gb10", "studio-1", "luce-http"]) {
    const d = byId.get(id)!;
    assert.equal(d.primaryState, "healthy");
    assert.equal(d.affected, false);
    assert.equal(d.hasCapabilityLimits, true);
    assert.ok(d.conditions.includes("unsupported-metric"));
  }

  // Booting Mac -> initializing, source unknown, NOT native-fallback
  const dBoot = byId.get("mac-boot")!;
  assert.equal(dBoot.primaryState, "initializing");
  assert.equal(dBoot.source, "unknown");
  assert.equal(dBoot.conditions.includes("native-fallback"), false);
  assert.equal(dBoot.lastSampleAgeMs, null);

  // Never-successful offline Mac -> offline, source unknown, NOT native-fallback, NOT last-known
  const dDead = byId.get("mac-dead")!;
  assert.equal(dDead.primaryState, "offline");
  assert.equal(dDead.source, "unknown");
  assert.equal(dDead.sourceIsLastKnown, false);
  assert.equal(dDead.sampleAgeIsLastKnown, false);
  assert.equal(dDead.conditions.includes("native-fallback"), false);
  assert.equal(dDead.summaryReason, "Node offline — no recent successful collector sample");

  // Previously-online offline Spark -> last-known source & age, neutral offline copy
  const dOff = byId.get("spark-down")!;
  assert.equal(dOff.primaryState, "offline");
  assert.equal(dOff.source, "nvidia-smi");
  assert.equal(dOff.sourceIsLastKnown, true);
  assert.equal(dOff.sampleAgeIsLastKnown, true);
  assert.equal(dOff.lastSampleAgeMs, 45_000);
  assert.equal(dOff.summaryReason, "Node offline — no recent successful collector sample");

  // Delayed Spark -> last-known source & age
  const dDelayed = byId.get("spark-slow")!;
  assert.equal(dDelayed.primaryState, "delayed");
  assert.equal(dDelayed.freshness, "delayed");
  assert.equal(dDelayed.sourceIsLastKnown, true);
  assert.equal(dDelayed.sampleAgeIsLastKnown, true);
  assert.equal(dDelayed.pollLatencyMs, 6400);

  // Native fallback Mac -> deduplicates mactop entry, retains ane
  const dFb = byId.get("mac-fb")!;
  assert.equal(dFb.primaryState, "native-fallback");
  assert.equal(dFb.source, "macos-fallback");
  assert.equal(dFb.missingMetrics.some((m) => m.key === "mactop"), false);
  assert.equal(dFb.missingMetrics.some((m) => m.key === "ane"), true);

  // Restricted endpoint
  const dAuth = byId.get("spark-auth")!;
  assert.equal(dAuth.primaryState, "restricted-endpoint");
  assert.equal(dAuth.restrictedEngineCount, 1);
  assert.deepEqual(dAuth.restrictedBackends, ["Strata"]);
  assert.equal(dAuth.nodePath, "/node/spark-auth");

  // Ambiguous unknown
  const dUnk = byId.get("spark-unk")!;
  assert.equal(dUnk.primaryState, "unknown");
  assert.equal(dUnk.affected, true);

  // Filter helpers preserve affected-first order & retain healthy access
  assert.equal(filterCollectorDiagnostics(summary.nodes, "all").length, 10);
  assert.equal(filterCollectorDiagnostics(summary.nodes, "affected").length, 7);
  assert.equal(filterCollectorDiagnostics(summary.nodes, "healthy").length, 3);
  assert.equal(filterCollectorDiagnostics(summary.nodes, "unsupported-metric").length, 4);
  assert.equal(filterCollectorDiagnostics(summary.nodes, "offline").length, 2);
  assert.equal(filterCollectorDiagnostics(summary.nodes, "restricted-endpoint").length, 1);

  // DemoCluster starts at sampleSeq >= 1 with explicit collectorSource and 6 healthy nodes
  const { clusterManager } = createDemoCluster();
  const demoSnap = clusterManager.getLastSnapshot();
  for (const n of demoSnap.nodes) {
    assert.ok((n.sampleSeq ?? 0) >= 1, `Demo node ${n.id} must have sampleSeq >= 1`);
    assert.ok(
      n.collectorSource === "nvidia-smi" || n.collectorSource === "mactop",
      `Demo node ${n.id} must set explicit collectorSource`,
    );
  }
  const demoDiag = buildCollectorDiagnostics(demoSnap, demoSnap.generatedAt);
  assert.equal(demoDiag.totalNodes, 6);
  assert.equal(demoDiag.affectedCount, 0);
  assert.equal(demoDiag.healthyCount, 6);
});

// ---------------------------------------------------------------------------
// 2. Evidence-Based GPU Throttling + Clocks (Multi-GPU Same-Device, Idle/Util
//    Suppression, Aged Cached mactop, Stale & Recovering Transitions)
// ---------------------------------------------------------------------------

test("Performance diagnosis enforces per-device same-GPU clocks, idle/util suppression, aged cached mactop staleness, and recovering transitions", () => {
  const now = BASE_TS + 1_000;

  // 1. Multi-GPU mismatch: GPU 0 throttled WITHOUT clocks + GPU 1 unthrottled WITH clocks -> MUST return null!
  const mismatchNode = makeNode("multi-mismatch", "linux-gpu", {
    gpu: {
      ...makeNode("x", "linux-gpu").gpu!,
      throttling: true,
      throttleReasons: ["hw_thermal_slowdown"],
      smClockMhz: 2200,
      maxSmClockMhz: 2400,
      devices: [
        makeDevice(0, {
          throttling: true,
          throttleReasons: ["hw_thermal_slowdown"],
          smClockMhz: null,
          graphicsClockMhz: null,
        }),
        makeDevice(1, {
          throttling: false,
          throttleReasons: [],
          smClockMhz: 2200,
          maxSmClockMhz: 2400,
        }),
      ],
    },
  });
  assert.equal(
    diagnoseNodePerformance(mismatchNode, now),
    null,
    "Must NEVER combine GPU 0 throttling with GPU 1 clocks",
  );

  // 2. Multi-GPU valid same-device match: GPU 1 has BOTH active throttling AND live clock -> uses GPU 1's clock & index!
  const multiMatchNode = makeNode("multi-match", "linux-gpu", {
    gpu: {
      ...makeNode("x", "linux-gpu").gpu!,
      throttling: true,
      devices: [
        makeDevice(0, { throttling: false, smClockMhz: 2300 }),
        makeDevice(1, {
          throttling: true,
          throttleReasons: ["hw_thermal_slowdown"],
          utilPct: 88,
          pstate: "P0",
          smClockMhz: 1320,
          maxSmClockMhz: 2400,
        }),
      ],
    },
  });
  const multiDiag = diagnoseNodePerformance(multiMatchNode, now);
  assert.ok(multiDiag);
  assert.equal(multiDiag.deviceIndex, 1);
  assert.equal(multiDiag.clockMhz, 1320);
  assert.equal(multiDiag.maxClockMhz, 2400);
  assert.equal(multiDiag.clockPctOfMax, 55);
  assert.deepEqual(multiDiag.reasons, ["hardware thermal slowdown"]);
  assert.match(multiDiag.summary, /GPU 1 throttling at 1320 MHz \(55% of 2400 MHz max\)/);

  // 3. Idle & app-clock suppression (same GPU): idle sw_power_cap suppressed, active P0 sw_power_cap surfaces power context
  const idlePowerCap = makeNode("idle-cap", "dgx-spark", {
    gpu: {
      ...makeNode("x", "dgx-spark").gpu!,
      throttling: true,
      throttleReasons: ["sw_power_cap"],
      utilPct: 5,
      pstate: "P8",
      smClockMhz: 420,
    },
  });
  assert.equal(diagnoseNodePerformance(idlePowerCap, now), null);

  const appClocksOnly = makeNode("app-clk", "dgx-spark", {
    gpu: {
      ...makeNode("x", "dgx-spark").gpu!,
      throttling: true,
      throttleReasons: ["applications_clocks_setting", "gpu_idle"],
      utilPct: 90,
      pstate: "P0",
      smClockMhz: 1800,
    },
  });
  assert.equal(diagnoseNodePerformance(appClocksOnly, now), null);

  const activePowerCap = makeNode("active-cap", "dgx-spark", {
    gpu: {
      ...makeNode("x", "dgx-spark").gpu!,
      throttling: true,
      throttleReasons: ["sw_power_cap"],
      utilPct: 92,
      pstate: "P0",
      smClockMhz: 1680,
      maxSmClockMhz: 2400,
      powerW: 140,
      powerLimitW: 140,
    },
  });
  const capDiag = diagnoseNodePerformance(activePowerCap, now);
  assert.ok(capDiag);
  assert.deepEqual(capDiag.reasons, ["power cap"]);
  assert.match(capDiag.explanation, /140W \/ 140W limit/);

  // 4. GPU utilization alone (100% util, low clock, throttling=false) -> MUST NOT infer a diagnosis!
  const utilOnly = makeNode("util-only", "dgx-spark", {
    gpu: {
      ...makeNode("x", "dgx-spark").gpu!,
      utilPct: 100,
      throttling: false,
      throttleReasons: [],
      smClockMhz: 600,
      maxSmClockMhz: 2400,
    },
  });
  assert.equal(diagnoseNodePerformance(utilOnly, now), null);

  // 5. Stale / streamStale / offline / initializing strictly suppress performance diagnosis
  assert.equal(diagnoseNodePerformance(activePowerCap, now, 2500, { streamStale: true }), null);
  assert.equal(diagnoseNodePerformance(activePowerCap, BASE_TS + 25_000, 2500), null);
  assert.equal(
    diagnoseNodePerformance({ ...activePowerCap, stale: true }, now, 2500),
    null,
  );
  assert.equal(
    diagnoseNodePerformance({ ...activePowerCap, status: "offline" }, now, 2500),
    null,
  );

  // 6. Apple Silicon thermal throttling + aged cached mactop (`metricsAgeMs + (nowMs - observedAt) > threshold`)
  const macThrottled = makeNode("mac-hot", "apple-silicon", {
    metricsSource: "mactop",
    collectorSource: "mactop",
    observedAt: BASE_TS,
    metricsAgeMs: 18_500,
    gpu: {
      ...makeNode("x", "apple-silicon").gpu!,
      throttling: true,
      throttleReasons: ["thermal_serious"],
      smClockMhz: 920,
      maxSmClockMhz: null,
      graphicsClockMhz: 920,
    },
  });
  // Fresh effective mactop age (18500 + 500 = 19000 <= 20000): emits diagnosis without maxSmClockMhz
  const macFreshDiag = diagnoseNodeCollector(macThrottled, BASE_TS + 500, 2500);
  assert.equal(macFreshDiag.primaryState, "healthy");
  assert.equal(macFreshDiag.affected, true, "Fresh actionable throttling marks node affected");
  assert.ok(macFreshDiag.performanceDiagnosis);
  assert.equal(macFreshDiag.performanceDiagnosis.clockMhz, 920);
  assert.equal(macFreshDiag.performanceDiagnosis.maxClockMhz, null);
  assert.deepEqual(macFreshDiag.performanceDiagnosis.reasons, ["serious thermal pressure"]);

  // Aged effective mactop age (18500 + 2500 = 21000 > 20000): classified 'delayed' & diagnosis SUPPRESSED!
  const macAgedDiag = diagnoseNodeCollector(macThrottled, BASE_TS + 2_500, 2500);
  assert.equal(macAgedDiag.primaryState, "delayed");
  assert.equal(macAgedDiag.freshness, "delayed");
  assert.equal(macAgedDiag.effectiveMactopAgeMs, 21_000);
  assert.equal(macAgedDiag.performanceDiagnosis, null);

  // 7. Recovering transition: offline -> fresh online clears offline/last-known flags cleanly
  const recoveringOffline = diagnoseNodeCollector(
    makeNode("rec-1", "dgx-spark", { status: "offline", observedAt: BASE_TS - 30_000 }),
    now,
  );
  assert.equal(recoveringOffline.primaryState, "offline");
  assert.equal(recoveringOffline.sourceIsLastKnown, true);

  const recoveredOnline = diagnoseNodeCollector(
    makeNode("rec-1", "dgx-spark", { status: "online", observedAt: now - 500, stale: false }),
    now,
  );
  assert.equal(recoveredOnline.primaryState, "healthy");
  assert.equal(recoveredOnline.affected, false);
  assert.equal(recoveredOnline.sourceIsLastKnown, false);
  assert.equal(recoveredOnline.sampleAgeIsLastKnown, false);
});

// ---------------------------------------------------------------------------
// 3. Strict Allowlist Redaction (Zero Raw Errors, Commands, Credentials,
//    Response Bodies, or Unrecognized Identifiers)
// ---------------------------------------------------------------------------

test("Collector diagnostics enforces strict allowlists and never echoes raw errors, commands, credentials, response bodies, or unrecognized identifiers", () => {
  const leaks = [
    "192.0.2.99",
    "Command failed",
    "ssh -o BatchMode=yes",
    "super-secret-bearer-999",
    "502 Bad Gateway",
    "custom_secret_metric_xyz",
    "token=abc123",
    "/usr/bin/nvidia-smi",
    "private-custom-engine",
    "internal_secret_throttle_flag",
  ];

  const leakyNode = makeNode("spark-leak", "dgx-spark", {
    status: "online",
    error:
      "Command failed: ssh -o BatchMode=yes ops@192.0.2.99 /usr/bin/nvidia-smi Authorization: Bearer super-secret-bearer-999 <html>502 Bad Gateway</html>",
    unavailable: [
      {
        metric: "custom_secret_metric_xyz",
        reason: "HTTP 500 token=abc123 http://192.0.2.99:8000/metrics",
      },
      {
        metric: "gpu.powerLimitW",
        reason: "raw stderr /usr/bin/nvidia-smi failed",
      },
    ],
    engines: [
      makeEngine("spark-leak", {
        backend: "private-custom-engine" as unknown as EngineBackend,
        extra: { authRequired: true },
      }),
    ],
    gpu: {
      ...makeNode("x", "dgx-spark").gpu!,
      throttling: true,
      throttleReasons: ["hw_thermal_slowdown", "internal_secret_throttle_flag"],
      smClockMhz: 1500,
      maxSmClockMhz: 2400,
    },
  });

  const diag = diagnoseNodeCollector(leakyNode, BASE_TS + 1000, 2500);
  const serialized = JSON.stringify(diag);
  for (const sensitive of leaks) {
    assert.equal(
      serialized.includes(sensitive),
      false,
      `Diagnostic output leaked sensitive text: ${sensitive}`,
    );
  }

  // Unrecognized metric maps to generic allowlisted entry; unrecognized backend maps to "Inference endpoint"
  assert.ok(
    diag.missingMetrics.some(
      (m) => m.key === "other" && m.label === "Additional collector metric",
    ),
  );
  assert.ok(diag.missingMetrics.some((m) => m.key === "gpu.powerLimitW"));
  assert.deepEqual(diag.restrictedBackends, ["Inference endpoint"]);
  assert.deepEqual(diag.performanceDiagnosis?.reasons, ["hardware thermal slowdown"]);
});

// ---------------------------------------------------------------------------
// 4. Replayed HTTP/WS Frames, StrictMode Remounts, Vendor Filter & WS v2 Parity
// ---------------------------------------------------------------------------

test("Replayed HTTP/WS frames and StrictMode reconnects never reset sample age; vendor filters & WS v2 preserve collectorSource exactly", () => {
  const spark = makeNode("spark-1", "dgx-spark", {
    observedAt: BASE_TS,
    lastSeenTs: BASE_TS,
    sampleSeq: 10,
    collectorSource: "nvidia-smi",
  });
  const studio = makeNode("studio-1", "apple-silicon", {
    observedAt: BASE_TS,
    lastSeenTs: BASE_TS,
    sampleSeq: 10,
    collectorSource: "mactop",
  });
  const luce = makeNode("luce-1", "lucebox", {
    observedAt: BASE_TS,
    lastSeenTs: BASE_TS,
    sampleSeq: 10,
    collectorSource: "amdgpu-sysfs",
  });
  const snap1 = makeSnapshot([spark, studio, luce], BASE_TS, 2500);

  // Feed initial snapshot via WS v2 + replay via HTTP + duplicate WS + StrictMode resetWsConnectionState
  const broadcaster = new WsSnapshotBroadcaster<MockWsSocket>({
    getFallbackSnapshot: () => snap1,
    streamId: "diag-replay-stream",
  });
  const v1Sock = new MockWsSocket();
  const v2Sock = new MockWsSocket();
  broadcaster.addClient(v1Sock, 1);
  broadcaster.addClient(v2Sock, 2);

  let client = createInitialClusterStreamState();
  const initRes = applyWsMessage(client, v2Sock.lastMessage(), BASE_TS + 200);
  assert.equal(initRes.accepted, true);
  client = initRes.state;

  // At t = BASE_TS + 2s: fresh (age 2s)
  const dEarly = buildCollectorDiagnostics(client.visibleSnapshot!, BASE_TS + 2_000);
  assert.equal(dEarly.nodes[0].freshness, "fresh");
  assert.equal(dEarly.nodes[0].lastSampleAgeMs, 2_000);

  // Replayed HTTP snapshot & duplicate WS frame at t = BASE_TS + 24s: rejected, sample age STILL advances to 24s -> delayed!
  const httpReplay = applyHttpSnapshot(client, snap1, BASE_TS + 24_000);
  assert.equal(httpReplay.accepted, false);
  assert.equal(httpReplay.freshnessAdvanced, false);

  const wsDup = applyWsMessage(client, v2Sock.lastMessage(), BASE_TS + 24_000);
  assert.equal(wsDup.accepted, false);
  assert.equal(wsDup.freshnessAdvanced, false);

  // Simulate React 19 StrictMode cleanup/remount (resetWsConnectionState) + reconnect receiving same snapshot
  client = resetWsConnectionState(client);
  const remountFull = applyWsMessage(client, v2Sock.lastMessage(), BASE_TS + 25_000);
  assert.equal(remountFull.freshnessAdvanced, false);
  client = remountFull.state;

  const dLate = buildCollectorDiagnostics(client.visibleSnapshot!, BASE_TS + 25_000);
  for (const n of dLate.nodes) {
    assert.equal(n.lastSampleAgeMs, 25_000, "Replayed frames & StrictMode remount must never reset sample age");
    assert.equal(n.primaryState, "delayed");
    assert.equal(n.freshness, "delayed");
  }

  // Vendor filtering isolates diagnostics cleanly per vendor
  const nvDiag = buildCollectorDiagnostics(filterSnapshotByVendor(snap1, "nvidia"), BASE_TS + 1000);
  assert.deepEqual(nvDiag.nodes.map((n) => n.nodeId), ["spark-1"]);
  const appleDiag = buildCollectorDiagnostics(filterSnapshotByVendor(snap1, "apple"), BASE_TS + 1000);
  assert.deepEqual(appleDiag.nodes.map((n) => n.nodeId), ["studio-1"]);
  const amdDiag = buildCollectorDiagnostics(filterSnapshotByVendor(snap1, "amd"), BASE_TS + 1000);
  assert.deepEqual(amdDiag.nodes.map((n) => n.nodeId), ["luce-1"]);

  // WS v2 delta parity across collectorSource changes (mactop -> macos-fallback)
  const snap2 = makeSnapshot(
    [
      { ...spark, observedAt: BASE_TS + 2500, lastSeenTs: BASE_TS + 2500, sampleSeq: 11 },
      {
        ...studio,
        observedAt: BASE_TS + 2500,
        lastSeenTs: BASE_TS + 2500,
        sampleSeq: 11,
        metricsSource: "fallback",
        collectorSource: "macos-fallback",
      },
      { ...luce, observedAt: BASE_TS + 2500, lastSeenTs: BASE_TS + 2500, sampleSeq: 11 },
    ],
    BASE_TS + 2500,
    2500,
  );
  const s1 = applyWsMessage(createInitialClusterStreamState(), v1Sock.lastMessage(), BASE_TS).state;
  const stats = broadcaster.broadcastSnapshot(snap2);
  assert.equal(stats.deltaSent, 1);
  const v1Next = applyWsMessage(s1, v1Sock.lastMessage(), BASE_TS + 2500).state;
  const v2Next = applyWsMessage(client, v2Sock.lastMessage(), BASE_TS + 2500).state;
  assert.deepStrictEqual(v2Next.visibleSnapshot, v1Next.visibleSnapshot);
  assert.equal(
    v2Next.visibleSnapshot?.nodes.find((n) => n.id === "studio-1")?.collectorSource,
    "macos-fallback",
  );
});

// ---------------------------------------------------------------------------
// 5. Real Collectors: Parser-Based collectorSource, Zero New Probes,
//    Never-Successful Offline Handling & Ownership/Cancellation on Swap/Dispose
// ---------------------------------------------------------------------------

test("DgxCollector, MacCollector, and LuceboxCollector derive collectorSource from actual parser evidence with zero new probes and preserve cancellation/ownership", async (t) => {
  let syntheticNow = BASE_TS;
  t.mock.method(Date, "now", () => syntheticNow);

  // --- A. DgxCollector: unknown without GPU output -> nvidia-smi on NVIDIA -> amdgpu-sysfs on AMD; abort on swap/dispose ---
  const dgxProbe = new EngineProbe();
  t.mock.method(dgxProbe, "probeNodeEngines", async () => []);
  let dgxExecCalls = 0;
  let dgxMode: "no-gpu" | "nvidia" | "amd" | "slow-abort" = "no-gpu";
  let abortedSignals = 0;

  const dgxExec = async (
    _script: string,
    _timeoutMs: number,
    kind: "core" | "slow" | "storage-local" | "storage-network",
    signal?: AbortSignal,
  ) => {
    dgxExecCalls += 1;
    if (kind === "storage-local") {
      return {
        stdout: [
          "===MOUNTINFO===",
          "===DF_LOCAL===",
          "===DF_LOCAL_RC===",
          "0",
        ].join("\n"),
        stderr: "",
        code: 0,
        durationMs: 8,
      };
    }
    if (kind === "storage-network") {
      return {
        stdout: ["===DF_NET===", "===DF_NET_RC===", "0"].join("\n"),
        stderr: "",
        code: 0,
        durationMs: 8,
      };
    }
    if (kind === "slow") {
      return {
        stdout: [
          "===STATIC===",
          "HOSTNAME|linux-test",
          "OS|Ubuntu 24.04",
          "KERNEL|6.11.0",
          "ARCH|aarch64",
          "CORES|20",
          "CPU_MODEL|ARM Neoverse",
          "===IPADDR===",
          "===LINKS===",
          "===DOCKER_STATUS===",
          "missing",
          "===DOCKER===",
          "===PORTS===",
        ].join("\n"),
        stderr: "",
        code: 0,
        durationMs: 12,
      };
    }
    if (dgxMode === "slow-abort") {
      return await new Promise<{ stdout: string; stderr: string; code: number; durationMs: number }>((_, reject) => {
        signal?.addEventListener("abort", () => {
          abortedSignals += 1;
          reject(new Error("aborted"));
        });
      });
    }
    const gpuLines =
      dgxMode === "nvidia"
        ? [
            "0, GPU-1111, NVIDIA GB10, 42, 35, 58, 88.5, 88.0, 140.0, 2100, 2400, 2100, P0, 5, 5, 16, 16, 0x0, 131072, 16384, 114688",
          ]
        : [];
    const amdLines =
      dgxMode === "amd"
        ? [
            "AMDGPU|card1|0x7551||48|12000000000|34200000000|0|0|2150Mhz|28000|31000|145000000|1728|2950Mhz|300000000",
          ]
        : [];
    return {
      stdout: [
        "===GPU===",
        ...gpuLines,
        "===GPU_APPS===",
        "===GPU_PROC_ARGS===",
        "===AMD_GPU===",
        ...amdLines,
        "===MEMINFO===",
        "MemTotal:       134217728 kB",
        "MemFree:        100000000 kB",
        "MemAvailable:   110000000 kB",
        "Buffers:          1000000 kB",
        "Cached:          1000000 kB",
        "SwapTotal:              0 kB",
        "SwapFree:               0 kB",
        "===STAT===",
        "cpu  100 0 50 1000 0 0 0 0 0 0",
        "===LOAD===",
        "0.50 0.40 0.30 1/200 1234",
        "===UPTIME===",
        "3600.00 7200.00",
        "===HWMON===",
        "===DF===",
        "===DISKSTATS===",
        "===NETDEV===",
        "===RDMA===",
      ].join("\n"),
      stderr: "",
      code: 0,
      durationMs: 14,
    };
  };

  const dgxCfg: NodeConfig = {
    id: "linux-test",
    name: "Linux Test",
    platform: "linux-gpu",
    host: "192.0.2.31",
    connection: "ssh",
    enabled: true,
    order: 0,
  };
  const dgx = new DgxCollector(dgxCfg, dgxProbe, dgxExec);
  assert.equal(dgx.getLastSnapshot().collectorSource, "unknown");
  assert.equal(dgx.getLastSnapshot().initializing, true);

  // No GPU parser output -> MUST remain "unknown" (never inferred from platform)
  dgxMode = "no-gpu";
  const snapNoGpu = await dgx.poll();
  assert.equal(snapNoGpu.status, "online");
  assert.equal(snapNoGpu.collectorSource, "unknown");
  const callsAfterOnePoll = dgxExecCalls;
  assert.ok(
    callsAfterOnePoll <= 3,
    "Must add zero extra probes (only standard fast + background slow + isolated local storage)",
  );

  // NVIDIA parser succeeds -> "nvidia-smi"
  dgxMode = "nvidia";
  const snapNv = await dgx.poll();
  assert.equal(snapNv.collectorSource, "nvidia-smi");

  // AMD parser succeeds -> "amdgpu-sysfs"
  dgxMode = "amd";
  const snapAmd = await dgx.poll();
  assert.equal(snapAmd.collectorSource, "amdgpu-sysfs");

  // Target swap aborts in-flight poll cleanly
  dgxMode = "slow-abort";
  const inflight = dgx.poll();
  await new Promise((r) => setTimeout(r, 10));
  dgx.updateConfig({ ...dgxCfg, host: "192.0.2.32" });
  await inflight;
  assert.ok(abortedSignals >= 1, "Target swap must abort superseded in-flight poll");
  assert.equal(dgx.getLastSnapshot().collectorSource, "unknown");
  dgx.dispose();

  // --- B. MacCollector: init & never-successful offline stay "unknown" (NOT native-fallback) ---
  const macProbe = new EngineProbe();
  t.mock.method(macProbe, "probeNodeEngines", async () => []);
  let macShouldFail = true;
  const macExec = async (
    _script: string,
    _timeoutMs: number,
    kind: "core" | "mactop" | "slow" | "storage-local" | "storage-network",
  ) => {
    if (macShouldFail) {
      throw new Error("ssh connect ECONNREFUSED 192.0.2.41");
    }
    if (kind === "mactop") {
      throw new Error("mactop: command not found");
    }
    if (kind === "storage-local") {
      return {
        stdout: ["===MOUNT===", "===DF_LOCAL===", "===DF_LOCAL_RC===", "0"].join("\n"),
        stderr: "",
        code: 0,
        durationMs: 8,
      };
    }
    if (kind === "storage-network") {
      return {
        stdout: ["===DF_NET===", "===DF_NET_RC===", "0"].join("\n"),
        stderr: "",
        code: 0,
        durationMs: 8,
      };
    }
    if (kind === "slow") {
      return {
        stdout: [
          "===STATIC===",
          "HOSTNAME|mac-test.local",
          "OS|macOS 15.4",
          "KERNEL|24.4.0",
          "ARCH|arm64",
          "CORES|32",
          "CPU_MODEL|Apple M3 Ultra",
          "MEMSIZE|137438953472",
          "GPU_CORES|80",
          "===PERFLEVELS===",
          "===IFCONFIG===",
          "===ARP===",
          "===LSOF===",
          "===NATIV_PIDS===",
          "===SPLASH_PIDS===",
          "===MTPLX_PIDS===",
          "===DF===",
          "===DOCKER_STATUS===",
          "missing",
          "===DOCKER===",
        ].join("\n"),
        stderr: "",
        code: 0,
        durationMs: 11,
      };
    }
    return {
      stdout: [
        "===VMSTAT===",
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)",
        "Pages free: 100000.",
        "Pages active: 200000.",
        "Pages inactive: 100000.",
        "Pages wired down: 150000.",
        "Pages occupied by compressor: 50000.",
        "===SWAP===",
        "total = 0.00M  used = 0.00M  free = 0.00M",
        "===PRESSURE===",
        "1",
        "===MEMSIZE===",
        String(128 * GiB),
        "===LOAD===",
        "{ 1.20 1.10 0.90 }",
        "===BOOTTIME===",
        `{ sec = ${Math.floor(Date.now() / 1000) - 3600}, usec = 0 }`,
        "===PS===",
        "===PCPU===",
        "===TOPCPU===",
      ].join("\n"),
      stderr: "",
      code: 0,
      durationMs: 15,
    };
  };
  const macCfg: NodeConfig = {
    id: "mac-test",
    name: "Mac Test",
    platform: "apple-silicon",
    host: "192.0.2.41",
    connection: "ssh",
    enabled: true,
    order: 1,
  };
  const macStream: import("../server/collectors/ssh.ts").MactopStreamFactory = (
    _node,
    callbacks,
  ) => {
    if (macShouldFail) {
      callbacks.onExit({ code: 255, signal: null, stderr: "ssh connect ECONNREFUSED 192.0.2.41" });
    } else {
      callbacks.onExit({ code: 127, signal: null, stderr: "" });
    }
    return { stop: () => {} };
  };
  const mac = new MacCollector(macCfg, macProbe, macExec, macStream);
  assert.equal(mac.getLastSnapshot().collectorSource, "unknown");

  // 3 consecutive failures from boot -> offline with collectorSource="unknown" (NOT native-fallback!)
  await mac.poll();
  syntheticNow += 15_000;
  await mac.poll();
  syntheticNow += 15_000;
  const macOffSnap = await mac.poll();
  assert.equal(macOffSnap.status, "offline");
  assert.equal(macOffSnap.collectorSource, "unknown");
  const macOffDiag = diagnoseNodeCollector(macOffSnap, syntheticNow);
  assert.equal(macOffDiag.primaryState, "offline");
  assert.equal(macOffDiag.source, "unknown");
  assert.equal(macOffDiag.conditions.includes("native-fallback"), false);

  // Advance past offline backoff & run successful native fallback poll -> collectorSource="macos-fallback"
  macShouldFail = false;
  syntheticNow += 60_000;
  const macFbSnap = await mac.poll();
  assert.equal(macFbSnap.status, "online");
  assert.equal(macFbSnap.collectorSource, "macos-fallback");
  const macFbDiag = diagnoseNodeCollector(macFbSnap, syntheticNow);
  assert.equal(macFbDiag.primaryState, "native-fallback");
  mac.dispose();

  // --- C. LuceboxCollector: init & never-successful offline -> "unknown"; observed HTTP -> "lucebox-http" (retained last-known on later offline) ---
  let lbOnline = false;
  const lbCfg: NodeConfig = {
    id: "luce-http-test",
    name: "Luce HTTP Test",
    platform: "lucebox",
    host: "192.0.2.50",
    connection: "http",
    apiPort: 8081,
    webUiPort: 7744,
    enabled: true,
    order: 2,
  };
  const lb = new LuceboxCollector(lbCfg, async (_host, port, urlPath) => {
    if (!lbOnline) return null;
    if (port === 7744 && urlPath === "/health") {
      return {
        status: 200,
        contentType: "application/json",
        server: "LuceboxManage/0.1",
        body: JSON.stringify({ ok: true }),
      };
    }
    if (port === 8081 && urlPath === "/health") {
      return {
        status: 200,
        contentType: "application/json",
        server: "LuceboxPrivateAPI/0.1",
        body: JSON.stringify({ status: "ok" }),
      };
    }
    if (port === 8081 && urlPath === "/v1/models") {
      return {
        status: 200,
        contentType: "application/json",
        server: "LuceboxPrivateAPI/0.1",
        body: JSON.stringify({
          object: "list",
          data: [{ id: "Qwen3-32B", object: "model" }],
        }),
      };
    }
    return { status: 404, contentType: "text/plain", server: "", body: "Not Found" };
  });
  assert.equal(lb.getLastSnapshot().collectorSource, "unknown");

  await lb.poll();
  syntheticNow += 15_000;
  await lb.poll();
  syntheticNow += 15_000;
  const lbNeverSnap = await lb.poll();
  assert.equal(lbNeverSnap.status, "offline");
  assert.equal(lbNeverSnap.collectorSource, "unknown");

  lbOnline = true;
  syntheticNow += 60_000;
  const lbOkSnap = await lb.poll();
  assert.equal(lbOkSnap.status, "online");
  assert.equal(lbOkSnap.collectorSource, "lucebox-http");

  lbOnline = false;
  syntheticNow += 5_000;
  await lb.poll();
  syntheticNow += 5_000;
  await lb.poll();
  syntheticNow += 5_000;
  const lbLaterOff = await lb.poll();
  assert.equal(lbLaterOff.status, "offline");
  assert.equal(lbLaterOff.collectorSource, "lucebox-http");
  const lbOffDiag = diagnoseNodeCollector(lbLaterOff, syntheticNow);
  assert.equal(lbOffDiag.primaryState, "offline");
  assert.equal(lbOffDiag.source, "lucebox-http");
  assert.equal(lbOffDiag.sourceIsLastKnown, true);
  lb.dispose();
});

// ---------------------------------------------------------------------------
// 6. Stage 2 Regression Tests for Edge-Case Collector Diagnostics
// ---------------------------------------------------------------------------

test("Stage 2 Finding 1: unexplained missing GPU telemetry on GPU hosts classifies as 'unknown' (affected) even with unrelated capability limits, while legitimate LuceBox HTTP stays non-affected", async (t) => {
  const probe = new EngineProbe();
  t.mock.method(probe, "probeNodeEngines", async () => []);

  let includeGpu = false;
  const dgx = new DgxCollector(
    {
      id: "spark-nogpu",
      name: "Spark NoGPU",
      platform: "dgx-spark",
      host: "192.0.2.61",
      connection: "ssh",
      enabled: true,
      order: 0,
    },
    probe,
    async (_script, _timeoutMs, kind) => {
      if (kind === "slow") {
        return {
          stdout: "===STATIC===\nHOSTNAME|spark-nogpu\nOS|Ubuntu 24.04\n===PORTS===\n",
          stderr: "",
          code: 0,
          durationMs: 10,
        };
      }
      return {
        stdout: [
          "===GPU===",
          ...(includeGpu
            ? [
                "0, GPU-2222, NVIDIA GB10, 20, 15, 52, 65.0, 64.0, 140.0, 2000, 2400, 2000, P0, 5, 5, 16, 16, 0x0, 131072, 16384, 114688",
              ]
            : []),
          "===GPU_APPS===",
          "===GPU_PROC_ARGS===",
          "===AMD_GPU===",
          "===MEMINFO===",
          "MemTotal:       134217728 kB",
          "MemFree:        100000000 kB",
          "MemAvailable:   110000000 kB",
          "===STAT===",
          "cpu  100 0 50 1000 0 0 0 0 0 0",
          "===LOAD===",
          "0.25 0.20 0.15 1/100 1234",
          "===UPTIME===",
          "1800.00 3600.00",
        ].join("\n"),
        stderr: "",
        code: 0,
        durationMs: 12,
      };
    },
  );

  try {
    // Real DgxCollector no-GPU poll -> primaryState: 'unknown', affected: true
    const snapNoGpu = await dgx.poll();
    assert.equal(snapNoGpu.status, "online");
    assert.equal(snapNoGpu.gpu, null);
    assert.equal(snapNoGpu.collectorSource, "unknown");

    const diagNoGpu = diagnoseNodeCollector(snapNoGpu, Date.now());
    assert.equal(diagNoGpu.primaryState, "unknown");
    assert.equal(diagNoGpu.affected, true);
    assert.ok(diagNoGpu.conditions.includes("unknown"));
    assert.equal(diagNoGpu.summaryReason, "GPU telemetry missing — cause unknown");

    // Unrelated capability limits (gpu.vramTotalBytes, docker, ane) MUST NOT mask unexplained missing GPU
    const diagWithUnrelated = diagnoseNodeCollector(
      {
        ...snapNoGpu,
        unavailable: [
          { metric: "gpu.vramTotalBytes", reason: "Unified memory" },
          { metric: "docker", reason: "Not installed" },
          { metric: "ane", reason: "Not applicable" },
        ],
      },
      Date.now(),
    );
    assert.equal(diagWithUnrelated.primaryState, "unknown");
    assert.equal(diagWithUnrelated.affected, true);
    assert.equal(diagWithUnrelated.summaryReason, "GPU telemetry missing — cause unknown");

    // Recovering when GPU parser succeeds -> healthy & non-affected
    includeGpu = true;
    const snapRecovered = await dgx.poll();
    const diagRecovered = diagnoseNodeCollector(snapRecovered, Date.now());
    assert.equal(diagRecovered.primaryState, "healthy");
    assert.equal(diagRecovered.affected, false);
    assert.equal(diagRecovered.source, "nvidia-smi");
  } finally {
    dgx.dispose();
  }

  // Legitimate LuceBox HTTP (collectorSource: 'lucebox-http') AND explicit unavailable 'gpu' stay healthy / non-affected
  const luceHttp = makeNode("luce-http-ok", "lucebox", {
    collectorSource: "lucebox-http",
    gpu: null,
    cpu: null,
    memory: null,
    unavailable: [{ metric: "gpu", reason: "HTTP-only appliance" }],
  });
  const luceDiag = diagnoseNodeCollector(luceHttp, BASE_TS + 1000);
  assert.equal(luceDiag.primaryState, "healthy");
  assert.equal(luceDiag.affected, false);
  assert.equal(luceDiag.hasCapabilityLimits, true);
});

test("Stage 2 Finding 2 & Follow-up #67: conservative legacy source inference, accurate engine.telemetry copy, and 4-way delayed/grace-period wording", () => {
  const now = BASE_TS + 2_000;

  // 1. Legacy LuceBox SSH (webUiUrl + lucebox engine, gpu: null, omitted collectorSource) -> 'unknown', NEVER 'lucebox-http'
  const legacyLuceSsh = makeNode("legacy-luce", "lucebox", {
    collectorSource: undefined,
    webUiUrl: "http://192.0.2.50:7744",
    gpu: null,
    engines: [makeEngine("legacy-luce", { backend: "lucebox" })],
  });
  const legacyLuceDiag = diagnoseNodeCollector(legacyLuceSsh, now);
  assert.equal(legacyLuceDiag.source, "unknown");

  // 2. Legacy linux-gpu with generic GPU name "GPU", devices: [], pstate: null, cudaVersion: null:
  //    driverVersion "amdgpu 6.8", "ROCm 6.4", "unknown", and "570.124" MUST all return "unknown" (NEVER "nvidia-smi"!)
  for (const driverVersion of ["amdgpu 6.8", "ROCm 6.4", "unknown", "570.124"]) {
    const legacyLinux = makeNode(`legacy-${driverVersion}`, "linux-gpu", {
      collectorSource: undefined,
      staticInfo: {
        ...makeNode("x", "linux-gpu").staticInfo,
        driverVersion,
        cudaVersion: null,
        gpuModel: "GPU",
      },
      gpu: {
        ...makeNode("x", "linux-gpu").gpu!,
        name: "GPU",
        pstate: null,
        devices: [],
      },
    });
    const d = diagnoseNodeCollector(legacyLinux, now);
    assert.equal(
      d.source,
      "unknown",
      `Legacy linux-gpu with generic name and driverVersion="${driverVersion}" must return "unknown"`,
    );
  }

  // Affirmative NVIDIA evidence (cudaVersion or P0 pstate or NVIDIA name) -> "nvidia-smi"; affirmative AMD name -> "amdgpu-sysfs"
  const legacyNvByCuda = makeNode("legacy-nv-cuda", "linux-gpu", {
    collectorSource: undefined,
    staticInfo: { ...makeNode("x", "linux-gpu").staticInfo, cudaVersion: "12.8" },
    gpu: { ...makeNode("x", "linux-gpu").gpu!, name: "GPU", pstate: null, devices: [] },
  });
  assert.equal(diagnoseNodeCollector(legacyNvByCuda, now).source, "nvidia-smi");

  const legacyAmdByName = makeNode("legacy-amd-name", "linux-gpu", {
    collectorSource: undefined,
    staticInfo: { ...makeNode("x", "linux-gpu").staticInfo, cudaVersion: null },
    gpu: { ...makeNode("x", "linux-gpu").gpu!, name: "AMD Radeon RX 7900 XTX", pstate: null, devices: [] },
  });
  assert.equal(diagnoseNodeCollector(legacyAmdByName, now).source, "amdgpu-sysfs");

  // 3. engine.telemetry allowlist copy does NOT falsely say "liveness and model status only"
  const engLimited = makeNode("luce-eng-lim", "lucebox", {
    collectorSource: "lucebox-http",
    gpu: null,
    unavailable: [
      { metric: "gpu", reason: "HTTP-only" },
      { metric: "engine.telemetry", reason: "raw" },
    ],
  });
  const engLimDiag = diagnoseNodeCollector(engLimited, now);
  const engEntry = engLimDiag.missingMetrics.find((m) => m.key === "engine.telemetry");
  assert.ok(engEntry);
  assert.equal(/liveness and model status only/i.test(engEntry.reason), false);
  assert.match(engEntry.reason, /Extended KV-cache, slot, or counter telemetry not exposed/i);

  // 4. 4-way delayed wording: explicit stale: true during grace period (<= 20s) MUST NOT claim threshold exceeded!
  const graceStale = makeNode("spark-grace", "dgx-spark", {
    stale: true,
    observedAt: BASE_TS,
    lastSeenTs: BASE_TS,
  });
  const dGrace = diagnoseNodeCollector(graceStale, BASE_TS + 4_000, 2500);
  assert.equal(dGrace.primaryState, "delayed");
  assert.equal(dGrace.summaryReason, "Recent collector poll failed — serving last-known sample");
  assert.equal(/threshold/i.test(dGrace.summaryReason), false);

  const dAgeExceeded = diagnoseNodeCollector(
    makeNode("spark-old", "dgx-spark", { stale: false, observedAt: BASE_TS, lastSeenTs: BASE_TS }),
    BASE_TS + 25_000,
    2500,
  );
  assert.equal(dAgeExceeded.summaryReason, "Last successful sample exceeded freshness threshold");

  const dMactopAged = diagnoseNodeCollector(
    makeNode("mac-aged", "apple-silicon", {
      metricsSource: "mactop",
      collectorSource: "mactop",
      metricsAgeMs: 19_000,
      observedAt: BASE_TS,
      lastSeenTs: BASE_TS,
    }),
    BASE_TS + 2_500,
    2500,
  );
  assert.equal(dMactopAged.summaryReason, "Cached mactop telemetry exceeded freshness threshold");

  const dStreamStale = diagnoseNodeCollector(
    makeNode("spark-fresh", "dgx-spark", { observedAt: BASE_TS, lastSeenTs: BASE_TS }),
    BASE_TS + 1_000,
    2500,
    { streamStale: true },
  );
  assert.equal(dStreamStale.summaryReason, "Dashboard stream stalled — telemetry is not advancing");
});

test("Stage 2 Findings 3 & 4: rendered CollectorHealthPanel SSR markup displays secondary (last-known) conditions, amber Throttled badge, non-duplicated capability limits, vendor hrefs, and bounded rows", async () => {
  const esbuildUrl = pathToFileURL(
    path.join(REPO_ROOT, "web/node_modules/esbuild/lib/main.js"),
  ).href;

  const esbuild = (await import(esbuildUrl)) as {
    build: (opts: Record<string, unknown>) => Promise<unknown>;
  };

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-panel-ssr-"));
  const outFile = path.join(tmpDir, "CollectorHealthPanel.ssr.cjs");

  try {
    await esbuild.build({
      stdin: {
        contents: `
          import React from 'react';
          import { renderToStaticMarkup } from 'react-dom/server';
          import {
            CollectorHealthPanel,
            buildDiagnosticNodeHref,
            DEFAULT_VISIBLE_DIAGNOSTIC_ROWS,
          } from './src/components/CollectorHealthPanel.tsx';
          export { buildDiagnosticNodeHref, DEFAULT_VISIBLE_DIAGNOSTIC_ROWS };
          export function renderPanel(props, strictMode = false) {
            const el = React.createElement(CollectorHealthPanel, props);
            return renderToStaticMarkup(
              strictMode ? React.createElement(React.StrictMode, null, el) : el,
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
    const panelMod = requireFromHere(outFile) as {
      renderPanel: (props: Record<string, unknown>, strictMode?: boolean) => string;
      buildDiagnosticNodeHref: (nodePath: string, vendorFilter?: string) => string;
      DEFAULT_VISIBLE_DIAGNOSTIC_ROWS: number;
    };

    // Finding 4 helper unit checks
    assert.equal(panelMod.buildDiagnosticNodeHref("/node/spark-1", "nvidia"), "/node/spark-1?vendor=nvidia");
    assert.equal(panelMod.buildDiagnosticNodeHref("/node/spark-1", "apple"), "/node/spark-1?vendor=apple");
    assert.equal(panelMod.buildDiagnosticNodeHref("/node/spark-1", "amd"), "/node/spark-1?vendor=amd");
    assert.equal(panelMod.buildDiagnosticNodeHref("/node/spark-1", "all"), "/node/spark-1");
    assert.equal(panelMod.buildDiagnosticNodeHref("/node/spark-1", "bogus"), "/node/spark-1");

    const now = BASE_TS + 2_000;

    // 1. Delayed + restricted-endpoint node (Finding 3A)
    const delayedRestricted = makeNode("spark-1", "dgx-spark", {
      name: "Spark DelayedAuth",
      stale: true,
      observedAt: BASE_TS,
      lastSeenTs: BASE_TS,
      engines: [makeEngine("spark-1", { backend: "strata", extra: { authRequired: true } })],
    });

    // 2. Fresh online throttled-only affected node (Finding 3B)
    const throttledOnly = makeNode("spark-2", "dgx-spark", {
      name: "Spark Throttled",
      gpu: {
        ...makeNode("x", "dgx-spark").gpu!,
        throttling: true,
        throttleReasons: ["hw_thermal_slowdown"],
        smClockMhz: 1440,
        maxSmClockMhz: 2400,
      },
    });

    // 3. Healthy node with 1 capability limit (Finding 3C: reason must appear ONCE)
    const singleCapLimit = makeNode("spark-3", "dgx-spark", {
      name: "Spark SingleLimit",
      unavailable: [{ metric: "gpu.powerLimitW", reason: "raw driver message" }],
    });

    // 5 additional healthy nodes -> 8 total (> DEFAULT_VISIBLE_DIAGNOSTIC_ROWS = 6)
    const extras = [4, 5, 6, 7, 8].map((i) =>
      makeNode(`spark-${i}`, "dgx-spark", { name: `Spark Healthy ${i}` }),
    );

    const snap = makeSnapshot([delayedRestricted, throttledOnly, singleCapLimit, ...extras], now);

    // Render wrapped in React.StrictMode with vendorFilter="nvidia"
    const htmlNvidia = panelMod.renderPanel(
      {
        snapshot: snap,
        nowMs: now,
        vendorFilter: "nvidia",
      },
      true,
    );

    // Finding 3A: Delayed + Restricted node renders BOTH delayed reason AND restricted secondary condition with (last-known)
    assert.match(htmlNvidia, /Recent collector poll failed — serving last-known sample/);
    assert.match(htmlNvidia, /Protected inference endpoint requires API credentials \(Strata\) \(last-known\)/);

    // Finding 3B: Throttled-only affected node renders "Throttled" badge + "Fresh", NOT a green "Healthy" badge!
    const throttledRowStart = htmlNvidia.indexOf("Spark Throttled");
    const nextRowStart = htmlNvidia.indexOf("Spark Healthy 4");
    assert.ok(throttledRowStart > 0 && nextRowStart > throttledRowStart);
    const throttledRowHtml = htmlNvidia.slice(throttledRowStart, nextRowStart);
    assert.match(throttledRowHtml, />Throttled</);
    assert.match(throttledRowHtml, />Fresh</);
    assert.equal(/>Healthy</.test(throttledRowHtml), false, "Throttled-only affected row must NOT render Healthy badge");

    // Finding 4: Rendered <a href> carries ?vendor=nvidia when vendorFilter="nvidia"
    assert.match(htmlNvidia, /href="\/node\/spark-1\?vendor=nvidia"/);
    assert.match(htmlNvidia, /href="\/node\/spark-2\?vendor=nvidia"/);

    // Bounded rows: 8 total -> default 6 visible + "Show all 8" toggle
    assert.equal(panelMod.DEFAULT_VISIBLE_DIAGNOSTIC_ROWS, 6);
    assert.match(htmlNvidia, /Showing 6 of 8 nodes/);
    assert.match(htmlNvidia, /Show all 8/);

    // Finding 3C + Finding 4 with vendorFilter="all" on single-limit node
    const htmlAllSingle = panelMod.renderPanel({
      snapshot: makeSnapshot([singleCapLimit], now),
      nowMs: now,
      vendorFilter: "all",
    });
    assert.match(htmlAllSingle, /href="\/node\/spark-3"/);
    assert.equal(htmlAllSingle.includes("?vendor="), false);
    assert.match(htmlAllSingle, /Collector healthy · 1 capability limit/);
    const occurrences =
      htmlAllSingle.match(/Power limit not exposed by GPU driver/g)?.length ?? 0;
    // Appears once as visible text and once in title="..." attribute (NOT duplicated in summaryReason!)
    assert.equal(
      htmlAllSingle.includes("GPU power limit: Power limit not exposed by GPU driver"),
      false,
      "Single capability limit reason must NOT be duplicated in summaryReason",
    );
    assert.ok(occurrences >= 1 && occurrences <= 2);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
