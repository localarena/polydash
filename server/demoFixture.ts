import type {
  AchievementsReportResponse,
  ActivityEvent,
  ClusterSnapshot,
  ComparisonCohortDimensions,
  ComparisonDailyBucketDisk,
  ComparisonDailyCohortAccumulator,
  ComparisonEnergyUnavailableReason,
  DailyTokenBucket,
  DailyTokenModelStats,
  DisposeResult,
  EngineBackend,
  EngineSnapshot,
  FleetHistoryPoint,
  FleetSummary,
  HistoryPoint,
  LivePricingState,
  NodeConfig,
  NodeModelInventory,
  NodeSnapshot,
  PowerMeterConfig,
  PowerMeterSnapshot,
  RdmaPort,
  TokenSummary,
  TokenTotalRow,
} from "../shared/types.ts";
import {
  FRONTIER_BENCHMARKS,
  matchModelPricingProfile,
  MODEL_PRICING_PROFILES,
} from "../shared/pricing.ts";
import { APP_VERSION } from "../shared/version.ts";
import {
  ENERGY_HOURLY_RETENTION_HOURS,
  ENERGY_MS_PER_DAY,
  ENERGY_MS_PER_HOUR,
  ENERGY_WATT_MS_PER_KWH,
  mergeTimeIntervals,
  parseUtcDateStartMs,
  toUtcDateKey,
} from "../shared/energyAccounting.ts";
import {
  buildComparisonCohortKey,
  createEmptyTtftAccumulator,
} from "../shared/comparisons.ts";
import {
  addPairedSample,
  createEmptyCalibrationState,
} from "../shared/powerCalibration.ts";
import { makeOpaqueFsId } from "../shared/storage.ts";
import { makeOpaqueModelId } from "../shared/modelInventory.ts";
import { ConfigStore, type AppConfig } from "./config.ts";
import { AchievementStore } from "./store/achievementStore.ts";
import { ComparisonStore } from "./store/comparisonStore.ts";
import {
  EnergyStore,
  type QueryEnergyReportOptions,
  type StoredEnergyBucket,
} from "./store/energyStore.ts";
import {
  computeHardwareHash,
  computeMeterBindingHash,
  PowerCalibrationStore,
} from "./store/powerCalibrationStore.ts";
import { buildClusterTopology } from "./store/topologyBuilder.ts";

const GiB = 1024 ** 3;
const TiB = 1024 ** 4;
const MB = 1024 * 1024;
const SHORT_HISTORY_WINDOW_MS = 2 * 60 * 60 * 1000;
const SHORT_HISTORY_MAX_POINTS = 3600;
const LONG_HISTORY_WINDOW_MS = 24 * 60 * 60 * 1000;
const LONG_HISTORY_BUCKET_MS = 5 * 60 * 1000;
const LONG_HISTORY_MAX_POINTS = 320;

const DAY_MS = 24 * 60 * 60 * 1000;

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

function utcDateKey(ts: number): string {
  const d = new Date(ts);
  const y = d.getUTCFullYear();
  const m = String(d.getUTCMonth() + 1).padStart(2, "0");
  const day = String(d.getUTCDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

function computeDemoModelCost(
  model: string,
  uncached: number,
  cached: number,
  output: number,
): { costUsd: number; savingsUsd: number } {
  const profile = matchModelPricingProfile(model);
  const costUsd =
    (uncached / 1_000_000) * profile.inputPer1M +
    (cached / 1_000_000) * profile.cachedInputPer1M +
    (output / 1_000_000) * profile.outputPer1M;
  const savingsUsd =
    (cached / 1_000_000) *
    Math.max(0, profile.inputPer1M - profile.cachedInputPer1M);
  return { costUsd, savingsUsd };
}

function wave(tick: number, phase: number, amp: number): number {
  return Math.sin(tick * 0.35 + phase) * amp;
}

export function buildDemoConfig(): AppConfig {
  const nodes: NodeConfig[] = [
    {
      id: "spark-1",
      name: "DGX Spark 1",
      platform: "dgx-spark",
      host: "spark-1",
      connection: "ssh",
      sshUser: "ops",
      lanIp: "192.0.2.11",
      tailscaleIp: "100.64.0.11",
      ringIp: "10.10.1.1",
      scanModelCaches: true,
      enabled: true,
      order: 0,
      tags: ["dgx", "blackwell", "roce", "tp-head"],
      extraPorts: [8000],
    },
    {
      id: "spark-2",
      name: "DGX Spark 2",
      platform: "dgx-spark",
      host: "spark-2",
      connection: "ssh",
      sshUser: "ops",
      lanIp: "192.0.2.12",
      tailscaleIp: "100.64.0.12",
      ringIp: "10.10.1.2",
      scanModelCaches: true,
      enabled: true,
      order: 1,
      tags: ["dgx", "blackwell", "roce"],
    },
    {
      id: "spark-3",
      name: "DGX Spark 3",
      platform: "dgx-spark",
      host: "spark-3",
      connection: "ssh",
      sshUser: "ops",
      lanIp: "192.0.2.13",
      tailscaleIp: "100.64.0.13",
      ringIp: "10.10.3.2",
      scanModelCaches: true,
      enabled: true,
      order: 2,
      tags: ["dgx", "blackwell", "roce", "hyperflare"],
      extraPorts: [8080],
    },
    {
      id: "spark-4",
      name: "DGX Spark 4",
      platform: "dgx-spark",
      host: "spark-4",
      connection: "ssh",
      sshUser: "ops",
      lanIp: "192.0.2.14",
      tailscaleIp: "100.64.0.14",
      ringIp: "10.10.5.2",
      scanModelCaches: true,
      enabled: true,
      order: 3,
      tags: ["dgx", "blackwell", "roce"],
    },
    {
      id: "studio-1",
      name: "Mac Studio 1",
      platform: "apple-silicon",
      host: "studio-1",
      connection: "ssh",
      lanIp: "192.0.2.21",
      tailscaleIp: "100.64.0.21",
      scanModelCaches: true,
      enabled: true,
      order: 4,
      tags: ["apple-silicon", "m3-ultra", "mlx", "tb5"],
      extraPorts: [8080, 8081],
    },
    {
      id: "mini-ane",
      name: "Mac mini ANE",
      platform: "apple-silicon",
      host: "mini-ane",
      connection: "ssh",
      lanIp: "192.0.2.22",
      tailscaleIp: "100.64.0.22",
      scanModelCaches: true,
      enabled: true,
      order: 5,
      tags: ["apple-silicon", "m6", "ane", "tb5"],
      extraPorts: [8888],
    },
  ];
  const powerMeters: PowerMeterConfig[] = [
    {
      id: "dgx-cluster-plug",
      name: "DGX Cluster Wall Plug",
      type: "meross-lan",
      host: "192.0.2.46",
      nodeIds: ["spark-1", "spark-2", "spark-3", "spark-4"],
      enabled: true,
      notes: "Synthetic RFC 5737 wall power meter covering the 4 DGX Spark nodes.",
    },
  ];
  return {
    pollIntervalMs: 2500,
    nodes,
    powerMeters,
  };
}

function makeSparkRdma(
  leftSubnets: [string, string],
  leftIps: [string, string],
  rightSubnets: [string, string],
  rightIps: [string, string],
  tick: number,
  phase: number,
): RdmaPort[] {
  const rxBase = (1820 + wave(tick, phase, 260)) * MB;
  const txBase = (1760 + wave(tick, phase + 0.9, 240)) * MB;
  return [
    {
      hca: "rocep1s0f0",
      port: 1,
      netdev: "enp1s0f0np0",
      ip: leftIps[0],
      state: "ACTIVE",
      physState: "LinkUp",
      rateGbps: 200,
      linkLayer: "Ethernet",
      mtu: 4096,
      rxBytesPerSec: Math.round(rxBase),
      txBytesPerSec: Math.round(txBase),
      rdmaRxBytesPerSec: Math.round(rxBase * 0.96),
      rdmaTxBytesPerSec: Math.round(txBase * 0.96),
      errors: 0,
      errorDelta: 0,
      peerNodeId: null,
      subnet: leftSubnets[0],
    },
    {
      hca: "rocep1s0f1",
      port: 1,
      netdev: "enp1s0f1np1",
      ip: leftIps[1],
      state: "ACTIVE",
      physState: "LinkUp",
      rateGbps: 200,
      linkLayer: "Ethernet",
      mtu: 4096,
      rxBytesPerSec: Math.round(rxBase * 0.92),
      txBytesPerSec: Math.round(txBase * 0.94),
      rdmaRxBytesPerSec: Math.round(rxBase * 0.9),
      rdmaTxBytesPerSec: Math.round(txBase * 0.91),
      errors: 0,
      errorDelta: 0,
      peerNodeId: null,
      subnet: leftSubnets[1],
    },
    {
      hca: "roceP2p1s0f0",
      port: 1,
      netdev: "enP2p1s0f0np0",
      ip: rightIps[0],
      state: "ACTIVE",
      physState: "LinkUp",
      rateGbps: 200,
      linkLayer: "Ethernet",
      mtu: 4096,
      rxBytesPerSec: Math.round(rxBase * 0.88),
      txBytesPerSec: Math.round(txBase * 0.86),
      rdmaRxBytesPerSec: Math.round(rxBase * 0.85),
      rdmaTxBytesPerSec: Math.round(txBase * 0.83),
      errors: 0,
      errorDelta: 0,
      peerNodeId: null,
      subnet: rightSubnets[0],
    },
    {
      hca: "roceP2p1s0f1",
      port: 1,
      netdev: "enP2p1s0f1np1",
      ip: rightIps[1],
      state: "ACTIVE",
      physState: "LinkUp",
      rateGbps: 200,
      linkLayer: "Ethernet",
      mtu: 4096,
      rxBytesPerSec: Math.round(rxBase * 0.84),
      txBytesPerSec: Math.round(txBase * 0.85),
      rdmaRxBytesPerSec: Math.round(rxBase * 0.82),
      rdmaTxBytesPerSec: Math.round(txBase * 0.83),
      errors: 0,
      errorDelta: 0,
      peerNodeId: null,
      subnet: rightSubnets[1],
    },
  ];
}

function buildSparkNode(
  idx: 1 | 2 | 3 | 4,
  now: number,
  tick: number,
  tokenAcc: { ds41Out: number; ds41Prompt: number; ds41Cached: number; hfOut: number; hfPrompt: number; hfCached: number },
  recentHistory: HistoryPoint[],
): NodeSnapshot {
  const id = `spark-${idx}`;
  const name = `DGX Spark ${idx}`;
  const lanIp = `192.0.2.1${idx}`;
  const tsIp = `100.64.0.1${idx}`;
  const isHead = idx === 1;
  const hasHyperflare = idx === 3;
  const phase = idx * 1.1;

  // Dual-rail 200G RoCEv2 ring:
  // spark-1 <-> spark-2 (10.10.1/2), spark-2 <-> spark-3 (10.10.3/4),
  // spark-3 <-> spark-4 (10.10.5/6), spark-4 <-> spark-1 (10.10.7/8)
  const rdmaMap: Record<1 | 2 | 3 | 4, RdmaPort[]> = {
    1: makeSparkRdma(
      ["10.10.7.0/24", "10.10.8.0/24"],
      ["10.10.7.1", "10.10.8.1"],
      ["10.10.1.0/24", "10.10.2.0/24"],
      ["10.10.1.1", "10.10.2.1"],
      tick,
      phase,
    ),
    2: makeSparkRdma(
      ["10.10.1.0/24", "10.10.2.0/24"],
      ["10.10.1.2", "10.10.2.2"],
      ["10.10.3.0/24", "10.10.4.0/24"],
      ["10.10.3.1", "10.10.4.1"],
      tick,
      phase,
    ),
    3: makeSparkRdma(
      ["10.10.3.0/24", "10.10.4.0/24"],
      ["10.10.3.2", "10.10.4.2"],
      ["10.10.5.0/24", "10.10.6.0/24"],
      ["10.10.5.1", "10.10.6.1"],
      tick,
      phase,
    ),
    4: makeSparkRdma(
      ["10.10.5.0/24", "10.10.6.0/24"],
      ["10.10.5.2", "10.10.6.2"],
      ["10.10.7.0/24", "10.10.8.0/24"],
      ["10.10.7.2", "10.10.8.2"],
      tick,
      phase,
    ),
  };

  const gpuUtil = round1(Math.max(52, Math.min(96, (hasHyperflare ? 84 : 71) + wave(tick, phase, 9))));
  const gpuTemp = round1((hasHyperflare ? 66 : 61) + wave(tick, phase, 2.5));
  const gpuPower = round1((hasHyperflare ? 112 : 94) + wave(tick, phase, 7));
  const totalMem = Math.round(123.2 * GiB);
  const usedMem = Math.round((hasHyperflare ? 102.4 : 88.6) * GiB);
  const availMem = totalMem - usedMem;
  const ds41DecodeTps = round1(142.4 + wave(tick, 0.2, 11.5));
  const ds41PrefillTps = round1(2840 + wave(tick, 0.8, 220));
  const hfDecodeTps = round1(96.8 + wave(tick, 1.4, 8.2));
  const hfPrefillTps = round1(1920 + wave(tick, 1.9, 160));

  const engines: EngineSnapshot[] = [
    {
      id: `${id}:8000:ds41-fast`,
      nodeId: id,
      port: isHead ? 8000 : null,
      endpoint: isHead ? `http://${lanIp}:8000` : null,
      bindAddress: isHead ? "0.0.0.0" : null,
      via: isHead ? "direct" : "process",
      backend: "ds41-fast",
      version: "0.9.4",
      role: isHead ? "head" : "follower",
      peerNodeId: isHead ? null : "spark-1",
      clusterGroup: "ds41-tp4",
      tpSize: 4,
      status: "online",
      model: "DeepSeek-V4.1-Flash",
      models: ["DeepSeek-V4.1-Flash"],
      activeModels: isHead ? ["DeepSeek-V4.1-Flash"] : [],
      currentlyActiveModels: isHead ? ["DeepSeek-V4.1-Flash"] : [],
      residentModels: ["DeepSeek-V4.1-Flash"],
      contextLength: 131072,
      modalities: ["text"],
      vision: false,
      drafter: true,
      parallelSlots: 64,
      slots: {
        total: 64,
        running: isHead ? 3 : null,
        waiting: isHead ? 0 : null,
        prefilling: isHead ? 1 : null,
        decoding: isHead ? 2 : null,
        idle: isHead ? 61 : null,
      },
      decodeTps: isHead ? ds41DecodeTps : null,
      prefillTps: isHead ? ds41PrefillTps : null,
      cachedPrefillTps: isHead ? round1(ds41PrefillTps * 3.4) : null,
      kvCachePct: isHead ? round1(38.4 + wave(tick, 0.4, 3.2)) : null,
      kvCacheUsedBytes: isHead ? Math.round(14.8 * GiB) : null,
      kvCacheTotalBytes: isHead ? Math.round(38.5 * GiB) : null,
      kvPagesTotal: isHead ? 8192 : null,
      kvPagesFree: isHead ? 5040 : null,
      kvPagesCached: isHead ? 2410 : null,
      prefixCacheHitPct: isHead ? round1(76.2 + wave(tick, 0.7, 2.4)) : null,
      mtpDraftedTotal: isHead ? 428000 + tick * 64 : null,
      mtpAcceptedTotal: isHead ? 351000 + tick * 53 : null,
      mtpAcceptPct: isHead ? 82.1 : null,
      ttftMedianSec: isHead ? 0.14 : null,
      ttftP95Sec: isHead ? 0.31 : null,
      tpotMedianSec: isHead ? 0.007 : null,
      promptTokensTotal: isHead ? tokenAcc.ds41Prompt : null,
      cachedTokensTotal: isHead ? tokenAcc.ds41Cached : null,
      outputTokensTotal: isHead ? tokenAcc.ds41Out : null,
      promptIncludesCached: true,
      activeRequests: isHead ? 3 : null,
      deviceMemBytes: Math.round(76.2 * GiB),
      deviceMemPeakBytes: Math.round(81.5 * GiB),
      uptimeSec: 184200 + tick * 3,
      httpReachable: isHead ? true : undefined,
      directHttpReachable: isHead ? true : false,
      containerName: isHead ? "ds41-fast-head" : `ds41-fast-worker-${idx}`,
    },
  ];

  if (hasHyperflare) {
    engines.push({
      id: `${id}:8080:hyperflare`,
      nodeId: id,
      port: 8080,
      endpoint: `http://${lanIp}:8080`,
      bindAddress: "0.0.0.0",
      via: "direct",
      backend: "hyperflare",
      version: "0.4.2",
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: 1,
      status: "online",
      model: "Qwen3.5-35B-A3B",
      models: ["Qwen3.5-35B-A3B"],
      activeModels: ["Qwen3.5-35B-A3B"],
      currentlyActiveModels: ["Qwen3.5-35B-A3B"],
      residentModels: ["Qwen3.5-35B-A3B"],
      contextLength: 65536,
      modalities: ["text"],
      vision: false,
      drafter: false,
      parallelSlots: 16,
      slots: {
        total: 16,
        running: 2,
        waiting: 0,
        prefilling: 0,
        decoding: 2,
        idle: 14,
      },
      decodeTps: hfDecodeTps,
      prefillTps: hfPrefillTps,
      cachedPrefillTps: round1(hfPrefillTps * 2.8),
      kvCachePct: round1(29.5 + wave(tick, 1.3, 2.5)),
      kvCacheUsedBytes: Math.round(4.1 * GiB),
      kvCacheTotalBytes: Math.round(14.0 * GiB),
      kvPagesTotal: 4096,
      kvPagesFree: 2888,
      kvPagesCached: 940,
      prefixCacheHitPct: round1(74.0 + wave(tick, 1.1, 2.1)),
      mtpDraftedTotal: null,
      mtpAcceptedTotal: null,
      mtpAcceptPct: null,
      ttftMedianSec: 0.09,
      ttftP95Sec: 0.21,
      tpotMedianSec: 0.01,
      promptTokensTotal: tokenAcc.hfPrompt,
      cachedTokensTotal: tokenAcc.hfCached,
      outputTokensTotal: tokenAcc.hfOut,
      promptIncludesCached: false,
      activeRequests: 2,
      deviceMemBytes: Math.round(21.4 * GiB),
      deviceMemPeakBytes: Math.round(23.0 * GiB),
      uptimeSec: 91200 + tick * 3,
      httpReachable: true,
      directHttpReachable: true,
      containerName: "hyperflare-qwen35",
    });
  }

  const storageTotal = Math.round(3.66 * TiB);
  const storageUsed = Math.round((1.52 + idx * 0.14) * TiB);
  const scratchTotal = Math.round(1.82 * TiB);
  const scratchUsed = Math.round((0.54 + idx * 0.09) * TiB);

  return {
    id,
    name,
    platform: "dgx-spark",
    host: id,
    status: "online",
    role: isHead ? "head" : "follower",
    peerNodeId: isHead ? null : "spark-1",
    clusterGroup: "ds41-tp4",
    tpSize: 4,
    lastSeenTs: now,
    sampleSeq: tick + 1,
    observedAt: now,
    stale: false,
    initializing: false,
    collectorSource: "nvidia-smi",
    pollLatencyMs: 28 + idx * 4,
    error: null,
    uptimeSec: 612400 + tick * 3,
    staticInfo: {
      hostname: id,
      os: "Ubuntu 24.04.2 LTS (DGX OS)",
      kernel: "6.11.0-1012-nvidia",
      arch: "aarch64",
      chipLabel: "NVIDIA GB10 Grace Blackwell",
      cpuModel: "NVIDIA Grace 20-Core ARMv9",
      cpuCores: 20,
      gpuModel: "NVIDIA GB10",
      gpuCoreCount: 6144,
      tflopsFp16: 125,
      driverVersion: "570.124.06",
      cudaVersion: "12.8",
      lanIp,
      tailscaleIp: tsIp,
      ringIp: rdmaMap[idx][2].ip,
      totalMemoryBytes: totalMem,
    },
    gpu: {
      name: "NVIDIA GB10",
      utilPct: gpuUtil,
      memUtilPct: round1((usedMem / totalMem) * 100),
      tempC: gpuTemp,
      powerW: gpuPower,
      powerAvgW: round1(gpuPower - 2.1),
      powerLimitW: 140,
      smClockMhz: 2415,
      maxSmClockMhz: 2520,
      graphicsClockMhz: 2415,
      pstate: "P0",
      throttleReasons: [],
      throttling: false,
      pcie: { gen: 5, maxGen: 5, width: 16, maxWidth: 16 },
      vramTotalBytes: totalMem,
      vramUsedBytes: Math.round(76.2 * GiB),
      vramFreeBytes: availMem,
      dramBandwidthGBs: round1(242 + wave(tick, phase, 14)),
      processes: [
        {
          pid: 4100 + idx * 10,
          name: "ds41-fast",
          gpuMemMiB: 78028,
          rssMiB: 81400,
          command: "ds41-fast --tp 4 --model DeepSeek-V4.1-Flash",
          gpuIndex: 0,
        },
        ...(hasHyperflare
          ? [
              {
                pid: 5210,
                name: "hyperflare-server",
                gpuMemMiB: 21914,
                rssMiB: 22480,
                command: "hyperflare serve --port 8080 Qwen3.5-35B-A3B",
                gpuIndex: 0,
              },
            ]
          : []),
      ],
    },
    memory: {
      unified: true,
      totalBytes: totalMem,
      availableBytes: availMem,
      freeBytes: Math.round(availMem * 0.72),
      usedBytes: usedMem,
      gpuUsedBytes: Math.round((hasHyperflare ? 97.6 : 76.2) * GiB),
      cpuUsedBytes: Math.round(12.4 * GiB),
      cachedBytes: Math.round(9.4 * GiB),
      buffersBytes: Math.round(1.1 * GiB),
      wiredBytes: null,
      compressedBytes: null,
      swapUsedBytes: 0,
      swapTotalBytes: Math.round(8 * GiB),
      pressureLevel: "normal",
    },
    cpu: {
      utilPct: round1(26.4 + wave(tick, phase + 0.5, 6)),
      cores: 20,
      model: "NVIDIA Grace 20-Core ARMv9",
      loadAvg: [4.2, 3.8, 3.5],
      tempC: round1(54 + wave(tick, phase, 2)),
      powerW: round1(24.5 + wave(tick, phase, 2.2)),
      cpuPowerW: round1(24.5 + wave(tick, phase, 2.2)),
      packagePowerW: round1(gpuPower + 24.5),
    },
    ane: null,
    thermals: {
      fans: [{ name: "fan1", label: "Chassis Fan", rpm: 2450 + idx * 60, pct: 46 }],
      sensors: [
        { name: "gpu_die", label: "GB10 Die", category: "gpu", tempC: gpuTemp },
        { name: "soc_pkg", label: "Grace SoC", category: "soc", tempC: round1(54 + wave(tick, phase, 2)) },
        { name: "cx7_nic", label: "ConnectX-7 NIC", category: "nic", tempC: round1(58.5 + idx) },
        { name: "nvme0", label: "NVMe SSD", category: "nvme", tempC: 42 },
      ],
      maxSocTempC: gpuTemp,
      maxNicTempC: round1(58.5 + idx),
      maxNvmeTempC: 42,
    },
    storage: [
      {
        mount: "/",
        device: "/dev/nvme0n1p2",
        fsType: "ext4",
        totalBytes: storageTotal,
        usedBytes: storageUsed,
        availBytes: storageTotal - storageUsed,
        usedPct: round1((storageUsed / storageTotal) * 100),
        scope: "local",
        fsId: makeOpaqueFsId(`demo:${id}:259:2`),
        poolLabel: null,
      },
      ...(idx === 1 || idx === 3
        ? [
            {
              mount: "/mnt/models",
              device: "/dev/nvme1n1p1",
              fsType: "ext4",
              totalBytes: scratchTotal,
              usedBytes: scratchUsed,
              availBytes: scratchTotal - scratchUsed,
              usedPct: round1((scratchUsed / scratchTotal) * 100),
              scope: "local" as const,
              fsId: makeOpaqueFsId(`demo:${id}:259:5`),
              poolLabel: null,
            },
          ]
        : []),
    ],
    storageObservation: {
      localObservedAt: now,
      localSeq: tick + 1,
      localStatus: "ok",
      networkObservedAt: now,
      networkSeq: 0,
      networkStatus: "none",
    },
    diskIo: [
      {
        device: "nvme0n1",
        readBytesPerSec: Math.round(42 * MB),
        writeBytesPerSec: Math.round(14 * MB),
        readIops: 1120,
        writeIops: 390,
      },
    ],
    network: [
      {
        name: "enP7s7",
        kind: "ethernet",
        state: "up",
        ip: lanIp,
        speedMbps: 10000,
        mtu: 1500,
        rxBytesPerSec: Math.round(18 * MB),
        txBytesPerSec: Math.round(24 * MB),
        rxErrors: 0,
        txErrors: 0,
      },
      {
        name: "tailscale0",
        kind: "tailscale",
        state: "up",
        ip: tsIp,
        speedMbps: null,
        mtu: 1280,
        rxBytesPerSec: Math.round(1.2 * MB),
        txBytesPerSec: Math.round(1.6 * MB),
        rxErrors: 0,
        txErrors: 0,
      },
    ],
    rdma: rdmaMap[idx],
    engines,
    containers: [
      {
        id: `c00${idx}a1b2c3d4`,
        name: isHead ? "ds41-fast-head" : `ds41-fast-worker-${idx}`,
        image: "ghcr.io/polydash-demo/ds41-fast:0.9.4",
        state: "running",
        status: "Up 2 days",
        command: "ds41-fast --tp 4",
        ports: isHead ? "0.0.0.0:8000->8000/tcp" : "",
      },
      ...(hasHyperflare
        ? [
            {
              id: "c003hf987654",
              name: "hyperflare-qwen35",
              image: "ghcr.io/polydash-demo/hyperflare:0.4.2",
              state: "running",
              status: "Up 25 hours",
              command: "hyperflare serve --port 8080",
              ports: "0.0.0.0:8080->8080/tcp",
            },
          ]
        : []),
    ],
    dockerStatus: {
      installed: true,
      running: true,
      version: "28.1.1",
      runningContainers: hasHyperflare ? 2 : 1,
      totalContainers: hasHyperflare ? 3 : 2,
    },
    listeningPorts: [
      ...(isHead ? [{ port: 8000, bind: "0.0.0.0", process: "ds41-fast", pid: 4110 }] : []),
      ...(hasHyperflare ? [{ port: 8080, bind: "0.0.0.0", process: "hyperflare", pid: 5210 }] : []),
    ],
    alerts: [],
    unavailable: [],
    recentHistory,
  };
}

function buildStudioNode(
  now: number,
  tick: number,
  tokenAcc: { mlxOut: number; mlxPrompt: number; mlxCached: number; sushiOut: number; sushiPrompt: number; sushiCached: number },
  recentHistory: HistoryPoint[],
): NodeSnapshot {
  const totalMem = 512 * GiB;
  const usedMem = Math.round(248.4 * GiB);
  const availMem = totalMem - usedMem;
  const gpuUtil = round1(11.4 + wave(tick, 2.2, 2.8)); // <= 15% so demo cluster has a FREE high-RAM Mac node for placement demos!
  const cpuPower = round1(14.2 + wave(tick, 2.4, 1.8));
  const gpuPower = round1(18.6 + wave(tick, 2.1, 3.1));
  const dramPower = round1(9.8 + wave(tick, 2.3, 1.2));
  const anePower = 0.0;
  const pkgPower = round1(cpuPower + gpuPower + dramPower + anePower);

  const rootTotal = Math.round(3.64 * TiB);
  const rootUsed = Math.round(1.18 * TiB);
  const modelsTotal = Math.round(7.28 * TiB);
  const modelsUsed = Math.round(3.42 * TiB);

  return {
    id: "studio-1",
    name: "Mac Studio 1",
    platform: "apple-silicon",
    host: "studio-1",
    status: "online",
    role: "standalone",
    peerNodeId: null,
    clusterGroup: null,
    tpSize: null,
    lastSeenTs: now,
    sampleSeq: tick + 1,
    observedAt: now,
    stale: false,
    initializing: false,
    metricsSource: "mactop",
    collectorSource: "mactop",
    metricsAgeMs: 180,
    pollLatencyMs: 22,
    error: null,
    uptimeSec: 1245600 + tick * 3,
    staticInfo: {
      hostname: "studio-1.local",
      os: "macOS 15.4 (24E248)",
      kernel: "Darwin 24.4.0",
      arch: "arm64",
      chipLabel: "Apple M3 Ultra",
      cpuModel: "Apple M3 Ultra (32-Core: 8E + 24P)",
      cpuCores: 32,
      gpuModel: "Apple M3 Ultra 80-Core GPU",
      gpuCoreCount: 80,
      tflopsFp16: 54.2,
      driverVersion: "Metal 3.2",
      cudaVersion: null,
      lanIp: "192.0.2.21",
      tailscaleIp: "100.64.0.21",
      ringIp: "169.254.80.1",
      totalMemoryBytes: totalMem,
    },
    gpu: {
      name: "Apple M3 Ultra 80-Core GPU",
      utilPct: gpuUtil,
      memUtilPct: round1((196 / 512) * 100),
      tempC: round1(44.2 + wave(tick, 2.2, 1.4)),
      powerW: gpuPower,
      powerAvgW: round1(gpuPower - 0.6),
      powerLimitW: 160,
      smClockMhz: 1120,
      maxSmClockMhz: 1398,
      graphicsClockMhz: 1120,
      pstate: "Nominal",
      throttleReasons: [],
      throttling: false,
      pcie: null,
      vramTotalBytes: Math.round(384 * GiB),
      vramUsedBytes: Math.round(196 * GiB),
      vramFreeBytes: Math.round(188 * GiB),
      dramBandwidthGBs: round1(382.5 + wave(tick, 2.2, 24)),
      dramReadGBs: round1(298.4 + wave(tick, 2.2, 18)),
      dramWriteGBs: round1(84.1 + wave(tick, 2.2, 6)),
      dramPowerW: dramPower,
      anePowerW: anePower,
      aneActivePct: 0,
      systemPowerW: pkgPower,
      processes: [
        {
          pid: 1842,
          name: "mlx-serve",
          gpuMemMiB: 142336,
          rssMiB: 145200,
          command: "mlx-serve --port 8080 --metrics Qwen3-235B-A22B-4bit",
        },
        {
          pid: 2104,
          name: "sushi",
          gpuMemMiB: 28672,
          rssMiB: 29400,
          command: "sushi serve --port 8081 Gemma-4-26B-A4B-IT",
        },
      ],
    },
    memory: {
      unified: true,
      totalBytes: totalMem,
      availableBytes: availMem,
      freeBytes: Math.round(availMem * 0.62),
      usedBytes: usedMem,
      gpuUsedBytes: Math.round(196 * GiB),
      cpuUsedBytes: Math.round(52.4 * GiB),
      cachedBytes: Math.round(78.2 * GiB),
      buffersBytes: null,
      wiredBytes: Math.round(212.6 * GiB),
      compressedBytes: Math.round(2.1 * GiB),
      swapUsedBytes: 0,
      swapTotalBytes: Math.round(16 * GiB),
      pressureLevel: "normal",
    },
    cpu: {
      utilPct: round1(16.8 + wave(tick, 2.5, 3.2)),
      cores: 32,
      model: "Apple M3 Ultra",
      loadAvg: [2.8, 2.6, 2.4],
      tempC: round1(43.5 + wave(tick, 2.5, 1.2)),
      powerW: cpuPower,
      cpuPowerW: cpuPower,
      anePowerW: anePower,
      dramPowerW: dramPower,
      packagePowerW: pkgPower,
      clusterUtil: {
        e: round1(22.4 + wave(tick, 2.1, 4)),
        p: round1(14.9 + wave(tick, 2.6, 3)),
      },
      clusterCores: { e: 8, p: 24 },
      clusterFreqMhz: { e: 2140, p: 3420 },
      clusterMaxFreqMhz: { e: 2756, p: 4056 },
    },
    ane: {
      utilPct: 0,
      powerW: 0,
      maxPowerW: 16,
      capableEngine: null,
      activeEngine: null,
      source: "mactop",
    },
    thermals: {
      fans: [
        { name: "fan0", label: "Left Blower", rpm: 1320, pct: 28 },
        { name: "fan1", label: "Right Blower", rpm: 1325, pct: 28 },
      ],
      sensors: [
        { name: "soc_die", label: "M3 Ultra SoC", category: "soc", tempC: round1(44.2 + wave(tick, 2.2, 1.4)) },
        { name: "gpu_die", label: "GPU Cluster", category: "gpu", tempC: round1(44.8 + wave(tick, 2.2, 1.5)) },
        { name: "nvme0", label: "Internal SSD", category: "nvme", tempC: 36 },
      ],
      maxSocTempC: round1(44.8 + wave(tick, 2.2, 1.5)),
      maxNicTempC: null,
      maxNvmeTempC: 36,
      thermalPressure: "Nominal",
    },
    storage: [
      {
        mount: "/System/Volumes/Data",
        device: "/dev/disk3s5",
        fsType: "apfs",
        totalBytes: rootTotal,
        usedBytes: rootUsed,
        availBytes: rootTotal - rootUsed,
        usedPct: round1((rootUsed / rootTotal) * 100),
        scope: "local",
        fsId: makeOpaqueFsId("demo:studio-1:apfs:disk3"),
        poolLabel: null,
      },
      {
        mount: "/Volumes/Models",
        device: "/dev/disk5s1",
        fsType: "apfs",
        totalBytes: modelsTotal,
        usedBytes: modelsUsed,
        availBytes: modelsTotal - modelsUsed,
        usedPct: round1((modelsUsed / modelsTotal) * 100),
        scope: "local",
        fsId: makeOpaqueFsId("demo:studio-1:apfs:disk5"),
        poolLabel: null,
      },
    ],
    storageObservation: {
      localObservedAt: now,
      localSeq: tick + 1,
      localStatus: "ok",
      networkObservedAt: now,
      networkSeq: 0,
      networkStatus: "none",
    },
    diskIo: [
      {
        device: "disk3",
        readBytesPerSec: Math.round(12 * MB),
        writeBytesPerSec: Math.round(4 * MB),
        readIops: 340,
        writeIops: 110,
      },
    ],
    network: [
      {
        name: "en0",
        kind: "ethernet",
        state: "up",
        ip: "192.0.2.21",
        speedMbps: 10000,
        mtu: 1500,
        rxBytesPerSec: Math.round(8.4 * MB),
        txBytesPerSec: Math.round(11.2 * MB),
        rxErrors: 0,
        txErrors: 0,
      },
      {
        name: "utun4",
        kind: "tailscale",
        state: "up",
        ip: "100.64.0.21",
        speedMbps: null,
        mtu: 1280,
        rxBytesPerSec: Math.round(0.4 * MB),
        txBytesPerSec: Math.round(0.6 * MB),
        rxErrors: 0,
        txErrors: 0,
      },
    ],
    rdma: [
      {
        hca: "rdma_en2",
        port: 1,
        netdev: "en2",
        ip: "169.254.80.1",
        state: "ACTIVE",
        physState: "LinkUp",
        rateGbps: 80,
        linkLayer: "Thunderbolt",
        mtu: 4096,
        rxBytesPerSec: Math.round((420 + wave(tick, 2.0, 55)) * MB),
        txBytesPerSec: Math.round((390 + wave(tick, 2.5, 48)) * MB),
        rdmaRxBytesPerSec: Math.round((410 + wave(tick, 2.0, 52)) * MB),
        rdmaTxBytesPerSec: Math.round((380 + wave(tick, 2.5, 45)) * MB),
        errors: 0,
        errorDelta: 0,
        peerNodeId: null,
        subnet: "169.254.80.0/24",
      },
    ],
    engines: [
      {
        id: "studio-1:8080:mlx-serve",
        nodeId: "studio-1",
        port: 8080,
        endpoint: "http://192.0.2.21:8080",
        bindAddress: "0.0.0.0",
        via: "direct",
        backend: "mlx-serve",
        version: "0.8.1",
        role: "standalone",
        peerNodeId: null,
        clusterGroup: null,
        tpSize: 1,
        status: "online",
        model: "Qwen3-235B-A22B-4bit",
        models: ["Qwen3-235B-A22B-4bit"],
        activeModels: [],
        currentlyActiveModels: [],
        residentModels: ["Qwen3-235B-A22B-4bit"],
        perModelTokens: [
          {
            model: "Qwen3-235B-A22B-4bit",
            promptTokens: tokenAcc.mlxPrompt,
            cachedTokens: tokenAcc.mlxCached,
            outputTokens: tokenAcc.mlxOut,
            active: false,
          },
        ],
        contextLength: 131072,
        modalities: ["text"],
        vision: false,
        drafter: false,
        parallelSlots: 8,
        slots: { total: 8, running: 0, waiting: 0, prefilling: 0, decoding: 0, idle: 8 },
        decodeTps: null,
        prefillTps: null,
        cachedPrefillTps: null,
        kvCachePct: 18.2,
        kvCacheUsedBytes: Math.round(9.4 * GiB),
        kvCacheTotalBytes: Math.round(51.6 * GiB),
        kvPagesTotal: null,
        kvPagesFree: null,
        kvPagesCached: null,
        prefixCacheHitPct: 81.4,
        mtpDraftedTotal: null,
        mtpAcceptedTotal: null,
        mtpAcceptPct: null,
        ttftMedianSec: 0.22,
        ttftP95Sec: 0.45,
        tpotMedianSec: 0.019,
        promptTokensTotal: tokenAcc.mlxPrompt,
        cachedTokensTotal: tokenAcc.mlxCached,
        outputTokensTotal: tokenAcc.mlxOut,
        promptIncludesCached: true,
        activeRequests: 0,
        deviceMemBytes: Math.round(139 * GiB),
        deviceMemPeakBytes: Math.round(146 * GiB),
        uptimeSec: 412000 + tick * 3,
        httpReachable: true,
        directHttpReachable: true,
      },
      {
        id: "studio-1:8081:sushi",
        nodeId: "studio-1",
        port: 8081,
        endpoint: "http://192.0.2.21:8081",
        bindAddress: "0.0.0.0",
        via: "direct",
        backend: "sushi",
        version: "0.5.3",
        role: "standalone",
        peerNodeId: null,
        clusterGroup: null,
        tpSize: 1,
        status: "online",
        model: "Gemma-4-26B-A4B-IT",
        models: ["Gemma-4-26B-A4B-IT", "Qwen3-30B-A3B"],
        activeModels: [],
        currentlyActiveModels: [],
        residentModels: ["Gemma-4-26B-A4B-IT"],
        contextLength: 65536,
        modalities: ["text", "vision"],
        vision: true,
        drafter: false,
        parallelSlots: 16,
        slots: { total: 16, running: 0, waiting: 0, prefilling: 0, decoding: 0, idle: 16 },
        decodeTps: null,
        prefillTps: null,
        cachedPrefillTps: null,
        kvCachePct: 6.4,
        kvCacheUsedBytes: Math.round(1.2 * GiB),
        kvCacheTotalBytes: Math.round(18.8 * GiB),
        kvPagesTotal: null,
        kvPagesFree: null,
        kvPagesCached: null,
        prefixCacheHitPct: 64.5,
        mtpDraftedTotal: null,
        mtpAcceptedTotal: null,
        mtpAcceptPct: null,
        ttftMedianSec: 0.08,
        ttftP95Sec: 0.16,
        tpotMedianSec: 0.008,
        promptTokensTotal: tokenAcc.sushiPrompt,
        cachedTokensTotal: tokenAcc.sushiCached,
        outputTokensTotal: tokenAcc.sushiOut,
        promptIncludesCached: true,
        activeRequests: 0,
        deviceMemBytes: Math.round(28 * GiB),
        deviceMemPeakBytes: Math.round(31 * GiB),
        uptimeSec: 185400 + tick * 3,
        httpReachable: true,
        directHttpReachable: true,
      },
    ],
    containers: [],
    dockerStatus: {
      installed: true,
      running: true,
      version: "28.1.1 (OrbStack)",
      runningContainers: 0,
      totalContainers: 2,
    },
    listeningPorts: [
      { port: 8080, bind: "0.0.0.0", process: "mlx-serve", pid: 1842 },
      { port: 8081, bind: "0.0.0.0", process: "sushi", pid: 2104 },
    ],
    alerts: [],
    unavailable: [],
    recentHistory,
    thermalState: "Nominal",
  };
}

function buildMiniAneNode(
  now: number,
  tick: number,
  tokenAcc: { aneOut: number; anePrompt: number; aneCached: number },
  recentHistory: HistoryPoint[],
): NodeSnapshot {
  const totalMem = 64 * GiB;
  const usedMem = Math.round(28.6 * GiB);
  const availMem = totalMem - usedMem;
  const gpuUtil = round1(34.2 + wave(tick, 3.1, 6.5));
  const aneUtil = round1(68.4 + wave(tick, 3.4, 8.2));
  const anePower = round1(14.2 + wave(tick, 3.4, 1.9));
  const cpuPower = round1(9.6 + wave(tick, 3.2, 1.4));
  const gpuPower = round1(12.8 + wave(tick, 3.1, 2.0));
  const dramPower = round1(4.2 + wave(tick, 3.0, 0.5));
  const pkgPower = round1(cpuPower + gpuPower + dramPower + anePower);
  const aneDecodeTps = round1(118.6 + wave(tick, 3.5, 9.4));
  const anePrefillTps = round1(1420 + wave(tick, 3.7, 130));

  const rootTotal = Math.round(1.82 * TiB);
  const rootUsed = Math.round(0.64 * TiB);

  return {
    id: "mini-ane",
    name: "Mac mini ANE",
    platform: "apple-silicon",
    host: "mini-ane",
    status: "online",
    role: "standalone",
    peerNodeId: null,
    clusterGroup: null,
    tpSize: null,
    lastSeenTs: now,
    sampleSeq: tick + 1,
    observedAt: now,
    stale: false,
    initializing: false,
    metricsSource: "mactop",
    collectorSource: "mactop",
    metricsAgeMs: 160,
    pollLatencyMs: 19,
    error: null,
    uptimeSec: 531200 + tick * 3,
    staticInfo: {
      hostname: "mini-ane.local",
      os: "macOS 15.4 (24E248)",
      kernel: "Darwin 24.4.0",
      arch: "arm64",
      chipLabel: "Apple M6",
      cpuModel: "Apple M6 (14-Core: 6E + 4P + 4S)",
      cpuCores: 14,
      gpuModel: "Apple M6 20-Core GPU",
      gpuCoreCount: 20,
      tflopsFp16: 18.4,
      driverVersion: "Metal 4.0",
      cudaVersion: null,
      lanIp: "192.0.2.22",
      tailscaleIp: "100.64.0.22",
      ringIp: "169.254.80.2",
      totalMemoryBytes: totalMem,
    },
    gpu: {
      name: "Apple M6 20-Core GPU",
      utilPct: gpuUtil,
      memUtilPct: round1((14.2 / 64) * 100),
      tempC: round1(51.4 + wave(tick, 3.1, 1.8)),
      powerW: gpuPower,
      powerAvgW: round1(gpuPower - 0.5),
      powerLimitW: 65,
      smClockMhz: 1380,
      maxSmClockMhz: 1580,
      graphicsClockMhz: 1380,
      pstate: "Nominal",
      throttleReasons: [],
      throttling: false,
      pcie: null,
      vramTotalBytes: Math.round(48 * GiB),
      vramUsedBytes: Math.round(14.2 * GiB),
      vramFreeBytes: Math.round(33.8 * GiB),
      dramBandwidthGBs: round1(164.8 + wave(tick, 3.1, 15)),
      dramReadGBs: round1(126.2 + wave(tick, 3.1, 11)),
      dramWriteGBs: round1(38.6 + wave(tick, 3.1, 4)),
      dramPowerW: dramPower,
      anePowerW: anePower,
      aneActivePct: aneUtil,
      systemPowerW: pkgPower,
      processes: [
        {
          pid: 3102,
          name: "anemll-forge",
          gpuMemMiB: 6420,
          rssMiB: 9180,
          command: "anemll-forge serve --port 8888 Gemma-4-E4B-IT-ANE",
        },
      ],
    },
    memory: {
      unified: true,
      totalBytes: totalMem,
      availableBytes: availMem,
      freeBytes: Math.round(availMem * 0.55),
      usedBytes: usedMem,
      gpuUsedBytes: Math.round(14.2 * GiB),
      cpuUsedBytes: Math.round(14.4 * GiB),
      cachedBytes: Math.round(12.1 * GiB),
      buffersBytes: null,
      wiredBytes: Math.round(18.4 * GiB),
      compressedBytes: Math.round(0.8 * GiB),
      swapUsedBytes: 0,
      swapTotalBytes: Math.round(8 * GiB),
      pressureLevel: "normal",
    },
    cpu: {
      utilPct: round1(28.4 + wave(tick, 3.2, 4.5)),
      cores: 14,
      model: "Apple M6",
      loadAvg: [2.1, 1.9, 1.8],
      tempC: round1(52.1 + wave(tick, 3.2, 1.6)),
      powerW: cpuPower,
      cpuPowerW: cpuPower,
      anePowerW: anePower,
      dramPowerW: dramPower,
      packagePowerW: pkgPower,
      clusterUtil: {
        e: round1(24.2 + wave(tick, 3.0, 3.5)),
        p: round1(31.8 + wave(tick, 3.2, 4.2)),
        s: round1(36.5 + wave(tick, 3.4, 5.1)),
      },
      clusterCores: { e: 6, p: 4, s: 4 },
      clusterFreqMhz: { e: 2280, p: 3680, s: 4410 },
      clusterMaxFreqMhz: { e: 2890, p: 4200, s: 4720 },
    },
    ane: {
      utilPct: aneUtil,
      powerW: anePower,
      maxPowerW: 20,
      freqMhz: 1920,
      bandwidthGBs: round1(94.2 + wave(tick, 3.4, 9.5)),
      clusterCount: 16,
      capableEngine: "anemll-forge",
      activeEngine: "anemll-forge",
      source: "mactop",
    },
    thermals: {
      fans: [{ name: "fan0", label: "System Fan", rpm: 1850, pct: 38 }],
      sensors: [
        { name: "soc_die", label: "M6 SoC", category: "soc", tempC: round1(52.1 + wave(tick, 3.2, 1.6)) },
        { name: "gpu_die", label: "GPU Die", category: "gpu", tempC: round1(51.4 + wave(tick, 3.1, 1.8)) },
        { name: "nvme0", label: "Internal SSD", category: "nvme", tempC: 38 },
      ],
      maxSocTempC: round1(52.1 + wave(tick, 3.2, 1.6)),
      maxNicTempC: null,
      maxNvmeTempC: 38,
      thermalPressure: "Nominal",
    },
    storage: [
      {
        mount: "/System/Volumes/Data",
        device: "/dev/disk3s5",
        fsType: "apfs",
        totalBytes: rootTotal,
        usedBytes: rootUsed,
        availBytes: rootTotal - rootUsed,
        usedPct: round1((rootUsed / rootTotal) * 100),
        scope: "local",
        fsId: makeOpaqueFsId("demo:mini-ane:apfs:disk3"),
        poolLabel: null,
      },
    ],
    storageObservation: {
      localObservedAt: now,
      localSeq: tick + 1,
      localStatus: "ok",
      networkObservedAt: now,
      networkSeq: 0,
      networkStatus: "none",
    },
    diskIo: [
      {
        device: "disk3",
        readBytesPerSec: Math.round(9 * MB),
        writeBytesPerSec: Math.round(2.5 * MB),
        readIops: 240,
        writeIops: 85,
      },
    ],
    network: [
      {
        name: "en0",
        kind: "ethernet",
        state: "up",
        ip: "192.0.2.22",
        speedMbps: 10000,
        mtu: 1500,
        rxBytesPerSec: Math.round(5.6 * MB),
        txBytesPerSec: Math.round(7.4 * MB),
        rxErrors: 0,
        txErrors: 0,
      },
      {
        name: "utun4",
        kind: "tailscale",
        state: "up",
        ip: "100.64.0.22",
        speedMbps: null,
        mtu: 1280,
        rxBytesPerSec: Math.round(0.3 * MB),
        txBytesPerSec: Math.round(0.5 * MB),
        rxErrors: 0,
        txErrors: 0,
      },
    ],
    rdma: [
      {
        hca: "rdma_en2",
        port: 1,
        netdev: "en2",
        ip: "169.254.80.2",
        state: "ACTIVE",
        physState: "LinkUp",
        rateGbps: 80,
        linkLayer: "Thunderbolt",
        mtu: 4096,
        rxBytesPerSec: Math.round((390 + wave(tick, 2.5, 48)) * MB),
        txBytesPerSec: Math.round((420 + wave(tick, 2.0, 55)) * MB),
        rdmaRxBytesPerSec: Math.round((380 + wave(tick, 2.5, 45)) * MB),
        rdmaTxBytesPerSec: Math.round((410 + wave(tick, 2.0, 52)) * MB),
        errors: 0,
        errorDelta: 0,
        peerNodeId: null,
        subnet: "169.254.80.0/24",
      },
    ],
    engines: [
      {
        id: "mini-ane:8888:anemll-forge",
        nodeId: "mini-ane",
        port: 8888,
        endpoint: "http://192.0.2.22:8888",
        bindAddress: "0.0.0.0",
        via: "direct",
        backend: "anemll-forge",
        version: "0.3.2",
        role: "standalone",
        peerNodeId: null,
        clusterGroup: null,
        tpSize: 1,
        status: "online",
        model: "Gemma-4-E4B-IT-ANE",
        models: ["Gemma-4-E4B-IT-ANE"],
        activeModels: ["Gemma-4-E4B-IT-ANE"],
        currentlyActiveModels: ["Gemma-4-E4B-IT-ANE"],
        residentModels: ["Gemma-4-E4B-IT-ANE"],
        contextLength: 32768,
        modalities: ["text"],
        vision: false,
        drafter: false,
        parallelSlots: 4,
        slots: { total: 4, running: 1, waiting: 0, prefilling: 0, decoding: 1, idle: 3 },
        decodeTps: aneDecodeTps,
        prefillTps: anePrefillTps,
        cachedPrefillTps: round1(anePrefillTps * 2.1),
        kvCachePct: round1(22.4 + wave(tick, 3.4, 2.4)),
        kvCacheUsedBytes: Math.round(0.9 * GiB),
        kvCacheTotalBytes: Math.round(4.0 * GiB),
        kvPagesTotal: null,
        kvPagesFree: null,
        kvPagesCached: null,
        prefixCacheHitPct: 68.2,
        mtpDraftedTotal: null,
        mtpAcceptedTotal: null,
        mtpAcceptPct: null,
        ttftMedianSec: 0.05,
        ttftP95Sec: 0.11,
        tpotMedianSec: 0.008,
        promptTokensTotal: tokenAcc.anePrompt,
        cachedTokensTotal: tokenAcc.aneCached,
        outputTokensTotal: tokenAcc.aneOut,
        promptIncludesCached: true,
        activeRequests: 1,
        deviceMemBytes: Math.round(6.3 * GiB),
        deviceMemPeakBytes: Math.round(6.8 * GiB),
        uptimeSec: 128400 + tick * 3,
        httpReachable: true,
        directHttpReachable: true,
      },
    ],
    containers: [],
    dockerStatus: {
      installed: true,
      running: true,
      version: "28.1.1 (OrbStack)",
      runningContainers: 0,
      totalContainers: 1,
    },
    listeningPorts: [
      { port: 8888, bind: "0.0.0.0", process: "anemll-forge", pid: 3102 },
    ],
    alerts: [],
    unavailable: [],
    recentHistory,
    thermalState: "Nominal",
  };
}

function generateInitialNodeHistory(
  nodeId: string,
  now: number,
  pointsCount: number,
  stepMs: number,
): HistoryPoint[] {
  const points: HistoryPoint[] = [];
  const isMini = nodeId === "mini-ane";
  const isStudio = nodeId === "studio-1";
  const isSpark1 = nodeId === "spark-1";
  const isSpark3 = nodeId === "spark-3";
  const seed = nodeId.split("").reduce((s, c) => s + c.charCodeAt(0), 0) * 0.17;

  for (let i = pointsCount - 1; i >= 0; i--) {
    const ts = now - i * stepMs;
    const t = pointsCount - i;
    const w = Math.sin(t * 0.25 + seed);
    const w2 = Math.cos(t * 0.17 + seed);
    const gpuPowerW = round1(
      isStudio ? 18.6 + w * 3 : isMini ? 12.8 + w * 2 : isSpark3 ? 112 + w * 7 : 94 + w * 7,
    );
    const cpuPowerW = round1(isStudio ? 14.2 + w2 * 1.5 : isMini ? 9.6 + w2 * 1.2 : 24.5 + w2 * 2);
    const anePowerW = isMini ? round1(14.2 + w * 1.8) : isStudio ? 0 : null;
    const systemPowerW = isStudio
      ? round1(gpuPowerW + cpuPowerW + (9.8 + w2 * 1.2))
      : isMini
        ? round1(gpuPowerW + cpuPowerW + (anePowerW ?? 0) + (4.2 + w2 * 0.5))
        : null;
    points.push({
      ts,
      gpuUtilPct: round1(
        isStudio ? 11 + w * 3 : isMini ? 34 + w * 6 : isSpark3 ? 84 + w * 8 : 71 + w * 8,
      ),
      gpuTempC: round1(
        isStudio ? 44 + w2 * 1.5 : isMini ? 51 + w2 * 2 : isSpark3 ? 66 + w2 * 2.5 : 61 + w2 * 2,
      ),
      gpuPowerW,
      systemPowerW,
      cpuUtilPct: round1(isStudio ? 17 + w2 * 3 : isMini ? 28 + w2 * 4 : 26 + w2 * 5),
      cpuPowerW,
      anePowerW,
      aneUtilPct: isMini ? round1(68 + w * 8) : isStudio ? 0 : null,
      memUsedPct: round1(isStudio ? 48.5 : isMini ? 44.7 : isSpark3 ? 83.1 : 71.9),
      memAvailGiB: round1(isStudio ? 263.6 : isMini ? 35.4 : isSpark3 ? 20.8 : 34.6),
      decodeTps: isSpark1
        ? round1(142 + w * 12)
        : isSpark3
          ? round1(97 + w * 9)
          : isMini
            ? round1(118 + w * 10)
            : null,
      prefillTps: isSpark1
        ? round1(2840 + w2 * 220)
        : isSpark3
          ? round1(1920 + w2 * 160)
          : isMini
            ? round1(1420 + w2 * 130)
            : null,
      roceRxMBps: round1(isStudio || isMini ? 410 + w * 50 : 6200 + w * 540),
      roceTxMBps: round1(isStudio || isMini ? 380 + w2 * 45 : 6050 + w2 * 510),
      kvCachePct: isSpark1
        ? round1(38 + w * 3)
        : isSpark3
          ? round1(29.5 + w * 2.5)
          : isMini
            ? round1(22.4 + w * 2.2)
            : isStudio
              ? 18.2
              : null,
    });
  }
  return points;
}

export interface DemoClusterOptions {
  /** Optional clock provider for deterministic replay and benchmarking (defaults to Date.now). */
  nowFn?: () => number;
  /** Optional flag to simulate the demo wall meter offline so calibrated fallback can be inspected cleanly. */
  demoMeterOffline?: boolean;
}

export class DemoClusterManager {
  private configStore: ConfigStore;
  private nowFn: () => number;
  private snapshotListeners = new Set<(snap: ClusterSnapshot) => void>();
  private activityListeners = new Set<(event: ActivityEvent) => void>();
  private timer: NodeJS.Timeout | null = null;
  private tick = 0;

  private shortHistory = new Map<string, HistoryPoint[]>();
  private longHistory = new Map<string, HistoryPoint[]>();
  private fleetHistory: FleetHistoryPoint[] = [];
  private activity: ActivityEvent[] = [];
  private dailyHistory: DailyTokenBucket[] = [];
  private firstRecordedAt: number;
  private peakFleetDecodeTps: number | null = null;
  private peakFleetPrefillTps: number | null = null;
  private peakFleetDecodeAt: number | null = null;
  private peakFleetPrefillAt: number | null = null;

  private tokenAcc = {
    ds41Prompt: 148_420_000,
    ds41Cached: 112_800_000,
    ds41Out: 24_650_000,
    hfPrompt: 18_450_000, // uncached only (promptIncludesCached: false)
    hfCached: 52_600_000,
    hfOut: 11_240_000,
    mlxPrompt: 84_200_000,
    mlxCached: 68_400_000,
    mlxOut: 14_820_000,
    sushiPrompt: 42_100_000,
    sushiCached: 27_150_000,
    sushiOut: 8_340_000,
    anePrompt: 31_600_000,
    aneCached: 21_550_000,
    aneOut: 9_850_000,
  };

  private lastSnapshot: ClusterSnapshot;
  private energyStore: EnergyStore;
  private comparisonStore: ComparisonStore;
  private calibrationStore: PowerCalibrationStore;
  private achievementStore: AchievementStore;
  private demoMeterOffline: boolean;
  private lastDemoMeterOnlineAt: number;

  constructor(configStore: ConfigStore, options?: DemoClusterOptions) {
    this.configStore = configStore;
    this.nowFn = options?.nowFn ?? (() => Date.now());
    this.demoMeterOffline = Boolean(options?.demoMeterOffline);
    const now = this.nowFn();
    this.lastDemoMeterOnlineAt = now - 5_000;
    this.comparisonStore = new ComparisonStore({
      readOnly: true,
      nowFn: this.nowFn,
    });
    this.calibrationStore = new PowerCalibrationStore({
      readOnly: true,
      nowFn: this.nowFn,
    });
    this.achievementStore = new AchievementStore({
      readOnly: true,
      nowFn: this.nowFn,
    });
    this.energyStore = new EnergyStore({
      readOnly: true,
      nowFn: this.nowFn,
      pollIntervalMs: configStore.getPollIntervalMs(),
      meterPollIntervalMs: Math.max(3000, configStore.getPollIntervalMs()),
      onAlignedInterval: (interval) => {
        this.comparisonStore.observeAlignedEnergyInterval(interval);
      },
    });
    this.firstRecordedAt = now - 29 * DAY_MS;
    this.dailyHistory = this.buildInitialDailyHistory(now);
    const nodeIds = ["spark-1", "spark-2", "spark-3", "spark-4", "studio-1", "mini-ane"];
    for (const id of nodeIds) {
      this.shortHistory.set(id, generateInitialNodeHistory(id, now, 120, 60_000));
      this.longHistory.set(
        id,
        generateInitialNodeHistory(id, now, 288, LONG_HISTORY_BUCKET_MS),
      );
    }

    for (let i = 59; i >= 0; i--) {
      const ts = now - i * 2500;
      const w = Math.sin(i * 0.28);
      this.fleetHistory.push({
        ts,
        decodeTps: round1(357.8 + w * 24),
        prefillTps: round1(6180 + Math.cos(i * 0.21) * 420),
        powerW: round1(725 + w * 24),
        memUsedPct: 62.4,
        activeRequests: 6,
      });
    }

    for (const b of this.dailyHistory) {
      const dayMs = Date.parse(`${b.date}T12:00:00.000Z`);
      if (
        typeof b.peakFleetDecodeTps === "number" &&
        (this.peakFleetDecodeTps === null ||
          b.peakFleetDecodeTps > this.peakFleetDecodeTps)
      ) {
        this.peakFleetDecodeTps = b.peakFleetDecodeTps;
        this.peakFleetDecodeAt = Number.isFinite(dayMs) ? dayMs : now;
      }
      if (
        typeof b.peakFleetPrefillTps === "number" &&
        (this.peakFleetPrefillTps === null ||
          b.peakFleetPrefillTps > this.peakFleetPrefillTps)
      ) {
        this.peakFleetPrefillTps = b.peakFleetPrefillTps;
        this.peakFleetPrefillAt = Number.isFinite(dayMs) ? dayMs : now;
      }
    }
    for (const fp of this.fleetHistory) {
      if (
        this.peakFleetDecodeTps === null ||
        fp.decodeTps > this.peakFleetDecodeTps
      ) {
        this.peakFleetDecodeTps = fp.decodeTps;
        this.peakFleetDecodeAt = fp.ts;
      }
      if (
        this.peakFleetPrefillTps === null ||
        fp.prefillTps > this.peakFleetPrefillTps
      ) {
        this.peakFleetPrefillTps = fp.prefillTps;
        this.peakFleetPrefillAt = fp.ts;
      }
    }

    this.activity = [
      {
        id: "demo-evt-1",
        ts: now - 45_000,
        severity: "info",
        nodeId: "mini-ane",
        nodeName: "Mac mini ANE",
        category: "engine",
        message: "Mac mini ANE: detected anemll-forge (8888)",
        detail: "Serving Gemma-4-E4B-IT-ANE on Apple Neural Engine",
      },
      {
        id: "demo-evt-2",
        ts: now - 190_000,
        severity: "info",
        nodeId: "spark-3",
        nodeName: "DGX Spark 3",
        category: "engine",
        message: "DGX Spark 3: detected hyperflare (8080)",
        detail: "Serving Qwen3.5-35B-A3B",
      },
      {
        id: "demo-evt-3",
        ts: now - 620_000,
        severity: "info",
        nodeId: "spark-1",
        nodeName: "DGX Spark 1",
        category: "engine",
        message: "DGX Spark 1: TP=4 group ds41-tp4 online across spark-1..spark-4",
        detail: "Dual-rail 200G RoCEv2 ring active · Serving DeepSeek-V4.1-Flash",
      },
      {
        id: "demo-evt-4",
        ts: now - 1_200_000,
        severity: "info",
        nodeId: null,
        nodeName: null,
        category: "system",
        message: "polydash demo cluster initialized (6 synthetic nodes, RFC 5737)",
      },
    ];

    this.seedInitialDemoCalibration(now);
    this.lastSnapshot = this.buildSnapshot(now);
    this.seedInitialDemoEnergy(now);
    this.seedInitialDemoComparisons(now);
    this.seedInitialDemoAchievements(now);
  }

  private seedInitialDemoAchievements(now: number): void {
    const snap = this.lastSnapshot;
    const tokenRows = snap.tokenTotals;
    const tokenSummary = snap.tokenSummary!;
    this.achievementStore.bootstrapFromHistory({
      configuredNodes: this.configStore.getNodes(),
      tokenRows,
      tokenSummary,
      lifetimeEnergy: this.energyStore.getLifetimeMeasuredKwh(),
      nowMs: now,
    });
    this.achievementStore.seedDemoSpeculativeTokens(351_000, now);
    this.achievementStore.observeClusterSnapshot({
      configuredNodes: this.configStore.getNodes(),
      nodes: snap.nodes,
      powerMeters: snap.powerMeters ?? [],
      topology: snap.topology,
      tokenRows,
      tokenSummary,
      lifetimeEnergy: this.energyStore.getLifetimeMeasuredKwh(),
      nowMs: now,
      pollIntervalMs: this.configStore.getPollIntervalMs(),
    });
    this.lastSnapshot = {
      ...snap,
      achievementsSummary: this.achievementStore.getCompactSummary(),
    };
  }

  private seedInitialDemoCalibration(now: number): void {
    const demoMeter = this.configStore
      .getPowerMeters()
      .find((m) => m.id === "dgx-cluster-plug");
    if (!demoMeter) return;
    const coveredSet = new Set(demoMeter.nodeIds);
    const sparkConfigs = this.configStore
      .getNodes()
      .filter((n) => coveredSet.has(n.id));
    if (sparkConfigs.length === 0) return;

    const sampleSparkNodes: NodeSnapshot[] = [
      buildSparkNode(1, now, 0, this.tokenAcc, []),
      buildSparkNode(2, now, 0, this.tokenAcc, []),
      buildSparkNode(3, now, 0, this.tokenAcc, []),
      buildSparkNode(4, now, 0, this.tokenAcc, []),
    ];
    const bindingHash = computeMeterBindingHash(demoMeter, sparkConfigs);
    const hardwareHash = computeHardwareHash(sampleSparkNodes);
    const basisSig = [...sparkConfigs]
      .sort((a, b) => a.id.localeCompare(b.id))
      .map((n) => `${n.id}:gpu`)
      .join(",");

    let state = createEmptyCalibrationState(
      demoMeter.id,
      bindingHash,
      [...coveredSet].sort(),
      hardwareHash,
    );
    const sampleCount = 120;
    for (let i = 0; i < sampleCount; i++) {
      // Span realistic idle-to-peak sensor load [180 W .. 480 W] around the ~394 W demo operating point
      const frac = i / (sampleCount - 1);
      const sensorSumW = round1(180 + frac * 300);
      const wallWatts = round1(
        sensorSumW * 1.35 + sparkConfigs.length * 25 + Math.sin(i * 0.7) * 4,
      );
      const observedAt = now - (sampleCount - i) * 5_000;
      const res = addPairedSample(state, {
        sensorSumW,
        wallWatts,
        sensorBasisSignature: basisSig,
        observedAt,
        hardwareHash,
      });
      state = res.state;
    }
    this.calibrationStore.seedMeterState(state);
  }

  /** Toggles simulated wall meter outage mode on the synthetic demo cluster. */
  setDemoMeterOffline(offline: boolean): void {
    this.demoMeterOffline = Boolean(offline);
    const now = this.nowFn();
    this.lastSnapshot = this.buildSnapshot(now);
  }

  private seedInitialDemoEnergy(now: number): void {
    const todayKey = toUtcDateKey(now);
    const todayStartMs = parseUtcDateStartMs(todayKey)!;
    const currentHourStartMs =
      Math.floor(now / ENERGY_MS_PER_HOUR) * ENERGY_MS_PER_HOUR;

    const dailyMap = new Map<string, StoredEnergyBucket>();
    const hourlyList: StoredEnergyBucket[] = [];

    const makeDemoBucket = (
      key: string,
      date: string,
      hour: number | undefined,
      bucketStartMs: number,
      elapsedMs: number,
      dayIdx: number,
      hourOfDay: number,
      isGapHour: boolean,
    ): StoredEnergyBucket => {
      const hours = elapsedMs / ENERGY_MS_PER_HOUR;
      const diurnal = 0.78 + 0.28 * Math.sin(((hourOfDay - 5) / 24) * Math.PI * 2);
      const dayWave = 0.88 + 0.18 * Math.sin(dayIdx * 0.55);
      const covFrac = isGapHour ? 0.5 : 1.0;
      const coveredMs = Math.round(elapsedMs * covFrac);
      const coveredHours = coveredMs / ENERGY_MS_PER_HOUR;

      const dgxWallW = round1(565 * diurnal * dayWave);
      const studioW = round1(118 * diurnal * dayWave);
      const miniW = round1(26 * diurnal * dayWave);
      const dgxWallKwh = (dgxWallW * coveredHours) / 1000;
      const dgxSensorEachW = round1((dgxWallW * 0.72) / 4);
      const dgxSensorEachKwh = (dgxSensorEachW * coveredHours) / 1000;
      const studioKwh = (studioW * coveredHours) / 1000;
      const miniKwh = (miniW * coveredHours) / 1000;

      const activeFrac = 0.68;
      const idleFrac = 0.22;
      const otherFrac = 0.10;

      const dgxOutTokens = Math.round(285_000 * coveredHours * diurnal * dayWave);
      const dgxPromptTokens = Math.round(dgxOutTokens * 5.8);
      const studioOutTokens = Math.round(92_000 * coveredHours * diurnal * dayWave);
      const studioPromptTokens = Math.round(studioOutTokens * 5.2);
      const miniOutTokens = Math.round(64_000 * coveredHours * diurnal * dayWave);
      const miniPromptTokens = Math.round(miniOutTokens * 3.1);

      const dgxHosted = computeDemoModelCost(
        "DeepSeek-V4.1-Flash",
        Math.round(dgxPromptTokens * 0.25),
        Math.round(dgxPromptTokens * 0.75),
        dgxOutTokens,
      ).costUsd;
      const studioHosted = computeDemoModelCost(
        "Qwen3-235B-A22B-4bit",
        Math.round(studioPromptTokens * 0.2),
        Math.round(studioPromptTokens * 0.8),
        studioOutTokens,
      ).costUsd;
      const miniHosted = computeDemoModelCost(
        "Gemma-4-E4B-IT-ANE",
        Math.round(miniPromptTokens * 0.32),
        Math.round(miniPromptTokens * 0.68),
        miniOutTokens,
      ).costUsd;

      const sparkNames = ["DGX Spark 1", "DGX Spark 2", "DGX Spark 3", "DGX Spark 4"];
      const nodes: StoredEnergyBucket["nodes"] = {};
      for (let idx = 0; idx < 4; idx++) {
        const nid = `spark-${idx + 1}`;
        nodes[nid] = {
          nodeId: nid,
          nodeName: sparkNames[idx],
          vendor: "nvidia",
          componentUnmeteredKwh: 0,
          componentWallCoveredKwh: dgxSensorEachKwh,
          directWallKwh: 0,
          estimatedWallAllocationKwh: dgxWallKwh / 4,
          coveredDurationMs: coveredMs,
          sensorCoveredDurationMs: coveredMs,
          peakComponentPowerW: round1(dgxSensorEachW * 1.12),
          gapCount: isGapHour ? 1 : 0,
          activity: { activeInferenceKwh: 0, idleKwh: 0, otherOrUnknownKwh: 0 },
          alignedOutputTokens: idx === 0 ? dgxOutTokens : 0,
          alignedPromptTokens: idx === 0 ? dgxPromptTokens : 0,
          alignedEnergyKwh: 0,
          unalignedEnergyKwh: 0,
          hypotheticalHostedCostUsd: idx === 0 ? dgxHosted : 0,
          hasMappedHostedPricing: idx === 0,
        };
      }
      nodes["studio-1"] = {
        nodeId: "studio-1",
        nodeName: "Mac Studio 1",
        vendor: "apple",
        componentUnmeteredKwh: studioKwh,
        componentWallCoveredKwh: 0,
        directWallKwh: 0,
        estimatedWallAllocationKwh: 0,
        coveredDurationMs: coveredMs,
        sensorCoveredDurationMs: coveredMs,
        hasUnmeteredSample: true,
        peakComponentPowerW: round1(studioW * 1.15),
        gapCount: 0,
        activity: {
          activeInferenceKwh: studioKwh * activeFrac,
          idleKwh: studioKwh * idleFrac,
          otherOrUnknownKwh: studioKwh * otherFrac,
        },
        alignedOutputTokens: studioOutTokens,
        alignedPromptTokens: studioPromptTokens,
        alignedEnergyKwh: studioKwh,
        unalignedEnergyKwh: 0,
        hasAlignedEnergy: true,
        hypotheticalHostedCostUsd: studioHosted,
        hasMappedHostedPricing: true,
      };
      nodes["mini-ane"] = {
        nodeId: "mini-ane",
        nodeName: "Mac mini ANE",
        vendor: "apple",
        componentUnmeteredKwh: miniKwh,
        componentWallCoveredKwh: 0,
        directWallKwh: 0,
        estimatedWallAllocationKwh: 0,
        coveredDurationMs: coveredMs,
        sensorCoveredDurationMs: coveredMs,
        hasUnmeteredSample: true,
        peakComponentPowerW: round1(miniW * 1.15),
        gapCount: 0,
        activity: {
          activeInferenceKwh: miniKwh * activeFrac,
          idleKwh: miniKwh * idleFrac,
          otherOrUnknownKwh: miniKwh * otherFrac,
        },
        alignedOutputTokens: miniOutTokens,
        alignedPromptTokens: miniPromptTokens,
        alignedEnergyKwh: miniKwh,
        unalignedEnergyKwh: 0,
        hasAlignedEnergy: true,
        hypotheticalHostedCostUsd: miniHosted,
        hasMappedHostedPricing: true,
      };

      const coincidentAll = round1((dgxWallW + studioW + miniW) * 1.08);
      const coincidentNvidia = round1(dgxWallW * 1.1);
      const coincidentApple = round1((studioW + miniW) * 1.1);

      const coveredSpansByVendor =
        coveredMs > 0
          ? {
              all: [{ startMs: bucketStartMs, endMs: bucketStartMs + coveredMs }],
              nvidia: [
                { startMs: bucketStartMs, endMs: bucketStartMs + coveredMs },
              ],
              apple: [
                { startMs: bucketStartMs, endMs: bucketStartMs + coveredMs },
              ],
            }
          : {};

      return {
        key,
        date,
        ...(hour !== undefined ? { hour } : {}),
        coincidentPeakByVendor: {
          all: hours > 0 ? coincidentAll : 0,
          nvidia: hours > 0 ? coincidentNvidia : 0,
          apple: hours > 0 ? coincidentApple : 0,
        },
        expectedNodesByVendor: {
          all: 6,
          nvidia: 4,
          apple: 2,
        },
        coveredSpansByVendor,
        meters: {
          "dgx-cluster-plug": {
            id: "dgx-cluster-plug",
            name: "DGX Cluster Wall Plug",
            vendor: "nvidia",
            nodeIds: ["spark-1", "spark-2", "spark-3", "spark-4"],
            wallCounterKwh: 0,
            wallIntegratedKwh: dgxWallKwh,
            coveredDurationMs: coveredMs,
            hasIntegratedSample: true,
            peakPowerW: coincidentNvidia,
            gapCount: isGapHour ? 1 : 0,
            activity: {
              activeInferenceKwh: dgxWallKwh * activeFrac,
              idleKwh: dgxWallKwh * idleFrac,
              otherOrUnknownKwh: dgxWallKwh * otherFrac,
            },
            alignedEnergyKwh: dgxWallKwh,
            unalignedEnergyKwh: 0,
            hasAlignedEnergy: true,
          },
        },
        nodes,
      };
    };

    const mergeIntoDaily = (dayKey: string, hourBucket: StoredEnergyBucket) => {
      let daily = dailyMap.get(dayKey);
      if (!daily) {
        daily = {
          key: dayKey,
          date: dayKey,
          coincidentPeakByVendor: {},
          expectedNodesByVendor: { all: 6, nvidia: 4, apple: 2 },
          coveredSpansByVendor: {},
          meters: {},
          nodes: {},
        };
        dailyMap.set(dayKey, daily);
      }
      if (hourBucket.coveredSpansByVendor) {
        if (!daily.coveredSpansByVendor) {
          daily.coveredSpansByVendor = {};
        }
        for (const [vk, spans] of Object.entries(
          hourBucket.coveredSpansByVendor,
        )) {
          if (!spans || spans.length === 0) continue;
          const k = vk as keyof NonNullable<
            StoredEnergyBucket["coveredSpansByVendor"]
          >;
          daily.coveredSpansByVendor[k] = mergeTimeIntervals([
            ...(daily.coveredSpansByVendor[k] ?? []),
            ...spans,
          ]);
        }
      }
      for (const [vk, pv] of Object.entries(hourBucket.coincidentPeakByVendor)) {
        const k = vk as keyof StoredEnergyBucket["coincidentPeakByVendor"];
        if (pv !== undefined) {
          daily.coincidentPeakByVendor[k] = Math.max(
            daily.coincidentPeakByVendor[k] ?? 0,
            pv,
          );
        }
      }
      for (const [mid, m] of Object.entries(hourBucket.meters)) {
        const existing = daily.meters[mid];
        if (!existing) {
          daily.meters[mid] = structuredClone(m);
        } else {
          existing.wallCounterKwh += m.wallCounterKwh;
          existing.wallIntegratedKwh += m.wallIntegratedKwh;
          existing.coveredDurationMs = Math.min(
            ENERGY_MS_PER_DAY,
            existing.coveredDurationMs + m.coveredDurationMs,
          );
          existing.peakPowerW =
            existing.peakPowerW === null
              ? m.peakPowerW
              : m.peakPowerW === null
                ? existing.peakPowerW
                : Math.max(existing.peakPowerW, m.peakPowerW);
          existing.gapCount += m.gapCount;
          existing.activity.activeInferenceKwh += m.activity.activeInferenceKwh;
          existing.activity.idleKwh += m.activity.idleKwh;
          existing.activity.otherOrUnknownKwh += m.activity.otherOrUnknownKwh;
          existing.alignedEnergyKwh += m.alignedEnergyKwh;
          existing.unalignedEnergyKwh += m.unalignedEnergyKwh;
        }
      }
      for (const [nid, n] of Object.entries(hourBucket.nodes)) {
        const existing = daily.nodes[nid];
        if (!existing) {
          daily.nodes[nid] = structuredClone(n);
        } else {
          existing.componentUnmeteredKwh += n.componentUnmeteredKwh;
          existing.componentWallCoveredKwh += n.componentWallCoveredKwh;
          existing.directWallKwh += n.directWallKwh;
          existing.estimatedWallAllocationKwh += n.estimatedWallAllocationKwh;
          existing.coveredDurationMs = Math.min(
            ENERGY_MS_PER_DAY,
            existing.coveredDurationMs + n.coveredDurationMs,
          );
          existing.sensorCoveredDurationMs = Math.min(
            ENERGY_MS_PER_DAY,
            existing.sensorCoveredDurationMs + n.sensorCoveredDurationMs,
          );
          existing.peakComponentPowerW =
            existing.peakComponentPowerW === null
              ? n.peakComponentPowerW
              : n.peakComponentPowerW === null
                ? existing.peakComponentPowerW
                : Math.max(existing.peakComponentPowerW, n.peakComponentPowerW);
          existing.gapCount += n.gapCount;
          existing.activity.activeInferenceKwh += n.activity.activeInferenceKwh;
          existing.activity.idleKwh += n.activity.idleKwh;
          existing.activity.otherOrUnknownKwh += n.activity.otherOrUnknownKwh;
          existing.alignedOutputTokens += n.alignedOutputTokens;
          existing.alignedPromptTokens += n.alignedPromptTokens;
          existing.alignedEnergyKwh += n.alignedEnergyKwh;
          existing.unalignedEnergyKwh += n.unalignedEnergyKwh;
          existing.hypotheticalHostedCostUsd += n.hypotheticalHostedCostUsd;
        }
      }
    };

    // 1. Seed older days (days -29 .. -7) directly as daily summaries
    for (let i = 29; i >= 7; i--) {
      const dayStart = todayStartMs - i * ENERGY_MS_PER_DAY;
      const dayKey = toUtcDateKey(dayStart);
      const dayBucket = makeDemoBucket(
        dayKey,
        dayKey,
        undefined,
        dayStart,
        ENERGY_MS_PER_DAY,
        29 - i,
        12,
        false,
      );
      dailyMap.set(dayKey, dayBucket);
    }

    // 2. Seed latest 7 days (168 UTC hours up to `now`) with exact hourly->daily rollups
    const hourlyStartMs =
      currentHourStartMs - (ENERGY_HOURLY_RETENTION_HOURS - 1) * ENERGY_MS_PER_HOUR;
    for (let h = 0; h < ENERGY_HOURLY_RETENTION_HOURS; h++) {
      const hStart = hourlyStartMs + h * ENERGY_MS_PER_HOUR;
      const hEnd = hStart + ENERGY_MS_PER_HOUR;
      const elapsed = Math.max(0, Math.min(ENERGY_MS_PER_HOUR, now - hStart));
      if (elapsed <= 0) continue;
      const d = new Date(hStart);
      const dateKey = toUtcDateKey(hStart);
      const hour = d.getUTCHours();
      const hourKey = `${dateKey}T${String(hour).padStart(2, "0")}`;
      // Include one deterministic 30m maintenance gap ~50h ago so coverage & gap visuals show real data
      const isGapHour = h === ENERGY_HOURLY_RETENTION_HOURS - 50 && hEnd <= now;
      const hb = makeDemoBucket(
        hourKey,
        dateKey,
        hour,
        hStart,
        elapsed,
        Math.floor(h / 24) + 22,
        hour,
        isGapHour,
      );
      hourlyList.push(hb);
      mergeIntoDaily(dateKey, hb);
    }

    this.energyStore.seedSyntheticBuckets(
      Array.from(dailyMap.values()),
      hourlyList,
    );
  }

  private seedInitialDemoComparisons(now: number): void {
    const todayKey = toUtcDateKey(now);
    const todayStartMs = parseUtcDateStartMs(todayKey)!;
    const days: ComparisonDailyBucketDisk[] = [];

    const makeCohortAcc = (opts: {
      dimensions: ComparisonCohortDimensions;
      dayStartMs: number;
      dayEndMs: number;
      samples: number;
      aggDecode: number;
      aggPrefill: number | null;
      concurrency: number | null;
      ttftMed: number | null;
      ttftP95Min: number | null;
      ttftP95Max: number | null;
      ttftP95Latest: number | null;
      wallAc?: { kwh: number; outTokens: number; durMs: number; samples: number } | null;
      component?: { kwh: number; outTokens: number; durMs: number; samples: number } | null;
      unavailableReasons?: ComparisonEnergyUnavailableReason[];
    }): ComparisonDailyCohortAccumulator => {
      const cohortKey = buildComparisonCohortKey(opts.dimensions);
      const makeRate = (mean: number | null, n: number) =>
        mean !== null && n > 0
          ? {
              sum: mean * n,
              min: round1(mean * 0.91),
              max: round1(mean * 1.09),
              samples: n,
            }
          : null;
      const ttft = createEmptyTtftAccumulator();
      if (opts.ttftMed !== null && opts.samples > 0) {
        const tn = Math.max(1, Math.round(opts.samples * 0.6));
        ttft.medianSumSec = opts.ttftMed * tn;
        ttft.medianMinSec = Math.round(opts.ttftMed * 0.85 * 1000) / 1000;
        ttft.medianMaxSec = Math.round(opts.ttftMed * 1.2 * 1000) / 1000;
        ttft.medianSamples = tn;
      }
      if (
        opts.ttftP95Min !== null &&
        opts.ttftP95Max !== null &&
        opts.ttftP95Latest !== null &&
        opts.samples > 0
      ) {
        ttft.p95MinSec = opts.ttftP95Min;
        ttft.p95MaxSec = opts.ttftP95Max;
        ttft.p95LatestSec = opts.ttftP95Latest;
        ttft.p95LatestAt = opts.dayEndMs;
        ttft.p95Samples = Math.max(1, Math.round(opts.samples * 0.5));
      }
      const directDec =
        opts.concurrency === 1 ? makeRate(opts.aggDecode, opts.samples) : null;
      const estDec =
        opts.concurrency !== null && opts.concurrency > 1
          ? makeRate(opts.aggDecode / opts.concurrency, opts.samples)
          : null;
      const directPre =
        opts.concurrency === 1 && opts.aggPrefill !== null
          ? makeRate(opts.aggPrefill, Math.max(1, Math.round(opts.samples * 0.4)))
          : null;
      const estPre =
        opts.concurrency !== null &&
        opts.concurrency > 1 &&
        opts.aggPrefill !== null
          ? makeRate(
              opts.aggPrefill / opts.concurrency,
              Math.max(1, Math.round(opts.samples * 0.4)),
            )
          : null;

      return {
        cohortKey,
        dimensions: opts.dimensions,
        observationCount: opts.samples,
        activeDurationMs: opts.samples * 3000,
        firstObservedAt: opts.dayStartMs + 60_000,
        lastObservedAt: opts.dayEndMs,
        aggregateDecodeTps: makeRate(opts.aggDecode, opts.samples),
        aggregatePrefillTps: makeRate(
          opts.aggPrefill,
          Math.max(1, Math.round(opts.samples * 0.4)),
        ),
        directSingleRequestDecodeTps: directDec,
        directSingleRequestPrefillTps: directPre,
        estimatedPerRequestDecodeTps: estDec,
        estimatedPerRequestPrefillTps: estPre,
        ttft,
        wallAcEnergy: opts.wallAc
          ? {
              alignedEnergyKwh: opts.wallAc.kwh,
              alignedOutputTokens: opts.wallAc.outTokens,
              alignedDurationMs: opts.wallAc.durMs,
              samples: opts.wallAc.samples,
            }
          : null,
        componentSensorEnergy: opts.component
          ? {
              alignedEnergyKwh: opts.component.kwh,
              alignedOutputTokens: opts.component.outTokens,
              alignedDurationMs: opts.component.durMs,
              samples: opts.component.samples,
            }
          : null,
        energyUnavailableReasons: opts.unavailableReasons ?? [],
      };
    };

    for (let i = 29; i >= 0; i--) {
      const dayStartMs = todayStartMs - i * ENERGY_MS_PER_DAY;
      const date = toUtcDateKey(dayStartMs);
      const dayEndMs = Math.min(now, dayStartMs + ENERGY_MS_PER_DAY - 60_000);
      const w = 1 + 0.04 * Math.sin(i * 0.7);
      const cohorts: Record<string, ComparisonDailyCohortAccumulator> = {};
      const add = (acc: ComparisonDailyCohortAccumulator) => {
        cohorts[acc.cohortKey] = acc;
      };

      // 1. Before/After Engine Version Pair (chronologically non-overlapping):
      //    ds41-fast v0.9.1 (days -29..-15) -> v0.9.2 (days -14..0) on 4x NVIDIA GB10 TP4 (wall-ac)
      if (i >= 15) {
        const acc = makeCohortAcc({
          dimensions: {
            model: "deepseek-ai/DeepSeek-V4.1-Flash",
            quantization: "FP8",
            engine: "ds41-fast",
            engineVersion: "0.9.1",
            hardware: "NVIDIA GB10",
            gpuCount: 4,
            vendor: "nvidia",
            tpLayout: "tp4",
            cacheState: "warm",
            cacheEvidence: "observed-interval",
            contextBucket: "8k-32k",
            concurrencyBucket: "2-4",
            measurementKind: "instantaneous",
          },
          dayStartMs,
          dayEndMs,
          samples: 24,
          aggDecode: round1(124.5 * w),
          aggPrefill: round1(2480 * w),
          concurrency: 3,
          ttftMed: 0.34,
          ttftP95Min: 0.58,
          ttftP95Max: 0.76,
          ttftP95Latest: 0.64,
          wallAc: {
            kwh: 0.068,
            outTokens: 14_200,
            durMs: 480_000,
            samples: 18,
          },
        });
        add(acc);
      } else {
        const acc = makeCohortAcc({
          dimensions: {
            model: "deepseek-ai/DeepSeek-V4.1-Flash",
            quantization: "FP8",
            engine: "ds41-fast",
            engineVersion: "0.9.2",
            hardware: "NVIDIA GB10",
            gpuCount: 4,
            vendor: "nvidia",
            tpLayout: "tp4",
            cacheState: "warm",
            cacheEvidence: "observed-interval",
            contextBucket: "8k-32k",
            concurrencyBucket: "2-4",
            measurementKind: "instantaneous",
          },
          dayStartMs,
          dayEndMs,
          samples: 28,
          aggDecode: round1(143.2 * w),
          aggPrefill: round1(2860 * w),
          concurrency: 3,
          ttftMed: 0.27,
          ttftP95Min: 0.44,
          ttftP95Max: 0.61,
          ttftP95Latest: 0.49,
          wallAc: {
            kwh: 0.066,
            outTokens: 16_800,
            durMs: 480_000,
            samples: 20,
          },
        });
        add(acc);
      }

      // 2. Standalone Apple Silicon (component-sensor basis, direct concurrency=1)
      add(
        makeCohortAcc({
          dimensions: {
            model: "mlx-community/Qwen3-235B-A22B-4bit",
            quantization: "4bit",
            engine: "mlx-serve",
            engineVersion: "0.14.2",
            hardware: "Apple M3 Ultra",
            gpuCount: 1,
            vendor: "apple",
            tpLayout: "standalone",
            cacheState: "warm",
            cacheEvidence: "engine-window",
            contextBucket: "2k-8k",
            concurrencyBucket: "1",
            measurementKind: "instantaneous",
          },
          dayStartMs,
          dayEndMs,
          samples: 18,
          aggDecode: round1(48.6 * w),
          aggPrefill: round1(745 * w),
          concurrency: 1,
          ttftMed: 0.22,
          ttftP95Min: 0.39,
          ttftP95Max: 0.52,
          ttftP95Latest: 0.45,
          component: {
            kwh: 0.0082,
            outTokens: 9_600,
            durMs: 420_000,
            samples: 14,
          },
        }),
      );

      // 3. Sushi on Apple Silicon with explicit observed context & observed-interval cache
      add(
        makeCohortAcc({
          dimensions: {
            model: "mlx-community/Gemma-4-26B-A4B-IT",
            quantization: "4bit",
            engine: "sushi",
            engineVersion: "0.5.3",
            hardware: "Apple M3 Ultra",
            gpuCount: 1,
            vendor: "apple",
            tpLayout: "standalone",
            cacheState: "mixed",
            cacheEvidence: "observed-interval",
            contextBucket: "2k-8k",
            concurrencyBucket: "1",
            measurementKind: "instantaneous",
          },
          dayStartMs,
          dayEndMs,
          samples: 16,
          aggDecode: round1(116.4 * w),
          aggPrefill: round1(1520 * w),
          concurrency: 1,
          ttftMed: 0.08,
          ttftP95Min: 0.14,
          ttftP95Max: 0.21,
          ttftP95Latest: 0.16,
          component: {
            kwh: 0.0054,
            outTokens: 12_400,
            durMs: 360_000,
            samples: 12,
          },
        }),
      );

      // 4. Shared-meter / unknown-context NVIDIA standalone cohort (honest null energy!)
      add(
        makeCohortAcc({
          dimensions: {
            model: "Qwen/Qwen3.5-35B-A3B",
            quantization: "unknown",
            engine: "hyperflare",
            engineVersion: "unknown",
            hardware: "NVIDIA GB10",
            gpuCount: 1,
            vendor: "nvidia",
            tpLayout: "standalone",
            cacheState: "warm",
            cacheEvidence: "engine-window",
            contextBucket: "unknown",
            concurrencyBucket: "2-4",
            measurementKind: "instantaneous",
          },
          dayStartMs,
          dayEndMs,
          samples: 14,
          aggDecode: round1(97.5 * w),
          aggPrefill: round1(1890 * w),
          concurrency: 2,
          ttftMed: 0.19,
          ttftP95Min: 0.31,
          ttftP95Max: 0.48,
          ttftP95Latest: 0.38,
          wallAc: null,
          component: null,
          unavailableReasons: ["shared-meter"],
        }),
      );

      // 5. ANE Hybrid single-request cohort on Mac mini ANE (component-sensor, lt2k)
      add(
        makeCohortAcc({
          dimensions: {
            model: "anemll/Gemma-4-E4B-IT-ANE",
            quantization: "4bit",
            engine: "anemll-forge",
            engineVersion: "0.3.2",
            hardware: "Apple M6 20-Core GPU",
            gpuCount: 1,
            vendor: "apple",
            tpLayout: "standalone",
            cacheState: "warm",
            cacheEvidence: "engine-window",
            contextBucket: "lt2k",
            concurrencyBucket: "1",
            measurementKind: "instantaneous",
          },
          dayStartMs,
          dayEndMs,
          samples: 20,
          aggDecode: round1(118.6 * w),
          aggPrefill: round1(1420 * w),
          concurrency: 1,
          ttftMed: 0.05,
          ttftP95Min: 0.09,
          ttftP95Max: 0.14,
          ttftP95Latest: 0.11,
          component: {
            kwh: 0.0031,
            outTokens: 15_200,
            durMs: 360_000,
            samples: 16,
          },
        }),
      );

      days.push({
        date,
        cohorts,
        omittedCohortCount: 0,
      });
    }

    this.comparisonStore.seedSyntheticDays(days);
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

  onSnapshot(listener: (snap: ClusterSnapshot) => void): () => void {
    this.snapshotListeners.add(listener);
    return () => this.snapshotListeners.delete(listener);
  }

  onActivity(listener: (event: ActivityEvent) => void): () => void {
    this.activityListeners.add(listener);
    return () => this.activityListeners.delete(listener);
  }

  syncCollectors(): void {
    // No-op in synthetic demo mode
  }

  triggerRefresh(_nodeId?: string): void {
    this.step();
  }

  triggerPowerMeterRefresh(_meterId?: string): void {
    this.step();
  }

  async pollAll(): Promise<ClusterSnapshot> {
    this.step();
    return this.lastSnapshot;
  }

  getNodeHistory(nodeId: string, range: "2h" | "24h"): HistoryPoint[] {
    const map = range === "24h" ? this.longHistory : this.shortHistory;
    return (map.get(nodeId) ?? []).slice();
  }

  getLastSnapshot(): ClusterSnapshot {
    return this.lastSnapshot;
  }

  /**
   * Deterministic synthetic on-disk model caches for demo mode (zero FS scans
   * or remote calls). Exercises Verified, Probable, and Possible duplicate
   * candidates, cold/loaded/active models, auxiliary mmproj, incomplete downloads,
   * and Ollama orphan blob candidates.
   */
  getModelInventories(): Map<string, NodeModelInventory> {
    const scannedAt = this.lastSnapshot.generatedAt;
    const ds41Rev = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2";
    const qwenGgufDigest =
      "sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08";
    const ds41Bytes = Math.round(74.8 * GiB);
    const qwenGgufBytes = Math.round(21.6 * GiB);
    const llama70bBytes = Math.round(42.5 * GiB);
    const qwenMlx235bBytes = Math.round(132.4 * GiB);
    const gemma26bBytes = Math.round(16.8 * GiB);
    const qwen35MlxBytes = Math.round(19.9 * GiB);
    const gemmaAneBytes = Math.round(5.4 * GiB);
    const mmprojBytes = Math.round(1.1 * GiB);
    const ollamaQwenBytes = Math.round(19.2 * GiB);
    const incompleteDownloadBytes = Math.round(3.4 * GiB);
    const ollamaOrphanBytes = Math.round(4.6 * GiB);

    const out = new Map<string, NodeModelInventory>();

    out.set("spark-1", {
      nodeId: "spark-1",
      nodeName: "DGX Spark 1",
      platform: "dgx-spark",
      status: "ok",
      scannedAt,
      truncated: false,
      rootsScanned: 2,
      rootsSkippedUnsafe: 0,
      totalLogicalBytes: ds41Bytes + qwenGgufBytes + mmprojBytes,
      totalAllocatedBytes: ds41Bytes + qwenGgufBytes + mmprojBytes,
      incompleteBytes: 0,
      orphanBlobCandidateBytes: null,
      models: [
        {
          id: makeOpaqueModelId("mdl", "demo:spark-1:ds41"),
          modelId: "deepseek-ai/DeepSeek-V4.1-Flash",
          displayName: "DeepSeek-V4.1-Flash",
          format: "safetensors",
          quantization: "FP8",
          rootKind: "hf-cache",
          rootLabel: "hf-cache",
          logicalBytes: ds41Bytes,
          allocatedBytes: ds41Bytes,
          incompleteBytes: 0,
          complete: true,
          auxiliary: false,
          contentDigest: null,
          revision: ds41Rev,
          shardCount: 16,
          states: { cached: true, catalog: false, loaded: false, active: false },
        },
        {
          id: makeOpaqueModelId("mdl", "demo:spark-1:qwen-gguf"),
          modelId: "Qwen/Qwen3.5-35B-A3B-Q4_K_M",
          displayName: "Qwen3.5-35B-A3B-Q4_K_M",
          format: "gguf",
          quantization: "Q4_K_M",
          rootKind: "lmstudio",
          rootLabel: "lmstudio",
          logicalBytes: qwenGgufBytes,
          allocatedBytes: qwenGgufBytes,
          incompleteBytes: 0,
          complete: true,
          auxiliary: false,
          contentDigest: qwenGgufDigest,
          revision: null,
          shardCount: 1,
          states: { cached: true, catalog: false, loaded: false, active: false },
        },
        {
          id: makeOpaqueModelId("mdl", "demo:spark-1:mmproj"),
          modelId: "mmproj-Qwen3-VL-F16",
          displayName: "mmproj-Qwen3-VL-F16",
          format: "gguf",
          quantization: "F16",
          rootKind: "lmstudio",
          rootLabel: "lmstudio",
          logicalBytes: mmprojBytes,
          allocatedBytes: mmprojBytes,
          incompleteBytes: 0,
          complete: true,
          auxiliary: true,
          contentDigest: null,
          revision: null,
          shardCount: 1,
          states: { cached: true, catalog: false, loaded: false, active: false },
        },
      ],
    });

    out.set("spark-2", {
      nodeId: "spark-2",
      nodeName: "DGX Spark 2",
      platform: "dgx-spark",
      status: "ok",
      scannedAt,
      truncated: false,
      rootsScanned: 2,
      rootsSkippedUnsafe: 0,
      totalLogicalBytes: ds41Bytes + qwenGgufBytes,
      totalAllocatedBytes: ds41Bytes + qwenGgufBytes,
      incompleteBytes: 0,
      orphanBlobCandidateBytes: null,
      models: [
        {
          id: makeOpaqueModelId("mdl", "demo:spark-2:ds41"),
          modelId: "deepseek-ai/DeepSeek-V4.1-Flash",
          displayName: "DeepSeek-V4.1-Flash",
          format: "safetensors",
          quantization: "FP8",
          rootKind: "hf-cache",
          rootLabel: "hf-cache",
          logicalBytes: ds41Bytes,
          allocatedBytes: ds41Bytes,
          incompleteBytes: 0,
          complete: true,
          auxiliary: false,
          contentDigest: null,
          revision: ds41Rev,
          shardCount: 16,
          states: { cached: true, catalog: false, loaded: false, active: false },
        },
        {
          id: makeOpaqueModelId("mdl", "demo:spark-2:qwen-gguf"),
          modelId: "Qwen/Qwen3.5-35B-A3B-Q4_K_M",
          displayName: "Qwen3.5-35B-A3B-Q4_K_M",
          format: "gguf",
          quantization: "Q4_K_M",
          rootKind: "lmstudio",
          rootLabel: "lmstudio",
          logicalBytes: qwenGgufBytes,
          allocatedBytes: qwenGgufBytes,
          incompleteBytes: 0,
          complete: true,
          auxiliary: false,
          contentDigest: qwenGgufDigest,
          revision: null,
          shardCount: 1,
          states: { cached: true, catalog: false, loaded: false, active: false },
        },
      ],
    });

    out.set("spark-3", {
      nodeId: "spark-3",
      nodeName: "DGX Spark 3",
      platform: "dgx-spark",
      status: "ok",
      scannedAt,
      truncated: false,
      rootsScanned: 2,
      rootsSkippedUnsafe: 0,
      totalLogicalBytes: Math.round(34.2 * GiB) + llama70bBytes,
      totalAllocatedBytes: Math.round(34.2 * GiB) + llama70bBytes,
      incompleteBytes: incompleteDownloadBytes,
      orphanBlobCandidateBytes: null,
      models: [
        {
          id: makeOpaqueModelId("mdl", "demo:spark-3:qwen35-hf"),
          modelId: "Qwen/Qwen3.5-35B-A3B",
          displayName: "Qwen3.5-35B-A3B",
          format: "safetensors",
          quantization: "FP8",
          rootKind: "hf-cache",
          rootLabel: "hf-cache",
          logicalBytes: Math.round(34.2 * GiB),
          allocatedBytes: Math.round(34.2 * GiB),
          incompleteBytes: 0,
          complete: true,
          auxiliary: false,
          contentDigest: null,
          revision: "c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4",
          shardCount: 8,
          states: { cached: true, catalog: false, loaded: false, active: false },
        },
        {
          id: makeOpaqueModelId("mdl", "demo:spark-3:llama70b-gguf"),
          modelId: "Llama-3.3-70B-Instruct-Q4_K_M",
          displayName: "Llama-3.3-70B-Instruct-Q4_K_M",
          format: "gguf",
          quantization: "Q4_K_M",
          rootKind: "lmstudio",
          rootLabel: "lmstudio",
          logicalBytes: llama70bBytes,
          allocatedBytes: llama70bBytes,
          incompleteBytes: incompleteDownloadBytes,
          complete: true,
          auxiliary: false,
          contentDigest: null,
          revision: null,
          shardCount: 2,
          states: { cached: true, catalog: false, loaded: false, active: false },
        },
      ],
    });

    out.set("spark-4", {
      nodeId: "spark-4",
      nodeName: "DGX Spark 4",
      platform: "dgx-spark",
      status: "ok",
      scannedAt,
      truncated: false,
      rootsScanned: 2,
      rootsSkippedUnsafe: 0,
      totalLogicalBytes: ds41Bytes + ollamaQwenBytes,
      totalAllocatedBytes: ds41Bytes + ollamaQwenBytes + ollamaOrphanBytes,
      incompleteBytes: 0,
      orphanBlobCandidateBytes: ollamaOrphanBytes,
      models: [
        {
          id: makeOpaqueModelId("mdl", "demo:spark-4:ds41"),
          modelId: "deepseek-ai/DeepSeek-V4.1-Flash",
          displayName: "DeepSeek-V4.1-Flash",
          format: "safetensors",
          quantization: "FP8",
          rootKind: "hf-cache",
          rootLabel: "hf-cache",
          logicalBytes: ds41Bytes,
          allocatedBytes: ds41Bytes,
          incompleteBytes: 0,
          complete: true,
          auxiliary: false,
          contentDigest: null,
          revision: ds41Rev,
          shardCount: 16,
          states: { cached: true, catalog: false, loaded: false, active: false },
        },
        {
          id: makeOpaqueModelId("mdl", "demo:spark-4:ollama-qwen3"),
          modelId: "qwen3:32b",
          displayName: "qwen3:32b",
          format: "ollama",
          quantization: "Q4_K_M",
          rootKind: "ollama",
          rootLabel: "ollama",
          logicalBytes: ollamaQwenBytes,
          allocatedBytes: ollamaQwenBytes,
          incompleteBytes: 0,
          complete: true,
          auxiliary: false,
          contentDigest:
            "sha256:4b227777d4dd1fc61c6f884f48641d02b4d121d3fd328cb08b5531fcacdabf8a",
          revision: null,
          shardCount: null,
          states: { cached: true, catalog: false, loaded: false, active: false },
        },
      ],
    });

    const studioLlamaBytes = Math.round(42.7 * GiB);
    out.set("studio-1", {
      nodeId: "studio-1",
      nodeName: "Mac Studio 1",
      platform: "apple-silicon",
      status: "ok",
      scannedAt,
      truncated: false,
      rootsScanned: 3,
      rootsSkippedUnsafe: 0,
      totalLogicalBytes:
        qwenMlx235bBytes + gemma26bBytes + studioLlamaBytes + qwen35MlxBytes,
      totalAllocatedBytes:
        qwenMlx235bBytes + gemma26bBytes + studioLlamaBytes + qwen35MlxBytes,
      incompleteBytes: 0,
      orphanBlobCandidateBytes: null,
      models: [
        {
          id: makeOpaqueModelId("mdl", "demo:studio-1:qwen235b-mlx"),
          modelId: "mlx-community/Qwen3-235B-A22B-4bit",
          displayName: "Qwen3-235B-A22B-4bit",
          format: "mlx",
          quantization: "4bit",
          rootKind: "hf-cache",
          rootLabel: "hf-cache",
          logicalBytes: qwenMlx235bBytes,
          allocatedBytes: qwenMlx235bBytes,
          incompleteBytes: 0,
          complete: true,
          auxiliary: false,
          contentDigest: null,
          revision: "e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6",
          shardCount: 28,
          states: { cached: true, catalog: false, loaded: false, active: false },
        },
        {
          id: makeOpaqueModelId("mdl", "demo:studio-1:gemma26b"),
          modelId: "Gemma-4-26B-A4B-IT",
          displayName: "Gemma-4-26B-A4B-IT",
          format: "gguf",
          quantization: "Q4_K_M",
          rootKind: "lmstudio",
          rootLabel: "lmstudio",
          logicalBytes: gemma26bBytes,
          allocatedBytes: gemma26bBytes,
          incompleteBytes: 0,
          complete: true,
          auxiliary: false,
          contentDigest: null,
          revision: null,
          shardCount: 1,
          states: { cached: true, catalog: false, loaded: false, active: false },
        },
        {
          id: makeOpaqueModelId("mdl", "demo:studio-1:llama70b-gguf"),
          modelId: "Llama-3.3-70B-Instruct-Q4_K_M",
          displayName: "Llama-3.3-70B-Instruct-Q4_K_M",
          format: "gguf",
          quantization: "Q4_K_M",
          rootKind: "lmstudio",
          rootLabel: "lmstudio",
          logicalBytes: studioLlamaBytes,
          allocatedBytes: studioLlamaBytes,
          incompleteBytes: 0,
          complete: true,
          auxiliary: false,
          contentDigest: null,
          revision: null,
          shardCount: 2,
          states: { cached: true, catalog: false, loaded: false, active: false },
        },
        {
          id: makeOpaqueModelId("mdl", "demo:studio-1:qwen35-mlx"),
          modelId: "mlx-community/Qwen3.5-35B-A3B-4bit",
          displayName: "Qwen3.5-35B-A3B-4bit",
          format: "mlx",
          quantization: "4bit",
          rootKind: "mlx-cache",
          rootLabel: "mlx-cache",
          logicalBytes: qwen35MlxBytes,
          allocatedBytes: qwen35MlxBytes,
          incompleteBytes: 0,
          complete: true,
          auxiliary: false,
          contentDigest: null,
          revision: null,
          shardCount: 4,
          states: { cached: true, catalog: false, loaded: false, active: false },
        },
      ],
    });

    out.set("mini-ane", {
      nodeId: "mini-ane",
      nodeName: "Mac mini ANE",
      platform: "apple-silicon",
      status: "ok",
      scannedAt,
      truncated: false,
      rootsScanned: 1,
      rootsSkippedUnsafe: 0,
      totalLogicalBytes: gemmaAneBytes,
      totalAllocatedBytes: gemmaAneBytes,
      incompleteBytes: 0,
      orphanBlobCandidateBytes: null,
      models: [
        {
          id: makeOpaqueModelId("mdl", "demo:mini-ane:gemma-ane"),
          modelId: "Gemma-4-E4B-IT-ANE",
          displayName: "Gemma-4-E4B-IT-ANE",
          format: "mlx",
          quantization: "4bit",
          rootKind: "mlx-cache",
          rootLabel: "mlx-cache",
          logicalBytes: gemmaAneBytes,
          allocatedBytes: gemmaAneBytes,
          incompleteBytes: 0,
          complete: true,
          auxiliary: false,
          contentDigest: null,
          revision: null,
          shardCount: 2,
          states: { cached: true, catalog: false, loaded: false, active: false },
        },
      ],
    });

    return out;
  }

  start(): void {
    if (this.timer) return;
    const intervalMs = this.configStore.getPollIntervalMs();
    this.timer = setInterval(() => {
      this.step();
    }, intervalMs);
  }

  stop(): void {
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
  }

  async dispose(_timeoutMs = 3000): Promise<DisposeResult> {
    this.stop();
    return { clean: true, dirtyStores: [] };
  }

  private buildInitialDailyHistory(now: number): DailyTokenBucket[] {
    const a = this.tokenAcc;
    const demoModels: Array<{
      model: string;
      backend: EngineBackend;
      prompt: number;
      uncached: number;
      cached: number;
      output: number;
      phase: number;
    }> = [
      {
        model: "DeepSeek-V4.1-Flash",
        backend: "ds41-fast",
        prompt: a.ds41Prompt,
        uncached: a.ds41Prompt - a.ds41Cached,
        cached: a.ds41Cached,
        output: a.ds41Out,
        phase: 0.2,
      },
      {
        model: "Qwen3-235B-A22B-4bit",
        backend: "mlx-serve",
        prompt: a.mlxPrompt,
        uncached: a.mlxPrompt - a.mlxCached,
        cached: a.mlxCached,
        output: a.mlxOut,
        phase: 1.1,
      },
      {
        model: "Qwen3.5-35B-A3B",
        backend: "hyperflare",
        prompt: a.hfPrompt + a.hfCached,
        uncached: a.hfPrompt,
        cached: a.hfCached,
        output: a.hfOut,
        phase: 2.0,
      },
      {
        model: "Gemma-4-26B-A4B-IT",
        backend: "sushi",
        prompt: a.sushiPrompt,
        uncached: a.sushiPrompt - a.sushiCached,
        cached: a.sushiCached,
        output: a.sushiOut,
        phase: 2.9,
      },
      {
        model: "Gemma-4-E4B-IT-ANE",
        backend: "anemll-forge",
        prompt: a.anePrompt,
        uncached: a.anePrompt - a.aneCached,
        cached: a.aneCached,
        output: a.aneOut,
        phase: 3.7,
      },
    ];

    const days = 30;
    const buckets: DailyTokenBucket[] = [];
    for (let i = days - 1; i >= 0; i--) {
      const date = utcDateKey(now - i * DAY_MS);
      const dayIdx = days - 1 - i;
      const peakDecodeTps = round1(134 + Math.sin(dayIdx * 0.45) * 18 + (dayIdx % 3) * 4.2);
      const peakPrefillTps = round1(2650 + Math.cos(dayIdx * 0.37) * 380 + (dayIdx % 4) * 95);
      const peakFleetDecodeTps = Math.max(
        peakDecodeTps,
        round1(368 + Math.sin(dayIdx * 0.45) * 38 + (dayIdx % 4) * 14.2),
      );
      const peakFleetPrefillTps = Math.max(
        peakPrefillTps,
        round1(6320 + Math.cos(dayIdx * 0.37) * 740 + (dayIdx % 4) * 195),
      );
      buckets.push({
        date,
        promptTokens: 0,
        uncachedPromptTokens: 0,
        cachedTokens: 0,
        outputTokens: 0,
        estimatedCostUsd: 0,
        cacheSavingsUsd: 0,
        peakDecodeTps,
        peakPrefillTps,
        peakFleetDecodeTps,
        peakFleetPrefillTps,
        models: [],
      });
    }

    // Distribute each demo model's cumulative totals across the 30 days with realistic
    // weekday/weekend rhythm and an upward recent-week trend so 7d vs 30d vs All-Time pop cleanly.
    for (const dm of demoModels) {
      const weights: number[] = [];
      let sumW = 0;
      for (let d = 0; d < days; d++) {
        const trend = 0.72 + (d / (days - 1)) * 0.56;
        const rhythm = 0.78 + 0.28 * Math.sin(d * 0.9 + dm.phase);
        const weekendDip = d % 7 === 5 || d % 7 === 6 ? 0.65 : 1.08;
        const w = Math.max(0.15, trend * rhythm * weekendDip);
        weights.push(w);
        sumW += w;
      }

      let remU = dm.uncached;
      let remC = dm.cached;
      let remO = dm.output;
      for (let d = 0; d < days; d++) {
        const isLast = d === days - 1;
        const frac = weights[d] / sumW;
        const dayU = isLast ? remU : Math.min(remU, Math.round(dm.uncached * frac));
        const dayC = isLast ? remC : Math.min(remC, Math.round(dm.cached * frac));
        const dayO = isLast ? remO : Math.min(remO, Math.round(dm.output * frac));
        remU -= dayU;
        remC -= dayC;
        remO -= dayO;
        const dayP = dayU + dayC;
        const { costUsd, savingsUsd } = computeDemoModelCost(
          dm.model,
          dayU,
          dayC,
          dayO,
        );
        const bucket = buckets[d];
        bucket.promptTokens += dayP;
        bucket.uncachedPromptTokens += dayU;
        bucket.cachedTokens += dayC;
        bucket.outputTokens += dayO;
        bucket.estimatedCostUsd += costUsd;
        bucket.cacheSavingsUsd += savingsUsd;
        bucket.models!.push({
          model: dm.model,
          backend: dm.backend,
          promptTokens: dayP,
          uncachedPromptTokens: dayU,
          cachedTokens: dayC,
          outputTokens: dayO,
          estimatedCostUsd: costUsd,
          cacheSavingsUsd: savingsUsd,
        });
      }
    }

    return buckets;
  }

  private creditDemoDailyDelta(
    now: number,
    model: string,
    backend: EngineBackend,
    uncached: number,
    cached: number,
    output: number,
  ): void {
    const date = utcDateKey(now);
    let bucket = this.dailyHistory[this.dailyHistory.length - 1];
    if (!bucket || bucket.date !== date) {
      bucket = {
        date,
        promptTokens: 0,
        uncachedPromptTokens: 0,
        cachedTokens: 0,
        outputTokens: 0,
        estimatedCostUsd: 0,
        cacheSavingsUsd: 0,
        peakDecodeTps: 158.6,
        peakPrefillTps: 3140.0,
        peakFleetDecodeTps: 382.0,
        peakFleetPrefillTps: 6600.0,
        models: [],
      };
      this.dailyHistory.push(bucket);
      if (this.dailyHistory.length > 90) {
        this.dailyHistory.shift();
      }
    }
    const prompt = uncached + cached;
    const { costUsd, savingsUsd } = computeDemoModelCost(
      model,
      uncached,
      cached,
      output,
    );
    bucket.promptTokens += prompt;
    bucket.uncachedPromptTokens += uncached;
    bucket.cachedTokens += cached;
    bucket.outputTokens += output;
    bucket.estimatedCostUsd += costUsd;
    bucket.cacheSavingsUsd += savingsUsd;
    if (!bucket.models) bucket.models = [];
    let entry: DailyTokenModelStats | undefined = bucket.models.find(
      (m) => m.model === model && m.backend === backend,
    );
    if (!entry) {
      entry = {
        model,
        backend,
        promptTokens: prompt,
        uncachedPromptTokens: uncached,
        cachedTokens: cached,
        outputTokens: output,
        estimatedCostUsd: costUsd,
        cacheSavingsUsd: savingsUsd,
      };
      bucket.models.push(entry);
    } else {
      entry.promptTokens += prompt;
      entry.uncachedPromptTokens += uncached;
      entry.cachedTokens += cached;
      entry.outputTokens += output;
      entry.estimatedCostUsd += costUsd;
      entry.cacheSavingsUsd += savingsUsd;
    }
  }

  getTokenSummary(): TokenSummary {
    return this.lastSnapshot.tokenSummary!;
  }

  isPricingSyncEnabled(): boolean {
    return false;
  }

  getPricingState(): LivePricingState {
    return (
      this.lastSnapshot.pricingState ?? {
        source: "builtin-snapshot",
        fetchedAt: null,
        syncEnabled: false,
        modelCount: MODEL_PRICING_PROFILES.length + FRONTIER_BENCHMARKS.length,
        lastError: null,
        rates: {},
      }
    );
  }

  /**
   * Advances the synthetic cluster by one tick (optionally at an explicit timestamp)
   * and returns the newly generated snapshot. Useful for deterministic replay & benchmarks.
   */
  stepTick(nowMs?: number): ClusterSnapshot {
    this.step(nowMs);
    return this.lastSnapshot;
  }

  private step(nowMs?: number): void {
    this.tick += 1;
    const now = nowMs ?? this.nowFn();
    // Advance cumulative demo tokens gently
    this.tokenAcc.ds41Prompt += 1450;
    this.tokenAcc.ds41Cached += 1100;
    this.tokenAcc.ds41Out += 355;
    this.tokenAcc.hfPrompt += 320;
    this.tokenAcc.hfCached += 890;
    this.tokenAcc.hfOut += 240;
    this.tokenAcc.anePrompt += 410;
    this.tokenAcc.aneCached += 280;
    this.tokenAcc.aneOut += 295;

    this.creditDemoDailyDelta(now, "DeepSeek-V4.1-Flash", "ds41-fast", 350, 1100, 355);
    this.creditDemoDailyDelta(now, "Qwen3.5-35B-A3B", "hyperflare", 320, 890, 240);
    this.creditDemoDailyDelta(now, "Gemma-4-E4B-IT-ANE", "anemll-forge", 130, 280, 295);

    const snap = this.buildSnapshot(now);
    this.lastSnapshot = snap;

    // Advance synthetic passive comparison & energy stores on each demo tick
    this.comparisonStore.observeClusterSnapshot(
      snap.nodes,
      snap.topology.tpGroups,
      now,
    );
    const demoPollMs = this.configStore.getPollIntervalMs();
    const demoMetersById = new Map(
      this.configStore.getPowerMeters().map((m) => [m.id, m]),
    );
    const demoAllNodes = this.configStore.getNodes();
    for (const meter of snap.powerMeters ?? []) {
      const coveredSet = new Set(meter.nodeIds);
      const coveredNodes = snap.nodes.filter((n) => coveredSet.has(n.id));
      this.energyStore.observeMeterPoll(meter, this.tick, {
        nowMs: now,
        pollIntervalMs: Math.max(3000, demoPollMs),
        coveredNodes,
        allNodes: snap.nodes,
        tpGroups: snap.topology.tpGroups,
      });
      const meterCfg = demoMetersById.get(meter.id);
      if (meterCfg) {
        this.calibrationStore.observeMeterPoll({
          meterConfig: meterCfg,
          meterSnapshot: meter,
          pollSeq: this.tick,
          coveredNodeConfigs: demoAllNodes.filter((n) => coveredSet.has(n.id)),
          coveredNodeSnapshots: coveredNodes,
          nowMs: now,
          pollIntervalMs: Math.max(3000, demoPollMs),
        });
      }
    }
    for (const node of snap.nodes) {
      this.energyStore.observeNodeSnapshot(node, {
        nowMs: now,
        pollIntervalMs: demoPollMs,
        allNodes: snap.nodes,
        tpGroups: snap.topology.tpGroups,
        activeMeters: snap.powerMeters ?? [],
      });
    }
    this.energyStore.recordCoincidentSample(
      snap.nodes,
      snap.powerMeters ?? [],
      now,
      demoPollMs,
    );
    this.achievementStore.observeClusterSnapshot({
      configuredNodes: demoAllNodes,
      nodes: snap.nodes,
      powerMeters: snap.powerMeters ?? [],
      topology: snap.topology,
      tokenRows: snap.tokenTotals,
      tokenSummary: snap.tokenSummary!,
      lifetimeEnergy: this.energyStore.getLifetimeMeasuredKwh(),
      nowMs: now,
      pollIntervalMs: demoPollMs,
    });
    snap.achievementsSummary = this.achievementStore.getCompactSummary();

    const shortCutoff = now - SHORT_HISTORY_WINDOW_MS;
    const longCutoff = now - LONG_HISTORY_WINDOW_MS;
    const curLongBucket = Math.floor(now / LONG_HISTORY_BUCKET_MS);

    for (const node of snap.nodes) {
      const primary = node.engines.filter((e) => e.role !== "follower" && e.role !== "sidecar");
      const dec = primary.reduce((s, e) => s + (e.decodeTps ?? 0), 0);
      const pre = primary.reduce((s, e) => s + (e.prefillTps ?? 0), 0);
      const rx = node.rdma.reduce((s, r) => s + (r.rdmaRxBytesPerSec ?? r.rxBytesPerSec ?? 0), 0);
      const tx = node.rdma.reduce((s, r) => s + (r.rdmaTxBytesPerSec ?? r.txBytesPerSec ?? 0), 0);
      const point: HistoryPoint = {
        ts: now,
        gpuUtilPct: node.gpu?.utilPct ?? null,
        gpuTempC: node.gpu?.tempC ?? null,
        gpuPowerW: node.gpu?.powerW ?? null,
        systemPowerW:
          node.platform === "apple-silicon"
            ? (node.gpu?.systemPowerW ?? node.cpu?.packagePowerW ?? null)
            : (node.gpu?.systemPowerW ?? null),
        cpuUtilPct: node.cpu?.utilPct ?? null,
        cpuPowerW: node.cpu?.cpuPowerW ?? null,
        anePowerW: node.ane?.powerW ?? null,
        aneUtilPct: node.ane?.utilPct ?? null,
        memUsedPct: node.memory ? round1((node.memory.usedBytes / node.memory.totalBytes) * 100) : null,
        memAvailGiB: node.memory?.availableBytes != null ? round1(node.memory.availableBytes / GiB) : null,
        decodeTps: dec > 0 ? round1(dec) : null,
        prefillTps: pre > 0 ? round1(pre) : null,
        roceRxMBps: round1(rx / MB),
        roceTxMBps: round1(tx / MB),
        kvCachePct: primary[0]?.kvCachePct ?? null,
      };

      const shortSeries = this.shortHistory.get(node.id);
      if (shortSeries) {
        shortSeries.push(point);
        while (shortSeries.length > 1 && shortSeries[0].ts < shortCutoff) {
          shortSeries.shift();
        }
        if (shortSeries.length > SHORT_HISTORY_MAX_POINTS) {
          shortSeries.splice(0, shortSeries.length - SHORT_HISTORY_MAX_POINTS);
        }
      }

      const longSeries = this.longHistory.get(node.id);
      if (longSeries) {
        const tail = longSeries[longSeries.length - 1];
        if (
          !tail ||
          Math.floor(tail.ts / LONG_HISTORY_BUCKET_MS) < curLongBucket
        ) {
          longSeries.push({ ...point });
        } else {
          longSeries[longSeries.length - 1] = { ...point };
        }
        while (longSeries.length > 1 && longSeries[0].ts < longCutoff) {
          longSeries.shift();
        }
        if (longSeries.length > LONG_HISTORY_MAX_POINTS) {
          longSeries.splice(0, longSeries.length - LONG_HISTORY_MAX_POINTS);
        }
      }
    }

    this.fleetHistory.push({
      ts: now,
      decodeTps: snap.summary.totalDecodeTps,
      prefillTps: snap.summary.totalPrefillTps,
      powerW: snap.summary.totalPowerW ?? 0,
      memUsedPct:
        snap.summary.totalMemoryBytes > 0
          ? round1((snap.summary.usedMemoryBytes / snap.summary.totalMemoryBytes) * 100)
          : 0,
      activeRequests: snap.summary.activeRequests,
    });
    if (this.fleetHistory.length > 180) this.fleetHistory.shift();

    for (const listener of this.snapshotListeners) {
      try {
        listener(snap);
      } catch {
        // Ignore subscriber error
      }
    }
  }

  private buildTokenRows(now: number): TokenTotalRow[] {
    const a = this.tokenAcc;
    return [
      {
        key: "spark-1::ds41-fast::DeepSeek-V4.1-Flash",
        nodeId: "spark-1",
        nodeName: "DGX Spark 1",
        backend: "ds41-fast",
        model: "DeepSeek-V4.1-Flash",
        promptTokens: a.ds41Prompt,
        uncachedPromptTokens: a.ds41Prompt - a.ds41Cached,
        cachedTokens: a.ds41Cached,
        outputTokens: a.ds41Out,
        attribution: "engine-wide",
        peakDecodeTps: 158.6,
        peakPrefillTps: 3140.0,
        firstSeenTs: this.firstRecordedAt,
        lastUpdatedTs: now,
      },
      {
        key: "studio-1::mlx-serve::Qwen3-235B-A22B-4bit",
        nodeId: "studio-1",
        nodeName: "Mac Studio 1",
        backend: "mlx-serve",
        model: "Qwen3-235B-A22B-4bit",
        promptTokens: a.mlxPrompt,
        uncachedPromptTokens: a.mlxPrompt - a.mlxCached,
        cachedTokens: a.mlxCached,
        outputTokens: a.mlxOut,
        attribution: "per-model",
        peakDecodeTps: 54.2,
        peakPrefillTps: 812.0,
        firstSeenTs: this.firstRecordedAt,
        lastUpdatedTs: now - 12_000,
      },
      {
        key: "spark-3::hyperflare::Qwen3.5-35B-A3B",
        nodeId: "spark-3",
        nodeName: "DGX Spark 3",
        backend: "hyperflare",
        model: "Qwen3.5-35B-A3B",
        promptTokens: a.hfPrompt + a.hfCached,
        uncachedPromptTokens: a.hfPrompt,
        cachedTokens: a.hfCached,
        outputTokens: a.hfOut,
        attribution: "engine-wide",
        peakDecodeTps: 108.4,
        peakPrefillTps: 2180.0,
        firstSeenTs: this.firstRecordedAt,
        lastUpdatedTs: now,
      },
      {
        key: "studio-1::sushi::Gemma-4-26B-A4B-IT",
        nodeId: "studio-1",
        nodeName: "Mac Studio 1",
        backend: "sushi",
        model: "Gemma-4-26B-A4B-IT",
        promptTokens: a.sushiPrompt,
        uncachedPromptTokens: a.sushiPrompt - a.sushiCached,
        cachedTokens: a.sushiCached,
        outputTokens: a.sushiOut,
        attribution: "engine-wide",
        peakDecodeTps: 132.0,
        peakPrefillTps: 1640.0,
        firstSeenTs: this.firstRecordedAt,
        lastUpdatedTs: now - 35_000,
      },
      {
        key: "mini-ane::anemll-forge::Gemma-4-E4B-IT-ANE",
        nodeId: "mini-ane",
        nodeName: "Mac mini ANE",
        backend: "anemll-forge",
        model: "Gemma-4-E4B-IT-ANE",
        promptTokens: a.anePrompt,
        uncachedPromptTokens: a.anePrompt - a.aneCached,
        cachedTokens: a.aneCached,
        outputTokens: a.aneOut,
        attribution: "engine-wide",
        peakDecodeTps: 131.5,
        peakPrefillTps: 1590.0,
        firstSeenTs: this.firstRecordedAt,
        lastUpdatedTs: now,
      },
    ];
  }

  private buildSnapshot(now: number): ClusterSnapshot {
    const nodes: NodeSnapshot[] = [
      buildSparkNode(1, now, this.tick, this.tokenAcc, (this.shortHistory.get("spark-1") ?? []).slice(-60)),
      buildSparkNode(2, now, this.tick, this.tokenAcc, (this.shortHistory.get("spark-2") ?? []).slice(-60)),
      buildSparkNode(3, now, this.tick, this.tokenAcc, (this.shortHistory.get("spark-3") ?? []).slice(-60)),
      buildSparkNode(4, now, this.tick, this.tokenAcc, (this.shortHistory.get("spark-4") ?? []).slice(-60)),
      buildStudioNode(now, this.tick, this.tokenAcc, (this.shortHistory.get("studio-1") ?? []).slice(-60)),
      buildMiniAneNode(now, this.tick, this.tokenAcc, (this.shortHistory.get("mini-ane") ?? []).slice(-60)),
    ];

    const topology = buildClusterTopology(nodes);
    const tokenTotals = this.buildTokenRows(now);

    let enginesOnline = 0;
    let totalDecodeTps = 0;
    let totalPrefillTps = 0;
    let totalSensorPowerW = 0;
    let dgxSensorPowerW = 0;
    let unmeteredSensorPowerW = 0;
    let totalMemoryBytes = 0;
    let usedMemoryBytes = 0;
    let availableMemoryBytes = 0;
    let activeRequests = 0;
    let waitingRequests = 0;
    let totalRoceBps = 0;

    const meteredNodeIds = new Set(["spark-1", "spark-2", "spark-3", "spark-4"]);

    for (const node of nodes) {
      const nodeSensorW =
        node.platform === "apple-silicon"
          ? (node.gpu?.systemPowerW ??
            node.cpu?.packagePowerW ??
            node.gpu?.powerW ??
            0)
          : (node.gpu?.systemPowerW ?? node.gpu?.powerW ?? 0);
      totalSensorPowerW += nodeSensorW;
      if (meteredNodeIds.has(node.id)) {
        dgxSensorPowerW += nodeSensorW;
      } else {
        unmeteredSensorPowerW += nodeSensorW;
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
        if (eng.status === "online" || eng.status === "warming") enginesOnline += 1;
        if (eng.decodeTps != null) totalDecodeTps += eng.decodeTps;
        if (eng.prefillTps != null) totalPrefillTps += eng.prefillTps;
        if (eng.activeRequests != null) activeRequests += eng.activeRequests;
        if (eng.slots.waiting != null) waitingRequests += eng.slots.waiting;
      }
    }

    const dgxWallWatts = round1(
      dgxSensorPowerW * 1.35 + meteredNodeIds.size * 25 + wave(this.tick, 0.6, 6),
    );
    const dgxVoltageV = round1(231.2 + wave(this.tick, 0.3, 0.8));
    const dgxCurrentA = Math.round((dgxWallWatts / dgxVoltageV) * 1000) / 1000;
    const dgxRoundedSensorW = round1(dgxSensorPowerW);
    if (!this.demoMeterOffline) {
      this.lastDemoMeterOnlineAt = now;
    }

    const rawDemoMeter: PowerMeterSnapshot = this.demoMeterOffline
      ? {
          id: "dgx-cluster-plug",
          name: "DGX Cluster Wall Plug",
          type: "meross-lan",
          host: "192.0.2.46",
          nodeIds: ["spark-1", "spark-2", "spark-3", "spark-4"],
          status: "offline",
          healthState: "outage",
          scope: "wall-ac",
          watts: null,
          voltageV: null,
          currentA: null,
          sensorPowerW: dgxRoundedSensorW,
          overheadW: null,
          observedAt: this.lastDemoMeterOnlineAt,
          pollLatencyMs: null,
          error: "Simulated wall meter outage",
        }
      : {
          id: "dgx-cluster-plug",
          name: "DGX Cluster Wall Plug",
          type: "meross-lan",
          host: "192.0.2.46",
          nodeIds: ["spark-1", "spark-2", "spark-3", "spark-4"],
          status: "online",
          healthState: "normal",
          scope: "wall-ac",
          watts: dgxWallWatts,
          voltageV: dgxVoltageV,
          currentA: dgxCurrentA,
          sensorPowerW: dgxRoundedSensorW,
          overheadW: Math.max(0, round1(dgxWallWatts - dgxRoundedSensorW)),
          observedAt: now,
          pollLatencyMs: 34,
          error: null,
        };

    const demoMeterConfig = this.configStore
      .getPowerMeters()
      .find((m) => m.id === rawDemoMeter.id);
    const demoCalibration = demoMeterConfig
      ? this.calibrationStore.buildSnapshotForMeter({
          meterConfig: demoMeterConfig,
          meterSnapshot: rawDemoMeter,
          coveredNodeConfigs: this.configStore
            .getNodes()
            .filter((n) => meteredNodeIds.has(n.id)),
          coveredNodeSnapshots: nodes.filter((n) => meteredNodeIds.has(n.id)),
          nowMs: now,
          pollIntervalMs: this.configStore.getPollIntervalMs(),
        })
      : null;

    const powerMeters: PowerMeterSnapshot[] = [
      {
        ...rawDemoMeter,
        ...(demoCalibration !== null ? { calibration: demoCalibration } : {}),
      },
    ];
    const totalPowerW = this.demoMeterOffline
      ? round1(totalSensorPowerW)
      : round1(dgxWallWatts + unmeteredSensorPowerW);

    const roundedDecodeTps = round1(totalDecodeTps);
    const roundedPrefillTps = round1(totalPrefillTps);
    if (
      roundedDecodeTps > 0 &&
      (this.peakFleetDecodeTps === null ||
        roundedDecodeTps > this.peakFleetDecodeTps)
    ) {
      this.peakFleetDecodeTps = roundedDecodeTps;
      this.peakFleetDecodeAt = now;
    }
    if (
      roundedPrefillTps > 0 &&
      (this.peakFleetPrefillTps === null ||
        roundedPrefillTps > this.peakFleetPrefillTps)
    ) {
      this.peakFleetPrefillTps = roundedPrefillTps;
      this.peakFleetPrefillAt = now;
    }
    const todayBucket = this.dailyHistory[this.dailyHistory.length - 1];
    if (todayBucket && todayBucket.date === utcDateKey(now)) {
      if (
        roundedDecodeTps > 0 &&
        (todayBucket.peakFleetDecodeTps === null ||
          todayBucket.peakFleetDecodeTps === undefined ||
          roundedDecodeTps > todayBucket.peakFleetDecodeTps)
      ) {
        todayBucket.peakFleetDecodeTps = roundedDecodeTps;
      }
      if (
        roundedPrefillTps > 0 &&
        (todayBucket.peakFleetPrefillTps === null ||
          todayBucket.peakFleetPrefillTps === undefined ||
          roundedPrefillTps > todayBucket.peakFleetPrefillTps)
      ) {
        todayBucket.peakFleetPrefillTps = roundedPrefillTps;
      }
    }

    const totalOutputTokens = tokenTotals.reduce((s, r) => s + r.outputTokens, 0);
    const totalPromptTokens = tokenTotals.reduce((s, r) => s + r.promptTokens, 0);
    const totalUncachedPromptTokens = tokenTotals.reduce(
      (s, r) => s + (r.uncachedPromptTokens ?? Math.max(0, r.promptTokens - r.cachedTokens)),
      0,
    );
    const totalCachedTokens = tokenTotals.reduce((s, r) => s + r.cachedTokens, 0);

    const tokenSummary: TokenSummary = {
      promptTokens: totalPromptTokens,
      uncachedPromptTokens: totalUncachedPromptTokens,
      cachedTokens: totalCachedTokens,
      outputTokens: totalOutputTokens,
      archivedRowCount: 0,
      archivedPromptTokens: 0,
      archivedUncachedPromptTokens: 0,
      archivedCachedTokens: 0,
      archivedOutputTokens: 0,
      archivedEstimatedCostUsd: 0,
      archivedInputCostUsd: 0,
      archivedCachedInputCostUsd: 0,
      archivedOutputCostUsd: 0,
      archivedCacheSavingsUsd: 0,
      archivedFrontierCostUsd: {},
      dailyHistory: this.dailyHistory.map((b) => ({
        ...b,
        ...(b.models ? { models: b.models.map((m) => ({ ...m })) } : {}),
      })),
      firstRecordedAt: this.firstRecordedAt,
      peakFleetDecodeTps: this.peakFleetDecodeTps,
      peakFleetPrefillTps: this.peakFleetPrefillTps,
      peakFleetDecodeAt: this.peakFleetDecodeAt,
      peakFleetPrefillAt: this.peakFleetPrefillAt,
    };

    const summary: FleetSummary = {
      nodesOnline: nodes.length,
      nodesTotal: nodes.length,
      nodesConfigured: nodes.length,
      nodesDisabled: 0,
      enginesOnline,
      totalDecodeTps: roundedDecodeTps,
      totalPrefillTps: roundedPrefillTps,
      totalPowerW: round1(totalPowerW),
      totalSensorPowerW: round1(totalSensorPowerW),
      totalWallMeterPowerW: this.demoMeterOffline ? null : dgxWallWatts,
      wallMeteredNodeCount: this.demoMeterOffline ? 0 : meteredNodeIds.size,
      totalMemoryBytes,
      usedMemoryBytes,
      availableMemoryBytes,
      activeRequests,
      waitingRequests,
      totalOutputTokens,
      totalPromptTokens,
      totalRoceThroughputMBps: round1(totalRoceBps / MB),
      alertCounts: { critical: 0, warning: 0, info: 0 },
      recentHistory: this.fleetHistory.slice(-60),
    };

    const pricingState: LivePricingState = {
      source: "builtin-snapshot",
      fetchedAt: null,
      syncEnabled: false,
      modelCount: MODEL_PRICING_PROFILES.length + FRONTIER_BENCHMARKS.length,
      lastError: null,
      rates: {},
    };

    return {
      version: APP_VERSION,
      generatedAt: now,
      pollIntervalMs: this.configStore.getPollIntervalMs(),
      summary,
      nodes,
      powerMeters,
      topology,
      alerts: [],
      tokenTotals,
      tokenSummary,
      pricingState,
      activity: this.activity.slice(),
      achievementsSummary: this.achievementStore.getCompactSummary(),
    };
  }
}

export function createDemoCluster(options?: DemoClusterOptions): {
  configStore: ConfigStore;
  clusterManager: DemoClusterManager;
} {
  const configStore = new ConfigStore(buildDemoConfig());
  const clusterManager = new DemoClusterManager(configStore, options);
  return { configStore, clusterManager };
}
