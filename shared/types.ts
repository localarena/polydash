export type PlatformType =
  | "dgx-spark"
  | "apple-silicon"
  | "linux-gpu"
  | "lucebox"
  | "http-endpoint";

/** Canonical minimum node staleness window shared across server and UI. */
export const NODE_STALE_MS = 20_000;
export const NODE_STALE_POLL_MULTIPLIER = 6;

export function getNodeStaleThresholdMs(pollIntervalMs = 2500): number {
  const safePoll =
    Number.isFinite(pollIntervalMs) && pollIntervalMs > 0
      ? pollIntervalMs
      : 2500;
  return Math.max(NODE_STALE_MS, safePoll * NODE_STALE_POLL_MULTIPLIER);
}

export type NodeStatus = "online" | "degraded" | "offline" | "sleeping";

export type NodeRole = "head" | "follower" | "standalone";

export type NodeConnectionMode = "ssh" | "local" | "http";

export interface UnavailableMetric {
  metric: string;
  reason: string;
}

export interface NodeConfig {
  id: string;
  name: string;
  platform: PlatformType;
  host: string;
  connection: NodeConnectionMode;
  isLocal?: boolean;
  lanIp?: string;
  tailscaleIp?: string;
  ringIp?: string;
  sshUser?: string;
  sshPort?: number;
  apiPort?: number;
  webUiPort?: number;
  apiKey?: string;
  hasApiKey?: boolean;
  sleepTolerant?: boolean;
  /** Strictly opt-in on-disk model cache scanning (defaults to false/omitted). */
  scanModelCaches?: boolean;
  /** Optional validated absolute local directories to scan when scanModelCaches is true (max 16). */
  modelDirs?: string[];
  enabled: boolean;
  order: number;
  tags?: string[];
  llmPorts?: number[];
  extraPorts?: number[];
  ignoredPorts?: number[];
  notes?: string;
}

export interface NodeStaticInfo {
  hostname: string;
  os: string | null;
  kernel: string | null;
  arch: string | null;
  chipLabel: string;
  cpuModel: string | null;
  cpuCores: number | null;
  gpuModel: string | null;
  gpuCoreCount?: number | null;
  tflopsFp16?: number | null;
  driverVersion: string | null;
  cudaVersion: string | null;
  lanIp: string | null;
  tailscaleIp: string | null;
  ringIp: string | null;
  totalMemoryBytes: number | null;
}

export interface GpuProcess {
  pid: number;
  name: string;
  gpuMemMiB: number | null;
  rssMiB?: number | null;
  command?: string | null;
  gpuIndex?: number | null;
  gpuUuid?: string | null;
}

export interface PcieInfo {
  gen: number | null;
  maxGen: number | null;
  width: number | null;
  maxWidth: number | null;
}

export interface GpuDeviceMetrics {
  index: number;
  uuid?: string | null;
  name: string | null;
  unifiedMemory?: boolean;
  utilPct: number | null;
  memUtilPct: number | null;
  tempC: number | null;
  powerW: number | null;
  powerLimitW: number | null;
  smClockMhz: number | null;
  maxSmClockMhz: number | null;
  graphicsClockMhz: number | null;
  pstate: string | null;
  throttling: boolean;
  throttleReasons?: string[];
  vramTotalBytes: number | null;
  vramUsedBytes: number | null;
  vramFreeBytes: number | null;
  pcie?: PcieInfo | null;
}

export interface GpuMetrics {
  name: string | null;
  utilPct: number | null;
  memUtilPct: number | null;
  tempC: number | null;
  powerW: number | null;
  powerAvgW: number | null;
  powerLimitW: number | null;
  smClockMhz: number | null;
  maxSmClockMhz: number | null;
  graphicsClockMhz: number | null;
  pstate: string | null;
  throttleReasons: string[];
  throttling: boolean;
  pcie: PcieInfo | null;
  vramTotalBytes: number | null;
  vramUsedBytes: number | null;
  vramFreeBytes: number | null;
  dramBandwidthGBs?: number | null;
  dramReadGBs?: number | null;
  dramWriteGBs?: number | null;
  dramPowerW?: number | null;
  anePowerW?: number | null;
  aneActivePct?: number | null;
  systemPowerW?: number | null;
  devices?: GpuDeviceMetrics[];
  processes: GpuProcess[];
}

export type MemoryPressureLevel = "normal" | "warning" | "critical" | "unknown";

export interface MemoryMetrics {
  unified: boolean;
  totalBytes: number;
  availableBytes: number | null;
  freeBytes: number | null;
  usedBytes: number;
  gpuUsedBytes: number | null;
  cpuUsedBytes: number | null;
  cachedBytes: number | null;
  buffersBytes: number | null;
  wiredBytes: number | null;
  compressedBytes: number | null;
  swapUsedBytes: number | null;
  swapTotalBytes: number | null;
  pressureLevel: MemoryPressureLevel;
}

export interface CpuClusterMap {
  e?: number | null;
  p?: number | null;
  s?: number | null;
}

export interface CpuMetrics {
  utilPct: number | null;
  cores: number | null;
  model: string | null;
  loadAvg: [number, number, number] | null;
  tempC: number | null;
  powerW: number | null;
  cpuPowerW?: number | null;
  anePowerW?: number | null;
  dramPowerW?: number | null;
  packagePowerW?: number | null;
  clusterUtil?: CpuClusterMap;
  clusterCores?: CpuClusterMap;
  clusterFreqMhz?: CpuClusterMap;
  clusterMaxFreqMhz?: CpuClusterMap;
}

export type AneMetricSource =
  | "mactop"
  | "ioreg"
  | "powermetrics"
  | "engine"
  | "unavailable";

export interface AneMetrics {
  utilPct: number | null;
  powerW: number | null;
  maxPowerW?: number | null;
  freqMhz?: number | null;
  bandwidthGBs?: number | null;
  clusterCount?: number | null;
  capableEngine?: string | null;
  activeEngine?: string | null;
  source: AneMetricSource;
}

export interface FanSensor {
  name: string;
  label: string;
  rpm: number | null;
  pct?: number | null;
}

export type ThermalSensorCategory =
  | "soc"
  | "gpu"
  | "nvme"
  | "nic"
  | "wifi"
  | "battery"
  | "other";

export interface ThermalSensor {
  name: string;
  label: string;
  category: ThermalSensorCategory;
  tempC: number;
}

export interface ThermalMetrics {
  fans: FanSensor[];
  sensors: ThermalSensor[];
  maxSocTempC: number | null;
  maxNicTempC: number | null;
  maxNvmeTempC: number | null;
  thermalPressure?: string | null;
}

export type StorageVolumeScope = "local" | "network";

export type StorageLocalStatus =
  | "ok"
  | "partial"
  | "unavailable"
  | "unsupported";

export type StorageNetworkStatus =
  | "ok"
  | "partial"
  | "unavailable"
  | "none"
  | "unsupported";

export interface StorageObservationMeta {
  localObservedAt: number | null;
  localSeq: number;
  localStatus: StorageLocalStatus;
  networkObservedAt: number | null;
  networkSeq: number;
  networkStatus: StorageNetworkStatus;
}

export interface StorageVolume {
  mount: string;
  device: string;
  fsType: string | null;
  totalBytes: number;
  usedBytes: number;
  availBytes: number;
  usedPct: number;
  /** Explicit local vs. network mount classification (optional for legacy snapshots). */
  scope?: StorageVolumeScope;
  /** Stable opaque filesystem/container ID (Linux mountinfo major:minor or macOS APFS container diskX hash) used for capacity-pool deduplication. */
  fsId?: string | null;
  /** Stable opaque per-volume mount ID derived from unredacted mount identity (distinct across APFS sibling volumes sharing `fsId` and redacted home mounts). */
  volumeId?: string | null;
  /** Safe sanitized display label for network mounts (never contains raw credentials or private usernames). */
  poolLabel?: string | null;
}

export interface DiskIo {
  device: string;
  readBytesPerSec: number | null;
  writeBytesPerSec: number | null;
  readIops: number | null;
  writeIops: number | null;
}

export interface NetworkInterface {
  name: string;
  kind:
    | "wifi"
    | "ethernet"
    | "roce"
    | "tailscale"
    | "thunderbolt"
    | "loopback"
    | "virtual"
    | "other";
  state: "up" | "down" | "unknown";
  ip: string | null;
  speedMbps: number | null;
  mtu: number | null;
  rxBytesPerSec: number | null;
  txBytesPerSec: number | null;
  rxErrors: number;
  txErrors: number;
}

export interface RdmaPort {
  hca: string;
  port: number;
  netdev: string | null;
  ip: string | null;
  state: string;
  physState: string | null;
  rateGbps: number | null;
  linkLayer: string | null;
  mtu: number | null;
  rxBytesPerSec: number | null;
  txBytesPerSec: number | null;
  rdmaRxBytesPerSec: number | null;
  rdmaTxBytesPerSec: number | null;
  errors: number;
  errorDelta: number;
  peerNodeId: string | null;
  subnet: string | null;
  /** Observed neighbor/peer IP addresses (e.g. from ARP or point-to-point routes) for strict link confirmation. */
  peerIps?: string[];
}

export type EngineBackend =
  | "tensorfold"
  | "ds41-fast"
  | "hyperflare"
  | "nemochonk"
  | "strata"
  | "tundra"
  | "splash"
  | "mtplx"
  | "kaillm"
  | "nativ"
  | "vllm"
  | "sglang"
  | "llama.cpp"
  | "ollama"
  | "mlx-serve"
  | "omlx"
  | "sushi"
  | "anemll-forge"
  | "localcode"
  | "comfyui"
  | "lucebox"
  | "openai-compat"
  | "unknown";

export type EngineVia = "direct" | "ssh-tunnel" | "process";

export type EngineRole = "head" | "follower" | "standalone" | "sidecar";

export type EngineStatus = "online" | "warming" | "degraded" | "offline";

export interface EngineSlots {
  total: number | null;
  running: number | null;
  waiting: number | null;
  prefilling: number | null;
  decoding: number | null;
  idle: number | null;
}

export interface PerModelTokenUsage {
  model: string;
  promptTokens: number;
  cachedTokens: number | null;
  outputTokens: number;
  active?: boolean;
}

export interface LucePerfHistoryEvent {
  unixMs: number;
  promptTokens: number;
  outputTokens: number;
  cachedTokens: number | null;
  eventId?: string | null;
}

export interface EngineTokenCounterSources {
  prompt?: string;
  cached?: string;
  output?: string;
}

export interface EngineSnapshot {
  id: string;
  nodeId: string;
  port: number | null;
  endpoint?: string | null;
  bindAddress?: string | null;
  via: EngineVia;
  backend: EngineBackend;
  version: string | null;
  role: EngineRole;
  peerNodeId: string | null;
  clusterGroup: string | null;
  tpSize: number | null;
  status: EngineStatus;
  model: string | null;
  models: string[];
  servedModel?: string | null;
  servedModels?: string[];
  activeModels?: string[];
  currentlyActiveModels?: string[];
  residentModels?: string[];
  perModelTokens?: PerModelTokenUsage[];
  contextLength: number | null;
  /** Optional observed active-request workload context tokens explicitly reported by engine telemetry (NEVER inferred from `contextLength` max limit or prompt deltas). */
  observedContextTokens?: number | null;
  modalities: string[];
  vision: boolean | null;
  drafter: boolean | null;
  parallelSlots: number | null;
  slots: EngineSlots;
  decodeTps: number | null;
  prefillTps: number | null;
  cachedPrefillTps: number | null;
  kvCachePct: number | null;
  kvCacheUsedBytes: number | null;
  kvCacheTotalBytes: number | null;
  kvPagesTotal: number | null;
  kvPagesFree: number | null;
  kvPagesCached: number | null;
  prefixCacheHitPct: number | null;
  mtpDraftedTotal: number | null;
  mtpAcceptedTotal: number | null;
  mtpAcceptPct: number | null;
  ttftMedianSec: number | null;
  ttftP95Sec: number | null;
  tpotMedianSec: number | null;
  promptTokensTotal: number | null;
  cachedTokensTotal: number | null;
  outputTokensTotal: number | null;
  promptIncludesCached?: boolean;
  /** Explicit cumulative token counter source (e.g. "prometheus" vs "slots", or "generation" vs "scheduler"). */
  tokenCounterSource?: string;
  /** Optional collector-internal epoch identifier for volatile counter accumulators (e.g. llama.cpp `/slots`); stripped before client broadcast. */
  tokenCounterEpochId?: string | null;
  /** Optional per-dimension cumulative token counter sources when dimensions can independently fall back. */
  tokenCounterSources?: EngineTokenCounterSources;
  /** Optional raw timestamped completion events (e.g. `luce_server` `perf_history`) for restart-safe deduplication. */
  perfHistoryEvents?: LucePerfHistoryEvent[];
  activeRequests: number | null;
  queuedRequests?: number | null;
  vramUsedGiB?: number | null;
  deviceMemBytes: number | null;
  deviceMemPeakBytes: number | null;
  uptimeSec: number | null;
  httpReachable?: boolean;
  /** True ONLY when a direct HTTP probe against the advertised non-loopback endpoint succeeded. */
  directHttpReachable?: boolean;
  containerName?: string | null;
  extra?: Record<string, unknown>;
}

export interface ContainerInfo {
  id: string;
  name: string;
  image: string;
  state: string;
  status: string;
  command: string;
  ports: string;
}

export interface DockerStatus {
  installed: boolean;
  running: boolean;
  version: string | null;
  runningContainers: number;
  totalContainers: number;
}

export interface ListeningPort {
  port: number;
  bind: string;
  process: string | null;
  pid: number | null;
}

export type AlertSeverity = "info" | "warning" | "critical";

export interface HealthAlert {
  id: string;
  nodeId: string;
  nodeName: string;
  severity: AlertSeverity;
  category: "thermal" | "memory" | "roce" | "engine" | "node" | "disk" | "gpu";
  title: string;
  detail: string;
  metric?: string;
  value?: number | string | null;
  sinceTs: number;
}

export interface HistoryPoint {
  ts: number;
  gpuUtilPct: number | null;
  gpuTempC: number | null;
  gpuPowerW: number | null;
  systemPowerW?: number | null;
  cpuUtilPct: number | null;
  cpuPowerW?: number | null;
  anePowerW?: number | null;
  aneUtilPct?: number | null;
  memUsedPct: number | null;
  memAvailGiB: number | null;
  decodeTps: number | null;
  prefillTps: number | null;
  roceRxMBps: number | null;
  roceTxMBps: number | null;
  kvCachePct: number | null;
}

export type NodeCollectorSource =
  | "mactop"
  | "macos-fallback"
  | "nvidia-smi"
  | "amdgpu-sysfs"
  | "lucebox-http"
  | "http-inference"
  | "unknown";

export interface NodeSnapshot {
  id: string;
  name: string;
  platform: PlatformType;
  host: string;
  webUiUrl?: string | null;
  status: NodeStatus;
  role: NodeRole;
  peerNodeId: string | null;
  clusterGroup: string | null;
  tpSize: number | null;
  lastSeenTs: number | null;
  sampleSeq?: number;
  observedAt?: number | null;
  stale?: boolean;
  initializing?: boolean;
  sleepTolerant?: boolean;
  metricsSource?: "mactop" | "fallback";
  /** Parser-evidenced telemetry source (in-memory collector metadata, zero extra probes). */
  collectorSource?: NodeCollectorSource;
  metricsAgeMs?: number | null;
  pollLatencyMs: number | null;
  error: string | null;
  uptimeSec: number | null;
  staticInfo: NodeStaticInfo;
  gpu: GpuMetrics | null;
  memory: MemoryMetrics | null;
  cpu: CpuMetrics | null;
  ane?: AneMetrics | null;
  thermals: ThermalMetrics | null;
  storage: StorageVolume[];
  /** Independent storage freshness & sequence metadata (optional for WS v2 backward compatibility). */
  storageObservation?: StorageObservationMeta;
  diskIo: DiskIo[];
  network: NetworkInterface[];
  rdma: RdmaPort[];
  engines: EngineSnapshot[];
  containers: ContainerInfo[];
  dockerStatus?: DockerStatus | null;
  listeningPorts: ListeningPort[];
  alerts: HealthAlert[];
  unavailable: UnavailableMetric[];
  recentHistory: HistoryPoint[];
  thermalState?: string | null;
  battery?: {
    present: boolean;
    percent: number | null;
    onAcPower: boolean;
    adapterWatts: number | null;
    source: string | null;
  } | null;
}

export interface TopologyLink {
  id: string;
  sourceNodeId: string;
  targetNodeId: string;
  kind: "roce" | "tp" | "thunderbolt" | "lan";
  label: string;
  rails: number;
  rateGbps: number | null;
  state: "up" | "degraded" | "down";
  stale?: boolean;
  inferred?: boolean;
  txBytesPerSec: number | null;
  rxBytesPerSec: number | null;
  subnets: string[];
  model?: string | null;
}

export interface TpGroup {
  id: string;
  headNodeId: string;
  followerNodeIds: string[];
  model: string | null;
  backend: EngineBackend;
  tpSize: number;
}

export interface ClusterTopology {
  links: TopologyLink[];
  tpGroups: TpGroup[];
}

export interface ArchivedTokenTotals {
  promptTokens: number;
  uncachedPromptTokens: number;
  cachedTokens: number;
  outputTokens: number;
  archivedRowCount?: number;
  archivedEstimatedCostUsd?: number;
  archivedInputCostUsd?: number;
  archivedCachedInputCostUsd?: number;
  archivedOutputCostUsd?: number;
  archivedCacheSavingsUsd?: number;
  archivedFrontierCostUsd?: Record<string, number>;
}

/** Single-node plausibility caps for counter-derived and persisted peak TPS. */
export const MAX_PLAUSIBLE_DECODE_TPS = 2_500;
export const MAX_PLAUSIBLE_PREFILL_TPS = 25_000;

export interface DailyTokenModelStats {
  model: string;
  backend?: EngineBackend;
  promptTokens: number;
  uncachedPromptTokens: number;
  cachedTokens: number;
  outputTokens: number;
  estimatedCostUsd: number;
  cacheSavingsUsd: number;
}

export interface DailyTokenOverflowStats {
  modelCount: number;
  promptTokens: number;
  uncachedPromptTokens: number;
  cachedTokens: number;
  outputTokens: number;
  estimatedCostUsd: number;
  cacheSavingsUsd: number;
  inputCostUsd?: number;
  cachedInputCostUsd?: number;
  outputCostUsd?: number;
}

export interface DailyTokenBucket {
  /** UTC calendar date in YYYY-MM-DD format. */
  date: string;
  promptTokens: number;
  uncachedPromptTokens: number;
  cachedTokens: number;
  outputTokens: number;
  estimatedCostUsd: number;
  cacheSavingsUsd: number;
  peakDecodeTps: number | null;
  peakPrefillTps: number | null;
  peakFleetDecodeTps?: number | null;
  peakFleetPrefillTps?: number | null;
  models?: DailyTokenModelStats[];
  /** Exact token & cost rollup for models evicted past the per-day model retention cap. */
  overflow?: DailyTokenOverflowStats;
}

export interface TokenSummary {
  /** Lifetime totals across active presentation rows + archived/evicted rows. */
  promptTokens: number;
  uncachedPromptTokens: number;
  cachedTokens: number;
  outputTokens: number;
  /** Totals and pricing rollups strictly from archived/evicted rows (excluded from tokenTotals[]). */
  archivedRowCount: number;
  archivedPromptTokens: number;
  archivedUncachedPromptTokens: number;
  archivedCachedTokens: number;
  archivedOutputTokens: number;
  archivedEstimatedCostUsd: number;
  archivedInputCostUsd: number;
  archivedCachedInputCostUsd: number;
  archivedOutputCostUsd: number;
  archivedCacheSavingsUsd: number;
  archivedFrontierCostUsd: Record<string, number>;
  /** Rolling UTC daily token/cost/peak buckets sorted ascending by date (up to 90 days). */
  dailyHistory?: DailyTokenBucket[];
  /** Earliest recorded timestamp (ms) across live rows and daily history. */
  firstRecordedAt?: number | null;
  /** True when All-Time totals include pre-v6 undated legacy history not represented in dailyHistory. */
  hasUndatedLegacyTotals?: boolean;
  /** Earliest UTC calendar date (YYYY-MM-DD) present in measured dailyHistory, or null if none yet. */
  measuredDailySince?: string | null;
  /** All-time fleet aggregate throughput peaks (sum across online primary engines). */
  peakFleetDecodeTps?: number | null;
  peakFleetPrefillTps?: number | null;
  peakFleetDecodeAt?: number | null;
  peakFleetPrefillAt?: number | null;
}

export interface DisposeResult {
  clean: boolean;
  dirtyStores: string[];
}

export interface TokenTotalRow {
  key: string;
  nodeId: string;
  nodeName: string;
  backend: EngineBackend;
  model: string;
  promptTokens: number;
  uncachedPromptTokens?: number;
  cachedTokens: number;
  outputTokens: number;
  attribution?: "per-model" | "engine-wide" | "unattributed";
  peakDecodeTps: number;
  peakPrefillTps: number;
  firstSeenTs?: number;
  lastUpdatedTs: number;
}

export type ActivityCategory =
  | "node"
  | "engine"
  | "thermal"
  | "memory"
  | "roce"
  | "power"
  | "system";

export interface ActivityEvent {
  id: string;
  ts: number;
  severity: AlertSeverity;
  nodeId: string | null;
  nodeName: string | null;
  /** Optional meter identifier for meter-level power events (shared meter = 1 incident). */
  meterId?: string | null;
  /** Optional safe meter display name for meter-level power events. */
  meterName?: string | null;
  /** Captured covered node IDs at event time (for historical single-vendor filtering). */
  meterNodeIds?: string[];
  category: ActivityCategory;
  message: string;
  detail?: string;
}

export interface FleetHistoryPoint {
  ts: number;
  decodeTps: number;
  prefillTps: number;
  powerW: number;
  memUsedPct: number;
  activeRequests: number;
}

export type PowerMeterType =
  | "meross-lan"
  | "shelly-gen2"
  | "tasmota"
  | "home-assistant"
  | "http-json";

export type PowerScope =
  | "wall-ac"
  | "wall-est"
  | "system-dc"
  | "gpu-apu"
  | "gpu-rail"
  | "unknown";

export interface PowerMeterConfig {
  id: string;
  name: string;
  type: PowerMeterType;
  host: string;
  port?: number;
  scheme?: "http" | "https";
  path?: string;
  jsonPath?: string;
  wattsScale?: number;
  channel?: number;
  entityId?: string;
  nodeIds: string[];
  enabled: boolean;
  secret?: string;
  hasSecret?: boolean;
  notes?: string;
}

export type PowerMeterHealthState = "initializing" | "normal" | "outage";

export type PowerCoverageSource = "wall" | "sensor" | "mixed" | "unknown";

export type PowerSensorBasis = "system" | "package" | "gpu";

export interface NodeSensorPowerReading {
  watts: number;
  basis: PowerSensorBasis;
}

export type PowerMeterCalibrationStatus =
  | "learning"
  | "insufficient-spread"
  | "low-confidence"
  | "drifting"
  | "expired"
  | "ready";

export type PowerMeterCalibrationSuppressedReason =
  | "missing-node-sensor"
  | "sensor-basis-mismatch"
  | "hardware-mismatch"
  | "extrapolation-limit"
  | "below-sensor-floor"
  | "implausible-prediction"
  | "calibration-drift"
  | "model-expired";

export interface PowerMeterCalibrationSnapshot {
  status: PowerMeterCalibrationStatus;
  sampleCount: number;
  minSamplesRequired: number;
  /** Fitted linear intercept (W) once minimum sample/variance requirements are met. */
  interceptW: number | null;
  /** Fitted linear slope (W_wall / W_sensor) once minimum sample/variance requirements are met. */
  slope: number | null;
  /** Coefficient of determination R^2 in [0, 1]. */
  rSquared: number | null;
  /** In-sample linear fit RMSE in watts (always labeled "fit RMSE X W", never a prediction interval). */
  rmseW: number | null;
  /** Trimmed lower bound (p05) of recent accepted sensor power support (W). */
  trainedMinSensorW: number | null;
  /** Trimmed upper bound (p95) of recent accepted sensor power support (W). */
  trainedMaxSensorW: number | null;
  /** Populated ONLY when meter is offline/unusable (not initializing), status === "ready", all covered nodes are fresh online with matching sensor basis, and within physical & extrapolation bounds. */
  estimatedWallWatts: number | null;
  /** True when current sensor sum falls outside [trainedMinSensorW, trainedMaxSensorW]. */
  isExtrapolated: boolean;
  /** Explicit reason when an offline estimate is withheld despite a trained model. */
  suppressedReason?: PowerMeterCalibrationSuppressedReason | null;
  /** UTC ms timestamp of the last accepted paired sample. */
  updatedAt: number | null;
}

export interface PowerMeterCalibrationState {
  meterId: string;
  /** Opaque SHA-256 config identity binding hash (meter target + sorted member collector targets). NEVER emitted on wire. */
  bindingHash: string;
  /** Opaque SHA-256 private hardware fingerprint across covered nodes (`null` only when `sampleCount === 0`). NEVER emitted on wire. */
  hardwareHash: string | null;
  /** Canonical sorted member node IDs covered by this meter. */
  memberNodeIds: string[];
  /** Canonical sorted `nodeId:basis` sensor signature (`system | package | gpu`). */
  sensorBasisSignature: string | null;
  sampleCount: number;
  effectiveN: number;
  meanX: number;
  meanY: number;
  m2X: number;
  m2Y: number;
  cXY: number;
  /** Bounded recent ring buffer of accepted sensor sums (<= 128) for trimmed range & repeated distinct-load support. */
  recentSensorSamples: number[];
  /** Consecutive residual-outlier count against a ready fit (`>= 3` -> drifting suppression, `>= 15` -> auto-reset). */
  consecutiveOutlierCount: number;
  /** UTC ms timestamp of the last accepted paired sample. */
  updatedAt: number | null;
}

export interface PowerCalibrationDiskState {
  version: 1;
  updatedAt: number;
  meters: Record<string, PowerMeterCalibrationState>;
}

export interface PowerMeterSnapshot {
  id: string;
  name: string;
  /** Optional server-redacted display label populated only when `name` contains targets or credentials. */
  safeName?: string;
  type: PowerMeterType;
  host: string;
  nodeIds: string[];
  status: "online" | "degraded" | "offline";
  /** Server-owned hysteresis health state (distinguishes boot from real failures and tracks confirmed outages). */
  healthState?: PowerMeterHealthState;
  scope: "wall-ac";
  watts: number | null;
  voltageV: number | null;
  currentA: number | null;
  energyKwh?: number | null;
  sensorPowerW: number | null;
  overheadW: number | null;
  /** Optional compact learned wall-meter calibration fallback summary (never mutates measured `watts`). */
  calibration?: PowerMeterCalibrationSnapshot | null;
  observedAt: number | null;
  pollLatencyMs: number | null;
  error: string | null;
}

export interface FleetSummary {
  nodesOnline: number;
  nodesTotal: number;
  nodesConfigured?: number;
  nodesDisabled?: number;
  enginesOnline: number;
  totalDecodeTps: number;
  totalPrefillTps: number;
  totalPowerW: number | null;
  totalSensorPowerW?: number | null;
  totalWallMeterPowerW?: number | null;
  wallMeteredNodeCount?: number;
  totalMemoryBytes: number;
  usedMemoryBytes: number;
  availableMemoryBytes: number;
  activeRequests: number;
  waitingRequests: number;
  totalOutputTokens: number;
  totalPromptTokens: number;
  totalRoceThroughputMBps: number;
  alertCounts: {
    critical: number;
    warning: number;
    info: number;
  };
  recentHistory: FleetHistoryPoint[];
}

export interface OpenRouterRateEntry {
  inputPer1M: number;
  cachedInputPer1M: number;
  outputPer1M: number;
  hasCacheDiscount: boolean;
  sourceId?: string;
  name?: string;
}

export type LivePricingSource =
  | "openrouter-live"
  | "openrouter-cache"
  | "builtin-snapshot";

export interface LivePricingState {
  source: LivePricingSource;
  fetchedAt: number | null;
  syncEnabled: boolean;
  modelCount: number;
  lastError: string | null;
  rates: Record<string, OpenRouterRateEntry>;
}

export interface ClusterSnapshot {
  version: string;
  generatedAt: number;
  pollIntervalMs: number;
  summary: FleetSummary;
  nodes: NodeSnapshot[];
  powerMeters?: PowerMeterSnapshot[];
  topology: ClusterTopology;
  alerts: HealthAlert[];
  tokenTotals: TokenTotalRow[];
  tokenSummary?: TokenSummary;
  pricingState?: LivePricingState;
  achievementsSummary?: AchievementsSummary;
  activity: ActivityEvent[];
}

export const WS_INCREMENTAL_PROTOCOL_VERSION = 2 as const;

export type WsProtocolVersion = 1 | typeof WS_INCREMENTAL_PROTOCOL_VERSION;

export type SeriesHistoryDelta<T> =
  | {
      mode: "replace";
      points: T[];
    }
  | {
      mode: "patch";
      /** Number of oldest points evicted from the front of the previous series. */
      dropFront?: number;
      /** In-place point corrections addressed by 0-based index AFTER dropFront. */
      replace?: Array<{ index: number; point: T }>;
      /** New points appended to the tail after dropFront and replace. */
      append?: T[];
    };

export type DailyHistoryDelta =
  | {
      mode: "unset";
    }
  | {
      mode: "replace";
      buckets: DailyTokenBucket[];
    }
  | {
      mode: "patch";
      /** Added or modified UTC day buckets keyed by YYYY-MM-DD `date`. */
      upsert?: DailyTokenBucket[];
      /** Evicted or removed UTC calendar dates (`YYYY-MM-DD`). */
      removeDates?: string[];
    };

export type FleetSummaryDeltaBody = Omit<FleetSummary, "recentHistory">;
export type NodeSnapshotDeltaBody = Omit<NodeSnapshot, "recentHistory">;
export type TokenSummaryDeltaBody = Omit<TokenSummary, "dailyHistory">;

export interface ClusterSnapshotDelta {
  version: string;
  generatedAt: number;
  pollIntervalMs: number;
  summary: FleetSummaryDeltaBody;
  nodes: NodeSnapshotDeltaBody[];
  powerMeters?: PowerMeterSnapshot[];
  topology: ClusterTopology;
  alerts: HealthAlert[];
  tokenTotals: TokenTotalRow[];
  tokenSummary?: TokenSummaryDeltaBody;
  pricingState?: LivePricingState;
  /** Compact cluster achievements summary update (omitted when unchanged; `null` when removed). */
  achievementsSummary?: AchievementsSummary | null;
  activity: ActivityEvent[];
  /** Incremental fleet history update (omitted when summary.recentHistory is unchanged). */
  fleetHistory?: SeriesHistoryDelta<FleetHistoryPoint>;
  /** Incremental per-node history updates keyed by node.id (omitted when unchanged). */
  nodeHistory?: Record<string, SeriesHistoryDelta<HistoryPoint>>;
  /** Incremental daily token bucket update (omitted when tokenSummary.dailyHistory is unchanged). */
  dailyHistory?: DailyHistoryDelta;
}

export interface WsSnapshotFullMessage {
  type: "snapshot_full";
  protocol: typeof WS_INCREMENTAL_PROTOCOL_VERSION;
  streamId: string;
  seq: number;
  data: ClusterSnapshot;
}

export interface WsSnapshotDeltaMessage {
  type: "snapshot_delta";
  protocol: typeof WS_INCREMENTAL_PROTOCOL_VERSION;
  streamId: string;
  seq: number;
  baseSeq: number;
  data: ClusterSnapshotDelta;
}

export type WsResyncReason =
  | "gap"
  | "out-of-order"
  | "stream-mismatch"
  | "missing-base"
  | "apply-error"
  | "manual";

export interface WsResyncRequestMessage {
  type: "resync";
  protocol?: typeof WS_INCREMENTAL_PROTOCOL_VERSION;
  streamId?: string;
  lastSeq?: number;
  reason?: WsResyncReason;
}

export type WsMessage =
  | { type: "snapshot"; data: ClusterSnapshot }
  | WsSnapshotFullMessage
  | WsSnapshotDeltaMessage
  | WsResyncRequestMessage
  | { type: "activity"; data: ActivityEvent }
  | { type: "ping"; ts: number }
  | { type: "pong"; ts: number };

/** Response header naming where a later `?since=` history request can resume. */
export const NODE_HISTORY_CURSOR_HEADER = "X-History-Cursor";

export interface NodeHistoryResponse {
  nodeId: string;
  range: "2h" | "24h";
  /**
   * Only when `since` was recognized: how many points, counted back from that
   * cursor, are still current. `points` then holds everything after the cursor.
   */
  keep?: number;
  points: HistoryPoint[];
}

export interface ConfigResponse {
  pollIntervalMs: number;
  nodes: NodeConfig[];
  powerMeters?: PowerMeterConfig[];
}

export type AuthRole = "none" | "read" | "admin";

export interface AuthStatusResponse {
  authReadRequired: boolean;
  authenticated: boolean;
  role: AuthRole;
  adminEnabled: boolean;
  hasReadToken: boolean;
}

export interface AuthSessionResponse {
  ok: true;
  role: Exclude<AuthRole, "none">;
}

export interface AuthWsTicketResponse {
  ticket: string;
  expiresInMs: number;
}

// ---------------------------------------------------------------------------
// Agent & Placement API (/api/agent/*)
// ---------------------------------------------------------------------------

export type AgentNodeAvailability =
  | "free"
  | "active"
  | "busy"
  | "unknown"
  | "offline"
  | "stale";

export type AgentAvailability = AgentNodeAvailability;

export type AgentPlacementPrefer =
  | "memory"
  | "storage"
  | "gpu-headroom"
  | "balanced";

export interface AgentStorageVolume {
  mount: string;
  totalGiB: number;
  availableGiB: number;
  usedPct: number;
  fsType?: string | null;
  scope?: StorageVolumeScope;
}

export interface AgentNodeEngineSummary {
  backend: EngineBackend;
  model: string | null;
  servedModel?: string | null;
  servedModels?: string[];
  activeModels: string[];
  role: EngineRole;
  endpoint: string | null;
  loopbackOnly: boolean;
  status: EngineStatus;
  decodeTps: number | null;
  activeRequests: number | null;
  slotsAvailable: number | null;
}

export interface AgentNodeSummary {
  id: string;
  name: string;
  platform: PlatformType;
  chip: string;
  status: NodeStatus;
  stale: boolean;
  sleepTolerant?: boolean;
  observedAt: number | null;
  ageMs: number | null;
  sshHost: string;
  lanIp: string | null;
  tailscaleIp: string | null;
  webUiUrl?: string | null;
  isLocal: boolean;
  availability: AgentNodeAvailability;
  busyReasons: string[];
  gpu: {
    model: string | null;
    utilPct: number | null;
    tempC: number | null;
    powerW: number | null;
    dramBandwidthGBs: number | null;
    throttling: boolean;
  };
  cpu: {
    utilPct: number | null;
    cores: number | null;
    clusterUtil: CpuClusterMap | null;
    cpuPowerW: number | null;
    tempC: number | null;
  };
  ane: {
    utilPct: number | null;
    powerW: number | null;
    capableEngine?: string | null;
    activeEngine: string | null;
    source: AneMetricSource;
  } | null;
  memory: {
    unified: boolean;
    totalGiB: number | null;
    usedGiB: number | null;
    gpuUsedGiB: number | null;
    availableGiB: number | null;
    usedPct: number | null;
    pressureLevel: MemoryPressureLevel;
  };
  storage: {
    mainMount: string | null;
    totalGiB: number | null;
    availableGiB: number | null;
    usedPct: number | null;
    volumes: AgentStorageVolume[];
  };
  docker: {
    installed: boolean | null;
    running: boolean | null;
    canHostContainer: boolean;
    version: string | null;
    runningContainers: number;
    totalContainers: number | null;
    runningNames: string[];
  };
  interconnect: {
    roceUpPorts: number;
    tbRdmaUpPorts: number;
    rdmaPeers: string[];
    tpGroup: string | null;
    tpRole: NodeRole;
    tpPeerNodeId: string | null;
  };
  engines: AgentNodeEngineSummary[];
  health: {
    ok: boolean;
    criticalCount: number;
    warningCount: number;
    alerts: Array<{
      severity: AlertSeverity;
      title: string;
    }>;
  };
}

export interface AgentDiscoveryEndpoint {
  method: "GET" | "POST";
  path: string;
  description: string;
  queryParams?: string[];
  bodyFields?: string[];
}

export interface AgentDiscoveryResponse {
  name: string;
  version: string;
  generatedAt: number;
  readOnly: true;
  openapiUrl: string;
  docsHint: string;
  cluster: {
    nodesTotal: number;
    nodesOnline: number;
    freeNodes: number;
    activeNodes: number;
    busyNodes: number;
    unknownNodes?: number;
    dockerReadyNodes: number;
    activeEndpoints: number;
    estimatedApiCostUsd?: number;
  };
  endpoints: AgentDiscoveryEndpoint[];
}

export interface AgentNodesResponse {
  generatedAt: number;
  count: number;
  totalNodes: number;
  nodes: AgentNodeSummary[];
}

export interface AgentNodeEligibilityCheck {
  eligible: boolean;
  reasons: string[];
}

export interface AgentNodeDetailResponse {
  generatedAt: number;
  node: AgentNodeSummary;
  check?: AgentNodeEligibilityCheck;
}

export interface AgentPlacementConstraints {
  minAvailableMemoryGiB: number | null;
  minAvailableStorageGiB: number | null;
  mount: string | null;
  requireFree: boolean;
  maxGpuUtilPct: number | null;
  maxActiveRequests: number | null;
  requireDocker: boolean;
  requireRdma: boolean;
  platform: PlatformType[] | null;
  exclude: string[];
  minNodes: number;
  prefer: AgentPlacementPrefer;
}

export interface AgentPlacementCandidate {
  node: AgentNodeSummary;
  score: number;
  summary: string;
}

export interface AgentPlacementIneligible {
  id: string;
  name: string;
  availability: AgentNodeAvailability;
  reasons: string[];
}

export interface AgentPlacementGroup {
  nodeIds: string[];
  nodes: AgentNodeSummary[];
  interconnect: "roce" | "thunderbolt" | "mixed" | "none";
  connected: boolean;
  score: number;
  totalAvailableMemoryGiB: number;
  minAvailableStorageGiB: number | null;
  summary: string;
}

export interface AgentPlacementResponse {
  ok: boolean;
  generatedAt: number;
  constraints: AgentPlacementConstraints;
  recommended: AgentPlacementCandidate | null;
  recommendedGroup?: AgentPlacementGroup | null;
  groupFailureReason?: string | null;
  eligible: AgentPlacementCandidate[];
  ineligible: AgentPlacementIneligible[];
}

export interface AgentEndpointSummary {
  nodeId: string;
  nodeName: string;
  platform: PlatformType;
  backend: EngineBackend;
  version: string | null;
  status: EngineStatus;
  model: string | null;
  servedModel?: string | null;
  servedModels?: string[];
  activeModels: string[];
  currentlyActiveModels?: string[];
  residentModels: string[];
  endpoint: string | null;
  bindAddress: string | null;
  loopbackOnly: boolean;
  httpReachable?: boolean;
  directHttpReachable?: boolean;
  contextLength: number | null;
  vision: boolean | null;
  drafter: boolean | null;
  decodeTps: number | null;
  prefillTps: number | null;
  activeRequests: number | null;
  waitingRequests: number | null;
  slotsTotal: number | null;
  slotsAvailable: number | null;
  kvCachePct: number | null;
  tpSize: number | null;
  role: EngineRole;
}

export interface AgentEndpointsResponse {
  generatedAt: number;
  count: number;
  endpoints: AgentEndpointSummary[];
}

// ---------------------------------------------------------------------------
// Persisted Energy Consumption, Coverage & Historical AI Economics (/api/energy)
// ---------------------------------------------------------------------------

export type EnergyPeriodPreset =
  | "today"
  | "yesterday"
  | "7d"
  | "30d"
  | "month"
  | "custom";

export type EnergyVendorFilter = "all" | "nvidia" | "apple" | "amd";

export type EnergyVendorTag = "nvidia" | "apple" | "amd" | "mixed" | "other";

export type EnergySourceQuality =
  | "wall-counter"
  | "wall-integrated"
  | "mixed"
  | "component"
  | "unknown";

export type EnergyActivityCategory =
  | "active-inference"
  | "idle"
  | "other-or-unknown";

export interface EnergyActivityBreakdown {
  activeInferenceKwh: number;
  idleKwh: number;
  otherOrUnknownKwh: number;
}

export interface EnergySourceBreakdown {
  /** Measured AC wall energy from cumulative `energyKwh` counter deltas. */
  wallCounterKwh: number;
  /** Measured AC wall energy integrated from wall meter watt readings. */
  wallIntegratedKwh: number;
  /** Measured on-board component energy for nodes not covered by a live wall meter during the interval. */
  componentUnmeteredKwh: number;
  /** Informational on-board component energy observed on wall-covered nodes (NEVER added to measuredTotalKwh). */
  componentWallCoveredKwh: number;
  /** Conserved measured total: wallCounterKwh + wallIntegratedKwh + componentUnmeteredKwh. */
  measuredTotalKwh: number;
}

export interface EnergyPeriodBucket {
  /** UTC calendar date `YYYY-MM-DD` (daily) or UTC hour key `YYYY-MM-DDTHH` (hourly). */
  key: string;
  /** UTC calendar date `YYYY-MM-DD`. */
  date: string;
  /** UTC hour `0..23` for hourly buckets, omitted on daily buckets. */
  hour?: number;
  startMs: number;
  endMs: number;
  /** Elapsed portion of this bucket up to `generatedAt` (`[0, endMs - startMs]`). */
  elapsedMs: number;
  /** Measured total kWh (`null` when zero covered telemetry exists; `0` when valid 0 W was observed). */
  measuredTotalKwh: number | null;
  sources: EnergySourceBreakdown;
  /** Non-overlapping covered duration for the bucket (`<= elapsedMs`). */
  coveredDurationMs: number;
  /** Sum of non-overlapping covered node-slot ms across observed nodes (`<= expectedNodeSlotMs`). */
  coveredNodeSlotMs: number;
  /** Expected node-slot ms (`expectedNodeCount * elapsedMs`), for partial-fleet coverage `<= 100%`. */
  expectedNodeSlotMs: number;
  /** Uncovered duration within elapsed window. */
  uncoveredDurationMs: number;
  /** Honest fleet/vendor coverage percentage in `[0, 100]`, or `null` if elapsed window is 0. */
  coveragePct: number | null;
  /** Number of discontinuity / unobserved gap transitions recorded in this bucket. */
  gapCount: number;
  /** Time-weighted average power over covered time only (never gap-diluted; `0` valid, `null` uncovered). */
  avgPowerW: number | null;
  /** Coincident fleet/vendor peak power observed within this bucket (NEVER sum of individual entity peaks). */
  coincidentPeakPowerW: number | null;
  sourceQuality: EnergySourceQuality;
  activity: EnergyActivityBreakdown;
  /** Output tokens generated during intervals with aligned measured energy coverage (TP-deduped). */
  alignedOutputTokens: number;
  /** Prompt tokens observed during aligned intervals. */
  alignedPromptTokens: number;
  /** Measured energy strictly aligned to covered intervals with complete TP / node token accounting. */
  alignedEnergyKwh: number;
  /** Measured energy without aligned token/TP coverage (explicit, never folded into aligned denominator). */
  unalignedEnergyKwh: number;
  /** Hypothetical hosted API cost equivalent strictly on aligned mapped-pricing intervals, or `null` if unmapped/unaligned. */
  hypotheticalHostedCostUsd: number | null;
}

export interface EnergyEntityDailyPoint {
  /** UTC calendar date `YYYY-MM-DD`. */
  date: string;
  /** Measured energy in kWh attributed to this entity on `date`. */
  measuredKwh: number;
  /** Optional estimated share of shared multi-node wall meters on `date` (strictly separate from measuredKwh). */
  estimatedAllocationKwh?: number;
  /** Non-overlapping covered duration in ms on `date`. */
  coveredDurationMs: number;
}

export interface EnergyMeterDrilldownRow {
  id: string;
  name: string;
  vendor: EnergyVendorTag;
  nodeIds: string[];
  isShared: boolean;
  wallCounterKwh: number;
  wallIntegratedKwh: number;
  totalKwh: number | null;
  coveredDurationMs: number;
  coveragePct: number | null;
  avgPowerW: number | null;
  peakPowerW: number | null;
  gapCount: number;
  /** Bounded per-day UTC series (<= 90 active dates, sorted asc) for exact dated cost & in-page drill-down. */
  dailySeries?: EnergyEntityDailyPoint[];
}

export interface EnergyNodeDrilldownRow {
  nodeId: string;
  nodeName: string;
  vendor: EnergyVendorTag;
  /** Measured on-board component energy while NOT covered by a live wall meter (contributes to measuredTotalKwh). */
  componentUnmeteredKwh: number;
  /** Measured on-board component energy while covered by a live wall meter (informational, NOT added to measuredTotalKwh). */
  componentWallCoveredKwh: number;
  /** Measured direct single-node wall energy (only when covered by a 1-node wall meter). */
  directWallKwh: number;
  /** Estimated share of shared multi-node wall meters (STRICTLY SEPARATE from measured totals). */
  estimatedWallAllocationKwh: number;
  /** True when `estimatedWallAllocationKwh > 0`. */
  hasEstimatedAllocation: boolean;
  coveredDurationMs: number;
  coveragePct: number | null;
  avgComponentPowerW: number | null;
  peakComponentPowerW: number | null;
  alignedOutputTokens: number;
  activity: EnergyActivityBreakdown;
  /** Bounded per-day UTC series (<= 90 active dates, sorted asc) for exact dated cost & in-page drill-down. */
  dailySeries?: EnergyEntityDailyPoint[];
}

export interface EnergyVendorDrilldownRow {
  vendor: EnergyVendorTag;
  measuredTotalKwh: number | null;
  wallCounterKwh: number;
  wallIntegratedKwh: number;
  componentUnmeteredKwh: number;
  coveragePct: number | null;
  avgPowerW: number | null;
  alignedOutputTokens: number;
  /** Bounded per-day UTC series (<= 90 active dates, sorted asc) for exact dated cost & in-page drill-down. */
  dailySeries?: EnergyEntityDailyPoint[];
}

export interface EnergyEconomicsSummary {
  /** Measured kWh per 1M generated output tokens strictly on aligned intervals (`null` if unaligned or 0 output). */
  kwhPer1MOutputTokens: number | null;
  alignedOutputTokens: number;
  alignedPromptTokens: number;
  alignedEnergyKwh: number;
  unalignedEnergyKwh: number;
  /** Percentage of measured energy backed by aligned token/TP observations (`[0, 100]` or `null`). */
  alignedEnergyPct: number | null;
  activity: EnergyActivityBreakdown;
  /** Strictly hypothetical hosted API equivalent on aligned mapped-pricing intervals (`null` if unavailable/unmapped). */
  hypotheticalHostedCostUsd: number | null;
  /** Hypothetical hosted API equivalent per 1M output tokens (`null` if unmapped or 0 aligned output). */
  hypotheticalHostedUsdPer1MOutputTokens: number | null;
  /** True only when hosted API comparison has aligned mapped pricing evidence. */
  hasHypotheticalHostedComparison: boolean;
  /** Explicit caveats (unaligned energy, colocated models, unverified idle kept as unknown). */
  notes: string[];
}

export interface EnergyReportSummary {
  measuredTotalKwh: number | null;
  sources: EnergySourceBreakdown;
  /** Total estimated per-node shared-wall allocations across nodes (informational, NEVER summed into measuredTotalKwh). */
  estimatedNodeAllocationsKwh: number;
  coveredDurationMs: number;
  coveredNodeSlotMs: number;
  expectedNodeSlotMs: number;
  uncoveredDurationMs: number;
  coveragePct: number | null;
  gapCount: number;
  avgPowerW: number | null;
  coincidentPeakPowerW: number | null;
  sourceQuality: EnergySourceQuality;
  hasUnknowns: boolean;
  unknownReasons: string[];
}

export interface EnergyReportResponse {
  generatedAt: number;
  period: EnergyPeriodPreset;
  fromDate: string;
  toDate: string;
  vendor: EnergyVendorFilter;
  retention: {
    hourlyDays: number;
    dailyDays: number;
    maxNodesPerBucket: number;
    maxMetersPerBucket: number;
  };
  /** True when the requested period has hourly bucket coverage available. */
  hourlyAvailable: boolean;
  /** True when the requested period extends earlier than the 7-day hourly retention window. */
  hourlyTruncated: boolean;
  summary: EnergyReportSummary;
  daily: EnergyPeriodBucket[];
  hourly: EnergyPeriodBucket[];
  meters: EnergyMeterDrilldownRow[];
  nodes: EnergyNodeDrilldownRow[];
  vendors: EnergyVendorDrilldownRow[];
  economics: EnergyEconomicsSummary;
}

// ---------------------------------------------------------------------------
// Passive Inference Performance Comparisons (/api/comparisons, /compare)
// ---------------------------------------------------------------------------

export type ComparisonPeriodPreset =
  | "today"
  | "7d"
  | "30d"
  | "90d"
  | "custom";

export type ComparisonVendorFilter = EnergyVendorFilter;

export type ComparisonCacheState = "cold" | "mixed" | "warm" | "unknown";

export type ComparisonCacheEvidence =
  | "observed-interval"
  | "engine-window"
  | "unknown";

export type ComparisonContextBucket =
  | "lt2k"
  | "2k-8k"
  | "8k-32k"
  | "32k+"
  | "unknown";

export type ComparisonConcurrencyBucket =
  | "1"
  | "2-4"
  | "5-8"
  | "9+"
  | "unknown";

export type ComparisonMeasurementKind = "instantaneous" | "ema";

export type ComparisonEvidenceQuality = "high" | "medium" | "low";

export type ComparisonPowerBasis =
  | "wall-ac"
  | "component-sensor"
  | "mixed"
  | "none";

export type ComparisonEnergyUnavailableReason =
  | "shared-meter"
  | "colocated-models"
  | "partial-tp"
  | "mixed-vendor-meter"
  | "transition-during-interval"
  | "no-aligned-energy";

export type ComparisonDimensionKey =
  | "model"
  | "quantization"
  | "engine"
  | "engineVersion"
  | "hardware"
  | "gpuCount"
  | "tpLayout"
  | "cacheState"
  | "cacheEvidence"
  | "contextBucket"
  | "concurrencyBucket"
  | "measurementKind"
  | "powerBasis";

export type ComparisonTargetDimension =
  | "general"
  | "engineVersion"
  | "engine"
  | "hardware"
  | "quantization"
  | "tpLayout";

export interface ComparisonCohortDimensions {
  /** Safe normalized model identifier (preserves safe `org/model` namespaces). */
  model: string;
  /** Evidenced weight quantization label (e.g. `Q4_K_M`, `FP8`, `NVFP4`, `4bit`), or `"unknown"`. */
  quantization: string;
  /** Inference engine backend identifier. */
  engine: EngineBackend;
  /** Reported engine version string (sanitized), or `"unknown"`. */
  engineVersion: string;
  /** Safe hardware label (e.g. `NVIDIA GB10`, `Apple M3 Ultra`, `mixed-tp-hardware`, or `"unknown"`). */
  hardware: string;
  /** Total verified GPU/accelerator count across the node or complete TP group, or `null` if unknown/incomplete. */
  gpuCount: number | null;
  /** Hardware vendor tag (`nvidia | apple | amd | mixed | other`). */
  vendor: EnergyVendorTag;
  /** TP layout label (`"standalone"`, `"tp2"`, `"tp4"`, etc.). */
  tpLayout: string;
  /** Observed prefix-cache bucket (`cold | mixed | warm | unknown`). */
  cacheState: ComparisonCacheState;
  /** Provenance of `cacheState`: live per-interval ratio vs engine window % vs unknown. */
  cacheEvidence: ComparisonCacheEvidence;
  /** Strictly observed active-request context bucket (NEVER inferred from `contextLength` max limit or prompt deltas). */
  contextBucket: ComparisonContextBucket;
  /** Observed active concurrency bucket (`1 | 2-4 | 5-8 | 9+ | unknown`). */
  concurrencyBucket: ComparisonConcurrencyBucket;
  /** Instantaneous/counter-delta rate vs trailing EMA (e.g. 60s thermal EMA). */
  measurementKind: ComparisonMeasurementKind;
}

export interface ComparisonRateSummary {
  mean: number | null;
  min: number | null;
  max: number | null;
  samples: number;
}

export interface ComparisonTtftSummary {
  /** Sample-weighted summary of engine-reported window median TTFT (seconds) — NOT a pooled request-level percentile. */
  ttftMedianSummarySec: number | null;
  ttftMedianMinSec: number | null;
  ttftMedianMaxSec: number | null;
  ttftSamples: number;
  /** Minimum engine-reported window p95 TTFT observed (seconds); reported p95 values are NEVER averaged. */
  ttftP95WindowMinSec: number | null;
  /** Maximum engine-reported window p95 TTFT observed (seconds); reported p95 values are NEVER averaged. */
  ttftP95WindowMaxSec: number | null;
  /** Latest engine-reported window p95 TTFT observed (seconds). */
  ttftP95WindowLatestSec: number | null;
  ttftP95Samples: number;
}

export interface ComparisonBasisEnergySummary {
  alignedEnergyKwh: number;
  alignedOutputTokens: number;
  alignedDurationMs: number;
  samples: number;
  /** Strict ratio of sums (`alignedEnergyKwh / (alignedOutputTokens / 1e6)`) when alignedOutputTokens > 0. */
  kwhPer1MOutputTokens: number | null;
  /** Strict ratio of sums (`kwhPer1MOutputTokens * 1000`) when alignedOutputTokens > 0. */
  whPer1MOutputTokens: number | null;
  /** Strict ratio of sums (`alignedOutputTokens / (alignedEnergyKwh * 1000)`) when alignedEnergyKwh > 0. */
  tokensPerWh: number | null;
  /** Time-weighted average power over aligned duration (`(alignedEnergyKwh * 3_600_000_000) / alignedDurationMs`). */
  avgPowerW: number | null;
}

export interface ComparisonEnergySummary {
  /** Active single-basis power attribution: `"wall-ac"` | `"component-sensor"` | `"mixed"` | `"none"`. */
  powerBasis: ComparisonPowerBasis;
  /** Wall-AC exclusive aligned energy (NEVER blended with component sensor). */
  wallAc: ComparisonBasisEnergySummary | null;
  /** Unmetered component-sensor aligned energy (NEVER blended with wall-AC). */
  componentSensor: ComparisonBasisEnergySummary | null;
  /** Primary display efficiency ONLY when a single unambiguous basis (`wall-ac` or `component-sensor`) exists; `null` when `mixed` or `none`. */
  kwhPer1MOutputTokens: number | null;
  whPer1MOutputTokens: number | null;
  tokensPerWh: number | null;
  avgPowerW: number | null;
  alignedEnergyKwh: number;
  alignedOutputTokens: number;
  alignedSamples: number;
  unavailableReasons: ComparisonEnergyUnavailableReason[];
}

export interface ComparisonCohortRow {
  /** Stable deterministic cohort identity key. */
  cohortKey: string;
  dimensions: ComparisonCohortDimensions;
  /** Distinct active observation count across the selected window. */
  observationCount: number;
  /** Total active observed duration (ms) across accepted intervals. */
  activeDurationMs: number;
  firstObservedAt: number;
  lastObservedAt: number;
  /** Channel 1: Aggregate throughput (`tok/s (agg)`). */
  aggregateDecodeTps: ComparisonRateSummary;
  aggregatePrefillTps: ComparisonRateSummary;
  /** Channel 2: Direct single-request throughput (`tok/s/req (direct)` — ONLY when `concurrency === 1`). */
  directSingleRequestDecodeTps: ComparisonRateSummary;
  directSingleRequestPrefillTps: ComparisonRateSummary;
  /** Channel 3: Estimated per-request throughput (`tok/s/req (est. agg/conc)` — ONLY when `concurrency > 1`). */
  estimatedPerRequestDecodeTps: ComparisonRateSummary;
  estimatedPerRequestPrefillTps: ComparisonRateSummary;
  /** Reported-window TTFT summaries (p95s are NEVER averaged). */
  ttft: ComparisonTtftSummary;
  /** Basis-separated aligned energy efficiency (reused from EnergyStore; honest `null` when ambiguous). */
  energy: ComparisonEnergySummary;
  /** Overall evidence quality based on sample depth, measurement kind, and known dimensions. */
  evidenceQuality: ComparisonEvidenceQuality;
  /** Explicit human-readable caveats for this cohort. */
  caveats: string[];
}

export interface ComparisonRateAccumulator {
  sum: number;
  min: number;
  max: number;
  samples: number;
}

export interface ComparisonTtftAccumulator {
  medianSumSec: number;
  medianMinSec: number | null;
  medianMaxSec: number | null;
  medianSamples: number;
  p95MinSec: number | null;
  p95MaxSec: number | null;
  p95LatestSec: number | null;
  p95LatestAt: number | null;
  p95Samples: number;
}

export interface ComparisonBasisEnergyAccumulator {
  alignedEnergyKwh: number;
  alignedOutputTokens: number;
  alignedDurationMs: number;
  samples: number;
}

export interface ComparisonDailyCohortAccumulator {
  cohortKey: string;
  dimensions: ComparisonCohortDimensions;
  observationCount: number;
  activeDurationMs: number;
  firstObservedAt: number;
  lastObservedAt: number;
  aggregateDecodeTps: ComparisonRateAccumulator | null;
  aggregatePrefillTps: ComparisonRateAccumulator | null;
  directSingleRequestDecodeTps: ComparisonRateAccumulator | null;
  directSingleRequestPrefillTps: ComparisonRateAccumulator | null;
  estimatedPerRequestDecodeTps: ComparisonRateAccumulator | null;
  estimatedPerRequestPrefillTps: ComparisonRateAccumulator | null;
  ttft: ComparisonTtftAccumulator;
  wallAcEnergy: ComparisonBasisEnergyAccumulator | null;
  componentSensorEnergy: ComparisonBasisEnergyAccumulator | null;
  energyUnavailableReasons: ComparisonEnergyUnavailableReason[];
}

export interface ComparisonDailyBucketDisk {
  date: string;
  cohorts: Record<string, ComparisonDailyCohortAccumulator>;
  /** Number of distinct new cohorts dropped after deterministic daily cap was reached (lower bound when `omittedCohortCountIsLowerBound` is true). */
  omittedCohortCount: number;
  /** True when the per-day omitted-key dedup set reached its bounded memory cap (`COMPARISON_MAX_TRACKED_OMITTED_KEYS_PER_DAY`) so `omittedCohortCount` is a lower bound. */
  omittedCohortCountIsLowerBound?: boolean;
  /** Total rejected observations dropped after the deterministic daily cohort cap was reached. */
  omittedObservationCount?: number;
}

export interface ComparisonStoreDiskState {
  version: 1;
  updatedAt: number;
  days: Record<string, ComparisonDailyBucketDisk>;
}

export interface AlignedInferenceEnergyInterval {
  startMs: number;
  endMs: number;
  /** Node IDs covered by this aligned energy interval. */
  nodeIds: string[];
  /** Measured energy in kWh across `[startMs, endMs]` for `nodeIds`. */
  energyKwh: number;
  /** Aligned output tokens produced across `[startMs, endMs]` for this entity/TP group (TP-deduped). */
  outputTokens: number;
  /** Exact power measurement basis for this interval. */
  powerBasis: "wall-ac" | "component-sensor";
  /** True ONLY when wall-ac energy comes from a wall meter covering exclusively `nodeIds` (no outside nodes). */
  isExclusiveWallMeter: boolean;
  /** True when the wall meter covers nodes from more than one hardware vendor. */
  isMixedVendorMeter: boolean;
  /** Optional meter ID when `powerBasis === "wall-ac"` (never persisted to comparisons.json). */
  meterId?: string | null;
}

export type ComparisonDimensionMatchStatus =
  | "matched"
  | "mismatched"
  | "unknown"
  | "target-diff";

export interface ComparisonDimensionCheck {
  dimension: ComparisonDimensionKey;
  label: string;
  valueA: string;
  valueB: string;
  status: ComparisonDimensionMatchStatus;
  detail: string | null;
}

export type ComparisonCompatibilityVerdict =
  | "comparable"
  | "caution"
  | "incompatible";

export type ComparisonMetricDeltaKey =
  | "aggregateDecodeTps"
  | "aggregatePrefillTps"
  | "directSingleRequestDecodeTps"
  | "directSingleRequestPrefillTps"
  | "estimatedPerRequestDecodeTps"
  | "estimatedPerRequestPrefillTps"
  | "ttftMedianSummarySec"
  | "whPer1MOutputTokens"
  | "tokensPerWh";

export interface ComparisonMetricDelta {
  metric: ComparisonMetricDeltaKey;
  label: string;
  unit: string;
  valueA: number | null;
  valueB: number | null;
  /** Absolute difference `valueB - valueA` when comparable on the same basis, else `null`. */
  delta: number | null;
  /** Relative percent change `((valueB - valueA) / valueA) * 100` when `valueA > 0` and comparable, else `null`. */
  deltaPct: number | null;
  /** Non-null when metric comparison is withheld (e.g. cross-basis wall-ac vs component-sensor). */
  blockedReason: string | null;
}

export interface ComparisonCompatibilityResult {
  verdict: ComparisonCompatibilityVerdict;
  compareDimension: ComparisonTargetDimension;
  /** True when the two cohorts' `[firstObservedAt, lastObservedAt]` spans overlap in time. */
  overlappingPeriods: boolean;
  checks: ComparisonDimensionCheck[];
  mismatchedDimensions: ComparisonDimensionKey[];
  unknownDimensions: ComparisonDimensionKey[];
  reasons: string[];
  /** Explicit caution flags (sparse samples, EMA source, engine-window cache, reported-window TTFT, overlapping periods). */
  warnings: string[];
  /** Guarded deltas (`valueB` vs `valueA`); suppressed (`null`) when `verdict === "incompatible"`. NEVER emits an unqualified winner label. */
  deltas: ComparisonMetricDelta[];
}

export interface ComparisonVersionPairSuggestion {
  key: string;
  model: string;
  engine: EngineBackend;
  hardware: string;
  tpLayout: string;
  beforeCohortKey: string;
  afterCohortKey: string;
  beforeVersion: string;
  afterVersion: string;
  verdict: ComparisonCompatibilityVerdict;
  /** True when the two version cohorts overlapped in observation time (not a confirmed chronological upgrade). */
  overlappingPeriods: boolean;
}

export type ComparisonSortKey =
  | "aggregateDecodeTps"
  | "directSingleRequestDecodeTps"
  | "estimatedPerRequestDecodeTps"
  | "aggregatePrefillTps"
  | "ttftMedianSummarySec"
  | "whPer1MOutputTokens"
  | "tokensPerWh"
  | "observationCount"
  | "lastObservedAt"
  | "model";

export type ComparisonSortDirection = "asc" | "desc";

export interface ComparisonsReportResponse {
  generatedAt: number;
  period: ComparisonPeriodPreset;
  fromDate: string;
  toDate: string;
  vendor: ComparisonVendorFilter;
  filters: {
    model: string | null;
    engine: EngineBackend | null;
    minSamples: number;
  };
  retention: {
    dailyDays: number;
    maxCohortsPerDay: number;
    maxResponseCohorts: number;
    maxTrackedOmittedKeysPerDay?: number;
  };
  /** True when response rows or underlying daily buckets hit bounded capacity limits. */
  truncated: boolean;
  /** Number of cohorts omitted due to daily admission caps or response cap (lower bound when `omittedCohortCountIsLowerBound` is true). */
  omittedCohortCount: number;
  /** True when per-day omitted-key tracking saturated its bounded cap so `omittedCohortCount` is an honest lower bound (e.g. `256+`). */
  omittedCohortCountIsLowerBound?: boolean;
  /** Total rejected observations dropped across overflowed daily buckets in the queried period. */
  omittedObservationCount?: number;
  /** Total matched cohorts before `maxResponseCohorts` truncation. */
  totalCohorts: number;
  /** Distinct safe filter options available in the selected window & vendor. */
  availableModels: string[];
  availableEngines: EngineBackend[];
  /** Suggested before/after engine version pairs sharing model + engine + hardware. */
  versionPairs: ComparisonVersionPairSuggestion[];
  cohorts: ComparisonCohortRow[];
  notes: string[];
}

// ---------------------------------------------------------------------------
// Gamification Missions & Badges (/api/achievements, /missions)
// ---------------------------------------------------------------------------

export type AchievementTier =
  | "bronze"
  | "silver"
  | "gold"
  | "platinum"
  | "mythic";

export type AchievementCategory =
  | "fleet"
  | "tokens"
  | "output"
  | "savings"
  | "energy"
  | "performance"
  | "caching"
  | "craft";

export interface AchievementBadgeDefinition {
  id: string;
  name: string;
  description: string;
  category: AchievementCategory;
  tier: AchievementTier;
  xp: number;
  targetValue: number;
  unit: string;
  caveat?: string;
  iconKey: string;
}

export interface AchievementBadgeProgress extends AchievementBadgeDefinition {
  unlocked: boolean;
  unlockedAt: number | null;
  retroactive: boolean;
  currentValue: number;
  bestValue: number;
  progressPct: number;
}

export interface AchievementsSummary {
  unlockedCount: number;
  totalCount: number;
  xp: number;
  maxXp: number;
  rank: string;
}

export interface AchievementsReportSummary extends AchievementsSummary {
  nextRank: string | null;
  nextRankXp: number | null;
  tierCounts: Record<AchievementTier, { unlocked: number; total: number }>;
}

export interface AchievementsReportStats {
  configuredNodes: number;
  onlineNodes: number;
  activeVendors: number;
  totalTokens: number;
  outputTokens: number;
  cachedTokens: number;
  hypotheticalHostedCostUsd: number;
  lifetimeMeasuredKwh: number;
  lifetimeEnergyNote: string;
  peakDecodeTps: number;
  peakConcurrentRequests: number;
  peakActiveEfficiencyTokPerW: number;
  speculativeAcceptedTokens: number;
  distinctBackends: number;
  distinctModels: number;
  currentStreakDays: number;
  bestStreakDays: number;
}

export interface AchievementsReportResponse {
  generatedAt: number;
  scope: "cluster";
  summary: AchievementsReportSummary;
  stats: AchievementsReportStats;
  badges: AchievementBadgeProgress[];
}

export interface AchievementUnlockRecord {
  unlockedAt: number | null;
  retroactive: boolean;
  milestoneValue: number;
}

export interface AchievementHighWaterState {
  configuredNodes: number;
  onlineNodes: number;
  activeVendors: number;
  totalTokens: number;
  outputTokens: number;
  cachedTokens: number;
  hypotheticalHostedCostUsd: number;
  lifetimeMeasuredKwh: number;
  peakDecodeTps: number;
  peakConcurrentRequests: number;
  peakActiveEfficiencyTokPerW: number;
  speculativeAcceptedTokens: number;
  bestStreakDays: number;
  activeTpGroup: number;
  confirmedRdmaLink: number;
  usableWallMeter: number;
  readyCalibration: number;
}

export interface AchievementDiskState {
  version: 1;
  updatedAt: number;
  unlocks: Record<string, AchievementUnlockRecord>;
  highWater: AchievementHighWaterState;
  seenBackends: EngineBackend[];
  seenModelHashes: string[];
  activeUtcDates: string[];
  /** Number of consecutive UTC active days evicted immediately prior to `streakPrefixBeforeDate` (0 when none). */
  streakPrefixDays?: number;
  /** First retained UTC date (`YYYY-MM-DD`, equal to `activeUtcDates[0]`) anchored to `streakPrefixDays`, or `null`. */
  streakPrefixBeforeDate?: string | null;
}

// ---------------------------------------------------------------------------
// Local-First Storage Overview (/api/storage, /storage)
// ---------------------------------------------------------------------------

export type StorageVendorFilter = EnergyVendorFilter;

export type NodeStorageHealthState =
  | "ok"
  | "partial"
  | "unavailable"
  | "unsupported"
  | "offline"
  | "stale";

export interface StorageTightestMountSummary {
  nodeId: string;
  nodeName: string;
  mount: string;
  fsType: string | null;
  totalBytes: number;
  usedBytes: number;
  availBytes: number;
  usedPct: number;
}

export interface StorageFleetTotals {
  /** Sum of conservatively deduplicated local capacity across fresh-online covered nodes, or `null` if 0 covered nodes. */
  localTotalBytes: number | null;
  localUsedBytes: number | null;
  localAvailBytes: number | null;
  localUsedPct: number | null;
  totalNodes: number;
  coveredNodes: number;
  unsupportedNodes: number;
  unavailableNodes: number;
  offlineOrStaleNodes: number;
  totalReadBytesPerSec: number | null;
  totalWriteBytesPerSec: number | null;
  tightestMount: StorageTightestMountSummary | null;
  detectedNetworkShareCount: number;
}

export interface NodeStorageOverview {
  nodeId: string;
  nodeName: string;
  platform: PlatformType;
  vendor: EnergyVendorTag;
  status: NodeStatus;
  stale: boolean;
  storageState: NodeStorageHealthState;
  localObservedAt: number | null;
  localSeq: number;
  networkObservedAt: number | null;
  networkStatus: StorageNetworkStatus;
  localTotalBytes: number | null;
  localUsedBytes: number | null;
  localAvailBytes: number | null;
  localUsedPct: number | null;
  primaryMount: string | null;
  localVolumes: StorageVolume[];
  networkVolumes: StorageVolume[];
  maxNvmeTempC: number | null;
  readBytesPerSec: number | null;
  writeBytesPerSec: number | null;
  readIops: number | null;
  writeIops: number | null;
  diskAlerts: Array<{
    id: string;
    severity: AlertSeverity;
    title: string;
    detail: string;
  }>;
}

export interface DetectedNetworkShareNodeMount {
  nodeId: string;
  nodeName: string;
  mount: string;
  device: string;
  fsType: string | null;
  totalBytes: number;
  usedBytes: number;
  availBytes: number;
  usedPct: number;
}

export interface StorageCapacityBytesSummary {
  totalBytes: number;
  usedBytes: number;
  availBytes: number;
  usedPct: number;
}

export interface DetectedNetworkShareSummary {
  id: string;
  label: string;
  fsType: string | null;
  mounts: DetectedNetworkShareNodeMount[];
  nodeCount: number;
  /** Conservative share capacity ONLY when pool identity is unambiguous; `null` otherwise. */
  aggregateBytes: StorageCapacityBytesSummary | null;
  aggregateAmbiguousReason: string | null;
}

export interface StorageOverviewResponse {
  generatedAt: number;
  vendor: StorageVendorFilter;
  totals: StorageFleetTotals;
  nodes: NodeStorageOverview[];
  /** Empty `[]` on local-only clusters; populated only when network mounts are detected. */
  networkShares: DetectedNetworkShareSummary[];
  /** Fleet-level network aggregate across multiple shares; `null` when >1 share exists or pool identity is ambiguous. */
  networkAggregateBytes: StorageCapacityBytesSummary | null;
  /** Opt-in on-disk model library and duplicate candidate summary across matching nodes. */
  modelInventory?: ModelInventoryOverview;
}

// ---------------------------------------------------------------------------
// Opt-In On-Disk Model Library & Duplicate Candidates (PR 2)
// ---------------------------------------------------------------------------

export type ModelArtifactFormat =
  | "gguf"
  | "mlx"
  | "safetensors"
  | "ollama"
  | "pytorch"
  | "unknown";

export type ModelCacheRootKind =
  | "hf-cache"
  | "ollama"
  | "lmstudio"
  | "mlx-cache"
  | "custom";

export interface ModelEntryStates {
  cached: boolean;
  catalog: boolean;
  loaded: boolean;
  active: boolean;
}

export interface ModelInventoryEntry {
  id: string;
  modelId: string;
  displayName: string;
  format: ModelArtifactFormat;
  quantization: string | null;
  rootKind: ModelCacheRootKind;
  rootLabel: string;
  logicalBytes: number;
  allocatedBytes: number | null;
  incompleteBytes: number;
  complete: boolean;
  auxiliary: boolean;
  contentDigest: string | null;
  revision: string | null;
  shardCount: number | null;
  /** Optional opaque backing-object identity (hashed sorted `dev:ino` set) distinguishing shared-blob/hardlink aliases from independent physical copies. */
  backingKey?: string | null;
  states: ModelEntryStates;
}

export type NodeModelInventoryStatus =
  | "ok"
  | "partial"
  | "truncated"
  | "disabled"
  | "unsupported"
  | "offline"
  | "error";

export interface NodeModelInventory {
  nodeId: string;
  nodeName: string;
  platform: PlatformType;
  status: NodeModelInventoryStatus;
  scannedAt: number | null;
  truncated: boolean;
  rootsScanned: number;
  rootsSkippedUnsafe: number;
  totalLogicalBytes: number | null;
  totalAllocatedBytes: number | null;
  incompleteBytes: number;
  /** Populated ONLY on complete, non-truncated Ollama scans (`status === "ok" && !truncated`). */
  orphanBlobCandidateBytes: number | null;
  models: ModelInventoryEntry[] | null;
}

export type DuplicateConfidence = "verified" | "probable" | "possible";

export interface DuplicateCandidateCopy {
  nodeId: string;
  nodeName: string;
  rootLabel: string;
  logicalBytes: number;
  allocatedBytes: number | null;
  /** True when this copy shares physical backing storage with another copy on the same node (e.g. Ollama tag alias or hardlink). */
  sharedBacking?: boolean;
  states: ModelEntryStates;
}

export interface DuplicateCandidateGroup {
  id: string;
  canonicalModel: string;
  format: ModelArtifactFormat;
  quantization: string | null;
  confidence: DuplicateConfidence;
  evidence: string;
  copies: DuplicateCandidateCopy[];
  copyCount: number;
  /** Distinct independently backed physical copies across nodes (same-node shared-backing aliases count once). */
  distinctPhysicalCopies?: number;
  totalLogicalBytes: number;
  excessLogicalBytes: number;
}

export interface ModelInventoryOverview {
  enabledNodes: number;
  scannedNodes: number;
  disabledNodes: number;
  unsupportedNodes: number;
  totalLogicalBytes: number;
  totalAllocatedBytes: number | null;
  totalIncompleteBytes: number;
  duplicateCandidates: DuplicateCandidateGroup[];
  nodes: NodeModelInventory[];
}

export type AgentModelState = "cached" | "catalog" | "loaded" | "active";

export interface AgentModelEntry {
  nodeId: string;
  nodeName: string;
  platform: PlatformType;
  modelId: string;
  displayName: string;
  servedModel?: string | null;
  format: ModelArtifactFormat;
  quantization: string | null;
  rootKind: ModelCacheRootKind | null;
  rootLabel: string | null;
  logicalBytes: number | null;
  allocatedBytes: number | null;
  incompleteBytes: number | null;
  complete: boolean | null;
  auxiliary: boolean;
  backend: EngineBackend | null;
  endpoint: string | null;
  states: ModelEntryStates;
}

export interface AgentModelsResponse {
  generatedAt: number;
  count: number;
  scannedNodes: number;
  disabledNodes: number;
  unsupportedNodes: number;
  models: AgentModelEntry[];
}
