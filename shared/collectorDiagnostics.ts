import {
  getNodeStaleThresholdMs,
  NODE_STALE_MS,
  type ClusterSnapshot,
  type EngineBackend,
  type EngineSnapshot,
  type GpuDeviceMetrics,
  type GpuMetrics,
  type NodeCollectorSource,
  type NodeSnapshot,
} from "./types.ts";

export type CollectorHealthState =
  | "offline"
  | "delayed"
  | "initializing"
  | "restricted-endpoint"
  | "native-fallback"
  | "unknown"
  | "healthy";

export type CollectorConditionKind =
  | "offline"
  | "delayed"
  | "initializing"
  | "restricted-endpoint"
  | "native-fallback"
  | "unsupported-metric"
  | "unknown";

export type CollectorFreshnessState =
  | "fresh"
  | "delayed"
  | "initializing"
  | "offline"
  | "unknown";

export type CollectorDiagnosticFilter =
  | "all"
  | "affected"
  | "healthy"
  | "throttled"
  | "offline"
  | "delayed"
  | "initializing"
  | "restricted-endpoint"
  | "native-fallback"
  | "unsupported-metric"
  | "unknown";

export interface RedactedUnavailableReason {
  key: string;
  label: string;
  reason: string;
}

export interface CollectorSecondaryReason {
  condition: Exclude<CollectorConditionKind, "unsupported-metric">;
  label: string;
  reason: string;
  isLastKnown: boolean;
}

export interface PerformanceDiagnosis {
  kind: "gpu-throttling";
  severity: "warning";
  /** Multi-GPU device index when derived from a specific entry in `gpu.devices[]`, else `null`. */
  deviceIndex: number | null;
  /** Strictly allowlisted human-readable throttling cause labels. */
  reasons: string[];
  clockMhz: number;
  maxClockMhz: number | null;
  clockPctOfMax: number | null;
  summary: string;
  explanation: string;
}

export interface NodeCollectorDiagnostic {
  nodeId: string;
  nodeName: string;
  platform: NodeSnapshot["platform"];
  nodePath: string;
  primaryState: CollectorHealthState;
  /** Evidenced fault and capability-limit conditions (ordered by precedence). */
  conditions: CollectorConditionKind[];
  /** True only for real faults, ambiguity, or fresh actionable throttling (never static capability limits alone). */
  affected: boolean;
  /** True when the node has one or more informational capability limits (`unavailable[]`). */
  hasCapabilityLimits: boolean;
  freshness: CollectorFreshnessState;
  source: NodeCollectorSource;
  sourceLabel: string;
  /** True when `source` reflects an earlier retained reading while the node is offline or delayed. */
  sourceIsLastKnown: boolean;
  lastSampleTs: number | null;
  /** Age of last successful server observation (`nowMs - lastSampleTs`), or `null` if never observed. */
  lastSampleAgeMs: number | null;
  /** True when `lastSampleAgeMs` reflects a last-known sample on an offline or delayed node. */
  sampleAgeIsLastKnown: boolean;
  /** Effective mactop hardware sample age (`metricsAgeMs + lastSampleAgeMs`) when mactop age is present. */
  effectiveMactopAgeMs: number | null;
  pollLatencyMs: number | null;
  /** Short redacted primary explanation for the node's collector state (never raw error strings). */
  summaryReason: string;
  /** Concise notes for simultaneous non-primary fault/degraded conditions (e.g. delayed + restricted). */
  secondaryReasons: CollectorSecondaryReason[];
  /** Strictly allowlisted missing/unsupported metric explanations. */
  missingMetrics: RedactedUnavailableReason[];
  restrictedEngineCount: number;
  /** Strictly allowlisted backend labels for auth-restricted endpoints. */
  restrictedBackends: string[];
  /** At most one evidence-based GPU throttling + clocks diagnosis (strictly suppressed when not fresh online). */
  performanceDiagnosis: PerformanceDiagnosis | null;
}

export interface CollectorDiagnosticsSummary {
  totalNodes: number;
  affectedCount: number;
  healthyCount: number;
  throttledCount: number;
  capabilityLimitedCount: number;
  countsByState: Record<CollectorHealthState, number>;
  countsByCondition: Record<CollectorConditionKind, number>;
  nodes: NodeCollectorDiagnostic[];
}

export const COLLECTOR_SOURCE_LABELS: Record<NodeCollectorSource, string> = {
  mactop: "mactop",
  "macos-fallback": "macOS native fallback",
  "nvidia-smi": "nvidia-smi",
  "amdgpu-sysfs": "AMD amdgpu sysfs",
  "lucebox-http": "LuceBox HTTP API",
  "http-inference": "HTTP inference API",
  unknown: "Unknown",
};

const VALID_COLLECTOR_SOURCES = new Set<NodeCollectorSource>([
  "mactop",
  "macos-fallback",
  "nvidia-smi",
  "amdgpu-sysfs",
  "lucebox-http",
  "http-inference",
  "unknown",
]);

/** Strict allowlist mapping known `EngineBackend` literals to safe display labels. */
const ENGINE_BACKEND_LABELS: Record<Exclude<EngineBackend, "unknown">, string> = {
  tensorfold: "TensorFold",
  "ds41-fast": "DS41-Fast",
  hyperflare: "Hyperflare",
  nemochonk: "NemoChonk",
  strata: "Strata",
  tundra: "Tundra",
  splash: "Splash",
  mtplx: "MTPLX",
  kaillm: "kaiLLM",
  nativ: "Nativ",
  vllm: "vLLM",
  sglang: "SGLang",
  "llama.cpp": "llama.cpp",
  ollama: "Ollama",
  "mlx-serve": "MLX-Serve",
  omlx: "oMLX",
  sushi: "Sushi",
  "anemll-forge": "ANEMLL-Forge",
  localcode: "LocalCode",
  litellm: "LiteLLM",
  comfyui: "ComfyUI",
  lucebox: "LuceBox",
  "openai-compat": "OpenAI-compatible",
};

const FALLBACK_ENGINE_LABEL = "Inference endpoint";

/** Strict allowlist for `NodeSnapshot.unavailable[].metric` keys (never echoes raw reason or unrecognized keys). */
const UNAVAILABLE_METRIC_ALLOWLIST: Record<
  string,
  { label: string; reason: string }
> = {
  "gpu.vramTotalBytes": {
    label: "Discrete VRAM total",
    reason: "Unified memory architecture (shared CPU/GPU pool)",
  },
  "gpu.powerLimitW": {
    label: "GPU power limit",
    reason: "Power limit not exposed by GPU driver",
  },
  "gpu.processes[].gpuMemMiB": {
    label: "Per-process GPU VRAM",
    reason: "Per-process GPU memory not exposed by OS",
  },
  ane: {
    label: "ANE telemetry",
    reason: "Neural Engine power/utilization requires mactop",
  },
  mactop: {
    label: "mactop telemetry",
    reason: "mactop unavailable; using macOS native fallback",
  },
  gpu: {
    label: "GPU telemetry",
    reason: "Host GPU metrics not exposed by collector",
  },
  memory: {
    label: "Memory telemetry",
    reason: "Host memory metrics not exposed by collector",
  },
  cpu: {
    label: "CPU telemetry",
    reason: "Host CPU metrics not exposed by collector",
  },
  thermals: {
    label: "Thermal telemetry",
    reason: "Thermal sensors not exposed by collector",
  },
  power: {
    label: "Power telemetry",
    reason: "Power sensors not exposed by collector",
  },
  storage: {
    label: "Storage telemetry",
    reason: "Storage metrics not exposed by collector",
  },
  fans: {
    label: "Fan telemetry",
    reason: "Fan sensors not exposed by collector",
  },
  rdma: {
    label: "RDMA telemetry",
    reason: "RDMA counters not exposed by collector",
  },
  network: {
    label: "Network telemetry",
    reason: "Network metrics not exposed by collector",
  },
  docker: {
    label: "Docker telemetry",
    reason: "Docker status not exposed by collector",
  },
  engines: {
    label: "Engine telemetry",
    reason: "Engine metrics not exposed by collector",
  },
  "engine.telemetry": {
    label: "Extended engine metrics",
    reason: "Extended KV-cache, slot, or counter telemetry not exposed by this endpoint",
  },
};

const GENERIC_UNAVAILABLE_METRIC: RedactedUnavailableReason = {
  key: "other",
  label: "Additional collector metric",
  reason: "Metric not exposed by collector",
};

/** Strict allowlist for GPU throttling reason tokens. Unrecognized strings are omitted. */
const THROTTLE_REASON_LABELS: Record<string, string> = {
  hw_thermal_slowdown: "hardware thermal slowdown",
  sw_thermal_slowdown: "software thermal slowdown",
  hw_power_brake_slowdown: "hardware power-brake slowdown",
  sw_power_cap: "power cap",
  hw_slowdown: "hardware slowdown",
  sync_boost: "sync boost limit",
  display_clock_setting: "display clock limit",
  thermal_serious: "serious thermal pressure",
  thermal_critical: "critical thermal pressure",
  thermal_trapping: "thermal trapping",
  thermal_sleeping: "thermal sleep limit",
};

const PRIMARY_STATE_ORDER: Record<CollectorHealthState, number> = {
  offline: 0,
  delayed: 1,
  initializing: 2,
  "restricted-endpoint": 3,
  "native-fallback": 4,
  unknown: 5,
  healthy: 6,
};

function isFiniteNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

function positiveFinite(v: unknown): number | null {
  return isFiniteNum(v) && v > 0 ? v : null;
}

function nonNegativeFinite(v: unknown): number | null {
  return isFiniteNum(v) && v >= 0 ? v : null;
}

function getObservedAt(node: NodeSnapshot): number | null {
  if (isFiniteNum(node.observedAt) && node.observedAt > 0) {
    return node.observedAt;
  }
  if (isFiniteNum(node.lastSeenTs) && node.lastSeenTs > 0) {
    return node.lastSeenTs;
  }
  return null;
}

function isNodeInitializingLocal(node: NodeSnapshot): boolean {
  if (node.initializing === true) return true;
  if (getObservedAt(node) !== null) return false;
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

function hasEverObservedSample(node: NodeSnapshot): boolean {
  if (getObservedAt(node) !== null) return true;
  return isFiniteNum(node.sampleSeq) && node.sampleSeq > 0;
}

function isNodeStaleLocal(
  node: NodeSnapshot,
  nowMs: number,
  pollIntervalMs: number,
): boolean {
  if (isNodeInitializingLocal(node)) return false;
  if (node.stale === true) return true;
  const observedAt = getObservedAt(node);
  if (observedAt === null) return false;
  const thresholdMs = Math.max(
    NODE_STALE_MS,
    getNodeStaleThresholdMs(pollIntervalMs),
  );
  return nowMs - observedAt > thresholdMs;
}

function getSafeEngineBackendLabel(backend: unknown): string {
  if (
    typeof backend === "string" &&
    Object.prototype.hasOwnProperty.call(ENGINE_BACKEND_LABELS, backend)
  ) {
    return ENGINE_BACKEND_LABELS[backend as Exclude<EngineBackend, "unknown">];
  }
  return FALLBACK_ENGINE_LABEL;
}

function getRestrictedEngines(engines: readonly EngineSnapshot[]): {
  count: number;
  backends: string[];
} {
  let count = 0;
  const backends: string[] = [];
  const seen = new Set<string>();
  for (const eng of engines) {
    if (eng?.extra?.authRequired !== true) continue;
    count += 1;
    const label = getSafeEngineBackendLabel(eng.backend);
    if (!seen.has(label)) {
      seen.add(label);
      backends.push(label);
    }
  }
  return { count, backends };
}

const AMD_GPU_RE =
  /\b(?:amd|radeon|instinct|strix(?:\s+halo)?|r9700|rx\s*\d{3,4}[a-z]*|mi[23]\d{2}[a-z]*|8060s|cdna|rdna)\b/i;

const NVIDIA_GPU_RE =
  /\b(?:nvidia|geforce|rtx|gtx|quadro|tesla|blackwell|gb10|gb200|h100|h200|b100|b200|a100|a6000|a40|a10|l40s?|l4)\b/i;

const NVIDIA_PSTATE_RE = /^P\d+$/i;

function resolveNodeCollectorSource(
  node: NodeSnapshot,
  initializing: boolean,
  hasSample: boolean,
): NodeCollectorSource {
  // Never infer a telemetry source while booting or on a never-successful offline node.
  if (initializing || (!hasSample && node.status === "offline")) {
    return "unknown";
  }

  if (
    typeof node.collectorSource === "string" &&
    VALID_COLLECTOR_SOURCES.has(node.collectorSource)
  ) {
    return node.collectorSource;
  }

  // Conservative fallback inference for older/synthetic snapshots lacking explicit `collectorSource`.
  if (node.platform === "apple-silicon") {
    if (node.metricsSource === "mactop") return "mactop";
    if (node.metricsSource === "fallback") return "macos-fallback";
    return "unknown";
  }

  const gpuText = [
    node.gpu?.name ?? "",
    ...(Array.isArray(node.gpu?.devices)
      ? node.gpu!.devices.map((d) => d?.name ?? "")
      : []),
  ]
    .join(" ")
    .trim();

  if (node.platform === "lucebox") {
    // Never infer `lucebox-http` from `webUiUrl` + `lucebox` engine (LuceBox SSH also has both).
    if (node.gpu !== null && AMD_GPU_RE.test(gpuText)) {
      return "amdgpu-sysfs";
    }
    return "unknown";
  }

  if (node.platform === "dgx-spark" || node.platform === "linux-gpu") {
    if (node.gpu === null) return "unknown";
    if (AMD_GPU_RE.test(gpuText)) {
      return "amdgpu-sysfs";
    }
    const hasCuda =
      typeof node.staticInfo?.cudaVersion === "string" &&
      node.staticInfo.cudaVersion.trim().length > 0;
    const hasNvidiaPstate =
      typeof node.gpu.pstate === "string" &&
      NVIDIA_PSTATE_RE.test(node.gpu.pstate.trim());
    if (NVIDIA_GPU_RE.test(gpuText) || hasCuda || hasNvidiaPstate) {
      return "nvidia-smi";
    }
    // Generic unidentified Linux GPU without affirmative NVIDIA/AMD evidence stays unknown.
    return "unknown";
  }

  return "unknown";
}

function collectRedactedMissingMetrics(
  node: NodeSnapshot,
  omitMactopEntry: boolean,
): RedactedUnavailableReason[] {
  if (!Array.isArray(node.unavailable) || node.unavailable.length === 0) {
    return [];
  }
  const out: RedactedUnavailableReason[] = [];
  const seenKeys = new Set<string>();
  for (const item of node.unavailable) {
    if (!item || typeof item !== "object") continue;
    const rawKey = typeof item.metric === "string" ? item.metric.trim() : "";
    if (omitMactopEntry && rawKey === "mactop") continue;
    if (
      rawKey.length > 0 &&
      Object.prototype.hasOwnProperty.call(UNAVAILABLE_METRIC_ALLOWLIST, rawKey)
    ) {
      if (seenKeys.has(rawKey)) continue;
      seenKeys.add(rawKey);
      const mapped = UNAVAILABLE_METRIC_ALLOWLIST[rawKey];
      out.push({ key: rawKey, label: mapped.label, reason: mapped.reason });
    } else if (!seenKeys.has(GENERIC_UNAVAILABLE_METRIC.key)) {
      seenKeys.add(GENERIC_UNAVAILABLE_METRIC.key);
      out.push({ ...GENERIC_UNAVAILABLE_METRIC });
    }
  }
  return out;
}

interface ThrottleCandidate {
  deviceIndex: number | null;
  throttling: boolean;
  throttleReasons: readonly string[] | undefined;
  utilPct: number | null;
  pstate: string | null;
  smClockMhz: number | null;
  graphicsClockMhz: number | null;
  maxSmClockMhz: number | null;
  powerW: number | null;
  powerLimitW: number | null;
}

function evaluateThrottleCandidate(
  cand: ThrottleCandidate,
  isMultiGpu: boolean,
): PerformanceDiagnosis | null {
  if (cand.throttling !== true) return null;

  const clockMhz =
    positiveFinite(cand.smClockMhz) ?? positiveFinite(cand.graphicsClockMhz);
  if (clockMhz === null) return null;

  const util = nonNegativeFinite(cand.utilPct) ?? 0;
  const isGpuActive = util >= 20 || cand.pstate === "P0";

  const rawReasons = Array.isArray(cand.throttleReasons)
    ? cand.throttleReasons
    : [];
  const mappedReasons: string[] = [];
  const seenReasons = new Set<string>();
  let hadExplicitReasons = false;

  for (const raw of rawReasons) {
    if (typeof raw !== "string") continue;
    const norm = raw.trim().toLowerCase();
    if (!norm) continue;
    hadExplicitReasons = true;
    if (
      norm === "none" ||
      norm.includes("idle") ||
      norm.includes("applications_clocks")
    ) {
      continue;
    }
    if (norm.includes("sw_power_cap") && !isGpuActive) {
      continue;
    }
    if (
      Object.prototype.hasOwnProperty.call(THROTTLE_REASON_LABELS, norm) &&
      !seenReasons.has(THROTTLE_REASON_LABELS[norm])
    ) {
      seenReasons.add(THROTTLE_REASON_LABELS[norm]);
      mappedReasons.push(THROTTLE_REASON_LABELS[norm]);
    }
  }

  // If explicit reasons were provided and none are actionable allowlisted causes, suppress diagnosis.
  if (hadExplicitReasons && mappedReasons.length === 0) {
    return null;
  }

  const maxClockMhz = positiveFinite(cand.maxSmClockMhz);
  const clockPctOfMax =
    maxClockMhz !== null ? Math.round((clockMhz / maxClockMhz) * 100) : null;
  const roundedClock = Math.round(clockMhz);
  const clockText =
    maxClockMhz !== null && clockPctOfMax !== null
      ? `${roundedClock} MHz (${clockPctOfMax}% of ${Math.round(maxClockMhz)} MHz max)`
      : `${roundedClock} MHz`;

  const gpuPrefix =
    isMultiGpu && cand.deviceIndex !== null ? `GPU ${cand.deviceIndex} ` : "GPU ";

  const powerW = nonNegativeFinite(cand.powerW);
  const powerLimitW = positiveFinite(cand.powerLimitW);
  const powerContext =
    mappedReasons.includes("power cap") && powerW !== null && powerLimitW !== null
      ? ` (${Math.round(powerW)}W / ${Math.round(powerLimitW)}W limit)`
      : "";

  const summary = `${gpuPrefix}throttling at ${clockText}`;
  const explanation =
    mappedReasons.length > 0
      ? `Active throttling flag (${mappedReasons.join(", ")}) with live ${gpuPrefix}clock at ${clockText}${powerContext}.`
      : `Active throttling flag reported with live ${gpuPrefix}clock at ${clockText}.`;

  return {
    kind: "gpu-throttling",
    severity: "warning",
    deviceIndex: cand.deviceIndex,
    reasons: mappedReasons,
    clockMhz: roundedClock,
    maxClockMhz: maxClockMhz !== null ? Math.round(maxClockMhz) : null,
    clockPctOfMax,
    summary,
    explanation,
  };
}

function candidateFromDevice(dev: GpuDeviceMetrics): ThrottleCandidate {
  return {
    deviceIndex: dev.index,
    throttling: dev.throttling === true,
    throttleReasons: dev.throttleReasons,
    utilPct: dev.utilPct,
    pstate: dev.pstate,
    smClockMhz: dev.smClockMhz,
    graphicsClockMhz: dev.graphicsClockMhz,
    maxSmClockMhz: dev.maxSmClockMhz,
    powerW: dev.powerW,
    powerLimitW: dev.powerLimitW,
  };
}

function candidateFromGpu(gpu: GpuMetrics): ThrottleCandidate {
  return {
    deviceIndex: null,
    throttling: gpu.throttling === true,
    throttleReasons: gpu.throttleReasons,
    utilPct: gpu.utilPct,
    pstate: gpu.pstate,
    smClockMhz: gpu.smClockMhz,
    graphicsClockMhz: gpu.graphicsClockMhz,
    maxSmClockMhz: gpu.maxSmClockMhz,
    powerW: gpu.powerW,
    powerLimitW: gpu.powerLimitW,
  };
}

export interface CollectorDiagnosticsOptions {
  /** True when the live WS/HTTP feed itself has stalled (suppresses fresh performance diagnoses). */
  streamStale?: boolean;
}

/**
 * Surfaces at most one evidence-based GPU throttling + clocks performance diagnosis.
 * - Strictly suppressed unless the node is fresh online (never emits stale diagnoses).
 * - On multi-GPU nodes (`gpu.devices` non-empty), evaluates strictly per-device so a
 *   throttled clockless GPU can never be combined with another GPU's clock.
 * - Never infers a diagnosis from GPU utilization or clocks alone.
 */
export function diagnoseNodePerformance(
  node: NodeSnapshot,
  nowMs: number,
  pollIntervalMs = 2500,
  options?: CollectorDiagnosticsOptions,
): PerformanceDiagnosis | null {
  if (options?.streamStale === true) return null;
  if (node.status !== "online") return null;
  if (isNodeInitializingLocal(node)) return null;
  if (isNodeStaleLocal(node, nowMs, pollIntervalMs)) return null;

  const lastSampleTs = getObservedAt(node);
  if (lastSampleTs === null) return null;

  const staleThresholdMs = Math.max(
    NODE_STALE_MS,
    getNodeStaleThresholdMs(pollIntervalMs),
  );
  if (
    (node.metricsSource === "mactop" || node.collectorSource === "mactop") &&
    nonNegativeFinite(node.metricsAgeMs) !== null
  ) {
    const effectiveAge =
      Math.max(0, node.metricsAgeMs!) + Math.max(0, nowMs - lastSampleTs);
    if (effectiveAge > staleThresholdMs) return null;
  }

  if (!node.gpu) return null;

  // Per-device evaluation ONLY when `gpu.devices` is populated (no cross-GPU mixing).
  if (Array.isArray(node.gpu.devices) && node.gpu.devices.length > 0) {
    const isMultiGpu = node.gpu.devices.length > 1;
    for (const dev of node.gpu.devices) {
      if (!dev) continue;
      const diag = evaluateThrottleCandidate(
        candidateFromDevice(dev),
        isMultiGpu,
      );
      if (diag !== null) return diag;
    }
    return null;
  }

  return evaluateThrottleCandidate(candidateFromGpu(node.gpu), false);
}

/**
 * Classifies a single node's collector health, freshness, telemetry source,
 * allowlisted missing-metric reasons, and optional fresh throttling diagnosis.
 * Pure & deterministic: takes an explicit `nowMs` (never reads `Date.now()`).
 */
export function diagnoseNodeCollector(
  node: NodeSnapshot,
  nowMs: number,
  pollIntervalMs = 2500,
  options?: CollectorDiagnosticsOptions,
): NodeCollectorDiagnostic {
  const initializing = isNodeInitializingLocal(node);
  const lastSampleTs = getObservedAt(node);
  const hasSample = hasEverObservedSample(node);
  const lastSampleAgeMs =
    lastSampleTs !== null ? Math.max(0, nowMs - lastSampleTs) : null;
  const staleThresholdMs = Math.max(
    NODE_STALE_MS,
    getNodeStaleThresholdMs(pollIntervalMs),
  );

  const effectiveMactopAgeMs =
    !initializing &&
    (node.metricsSource === "mactop" || node.collectorSource === "mactop") &&
    nonNegativeFinite(node.metricsAgeMs) !== null &&
    lastSampleAgeMs !== null
      ? Math.max(0, node.metricsAgeMs!) + lastSampleAgeMs
      : null;

  const isMactopAgedOut =
    effectiveMactopAgeMs !== null && effectiveMactopAgeMs > staleThresholdMs;
  const sampleAgeExceeded =
    lastSampleAgeMs !== null && lastSampleAgeMs > staleThresholdMs;
  const isOffline = !initializing && node.status === "offline";
  const isStreamStale = options?.streamStale === true;
  const isDelayed =
    !initializing &&
    !isOffline &&
    (isStreamStale ||
      isNodeStaleLocal(node, nowMs, pollIntervalMs) ||
      isMactopAgedOut);
  const isGraceStale =
    isDelayed && !isStreamStale && !isMactopAgedOut && !sampleAgeExceeded;

  const source = resolveNodeCollectorSource(node, initializing, hasSample);
  const sourceLabel = COLLECTOR_SOURCE_LABELS[source];
  const isLastKnownState = isOffline || isDelayed;
  const sourceIsLastKnown = isLastKnownState && source !== "unknown";
  const sampleAgeIsLastKnown = isLastKnownState && lastSampleAgeMs !== null;

  const restricted = getRestrictedEngines(
    Array.isArray(node.engines) ? node.engines : [],
  );
  const hasRestricted = !initializing && restricted.count > 0;

  // Never classify native-fallback during initialization or on a never-successful offline node.
  const hasNativeFallback =
    !initializing &&
    hasSample &&
    node.platform === "apple-silicon" &&
    (source === "macos-fallback" || node.metricsSource === "fallback");

  const hasExplicitUnavailableGpu =
    Array.isArray(node.unavailable) &&
    node.unavailable.some(
      (item) =>
        item &&
        typeof item === "object" &&
        typeof item.metric === "string" &&
        item.metric.trim() === "gpu",
    );

  const missingMetrics = initializing
    ? []
    : collectRedactedMissingMetrics(node, hasNativeFallback);
  const hasCapabilityLimits = missingMetrics.length > 0;

  const performanceDiagnosis =
    !initializing && !isOffline && !isDelayed
      ? diagnoseNodePerformance(node, nowMs, pollIntervalMs, options)
      : null;

  // Unexplained missing GPU telemetry on an online host (not explained by explicit `unavailable` `gpu`,
  // `lucebox-http` appliance mode, or `http-inference` HTTP-only endpoints).
  // Unrelated capability limits must NOT mask missing GPU telemetry.
  const hasUnexplainedMissingGpu =
    !initializing &&
    !isOffline &&
    node.status === "online" &&
    node.gpu === null &&
    source !== "lucebox-http" &&
    source !== "http-inference" &&
    !hasExplicitUnavailableGpu;

  // Ambiguous / unknown cause: degraded/sleeping without specific evidence,
  // online without sample timestamp, or online missing GPU/core hardware without documented reason.
  const hasCoreHardwareMissingWithoutCause =
    !initializing &&
    !isOffline &&
    !isDelayed &&
    node.status === "online" &&
    node.gpu === null &&
    node.cpu === null &&
    node.memory === null &&
    !hasCapabilityLimits &&
    !hasRestricted;

  const hasMissingTimestampWhenActive =
    !initializing && !isOffline && lastSampleTs === null;

  const hasUnexplainedDegraded =
    !initializing &&
    !isOffline &&
    !isDelayed &&
    (node.status === "degraded" || node.status === "sleeping") &&
    !hasRestricted &&
    !hasNativeFallback;

  const isUnknownCause =
    hasMissingTimestampWhenActive ||
    hasUnexplainedDegraded ||
    hasUnexplainedMissingGpu ||
    hasCoreHardwareMissingWithoutCause;

  const conditions: CollectorConditionKind[] = [];
  if (isOffline) conditions.push("offline");
  if (isDelayed) conditions.push("delayed");
  if (initializing) conditions.push("initializing");
  if (hasRestricted) conditions.push("restricted-endpoint");
  if (hasNativeFallback) conditions.push("native-fallback");
  if (isUnknownCause) conditions.push("unknown");
  if (hasCapabilityLimits) conditions.push("unsupported-metric");

  let primaryState: CollectorHealthState;
  if (isOffline) {
    primaryState = "offline";
  } else if (isDelayed) {
    primaryState = "delayed";
  } else if (initializing) {
    primaryState = "initializing";
  } else if (hasRestricted) {
    primaryState = "restricted-endpoint";
  } else if (hasNativeFallback) {
    primaryState = "native-fallback";
  } else if (isUnknownCause) {
    primaryState = "unknown";
  } else {
    primaryState = "healthy";
  }

  let freshness: CollectorFreshnessState;
  if (initializing) {
    freshness = "initializing";
  } else if (isOffline) {
    freshness = "offline";
  } else if (isDelayed) {
    freshness = "delayed";
  } else if (lastSampleTs === null) {
    freshness = "unknown";
  } else {
    freshness = "fresh";
  }

  // Static capability limits alone do NOT mark a healthy node as affected.
  const affected =
    primaryState !== "healthy" || performanceDiagnosis !== null;

  const delayedReasonText = isStreamStale
    ? "Dashboard stream stalled — telemetry is not advancing"
    : isMactopAgedOut
      ? "Cached mactop telemetry exceeded freshness threshold"
      : sampleAgeExceeded
        ? "Last successful sample exceeded freshness threshold"
        : isGraceStale
          ? "Recent collector poll failed — serving last-known sample"
          : "Collector sample is delayed";

  const restrictedReasonText =
    restricted.count === 1
      ? `Protected inference endpoint requires API credentials (${restricted.backends.join(", ")})`
      : `Protected inference endpoints require API credentials (${restricted.backends.join(", ")})`;

  const nativeFallbackReasonText =
    "Using macOS native fallback (mactop unavailable; power, die thermals, and DRAM bandwidth limited)";

  const unknownReasonText =
    hasUnexplainedMissingGpu && !hasMissingTimestampWhenActive
      ? "GPU telemetry missing — cause unknown"
      : "Incomplete or degraded telemetry (cause unavailable)";

  let summaryReason: string;
  if (primaryState === "offline") {
    summaryReason =
      node.sleepTolerant === true
        ? "Node offline (sleep-tolerant) — no recent successful collector sample"
        : "Node offline — no recent successful collector sample";
  } else if (primaryState === "delayed") {
    summaryReason = delayedReasonText;
  } else if (primaryState === "initializing") {
    summaryReason = "Waiting for initial collector sample";
  } else if (primaryState === "restricted-endpoint") {
    summaryReason = restrictedReasonText;
  } else if (primaryState === "native-fallback") {
    summaryReason = nativeFallbackReasonText;
  } else if (primaryState === "unknown") {
    summaryReason = unknownReasonText;
  } else if (performanceDiagnosis !== null) {
    summaryReason = performanceDiagnosis.summary;
  } else if (hasCapabilityLimits) {
    summaryReason =
      missingMetrics.length === 1
        ? "Collector healthy · 1 capability limit"
        : `Collector healthy · ${missingMetrics.length} capability limits`;
  } else {
    summaryReason = "Collector healthy";
  }

  // Surface all simultaneous non-primary fault/degraded conditions so none are hidden.
  const secondaryReasons: CollectorSecondaryReason[] = [];
  for (const cond of conditions) {
    if (cond === "unsupported-metric" || cond === primaryState) continue;
    let label: string;
    let baseText: string;
    switch (cond) {
      case "restricted-endpoint":
        label = "Restricted";
        baseText = restrictedReasonText;
        break;
      case "native-fallback":
        label = "Native fallback";
        baseText = nativeFallbackReasonText;
        break;
      case "unknown":
        label = "Unknown";
        baseText = unknownReasonText;
        break;
      case "delayed":
        label = "Delayed";
        baseText = delayedReasonText;
        break;
      case "offline":
        label = "Offline";
        baseText = "Node offline — no recent successful collector sample";
        break;
      case "initializing":
        label = "Initializing";
        baseText = "Waiting for initial collector sample";
        break;
    }
    secondaryReasons.push({
      condition: cond,
      label,
      reason: isLastKnownState ? `${baseText} (last-known)` : baseText,
      isLastKnown: isLastKnownState,
    });
  }

  const pollLatencyMs = nonNegativeFinite(node.pollLatencyMs);

  return {
    nodeId: node.id,
    nodeName: node.name,
    platform: node.platform,
    nodePath: `/node/${encodeURIComponent(node.id)}`,
    primaryState,
    conditions,
    affected,
    hasCapabilityLimits,
    freshness,
    source,
    sourceLabel,
    sourceIsLastKnown,
    lastSampleTs,
    lastSampleAgeMs,
    sampleAgeIsLastKnown,
    effectiveMactopAgeMs,
    pollLatencyMs,
    summaryReason,
    secondaryReasons,
    missingMetrics,
    restrictedEngineCount: restricted.count,
    restrictedBackends: restricted.backends,
    performanceDiagnosis,
  };
}

/**
 * Sorts diagnostics with affected nodes first (by severity precedence, then fresh
 * throttled healthy nodes, then healthy nodes), tie-breaking alphabetically by name.
 */
export function compareNodeDiagnostics(
  a: NodeCollectorDiagnostic,
  b: NodeCollectorDiagnostic,
): number {
  if (a.affected !== b.affected) {
    return a.affected ? -1 : 1;
  }
  const rankA = PRIMARY_STATE_ORDER[a.primaryState];
  const rankB = PRIMARY_STATE_ORDER[b.primaryState];
  if (rankA !== rankB) return rankA - rankB;
  if (
    (a.performanceDiagnosis !== null) !== (b.performanceDiagnosis !== null)
  ) {
    return a.performanceDiagnosis !== null ? -1 : 1;
  }
  const nameCmp = a.nodeName.localeCompare(b.nodeName);
  if (nameCmp !== 0) return nameCmp;
  return a.nodeId.localeCompare(b.nodeId);
}

/**
 * Builds the fleet-wide collector diagnostics summary from an existing ClusterSnapshot
 * and explicit clock `nowMs` (zero network probes, zero client arrival-time dependence).
 */
export function buildCollectorDiagnostics(
  snapshot: ClusterSnapshot,
  nowMs: number,
  options?: CollectorDiagnosticsOptions,
): CollectorDiagnosticsSummary {
  const countsByState: Record<CollectorHealthState, number> = {
    offline: 0,
    delayed: 0,
    initializing: 0,
    "restricted-endpoint": 0,
    "native-fallback": 0,
    unknown: 0,
    healthy: 0,
  };
  const countsByCondition: Record<CollectorConditionKind, number> = {
    offline: 0,
    delayed: 0,
    initializing: 0,
    "restricted-endpoint": 0,
    "native-fallback": 0,
    "unsupported-metric": 0,
    unknown: 0,
  };

  let affectedCount = 0;
  let healthyCount = 0;
  let throttledCount = 0;
  let capabilityLimitedCount = 0;

  const nodes = snapshot.nodes
    .map((n) => diagnoseNodeCollector(n, nowMs, snapshot.pollIntervalMs, options))
    .sort(compareNodeDiagnostics);

  for (const diag of nodes) {
    countsByState[diag.primaryState] += 1;
    if (diag.affected) affectedCount += 1;
    else healthyCount += 1;
    if (diag.performanceDiagnosis !== null) throttledCount += 1;
    if (diag.hasCapabilityLimits) capabilityLimitedCount += 1;
    for (const cond of diag.conditions) {
      countsByCondition[cond] += 1;
    }
  }

  return {
    totalNodes: nodes.length,
    affectedCount,
    healthyCount,
    throttledCount,
    capabilityLimitedCount,
    countsByState,
    countsByCondition,
    nodes,
  };
}

/**
 * Filters a sorted diagnostic list by status/category while preserving affected-first ordering.
 */
export function filterCollectorDiagnostics(
  nodes: readonly NodeCollectorDiagnostic[],
  filter: CollectorDiagnosticFilter,
): NodeCollectorDiagnostic[] {
  if (filter === "all") return nodes.slice();
  if (filter === "affected") return nodes.filter((n) => n.affected);
  if (filter === "healthy") return nodes.filter((n) => !n.affected);
  if (filter === "throttled") {
    return nodes.filter((n) => n.performanceDiagnosis !== null);
  }
  if (filter === "unsupported-metric") {
    return nodes.filter((n) => n.hasCapabilityLimits);
  }
  return nodes.filter(
    (n) => n.primaryState === filter || n.conditions.includes(filter),
  );
}
