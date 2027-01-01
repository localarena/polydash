import {
  detectNodeEnergyVendor,
  ENERGY_MS_PER_DAY,
  ENERGY_WATT_MS_PER_KWH,
  enumerateUtcDates,
  isValidEnergyVendorFilter,
  parseUtcDateStartMs,
  round1,
  roundEnergyKwh,
  toUtcDateKey,
} from "./energyAccounting.ts";
import {
  MAX_PLAUSIBLE_DECODE_TPS,
  MAX_PLAUSIBLE_PREFILL_TPS,
  type AlignedInferenceEnergyInterval,
  type ComparisonBasisEnergyAccumulator,
  type ComparisonBasisEnergySummary,
  type ComparisonCacheEvidence,
  type ComparisonCacheState,
  type ComparisonCohortDimensions,
  type ComparisonCohortRow,
  type ComparisonCompatibilityResult,
  type ComparisonCompatibilityVerdict,
  type ComparisonConcurrencyBucket,
  type ComparisonContextBucket,
  type ComparisonDailyCohortAccumulator,
  type ComparisonDimensionCheck,
  type ComparisonDimensionKey,
  type ComparisonEnergySummary,
  type ComparisonEnergyUnavailableReason,
  type ComparisonEvidenceQuality,
  type ComparisonMeasurementKind,
  type ComparisonMetricDelta,
  type ComparisonPeriodPreset,
  type ComparisonPowerBasis,
  type ComparisonRateAccumulator,
  type ComparisonRateSummary,
  type ComparisonSortDirection,
  type ComparisonSortKey,
  type ComparisonTargetDimension,
  type ComparisonTtftAccumulator,
  type ComparisonTtftSummary,
  type ComparisonVendorFilter,
  type ComparisonVersionPairSuggestion,
  type EngineBackend,
  type EngineRole,
  type EngineSnapshot,
  type EnergyVendorTag,
  type NodeSnapshot,
} from "./types.ts";

// ---------------------------------------------------------------------------
// Retention & Bounded Capacity Constants (Documented for Future Storage Unification)
// ---------------------------------------------------------------------------

export const COMPARISON_DAILY_RETENTION_DAYS = 90;
export const COMPARISON_MAX_COHORTS_PER_DAY = 250;
export const COMPARISON_MAX_TRACKED_OMITTED_KEYS_PER_DAY = 256;
export const COMPARISON_MAX_RESPONSE_COHORTS = 500;
export const COMPARISON_SPARSE_SAMPLE_THRESHOLD = 5;
export const COMPARISON_HIGH_QUALITY_SAMPLE_THRESHOLD = 15;
export const COMPARISON_MAX_PLAUSIBLE_TTFT_SEC = 3_600;
export const COMPARISON_MAX_TP_MULTIPLIER = 32;

const VALID_COMPARISON_PERIODS = new Set<ComparisonPeriodPreset>([
  "today",
  "7d",
  "30d",
  "90d",
  "custom",
]);

const VALID_ENGINE_BACKENDS = new Set<EngineBackend>([
  "tensorfold",
  "ds41-fast",
  "hyperflare",
  "nemochonk",
  "strata",
  "tundra",
  "splash",
  "mtplx",
  "kaillm",
  "nativ",
  "vllm",
  "sglang",
  "llama.cpp",
  "ollama",
  "mlx-serve",
  "omlx",
  "sushi",
  "anemll-forge",
  "localcode",
  "litellm",
  "comfyui",
  "lucebox",
  "openai-compat",
  "unknown",
]);

const EMA_BACKENDS = new Set<EngineBackend>(["lucebox"]);
const NEVER_RATE_BACKENDS = new Set<EngineBackend>([
  "ollama",
  "comfyui",
  "litellm",
  "localcode",
]);

// ---------------------------------------------------------------------------
// String Sanitization & Safe Identifier Normalization
// ---------------------------------------------------------------------------

const CONTROL_CHARS_RE = /[\u0000-\u001f\u007f]+/g;
const URL_RE = /\b(?:https?|wss?|ssh|ftp|file):\/\/[^\s"'<>)]+/gi;
const USERINFO_RE = /\b[^\s/@:()"'<>]+:[^\s/@()"'<>]+@[^\s)"'<>]*/g;
const CREDENTIAL_PAIR_RE =
  /\b(?:(?:bearer|basic)\s+[A-Za-z0-9._~+/=-]{4,}|(?:api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|private[_-]?key|token|secret|password|passwd|pwd|pass|auth|key)\s*[:=]\s*[^\s,;)]+)/gi;
const SECRET_PREFIX_RE =
  /\b(?:sk-(?:proj|ant|live|test|svcacct|admin|or-v1)-[A-Za-z0-9_-]{4,}|(?:sk|pk|rk)-[A-Za-z0-9_-]{6,}|(?:sk|pk|rk|ghp|gho|ghu|ghs|ghr|hf|glpat|xox[baprs])_[A-Za-z0-9_-]{4,}|AIza[0-9A-Za-z_-]{10,})\b/gi;
const USER_AT_HOST_RE = /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g;
const EMBEDDED_FS_PATH_RE =
  /(?:^|[\s([{"'])(?:\/(?:Users|home|tmp|var|opt|etc|mnt|Volumes|root|srv|private|usr|data|models|weights|cache|proc|sys|dev)\/[^\s)\]}"']+|~\/[^\s)\]}"']+|[A-Za-z]:\\[^\s)\]}"']+)/gi;
const IPV4_RE = /\b(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?\b/g;
const STRICT_IPV4_RE =
  /^(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)$/;
const IPV6_RE = /\b(?:[0-9a-f]{0,4}:){2,7}[0-9a-f]{0,4}\b/gi;
const LOCAL_HOST_RE = /\b[A-Za-z0-9-]+\.(?:local|lan|internal|home|ts\.net)\b(?::\d{1,5})?/gi;
const LEADING_FORMULA_RE = /^[\s]*[=+\-@\t\r]/;
const SAFE_ORG_MODEL_RE =
  /^([A-Za-z0-9][A-Za-z0-9._-]{0,63})\/([A-Za-z0-9][A-Za-z0-9._:@-]{0,127})$/;
const VERSION_DISALLOWED_CHARS_RE = /[\u0000-\u001f\u007f\s()[\]{}/\\:@?#"',;]/;
const VERSION_CREDENTIAL_PREFIX_RE =
  /^(?:sk|pk|rk|ghp|gho|ghu|ghs|ghr|hf|glpat|aiza|xox[baprs]?|bearer|basic|token|secret|passwd|password|pwd|pass|apikey|api_key|key)[-_]?/i;
const VERSION_ALLOWLIST_RE =
  /^(?:v?[0-9]+(?:\.[0-9A-Za-z_-]+)*(?:[-+][0-9A-Za-z._-]+)?|b[0-9]{3,8}|[0-9a-f]{7,12})$/i;

const OS_PATH_ROOT_SEGMENTS = new Set([
  "users",
  "home",
  "tmp",
  "var",
  "opt",
  "etc",
  "mnt",
  "volumes",
  "root",
  "srv",
  "data",
  "models",
  "weights",
  "cache",
  "library",
  "applications",
  "private",
  "proc",
  "sys",
  "dev",
  "usr",
]);

function stripDangerousTokens(raw: string): string {
  return raw
    .replace(CONTROL_CHARS_RE, " ")
    .replace(URL_RE, "")
    .replace(USERINFO_RE, "")
    .replace(CREDENTIAL_PAIR_RE, "")
    .replace(SECRET_PREFIX_RE, "")
    .replace(USER_AT_HOST_RE, "")
    .replace(EMBEDDED_FS_PATH_RE, " ")
    .replace(IPV4_RE, "")
    .replace(LOCAL_HOST_RE, "")
    .replace(IPV6_RE, (m) => (m.includes("::") || (m.match(/:/g)?.length ?? 0) >= 3 ? "" : m))
    .replace(/\s+/g, " ")
    .trim();
}

function stripLeadingUnsafeChars(s: string): string {
  return s.replace(/^[\s=+\-@]+/, "").trim();
}

/**
 * Sanitizes a general comparison label (hardware, version, quantization, tpLayout),
 * stripping paths, URLs, IPs, hostnames, secrets, control chars, and formula triggers.
 */
export function sanitizeComparisonString(
  raw: unknown,
  maxLength = 96,
): string | null {
  if (typeof raw !== "string") return null;
  let cleaned = stripDangerousTokens(raw);
  // Strip any embedded query string or fragment
  const qIdx = cleaned.indexOf("?");
  if (qIdx >= 0) cleaned = cleaned.slice(0, qIdx).trim();
  const hIdx = cleaned.indexOf("#");
  if (hIdx >= 0) cleaned = cleaned.slice(0, hIdx).trim();
  // Strip filesystem path segments if string looks like an absolute/relative path
  if (
    cleaned.startsWith("/") ||
    cleaned.startsWith("~/") ||
    cleaned.startsWith("./") ||
    cleaned.startsWith("../") ||
    /^[A-Za-z]:\\/.test(cleaned) ||
    cleaned.includes("\\")
  ) {
    const parts = cleaned.split(/[\\/]+/).filter(Boolean);
    cleaned = parts.length > 0 ? parts[parts.length - 1] : "";
  }
  cleaned = stripLeadingUnsafeChars(cleaned);
  if (cleaned.length > maxLength) {
    cleaned = cleaned.slice(0, maxLength).trim();
  }
  return cleaned.length > 0 ? cleaned : null;
}

/**
 * Sanitizes a model identifier while preserving distinct safe `org/model` namespaces
 * (e.g. `Qwen/Qwen3-32B` vs `mlx-community/Qwen3-32B`), stripping filesystem paths,
 * URLs, credentials, IPs, query strings, control characters, and formula triggers.
 */
export function sanitizeComparisonModelId(raw: unknown): string | null {
  if (typeof raw !== "string") return null;
  const trimmedRaw = raw.trim();
  if (!trimmedRaw) return null;

  // Reject raw URLs / userinfo / secrets immediately when the whole value is an endpoint or credential
  if (/^(?:https?|wss?|ssh|ftp|file):\/\//i.test(trimmedRaw)) return null;
  if (/^[^\s/@:]+:[^\s/@]+@/.test(trimmedRaw)) return null;

  const looksLikeFsPath =
    trimmedRaw.startsWith("/") ||
    trimmedRaw.startsWith("~/") ||
    trimmedRaw.startsWith("./") ||
    trimmedRaw.startsWith("../") ||
    /^[A-Za-z]:\\/.test(trimmedRaw) ||
    trimmedRaw.includes("\\");

  if (looksLikeFsPath) {
    // Strip query/fragment before extracting basename so paths like `/Users/alice/models/a.gguf` keep only the safe filename
    const withoutQuery = trimmedRaw.split(/[?#]/)[0] ?? "";
    const parts = withoutQuery.split(/[\\/]+/).filter(Boolean);
    const basename = parts.length > 0 ? parts[parts.length - 1] : "";
    const cleanedBase = stripLeadingUnsafeChars(stripDangerousTokens(basename));
    return cleanedBase.length > 0 ? cleanedBase.slice(0, 128) : null;
  }

  let cleaned = stripDangerousTokens(trimmedRaw);
  const qIdx = cleaned.indexOf("?");
  if (qIdx >= 0) cleaned = cleaned.slice(0, qIdx).trim();
  const hIdx = cleaned.indexOf("#");
  if (hIdx >= 0) cleaned = cleaned.slice(0, hIdx).trim();
  if (!cleaned) return null;

  const match = SAFE_ORG_MODEL_RE.exec(cleaned);
  if (match) {
    const org = match[1];
    const name = match[2];
    if (!OS_PATH_ROOT_SEGMENTS.has(org.toLowerCase())) {
      const preserved = stripLeadingUnsafeChars(`${org}/${name}`);
      return preserved.length > 0 ? preserved.slice(0, 128) : null;
    }
  }

  // Fallback for multi-segment strings: extract final safe segment only
  if (cleaned.includes("/") || cleaned.includes("\\")) {
    const parts = cleaned.split(/[\\/]+/).filter(Boolean);
    cleaned = parts.length > 0 ? parts[parts.length - 1] : "";
  }
  cleaned = stripLeadingUnsafeChars(cleaned);
  if (cleaned.length > 128) {
    cleaned = cleaned.slice(0, 128).trim();
  }
  return cleaned.length > 0 ? cleaned : null;
}

/**
 * Strictly validates an engine version string against a conservative allowlist.
 * Rejects whitespace, parentheses, paths, URLs, IPs, userinfo, and credential-like tokens.
 */
export function sanitizeComparisonVersion(raw: unknown): string {
  if (typeof raw !== "string") return "unknown";
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > 48) return "unknown";
  if (VERSION_DISALLOWED_CHARS_RE.test(trimmed)) return "unknown";
  if (STRICT_IPV4_RE.test(trimmed)) return "unknown";
  if (VERSION_CREDENTIAL_PREFIX_RE.test(trimmed)) return "unknown";
  SECRET_PREFIX_RE.lastIndex = 0;
  if (SECRET_PREFIX_RE.test(trimmed)) return "unknown";
  if (!VERSION_ALLOWLIST_RE.test(trimmed)) return "unknown";
  return trimmed;
}

export function sanitizeComparisonHardwareLabel(raw: unknown): string {
  const cleaned = sanitizeComparisonString(raw, 80);
  return cleaned ?? "unknown";
}

export function sanitizeComparisonTpLayout(raw: unknown): string {
  if (typeof raw !== "string") return "standalone";
  const cleaned = raw.trim().toLowerCase();
  if (cleaned === "standalone") return "standalone";
  const match = /^tp([2-9]|[1-9]\d)$/.exec(cleaned);
  if (match) return `tp${match[1]}`;
  return "standalone";
}

export function sanitizeComparisonQuantization(raw: unknown): string {
  const cleaned = sanitizeComparisonString(raw, 32);
  if (!cleaned) return "unknown";
  if (/\s/.test(cleaned) || /[/@:\\]/.test(cleaned)) return "unknown";
  return cleaned;
}

/**
 * Sanitizes all string dimensions in a cohort descriptor (used on disk load/save, API responses, and exports).
 */
export function sanitizeCohortDimensions(
  d: ComparisonCohortDimensions,
): ComparisonCohortDimensions {
  return {
    ...d,
    model: sanitizeComparisonModelId(d.model) ?? "unknown",
    quantization: sanitizeComparisonQuantization(d.quantization),
    engine: isValidEngineBackend(d.engine) ? d.engine : "unknown",
    engineVersion: sanitizeComparisonVersion(d.engineVersion),
    hardware: sanitizeComparisonHardwareLabel(d.hardware),
    gpuCount:
      typeof d.gpuCount === "number" &&
      Number.isInteger(d.gpuCount) &&
      d.gpuCount > 0 &&
      d.gpuCount <= 256
        ? d.gpuCount
        : null,
    tpLayout: sanitizeComparisonTpLayout(d.tpLayout),
  };
}

/**
 * Sanitizes a persisted daily cohort accumulator and re-derives its canonical cohort key.
 */
export function sanitizeDailyCohortAccumulator(
  acc: ComparisonDailyCohortAccumulator,
): ComparisonDailyCohortAccumulator {
  const dimensions = sanitizeCohortDimensions(acc.dimensions);
  return {
    ...acc,
    cohortKey: buildComparisonCohortKey(dimensions),
    dimensions,
  };
}

// ---------------------------------------------------------------------------
// Dimension Extractors (Model, Quantization, Hardware/TP, Context, Concurrency, Cache)
// ---------------------------------------------------------------------------

export type UnambiguousModelResult =
  | { ok: true; model: string; rawModel: string }
  | { ok: false; reason: "colocated-models" | "ambiguous-multi-model" | "missing-model" };

/**
 * Resolves a single unambiguous active model for an engine observation.
 * Deduplicates & checks ambiguity on RAW trimmed strings BEFORE sanitization so
 * distinct raw paths like `/models/one/a.gguf` and `/models/two/a.gguf` cannot
 * collapse into one sanitized basename and bypass multi-model rejection.
 */
export function resolveUnambiguousModel(
  engine: Pick<EngineSnapshot, "model" | "models" | "currentlyActiveModels">,
): UnambiguousModelResult {
  const rawActiveSet = new Set<string>();
  if (Array.isArray(engine.currentlyActiveModels)) {
    for (const raw of engine.currentlyActiveModels) {
      if (typeof raw === "string" && raw.trim().length > 0) {
        rawActiveSet.add(raw.trim());
      }
    }
  }
  if (rawActiveSet.size > 1) {
    return { ok: false, reason: "colocated-models" };
  }
  if (rawActiveSet.size === 1) {
    const [rawSole] = rawActiveSet;
    const sanitized = sanitizeComparisonModelId(rawSole);
    if (!sanitized) return { ok: false, reason: "missing-model" };
    return { ok: true, model: sanitized, rawModel: rawSole };
  }

  // `currentlyActiveModels` is absent or empty: check RAW catalog strings BEFORE sanitization
  const rawCatalogSet = new Set<string>();
  if (Array.isArray(engine.models)) {
    for (const raw of engine.models) {
      if (typeof raw === "string" && raw.trim().length > 0) {
        rawCatalogSet.add(raw.trim());
      }
    }
  }
  if (rawCatalogSet.size > 1) {
    return { ok: false, reason: "ambiguous-multi-model" };
  }

  const rawPrimary = typeof engine.model === "string" ? engine.model.trim() : "";
  if (rawPrimary.length > 0) {
    const primary = sanitizeComparisonModelId(rawPrimary);
    if (primary) {
      return { ok: true, model: primary, rawModel: rawPrimary };
    }
  }
  if (rawCatalogSet.size === 1) {
    const [rawSole] = rawCatalogSet;
    const sole = sanitizeComparisonModelId(rawSole);
    if (sole) return { ok: true, model: sole, rawModel: rawSole };
  }
  return { ok: false, reason: "missing-model" };
}

const EXPLICIT_QUANT_TOKEN_RE =
  /(?:^|[-_./:\s])(UD-I?Q[1-8]_[0-9A-Z]+(?:_[A-Z0-9]+)?|I?Q[1-8]_[0-9A-Z]+(?:_[A-Z0-9]+)?|NVFP4|MXFP4|MXFP8|FP8(?:_E[45]M[23])?|FP4(?:_E2M1)?|BF16|FP16|FP32|INT8|INT4|W4A16|W8A8|W4A8|AWQ|GPTQ|EXL2|[23468]bit)(?=$|[-_./:\s])/i;

/**
 * Extracts evidenced weight quantization ONLY (explicit `extra.quantization` or strict
 * conservative model-ID token). Never infers from `kvCacheDtype`. Returns `"unknown"` otherwise.
 */
export function extractComparisonQuantization(
  engine: Pick<EngineSnapshot, "extra">,
  model: string,
): string {
  const extraQuant = engine.extra?.quantization;
  if (typeof extraQuant === "string" && extraQuant.trim().length > 0) {
    const safe = sanitizeComparisonString(extraQuant, 32);
    if (safe && safe.toLowerCase() !== "unknown") {
      return safe;
    }
  }
  const match = EXPLICIT_QUANT_TOKEN_RE.exec(model);
  if (match && match[1]) {
    const token = match[1];
    const safe = sanitizeComparisonString(token, 32);
    if (safe) {
      return /^\d+bit$/i.test(safe) ? safe.toLowerCase() : safe.toUpperCase();
    }
  }
  return "unknown";
}

export interface NormalizedHardwareResult {
  hardware: string;
  gpuCount: number | null;
  vendor: EnergyVendorTag;
  complete: boolean;
}

function getSingleNodeHardwareLabel(node: NodeSnapshot): string | null {
  const raw =
    node.gpu?.name?.trim() ||
    node.staticInfo?.gpuModel?.trim() ||
    node.staticInfo?.chipLabel?.trim() ||
    "";
  return sanitizeComparisonString(raw, 80);
}

function getSingleNodeGpuCount(node: NodeSnapshot): number | null {
  if (Array.isArray(node.gpu?.devices) && node.gpu.devices.length > 0) {
    return node.gpu.devices.length;
  }
  const hasHardware = Boolean(getSingleNodeHardwareLabel(node));
  return hasHardware ? 1 : null;
}

/**
 * Normalizes hardware across a single node or ALL verified TP member nodes.
 * If `expectedTpSize > 1` and members are missing/unknown, returns `"unknown"` with `gpuCount: null`.
 * If verified TP members have heterogeneous GPUs, returns `"mixed-tp-hardware"` instead of collapsing to the head GPU.
 */
export function normalizeComparisonHardware(
  memberNodes: NodeSnapshot[],
  expectedTpSize: number | null,
): NormalizedHardwareResult {
  const required =
    expectedTpSize != null && Number.isInteger(expectedTpSize) && expectedTpSize > 1
      ? expectedTpSize
      : 1;

  // Deduplicate members by node.id while preserving order
  const uniqueMembers: NodeSnapshot[] = [];
  const seen = new Set<string>();
  for (const node of memberNodes) {
    if (!node || !node.id || seen.has(node.id)) continue;
    seen.add(node.id);
    uniqueMembers.push(node);
  }

  const vendors = new Set<EnergyVendorTag>();
  for (const member of uniqueMembers) {
    vendors.add(detectNodeEnergyVendor(member));
  }
  const vendor: EnergyVendorTag =
    vendors.size === 0
      ? "other"
      : vendors.size === 1
        ? [...vendors][0]
        : "mixed";

  if (uniqueMembers.length < required) {
    return {
      hardware: "unknown",
      gpuCount: null,
      vendor,
      complete: false,
    };
  }

  const labels = new Set<string>();
  let totalGpus = 0;
  let allCountsKnown = true;

  for (const member of uniqueMembers) {
    const label = getSingleNodeHardwareLabel(member);
    if (!label) {
      return {
        hardware: "unknown",
        gpuCount: null,
        vendor,
        complete: false,
      };
    }
    labels.add(label);
    const count = getSingleNodeGpuCount(member);
    if (count == null || !Number.isInteger(count) || count <= 0) {
      allCountsKnown = false;
    } else {
      totalGpus += count;
    }
  }

  const gpuCount = allCountsKnown && totalGpus > 0 ? totalGpus : null;
  if (labels.size === 1) {
    return {
      hardware: [...labels][0],
      gpuCount,
      vendor,
      complete: true,
    };
  }
  return {
    hardware: "mixed-tp-hardware",
    gpuCount,
    vendor,
    complete: true,
  };
}

export function normalizeComparisonTpLayout(
  engine: Pick<EngineSnapshot, "role" | "tpSize">,
): string {
  if (
    engine.tpSize != null &&
    Number.isInteger(engine.tpSize) &&
    engine.tpSize > 1
  ) {
    return `tp${engine.tpSize}`;
  }
  return "standalone";
}

/**
 * Classifies strictly observed active-request context tokens into a bucket.
 * NEVER pass `contextLength` max limit or a prompt token delta here.
 */
export function classifyComparisonContextBucket(
  observedContextTokens: number | null | undefined,
): ComparisonContextBucket {
  if (
    typeof observedContextTokens !== "number" ||
    !Number.isFinite(observedContextTokens) ||
    observedContextTokens <= 0
  ) {
    return "unknown";
  }
  if (observedContextTokens < 2048) return "lt2k";
  if (observedContextTokens < 8192) return "2k-8k";
  if (observedContextTokens < 32768) return "8k-32k";
  return "32k+";
}

export interface ClassifiedConcurrency {
  concurrency: number | null;
  bucket: ComparisonConcurrencyBucket;
}

export function classifyComparisonConcurrency(
  engine: Pick<EngineSnapshot, "activeRequests" | "slots" | "backend" | "parallelSlots">,
): ClassifiedConcurrency {
  let raw: number | null = null;
  if (
    typeof engine.activeRequests === "number" &&
    Number.isFinite(engine.activeRequests) &&
    engine.activeRequests >= 1
  ) {
    raw = Math.round(engine.activeRequests);
  } else if (
    typeof engine.slots?.running === "number" &&
    Number.isFinite(engine.slots.running) &&
    engine.slots.running >= 1
  ) {
    raw = Math.round(engine.slots.running);
  } else {
    const dec =
      typeof engine.slots?.decoding === "number" &&
      Number.isFinite(engine.slots.decoding) &&
      engine.slots.decoding >= 0
        ? engine.slots.decoding
        : null;
    const pre =
      typeof engine.slots?.prefilling === "number" &&
      Number.isFinite(engine.slots.prefilling) &&
      engine.slots.prefilling >= 0
        ? engine.slots.prefilling
        : null;
    if (dec != null && pre != null && dec + pre >= 1) {
      raw = Math.round(dec + pre);
    }
  }

  if (raw == null || raw < 1) {
    return { concurrency: null, bucket: "unknown" };
  }
  if (raw === 1) return { concurrency: 1, bucket: "1" };
  if (raw <= 4) return { concurrency: raw, bucket: "2-4" };
  if (raw <= 8) return { concurrency: raw, bucket: "5-8" };
  return { concurrency: raw, bucket: "9+" };
}

export interface ClassifiedCache {
  cacheState: ComparisonCacheState;
  cacheEvidence: ComparisonCacheEvidence;
}

function hitPctToCacheState(pct: number): ComparisonCacheState {
  if (pct < 10) return "cold";
  if (pct < 70) return "mixed";
  return "warm";
}

/**
 * Classifies cache state while strictly separating live per-interval observed cache ratio
 * (`"observed-interval"`) from cumulative/window engine prefix-cache percentages (`"engine-window"`).
 */
export function classifyComparisonCache(input: {
  dPromptTokens: number | null;
  dCachedTokens: number | null;
  promptIncludesCached?: boolean;
  prefixCacheHitPct: number | null;
}): ClassifiedCache {
  const { dPromptTokens, dCachedTokens, promptIncludesCached, prefixCacheHitPct } = input;
  if (
    typeof dPromptTokens === "number" &&
    Number.isFinite(dPromptTokens) &&
    dPromptTokens > 0 &&
    typeof dCachedTokens === "number" &&
    Number.isFinite(dCachedTokens) &&
    dCachedTokens >= 0 &&
    typeof promptIncludesCached === "boolean"
  ) {
    const totalPrompt = promptIncludesCached
      ? dPromptTokens
      : dPromptTokens + dCachedTokens;
    if (totalPrompt > 0) {
      const hitPct = Math.min(100, Math.max(0, (dCachedTokens / totalPrompt) * 100));
      return {
        cacheState: hitPctToCacheState(hitPct),
        cacheEvidence: "observed-interval",
      };
    }
  }

  if (
    typeof prefixCacheHitPct === "number" &&
    Number.isFinite(prefixCacheHitPct) &&
    prefixCacheHitPct >= 0 &&
    prefixCacheHitPct <= 100
  ) {
    return {
      cacheState: hitPctToCacheState(prefixCacheHitPct),
      cacheEvidence: "engine-window",
    };
  }

  return {
    cacheState: "unknown",
    cacheEvidence: "unknown",
  };
}

/**
 * Builds a deterministic, collision-free cohort key from normalized cohort dimensions.
 */
export function buildComparisonCohortKey(
  d: ComparisonCohortDimensions,
): string {
  const parts = [
    "v1",
    d.model,
    d.quantization,
    d.engine,
    d.engineVersion,
    d.hardware,
    d.gpuCount == null ? "unknown" : String(d.gpuCount),
    d.vendor,
    d.tpLayout,
    d.cacheState,
    d.cacheEvidence,
    d.contextBucket,
    d.concurrencyBucket,
    d.measurementKind,
  ];
  return parts.map((p) => encodeURIComponent(p)).join("|");
}

// ---------------------------------------------------------------------------
// Active-Only, Phase-Separated & Anti-Replay Observation Evaluation
// ---------------------------------------------------------------------------

export interface ComparisonPreviousObservationState {
  sampleSeq: number | null;
  observedAt: number;
  promptTokensTotal: number | null;
  cachedTokensTotal: number | null;
  outputTokensTotal: number | null;
  tokenCounterSource: string | null;
  tokenCounterEpochId: string | null;
  outputCounterSource: string | null;
  promptCounterSource: string | null;
  cachedCounterSource: string | null;
  backend: EngineBackend;
  role: EngineRole;
  rawModelSignature: string | null;
  normalizedModel: string | null;
  engineVersion: string;
  uptimeSec: number | null;
  containerName: string | null;
  pid: number | null;
  endpointSignature: string | null;
  lastTtftMedianSec: number | null;
  lastTtftP95Sec: number | null;
  lastPerfEventKey: string | null;
  /** True ONLY when the previous observation was actively serving inference (never credit preceding idle time). */
  wasActive: boolean;
  baselineEstablished: boolean;
}

export interface ComparisonObservationReject {
  accepted: false;
  reason:
    | "node-not-online"
    | "engine-not-online"
    | "auth-required"
    | "non-primary-role"
    | "unsupported-backend"
    | "duplicate-sample"
    | "colocated-models"
    | "ambiguous-multi-model"
    | "missing-model"
    | "idle-or-stale"
    | "no-active-metrics";
  nextState: ComparisonPreviousObservationState | null;
}

export interface ComparisonAcceptedObservation {
  accepted: true;
  cohortKey: string;
  dimensions: ComparisonCohortDimensions;
  observedAt: number;
  intervalMs: number;
  tpComplete: boolean;
  concurrency: number | null;
  aggregateDecodeTps: number | null;
  aggregatePrefillTps: number | null;
  directSingleRequestDecodeTps: number | null;
  directSingleRequestPrefillTps: number | null;
  estimatedPerRequestDecodeTps: number | null;
  estimatedPerRequestPrefillTps: number | null;
  ttftMedianSec: number | null;
  ttftP95Sec: number | null;
  nextState: ComparisonPreviousObservationState;
}

export type ComparisonObservationEvaluation =
  | ComparisonAcceptedObservation
  | ComparisonObservationReject;

function getLatestPerfEventKey(engine: EngineSnapshot): string | null {
  const events = engine.perfHistoryEvents;
  if (!Array.isArray(events) || events.length === 0) return null;
  const last = events[events.length - 1];
  if (!last || !Number.isFinite(last.unixMs)) return null;
  return `${last.eventId ?? ""}:${last.unixMs}:${last.promptTokens}:${last.outputTokens}`;
}

function finiteOrNull(val: unknown): number | null {
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

function nonNegativeFiniteOrNull(val: unknown): number | null {
  return typeof val === "number" && Number.isFinite(val) && val >= 0 ? val : null;
}

function positiveBoundedOrNull(val: unknown, maxVal: number): number | null {
  return typeof val === "number" &&
    Number.isFinite(val) &&
    val > 0 &&
    val <= maxVal
    ? val
    : null;
}

function nonEmptyStringOrNull(val: unknown): string | null {
  return typeof val === "string" && val.trim().length > 0 ? val.trim() : null;
}

function extractCounterLineageMetadata(engine: EngineSnapshot) {
  const extra = engine.extra;
  const extraSources =
    extra && typeof extra.tokenCounterSources === "object" && extra.tokenCounterSources !== null
      ? (extra.tokenCounterSources as Record<string, unknown>)
      : null;

  const topSource = nonEmptyStringOrNull(engine.tokenCounterSource);
  const epochId =
    nonEmptyStringOrNull(engine.tokenCounterEpochId) ??
    nonEmptyStringOrNull(extra?.tokenCounterEpoch) ??
    nonEmptyStringOrNull(extra?.counterEpoch);

  const outputCounterSource =
    nonEmptyStringOrNull(engine.tokenCounterSources?.output) ??
    nonEmptyStringOrNull(extraSources?.output) ??
    nonEmptyStringOrNull(extra?.outputCounterSource) ??
    topSource;
  const promptCounterSource =
    nonEmptyStringOrNull(engine.tokenCounterSources?.prompt) ??
    nonEmptyStringOrNull(extraSources?.prompt) ??
    nonEmptyStringOrNull(extra?.promptCounterSource) ??
    topSource;
  const cachedCounterSource =
    nonEmptyStringOrNull(engine.tokenCounterSources?.cached) ??
    nonEmptyStringOrNull(extraSources?.cached) ??
    nonEmptyStringOrNull(extra?.cachedCounterSource) ??
    topSource;

  const pidRaw = extra?.pid;
  const pid =
    typeof pidRaw === "number" && Number.isInteger(pidRaw) && pidRaw > 0
      ? pidRaw
      : null;

  return {
    tokenCounterSource: topSource,
    tokenCounterEpochId: epochId,
    outputCounterSource,
    promptCounterSource,
    cachedCounterSource,
    uptimeSec: nonNegativeFiniteOrNull(engine.uptimeSec),
    containerName: nonEmptyStringOrNull(engine.containerName),
    pid,
    endpointSignature: `${engine.port ?? ""}|${engine.endpoint ?? ""}|${engine.via}`,
  };
}

function buildNextObservationState(input: {
  engine: EngineSnapshot;
  observedAt: number;
  sampleSeq: number | null;
  rawModel: string | null;
  normalizedModel: string | null;
  engineVersion: string;
  wasActive: boolean;
}): ComparisonPreviousObservationState {
  const { engine, observedAt, sampleSeq, rawModel, normalizedModel, engineVersion, wasActive } =
    input;
  const meta = extractCounterLineageMetadata(engine);
  return {
    sampleSeq,
    observedAt,
    promptTokensTotal: nonNegativeFiniteOrNull(engine.promptTokensTotal),
    cachedTokensTotal: nonNegativeFiniteOrNull(engine.cachedTokensTotal),
    outputTokensTotal: nonNegativeFiniteOrNull(engine.outputTokensTotal),
    tokenCounterSource: meta.tokenCounterSource,
    tokenCounterEpochId: meta.tokenCounterEpochId,
    outputCounterSource: meta.outputCounterSource,
    promptCounterSource: meta.promptCounterSource,
    cachedCounterSource: meta.cachedCounterSource,
    backend: engine.backend,
    role: engine.role,
    rawModelSignature: rawModel,
    normalizedModel,
    engineVersion,
    uptimeSec: meta.uptimeSec,
    containerName: meta.containerName,
    pid: meta.pid,
    endpointSignature: meta.endpointSignature,
    lastTtftMedianSec: positiveBoundedOrNull(
      engine.ttftMedianSec,
      COMPARISON_MAX_PLAUSIBLE_TTFT_SEC,
    ),
    lastTtftP95Sec: positiveBoundedOrNull(
      engine.ttftP95Sec,
      COMPARISON_MAX_PLAUSIBLE_TTFT_SEC,
    ),
    lastPerfEventKey: getLatestPerfEventKey(engine),
    wasActive,
    baselineEstablished: true,
  };
}

/**
 * Pure active-only, phase-separated, anti-replay observation gate.
 * Evaluates a single engine observation on a fresh node snapshot and decides
 * whether genuine active inference metrics can be ingested into a cohort.
 */
export function evaluateComparisonObservation(input: {
  node: NodeSnapshot;
  engine: EngineSnapshot;
  tpMemberNodes?: NodeSnapshot[];
  prev: ComparisonPreviousObservationState | null;
  observedAt: number;
  sampleSeq?: number | null;
  maxIntervalMs?: number;
}): ComparisonObservationEvaluation {
  const { node, engine, prev, observedAt } = input;
  const sampleSeq = input.sampleSeq ?? null;
  const maxIntervalMs = input.maxIntervalMs ?? 60_000;

  if (!Number.isFinite(observedAt) || observedAt <= 0) {
    return { accepted: false, reason: "node-not-online", nextState: null };
  }
  if (node.status !== "online" || node.stale === true || node.initializing === true) {
    return { accepted: false, reason: "node-not-online", nextState: null };
  }
  if (engine.status !== "online") {
    return { accepted: false, reason: "engine-not-online", nextState: null };
  }
  if (engine.extra?.authRequired === true) {
    return { accepted: false, reason: "auth-required", nextState: null };
  }
  if (engine.role === "follower" || engine.role === "sidecar") {
    return { accepted: false, reason: "non-primary-role", nextState: null };
  }
  if (NEVER_RATE_BACKENDS.has(engine.backend)) {
    return { accepted: false, reason: "unsupported-backend", nextState: null };
  }

  // Strict monotonic observation dedupe
  if (prev) {
    if (sampleSeq != null && prev.sampleSeq != null && sampleSeq <= prev.sampleSeq) {
      return { accepted: false, reason: "duplicate-sample", nextState: prev };
    }
    if (observedAt <= prev.observedAt) {
      return { accepted: false, reason: "duplicate-sample", nextState: prev };
    }
  }

  const modelRes = resolveUnambiguousModel(engine);
  if (!modelRes.ok) {
    // Multi-model or missing model breaks counter lineage cleanly
    return { accepted: false, reason: modelRes.reason, nextState: null };
  }

  const engineVersion = sanitizeComparisonVersion(engine.version);
  const meta = extractCounterLineageMetadata(engine);

  // Full counter-lineage continuity check across ALL dimensions & time gap
  const dt = prev != null ? observedAt - prev.observedAt : 0;
  const uptimeDropped =
    prev != null &&
    meta.uptimeSec != null &&
    prev.uptimeSec != null &&
    meta.uptimeSec < prev.uptimeSec;

  const baseLineageContinuous =
    prev != null &&
    prev.baselineEstablished &&
    dt > 0 &&
    dt <= maxIntervalMs &&
    engine.backend === prev.backend &&
    engine.role === prev.role &&
    engineVersion === prev.engineVersion &&
    modelRes.rawModel === prev.rawModelSignature &&
    modelRes.model === prev.normalizedModel &&
    meta.tokenCounterSource === prev.tokenCounterSource &&
    meta.tokenCounterEpochId === prev.tokenCounterEpochId &&
    meta.containerName === prev.containerName &&
    meta.pid === prev.pid &&
    meta.endpointSignature === prev.endpointSignature &&
    !uptimeDropped;

  const curOut = nonNegativeFiniteOrNull(engine.outputTokensTotal);
  const curPrompt = nonNegativeFiniteOrNull(engine.promptTokensTotal);
  const curCached = nonNegativeFiniteOrNull(engine.cachedTokensTotal);

  const dOutput =
    baseLineageContinuous &&
    meta.outputCounterSource === prev.outputCounterSource &&
    curOut != null &&
    prev.outputTokensTotal != null &&
    curOut >= prev.outputTokensTotal
      ? curOut - prev.outputTokensTotal
      : null;
  const dPrompt =
    baseLineageContinuous &&
    meta.promptCounterSource === prev.promptCounterSource &&
    curPrompt != null &&
    prev.promptTokensTotal != null &&
    curPrompt >= prev.promptTokensTotal
      ? curPrompt - prev.promptTokensTotal
      : null;
  const dCached =
    baseLineageContinuous &&
    meta.cachedCounterSource === prev.cachedCounterSource &&
    curCached != null &&
    prev.cachedTokensTotal != null &&
    curCached >= prev.cachedTokensTotal
      ? curCached - prev.cachedTokensTotal
      : null;

  const curPerfKey = getLatestPerfEventKey(engine);
  const hasNewPerfEvent =
    baseLineageContinuous &&
    curPerfKey != null &&
    curPerfKey !== prev.lastPerfEventKey;

  const hasOutputAdvance = (dOutput != null && dOutput > 0) || hasNewPerfEvent;
  const hasPromptAdvance = (dPrompt != null && dPrompt > 0) || hasNewPerfEvent;
  const hasAnyCounterAdvance = hasOutputAdvance || hasPromptAdvance;

  // Concurrency & slot activity
  let conc = classifyComparisonConcurrency(engine);
  const decodingSlots = finiteOrNull(engine.slots?.decoding);
  const prefillingSlots = finiteOrNull(engine.slots?.prefilling);
  const phaseStr =
    typeof engine.extra?.phase === "string"
      ? engine.extra.phase.trim().toLowerCase()
      : null;

  // Single-slot live-only engines (e.g. anemll-forge) may omit activeRequests while decoding/prefilling
  if (
    conc.concurrency == null &&
    engine.backend === "anemll-forge" &&
    engine.parallelSlots === 1 &&
    ((decodingSlots != null && decodingSlots > 0) ||
      (prefillingSlots != null && prefillingSlots > 0) ||
      hasAnyCounterAdvance)
  ) {
    conc = { concurrency: 1, bucket: "1" };
  }

  const isExplicitlyActive = conc.concurrency != null && conc.concurrency >= 1;
  const hasSlotActivity =
    (decodingSlots != null && decodingSlots > 0) ||
    (prefillingSlots != null && prefillingSlots > 0);
  const isAnyActive = isExplicitlyActive || hasSlotActivity || hasAnyCounterAdvance;

  if (!isAnyActive) {
    const idleState = buildNextObservationState({
      engine,
      observedAt,
      sampleSeq,
      rawModel: modelRes.rawModel,
      normalizedModel: modelRes.model,
      engineVersion,
      wasActive: false,
    });
    return { accepted: false, reason: "idle-or-stale", nextState: idleState };
  }

  // Measurement kind: EMA vs instantaneous
  const extraRateSource =
    typeof engine.extra?.rateSource === "string"
      ? engine.extra.rateSource.toLowerCase()
      : typeof engine.extra?.tpsSource === "string"
        ? engine.extra.tpsSource.toLowerCase()
        : null;
  const measurementKind: ComparisonMeasurementKind =
    EMA_BACKENDS.has(engine.backend) || extraRateSource === "ema"
      ? "ema"
      : "instantaneous";

  // Plausibility caps scaled strictly by verified TP size (clamped)
  const tpMultiplier =
    engine.tpSize != null && Number.isInteger(engine.tpSize) && engine.tpSize > 1
      ? Math.min(COMPARISON_MAX_TP_MULTIPLIER, engine.tpSize)
      : 1;
  const maxPlausibleDecodeTps = MAX_PLAUSIBLE_DECODE_TPS * tpMultiplier;
  const maxPlausiblePrefillTps = MAX_PLAUSIBLE_PREFILL_TPS * tpMultiplier;

  // Phase-separated decode acceptance with backend-specific anti-replay
  const rawDecode = positiveBoundedOrNull(engine.decodeTps, maxPlausibleDecodeTps);
  const decodeContradictedByPhase =
    phaseStr === "prefill" ||
    phaseStr === "idle" ||
    (prefillingSlots != null &&
      prefillingSlots > 0 &&
      decodingSlots === 0 &&
      !hasOutputAdvance);

  let acceptedDecode: number | null = null;
  if (rawDecode != null && !decodeContradictedByPhase) {
    if (engine.backend === "nativ") {
      // Nativ exposes sticky last-turn rates; require continuous lineage + genuine output advancement
      if (baseLineageContinuous && hasOutputAdvance) {
        acceptedDecode = rawDecode;
      }
    } else if (engine.backend === "omlx") {
      // oMLX can burst on completion (activeRequests=0) or replay cumulative avg_generation_tps
      if (isExplicitlyActive && baseLineageContinuous && hasOutputAdvance) {
        acceptedDecode = rawDecode;
      }
    } else if (engine.backend === "lucebox") {
      // LuceBox thermal EMA requires active request, non-contradicting phase, continuous lineage,
      // and counter/event advancement whenever counters/events are available (SSH mode).
      const hasCounterOrPerfTrack =
        curOut != null || curPerfKey != null || prev?.outputTokensTotal != null;
      const phaseMatches =
        phaseStr == null || phaseStr.includes("decode") || phaseStr === "active";
      if (
        isExplicitlyActive &&
        phaseMatches &&
        baseLineageContinuous &&
        (!hasCounterOrPerfTrack || hasOutputAdvance)
      ) {
        acceptedDecode = rawDecode;
      }
    } else if (engine.backend === "hyperflare" || engine.backend === "llama.cpp") {
      // Guard against generated_tokens_last_minute/60 and predicted_tokens_seconds lifetime average fallbacks
      if (curOut != null) {
        if ((isExplicitlyActive || hasSlotActivity) && baseLineageContinuous && hasOutputAdvance) {
          acceptedDecode = rawDecode;
        }
      } else if (isExplicitlyActive || (decodingSlots != null && decodingSlots > 0)) {
        acceptedDecode = rawDecode;
      }
    } else if (engine.backend === "anemll-forge") {
      if (isExplicitlyActive || (decodingSlots != null && decodingSlots > 0) || hasOutputAdvance) {
        acceptedDecode = rawDecode;
      }
    } else {
      if (isExplicitlyActive || (decodingSlots != null && decodingSlots > 0) || hasOutputAdvance) {
        acceptedDecode = rawDecode;
      }
    }
  }

  // Phase-separated prefill acceptance with backend-specific anti-replay
  const rawPrefill = positiveBoundedOrNull(engine.prefillTps, maxPlausiblePrefillTps);
  const prefillContradictedByPhase =
    phaseStr === "decode" ||
    phaseStr === "idle" ||
    (decodingSlots != null &&
      decodingSlots > 0 &&
      prefillingSlots === 0 &&
      !hasPromptAdvance);

  let acceptedPrefill: number | null = null;
  if (rawPrefill != null && !prefillContradictedByPhase) {
    if (engine.backend === "nativ") {
      if (baseLineageContinuous && hasPromptAdvance) {
        acceptedPrefill = rawPrefill;
      }
    } else if (engine.backend === "omlx") {
      if (isExplicitlyActive && baseLineageContinuous && hasPromptAdvance) {
        acceptedPrefill = rawPrefill;
      }
    } else if (engine.backend === "lucebox") {
      const hasCounterOrPerfTrack =
        curPrompt != null || curPerfKey != null || prev?.promptTokensTotal != null;
      const phaseMatches =
        phaseStr == null || phaseStr.includes("prefill") || phaseStr === "active";
      if (
        isExplicitlyActive &&
        phaseMatches &&
        baseLineageContinuous &&
        (!hasCounterOrPerfTrack || hasPromptAdvance)
      ) {
        acceptedPrefill = rawPrefill;
      }
    } else if (engine.backend === "hyperflare" || engine.backend === "llama.cpp") {
      if (curPrompt != null) {
        if ((isExplicitlyActive || hasSlotActivity) && baseLineageContinuous && hasPromptAdvance) {
          acceptedPrefill = rawPrefill;
        }
      } else if (isExplicitlyActive || (prefillingSlots != null && prefillingSlots > 0)) {
        acceptedPrefill = rawPrefill;
      }
    } else if (engine.backend === "anemll-forge") {
      if (isExplicitlyActive || (prefillingSlots != null && prefillingSlots > 0) || hasPromptAdvance) {
        acceptedPrefill = rawPrefill;
      }
    } else {
      if (isExplicitlyActive || (prefillingSlots != null && prefillingSlots > 0) || hasPromptAdvance) {
        acceptedPrefill = rawPrefill;
      }
    }
  }

  // Reported-window TTFT gating: bounded in (0, 3600], require continuous lineage & fresh progression
  const rawTtftMed = positiveBoundedOrNull(
    engine.ttftMedianSec,
    COMPARISON_MAX_PLAUSIBLE_TTFT_SEC,
  );
  const rawTtftP95 = positiveBoundedOrNull(
    engine.ttftP95Sec,
    COMPARISON_MAX_PLAUSIBLE_TTFT_SEC,
  );
  const hasAnyTokenCounters = curOut != null || curPrompt != null;
  const ttftMedChanged =
    prev != null && rawTtftMed != null && rawTtftMed !== prev.lastTtftMedianSec;
  const ttftP95Changed =
    prev != null && rawTtftP95 != null && rawTtftP95 !== prev.lastTtftP95Sec;

  const ttftFreshEvidence =
    engine.backend === "nativ"
      ? Boolean(baseLineageContinuous && hasAnyCounterAdvance)
      : hasAnyTokenCounters
        ? Boolean(baseLineageContinuous && hasAnyCounterAdvance)
        : Boolean(baseLineageContinuous && isExplicitlyActive && (ttftMedChanged || ttftP95Changed));

  const acceptedTtftMedian = ttftFreshEvidence ? rawTtftMed : null;
  const acceptedTtftP95 = ttftFreshEvidence ? rawTtftP95 : null;

  if (
    acceptedDecode == null &&
    acceptedPrefill == null &&
    acceptedTtftMedian == null &&
    acceptedTtftP95 == null
  ) {
    const idleOrUnverifiedState = buildNextObservationState({
      engine,
      observedAt,
      sampleSeq,
      rawModel: modelRes.rawModel,
      normalizedModel: modelRes.model,
      engineVersion,
      wasActive: false,
    });
    return {
      accepted: false,
      reason: "no-active-metrics",
      nextState: idleOrUnverifiedState,
    };
  }

  // Three distinct throughput channels (NEVER mix direct single-req with estimated agg/conc)
  const aggregateDecodeTps = acceptedDecode;
  const directSingleRequestDecodeTps =
    acceptedDecode != null && conc.concurrency === 1 ? acceptedDecode : null;
  const estimatedPerRequestDecodeTps =
    acceptedDecode != null && conc.concurrency != null && conc.concurrency > 1
      ? acceptedDecode / conc.concurrency
      : null;

  const aggregatePrefillTps = acceptedPrefill;
  const directSingleRequestPrefillTps =
    acceptedPrefill != null && conc.concurrency === 1 ? acceptedPrefill : null;
  const estimatedPerRequestPrefillTps =
    acceptedPrefill != null && conc.concurrency != null && conc.concurrency > 1
      ? acceptedPrefill / conc.concurrency
      : null;

  const tpLayout = normalizeComparisonTpLayout(engine);
  const members =
    Array.isArray(input.tpMemberNodes) && input.tpMemberNodes.length > 0
      ? input.tpMemberNodes
      : [node];
  const hw = normalizeComparisonHardware(members, engine.tpSize);
  const cache = classifyComparisonCache({
    dPromptTokens: dPrompt,
    dCachedTokens: dCached,
    promptIncludesCached: engine.promptIncludesCached,
    prefixCacheHitPct: finiteOrNull(engine.prefixCacheHitPct),
  });
  const contextBucket = classifyComparisonContextBucket(
    engine.observedContextTokens,
  );

  const dimensions: ComparisonCohortDimensions = {
    model: modelRes.model,
    quantization: extractComparisonQuantization(engine, modelRes.model),
    engine: engine.backend,
    engineVersion,
    hardware: hw.hardware,
    gpuCount: hw.gpuCount,
    vendor: hw.vendor,
    tpLayout,
    cacheState: cache.cacheState,
    cacheEvidence: cache.cacheEvidence,
    contextBucket,
    concurrencyBucket: conc.bucket,
    measurementKind,
  };

  const cohortKey = buildComparisonCohortKey(dimensions);
  // NEVER credit preceding idle duration (`prev.wasActive === false`) or discontinuity gaps
  const intervalMs =
    baseLineageContinuous && prev.wasActive && dt > 0 && dt <= maxIntervalMs
      ? dt
      : 0;

  const activeState = buildNextObservationState({
    engine,
    observedAt,
    sampleSeq,
    rawModel: modelRes.rawModel,
    normalizedModel: modelRes.model,
    engineVersion,
    wasActive: true,
  });

  return {
    accepted: true,
    cohortKey,
    dimensions,
    observedAt,
    intervalMs,
    tpComplete: hw.complete,
    concurrency: conc.concurrency,
    aggregateDecodeTps,
    aggregatePrefillTps,
    directSingleRequestDecodeTps,
    directSingleRequestPrefillTps,
    estimatedPerRequestDecodeTps,
    estimatedPerRequestPrefillTps,
    ttftMedianSec: acceptedTtftMedian,
    ttftP95Sec: acceptedTtftP95,
    nextState: activeState,
  };
}

// ---------------------------------------------------------------------------
// Daily Accumulators, Weighted Cross-Day Rollup & Finalization
// ---------------------------------------------------------------------------

export function createEmptyTtftAccumulator(): ComparisonTtftAccumulator {
  return {
    medianSumSec: 0,
    medianMinSec: null,
    medianMaxSec: null,
    medianSamples: 0,
    p95MinSec: null,
    p95MaxSec: null,
    p95LatestSec: null,
    p95LatestAt: null,
    p95Samples: 0,
  };
}

export function createDailyCohortAccumulator(
  cohortKey: string,
  dimensions: ComparisonCohortDimensions,
  observedAt: number,
): ComparisonDailyCohortAccumulator {
  return {
    cohortKey,
    dimensions,
    observationCount: 0,
    activeDurationMs: 0,
    firstObservedAt: observedAt,
    lastObservedAt: observedAt,
    aggregateDecodeTps: null,
    aggregatePrefillTps: null,
    directSingleRequestDecodeTps: null,
    directSingleRequestPrefillTps: null,
    estimatedPerRequestDecodeTps: null,
    estimatedPerRequestPrefillTps: null,
    ttft: createEmptyTtftAccumulator(),
    wallAcEnergy: null,
    componentSensorEnergy: null,
    energyUnavailableReasons: [],
  };
}

function addRateSample(
  acc: ComparisonRateAccumulator | null,
  val: number | null,
): ComparisonRateAccumulator | null {
  if (val == null || !Number.isFinite(val) || val <= 0) return acc;
  if (!acc) {
    return { sum: val, min: val, max: val, samples: 1 };
  }
  acc.sum += val;
  if (val < acc.min) acc.min = val;
  if (val > acc.max) acc.max = val;
  acc.samples += 1;
  return acc;
}

function mergeRateAccumulators(
  a: ComparisonRateAccumulator | null,
  b: ComparisonRateAccumulator | null,
): ComparisonRateAccumulator | null {
  if (!a) return b ? { ...b } : null;
  if (!b) return { ...a };
  return {
    sum: a.sum + b.sum,
    min: Math.min(a.min, b.min),
    max: Math.max(a.max, b.max),
    samples: a.samples + b.samples,
  };
}

function mergeBasisEnergyAccumulators(
  a: ComparisonBasisEnergyAccumulator | null,
  b: ComparisonBasisEnergyAccumulator | null,
): ComparisonBasisEnergyAccumulator | null {
  if (!a) return b ? { ...b } : null;
  if (!b) return { ...a };
  return {
    alignedEnergyKwh: a.alignedEnergyKwh + b.alignedEnergyKwh,
    alignedOutputTokens: a.alignedOutputTokens + b.alignedOutputTokens,
    alignedDurationMs: a.alignedDurationMs + b.alignedDurationMs,
    samples: a.samples + b.samples,
  };
}

export function recordObservationIntoAccumulator(
  acc: ComparisonDailyCohortAccumulator,
  obs: ComparisonAcceptedObservation,
): void {
  acc.observationCount += 1;
  acc.activeDurationMs += Math.max(0, obs.intervalMs);
  if (obs.observedAt < acc.firstObservedAt) acc.firstObservedAt = obs.observedAt;
  if (obs.observedAt > acc.lastObservedAt) acc.lastObservedAt = obs.observedAt;

  acc.aggregateDecodeTps = addRateSample(acc.aggregateDecodeTps, obs.aggregateDecodeTps);
  acc.aggregatePrefillTps = addRateSample(acc.aggregatePrefillTps, obs.aggregatePrefillTps);
  acc.directSingleRequestDecodeTps = addRateSample(
    acc.directSingleRequestDecodeTps,
    obs.directSingleRequestDecodeTps,
  );
  acc.directSingleRequestPrefillTps = addRateSample(
    acc.directSingleRequestPrefillTps,
    obs.directSingleRequestPrefillTps,
  );
  acc.estimatedPerRequestDecodeTps = addRateSample(
    acc.estimatedPerRequestDecodeTps,
    obs.estimatedPerRequestDecodeTps,
  );
  acc.estimatedPerRequestPrefillTps = addRateSample(
    acc.estimatedPerRequestPrefillTps,
    obs.estimatedPerRequestPrefillTps,
  );

  if (obs.ttftMedianSec != null && Number.isFinite(obs.ttftMedianSec) && obs.ttftMedianSec > 0) {
    acc.ttft.medianSumSec += obs.ttftMedianSec;
    acc.ttft.medianMinSec =
      acc.ttft.medianMinSec == null
        ? obs.ttftMedianSec
        : Math.min(acc.ttft.medianMinSec, obs.ttftMedianSec);
    acc.ttft.medianMaxSec =
      acc.ttft.medianMaxSec == null
        ? obs.ttftMedianSec
        : Math.max(acc.ttft.medianMaxSec, obs.ttftMedianSec);
    acc.ttft.medianSamples += 1;
  }

  if (obs.ttftP95Sec != null && Number.isFinite(obs.ttftP95Sec) && obs.ttftP95Sec > 0) {
    acc.ttft.p95MinSec =
      acc.ttft.p95MinSec == null
        ? obs.ttftP95Sec
        : Math.min(acc.ttft.p95MinSec, obs.ttftP95Sec);
    acc.ttft.p95MaxSec =
      acc.ttft.p95MaxSec == null
        ? obs.ttftP95Sec
        : Math.max(acc.ttft.p95MaxSec, obs.ttftP95Sec);
    if (acc.ttft.p95LatestAt == null || obs.observedAt >= acc.ttft.p95LatestAt) {
      acc.ttft.p95LatestSec = obs.ttftP95Sec;
      acc.ttft.p95LatestAt = obs.observedAt;
    }
    acc.ttft.p95Samples += 1;
  }
}

/**
 * Records a verified unambiguous aligned energy interval into the matching basis accumulator.
 * Wall-AC and component-sensor energy are accumulated strictly separately and NEVER blended.
 */
export function recordEnergyIntoAccumulator(
  acc: ComparisonDailyCohortAccumulator,
  interval: Pick<
    AlignedInferenceEnergyInterval,
    "startMs" | "endMs" | "energyKwh" | "outputTokens" | "powerBasis"
  >,
): void {
  if (
    !Number.isFinite(interval.energyKwh) ||
    interval.energyKwh < 0 ||
    !Number.isFinite(interval.outputTokens) ||
    interval.outputTokens <= 0 ||
    !Number.isFinite(interval.startMs) ||
    !Number.isFinite(interval.endMs) ||
    interval.endMs <= interval.startMs
  ) {
    return;
  }
  const durationMs = interval.endMs - interval.startMs;
  const targetKey =
    interval.powerBasis === "wall-ac" ? "wallAcEnergy" : "componentSensorEnergy";
  const existing = acc[targetKey];
  if (!existing) {
    acc[targetKey] = {
      alignedEnergyKwh: interval.energyKwh,
      alignedOutputTokens: interval.outputTokens,
      alignedDurationMs: durationMs,
      samples: 1,
    };
  } else {
    existing.alignedEnergyKwh += interval.energyKwh;
    existing.alignedOutputTokens += interval.outputTokens;
    existing.alignedDurationMs += durationMs;
    existing.samples += 1;
  }
}

export function addEnergyUnavailableReason(
  acc: ComparisonDailyCohortAccumulator,
  reason: ComparisonEnergyUnavailableReason,
): void {
  if (!acc.energyUnavailableReasons.includes(reason)) {
    acc.energyUnavailableReasons.push(reason);
  }
}

/**
 * Merges daily cohort accumulators across multiple UTC days with exact sample-count weighting
 * (`totalSum / totalSamples`, never mean of daily means).
 */
export function mergeDailyCohortAccumulators(
  accumulators: ComparisonDailyCohortAccumulator[],
): ComparisonDailyCohortAccumulator | null {
  if (accumulators.length === 0) return null;
  const first = accumulators[0];
  const merged: ComparisonDailyCohortAccumulator = {
    cohortKey: first.cohortKey,
    dimensions: { ...first.dimensions },
    observationCount: 0,
    activeDurationMs: 0,
    firstObservedAt: first.firstObservedAt,
    lastObservedAt: first.lastObservedAt,
    aggregateDecodeTps: null,
    aggregatePrefillTps: null,
    directSingleRequestDecodeTps: null,
    directSingleRequestPrefillTps: null,
    estimatedPerRequestDecodeTps: null,
    estimatedPerRequestPrefillTps: null,
    ttft: createEmptyTtftAccumulator(),
    wallAcEnergy: null,
    componentSensorEnergy: null,
    energyUnavailableReasons: [],
  };

  const reasonSet = new Set<ComparisonEnergyUnavailableReason>();

  for (const acc of accumulators) {
    merged.observationCount += acc.observationCount;
    merged.activeDurationMs += acc.activeDurationMs;
    if (acc.firstObservedAt < merged.firstObservedAt) {
      merged.firstObservedAt = acc.firstObservedAt;
    }
    if (acc.lastObservedAt > merged.lastObservedAt) {
      merged.lastObservedAt = acc.lastObservedAt;
    }

    merged.aggregateDecodeTps = mergeRateAccumulators(
      merged.aggregateDecodeTps,
      acc.aggregateDecodeTps,
    );
    merged.aggregatePrefillTps = mergeRateAccumulators(
      merged.aggregatePrefillTps,
      acc.aggregatePrefillTps,
    );
    merged.directSingleRequestDecodeTps = mergeRateAccumulators(
      merged.directSingleRequestDecodeTps,
      acc.directSingleRequestDecodeTps,
    );
    merged.directSingleRequestPrefillTps = mergeRateAccumulators(
      merged.directSingleRequestPrefillTps,
      acc.directSingleRequestPrefillTps,
    );
    merged.estimatedPerRequestDecodeTps = mergeRateAccumulators(
      merged.estimatedPerRequestDecodeTps,
      acc.estimatedPerRequestDecodeTps,
    );
    merged.estimatedPerRequestPrefillTps = mergeRateAccumulators(
      merged.estimatedPerRequestPrefillTps,
      acc.estimatedPerRequestPrefillTps,
    );

    if (acc.ttft.medianSamples > 0) {
      merged.ttft.medianSumSec += acc.ttft.medianSumSec;
      merged.ttft.medianSamples += acc.ttft.medianSamples;
      if (acc.ttft.medianMinSec != null) {
        merged.ttft.medianMinSec =
          merged.ttft.medianMinSec == null
            ? acc.ttft.medianMinSec
            : Math.min(merged.ttft.medianMinSec, acc.ttft.medianMinSec);
      }
      if (acc.ttft.medianMaxSec != null) {
        merged.ttft.medianMaxSec =
          merged.ttft.medianMaxSec == null
            ? acc.ttft.medianMaxSec
            : Math.max(merged.ttft.medianMaxSec, acc.ttft.medianMaxSec);
      }
    }
    if (acc.ttft.p95Samples > 0) {
      merged.ttft.p95Samples += acc.ttft.p95Samples;
      if (acc.ttft.p95MinSec != null) {
        merged.ttft.p95MinSec =
          merged.ttft.p95MinSec == null
            ? acc.ttft.p95MinSec
            : Math.min(merged.ttft.p95MinSec, acc.ttft.p95MinSec);
      }
      if (acc.ttft.p95MaxSec != null) {
        merged.ttft.p95MaxSec =
          merged.ttft.p95MaxSec == null
            ? acc.ttft.p95MaxSec
            : Math.max(merged.ttft.p95MaxSec, acc.ttft.p95MaxSec);
      }
      if (
        acc.ttft.p95LatestSec != null &&
        acc.ttft.p95LatestAt != null &&
        (merged.ttft.p95LatestAt == null ||
          acc.ttft.p95LatestAt >= merged.ttft.p95LatestAt)
      ) {
        merged.ttft.p95LatestSec = acc.ttft.p95LatestSec;
        merged.ttft.p95LatestAt = acc.ttft.p95LatestAt;
      }
    }

    merged.wallAcEnergy = mergeBasisEnergyAccumulators(
      merged.wallAcEnergy,
      acc.wallAcEnergy,
    );
    merged.componentSensorEnergy = mergeBasisEnergyAccumulators(
      merged.componentSensorEnergy,
      acc.componentSensorEnergy,
    );
    for (const r of acc.energyUnavailableReasons) {
      reasonSet.add(r);
    }
  }

  merged.energyUnavailableReasons = [...reasonSet].sort();
  return merged;
}

function round3(val: number): number {
  return Math.round(val * 1000) / 1000;
}

function round2(val: number): number {
  return Math.round(val * 100) / 100;
}

function finalizeRate(acc: ComparisonRateAccumulator | null): ComparisonRateSummary {
  if (!acc || acc.samples <= 0) {
    return { mean: null, min: null, max: null, samples: 0 };
  }
  return {
    mean: round1(acc.sum / acc.samples),
    min: round1(acc.min),
    max: round1(acc.max),
    samples: acc.samples,
  };
}

function finalizeTtft(acc: ComparisonTtftAccumulator): ComparisonTtftSummary {
  return {
    ttftMedianSummarySec:
      acc.medianSamples > 0 ? round3(acc.medianSumSec / acc.medianSamples) : null,
    ttftMedianMinSec: acc.medianMinSec != null ? round3(acc.medianMinSec) : null,
    ttftMedianMaxSec: acc.medianMaxSec != null ? round3(acc.medianMaxSec) : null,
    ttftSamples: acc.medianSamples,
    ttftP95WindowMinSec: acc.p95MinSec != null ? round3(acc.p95MinSec) : null,
    ttftP95WindowMaxSec: acc.p95MaxSec != null ? round3(acc.p95MaxSec) : null,
    ttftP95WindowLatestSec:
      acc.p95LatestSec != null ? round3(acc.p95LatestSec) : null,
    ttftP95Samples: acc.p95Samples,
  };
}

function finalizeBasisEnergy(
  acc: ComparisonBasisEnergyAccumulator | null,
): ComparisonBasisEnergySummary | null {
  if (!acc || acc.samples <= 0 || acc.alignedOutputTokens <= 0) return null;
  const kwhPer1M = roundEnergyKwh(
    acc.alignedEnergyKwh / (acc.alignedOutputTokens / 1_000_000),
  );
  const whPer1M = round2(kwhPer1M * 1000);
  const totalWh = acc.alignedEnergyKwh * 1000;
  const tokensPerWh = totalWh > 0 ? round1(acc.alignedOutputTokens / totalWh) : null;
  const avgPowerW =
    acc.alignedDurationMs > 0
      ? round1((acc.alignedEnergyKwh * ENERGY_WATT_MS_PER_KWH) / acc.alignedDurationMs)
      : null;

  return {
    alignedEnergyKwh: roundEnergyKwh(acc.alignedEnergyKwh),
    alignedOutputTokens: Math.round(acc.alignedOutputTokens),
    alignedDurationMs: Math.round(acc.alignedDurationMs),
    samples: acc.samples,
    kwhPer1MOutputTokens: kwhPer1M,
    whPer1MOutputTokens: whPer1M,
    tokensPerWh,
    avgPowerW,
  };
}

function finalizeEnergySummary(
  wallAcc: ComparisonBasisEnergyAccumulator | null,
  compAcc: ComparisonBasisEnergyAccumulator | null,
  reasons: ComparisonEnergyUnavailableReason[],
): ComparisonEnergySummary {
  const wallAc = finalizeBasisEnergy(wallAcc);
  const componentSensor = finalizeBasisEnergy(compAcc);

  let powerBasis: ComparisonPowerBasis = "none";
  if (wallAc && componentSensor) {
    powerBasis = "mixed";
  } else if (wallAc) {
    powerBasis = "wall-ac";
  } else if (componentSensor) {
    powerBasis = "component-sensor";
  }

  // Primary display efficiency ONLY when a single unambiguous basis exists (NEVER blend wall + sensor!)
  const single =
    powerBasis === "wall-ac"
      ? wallAc
      : powerBasis === "component-sensor"
        ? componentSensor
        : null;

  const unavailableReasons = [...reasons];
  if (powerBasis === "none" && unavailableReasons.length === 0) {
    unavailableReasons.push("no-aligned-energy");
  }

  return {
    powerBasis,
    wallAc,
    componentSensor,
    kwhPer1MOutputTokens: single ? single.kwhPer1MOutputTokens : null,
    whPer1MOutputTokens: single ? single.whPer1MOutputTokens : null,
    tokensPerWh: single ? single.tokensPerWh : null,
    avgPowerW: single ? single.avgPowerW : null,
    alignedEnergyKwh: roundEnergyKwh(
      (wallAc?.alignedEnergyKwh ?? 0) + (componentSensor?.alignedEnergyKwh ?? 0),
    ),
    alignedOutputTokens:
      (wallAc?.alignedOutputTokens ?? 0) + (componentSensor?.alignedOutputTokens ?? 0),
    alignedSamples: (wallAc?.samples ?? 0) + (componentSensor?.samples ?? 0),
    unavailableReasons,
  };
}

export function finalizeCohortRow(
  acc: ComparisonDailyCohortAccumulator,
): ComparisonCohortRow {
  const d = acc.dimensions;
  const aggregateDecodeTps = finalizeRate(acc.aggregateDecodeTps);
  const aggregatePrefillTps = finalizeRate(acc.aggregatePrefillTps);
  const directSingleRequestDecodeTps = finalizeRate(acc.directSingleRequestDecodeTps);
  const directSingleRequestPrefillTps = finalizeRate(acc.directSingleRequestPrefillTps);
  const estimatedPerRequestDecodeTps = finalizeRate(acc.estimatedPerRequestDecodeTps);
  const estimatedPerRequestPrefillTps = finalizeRate(acc.estimatedPerRequestPrefillTps);
  const ttft = finalizeTtft(acc.ttft);
  const energy = finalizeEnergySummary(
    acc.wallAcEnergy,
    acc.componentSensorEnergy,
    acc.energyUnavailableReasons,
  );

  const caveats: string[] = [];
  let unknownWorkloadCount = 0;

  if (d.quantization === "unknown") {
    caveats.push("Quantization unknown");
    unknownWorkloadCount += 1;
  }
  if (d.engineVersion === "unknown") {
    caveats.push("Engine version unknown");
  }
  if (d.hardware === "unknown" || d.gpuCount == null) {
    caveats.push("Hardware or GPU count incomplete");
    unknownWorkloadCount += 1;
  } else if (d.hardware === "mixed-tp-hardware") {
    caveats.push("Heterogeneous GPUs across TP members");
  }
  if (d.contextBucket === "unknown") {
    caveats.push("Observed workload context unknown");
    unknownWorkloadCount += 1;
  }
  if (d.concurrencyBucket === "unknown") {
    caveats.push("Active concurrency unknown");
    unknownWorkloadCount += 1;
  }
  if (d.cacheState === "unknown") {
    caveats.push("Prefix-cache state unknown");
    unknownWorkloadCount += 1;
  } else if (d.cacheEvidence === "engine-window") {
    caveats.push("Cache state reflects engine window %, not per-interval ratio");
  }
  if (d.measurementKind === "ema") {
    caveats.push("Throughput derived from trailing EMA window");
  }
  if (acc.observationCount < COMPARISON_SPARSE_SAMPLE_THRESHOLD) {
    caveats.push(
      `Sparse evidence (${acc.observationCount} active observation${acc.observationCount === 1 ? "" : "s"})`,
    );
  }
  if (energy.powerBasis === "mixed") {
    caveats.push("Mixed wall-AC and component-sensor intervals (not blended into one ratio)");
  } else if (energy.powerBasis === "none") {
    if (energy.unavailableReasons.includes("shared-meter")) {
      caveats.push("Energy omitted: shared multi-node wall meter");
    } else if (energy.unavailableReasons.includes("colocated-models")) {
      caveats.push("Energy omitted: colocated models or multiple engines active");
    } else if (energy.unavailableReasons.includes("partial-tp")) {
      caveats.push("Energy omitted: incomplete TP member coverage");
    } else if (energy.unavailableReasons.includes("transition-during-interval")) {
      caveats.push("Energy omitted: active workload transitioned mid-interval");
    } else {
      caveats.push("No unambiguous aligned energy intervals");
    }
  }

  let evidenceQuality: ComparisonEvidenceQuality = "high";
  if (
    acc.observationCount < COMPARISON_SPARSE_SAMPLE_THRESHOLD ||
    d.measurementKind === "ema" ||
    unknownWorkloadCount >= 3 ||
    d.hardware === "unknown"
  ) {
    evidenceQuality = "low";
  } else if (
    acc.observationCount < COMPARISON_HIGH_QUALITY_SAMPLE_THRESHOLD ||
    unknownWorkloadCount >= 1 ||
    d.cacheEvidence === "engine-window"
  ) {
    evidenceQuality = "medium";
  }

  return {
    cohortKey: acc.cohortKey,
    dimensions: { ...d },
    observationCount: acc.observationCount,
    activeDurationMs: Math.round(acc.activeDurationMs),
    firstObservedAt: acc.firstObservedAt,
    lastObservedAt: acc.lastObservedAt,
    aggregateDecodeTps,
    aggregatePrefillTps,
    directSingleRequestDecodeTps,
    directSingleRequestPrefillTps,
    estimatedPerRequestDecodeTps,
    estimatedPerRequestPrefillTps,
    ttft,
    energy,
    evidenceQuality,
    caveats,
  };
}

// ---------------------------------------------------------------------------
// Compatibility & Guarded Comparison Evaluator (No Unqualified Winners)
// ---------------------------------------------------------------------------

const TARGET_ALLOWED_DIFFS: Record<
  ComparisonTargetDimension,
  Set<ComparisonDimensionKey>
> = {
  general: new Set<ComparisonDimensionKey>(),
  engineVersion: new Set<ComparisonDimensionKey>(["engineVersion"]),
  engine: new Set<ComparisonDimensionKey>(["engine", "engineVersion"]),
  hardware: new Set<ComparisonDimensionKey>(["hardware", "gpuCount", "tpLayout"]),
  quantization: new Set<ComparisonDimensionKey>(["quantization"]),
  tpLayout: new Set<ComparisonDimensionKey>(["tpLayout", "gpuCount"]),
};

function computeGuardedDelta(input: {
  metric: ComparisonMetricDelta["metric"];
  label: string;
  unit: string;
  valueA: number | null;
  valueB: number | null;
  blockedReason?: string | null;
  precision?: number;
}): ComparisonMetricDelta {
  const { metric, label, unit, valueA, valueB } = input;
  const precision = input.precision ?? 1;
  if (input.blockedReason) {
    return {
      metric,
      label,
      unit,
      valueA,
      valueB,
      delta: null,
      deltaPct: null,
      blockedReason: input.blockedReason,
    };
  }
  if (valueA == null || valueB == null) {
    return {
      metric,
      label,
      unit,
      valueA,
      valueB,
      delta: null,
      deltaPct: null,
      blockedReason: "Metric missing on one or both cohorts",
    };
  }
  const factor = Math.pow(10, precision);
  const delta = Math.round((valueB - valueA) * factor) / factor;
  const deltaPct = valueA > 0 ? round1(((valueB - valueA) / valueA) * 100) : null;
  return {
    metric,
    label,
    unit,
    valueA,
    valueB,
    delta,
    deltaPct,
    blockedReason: null,
  };
}

/**
 * Evaluates compatibility between two cohorts (A = baseline / before, B = candidate / after).
 * Explicitly flags mismatched and unknown dimensions, supports targeted comparison axes
 * (such as `compareDimension: "engineVersion"`), blocks cross-basis energy deltas, and
 * NEVER emits an unqualified winner label.
 */
export function evaluateCohortCompatibility(
  a: ComparisonCohortRow,
  b: ComparisonCohortRow,
  options?: { compareDimension?: ComparisonTargetDimension },
): ComparisonCompatibilityResult {
  const compareDimension: ComparisonTargetDimension =
    options?.compareDimension ?? "general";
  const targetDiffSet = TARGET_ALLOWED_DIFFS[compareDimension];

  const checks: ComparisonDimensionCheck[] = [];
  const mismatchedDimensions: ComparisonDimensionKey[] = [];
  const unknownDimensions: ComparisonDimensionKey[] = [];
  const reasons: string[] = [];
  const warnings: string[] = [];

  const checkDim = (
    dimension: ComparisonDimensionKey,
    label: string,
    valA: string,
    valB: string,
    unknownSentinel: string | null = "unknown",
  ) => {
    const isUnknownA = unknownSentinel !== null && valA === unknownSentinel;
    const isUnknownB = unknownSentinel !== null && valB === unknownSentinel;

    if (isUnknownA || isUnknownB) {
      checks.push({
        dimension,
        label,
        valueA: valA,
        valueB: valB,
        status: "unknown",
        detail: `${label} is unknown on ${isUnknownA && isUnknownB ? "both cohorts" : isUnknownA ? "cohort A" : "cohort B"}`,
      });
      unknownDimensions.push(dimension);
      reasons.push(`${label} unknown (${valA} vs ${valB})`);
      return;
    }

    if (valA === valB) {
      checks.push({
        dimension,
        label,
        valueA: valA,
        valueB: valB,
        status: "matched",
        detail: null,
      });
      return;
    }

    if (targetDiffSet.has(dimension)) {
      checks.push({
        dimension,
        label,
        valueA: valA,
        valueB: valB,
        status: "target-diff",
        detail: `Expected comparison axis (${valA} -> ${valB})`,
      });
      return;
    }

    checks.push({
      dimension,
      label,
      valueA: valA,
      valueB: valB,
      status: "mismatched",
      detail: `${label} differs (${valA} vs ${valB})`,
    });
    mismatchedDimensions.push(dimension);
    reasons.push(`${label} mismatch (${valA} vs ${valB})`);
  };

  checkDim("model", "Model", a.dimensions.model, b.dimensions.model, null);
  checkDim(
    "quantization",
    "Quantization",
    a.dimensions.quantization,
    b.dimensions.quantization,
  );
  checkDim("engine", "Engine", a.dimensions.engine, b.dimensions.engine, "unknown");
  checkDim(
    "engineVersion",
    "Engine version",
    a.dimensions.engineVersion,
    b.dimensions.engineVersion,
  );
  checkDim("hardware", "Hardware", a.dimensions.hardware, b.dimensions.hardware);
  checkDim(
    "gpuCount",
    "GPU count",
    a.dimensions.gpuCount == null ? "unknown" : String(a.dimensions.gpuCount),
    b.dimensions.gpuCount == null ? "unknown" : String(b.dimensions.gpuCount),
  );
  checkDim("tpLayout", "TP layout", a.dimensions.tpLayout, b.dimensions.tpLayout, null);
  checkDim(
    "cacheState",
    "Cache state",
    a.dimensions.cacheState,
    b.dimensions.cacheState,
  );
  checkDim(
    "cacheEvidence",
    "Cache evidence",
    a.dimensions.cacheEvidence,
    b.dimensions.cacheEvidence,
  );
  checkDim(
    "contextBucket",
    "Observed context",
    a.dimensions.contextBucket,
    b.dimensions.contextBucket,
  );
  checkDim(
    "concurrencyBucket",
    "Concurrency",
    a.dimensions.concurrencyBucket,
    b.dimensions.concurrencyBucket,
  );
  checkDim(
    "measurementKind",
    "Rate source",
    a.dimensions.measurementKind,
    b.dimensions.measurementKind,
    null,
  );

  // Power basis check (special handling: both "none" is allowed for throughput-only comparisons)
  const basisA = a.energy.powerBasis;
  const basisB = b.energy.powerBasis;
  let energyBlockedReason: string | null = null;

  if (basisA === "none" && basisB === "none") {
    checks.push({
      dimension: "powerBasis",
      label: "Power basis",
      valueA: basisA,
      valueB: basisB,
      status: "matched",
      detail: "No aligned energy on either cohort (throughput/TTFT comparison only)",
    });
    warnings.push("No unambiguous aligned energy on either cohort; energy comparison omitted");
    energyBlockedReason = "No unambiguous aligned energy on either cohort";
  } else if (basisA === "mixed" || basisB === "mixed") {
    checks.push({
      dimension: "powerBasis",
      label: "Power basis",
      valueA: basisA,
      valueB: basisB,
      status: "mismatched",
      detail: "At least one cohort has mixed wall-AC and component-sensor intervals",
    });
    mismatchedDimensions.push("powerBasis");
    reasons.push(`Power basis incompatible (${basisA} vs ${basisB})`);
    energyBlockedReason = `Incompatible power basis (${basisA} vs ${basisB})`;
  } else if (basisA === "none" || basisB === "none") {
    checks.push({
      dimension: "powerBasis",
      label: "Power basis",
      valueA: basisA,
      valueB: basisB,
      status: "unknown",
      detail: "Aligned energy is available on only one cohort",
    });
    unknownDimensions.push("powerBasis");
    reasons.push(`Power basis unavailable on one cohort (${basisA} vs ${basisB})`);
    energyBlockedReason = "Aligned energy available on only one cohort";
  } else if (basisA !== basisB) {
    checks.push({
      dimension: "powerBasis",
      label: "Power basis",
      valueA: basisA,
      valueB: basisB,
      status: "mismatched",
      detail: `Cannot compare ${basisA} directly against ${basisB}`,
    });
    mismatchedDimensions.push("powerBasis");
    reasons.push(`Power basis mismatch (${basisA} vs ${basisB})`);
    energyBlockedReason = `Incompatible power basis (${basisA} vs ${basisB})`;
  } else {
    checks.push({
      dimension: "powerBasis",
      label: "Power basis",
      valueA: basisA,
      valueB: basisB,
      status: "matched",
      detail: null,
    });
  }

  // Explicit quality & methodology warnings
  if (
    a.observationCount < COMPARISON_SPARSE_SAMPLE_THRESHOLD ||
    b.observationCount < COMPARISON_SPARSE_SAMPLE_THRESHOLD
  ) {
    warnings.push(
      `Sparse evidence (A: ${a.observationCount}, B: ${b.observationCount} active observations)`,
    );
  }
  if (
    a.dimensions.measurementKind === "ema" ||
    b.dimensions.measurementKind === "ema"
  ) {
    warnings.push("Includes trailing EMA throughput measurements");
  }
  if (
    a.dimensions.cacheEvidence === "engine-window" ||
    b.dimensions.cacheEvidence === "engine-window"
  ) {
    warnings.push(
      "Cache state uses engine window % rather than per-interval observed ratios",
    );
  }
  if (a.ttft.ttftSamples > 0 || b.ttft.ttftSamples > 0) {
    warnings.push(
      "TTFT reflects engine-reported window summaries, not pooled request-level percentiles",
    );
  }
  if (
    a.dimensions.hardware === "mixed-tp-hardware" ||
    b.dimensions.hardware === "mixed-tp-hardware"
  ) {
    warnings.push("Includes heterogeneous hardware across TP members");
  }

  const overlappingPeriods =
    a.firstObservedAt <= b.lastObservedAt &&
    b.firstObservedAt <= a.lastObservedAt;
  if (overlappingPeriods) {
    warnings.push(
      "Observation periods overlap (not a confirmed non-overlapping chronological upgrade)",
    );
  }

  let verdict: ComparisonCompatibilityVerdict = "comparable";
  if (mismatchedDimensions.length > 0) {
    verdict = "incompatible";
  } else if (unknownDimensions.length > 0) {
    verdict = "caution";
  }

  // Suppress misleading deltas/percentages when cohorts are incompatible while keeping raw values visible
  const incompatibleDeltaBlockReason =
    verdict === "incompatible"
      ? `Delta suppressed (incompatible: ${reasons.slice(0, 3).join("; ")})`
      : null;

  const deltas: ComparisonMetricDelta[] = [
    computeGuardedDelta({
      metric: "aggregateDecodeTps",
      label: "Aggregate Decode",
      unit: "tok/s (agg)",
      valueA: a.aggregateDecodeTps.mean,
      valueB: b.aggregateDecodeTps.mean,
      blockedReason: incompatibleDeltaBlockReason,
      precision: 1,
    }),
    computeGuardedDelta({
      metric: "directSingleRequestDecodeTps",
      label: "Single-Req Decode (direct)",
      unit: "tok/s/req (direct)",
      valueA: a.directSingleRequestDecodeTps.mean,
      valueB: b.directSingleRequestDecodeTps.mean,
      blockedReason: incompatibleDeltaBlockReason,
      precision: 1,
    }),
    computeGuardedDelta({
      metric: "estimatedPerRequestDecodeTps",
      label: "Per-Req Decode (est. agg/conc)",
      unit: "tok/s/req (est.)",
      valueA: a.estimatedPerRequestDecodeTps.mean,
      valueB: b.estimatedPerRequestDecodeTps.mean,
      blockedReason: incompatibleDeltaBlockReason,
      precision: 1,
    }),
    computeGuardedDelta({
      metric: "aggregatePrefillTps",
      label: "Aggregate Prefill",
      unit: "tok/s (agg)",
      valueA: a.aggregatePrefillTps.mean,
      valueB: b.aggregatePrefillTps.mean,
      blockedReason: incompatibleDeltaBlockReason,
      precision: 1,
    }),
    computeGuardedDelta({
      metric: "directSingleRequestPrefillTps",
      label: "Single-Req Prefill (direct)",
      unit: "tok/s/req (direct)",
      valueA: a.directSingleRequestPrefillTps.mean,
      valueB: b.directSingleRequestPrefillTps.mean,
      blockedReason: incompatibleDeltaBlockReason,
      precision: 1,
    }),
    computeGuardedDelta({
      metric: "estimatedPerRequestPrefillTps",
      label: "Per-Req Prefill (est. agg/conc)",
      unit: "tok/s/req (est.)",
      valueA: a.estimatedPerRequestPrefillTps.mean,
      valueB: b.estimatedPerRequestPrefillTps.mean,
      blockedReason: incompatibleDeltaBlockReason,
      precision: 1,
    }),
    computeGuardedDelta({
      metric: "ttftMedianSummarySec",
      label: "TTFT Window Median Summary",
      unit: "s",
      valueA: a.ttft.ttftMedianSummarySec,
      valueB: b.ttft.ttftMedianSummarySec,
      blockedReason: incompatibleDeltaBlockReason,
      precision: 3,
    }),
    computeGuardedDelta({
      metric: "whPer1MOutputTokens",
      label: "Energy per 1M Output Tokens",
      unit: "Wh/1M tok",
      valueA: a.energy.whPer1MOutputTokens,
      valueB: b.energy.whPer1MOutputTokens,
      blockedReason: energyBlockedReason ?? incompatibleDeltaBlockReason,
      precision: 2,
    }),
    computeGuardedDelta({
      metric: "tokensPerWh",
      label: "Output Tokens per Wh",
      unit: "tok/Wh",
      valueA: a.energy.tokensPerWh,
      valueB: b.energy.tokensPerWh,
      blockedReason: energyBlockedReason ?? incompatibleDeltaBlockReason,
      precision: 1,
    }),
  ];

  return {
    verdict,
    compareDimension,
    overlappingPeriods,
    checks,
    mismatchedDimensions,
    unknownDimensions,
    reasons,
    warnings,
    deltas,
  };
}

/**
 * Discovers engine-version comparison pairs in O(N) by indexing on ALL non-version dimensions.
 * Strictly skips incompatible pairs (never surfacing mismatched workload/context/concurrency/basis pairs)
 * and explicitly flags overlapping observation periods so concurrent versions are never misrepresented
 * as a chronological upgrade.
 */
export function suggestVersionPairs(
  rows: ComparisonCohortRow[],
): ComparisonVersionPairSuggestion[] {
  const byGroup = new Map<string, ComparisonCohortRow[]>();
  for (const row of rows) {
    const d = row.dimensions;
    if (d.engineVersion === "unknown") continue;
    const groupKey = [
      d.model,
      d.quantization,
      d.engine,
      d.hardware,
      d.gpuCount == null ? "unknown" : String(d.gpuCount),
      d.vendor,
      d.tpLayout,
      d.cacheState,
      d.cacheEvidence,
      d.contextBucket,
      d.concurrencyBucket,
      d.measurementKind,
    ]
      .map((p) => encodeURIComponent(p))
      .join("|");
    const list = byGroup.get(groupKey);
    if (list) list.push(row);
    else byGroup.set(groupKey, [row]);
  }

  const suggestions: ComparisonVersionPairSuggestion[] = [];
  for (const groupRows of byGroup.values()) {
    if (groupRows.length < 2) continue;

    // Distinct known engineVersion entries within the exact matched-dimension group
    const byVersion = new Map<string, ComparisonCohortRow>();
    for (const row of groupRows) {
      const prev = byVersion.get(row.dimensions.engineVersion);
      if (
        !prev ||
        row.observationCount > prev.observationCount ||
        (row.observationCount === prev.observationCount &&
          row.lastObservedAt > prev.lastObservedAt)
      ) {
        byVersion.set(row.dimensions.engineVersion, row);
      }
    }
    if (byVersion.size < 2) continue;

    // Order by firstObservedAt (non-overlapping before -> after) with deterministic version/key tiebreak
    const ordered = [...byVersion.values()].sort(
      (x, y) =>
        x.firstObservedAt - y.firstObservedAt ||
        x.dimensions.engineVersion.localeCompare(y.dimensions.engineVersion) ||
        x.cohortKey.localeCompare(y.cohortKey),
    );

    for (let i = 0; i < ordered.length - 1; i++) {
      let before = ordered[i];
      let after = ordered[i + 1];
      const overlappingPeriods =
        before.firstObservedAt <= after.lastObservedAt &&
        after.firstObservedAt <= before.lastObservedAt;

      // For overlapping periods, order deterministically by version/key rather than arbitrary start jitter
      if (
        overlappingPeriods &&
        (before.dimensions.engineVersion.localeCompare(after.dimensions.engineVersion) > 0 ||
          (before.dimensions.engineVersion === after.dimensions.engineVersion &&
            before.cohortKey.localeCompare(after.cohortKey) > 0))
      ) {
        const tmp = before;
        before = after;
        after = tmp;
      }

      const compat = evaluateCohortCompatibility(before, after, {
        compareDimension: "engineVersion",
      });
      if (compat.verdict === "incompatible") continue;

      suggestions.push({
        key: `${before.cohortKey}=>${after.cohortKey}`,
        model: before.dimensions.model,
        engine: before.dimensions.engine,
        hardware: before.dimensions.hardware,
        tpLayout: before.dimensions.tpLayout,
        beforeCohortKey: before.cohortKey,
        afterCohortKey: after.cohortKey,
        beforeVersion: before.dimensions.engineVersion,
        afterVersion: after.dimensions.engineVersion,
        verdict: compat.verdict,
        overlappingPeriods,
      });
    }
  }

  return suggestions.sort((a, b) => a.key.localeCompare(b.key)).slice(0, 24);
}

// ---------------------------------------------------------------------------
// UTC Period Resolution & Strict Query Validation
// ---------------------------------------------------------------------------

export function isValidComparisonPeriodPreset(
  raw: unknown,
): raw is ComparisonPeriodPreset {
  return (
    typeof raw === "string" &&
    VALID_COMPARISON_PERIODS.has(raw as ComparisonPeriodPreset)
  );
}

export function isValidEngineBackend(raw: unknown): raw is EngineBackend {
  return (
    typeof raw === "string" &&
    VALID_ENGINE_BACKENDS.has(raw as EngineBackend)
  );
}

export type ResolvedComparisonPeriod =
  | {
      ok: true;
      period: ComparisonPeriodPreset;
      fromDate: string;
      toDate: string;
      dates: string[];
    }
  | { ok: false; error: string };

/**
 * Resolves honest UTC calendar periods (`today`, `7d`, `30d`, `90d`, `custom`)
 * without faking rolling 24h windows from daily buckets.
 */
export function resolveComparisonPeriodRange(input: {
  period?: unknown;
  from?: unknown;
  to?: unknown;
  nowMs?: number;
}): ResolvedComparisonPeriod {
  const nowMs = input.nowMs ?? Date.now();
  const rawPeriod = input.period ?? "7d";
  if (!isValidComparisonPeriodPreset(rawPeriod)) {
    return {
      ok: false,
      error: `Invalid period '${String(rawPeriod)}'. Expected one of: today, 7d, 30d, 90d, custom.`,
    };
  }

  const todayDate = toUtcDateKey(nowMs);
  const todayStartMs = parseUtcDateStartMs(todayDate);
  if (todayStartMs == null) {
    return { ok: false, error: "Invalid reference timestamp." };
  }

  if (rawPeriod === "custom") {
    if (typeof input.from !== "string" || typeof input.to !== "string") {
      return {
        ok: false,
        error: "Custom period requires both 'from' and 'to' YYYY-MM-DD dates.",
      };
    }
    const fromStart = parseUtcDateStartMs(input.from);
    const toStart = parseUtcDateStartMs(input.to);
    if (fromStart == null || toStart == null) {
      return {
        ok: false,
        error: "Invalid 'from' or 'to' date. Expected real UTC YYYY-MM-DD.",
      };
    }
    if (toStart < fromStart) {
      return { ok: false, error: "'to' date must be on or after 'from' date." };
    }
    const daySpan = Math.floor((toStart - fromStart) / ENERGY_MS_PER_DAY) + 1;
    if (daySpan > COMPARISON_DAILY_RETENTION_DAYS) {
      return {
        ok: false,
        error: `Custom range cannot exceed ${COMPARISON_DAILY_RETENTION_DAYS} UTC days.`,
      };
    }
    const dates = enumerateUtcDates(
      input.from,
      input.to,
      COMPARISON_DAILY_RETENTION_DAYS,
    );
    return {
      ok: true,
      period: "custom",
      fromDate: input.from,
      toDate: input.to,
      dates,
    };
  }

  // Disallow stray from/to parameters when period is not custom
  if (input.from !== undefined && input.from !== "") {
    return {
      ok: false,
      error: "'from' is only valid when period=custom.",
    };
  }
  if (input.to !== undefined && input.to !== "") {
    return {
      ok: false,
      error: "'to' is only valid when period=custom.",
    };
  }

  const daysBack =
    rawPeriod === "today"
      ? 0
      : rawPeriod === "7d"
        ? 6
        : rawPeriod === "30d"
          ? 29
          : 89;
  const fromDate = toUtcDateKey(todayStartMs - daysBack * ENERGY_MS_PER_DAY);
  const dates = enumerateUtcDates(
    fromDate,
    todayDate,
    COMPARISON_DAILY_RETENTION_DAYS,
  );
  return {
    ok: true,
    period: rawPeriod,
    fromDate,
    toDate: todayDate,
    dates,
  };
}

export interface ValidatedComparisonsQuery {
  period: ComparisonPeriodPreset;
  fromDate: string;
  toDate: string;
  dates: string[];
  vendor: ComparisonVendorFilter;
  model: string | null;
  engine: EngineBackend | null;
  minSamples: number;
}

export type ComparisonsQueryValidationResult =
  | { ok: true; params: ValidatedComparisonsQuery }
  | { ok: false; error: string };

const ALLOWED_QUERY_KEYS = new Set([
  "period",
  "from",
  "to",
  "vendor",
  "model",
  "engine",
  "minSamples",
]);

function readSingleQueryValue(val: unknown): string | undefined | null {
  if (val === undefined) return undefined;
  if (typeof val === "string") return val;
  return null; // duplicate array or object parameter -> invalid
}

export function validateComparisonsQuery(
  rawQuery: Record<string, unknown>,
  nowMs = Date.now(),
): ComparisonsQueryValidationResult {
  for (const key of Object.keys(rawQuery)) {
    if (!ALLOWED_QUERY_KEYS.has(key)) {
      return { ok: false, error: `Unknown query parameter '${key}'.` };
    }
  }

  const periodVal = readSingleQueryValue(rawQuery.period);
  const fromVal = readSingleQueryValue(rawQuery.from);
  const toVal = readSingleQueryValue(rawQuery.to);
  const vendorVal = readSingleQueryValue(rawQuery.vendor);
  const modelVal = readSingleQueryValue(rawQuery.model);
  const engineVal = readSingleQueryValue(rawQuery.engine);
  const minSamplesVal = readSingleQueryValue(rawQuery.minSamples);

  if (
    periodVal === null ||
    fromVal === null ||
    toVal === null ||
    vendorVal === null ||
    modelVal === null ||
    engineVal === null ||
    minSamplesVal === null
  ) {
    return { ok: false, error: "Duplicate or non-scalar query parameter." };
  }

  const resolved = resolveComparisonPeriodRange({
    period: periodVal === "" ? undefined : periodVal,
    from: fromVal,
    to: toVal,
    nowMs,
  });
  if (!resolved.ok) return resolved;

  const vendorRaw = vendorVal === undefined || vendorVal === "" ? "all" : vendorVal;
  if (!isValidEnergyVendorFilter(vendorRaw)) {
    return {
      ok: false,
      error: `Invalid vendor '${vendorRaw}'. Expected one of: all, nvidia, apple, amd.`,
    };
  }

  let engine: EngineBackend | null = null;
  if (engineVal !== undefined && engineVal !== "" && engineVal !== "all") {
    if (!isValidEngineBackend(engineVal)) {
      return { ok: false, error: `Invalid engine backend '${engineVal}'.` };
    }
    engine = engineVal;
  }

  let model: string | null = null;
  if (modelVal !== undefined && modelVal !== "" && modelVal !== "all") {
    const sanitizedModel = sanitizeComparisonModelId(modelVal);
    if (!sanitizedModel) {
      return { ok: false, error: "Invalid model filter." };
    }
    model = sanitizedModel;
  }

  let minSamples = 1;
  if (minSamplesVal !== undefined && minSamplesVal !== "") {
    if (!/^\d+$/.test(minSamplesVal)) {
      return {
        ok: false,
        error: "Invalid minSamples. Expected a non-negative integer.",
      };
    }
    const parsed = Number.parseInt(minSamplesVal, 10);
    if (!Number.isSafeInteger(parsed) || parsed < 0 || parsed > 100_000) {
      return {
        ok: false,
        error: "Invalid minSamples. Must be between 0 and 100000.",
      };
    }
    minSamples = parsed;
  }

  return {
    ok: true,
    params: {
      period: resolved.period,
      fromDate: resolved.fromDate,
      toDate: resolved.toDate,
      dates: resolved.dates,
      vendor: vendorRaw,
      model,
      engine,
      minSamples,
    },
  };
}

// ---------------------------------------------------------------------------
// Filtering, Sorting & Formula-Safe CSV / JSON Export (Exact Parity)
// ---------------------------------------------------------------------------

export interface ComparisonFilterCriteria {
  vendor?: ComparisonVendorFilter;
  model?: string | null;
  engine?: EngineBackend | "all" | null;
  minSamples?: number;
  search?: string;
}

export function filterComparisonCohorts(
  rows: ComparisonCohortRow[],
  criteria: ComparisonFilterCriteria,
): ComparisonCohortRow[] {
  const vendor = criteria.vendor ?? "all";
  const model = criteria.model && criteria.model !== "all" ? criteria.model : null;
  const engine =
    criteria.engine && criteria.engine !== "all" ? criteria.engine : null;
  const minSamples = Math.max(0, criteria.minSamples ?? 0);
  const search = (criteria.search ?? "").trim().toLowerCase();

  return rows.filter((row) => {
    if (vendor !== "all" && row.dimensions.vendor !== vendor) return false;
    if (model && row.dimensions.model !== model) return false;
    if (engine && row.dimensions.engine !== engine) return false;
    if (row.observationCount < minSamples) return false;
    if (search) {
      const hay = [
        row.dimensions.model,
        row.dimensions.quantization,
        row.dimensions.engine,
        row.dimensions.engineVersion,
        row.dimensions.hardware,
        row.dimensions.tpLayout,
      ]
        .join(" ")
        .toLowerCase();
      if (!hay.includes(search)) return false;
    }
    return true;
  });
}

function getSortMetricValue(
  row: ComparisonCohortRow,
  key: ComparisonSortKey,
): number | string | null {
  switch (key) {
    case "aggregateDecodeTps":
      return row.aggregateDecodeTps.mean;
    case "directSingleRequestDecodeTps":
      return row.directSingleRequestDecodeTps.mean;
    case "estimatedPerRequestDecodeTps":
      return row.estimatedPerRequestDecodeTps.mean;
    case "aggregatePrefillTps":
      return row.aggregatePrefillTps.mean;
    case "ttftMedianSummarySec":
      return row.ttft.ttftMedianSummarySec;
    case "whPer1MOutputTokens":
      return row.energy.whPer1MOutputTokens;
    case "tokensPerWh":
      return row.energy.tokensPerWh;
    case "observationCount":
      return row.observationCount;
    case "lastObservedAt":
      return row.lastObservedAt;
    case "model":
      return row.dimensions.model;
  }
}

/**
 * Deterministic comparator that always places `null` metrics at the bottom regardless
 * of ascending/descending sort direction, breaking ties by stable `cohortKey`.
 */
export function sortComparisonCohorts(
  rows: ComparisonCohortRow[],
  sortKey: ComparisonSortKey,
  direction: ComparisonSortDirection,
): ComparisonCohortRow[] {
  const factor = direction === "asc" ? 1 : -1;
  return [...rows].sort((a, b) => {
    const va = getSortMetricValue(a, sortKey);
    const vb = getSortMetricValue(b, sortKey);
    if (va == null && vb == null) {
      return a.cohortKey.localeCompare(b.cohortKey);
    }
    if (va == null) return 1;
    if (vb == null) return -1;
    if (typeof va === "string" && typeof vb === "string") {
      const cmp = va.localeCompare(vb) * factor;
      return cmp !== 0 ? cmp : a.cohortKey.localeCompare(b.cohortKey);
    }
    const diff = ((va as number) - (vb as number)) * factor;
    return diff !== 0 ? diff : a.cohortKey.localeCompare(b.cohortKey);
  });
}

/**
 * Encodes a single CSV cell per RFC 4180 while neutralizing spreadsheet formula
 * injection (`=`, `+`, `-`, `@`, `\t`, `\r` at start or after leading whitespace).
 */
export function sanitizeCsvCell(
  value: string | number | boolean | null | undefined,
): string {
  if (value === null || value === undefined) return "";
  let str =
    typeof value === "number"
      ? Number.isFinite(value)
        ? String(value)
        : ""
      : typeof value === "boolean"
        ? value
          ? "true"
          : "false"
        : String(value);

  // Neutralize control characters except standard newlines handled by quoting
  str = str.replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, "");

  // Neutralize spreadsheet formula triggers (raw or after leading whitespace)
  if (LEADING_FORMULA_RE.test(str)) {
    str = `'${str}`;
  }

  if (/[",\r\n\t]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export interface ComparisonExportMeta {
  exportedAt?: number;
  period: ComparisonPeriodPreset;
  fromDate: string;
  toDate: string;
  vendor: ComparisonVendorFilter;
  filters?: {
    model?: string | null;
    engine?: EngineBackend | "all" | null;
    minSamples?: number;
    search?: string;
  };
  sort?: {
    key: ComparisonSortKey;
    direction: ComparisonSortDirection;
  };
  truncated?: boolean;
  omittedCohortCount?: number;
  omittedCohortCountIsLowerBound?: boolean;
  omittedObservationCount?: number;
}

export const COMPARISON_CSV_HEADERS = [
  "cohort_key",
  "model",
  "quantization",
  "engine",
  "engine_version",
  "hardware",
  "gpu_count",
  "vendor",
  "tp_layout",
  "cache_state",
  "cache_evidence",
  "context_bucket",
  "concurrency_bucket",
  "measurement_kind",
  "evidence_quality",
  "observations",
  "active_duration_ms",
  "first_observed_utc",
  "last_observed_utc",
  "aggregate_decode_tps",
  "aggregate_decode_samples",
  "direct_single_req_decode_tps",
  "direct_single_req_decode_samples",
  "estimated_per_req_decode_tps",
  "estimated_per_req_decode_samples",
  "aggregate_prefill_tps",
  "aggregate_prefill_samples",
  "direct_single_req_prefill_tps",
  "direct_single_req_prefill_samples",
  "estimated_per_req_prefill_tps",
  "estimated_per_req_prefill_samples",
  "ttft_median_summary_sec",
  "ttft_samples",
  "ttft_p95_window_min_sec",
  "ttft_p95_window_max_sec",
  "ttft_p95_window_latest_sec",
  "ttft_p95_samples",
  "power_basis",
  "wh_per_1m_output_tokens",
  "tokens_per_wh",
  "avg_power_w",
  "aligned_energy_kwh",
  "aligned_output_tokens",
  "aligned_energy_samples",
  "energy_unavailable_reasons",
  "caveats",
] as const;

function safeIsoOrEmpty(ms: number): string {
  return Number.isFinite(ms) && ms > 0 ? new Date(ms).toISOString() : "";
}

/**
 * Builds an RFC 4180 formula-safe CSV matching the exact row order and filters passed in.
 */
export function buildComparisonsCsv(rows: ComparisonCohortRow[]): string {
  const lines: string[] = [
    COMPARISON_CSV_HEADERS.map((h) => sanitizeCsvCell(h)).join(","),
  ];

  for (const rawRow of rows) {
    const row = sanitizeExportRow(rawRow);
    const d = row.dimensions;
    const cells = [
      row.cohortKey,
      d.model,
      d.quantization,
      d.engine,
      d.engineVersion,
      d.hardware,
      d.gpuCount,
      d.vendor,
      d.tpLayout,
      d.cacheState,
      d.cacheEvidence,
      d.contextBucket,
      d.concurrencyBucket,
      d.measurementKind,
      row.evidenceQuality,
      row.observationCount,
      row.activeDurationMs,
      safeIsoOrEmpty(row.firstObservedAt),
      safeIsoOrEmpty(row.lastObservedAt),
      row.aggregateDecodeTps.mean,
      row.aggregateDecodeTps.samples,
      row.directSingleRequestDecodeTps.mean,
      row.directSingleRequestDecodeTps.samples,
      row.estimatedPerRequestDecodeTps.mean,
      row.estimatedPerRequestDecodeTps.samples,
      row.aggregatePrefillTps.mean,
      row.aggregatePrefillTps.samples,
      row.directSingleRequestPrefillTps.mean,
      row.directSingleRequestPrefillTps.samples,
      row.estimatedPerRequestPrefillTps.mean,
      row.estimatedPerRequestPrefillTps.samples,
      row.ttft.ttftMedianSummarySec,
      row.ttft.ttftSamples,
      row.ttft.ttftP95WindowMinSec,
      row.ttft.ttftP95WindowMaxSec,
      row.ttft.ttftP95WindowLatestSec,
      row.ttft.ttftP95Samples,
      row.energy.powerBasis,
      row.energy.whPer1MOutputTokens,
      row.energy.tokensPerWh,
      row.energy.avgPowerW,
      row.energy.alignedEnergyKwh,
      row.energy.alignedOutputTokens,
      row.energy.alignedSamples,
      row.energy.unavailableReasons.join("; "),
      row.caveats.join("; "),
    ];
    lines.push(cells.map((c) => sanitizeCsvCell(c)).join(","));
  }

  return `${lines.join("\r\n")}\r\n`;
}

function sanitizeExportRow(row: ComparisonCohortRow): ComparisonCohortRow {
  const safeDimensions = sanitizeCohortDimensions(row.dimensions);
  return {
    ...row,
    cohortKey: buildComparisonCohortKey(safeDimensions),
    dimensions: safeDimensions,
    caveats: row.caveats
      .map((c) => stripDangerousTokens(String(c ?? "")).slice(0, 160))
      .filter((c) => c.length > 0),
  };
}

/**
 * Builds a sanitized JSON export matching the exact filtered and sorted rows.
 */
export function buildComparisonsJson(
  rows: ComparisonCohortRow[],
  meta: ComparisonExportMeta,
): string {
  const payload = {
    schemaVersion: 1,
    exportedAt: new Date(meta.exportedAt ?? Date.now()).toISOString(),
    period: meta.period,
    fromDate: meta.fromDate,
    toDate: meta.toDate,
    vendor: meta.vendor,
    filters: {
      model: meta.filters?.model
        ? sanitizeComparisonModelId(meta.filters.model)
        : null,
      engine: meta.filters?.engine ?? null,
      minSamples: meta.filters?.minSamples ?? 0,
      search: sanitizeComparisonString(meta.filters?.search ?? "", 80) ?? "",
    },
    sort: meta.sort ?? null,
    truncated: Boolean(meta.truncated),
    omittedCohortCount: meta.omittedCohortCount ?? 0,
    ...(meta.omittedCohortCountIsLowerBound
      ? { omittedCohortCountIsLowerBound: true }
      : {}),
    ...(typeof meta.omittedObservationCount === "number" &&
    meta.omittedObservationCount > 0
      ? { omittedObservationCount: meta.omittedObservationCount }
      : {}),
    rowCount: rows.length,
    rows: rows.map((r) => sanitizeExportRow(r)),
  };
  return `${JSON.stringify(payload, null, 2)}\n`;
}
