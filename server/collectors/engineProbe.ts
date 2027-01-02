import crypto from "node:crypto";
import net from "node:net";
import {
  MAX_PLAUSIBLE_DECODE_TPS,
  MAX_PLAUSIBLE_PREFILL_TPS,
  type ContainerInfo,
  type EngineBackend,
  type EngineSnapshot,
  type EngineTokenCounterSources,
  type EngineVia,
  type ListeningPort,
  type LucePerfHistoryEvent,
  type NodeConfig,
  type PerModelTokenUsage,
} from "../../shared/types.ts";
import {
  classifyDestinationHost,
  isLoopbackHost,
  isPlainObject,
  isValidPort,
  isWildcardHost,
} from "../config.ts";
import { parsePrometheusText, type PromRegistry } from "../utils/prometheus.ts";
import {
  isMlxVlmMetrics, isNativOverlay, isNativProcess, isNativSchema, parseNativ,
} from "./nativ.ts";
import {
  directHttpGet,
  formatHostForUrl,
  normalizeHostForSsh,
  sshHttpGet,
  stripIpv6Brackets,
  type HttpProbeResponse,
} from "./ssh.ts";

const IGNORED_PORTS = new Set<number>([
  22, 53, 80, 111, 123, 323, 443, 631, 2049, 3000, 3722, 5000, 5353, 5435,
  5555, 7000, 8377, 8642, 9099, 9100, 9119, 11000, 18950, 49605,
]);

function isLiteLlmContainerCommand(command: string): boolean {
  let trimmed = command.trim();
  if (
    trimmed.length >= 2 &&
    ((trimmed.startsWith('"') && trimmed.endsWith('"')) ||
      (trimmed.startsWith("'") && trimmed.endsWith("'")))
  ) {
    trimmed = trimmed.slice(1, -1).trim();
  }
  if (!trimmed) return false;
  const tokens: string[] = [];
  const tokenRe = /"([^"]+)"|'([^']+)'|([^\s;|&()]+)/g;
  let m: RegExpExecArray | null;
  while ((m = tokenRe.exec(trimmed)) !== null) {
    tokens.push(m[1] ?? m[2] ?? m[3] ?? "");
  }
  if (tokens.length === 0) return false;

  let idx = 0;
  while (idx < tokens.length) {
    const tok = tokens[idx];
    const lower = tok.toLowerCase();
    if (lower === "exec" || lower === "env") {
      idx += 1;
      continue;
    }
    if (/^[A-Za-z_][A-Za-z0-9_]*=/.test(tok)) {
      idx += 1;
      continue;
    }
    break;
  }
  if (idx >= tokens.length) return false;

  for (let i = idx; i + 1 < tokens.length; i++) {
    const flag = tokens[i].toLowerCase();
    if (flag === "-c" || flag === "-lc") {
      if (isLiteLlmContainerCommand(tokens[i + 1])) return true;
    }
  }
  const argv0 = tokens[idx].toLowerCase();
  if (/(?:^|\/)litellm(?:-proxy)?$/.test(argv0)) return true;
  if (/(?:^|\/)python[0-9.]*$/.test(argv0)) {
    for (let i = idx + 1; i + 1 < tokens.length; i++) {
      if (tokens[i] === "-m" && /^litellm(?:\.|$)/i.test(tokens[i + 1])) {
        return true;
      }
    }
  }
  if (/(?:^|\/)(?:uvicorn|gunicorn)$/.test(argv0)) {
    for (let i = idx + 1; i < tokens.length; i++) {
      if (
        !tokens[i].startsWith("-") &&
        /^litellm(?:\.|:|$)/i.test(tokens[i])
      ) {
        return true;
      }
    }
  }
  return false;
}

function isLiteLlmContainer(c: ContainerInfo): boolean {
  const withoutDigest = c.image.trim().toLowerCase().split("@")[0];
  const lastSlash = withoutDigest.lastIndexOf("/");
  const lastSegment =
    lastSlash >= 0 ? withoutDigest.slice(lastSlash + 1) : withoutDigest;
  const repoName = lastSegment.split(":")[0];
  if (/^litellm(?:-proxy|-database)?$/.test(repoName)) {
    return true;
  }
  return isLiteLlmContainerCommand(c.command);
}

function isLiteLlmReadinessPayload(
  json: Record<string, unknown> | null,
): boolean {
  if (!json) return false;
  if ("litellm_version" in json) return true;
  if (typeof json.db === "string") {
    if (
      "cache" in json ||
      "success_callbacks" in json ||
      "proxy_uptime_ms" in json ||
      json.db === "Not connected"
    ) {
      return true;
    }
    if (
      typeof json.status === "string" &&
      /^(?:healthy|connected|unhealthy|not connected)$/i.test(
        json.status.trim(),
      )
    ) {
      return true;
    }
  }
  return false;
}

const KNOWN_ENGINE_PORTS = new Set<number>([
  1234, 8000, 8001, 8080, 8081, 8188, 8765, 8888, 8889, 11234, 11235, 11238,
  11434, 11435, 12345, 30000, 52415,
]);

const IGNORED_PROCESS_HINTS = [
  "airplay",
  "controlcenter",
  "rapportd",
  "postgres",
  "hermes",
  "searxng",
  "open-webui",
  "litellm",
  "comfy-agent",
  "comfy desktop",
];

const ENGINE_PROCESS_HINTS = [
  "tensorfold",
  "tf-",
  "ds41",
  "hyperflare",
  "flare",
  "helios",
  "nemochonk",
  "strata",
  "tundra",
  "splash",
  "mtplx",
  "kaillm",
  "nativ_server",
  "nativ-server",
  "vllm",
  "sglang",
  "llama",
  "ollama",
  "mlx",
  "omlx",
  "sushi",
  "anemll",
  "comfy",
  "localcode",
  "luce_server",
  "lucebox",
  "exo",
  "lmstudio",
];

type VllmCachedMetricSource =
  | "prompt_tokens_cached_total"
  | "prefix_cache_hits_total"
  | (string & {});

const CUSTOM_VLLM_CACHED_METRIC_RE =
  /^[a-z0-9_]+[:_]prompt_tokens_cached_total$/i;

interface VllmCachedSourceRecord {
  source: VllmCachedMetricSource;
  hasSeenAuthoritative: boolean;
  lastObservedAt: number;
}

interface ConfirmedKaiLlmRecord {
  containerName: string;
  pids: number[];
  processHint: string | null;
  model: string | null;
  ggufModel?: string | null;
  promptTokens: number | null;
  outputTokens: number | null;
  confirmedAt: number;
}

interface CounterSnapshot {
  ts: number;
  outputTokens: number | null;
  promptTokens: number | null;
  cachedTokens: number | null;
  outputMetricSource?: string | null;
  promptMetricSource?: string | null;
  cachedMetricSource?: string | null;
  mtpDrafted: number | null;
  mtpAccepted: number | null;
}

interface TensorFoldCounterPresence {
  output: boolean;
  prompt: boolean;
  cached: boolean;
  lastSeenAt: number;
}

export interface LlamaSlotProgress {
  taskId: number | null;
  decoded: number;
  promptProcessed: number;
  promptCached: number;
}

export interface LlamaSlotEndpointState {
  lastTs: number;
  epochId?: string;
  slots: Map<number, LlamaSlotProgress>;
  cumulativeOutput: number;
  cumulativeUncachedPrompt: number;
  cumulativeCachedPrompt: number;
}

interface ModelActivityRecord {
  lastActiveAt: number;
  lastObservedAt: number;
  lastGenTokens: number | null;
  lastPromptTokens: number | null;
  lastCachedTokens?: number | null;
  lastAccessSec: number | null;
  liveTps: number;
  runningReqs: number;
}

const RECENT_ACTIVE_WINDOW_MS = 20_000;
const MAX_CANDIDATE_PORTS = 12; // Cap probed ports per node (H8)
const MAX_CONCURRENT_PER_HOST = 3; // Per-host probe concurrency cap (H8)
const MAX_CONCURRENT_GLOBAL = 8; // Global probe concurrency cap (H8)
const NODE_DISCOVERY_DEADLINE_MS = 6_000; // Per-node overall discovery deadline (H8)
const DIRECT_BREAKER_THRESHOLD = 3;
const DIRECT_REFUSAL_MAX_MS = 500; // A refusal slower than this costs time, so it counts as a failure
const DIRECT_BREAKER_COOLDOWN_MS = 60_000; // Half-open retry after 60s (M6)
const PROBE_STATE_TTL_MS = 30 * 60 * 1000; // 30m TTL eviction (M11)
const KAILLM_CONTAINER_GRACE_MS = 90_000; // Bounded grace window for transient slow-poll Docker omission
const MAX_COUNTER_ENTRIES = 500;
const MAX_BREAKER_ENTRIES = 500;
const MAX_ACTIVITY_ENGINES = 300;
const MAX_MODELS_PER_ENGINE = 64;
const SAFE_URL_PATH_RE = /^\/[a-zA-Z0-9._~:/?#[\]@!$&()*+,;=%-]{0,256}$/;

interface DirectBreakerState {
  failures: number;
  openUntil: number;
  halfOpenInFlight: boolean;
  lastTouchedAt: number;
}

class AsyncSemaphore {
  private active = 0;
  private queue: Array<() => void> = [];
  private readonly limit: number;

  constructor(limit: number) {
    this.limit = Math.max(1, limit);
  }

  async run<T>(fn: () => Promise<T>): Promise<T> {
    if (this.active >= this.limit) {
      await new Promise<void>((resolve) => {
        this.queue.push(resolve);
      });
    }
    this.active += 1;
    try {
      return await fn();
    } finally {
      this.active -= 1;
      const next = this.queue.shift();
      if (next) next();
    }
  }

  isIdle(): boolean {
    return this.active === 0 && this.queue.length === 0;
  }
}

interface ProbeTarget {
  port: number;
  loopbackOnly: boolean;
  loopbackHost: string | null;
  processHint: string | null;
  pids: number[];
  priority: number;
}

function safeNormalizeHost(host: string | null | undefined): string | null {
  if (!host) return null;
  try {
    return normalizeHostForSsh(host);
  } catch {
    return null;
  }
}

export function normalizeBindAddress(
  raw: string | null | undefined,
): string | null {
  if (!raw) return null;
  let b = raw.trim();
  if (!b) return null;
  while (b.startsWith("[") && b.endsWith("]")) {
    b = b.slice(1, -1).trim();
  }
  const pct = b.indexOf("%");
  if (pct !== -1) b = b.slice(0, pct).trim();
  while (b.startsWith("[") && b.endsWith("]")) {
    b = b.slice(1, -1).trim();
  }
  return b || null;
}

/**
 * Normalize an IPv4, IPv6 (compressed/expanded/bracketed/zone-tagged/IPv4-mapped),
 * or hostname literal into a canonical lowercase form for reachability equality checks.
 */
export function canonicalizeReachableHost(
  rawHost: string | null | undefined,
): string {
  const bare = normalizeBindAddress(rawHost);
  if (!bare) return "";
  const classified = classifyDestinationHost(bare);
  const candidate = classified.canonical || bare.toLowerCase();
  if (net.isIP(candidate) === 6) {
    try {
      return stripIpv6Brackets(
        new URL(`http://[${candidate}]`).hostname,
      ).toLowerCase();
    } catch {
      return candidate.toLowerCase();
    }
  }
  return candidate.toLowerCase();
}

function bindAddressRank(norm: string): number {
  const isV6 = norm.includes(":");
  if (isWildcardBind(norm)) {
    return isV6 ? 4 : 5;
  }
  if (!isLoopbackBind(norm)) {
    return isV6 ? 2 : 3;
  }
  return isV6 ? 0 : 1;
}

function formatEndpointHost(rawHost: string): string | null {
  const bare = normalizeBindAddress(rawHost);
  if (!bare) return null;
  try {
    return formatHostForUrl(bare);
  } catch {
    const clean = bare.replace(/^\[+|\]+$/g, "");
    if (!clean) return null;
    return clean.includes(":") ? `[${clean}]` : clean;
  }
}

export function isLoopbackBind(bind: string | null | undefined): boolean {
  const b = normalizeBindAddress(bind);
  if (!b) return false;
  return isLoopbackHost(b);
}

export function isWildcardBind(bind: string | null | undefined): boolean {
  const b = normalizeBindAddress(bind);
  if (!b) return true;
  return b === "*" || isWildcardHost(b);
}

export function resolveListeningEndpoint(
  port: number | null,
  listeningPorts: ListeningPort[],
  reachableHost: string | null,
): { bindAddress: string | null; endpoint: string | null } {
  if (!port) return { bindAddress: null, endpoint: null };

  const matches = listeningPorts.filter((lp) => lp.port === port);
  // Prefer the broadest reachable binding if multiple sockets listen on the same port:
  // wildcard IPv4 (0.0.0.0 / *) > wildcard IPv6 (::) > non-loopback IPv4 >
  // non-loopback IPv6 > loopback IPv4 (127.0.0.1) > loopback IPv6 (::1)
  let chosenBind: string | null = null;
  let chosenRank = -1;
  for (const m of matches) {
    const norm = normalizeBindAddress(m.bind);
    if (!norm) continue;
    const rank = bindAddressRank(norm);
    if (rank > chosenRank) {
      chosenRank = rank;
      chosenBind = norm;
    }
  }

  if (chosenBind && isLoopbackBind(chosenBind)) {
    const normalizedLoopback = chosenBind.toLowerCase();
    const hostPart =
      formatEndpointHost(normalizedLoopback) ?? normalizedLoopback;
    return {
      bindAddress: normalizedLoopback,
      endpoint: `http://${hostPart}:${port}`,
    };
  }

  if (chosenBind && !isWildcardBind(chosenBind)) {
    const hostPart = formatEndpointHost(chosenBind) ?? chosenBind;
    return {
      bindAddress: chosenBind,
      endpoint: `http://${hostPart}:${port}`,
    };
  }

  const hostPart = reachableHost ? formatEndpointHost(reachableHost) : null;
  return {
    bindAddress: chosenBind ?? "0.0.0.0",
    endpoint: hostPart ? `http://${hostPart}:${port}` : null,
  };
}

function round1(val: number): number {
  return Math.round(val * 10) / 10;
}

function round2(val: number): number {
  return Math.round(val * 100) / 100;
}

function round3(val: number): number {
  return Math.round(val * 1000) / 1000;
}

const GiB = 1024 ** 3;

function finiteNumber(val: unknown): number | null {
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

function finiteNonNegInt(val: unknown): number | null {
  return typeof val === "number" && Number.isFinite(val) && val >= 0
    ? Math.round(val)
    : null;
}

function isJsonResponse(res: HttpProbeResponse | null): boolean {
  if (!res || res.status < 200 || res.status >= 300) return false;
  if (!res.body || !res.body.trim()) return false;
  if (res.contentType.includes("grpc") || res.contentType.includes("html")) {
    return false;
  }
  if (res.contentType.includes("json")) return true;
  const trimmed = res.body.trim();
  return trimmed.startsWith("{") || trimmed.startsWith("[");
}

function safeJsonParse(res: HttpProbeResponse | null): unknown | null {
  if (!isJsonResponse(res)) return null;
  try {
    return JSON.parse(res!.body);
  } catch {
    return null;
  }
}

function safeJsonObject(
  res: HttpProbeResponse | null,
): Record<string, unknown> | null {
  const parsed = safeJsonParse(res);
  return isPlainObject(parsed) ? parsed : null;
}

function safeJsonArray(res: HttpProbeResponse | null): unknown[] | null {
  const parsed = safeJsonParse(res);
  return Array.isArray(parsed) ? parsed : null;
}

function parseAnyStatusJsonObject(
  res: HttpProbeResponse | null,
): Record<string, unknown> | null {
  if (!res || !res.body || !res.body.trim()) return null;
  if (res.contentType.includes("grpc") || res.contentType.includes("html")) {
    return null;
  }
  const trimmed = res.body.trim();
  if (!trimmed.startsWith("{")) return null;
  try {
    const parsed = JSON.parse(trimmed);
    return isPlainObject(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

export interface LuceboxProbeInputs {
  healthRes?: HttpProbeResponse | null;
  modelsRes?: HttpProbeResponse | null;
  metricsRes?: HttpProbeResponse | null;
  modelsJson?: Record<string, unknown> | null;
  processHint?: string | null;
}

function isHtmlResponse(res: HttpProbeResponse | null | undefined): boolean {
  if (!res) return false;
  if (res.contentType && res.contentType.toLowerCase().includes("html")) {
    return true;
  }
  const trimmed = (res.body ?? "").trimStart().toLowerCase();
  return (
    trimmed.startsWith("<!doctype html") ||
    trimmed.startsWith("<html") ||
    trimmed.startsWith("<head") ||
    trimmed.startsWith("<body")
  );
}

export function isValidLuceboxHealthJson(
  json: Record<string, unknown> | null | undefined,
): boolean {
  return Boolean(
    json &&
      typeof json.status === "string" &&
      json.status.trim().toLowerCase() === "ok",
  );
}

export function isValidLuceboxModelsJson(
  json: Record<string, unknown> | null | undefined,
): boolean {
  if (!json || !Array.isArray(json.data)) return false;
  return json.data.every(
    (entry) =>
      isPlainObject(entry) &&
      typeof entry.id === "string" &&
      entry.id.trim().length > 0,
  );
}

function hasLuceboxServerHeader(
  res: HttpProbeResponse | null | undefined,
): boolean {
  return Boolean(
    res &&
      !isHtmlResponse(res) &&
      typeof res.server === "string" &&
      /^LuceboxPrivateAPI\b/i.test(res.server.trim()),
  );
}

function hasLuceboxProxyError(
  res: HttpProbeResponse | null | undefined,
): boolean {
  if (!res || isHtmlResponse(res)) return false;
  const errObj = parseAnyStatusJsonObject(res);
  return Boolean(
    errObj &&
      isPlainObject(errObj.error) &&
      String(errObj.error.type ?? "").toLowerCase() === "lucebox_proxy_error",
  );
}

function hasLuceboxModelsOwner(
  modelsJson: Record<string, unknown> | null | undefined,
): boolean {
  if (!isValidLuceboxModelsJson(modelsJson)) return false;
  return (modelsJson!.data as Record<string, unknown>[]).some(
    (m) => String(m.owned_by ?? "").trim().toLowerCase() === "luce",
  );
}

function isTundraProcess(procLower: string): boolean {
  return (
    procLower === "tundra" ||
    (procLower.startsWith("tundra-") && !procLower.startsWith("tundra-vision")) ||
    procLower.endsWith("/tundra") ||
    procLower.endsWith("/tundra-server")
  );
}

function hasTundraServerHeader(
  res: HttpProbeResponse | null | undefined,
): boolean {
  return Boolean(
    res &&
      !isHtmlResponse(res) &&
      typeof res.server === "string" &&
      /^tundra(?:\b|\/|$)/i.test(res.server.trim()),
  );
}

function isSplashProcess(procLower: string): boolean {
  return (
    procLower === "splash" ||
    procLower.startsWith("splash-") ||
    procLower.endsWith("/splash") ||
    procLower.endsWith("/splash-server")
  );
}

function hasSplashServerHeader(
  res: HttpProbeResponse | null | undefined,
): boolean {
  return Boolean(
    res &&
      !isHtmlResponse(res) &&
      typeof res.server === "string" &&
      /^splash(?:\b|\/|$)/i.test(res.server.trim()),
  );
}

function isSplashStatusJson(
  obj: Record<string, unknown> | null | undefined,
): obj is Record<string, unknown> {
  return Boolean(
    obj &&
      "memory_plan" in obj &&
      "metal" in obj &&
      "schema_version" in obj,
  );
}

function isMtplxProcess(procLower: string): boolean {
  return (
    procLower === "mtplx" ||
    procLower.startsWith("mtplx-") ||
    procLower.endsWith("/mtplx") ||
    procLower.includes("mtplxapp")
  );
}

function isMtplxHealthJson(
  obj: Record<string, unknown> | null | undefined,
): boolean {
  return Boolean(
    obj &&
      (("load_mtp" in obj && "mtp_enabled" in obj) ||
        ("generation_mode" in obj &&
          ("verify_strategy" in obj ||
            "a3b_route_declines" in obj ||
            "available_generation_modes" in obj))),
  );
}

function isMtplxMetricsJson(
  obj: Record<string, unknown> | null | undefined,
): boolean {
  return Boolean(
    obj &&
      "tool_parse_counters" in obj &&
      ("latest" in obj || "recent" in obj),
  );
}

function isMtplxSnapshotJson(
  obj: Record<string, unknown> | null | undefined,
): boolean {
  return Boolean(
    obj &&
      ("lifetime" in obj || "in_flight" in obj || "session_bank" in obj) &&
      ("ts" in obj || "model_id" in obj || "uptime_s" in obj),
  );
}

function sanitizeMtplxModelId(raw: unknown): string | null {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim().replace(/\/+$/, "");
  if (!trimmed || /[\x00-\x1f]/.test(trimmed)) return null;
  if (!/^(?:\/|~\/|\.\.?\/|file:)/.test(trimmed)) return trimmed;
  const cached = /\/models--([^/]+)\/snapshots\//.exec(trimmed);
  return cached ? cached[1].replaceAll("--", "/") : trimmed.split("/").pop() || null;
}

function computeSortedQuantile(sorted: number[], q: number): number | null {
  if (sorted.length === 0) return null;
  if (sorted.length === 1) return sorted[0];
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.min(sorted.length - 1, Math.ceil(pos));
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function isEndpointReachableDestination(
  endpoint: string | null | undefined,
): boolean {
  if (!endpoint) return false;
  try {
    const u = new URL(endpoint);
    if (u.protocol !== "http:" && u.protocol !== "https:") return false;
    return classifyDestinationHost(u.hostname).isReachableDestination;
  } catch {
    return false;
  }
}

export interface LuceboxApiOutcomeInput {
  healthRes?: HttpProbeResponse | null;
  modelsRes?: HttpProbeResponse | null;
  healthJson?: Record<string, unknown> | null;
  modelsJson?: Record<string, unknown> | null;
}

export type LuceboxFailureReason =
  | "unauthorized"
  | "forbidden"
  | "health_http_error"
  | "health_invalid"
  | "models_http_error"
  | "models_invalid"
  | "unrecognized_server"
  | "no_response";

export interface LuceboxApiOutcome {
  apiOk: boolean;
  apiResponded: boolean;
  healthValid: boolean;
  modelsValid: boolean;
  hasLuceboxIdentity: boolean;
  hasProxyError: boolean;
  authRequired: boolean;
  authStatusCode: 401 | 403 | null;
  authStatus: "ok" | "unauthorized" | "forbidden" | "error";
  httpStatus: number | null;
  failureReason: LuceboxFailureReason | null;
  healthStatus: number | null;
  modelsStatus: number | null;
  healthJson: Record<string, unknown> | null;
  modelsJson: Record<string, unknown> | null;
  models: string[];
  contextLength: number | null;
  ownedBy: string | null;
  serverHeader: string | null;
}

/**
 * Single validated outcome path shared by LuceboxCollector polling, parseLucebox,
 * and reachability checks. Requires BOTH `/health` (HTTP 200 with `status: "ok"`)
 * AND `/v1/models` (HTTP 200 with valid non-empty-id model objects) AND a
 * recognizable LuceBox appliance identity (`Server: LuceboxPrivateAPI*`,
 * `error.type === "lucebox_proxy_error"`, or valid model `owned_by === "luce"`).
 */
export function evaluateLuceboxApiOutcome(
  input: LuceboxApiOutcomeInput,
): LuceboxApiOutcome {
  const healthRes = input.healthRes ?? null;
  const modelsRes = input.modelsRes ?? null;
  const healthStatus = healthRes?.status ?? null;
  const modelsStatus = modelsRes?.status ?? null;
  const apiResponded = Boolean(healthRes || modelsRes);

  const healthJson =
    input.healthJson !== undefined
      ? input.healthJson
      : healthRes && healthRes.status === 200 && !isHtmlResponse(healthRes)
        ? safeJsonObject(healthRes)
        : null;
  const modelsJson =
    input.modelsJson !== undefined
      ? input.modelsJson
      : modelsRes && modelsRes.status === 200 && !isHtmlResponse(modelsRes)
        ? safeJsonObject(modelsRes)
        : null;

  // Preserve distinct auth status codes: 401 vs 403 (never collapse 403 -> 401
  // and never label 5xx or non-auth failures as unauthorized/authRequired).
  const authStatusCode: 401 | 403 | null =
    modelsStatus === 401 || modelsStatus === 403
      ? modelsStatus
      : healthStatus === 401 || healthStatus === 403
        ? healthStatus
        : null;
  const authRequired = authStatusCode !== null;

  const healthValid =
    healthRes !== null
      ? healthRes.status === 200 &&
        !isHtmlResponse(healthRes) &&
        isValidLuceboxHealthJson(healthJson)
      : input.healthJson !== undefined && isValidLuceboxHealthJson(healthJson);

  const modelsValid =
    modelsRes !== null
      ? modelsRes.status === 200 &&
        !isHtmlResponse(modelsRes) &&
        isValidLuceboxModelsJson(modelsJson)
      : input.modelsJson !== undefined && isValidLuceboxModelsJson(modelsJson);

  const hasProxyError =
    hasLuceboxProxyError(healthRes) || hasLuceboxProxyError(modelsRes);

  const hasLuceboxIdentity =
    hasLuceboxServerHeader(healthRes) ||
    hasLuceboxServerHeader(modelsRes) ||
    hasProxyError ||
    hasLuceboxModelsOwner(modelsJson);

  const apiOk =
    !authRequired && healthValid && modelsValid && hasLuceboxIdentity;

  const healthNon200 =
    healthStatus !== null && healthStatus !== 200 ? healthStatus : null;
  const modelsNon200 =
    modelsStatus !== null && modelsStatus !== 200 ? modelsStatus : null;

  const httpStatus: number | null =
    authStatusCode ??
    (apiOk
      ? 200
      : healthNon200 ?? modelsNon200 ?? healthStatus ?? modelsStatus);

  let failureReason: LuceboxFailureReason | null = null;
  if (!apiOk) {
    if (authStatusCode === 401) {
      failureReason = "unauthorized";
    } else if (authStatusCode === 403) {
      failureReason = "forbidden";
    } else if (!apiResponded) {
      failureReason = "no_response";
    } else if (healthNon200 !== null) {
      failureReason = "health_http_error";
    } else if (!healthValid) {
      failureReason = "health_invalid";
    } else if (modelsNon200 !== null) {
      failureReason = "models_http_error";
    } else if (!modelsValid) {
      failureReason = "models_invalid";
    } else if (!hasLuceboxIdentity) {
      failureReason = "unrecognized_server";
    }
  }

  const authStatus: "ok" | "unauthorized" | "forbidden" | "error" = apiOk
    ? "ok"
    : authStatusCode === 401
      ? "unauthorized"
      : authStatusCode === 403
        ? "forbidden"
        : "error";

  const data =
    apiOk && modelsValid && Array.isArray(modelsJson?.data)
      ? (modelsJson!.data as Record<string, unknown>[])
      : [];
  const models = data.map((m) => (m.id as string).trim());
  const first = data[0] ?? null;

  const rawCtx =
    first?.context_length ??
    first?.max_context_length ??
    first?.max_model_len ??
    first?.context_window;
  const contextLength =
    typeof rawCtx === "number" && Number.isFinite(rawCtx) ? rawCtx : null;

  const ownedBy =
    typeof first?.owned_by === "string" && first.owned_by.trim()
      ? first.owned_by.trim()
      : null;

  const serverHeader =
    modelsRes?.server?.trim() || healthRes?.server?.trim() || null;

  return {
    apiOk,
    apiResponded,
    healthValid,
    modelsValid,
    hasLuceboxIdentity,
    hasProxyError,
    authRequired,
    authStatusCode,
    authStatus,
    httpStatus,
    failureReason,
    healthStatus,
    modelsStatus,
    healthJson,
    modelsJson,
    models,
    contextLength,
    ownedBy,
    serverHeader,
  };
}

/**
 * Identify a LuceBox inference API (:8081) from response headers, error JSON
 * (even on unauthenticated HTTP 401/403), or `/v1/models` `owned_by === "luce"`.
 * Rejects HTML pages, malformed catalogs (e.g. `{ data: [42] }`), and
 * unrecognized non-JSON 2xx responses.
 */
export function looksLikeLucebox(input: LuceboxProbeInputs): boolean {
  const responses = [input.healthRes, input.modelsRes, input.metricsRes];
  for (const res of responses) {
    if (!res) continue;
    if (isHtmlResponse(res)) continue;
    if (hasLuceboxServerHeader(res)) {
      // On 2xx responses, require recognized JSON rather than HTML/plain-text bodies.
      if (res.status >= 200 && res.status < 300) {
        const obj = safeJsonObject(res);
        if (
          obj &&
          (isValidLuceboxHealthJson(obj) || isValidLuceboxModelsJson(obj))
        ) {
          return true;
        }
        continue;
      }
      return true;
    }
    if (hasLuceboxProxyError(res)) {
      return true;
    }
  }

  const modelsObj = input.modelsJson ?? safeJsonObject(input.modelsRes ?? null);
  if (hasLuceboxModelsOwner(modelsObj)) {
    return true;
  }

  return false;
}

export interface ParseLuceboxOptions {
  engineId: string;
  nodeId: string;
  port: number;
  via: EngineVia;
  healthRes?: HttpProbeResponse | null;
  modelsRes?: HttpProbeResponse | null;
  healthJson?: Record<string, unknown> | null;
  modelsJson?: Record<string, unknown> | null;
  /** Optional precomputed unified validation outcome from evaluateLuceboxApiOutcome. */
  outcome?: LuceboxApiOutcome;
  containerName?: string | null;
  endpoint?: string | null;
  bindAddress?: string | null;
  webUiUrl?: string | null;
  webUiReachable?: boolean;
  /** Optional explicit directHttpReachable override (still clamped false when degraded/loopback/wildcard). */
  directHttpReachable?: boolean;
}

/**
 * Parse a LuceBox inference API (:8081) snapshot using the single validated
 * outcome from `evaluateLuceboxApiOutcome`, with honest nulls for unavailable
 * telemetry (`vramUsedGiB: null`, `deviceMemBytes: null`), distinct 401/403 vs
 * 5xx/unhealthy status handling, and `residentModels` populated only when online
 * with valid `/v1/models` JSON. NEVER embeds any API key.
 */
export function parseLucebox(opts: ParseLuceboxOptions): EngineSnapshot {
  const outcome =
    opts.outcome ??
    evaluateLuceboxApiOutcome({
      healthRes: opts.healthRes,
      modelsRes: opts.modelsRes,
      healthJson: opts.healthJson,
      modelsJson: opts.modelsJson,
    });

  const isOnline = outcome.apiOk;
  const models = isOnline ? outcome.models.slice() : [];
  const residentModels = isOnline ? outcome.models.slice() : [];
  const bindIsLoopback =
    opts.bindAddress !== undefined &&
    opts.bindAddress !== null &&
    classifyDestinationHost(opts.bindAddress).isLoopback;
  const endpointReachable =
    opts.endpoint === undefined
      ? true
      : isEndpointReachableDestination(opts.endpoint);
  const directHttpReachable =
    isOnline &&
    opts.via === "direct" &&
    endpointReachable &&
    !bindIsLoopback &&
    (opts.directHttpReachable ?? true);

  return {
    id: opts.engineId,
    nodeId: opts.nodeId,
    port: opts.port,
    ...(opts.endpoint !== undefined ? { endpoint: opts.endpoint } : {}),
    ...(opts.bindAddress !== undefined
      ? { bindAddress: opts.bindAddress }
      : {}),
    via: opts.via,
    backend: "lucebox",
    version: null,
    role: "standalone",
    peerNodeId: null,
    clusterGroup: null,
    tpSize: null,
    status: isOnline ? "online" : "degraded",
    model: models[0] ?? null,
    models,
    activeModels: [],
    currentlyActiveModels: [],
    residentModels,
    contextLength: isOnline ? outcome.contextLength : null,
    modalities: ["text"],
    vision: null,
    drafter: null,
    parallelSlots: null,
    slots: {
      total: null,
      running: null,
      waiting: null,
      prefilling: null,
      decoding: null,
      idle: null,
    },
    decodeTps: null,
    prefillTps: null,
    cachedPrefillTps: null,
    kvCachePct: null,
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
    promptTokensTotal: null,
    cachedTokensTotal: null,
    outputTokensTotal: null,
    promptIncludesCached: false,
    activeRequests: null,
    vramUsedGiB: null,
    deviceMemBytes: null,
    deviceMemPeakBytes: null,
    uptimeSec: null,
    httpReachable: isOnline,
    directHttpReachable,
    containerName: opts.containerName ?? null,
    extra: {
      authRequired: outcome.authRequired,
      authStatusCode: outcome.authStatusCode,
      authStatus: outcome.authStatus,
      httpStatus: outcome.httpStatus,
      ...(outcome.failureReason !== null
        ? { failureReason: outcome.failureReason }
        : {}),
      ...(outcome.hasProxyError ? { luceboxProxyError: true } : {}),
      webUiUrl: opts.webUiUrl ?? null,
      webUiReachable: opts.webUiReachable === true,
      serverHeader: outcome.serverHeader,
      ownedBy: outcome.ownedBy,
    },
  };
}

export interface LuceServerTokenState {
  lastUnixMs: number;
  tieCountsAtWatermark?: Record<string, number>;
  promptTokensTotal: number;
  outputTokensTotal: number;
  cachedTokensTotal: number;
  hasCached: boolean;
  hasObserved: boolean;
  lastUpdatedAt: number;
}

const MAX_PERF_HISTORY_TIE_KEYS = 256;

function buildLucePerfTieKey(ev: LucePerfHistoryEvent): string {
  if (typeof ev.eventId === "string" && ev.eventId.trim().length > 0) {
    return `id:${ev.eventId.trim()}`;
  }
  return `tok:${ev.promptTokens}:${ev.outputTokens}:${ev.cachedTokens ?? ""}`;
}

function dedupeLucePerfHistoryEvents(
  events: readonly LucePerfHistoryEvent[],
  prevWatermark: number,
  prevTieCounts: Record<string, number>,
): {
  sawNew: boolean;
  addedPrompt: number;
  addedOutput: number;
  addedCached: number;
  sawCached: boolean;
  nextWatermark: number;
  nextTieCounts: Record<string, number>;
} {
  let maxMs = -1;
  for (const ev of events) {
    if (Number.isFinite(ev.unixMs) && ev.unixMs >= 0 && ev.unixMs > maxMs) {
      maxMs = ev.unixMs;
    }
  }
  if (maxMs < 0 || maxMs < prevWatermark) {
    return {
      sawNew: false,
      addedPrompt: 0,
      addedOutput: 0,
      addedCached: 0,
      sawCached: false,
      nextWatermark: prevWatermark,
      nextTieCounts: { ...prevTieCounts },
    };
  }

  let sawNew = false;
  let addedPrompt = 0;
  let addedOutput = 0;
  let addedCached = 0;
  let sawCached = false;

  const seenAtPrevWatermark: Record<string, number> = {};
  const countsAtMaxMs: Record<string, number> = {};
  let maxKeyCount = 0;

  for (const ev of events) {
    if (!Number.isFinite(ev.unixMs) || ev.unixMs < 0) continue;
    const tieKey = buildLucePerfTieKey(ev);

    if (ev.unixMs === maxMs) {
      if (countsAtMaxMs[tieKey] !== undefined || maxKeyCount < MAX_PERF_HISTORY_TIE_KEYS) {
        if (countsAtMaxMs[tieKey] === undefined) maxKeyCount++;
        countsAtMaxMs[tieKey] = (countsAtMaxMs[tieKey] ?? 0) + 1;
      }
    }

    if (ev.unixMs < prevWatermark) continue;

    if (ev.unixMs === prevWatermark) {
      const seenCount = (seenAtPrevWatermark[tieKey] ?? 0) + 1;
      seenAtPrevWatermark[tieKey] = seenCount;
      const alreadyCounted = prevTieCounts[tieKey] ?? 0;
      if (seenCount <= alreadyCounted) continue;
    }

    sawNew = true;
    if (ev.promptTokens > 0) addedPrompt += ev.promptTokens;
    if (ev.outputTokens > 0) addedOutput += ev.outputTokens;
    if (ev.cachedTokens !== null && ev.cachedTokens >= 0) {
      addedCached += ev.cachedTokens;
      sawCached = true;
    }
  }

  let nextWatermark = prevWatermark;
  let nextTieCounts: Record<string, number>;
  if (maxMs > prevWatermark) {
    nextWatermark = maxMs;
    nextTieCounts = countsAtMaxMs;
  } else {
    nextTieCounts = { ...prevTieCounts };
    let totalKeys = Object.keys(nextTieCounts).length;
    for (const [k, count] of Object.entries(countsAtMaxMs)) {
      if (nextTieCounts[k] !== undefined) {
        nextTieCounts[k] = Math.max(nextTieCounts[k], count);
      } else if (totalKeys < MAX_PERF_HISTORY_TIE_KEYS) {
        nextTieCounts[k] = count;
        totalKeys++;
      }
    }
  }

  return {
    sawNew,
    addedPrompt,
    addedOutput,
    addedCached,
    sawCached,
    nextWatermark,
    nextTieCounts,
  };
}

const defaultLuceServerTokenStore = new Map<string, LuceServerTokenState>();

export function resetLuceServerTokenState(key?: string): void {
  if (key) {
    defaultLuceServerTokenStore.delete(key);
  } else {
    defaultLuceServerTokenStore.clear();
  }
}

/**
 * Identify native `luce_server` (e.g. `127.0.0.1:8080` behind LuceBox's LAN
 * proxy) from its `/props` response: `build_info` starting with `"luce-"` or
 * `server.name === "luce-dflash"` (or starting with `"luce-"`).
 * Rejects error payloads like `{"error":"no route /props"}`.
 */
export function isLuceServerProps(
  propsJson: Record<string, unknown> | null | undefined,
): boolean {
  if (!propsJson || !isPlainObject(propsJson)) return false;
  if (
    typeof propsJson.error === "string" &&
    propsJson.error.trim().length > 0
  ) {
    return false;
  }
  const buildInfo =
    typeof propsJson.build_info === "string" ? propsJson.build_info.trim() : "";
  if (/^luce-/i.test(buildInfo)) {
    return true;
  }
  const serverObj = isPlainObject(propsJson.server)
    ? (propsJson.server as Record<string, unknown>)
    : null;
  const serverName =
    typeof serverObj?.name === "string"
      ? serverObj.name.trim().toLowerCase()
      : "";
  if (serverName === "luce-dflash" || serverName.startsWith("luce-")) {
    return true;
  }
  return false;
}

export interface ParseLuceServerOptions {
  engineId: string;
  nodeId: string;
  port: number;
  via: EngineVia;
  propsJson?: Record<string, unknown> | null;
  statusJson?: Record<string, unknown> | null;
  thermalJson?: Record<string, unknown> | null;
  residencyJson?: Record<string, unknown> | null;
  modelsJson?: Record<string, unknown> | null;
  containerName?: string | null;
  endpoint?: string | null;
  bindAddress?: string | null;
  directHttpReachable?: boolean;
  tokenStateStore?: Map<string, LuceServerTokenState>;
  now?: number;
}

/**
 * Parse native `luce_server` telemetry (`/props`, `/status/json`,
 * `/v1/lucebox/thermal`, `/v1/residency`, `/v1/models`) into a rich
 * `EngineSnapshot` with `backend: "lucebox"`, slots, KV-cache %, prefix-cache
 * hits, live vs EMA TPS (`phase` precedence over `active`), residency VRAM/GTT,
 * speculative decoding `accept_rate`, and monotonically deduplicated cumulative
 * token accounting per `(nodeId, port)` using a `unix_ms` watermark.
 */
export function parseLuceServer(opts: ParseLuceServerOptions): EngineSnapshot {
  const now = opts.now ?? Date.now();
  const props = isPlainObject(opts.propsJson) ? opts.propsJson : null;
  const statusJson = isPlainObject(opts.statusJson) ? opts.statusJson : null;
  const thermal = isPlainObject(opts.thermalJson) ? opts.thermalJson : null;
  const residency = isPlainObject(opts.residencyJson)
    ? opts.residencyJson
    : null;
  const modelsJson = isPlainObject(opts.modelsJson) ? opts.modelsJson : null;

  // 1. Models & context length from /v1/models and /props
  const rawModelEntries = Array.isArray(modelsJson?.data)
    ? (modelsJson!.data as unknown[]).filter(isPlainObject)
    : [];
  const models = rawModelEntries
    .map((m) => (typeof m.id === "string" ? m.id.trim() : ""))
    .filter((id) => id.length > 0);
  const firstModelObj = rawModelEntries[0] ?? null;

  if (models.length === 0 && props) {
    const alias =
      typeof props.model_alias === "string" && props.model_alias.trim()
        ? props.model_alias.trim()
        : typeof props.model_path === "string" && props.model_path.trim()
          ? (props.model_path.trim().split(/[\\/]/).pop() ?? "").trim()
          : "";
    if (alias) models.push(alias);
  }
  const primaryModel = models[0] ?? null;

  const defaultGenSettings = isPlainObject(props?.default_generation_settings)
    ? (props!.default_generation_settings as Record<string, unknown>)
    : null;
  const loadObj = isPlainObject(props?.load)
    ? (props!.load as Record<string, unknown>)
    : null;
  const serverObj = isPlainObject(props?.server)
    ? (props!.server as Record<string, unknown>)
    : null;
  const kvCacheObj = isPlainObject(props?.kv_cache)
    ? (props!.kv_cache as Record<string, unknown>)
    : null;

  const rawModelCtx =
    firstModelObj?.context_length ??
    firstModelObj?.max_context_length ??
    firstModelObj?.max_model_len ??
    firstModelObj?.context_window;
  const contextLength =
    finiteNumber(defaultGenSettings?.n_ctx) ??
    finiteNumber(rawModelCtx) ??
    finiteNumber(props?.n_ctx) ??
    null;

  // 2. /props: slots, KV cache %, prefix cache, build_info, speculativeSupported
  const slotsTotal =
    finiteNonNegInt(loadObj?.slots) ?? finiteNonNegInt(props?.total_slots);
  const propsSlotsBusy =
    finiteNonNegInt(loadObj?.slots_busy) ?? finiteNonNegInt(loadObj?.active);
  const propsWaiting =
    finiteNonNegInt(loadObj?.waiting) ?? finiteNonNegInt(loadObj?.queued);

  const kvTokens =
    finiteNumber(props?.kv_tokens) ??
    finiteNumber(loadObj?.kv_tokens) ??
    finiteNumber(kvCacheObj?.kv_tokens) ??
    finiteNumber(kvCacheObj?.total_tokens);
  const kvFreeTokens =
    finiteNumber(props?.kv_free_tokens) ??
    finiteNumber(loadObj?.kv_free_tokens) ??
    finiteNumber(kvCacheObj?.kv_free_tokens) ??
    finiteNumber(kvCacheObj?.free_tokens);
  const kvCachePct =
    kvTokens !== null &&
    kvTokens > 0 &&
    kvFreeTokens !== null &&
    kvFreeTokens >= 0
      ? round1(
          Math.max(0, Math.min(100, ((kvTokens - kvFreeTokens) / kvTokens) * 100)),
        )
      : null;

  // Prefix cache metrics from /props
  const prefixCacheObj = isPlainObject(props?.prefix_cache)
    ? (props!.prefix_cache as Record<string, unknown>)
    : isPlainObject(loadObj?.prefix_cache)
      ? (loadObj!.prefix_cache as Record<string, unknown>)
      : null;
  const prefixCacheHits =
    finiteNumber(prefixCacheObj?.hits) ??
    finiteNumber(props?.prefix_cache_hits) ??
    null;
  const prefixCacheQueries =
    finiteNumber(prefixCacheObj?.queries) ??
    finiteNumber(prefixCacheObj?.lookups) ??
    finiteNumber(props?.prefix_cache_queries) ??
    null;
  const prefixCacheMisses =
    finiteNumber(prefixCacheObj?.misses) ??
    finiteNumber(props?.prefix_cache_misses) ??
    null;
  const rawPrefixHitRate =
    finiteNumber(prefixCacheObj?.hit_rate) ??
    finiteNumber(prefixCacheObj?.hit_pct) ??
    null;

  let prefixCacheHitPct: number | null = null;
  if (rawPrefixHitRate !== null && rawPrefixHitRate >= 0) {
    prefixCacheHitPct = round1(
      Math.min(100, rawPrefixHitRate <= 1 ? rawPrefixHitRate * 100 : rawPrefixHitRate),
    );
  } else if (
    prefixCacheHits !== null &&
    prefixCacheHits >= 0 &&
    prefixCacheQueries !== null &&
    prefixCacheQueries > 0
  ) {
    prefixCacheHitPct = round1(
      Math.min(100, (prefixCacheHits / prefixCacheQueries) * 100),
    );
  } else if (
    prefixCacheHits !== null &&
    prefixCacheHits >= 0 &&
    prefixCacheMisses !== null &&
    prefixCacheHits + prefixCacheMisses > 0
  ) {
    prefixCacheHitPct = round1(
      Math.min(100, (prefixCacheHits / (prefixCacheHits + prefixCacheMisses)) * 100),
    );
  }

  const buildInfo =
    typeof props?.build_info === "string" && props.build_info.trim()
      ? props.build_info.trim()
      : null;
  const serverName =
    typeof serverObj?.name === "string" && serverObj.name.trim()
      ? serverObj.name.trim()
      : null;
  const serverVersion =
    typeof serverObj?.version === "string" && serverObj.version.trim()
      ? serverObj.version.trim()
      : null;

  let speculativeSupported: boolean | null = null;
  if (typeof props?.speculative_supported === "boolean") {
    speculativeSupported = props.speculative_supported;
  } else if (
    isPlainObject(props?.speculative) &&
    typeof (props!.speculative as Record<string, unknown>).supported === "boolean"
  ) {
    speculativeSupported = (props!.speculative as Record<string, unknown>)
      .supported as boolean;
  } else if (typeof serverObj?.speculative === "boolean") {
    speculativeSupported = serverObj.speculative;
  } else if (
    (serverName && serverName.toLowerCase().includes("dflash")) ||
    (buildInfo && buildInfo.toLowerCase().includes("dflash"))
  ) {
    speculativeSupported = true;
  }

  const extra: Record<string, unknown> = {};
  if (buildInfo !== null) extra.buildInfo = buildInfo;
  if (serverName !== null) extra.serverName = serverName;
  if (speculativeSupported !== null) {
    extra.speculativeSupported = speculativeSupported;
  }
  if (prefixCacheHits !== null) {
    extra.prefixCacheHits = Math.round(prefixCacheHits);
  }

  // 3. /v1/lucebox/thermal: live vs EMA TPS, active/queued requests, phase, duty60s
  let thermalActive: number | null = null;
  let thermalQueued: number | null = null;
  let decodeTps: number | null = null;
  let prefillTps: number | null = null;
  let isDecoding = false;
  let isPrefilling = false;

  if (thermal) {
    const active = finiteNumber(thermal.active);
    const queued = finiteNumber(thermal.queued);
    const phase =
      typeof thermal.phase === "string" && thermal.phase.trim()
        ? thermal.phase.trim().toLowerCase()
        : null;
    const decodeTokS = finiteNumber(thermal.decode_tok_s);
    const prefillTokS = finiteNumber(thermal.prefill_tok_s);
    const duty60s = finiteNumber(thermal.duty_60s);
    const queuedPromptTokens = finiteNumber(thermal.queued_prompt_tokens);

    if (active !== null && active >= 0) {
      thermalActive = Math.round(active);
    }
    if (queued !== null && queued >= 0) {
      thermalQueued = Math.round(queued);
    }

    // Explicit `phase` takes precedence over `active`; active === 0 always zeros live TPS.
    const hasActive = active !== null && active > 0;
    isDecoding = hasActive && (phase === "decode" || phase === "mixed");
    isPrefilling = hasActive && (phase === "prefill" || phase === "mixed");

    if (decodeTokS !== null && decodeTokS >= 0) {
      const emaDecode = round1(decodeTokS);
      extra.emaDecodeTps = emaDecode;
      decodeTps = isDecoding ? emaDecode : 0;
    }
    if (prefillTokS !== null && prefillTokS >= 0) {
      const emaPrefill = round1(prefillTokS);
      extra.emaPrefillTps = emaPrefill;
      prefillTps = isPrefilling ? emaPrefill : 0;
    }
    if (phase !== null) {
      extra.phase = phase;
    }
    if (duty60s !== null && duty60s >= 0) {
      extra.duty60s = round3(duty60s);
    }
    if (queuedPromptTokens !== null && queuedPromptTokens >= 0) {
      extra.queuedPromptTokens = Math.round(queuedPromptTokens);
    }
  }

  // 4. /status/json: activeRequests fallback, perf_history accept_rate & deduplicated cumulative tokens
  const statusActive =
    finiteNonNegInt(statusJson?.active_requests) ??
    finiteNonNegInt(statusJson?.active) ??
    finiteNonNegInt(statusJson?.requests_active) ??
    finiteNonNegInt(statusJson?.in_flight) ??
    (Array.isArray(statusJson?.requests) ? statusJson!.requests.length : null);
  const statusQueued =
    finiteNonNegInt(statusJson?.queued_requests) ??
    finiteNonNegInt(statusJson?.queued) ??
    finiteNonNegInt(statusJson?.waiting);
  const uptimeSec =
    finiteNonNegInt(statusJson?.uptime_s) ??
    finiteNonNegInt(statusJson?.uptime_sec) ??
    finiteNonNegInt(statusJson?.uptime) ??
    null;

  const tokenStore = opts.tokenStateStore ?? defaultLuceServerTokenStore;
  const tokenKey = `${opts.nodeId}:${opts.port}`;
  let tokenState = tokenStore.get(tokenKey);

  let specDecodeAcceptRate: number | null = null;
  const rawPerfHistory = Array.isArray(statusJson?.perf_history)
    ? (statusJson!.perf_history as unknown[]).filter(isPlainObject)
    : [];
  const perfHistoryEvents: LucePerfHistoryEvent[] = [];

  if (rawPerfHistory.length > 0) {
    // Sort by unix_ms ascending for deterministic watermark progression and latest-entry selection
    const indexed = rawPerfHistory.map((entry, idx) => {
      const ms =
        finiteNumber(entry.unix_ms) ??
        finiteNumber(entry.ts_ms) ??
        finiteNumber(entry.timestamp_ms);
      return { entry, idx, ms };
    });
    indexed.sort((a, b) => {
      if (a.ms !== null && b.ms !== null && a.ms !== b.ms) {
        return a.ms - b.ms;
      }
      return a.idx - b.idx;
    });

    // Latest entry's accept_rate -> specDecodeAcceptRate (0..100%)
    for (let i = indexed.length - 1; i >= 0; i--) {
      const e = indexed[i].entry;
      const rawAccept =
        finiteNumber(e.accept_rate) ??
        finiteNumber(e.spec_accept_rate) ??
        finiteNumber(e.draft_accept_rate);
      if (rawAccept !== null && rawAccept >= 0) {
        specDecodeAcceptRate = round1(
          Math.max(
            0,
            Math.min(100, rawAccept <= 1 ? rawAccept * 100 : rawAccept),
          ),
        );
        break;
      }
    }

    // Normalize all timestamped completion events for both local preview & persistent TokenStore deduplication
    for (const item of indexed) {
      if (item.ms === null || item.ms < 0) continue;
      const e = item.entry;
      const pTok =
        finiteNumber(e.prompt_tokens) ??
        finiteNumber(e.n_prompt) ??
        finiteNumber(e.input_tokens) ??
        finiteNumber(e.tokens_evaluated);
      const oTok =
        finiteNumber(e.gen_tokens) ??
        finiteNumber(e.output_tokens) ??
        finiteNumber(e.completion_tokens) ??
        finiteNumber(e.n_decoded) ??
        finiteNumber(e.n_predicted) ??
        finiteNumber(e.tokens_predicted);
      const cTok =
        finiteNumber(e.cached_tokens) ??
        finiteNumber(e.prompt_cached_tokens) ??
        finiteNumber(e.cache_n);
      const rawId =
        e.id ?? e.request_id ?? e.req_id ?? e.task_id ?? e.seq;
      const eventId =
        typeof rawId === "string" && rawId.trim().length > 0
          ? rawId.trim()
          : typeof rawId === "number" && Number.isFinite(rawId)
            ? String(rawId)
            : null;
      perfHistoryEvents.push({
        unixMs: Math.round(item.ms),
        promptTokens: pTok !== null && pTok > 0 ? Math.round(pTok) : 0,
        outputTokens: oTok !== null && oTok > 0 ? Math.round(oTok) : 0,
        cachedTokens: cTok !== null && cTok >= 0 ? Math.round(cTok) : null,
        ...(eventId !== null ? { eventId } : {}),
      });
    }

    // Deduplicated monotonic cumulative prompt/output token tracking by unix_ms watermark + same-ms tie counts
    const prevWatermark = tokenState?.lastUnixMs ?? -1;
    const prevTieCounts = tokenState?.tieCountsAtWatermark ?? {};
    const dedup = dedupeLucePerfHistoryEvents(
      perfHistoryEvents,
      prevWatermark,
      prevTieCounts,
    );

    if (dedup.sawNew) {
      if (!tokenState) {
        tokenState = {
          lastUnixMs: dedup.nextWatermark,
          tieCountsAtWatermark: dedup.nextTieCounts,
          promptTokensTotal: dedup.addedPrompt,
          outputTokensTotal: dedup.addedOutput,
          cachedTokensTotal: dedup.addedCached,
          hasCached: dedup.sawCached,
          hasObserved: true,
          lastUpdatedAt: now,
        };
      } else {
        tokenState = {
          lastUnixMs: dedup.nextWatermark,
          tieCountsAtWatermark: dedup.nextTieCounts,
          promptTokensTotal: tokenState.promptTokensTotal + dedup.addedPrompt,
          outputTokensTotal: tokenState.outputTokensTotal + dedup.addedOutput,
          cachedTokensTotal: tokenState.cachedTokensTotal + dedup.addedCached,
          hasCached: tokenState.hasCached || dedup.sawCached,
          hasObserved: true,
          lastUpdatedAt: now,
        };
      }
      tokenStore.set(tokenKey, tokenState);
      if (tokenStore.size > MAX_COUNTER_ENTRIES) {
        pruneBoundedMap(
          tokenStore,
          MAX_COUNTER_ENTRIES,
          (st) => st.lastUpdatedAt,
        );
      }
    } else if (tokenState) {
      tokenState.tieCountsAtWatermark = dedup.nextTieCounts;
      tokenState.lastUpdatedAt = now;
    }
  }

  if (specDecodeAcceptRate !== null) {
    extra.specDecodeAcceptRate = specDecodeAcceptRate;
  }

  const promptTokensTotal = tokenState?.hasObserved
    ? tokenState.promptTokensTotal
    : null;
  const outputTokensTotal = tokenState?.hasObserved
    ? tokenState.outputTokensTotal
    : null;
  const cachedTokensTotal =
    tokenState?.hasObserved && tokenState.hasCached
      ? tokenState.cachedTokensTotal
      : null;

  // 5. /v1/residency: VRAM/GTT used, per-GPU breakdown, and released-state handling
  let vramUsedGiB: number | null = null;
  let deviceMemBytes: number | null = null;
  let isReleased = false;

  if (residency) {
    const rawState =
      typeof residency.state === "string" && residency.state.trim()
        ? residency.state.trim()
        : null;
    const stateLower = rawState ? rawState.toLowerCase() : null;
    if (rawState) {
      extra.residentState = rawState;
    }

    const supported = residency.supported !== false;
    if (!supported) {
      extra.residencySupported = false;
    }

    const gpuRows = Array.isArray(residency.gpus)
      ? (residency.gpus as unknown[]).filter(isPlainObject)
      : null;
    const allGpusReleased =
      gpuRows !== null &&
      gpuRows.length > 0 &&
      gpuRows.every((g) => g.released === true);
    isReleased = stateLower === "released" || allGpusReleased;

    if (supported && gpuRows !== null) {
      const activeGpus = gpuRows.filter(
        (g) =>
          typeof g.bytes === "number" &&
          Number.isFinite(g.bytes) &&
          g.bytes >= 0 &&
          g.released !== true,
      );
      const totalResidentBytes = activeGpus.reduce(
        (sum, g) => sum + (g.bytes as number),
        0,
      );
      vramUsedGiB = round1(totalResidentBytes / GiB);
      deviceMemBytes = Math.round(totalResidentBytes);

      const nonZeroGpus = activeGpus.filter((g) => (g.bytes as number) > 0);
      extra.residentGpuCount = nonZeroGpus.length;
      if (nonZeroGpus.length > 0) {
        extra.residentGpus = nonZeroGpus
          .map((g, idx) => {
            const label =
              typeof g.gpu === "number" && Number.isInteger(g.gpu)
                ? `GPU${g.gpu}`
                : typeof g.gpu === "string" && g.gpu.trim()
                  ? /^gpu/i.test(g.gpu.trim())
                    ? g.gpu.trim()
                    : `GPU${g.gpu.trim()}`
                  : `GPU${idx}`;
            const gib = round1((g.bytes as number) / GiB).toFixed(1);
            return `${label} ${gib} GiB`;
          })
          .join(" · ");
      }
    } else if (!supported) {
      vramUsedGiB = null;
      deviceMemBytes = null;
    }
  }

  // 6. Reconcile active/queued requests, slots, residentModels, and activeModels
  const activeRequests = thermalActive ?? statusActive ?? propsSlotsBusy ?? null;
  const queuedRequests = thermalQueued ?? statusQueued ?? propsWaiting ?? null;
  const slotsRunning = propsSlotsBusy ?? activeRequests;
  const slotsWaiting = propsWaiting ?? queuedRequests;
  const slotsIdle =
    slotsTotal !== null && slotsRunning !== null
      ? Math.max(0, slotsTotal - slotsRunning)
      : null;

  const residentModels = isReleased ? [] : models.slice();
  const isModelActiveNow =
    !isReleased &&
    primaryModel !== null &&
    ((activeRequests ?? 0) > 0 ||
      (decodeTps ?? 0) > 0 ||
      (prefillTps ?? 0) > 0);
  const currentlyActiveModels = isModelActiveNow ? [primaryModel!] : [];
  const activeModels = isModelActiveNow ? [primaryModel!] : [];

  const bindIsLoopback =
    opts.bindAddress !== undefined &&
    opts.bindAddress !== null &&
    classifyDestinationHost(opts.bindAddress).isLoopback;
  const endpointReachable =
    opts.endpoint === undefined
      ? true
      : isEndpointReachableDestination(opts.endpoint);
  const directHttpReachable =
    opts.via === "direct" &&
    endpointReachable &&
    !bindIsLoopback &&
    (opts.directHttpReachable ?? true);

  return {
    id: opts.engineId,
    nodeId: opts.nodeId,
    port: opts.port,
    ...(opts.endpoint !== undefined ? { endpoint: opts.endpoint } : {}),
    ...(opts.bindAddress !== undefined
      ? { bindAddress: opts.bindAddress }
      : {}),
    via: opts.via,
    backend: "lucebox",
    version: buildInfo ?? serverVersion ?? null,
    role: "standalone",
    peerNodeId: null,
    clusterGroup: null,
    tpSize: null,
    status: "online",
    model: primaryModel,
    models,
    activeModels,
    currentlyActiveModels,
    residentModels,
    contextLength,
    modalities: ["text"],
    vision: null,
    drafter:
      speculativeSupported === true || specDecodeAcceptRate !== null
        ? true
        : speculativeSupported === false
          ? false
          : null,
    parallelSlots: slotsTotal,
    slots: {
      total: slotsTotal,
      running: slotsRunning,
      waiting: slotsWaiting,
      prefilling: isPrefilling ? (activeRequests ?? slotsRunning) : null,
      decoding: isDecoding ? (activeRequests ?? slotsRunning) : null,
      idle: slotsIdle,
    },
    decodeTps,
    prefillTps,
    cachedPrefillTps: null,
    kvCachePct,
    kvCacheUsedBytes: null,
    kvCacheTotalBytes: null,
    kvPagesTotal: null,
    kvPagesFree: null,
    kvPagesCached: null,
    prefixCacheHitPct,
    mtpDraftedTotal: null,
    mtpAcceptedTotal: null,
    mtpAcceptPct: specDecodeAcceptRate,
    ttftMedianSec: null,
    ttftP95Sec: null,
    tpotMedianSec: null,
    promptTokensTotal,
    cachedTokensTotal,
    outputTokensTotal,
    promptIncludesCached: true,
    ...(perfHistoryEvents.length > 0 ? { perfHistoryEvents } : {}),
    activeRequests,
    queuedRequests,
    vramUsedGiB,
    deviceMemBytes,
    deviceMemPeakBytes: null,
    uptimeSec,
    httpReachable: true,
    directHttpReachable,
    containerName: opts.containerName ?? null,
    extra,
  };
}

// kaiLLM execs vLLM. Its default served name survives even when the
// listener is just "python". A namespaced alias keeps the model ID visible.
function isKaiLlmAlias(id: unknown): id is string {
  return typeof id === "string" && /^kaillm(?:\/.+)?$/i.test(id);
}

export function isKaiLlmProcess(name: string): boolean {
  return /(?:^|\/)kaillm(?:$|[-\s])/i.test(name);
}

export function isKaiLlmContainer(c: ContainerInfo): boolean {
  return /(?:^|[\s/_-])kaillm(?:$|[\s/:_-])/i.test(`${c.name} ${c.image}`) ||
    /(?:^|[\s/])kaillm\s+serve\b/i.test(c.command);
}

const CONTAINER_PORT_VALUE_FLAGS = new Set([
  "--port",
  "-p",
  "--host-port",
  "--listen-port",
  "--http-port",
  "--api-port",
  "--server-port",
]);

const CONTAINER_BIND_ADDR_FLAGS = new Set([
  "--listen",
  "--bind",
  "--listen-addr",
  "--listen-address",
  "--bind-addr",
  "--bind-address",
  "-b",
]);

function parseStrictPortNumber(raw: string): number | null {
  if (!/^\d{1,5}$/.test(raw)) return null;
  const n = Number(raw);
  return Number.isInteger(n) && n >= 1 && n <= 65535 ? n : null;
}

function parseBindAddrPort(raw: string): number | null {
  // Never match arbitrary URLs (e.g. http://host:8000) or paths.
  if (!raw || raw.includes("://") || raw.includes("/")) return null;
  // Accept <host>:<port>, [ipv6]:<port>, *:<port>, or :<port>.
  const m = /^(?:\[[0-9a-fA-F:.%]+\]|[a-zA-Z0-9._*-]*):(\d{1,5})$/.exec(raw);
  if (!m) return null;
  return parseStrictPortNumber(m[1]);
}

function stripOuterQuotes(s: string): string {
  return s.replace(/^['"]+|['"]+$/g, "");
}

function parsePublishedTcpHostPortMatch(
  portsField: string,
  port: number,
): { hasPublishedMapping: boolean; matchesTcpHostPort: boolean } {
  let hasPublishedMapping = false;
  let matchesTcpHostPort = false;
  for (const rawPart of portsField.split(",")) {
    const part = rawPart.trim();
    if (!part.includes("->")) continue;
    hasPublishedMapping = true;
    const arrowIdx = part.indexOf("->");
    const hostSide = part.slice(0, arrowIdx).trim();
    const containerSide = part.slice(arrowIdx + 2).trim().toLowerCase();
    // Require an explicit TCP port mapping (ignore UDP mappings).
    if (!containerSide.endsWith("/tcp")) continue;
    const m = /(?:^|:)(\d{1,5})(?:-(\d{1,5}))?$/.exec(hostSide);
    if (!m) continue;
    const startPort = parseStrictPortNumber(m[1]);
    const endPort = m[2] ? parseStrictPortNumber(m[2]) : startPort;
    if (
      startPort !== null &&
      endPort !== null &&
      startPort <= endPort &&
      port >= startPort &&
      port <= endPort
    ) {
      matchesTcpHostPort = true;
    }
  }
  return { hasPublishedMapping, matchesTcpHostPort };
}

function extractCommandListenPorts(command: string): number[] {
  if (!command || !command.trim()) return [];
  const rawTokens = command
    .split(/[\s;|&()]+/)
    .map(stripOuterQuotes)
    .filter((t) => t.length > 0);

  const ports: number[] = [];
  for (let i = 0; i < rawTokens.length; i++) {
    const tok = rawTokens[i];
    const eqIdx = tok.indexOf("=");
    if (eqIdx > 0) {
      const flag = tok.slice(0, eqIdx).toLowerCase();
      const val = stripOuterQuotes(tok.slice(eqIdx + 1));
      if (CONTAINER_PORT_VALUE_FLAGS.has(flag)) {
        const p = parseStrictPortNumber(val);
        if (p !== null) ports.push(p);
      } else if (CONTAINER_BIND_ADDR_FLAGS.has(flag)) {
        const p = parseBindAddrPort(val);
        if (p !== null) ports.push(p);
      }
      continue;
    }

    const flag = tok.toLowerCase();
    const nextVal = i + 1 < rawTokens.length ? rawTokens[i + 1] : null;
    if (nextVal !== null && CONTAINER_PORT_VALUE_FLAGS.has(flag)) {
      const p = parseStrictPortNumber(nextVal);
      if (p !== null) {
        ports.push(p);
        i++;
      }
    } else if (nextVal !== null && CONTAINER_BIND_ADDR_FLAGS.has(flag)) {
      const p = parseBindAddrPort(nextVal);
      if (p !== null) {
        ports.push(p);
        i++;
      }
    }
  }
  return ports;
}

function containerPublishesTcpPort(c: ContainerInfo, port: number): boolean {
  if (!isValidPort(port)) return false;
  return parsePublishedTcpHostPortMatch(c.ports, port).matchesTcpHostPort;
}

function containerHasExplicitOtherPort(c: ContainerInfo, port: number): boolean {
  const pub = parsePublishedTcpHostPortMatch(c.ports, port);
  if (pub.hasPublishedMapping) return !pub.matchesTcpHostPort;
  const cmdPorts = extractCommandListenPorts(c.command);
  return cmdPorts.length > 0 && !cmdPorts.includes(port);
}

export function containerOwnsPort(c: ContainerInfo, port: number | null): boolean {
  if (port === null || !isValidPort(port)) return false;
  const pub = parsePublishedTcpHostPortMatch(c.ports, port);
  // A published host port mapping takes precedence over internal --port flags.
  if (pub.hasPublishedMapping) return pub.matchesTcpHostPort;
  return extractCommandListenPorts(c.command).includes(port);
}

function isTundraVisionContainer(c: ContainerInfo): boolean {
  const name = c.name.toLowerCase();
  const image = c.image.toLowerCase();
  const cmd = c.command.toLowerCase();
  return (
    /(?:^|[\s/:_-])tundra-vision(?:$|[\s/:_-])/.test(name) ||
    /(?:^|[\s/:_-])tundra-vision(?:$|[\s/:_-])/.test(image) ||
    /(?:^|[\s/])tundra-vision(?:\s|$)/.test(cmd)
  );
}

function isTundraContainerCommand(command: string): boolean {
  const trimmed = stripOuterQuotes(command.trim());
  if (!trimmed) return false;
  const tokens: string[] = [];
  const tokenRe = /"([^"]+)"|'([^']+)'|([^\s;|&()]+)/g;
  let m: RegExpExecArray | null;
  while ((m = tokenRe.exec(trimmed)) !== null) {
    const tok = (m[1] ?? m[2] ?? m[3] ?? "").trim();
    if (tok) tokens.push(tok);
  }
  if (tokens.length === 0) return false;

  for (let i = 0; i + 1 < tokens.length; i++) {
    const flag = tokens[i].toLowerCase();
    if (flag === "-c" || flag === "-lc") {
      if (isTundraContainerCommand(tokens[i + 1])) return true;
    }
  }

  const argv0 = tokens[0].toLowerCase();
  if (/(?:^|\/)tundra-vision$/.test(argv0)) return false;
  if (/(?:^|\/)tundra-[a-z0-9._-]*tp-probe$/.test(argv0)) return false;
  if (/(?:^|\/)tundra(?:-server|-(?!vision\b)[a-z0-9._-]+)?$/.test(argv0)) {
    return true;
  }
  if (/(?:^|\/)python[0-9.]*$/.test(argv0)) {
    if (/--engine(?:\s+|=)strata(?:\s|$)/i.test(trimmed)) return false;
    if (
      /(?:^|\s)\S*\/tundra\/terminal\/(?:strata|tundra)\.py(?:\s|$)/i.test(
        trimmed,
      ) &&
      /(?:^|\s)serve(?:\s|$)/i.test(trimmed)
    ) {
      return true;
    }
    if (
      /(?:^|\s)serve\.server(?:\s|$)/i.test(trimmed) &&
      (argv0.includes("/tundra/") ||
        /--engine(?:\s+|=)tundra(?:\s|$)/i.test(trimmed))
    ) {
      return true;
    }
  }
  return false;
}

function isTundraContainer(c: ContainerInfo): boolean {
  if (isTundraVisionContainer(c)) return false;
  const name = c.name.toLowerCase();
  const image = c.image.toLowerCase();
  if (
    /(?:^|[\s/:_-])tundra-[a-z0-9._-]*tp-probe(?:$|[\s/:_-])/.test(name) ||
    /(?:^|[\s/:_-])tundra-[a-z0-9._-]*tp-probe(?:$|[\s/:_-])/.test(image)
  ) {
    return false;
  }
  if (
    /(?:^|[\s/:_-])tundra(?:$|[\s/:_.-])/.test(name) ||
    /(?:^|[\s/:_-])tundra(?:$|[\s/:_.-])/.test(image)
  ) {
    return true;
  }
  return isTundraContainerCommand(c.command);
}

/**
 * Verify that a running container matches `backend` before attributing
 * container-derived TP head or slot metadata to an HTTP engine (P1-10, P2-1).
 */
export function containerMatchesBackend(
  c: ContainerInfo,
  backend: EngineBackend,
): boolean {
  const haystack = `${c.name} ${c.image} ${c.command}`.toLowerCase();
  switch (backend) {
    case "tensorfold":
      return /tensorfold|tf-dsv41|\btf-/.test(haystack);
    case "ds41-fast":
      return /ds41|dsv41/.test(haystack);
    case "hyperflare":
      return /hyperflare|helios|(?:^|[\s/:_-])flare(?:$|[\s/:_-])/.test(
        haystack,
      );
    case "vllm":
      return !isKaiLlmContainer(c) && /vllm/.test(haystack);
    case "sglang":
      return /sglang/.test(haystack);
    case "kaillm":
      return isKaiLlmContainer(c);
    case "strata":
      return /strata/.test(haystack);
    case "tundra":
      return isTundraContainer(c);
    case "splash":
      return /(?:^|[\s/:_-])splash(?:-server)?(?:$|[\s/:_-])/.test(haystack);
    case "mtplx":
      return /(?:^|[\s/:_-])mtplx(?:$|[\s/:_-])/.test(haystack);
    case "nemochonk":
      return /nemochonk/.test(haystack);
    case "llama.cpp":
      return /llama/.test(haystack);
    case "ollama":
      return /ollama/.test(haystack);
    case "comfyui":
      return /comfy/.test(haystack);
    default:
      return false;
  }
}

/**
 * Resolve the unique running container that owns `port`, preferring explicit
 * published TCP host mappings (`->`), then explicit command listen/bind port
 * flags (`containerOwnsPort`), and finally (for non-kaiLLM single-inference
 * hosts without conflicting explicit ports) single-container fallback.
 *
 * Uniqueness is ALWAYS checked across all running port owners BEFORE validating
 * `expectedBackend`, so ambiguous multi-container port claims always return
 * `null` regardless of container order (P2-1).
 */
export function resolveUniquePortContainer(
  containers: ContainerInfo[],
  port: number | null,
  expectedBackend?: EngineBackend | null,
): ContainerInfo | null {
  if (port === null || !isValidPort(port)) return null;
  const running = containers.filter((c) => c.state === "running");

  const acceptsBackend = (c: ContainerInfo): boolean =>
    !expectedBackend || containerMatchesBackend(c, expectedBackend);

  // 1a. Prefer explicit published Docker TCP port mappings (`->`).
  const publishedOwners = running.filter((c) =>
    containerPublishesTcpPort(c, port),
  );
  if (publishedOwners.length === 1) {
    return acceptsBackend(publishedOwners[0]) ? publishedOwners[0] : null;
  }
  if (publishedOwners.length > 1) {
    return null; // Reject ambiguous published port claim
  }

  // 1b. Match explicit listen/bind flags on containers without published mappings.
  const commandOwners = running.filter((c) => containerOwnsPort(c, port));
  if (commandOwners.length === 1) {
    return acceptsBackend(commandOwners[0]) ? commandOwners[0] : null;
  }
  if (commandOwners.length > 1) {
    return null; // Reject ambiguous multi-container port claim
  }

  // 2. Fallback: single inference-looking running container without a conflicting explicit port.
  const infCandidates = running.filter(
    (c) =>
      !containerHasExplicitOtherPort(c, port) &&
      !isTundraVisionContainer(c) &&
      (isKaiLlmContainer(c) ||
        isTundraContainer(c) ||
        /tensorfold|vllm|sglang|llama|ollama|dsv41|ds41|muse|hyperflare|flare|strata|nemochonk|\bsplash\b|\bmtplx\b/i.test(
          `${c.name} ${c.image} ${c.command}`,
        )),
  );
  if (infCandidates.length === 1 && !isKaiLlmContainer(infCandidates[0])) {
    return acceptsBackend(infCandidates[0]) ? infCandidates[0] : null;
  }
  return null;
}

const PRIMARY_MODEL_FLAGS = new Set([
  "--model",
  "-m",
  "--model-path",
]);

const AUXILIARY_GGUF_FLAGS = new Set([
  "--draft-model",
  "--mmproj",
  "--mmproj-path",
  "--speculative-model",
  "--tokenizer",
  "--lora",
  "--adapter",
]);

function isGenericKaiLlmModelId(id: string | null | undefined): boolean {
  return typeof id === "string" && id.trim().toLowerCase() === "kaillm";
}

function normalizeGgufFilename(rawPath: string): string | null {
  const cleaned = stripOuterQuotes(rawPath.trim());
  if (!cleaned || !/\.gguf$/i.test(cleaned)) return null;
  const base = cleaned.split(/[\\/]/).pop() ?? "";
  const withoutExt = base.replace(/\.gguf$/i, "");
  const withoutShard = withoutExt.replace(/[-.]\d{3,6}-of-\d{3,6}$/i, "");
  const result = withoutShard.trim();
  return result.length > 0 ? result : null;
}

/**
 * Extract a clean human-readable model name from a `.gguf` argument in a
 * verified `kaillm serve` / `vllm` command line, stripping directory paths,
 * `.gguf` extension, and multi-part shard suffixes (`-00001-of-00002`).
 */
export function extractKaiLlmGgufModelName(
  command: string | null | undefined,
): string | null {
  if (!command || !command.trim()) return null;
  const unwrapped = stripOuterQuotes(command.trim());
  const tokens: string[] = [];
  const tokenRe = /"([^"]+)"|'([^']+)'|([^\s;|&()]+)/g;
  let m: RegExpExecArray | null;
  while ((m = tokenRe.exec(unwrapped)) !== null) {
    const tok = (m[1] ?? m[2] ?? m[3] ?? "").trim();
    if (tok) tokens.push(tok);
  }

  // Unwrap shell wrappers such as `/bin/sh -c 'kaillm serve /models/foo.gguf --port 8000'`
  for (let i = 0; i + 1 < tokens.length; i++) {
    const flag = tokens[i].toLowerCase();
    if (flag === "-c" || flag === "-lc") {
      const nested = extractKaiLlmGgufModelName(tokens[i + 1]);
      if (nested) return nested;
    }
  }

  // 1. Prefer explicit primary model flags (`--model`, `-m`, `--model-path`)
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const eqIdx = tok.indexOf("=");
    if (eqIdx > 0) {
      const flag = tok.slice(0, eqIdx).toLowerCase();
      if (PRIMARY_MODEL_FLAGS.has(flag)) {
        const parsed = normalizeGgufFilename(tok.slice(eqIdx + 1));
        if (parsed) return parsed;
      }
      continue;
    }
    if (PRIMARY_MODEL_FLAGS.has(tok.toLowerCase()) && i + 1 < tokens.length) {
      const parsed = normalizeGgufFilename(tokens[i + 1]);
      if (parsed) return parsed;
      i++;
    }
  }

  // 2. Positional `.gguf` argument (e.g. `kaillm serve <path.gguf>`), skipping auxiliary flags
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const eqIdx = tok.indexOf("=");
    if (eqIdx > 0) continue;
    const lower = tok.toLowerCase();
    if (AUXILIARY_GGUF_FLAGS.has(lower)) {
      i++;
      continue;
    }
    if (tok.startsWith("-")) continue;
    const parsed = normalizeGgufFilename(tok);
    if (parsed) return parsed;
  }

  return null;
}

/**
 * When a `kaillm` engine exposes ONLY the generic default served model ID
 * `"kaillm"` (case-insensitive), replace display/accounting model fields with
 * the extracted GGUF model name while preserving `extra.servedModel`.
 * Never overrides a custom `--served-model-name` or multi-model catalog.
 */
export function applyKaiLlmGgufModelName(
  eng: EngineSnapshot,
  commandOrModel: string | null | undefined,
  options?: { isResolvedName?: boolean },
): boolean {
  if (eng.backend !== "kaillm") return false;
  if (!isGenericKaiLlmModelId(eng.model)) return false;
  if (eng.models.length > 0 && !eng.models.every((m) => isGenericKaiLlmModelId(m))) {
    return false;
  }
  const resolved = options?.isResolvedName
    ? (commandOrModel?.trim() || null)
    : extractKaiLlmGgufModelName(commandOrModel);
  if (!resolved || isGenericKaiLlmModelId(resolved)) return false;

  const servedModel = eng.model!;
  const servedModels =
    eng.models.length > 0 ? eng.models.slice() : [servedModel];
  eng.servedModel = servedModel;
  eng.servedModels = servedModels;
  eng.extra = { ...(eng.extra ?? {}), servedModel };
  eng.model = resolved;
  eng.models = eng.models.map((m) => (isGenericKaiLlmModelId(m) ? resolved : m));
  if (eng.residentModels) {
    eng.residentModels = eng.residentModels.map((m) =>
      isGenericKaiLlmModelId(m) ? resolved : m,
    );
  }
  if (eng.activeModels) {
    eng.activeModels = eng.activeModels.map((m) =>
      isGenericKaiLlmModelId(m) ? resolved : m,
    );
  }
  if (eng.currentlyActiveModels) {
    eng.currentlyActiveModels = eng.currentlyActiveModels.map((m) =>
      isGenericKaiLlmModelId(m) ? resolved : m,
    );
  }
  if (eng.perModelTokens) {
    eng.perModelTokens = eng.perModelTokens.map((mt) =>
      isGenericKaiLlmModelId(mt.model) ? { ...mt, model: resolved } : mt,
    );
  }
  return true;
}

const TUNDRA_PRIMARY_MODEL_FLAGS = new Set([
  "--native",
  "--model",
  "-m",
  "--model-path",
]);

function isAuxiliaryGgufBasename(name: string): boolean {
  const lower = name.trim().toLowerCase();
  return /^(?:mmproj|draft|dflash|cvec|steering|control[-_]?vector|tokenizer|lora|adapter)(?:$|[-_.0-9])/i.test(
    lower,
  );
}

/**
 * Extract a clean human-readable model name from an explicit primary model
 * flag (`--native`, `--model`, `-m`, `--model-path`) in a verified Tundra
 * command line, stripping directory paths, `.gguf` extension, and multi-part
 * shard suffixes (`-00001-of-00002`). Refuses positional/auxiliary `.gguf`
 * arguments such as `--cvec`, `--ple-gguf`, `--draft-model`, or `--mmproj`.
 */
export function extractTundraGgufModelName(
  command: string | null | undefined,
): string | null {
  if (!command || !command.trim()) return null;
  const unwrapped = stripOuterQuotes(command.trim());
  const tokens: string[] = [];
  const tokenRe = /"([^"]+)"|'([^']+)'|([^\s;|&()]+)/g;
  let m: RegExpExecArray | null;
  while ((m = tokenRe.exec(unwrapped)) !== null) {
    const tok = (m[1] ?? m[2] ?? m[3] ?? "").trim();
    if (tok) tokens.push(tok);
  }

  for (let i = 0; i + 1 < tokens.length; i++) {
    const flag = tokens[i].toLowerCase();
    if (flag === "-c" || flag === "-lc") {
      const nested = extractTundraGgufModelName(tokens[i + 1]);
      if (nested) return nested;
    }
  }

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const eqIdx = tok.indexOf("=");
    if (eqIdx > 0) {
      const flag = tok.slice(0, eqIdx).toLowerCase();
      if (TUNDRA_PRIMARY_MODEL_FLAGS.has(flag)) {
        const parsed = normalizeGgufFilename(tok.slice(eqIdx + 1));
        if (parsed && !isAuxiliaryGgufBasename(parsed)) return parsed;
      }
      continue;
    }
    if (TUNDRA_PRIMARY_MODEL_FLAGS.has(tok.toLowerCase()) && i + 1 < tokens.length) {
      const parsed = normalizeGgufFilename(tokens[i + 1]);
      if (parsed && !isAuxiliaryGgufBasename(parsed)) return parsed;
      i++;
    }
  }

  return null;
}

function splitModelTokens(raw: string): string[] {
  return raw
    .trim()
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((tok) => tok.length > 0);
}

function hasOrderedWholeTokens(haystack: string[], needle: string[]): boolean {
  if (needle.length === 0) return false;
  let pos = 0;
  for (const tok of haystack) {
    if (tok === needle[pos]) {
      pos += 1;
      if (pos === needle.length) return true;
    }
  }
  return false;
}

function matchesPrefixAtBoundary(resolved: string, alias: string): boolean {
  const rLower = resolved.trim().toLowerCase();
  const aLower = alias.trim().toLowerCase();
  if (!aLower || !rLower.startsWith(aLower)) return false;
  if (rLower.length === aLower.length) return true;
  return /[^a-z0-9]/.test(rLower[aLower.length]);
}

function isShortTundraAliasForResolved(
  servedModel: string,
  resolved: string,
  family: unknown,
): boolean {
  const s = servedModel.trim();
  const r = resolved.trim();
  if (!s || !r) return false;
  if (isAuxiliaryGgufBasename(r)) return false;
  if (s.toLowerCase() === r.toLowerCase()) return false;
  if (s.length >= r.length) return false;
  const normS = s.toLowerCase().replace(/[^a-z0-9]/g, "");
  if (normS.length < 3) return false;

  if (matchesPrefixAtBoundary(r, s)) {
    return true;
  }

  const rTokens = splitModelTokens(r);
  const sTokens = splitModelTokens(s);
  if (
    sTokens.length > 0 &&
    (sTokens.length >= 2 || sTokens[0].length >= 3) &&
    hasOrderedWholeTokens(rTokens, sTokens)
  ) {
    return true;
  }

  if (typeof family === "string" && family.trim().toLowerCase() === s.toLowerCase()) {
    const fam = family.trim();
    const normFam = fam.toLowerCase().replace(/[^a-z0-9]/g, "");
    if (normFam.length >= 3 && matchesPrefixAtBoundary(r, fam)) {
      return true;
    }
  }
  return false;
}

/**
 * When a `tundra` engine exposes a short config alias (such as `"qwen4"`)
 * while its verified native GPU process/container specifies a more detailed
 * `.gguf` weight filename (such as `"Qwen4-35B-A3B-FROST3.5"`), upgrade the
 * display/accounting model name while preserving the routable API ID in
 * `servedModel` / `servedModels` / `extra.servedModel`.
 */
export function applyTundraGgufModelName(
  eng: EngineSnapshot,
  commandOrModel: string | null | undefined,
  options?: { isResolvedName?: boolean },
): boolean {
  if (eng.backend !== "tundra") return false;
  const servedModel = typeof eng.model === "string" ? eng.model.trim() : "";
  if (!servedModel) return false;
  if (
    eng.models.length > 1 ||
    (eng.models.length === 1 && eng.models[0].trim() !== servedModel)
  ) {
    return false;
  }
  const resolved = options?.isResolvedName
    ? (commandOrModel?.trim() || null)
    : extractTundraGgufModelName(commandOrModel);
  if (!resolved || !isShortTundraAliasForResolved(servedModel, resolved, eng.extra?.family)) {
    return false;
  }

  const servedModels =
    eng.models.length > 0 ? eng.models.slice() : [servedModel];
  eng.servedModel = servedModel;
  eng.servedModels = servedModels;
  eng.extra = { ...(eng.extra ?? {}), servedModel };
  eng.model = resolved;
  eng.models = eng.models.map((m) => (m.trim() === servedModel ? resolved : m));
  if (eng.residentModels) {
    eng.residentModels = eng.residentModels.map((m) =>
      m.trim() === servedModel ? resolved : m,
    );
  }
  if (eng.activeModels) {
    eng.activeModels = eng.activeModels.map((m) =>
      m.trim() === servedModel ? resolved : m,
    );
  }
  if (eng.currentlyActiveModels) {
    eng.currentlyActiveModels = eng.currentlyActiveModels.map((m) =>
      m.trim() === servedModel ? resolved : m,
    );
  }
  if (eng.perModelTokens) {
    eng.perModelTokens = eng.perModelTokens.map((mt) =>
      mt.model.trim() === servedModel ? { ...mt, model: resolved } : mt,
    );
  }
  return true;
}

/**
 * Evict the oldest eligible entries from a bounded Map so at most `maxSize`
 * entries remain (computing excess once before iterating so deletions never
 * shrink the loop bound prematurely).
 */
export function pruneBoundedMap<K, V>(
  map: Map<K, V>,
  maxSize: number,
  getTimestamp: (value: V) => number,
  canDelete: (value: V) => boolean = () => true,
): number {
  const excess = map.size - maxSize;
  if (excess <= 0) return 0;
  const sorted = Array.from(map.entries()).sort(
    (a, b) => getTimestamp(a[1]) - getTimestamp(b[1]),
  );
  let removed = 0;
  for (const [key, value] of sorted) {
    if (removed >= excess) break;
    if (!canDelete(value)) continue;
    map.delete(key);
    removed++;
  }
  return removed;
}

function isPrometheusResponse(res: HttpProbeResponse | null): boolean {
  if (!res || res.status < 200 || res.status >= 300) return false;
  if (!res.body || !res.body.trim()) return false;
  if (
    res.contentType.includes("grpc") ||
    res.contentType.includes("html") ||
    res.contentType.includes("json")
  ) {
    return false;
  }
  return (
    res.contentType.includes("text/plain") ||
    res.contentType.includes("openmetrics") ||
    res.body.includes("# HELP ") ||
    res.body.includes("# TYPE ")
  );
}

function isSafeProbeUrlPath(urlPath: string): boolean {
  return (
    typeof urlPath === "string" &&
    SAFE_URL_PATH_RE.test(urlPath) &&
    !urlPath.includes("'") &&
    !urlPath.includes("..")
  );
}

export interface EngineProbeOptions {
  directHttpGetFn?: typeof directHttpGet;
  /**
   * Optional origin-scoped request headers keyed by exact port. Applied ONLY
   * on direct HTTP requests for `connection: "http"` nodes — never on SSH/local
   * nodes, loopback fallback, or `sshHttpGet`.
   */
  directHeadersByPort?: ReadonlyMap<number, Record<string, string>>;
  signal?: AbortSignal;
}

type AuthStatusCode = 401 | 403;

function toAuthStatusCode(
  status: number | null | undefined,
): AuthStatusCode | null {
  return status === 401 || status === 403 ? status : null;
}

interface ProbeAuthInputs {
  modelsStatus: number | null;
  healthStatus?: number | null;
  metricsStatus?: number | null;
  extraInferenceStatus?: number | null;
  extraTelemetryStatus?: number | null;
}

interface ProbeAuthOutcome {
  /** Non-null when inference API access itself failed auth (401/403 on /v1/models or inference route). */
  inferenceAuthStatus: AuthStatusCode | null;
  /** Non-null when optional telemetry (/metrics, /status, etc.) failed auth while inference access did not. */
  telemetryAuthStatus: AuthStatusCode | null;
  authStatusCode: AuthStatusCode | null;
  authRequired: boolean;
  authScope: "inference" | "telemetry" | null;
}

function evaluateProbeAuthOutcome(input: ProbeAuthInputs): ProbeAuthOutcome {
  const modelsAuth = toAuthStatusCode(input.modelsStatus);
  const healthAuth = toAuthStatusCode(input.healthStatus);
  const metricsAuth = toAuthStatusCode(input.metricsStatus);
  const extraInfAuth = toAuthStatusCode(input.extraInferenceStatus);
  const extraTelAuth = toAuthStatusCode(input.extraTelemetryStatus);
  const modelsSucceeded =
    input.modelsStatus !== null &&
    input.modelsStatus >= 200 &&
    input.modelsStatus < 300;

  const inferenceAuthStatus: AuthStatusCode | null =
    modelsAuth ?? extraInfAuth ?? (!modelsSucceeded ? healthAuth : null);
  const telemetryAuthStatus: AuthStatusCode | null =
    inferenceAuthStatus === null
      ? (metricsAuth ?? extraTelAuth ?? healthAuth)
      : null;
  const authStatusCode = inferenceAuthStatus ?? telemetryAuthStatus;
  const authScope: "inference" | "telemetry" | null =
    inferenceAuthStatus !== null
      ? "inference"
      : telemetryAuthStatus !== null
        ? "telemetry"
        : null;

  return {
    inferenceAuthStatus,
    telemetryAuthStatus,
    authStatusCode,
    authRequired: authStatusCode !== null,
    authScope,
  };
}

function applyProbeAuthOutcome(
  snapshot: EngineSnapshot,
  outcome: ProbeAuthOutcome,
): EngineSnapshot {
  if (!outcome.authRequired || outcome.authStatusCode === null) {
    return snapshot;
  }
  const statusCode = outcome.authStatusCode;
  const authStatus = statusCode === 403 ? "forbidden" : "unauthorized";

  if (outcome.inferenceAuthStatus !== null) {
    // Protected inference access (/v1/models returned 401/403):
    // NEVER report status: "online" or directHttpReachable: true.
    snapshot.status = "degraded";
    snapshot.directHttpReachable = false;
    snapshot.extra = {
      ...(snapshot.extra ?? {}),
      authRequired: true,
      authStatusCode: statusCode,
      authStatus,
      authScope: "inference",
      httpStatus: statusCode,
    };
    return snapshot;
  }

  // Protected optional telemetry only (e.g. /v1/models 200 + /metrics 401/403):
  // Preserve inference availability while honestly surfacing the metrics auth limitation.
  snapshot.extra = {
    ...(snapshot.extra ?? {}),
    authRequired: true,
    authStatusCode: statusCode,
    authStatus,
    authScope: "telemetry",
  };
  return snapshot;
}

export class EngineProbe {
  private nodeGenerations = new Map<string, number>();
  private prevCounters = new Map<string, CounterSnapshot>();
  private vllmCachedSources = new Map<string, VllmCachedSourceRecord>();
  private confirmedKaiLlm = new Map<string, ConfirmedKaiLlmRecord>();
  private luceServerTokens = new Map<string, LuceServerTokenState>();
  private llamaSlotState = new Map<string, LlamaSlotEndpointState>();
  private tensorFoldAuthoritativeCounters = new Map<
    string,
    TensorFoldCounterPresence
  >();
  private modelActivity = new Map<string, Map<string, ModelActivityRecord>>();
  private directBreaker = new Map<string, DirectBreakerState>();
  private globalSemaphore = new AsyncSemaphore(MAX_CONCURRENT_GLOBAL);
  private hostSemaphores = new Map<string, AsyncSemaphore>();
  private lastPruneTs = 0;

  private getNodeGeneration(nodeId: string): number {
    return this.nodeGenerations.get(nodeId) ?? 0;
  }

  private isNodeGenerationCurrent(nodeId: string, gen: number): boolean {
    return this.getNodeGeneration(nodeId) === gen;
  }

  private getHostSemaphore(nodeId: string): AsyncSemaphore {
    let sem = this.hostSemaphores.get(nodeId);
    if (!sem) {
      sem = new AsyncSemaphore(MAX_CONCURRENT_PER_HOST);
      this.hostSemaphores.set(nodeId, sem);
    }
    return sem;
  }

  resetLlamaSlotState(key?: string): void {
    if (key) {
      this.llamaSlotState.delete(key);
    } else {
      this.llamaSlotState.clear();
    }
  }

  removeNode(nodeId: string): void {
    this.nodeGenerations.set(nodeId, this.getNodeGeneration(nodeId) + 1);
    const prefix = `${nodeId}:`;
    for (const k of Array.from(this.prevCounters.keys())) {
      if (k.startsWith(prefix)) this.prevCounters.delete(k);
    }
    for (const k of Array.from(this.vllmCachedSources.keys())) {
      if (k.startsWith(prefix)) this.vllmCachedSources.delete(k);
    }
    for (const k of Array.from(this.confirmedKaiLlm.keys())) {
      if (k.startsWith(prefix)) this.confirmedKaiLlm.delete(k);
    }
    for (const k of Array.from(this.luceServerTokens.keys())) {
      if (k.startsWith(prefix)) this.luceServerTokens.delete(k);
    }
    for (const k of Array.from(this.llamaSlotState.keys())) {
      if (k.startsWith(prefix)) this.llamaSlotState.delete(k);
    }
    for (const k of Array.from(this.tensorFoldAuthoritativeCounters.keys())) {
      if (k.startsWith(prefix)) this.tensorFoldAuthoritativeCounters.delete(k);
    }
    for (const k of Array.from(this.modelActivity.keys())) {
      if (k.startsWith(prefix)) this.modelActivity.delete(k);
    }
    for (const k of Array.from(this.directBreaker.keys())) {
      if (k.startsWith(prefix)) this.directBreaker.delete(k);
    }
    const sem = this.hostSemaphores.get(nodeId);
    if (sem && sem.isIdle()) {
      this.hostSemaphores.delete(nodeId);
    }
  }

  private pruneCaches(now: number): void {
    if (now - this.lastPruneTs < 60_000) return;
    this.lastPruneTs = now;

    // 1. Prune prevCounters by TTL & cap
    for (const [k, snap] of this.prevCounters.entries()) {
      if (now - snap.ts > PROBE_STATE_TTL_MS) {
        this.prevCounters.delete(k);
      }
    }
    pruneBoundedMap(this.prevCounters, MAX_COUNTER_ENTRIES, (snap) => snap.ts);

    // 1b. Prune vllmCachedSources by TTL & cap
    for (const [k, rec] of this.vllmCachedSources.entries()) {
      if (now - rec.lastObservedAt > PROBE_STATE_TTL_MS) {
        this.vllmCachedSources.delete(k);
      }
    }
    pruneBoundedMap(
      this.vllmCachedSources,
      MAX_COUNTER_ENTRIES,
      (rec) => rec.lastObservedAt,
    );

    // 1c. Prune confirmedKaiLlm by grace window & cap
    for (const [k, rec] of this.confirmedKaiLlm.entries()) {
      if (now - rec.confirmedAt > KAILLM_CONTAINER_GRACE_MS) {
        this.confirmedKaiLlm.delete(k);
      }
    }
    pruneBoundedMap(
      this.confirmedKaiLlm,
      MAX_COUNTER_ENTRIES,
      (rec) => rec.confirmedAt,
    );

    // 1d. Prune luceServerTokens by TTL & cap
    for (const [k, st] of this.luceServerTokens.entries()) {
      if (now - st.lastUpdatedAt > PROBE_STATE_TTL_MS) {
        this.luceServerTokens.delete(k);
      }
    }
    pruneBoundedMap(
      this.luceServerTokens,
      MAX_COUNTER_ENTRIES,
      (st) => st.lastUpdatedAt,
    );

    // 1e. Prune llamaSlotState by TTL & cap
    for (const [k, st] of this.llamaSlotState.entries()) {
      if (now - st.lastTs > PROBE_STATE_TTL_MS) {
        this.llamaSlotState.delete(k);
      }
    }
    pruneBoundedMap(
      this.llamaSlotState,
      MAX_COUNTER_ENTRIES,
      (st) => st.lastTs,
    );

    // 1f. Prune tensorFoldAuthoritativeCounters by TTL & cap
    for (const [k, st] of this.tensorFoldAuthoritativeCounters.entries()) {
      if (now - st.lastSeenAt > PROBE_STATE_TTL_MS) {
        this.tensorFoldAuthoritativeCounters.delete(k);
      }
    }
    pruneBoundedMap(
      this.tensorFoldAuthoritativeCounters,
      MAX_COUNTER_ENTRIES,
      (st) => st.lastSeenAt,
    );

    // 2. Prune directBreaker by TTL & cap
    for (const [k, st] of this.directBreaker.entries()) {
      if (now - st.lastTouchedAt > PROBE_STATE_TTL_MS && !st.halfOpenInFlight) {
        this.directBreaker.delete(k);
      }
    }
    pruneBoundedMap(
      this.directBreaker,
      MAX_BREAKER_ENTRIES,
      (st) => st.lastTouchedAt,
      (st) => !st.halfOpenInFlight,
    );

    // 3. Prune modelActivity by TTL & caps
    for (const [engineId, map] of this.modelActivity.entries()) {
      for (const [model, rec] of map.entries()) {
        if (now - rec.lastObservedAt > PROBE_STATE_TTL_MS) {
          map.delete(model);
        }
      }
      pruneBoundedMap(map, MAX_MODELS_PER_ENGINE, (rec) => rec.lastObservedAt);
      if (map.size === 0) {
        this.modelActivity.delete(engineId);
      }
    }
    pruneBoundedMap(this.modelActivity, MAX_ACTIVITY_ENGINES, (map) => {
      let newest = 0;
      for (const rec of map.values()) {
        if (rec.lastObservedAt > newest) newest = rec.lastObservedAt;
      }
      return newest;
    });

    // 4. Prune idle host semaphores if map grows large
    if (this.hostSemaphores.size > 64) {
      for (const [nodeId, sem] of this.hostSemaphores.entries()) {
        if (sem.isIdle()) {
          this.hostSemaphores.delete(nodeId);
        }
      }
    }
  }

  private getEngineModelActivity(
    engineId: string,
  ): Map<string, ModelActivityRecord> {
    let map = this.modelActivity.get(engineId);
    if (!map) {
      map = new Map<string, ModelActivityRecord>();
      this.modelActivity.set(engineId, map);
    }
    return map;
  }

  /**
   * Collect per-model activity signals from Prometheus metrics that carry a
   * `model_name` or `model` label (vLLM, SGLang, or labeled mlx-serve).
   */
  private extractPromPerModelActivity(
    engineId: string,
    prom: PromRegistry | null,
    metricNames: {
      running: string[];
      waiting: string[];
      genTokens: string[];
      promptTokens: string[];
      cachedTokens?: string[];
      liveKvBytes?: string[];
    },
    candidateModels: string[],
    now: number,
  ): {
    activeModels: string[];
    currentlyActiveModels: string[];
    mostRecentModel: string | null;
    kvBytesByModel: Map<string, number>;
  } {
    const kvBytesByModel = new Map<string, number>();
    if (!prom) {
      return {
        activeModels: [],
        currentlyActiveModels: [],
        mostRecentModel: null,
        kvBytesByModel,
      };
    }

    const runningByModel = new Map<string, number>();
    const waitingByModel = new Map<string, number>();
    const genByModel = new Map<string, number>();
    const promptByModel = new Map<string, number>();
    const cachedByModel = new Map<string, number>();

    const sumByLabel = (names: string[], out: Map<string, number>) => {
      for (const name of names) {
        const samples = prom.getAll(name);
        if (samples.length === 0) continue;
        let sawModel = false;
        for (const s of samples) {
          const m = s.labels["model_name"] || s.labels["model"];
          if (!m || !Number.isFinite(s.value)) continue;
          sawModel = true;
          out.set(m, (out.get(m) ?? 0) + s.value);
        }
        if (sawModel) break;
      }
    };

    sumByLabel(metricNames.running, runningByModel);
    sumByLabel(metricNames.waiting, waitingByModel);
    sumByLabel(metricNames.genTokens, genByModel);
    sumByLabel(metricNames.promptTokens, promptByModel);
    if (metricNames.cachedTokens) {
      sumByLabel(metricNames.cachedTokens, cachedByModel);
    }
    if (metricNames.liveKvBytes) {
      sumByLabel(metricNames.liveKvBytes, kvBytesByModel);
    }

    const allLabeled = new Set<string>([
      ...runningByModel.keys(),
      ...waitingByModel.keys(),
      ...genByModel.keys(),
      ...promptByModel.keys(),
      ...cachedByModel.keys(),
      ...kvBytesByModel.keys(),
    ]);
    if (allLabeled.size === 0) {
      return {
        activeModels: [],
        currentlyActiveModels: [],
        mostRecentModel: null,
        kvBytesByModel,
      };
    }

    const actMap = this.getEngineModelActivity(engineId);
    const nowActive: Array<{ model: string; running: number; tps: number }> = [];

    for (const model of allLabeled) {
      const prev = actMap.get(model);
      const run = (runningByModel.get(model) ?? 0) + (waitingByModel.get(model) ?? 0);
      const gen = genByModel.get(model) ?? null;
      const prm = promptByModel.get(model) ?? null;
      const cch = cachedByModel.get(model) ?? null;

      let tps = 0;
      let tokenDelta = false;
      if (prev && now > prev.lastObservedAt) {
        const dtSec = (now - prev.lastObservedAt) / 1000;
        if (dtSec >= 0.25 && dtSec <= 120) {
          if (gen !== null && prev.lastGenTokens !== null && gen > prev.lastGenTokens) {
            tps = round1((gen - prev.lastGenTokens) / dtSec);
            tokenDelta = true;
          }
          if (prm !== null && prev.lastPromptTokens !== null && prm > prev.lastPromptTokens) {
            tokenDelta = true;
          }
          if (
            cch !== null &&
            prev.lastCachedTokens !== null &&
            prev.lastCachedTokens !== undefined &&
            cch > prev.lastCachedTokens
          ) {
            tokenDelta = true;
          }
        }
      }

      const isActiveNow = run > 0 || tokenDelta;
      const nextRec: ModelActivityRecord = {
        lastActiveAt: isActiveNow ? now : (prev?.lastActiveAt ?? 0),
        lastObservedAt: now,
        lastGenTokens: gen,
        lastPromptTokens: prm,
        lastCachedTokens: cch,
        lastAccessSec: prev?.lastAccessSec ?? null,
        liveTps: isActiveNow ? tps : 0,
        runningReqs: run,
      };
      actMap.set(model, nextRec);

      if (isActiveNow) {
        nowActive.push({ model, running: run, tps });
      }
    }

    if (nowActive.length > 0) {
      nowActive.sort(
        (a, b) =>
          b.running - a.running ||
          b.tps - a.tps ||
          (kvBytesByModel.get(b.model) ?? 0) - (kvBytesByModel.get(a.model) ?? 0),
      );
      const current = nowActive.map((x) => x.model);
      return {
        activeModels: current,
        currentlyActiveModels: current,
        mostRecentModel: nowActive[0].model,
        kvBytesByModel,
      };
    }

    const allowed = candidateModels.length > 0 ? new Set(candidateModels) : null;
    const recentActive: Array<{ model: string; lastActiveAt: number }> = [];
    let bestRecent: { model: string; lastActiveAt: number } | null = null;
    for (const [model, rec] of actMap.entries()) {
      if (allowed && !allowed.has(model)) continue;
      if (rec.lastActiveAt > 0) {
        if (!bestRecent || rec.lastActiveAt > bestRecent.lastActiveAt) {
          bestRecent = { model, lastActiveAt: rec.lastActiveAt };
        }
        if (now - rec.lastActiveAt <= RECENT_ACTIVE_WINDOW_MS) {
          recentActive.push({ model, lastActiveAt: rec.lastActiveAt });
        }
      }
    }
    recentActive.sort((a, b) => b.lastActiveAt - a.lastActiveAt);

    return {
      activeModels: recentActive.map((x) => x.model),
      currentlyActiveModels: [],
      mostRecentModel: bestRecent?.model ?? null,
      kvBytesByModel,
    };
  }

  /**
   * Decide which listening ports on a node look like inference engines,
   * prioritized and capped to MAX_CANDIDATE_PORTS (H8).
   */
  discoverTargets(
    node: NodeConfig,
    listeningPorts: ListeningPort[],
  ): ProbeTarget[] {
    // On `http-endpoint` nodes, all candidate ports come from explicit user config
    // (`apiPort`/`llmPorts`/`extraPorts`), so static SSH-discovery `IGNORED_PORTS`
    // (e.g. 80, 3000, 5000, 7000) must not silently drop them; still honor `node.ignoredPorts`.
    const ignored = new Set<number>(
      node.platform === "http-endpoint" ? [] : IGNORED_PORTS,
    );
    for (const p of node.ignoredPorts ?? []) {
      if (isValidPort(p)) ignored.add(p);
    }

    const explicitPorts = new Set<number>();
    for (const p of [...(node.llmPorts ?? []), ...(node.extraPorts ?? [])]) {
      if (isValidPort(p) && !ignored.has(p)) {
        explicitPorts.add(p);
      }
    }

    const byPort = new Map<number, ProbeTarget>();
    const excludedProxyPorts = new Set<number>();

    for (const lp of listeningPorts) {
      if (!isValidPort(lp.port) || ignored.has(lp.port)) continue;
      const procLower = (lp.process ?? "").toLowerCase();
      if (procLower.includes("litellm")) {
        excludedProxyPorts.add(lp.port);
        continue;
      }
      if (IGNORED_PROCESS_HINTS.some((h) => procLower.includes(h))) continue;
      const matchesHint = ENGINE_PROCESS_HINTS.some((h) =>
        procLower.includes(h),
      );
      const isKnownPort = KNOWN_ENGINE_PORTS.has(lp.port);
      const isExplicit = explicitPorts.has(lp.port);
      if (!isExplicit && !isKnownPort && !matchesHint) continue;
      if (lp.port >= 32768 && !isKnownPort && !isExplicit) continue;

      const normBind = normalizeBindAddress(lp.bind)?.toLowerCase() ?? null;
      const isLoopback = isLoopbackBind(normBind);
      const loopbackHost = isLoopback
        ? normBind === "localhost"
          ? "127.0.0.1"
          : normBind
        : normBind === "::"
          ? "::1"
          : null;

      const priority = isExplicit ? 3 : matchesHint ? 2 : 1;
      const validPid =
        typeof lp.pid === "number" && Number.isInteger(lp.pid) && lp.pid > 0
          ? lp.pid
          : null;
      const existing = byPort.get(lp.port);
      if (!existing) {
        byPort.set(lp.port, {
          port: lp.port,
          loopbackOnly: isLoopback,
          loopbackHost,
          processHint: lp.process,
          pids: validPid !== null ? [validPid] : [],
          priority,
        });
      } else {
        if (!isLoopback) {
          existing.loopbackOnly = false;
          if (normBind === "0.0.0.0" || normBind === "*") {
            existing.loopbackHost = "127.0.0.1";
          }
        } else if (existing.loopbackHost === null) {
          existing.loopbackHost = loopbackHost;
        } else if (existing.loopbackHost === "::1" && loopbackHost === "127.0.0.1") {
          // Both ::1 and 127.0.0.1 are bound on the same port
          existing.loopbackHost = "127.0.0.1";
        }
        if (!existing.processHint && lp.process) {
          existing.processHint = lp.process;
        }
        if (validPid !== null && !existing.pids.includes(validPid)) {
          existing.pids.push(validPid);
        }
        if (priority > existing.priority) {
          existing.priority = priority;
        }
      }
    }

    for (const port of excludedProxyPorts) {
      byPort.delete(port);
    }

    for (const port of explicitPorts) {
      if (byPort.has(port) || excludedProxyPorts.has(port)) continue;
      byPort.set(port, {
        port,
        loopbackOnly: false,
        loopbackHost: null,
        processHint: null,
        pids: [],
        priority: 3,
      });
    }

    return Array.from(byPort.values())
      .sort((a, b) => b.priority - a.priority || a.port - b.port)
      .slice(0, MAX_CANDIDATE_PORTS);
  }

  async probeNodeEngines(
    node: NodeConfig,
    directHost: string | null,
    listeningPorts: ListeningPort[],
    containers: ContainerInfo[],
    reachableHost?: string | null,
    options?: EngineProbeOptions,
  ): Promise<EngineSnapshot[]> {
    const now = Date.now();
    this.pruneCaches(now);
    const probeGen = this.getNodeGeneration(node.id);
    const isSuperseded = () =>
      Boolean(options?.signal?.aborted) ||
      !this.isNodeGenerationCurrent(node.id, probeGen);

    const targets = this.discoverTargets(node, listeningPorts);
    if (targets.length === 0 || isSuperseded()) return [];

    const validDirectHost = safeNormalizeHost(directHost);
    const endpointHost =
      reachableHost ??
      node.lanIp ??
      node.tailscaleIp ??
      validDirectHost ??
      node.host;
    const isLocalNode = Boolean(node.isLocal || node.connection === "local");
    const validEndpointHost = safeNormalizeHost(endpointHost);
    const probeDirectHost =
      isLocalNode && validEndpointHost && !isLoopbackBind(validEndpointHost)
        ? validEndpointHost
        : validDirectHost;

    const deadlineMs = now + NODE_DISCOVERY_DEADLINE_MS;
    const hostSem = this.getHostSemaphore(node.id);

    const settled = await Promise.allSettled(
      targets.map(async (target) => {
        if (Date.now() >= deadlineMs || isSuperseded()) return null;
        return hostSem.run(() =>
          this.globalSemaphore.run(async () => {
            if (Date.now() >= deadlineMs || isSuperseded()) return null;
            const probed = await this.probePort(
              node,
              probeDirectHost,
              target,
              containers,
              deadlineMs,
              options,
              probeGen,
            );
            if (!probed || isSuperseded()) return null;
            const { engine, directNonLoopbackHosts } = probed;
            const { bindAddress, endpoint } = resolveListeningEndpoint(
              engine.port,
              listeningPorts,
              endpointHost,
            );
            engine.bindAddress = bindAddress;
            // P1-4: Never synthesize a reachable endpoint URL for process-only unreachable ports
            if (engine.httpReachable === false) {
              if (engine.backend !== "lucebox") {
                engine.endpoint = null;
              } else {
                engine.endpoint = endpoint;
              }
              engine.directHttpReachable = false;
              engine.status = "degraded";
            } else {
              engine.endpoint = endpoint;
              // P1-6 & P1 #2: Set directHttpReachable=true ONLY when a direct HTTP probe
              // against the advertised non-loopback endpoint host succeeded AND inference is
              // neither degraded/offline nor auth-gated for inference access.
              const inferenceAuthBlocked =
                engine.extra?.authScope === "inference" ||
                (engine.extra?.authRequired === true &&
                  engine.extra?.authScope !== "telemetry") ||
                (engine.extra?.authProtected === true &&
                  engine.extra?.authScope !== "telemetry");
              let directOk = false;
              if (
                engine.httpReachable === true &&
                engine.status !== "degraded" &&
                engine.status !== "offline" &&
                !inferenceAuthBlocked &&
                engine.via === "direct" &&
                !target.loopbackOnly &&
                typeof endpoint === "string" &&
                endpoint.length > 0
              ) {
                try {
                  const u = new URL(endpoint);
                  const epHost = canonicalizeReachableHost(u.hostname);
                  if (
                    (u.protocol === "http:" || u.protocol === "https:") &&
                    epHost.length > 0 &&
                    classifyDestinationHost(epHost).isReachableDestination &&
                    directNonLoopbackHosts.has(epHost)
                  ) {
                    directOk = true;
                  }
                } catch {
                  directOk = false;
                }
              }
              engine.directHttpReachable = directOk;
            }
            return engine;
          }),
        );
      }),
    );

    if (isSuperseded()) return [];

    const engines: EngineSnapshot[] = [];
    for (const item of settled) {
      if (item.status === "fulfilled" && item.value !== null) {
        engines.push(item.value);
      } else if (item.status === "rejected") {
        console.warn(
          `[engineProbe] Port probe error on '${node.id}':`,
          item.reason instanceof Error ? item.reason.message : item.reason,
        );
      }
    }

    // On SSH-monitored LuceBox appliances, native `luce_server` (:8080) returns
    // full unauthenticated telemetry while `LuceboxPrivateAPI` (:8081) sits in
    // front of it as an auth-gated reverse proxy (returning 401/403 to generic
    // unauthenticated probes). When at least one native `luce_server` engine is
    // online on the same node, suppress the redundant degraded 401/403 proxy
    // entry and attach its proxy endpoint to the healthy native engine instead.
    const healthyLuceServers = engines.filter((e) => {
      if (e.backend !== "lucebox" || e.status !== "online" || !e.extra) {
        return false;
      }
      const buildInfo =
        typeof e.extra.buildInfo === "string" ? e.extra.buildInfo.trim() : "";
      const serverName =
        typeof e.extra.serverName === "string"
          ? e.extra.serverName.trim().toLowerCase()
          : "";
      return (
        /^luce-/i.test(buildInfo) ||
        serverName === "luce-dflash" ||
        serverName.startsWith("luce-")
      );
    });

    if (healthyLuceServers.length > 0) {
      const healthyPorts = new Set(healthyLuceServers.map((e) => e.port));
      const suppressedProxyEndpoints: string[] = [];
      const filtered: EngineSnapshot[] = [];
      for (const engine of engines) {
        const isRedundantUnauthProxy =
          engine.backend === "lucebox" &&
          engine.status !== "online" &&
          !healthyPorts.has(engine.port) &&
          engine.extra?.authRequired === true &&
          (engine.extra?.authStatusCode === 401 ||
            engine.extra?.authStatusCode === 403) &&
          ((typeof engine.extra?.serverHeader === "string" &&
            /^LuceboxPrivateAPI\b/i.test(engine.extra.serverHeader.trim())) ||
            engine.extra?.luceboxProxyError === true);
        if (isRedundantUnauthProxy) {
          if (typeof engine.endpoint === "string" && engine.endpoint.length > 0) {
            suppressedProxyEndpoints.push(engine.endpoint);
          }
          continue;
        }
        filtered.push(engine);
      }
      if (suppressedProxyEndpoints.length > 0) {
        const proxyEndpoint = suppressedProxyEndpoints[0];
        for (const srv of healthyLuceServers) {
          srv.extra = {
            ...(srv.extra ?? {}),
            proxyEndpoint,
          };
        }
      }
      return filtered;
    }

    return engines;
  }

  private async fetchEndpoint(
    node: NodeConfig,
    directHost: string | null,
    target: ProbeTarget,
    urlPath: string,
    deadlineMs: number,
    options?: EngineProbeOptions,
    probeGen: number = this.getNodeGeneration(node.id),
  ): Promise<{
    res: HttpProbeResponse | null;
    via: EngineVia;
    directHostProbed: string | null;
  }> {
    const isGenCurrent = () => this.isNodeGenerationCurrent(node.id, probeGen);
    const isAbortedOrStale = () =>
      Boolean(options?.signal?.aborted) || !isGenCurrent();

    const remainingMs = deadlineMs - Date.now();
    if (remainingMs < 300 || isAbortedOrStale()) {
      return { res: null, via: "direct", directHostProbed: null };
    }
    if (!isValidPort(target.port) || !isSafeProbeUrlPath(urlPath)) {
      return { res: null, via: "direct", directHostProbed: null };
    }

    const reqTimeoutMs = Math.min(1800, remainingMs);
    const isLocalNode = Boolean(node.isLocal || node.connection === "local");
    const isHttpOnlyNode = node.connection === "http";
    const httpGet = options?.directHttpGetFn ?? directHttpGet;
    const preferredLoopback = target.loopbackHost ?? "127.0.0.1";

    const now = Date.now();
    const key = `${node.id}:${target.port}`;
    const existingBreaker = this.directBreaker.get(key);
    const breaker: DirectBreakerState = existingBreaker ?? {
      failures: 0,
      openUntil: 0,
      halfOpenInFlight: false,
      lastTouchedAt: now,
    };
    if (existingBreaker && !isAbortedOrStale()) {
      existingBreaker.lastTouchedAt = now;
    }

    const isBreakerOpen = breaker.openUntil > 0 && now < breaker.openUntil;
    const isHalfOpenReady =
      breaker.openUntil > 0 && now >= breaker.openUntil && !breaker.halfOpenInFlight;
    const normalizedDirectHost = safeNormalizeHost(directHost);
    if (
      normalizedDirectHost !== null &&
      classifyDestinationHost(normalizedDirectHost).isWildcard
    ) {
      return { res: null, via: "direct", directHostProbed: null };
    }

    // Security & reliability: HTTP-only nodes have NO SSH fallback and use
    // `HttpInferenceCollector`'s `HostBackoff` for retries. Bypass `directBreaker`
    // completely so a single offline poll never triggers a 60s breaker blackout
    // or half-open `Promise.all` starvation of sibling `/v1/models` & `/metrics` calls.
    if (isHttpOnlyNode) {
      if (normalizedDirectHost === null) {
        return { res: null, via: "direct", directHostProbed: null };
      }
      // Security: generic EngineProbe requests never read NodeConfig.apiKey.
      // Only explicit per-port headers passed by HttpInferenceCollector for
      // `connection: "http"` nodes are forwarded to their exact origin port.
      const directHeaders = options?.directHeadersByPort?.get(target.port);
      try {
        const res = await httpGet(
          normalizedDirectHost,
          target.port,
          urlPath,
          reqTimeoutMs,
          directHeaders,
          options?.signal,
        );
        if (isAbortedOrStale()) {
          return { res: null, via: "direct", directHostProbed: null };
        }
        return {
          res,
          via: "direct",
          directHostProbed: res ? normalizedDirectHost : null,
        };
      } catch {
        return { res: null, via: "direct", directHostProbed: null };
      }
    }

    const canDirectNonLoopback =
      !target.loopbackOnly &&
      normalizedDirectHost !== null &&
      !isLoopbackBind(normalizedDirectHost) &&
      !isBreakerOpen &&
      (breaker.openUntil === 0 || isHalfOpenReady);

    const recordDirectFailure = () => {
      if (isAbortedOrStale()) {
        halfOpenOwned = false;
        return;
      }
      const ts = Date.now();
      const live = this.directBreaker.get(key) ?? breaker;
      live.failures += 1;
      live.halfOpenInFlight = false;
      live.lastTouchedAt = ts;
      if (isHalfOpenReady || live.failures >= DIRECT_BREAKER_THRESHOLD) {
        live.openUntil = ts + DIRECT_BREAKER_COOLDOWN_MS;
      }
      this.directBreaker.set(key, live);
      halfOpenOwned = false;
    };

    const resetDirectBreaker = () => {
      if (isAbortedOrStale()) {
        halfOpenOwned = false;
        return;
      }
      const ts = Date.now();
      const live = this.directBreaker.get(key) ?? breaker;
      live.failures = 0;
      live.openUntil = 0;
      live.halfOpenInFlight = false;
      live.lastTouchedAt = ts;
      this.directBreaker.set(key, live);
      halfOpenOwned = false;
    };

    let halfOpenOwned = false;
    let refused = false;

    try {
      if (canDirectNonLoopback) {
        if (isAbortedOrStale()) {
          return { res: null, via: "direct", directHostProbed: null };
        }
        if (isHalfOpenReady) {
          breaker.halfOpenInFlight = true;
          this.directBreaker.set(key, breaker);
          halfOpenOwned = true;
        }
        try {
          const directTimeoutMs = isLocalNode
            ? Math.min(800, reqTimeoutMs)
            : reqTimeoutMs;
          const res = await httpGet(
            normalizedDirectHost,
            target.port,
            urlPath,
            directTimeoutMs,
            undefined,
            options?.signal,
            () => {
              refused = Date.now() - now <= DIRECT_REFUSAL_MAX_MS;
            },
          );
          if (isAbortedOrStale()) {
            return { res: null, via: "direct", directHostProbed: null };
          }
          if (res) {
            resetDirectBreaker();
            return {
              res,
              via: "direct",
              directHostProbed: normalizedDirectHost,
            };
          }
          if (!refused) {
            recordDirectFailure();
          }
          // When `refused && halfOpenOwned`, keep `halfOpenInFlight` held until
          // fallback finishes so concurrent probes cannot bypass the half-open gate
          // before we know whether only the direct path is blocked.
        } catch {
          if (isAbortedOrStale()) {
            return { res: null, via: "direct", directHostProbed: null };
          }
          recordDirectFailure();
        }
      }

      if (isAbortedOrStale()) {
        return { res: null, via: "direct", directHostProbed: null };
      }

      if (isLocalNode) {
        const remLoopback = deadlineMs - Date.now();
        if (remLoopback < 300) {
          if (refused && halfOpenOwned) resetDirectBreaker();
          return { res: null, via: "direct", directHostProbed: null };
        }
        let probedHost = preferredLoopback;
        let res = await httpGet(
          preferredLoopback,
          target.port,
          urlPath,
          Math.min(1800, remLoopback),
          undefined,
          options?.signal,
        );
        if (isAbortedOrStale()) {
          return { res: null, via: "direct", directHostProbed: null };
        }
        if (!res && preferredLoopback === "::1") {
          // Dual-stack wildcard `::` may listen on IPv4 loopback when IPv6 fails
          const remAfter = deadlineMs - Date.now();
          if (!target.loopbackOnly && remAfter >= 300) {
            probedHost = "127.0.0.1";
            res = await httpGet(
              "127.0.0.1",
              target.port,
              urlPath,
              Math.min(1200, remAfter),
              undefined,
              options?.signal,
            );
            if (isAbortedOrStale()) {
              return { res: null, via: "direct", directHostProbed: null };
            }
          }
        }
        if (refused) {
          if (res) {
            // The engine answers on loopback while refusing the LAN address: pause direct LAN probes
            recordDirectFailure();
          } else if (halfOpenOwned) {
            // Nothing is listening but asking is cheap again, so stop skipping direct requests
            resetDirectBreaker();
          }
        }
        return {
          res,
          via: "direct",
          directHostProbed: res ? probedHost : null,
        };
      }

      // Fallback to SSH curl (strictly validating host/user/port before SSH invocation — C1)
      const sshRemainingMs = deadlineMs - Date.now();
      if (sshRemainingMs < 500 || safeNormalizeHost(node.host) === null) {
        if (refused && halfOpenOwned) resetDirectBreaker();
        return { res: null, via: "ssh-tunnel", directHostProbed: null };
      }
      const sshTimeoutSec = Math.max(1, Math.min(2, Math.floor(sshRemainingMs / 1000)));
      const res = await sshHttpGet(node, target.port, urlPath, sshTimeoutSec, {
        probeHost: preferredLoopback,
      });
      if (isAbortedOrStale()) {
        return { res: null, via: "ssh-tunnel", directHostProbed: null };
      }
      if (refused) {
        if (res) {
          // The engine is up and only the direct path is blocked: stop trying it every poll
          recordDirectFailure();
        } else if (halfOpenOwned) {
          // Nothing is listening but asking is cheap again, so stop skipping direct requests
          resetDirectBreaker();
        }
      }
      return { res, via: "ssh-tunnel", directHostProbed: null };
    } finally {
      if (halfOpenOwned && isGenCurrent()) {
        const live = this.directBreaker.get(key);
        if (live) live.halfOpenInFlight = false;
      }
    }
  }

  private buildUnreachableProcessSnapshot(
    engineId: string,
    nodeId: string,
    port: number,
    backend: EngineBackend,
    processHint: string | null,
    containerName: string | null,
  ): EngineSnapshot {
    return {
      id: engineId,
      nodeId,
      port,
      endpoint: null,
      bindAddress: null,
      via: "process",
      backend,
      version: null,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status: "degraded",
      httpReachable: false,
      directHttpReachable: false,
      model: null,
      models: [],
      activeModels: [],
      currentlyActiveModels: [],
      residentModels: [],
      contextLength: null,
      modalities: ["text"],
      vision: null,
      drafter: null,
      parallelSlots: null,
      slots: {
        total: null,
        running: null,
        waiting: null,
        prefilling: null,
        decoding: null,
        idle: null,
      },
      decodeTps: null,
      prefillTps: null,
      cachedPrefillTps: null,
      kvCachePct: null,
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
      promptTokensTotal: null,
      cachedTokensTotal: null,
      outputTokensTotal: null,
      activeRequests: null,
      deviceMemBytes: null,
      deviceMemPeakBytes: null,
      uptimeSec: null,
      containerName,
      extra: {
        httpReachable: false,
        processHint,
        unavailable: "Listening process detected, but HTTP probe failed",
      },
    };
  }

  private async probePort(
    node: NodeConfig,
    directHost: string | null,
    target: ProbeTarget,
    containers: ContainerInfo[],
    deadlineMs: number,
    options?: EngineProbeOptions,
    probeGen: number = this.getNodeGeneration(node.id),
  ): Promise<{
    engine: EngineSnapshot;
    directNonLoopbackHosts: Set<string>;
  } | null> {
    const isStale = () =>
      Boolean(options?.signal?.aborted) ||
      !this.isNodeGenerationCurrent(node.id, probeGen);
    if (isStale()) return null;

    const fetchEp = (urlPath: string) =>
      this.fetchEndpoint(
        node,
        directHost,
        target,
        urlPath,
        deadlineMs,
        options,
        probeGen,
      );
    const now = Date.now();
    const engineId = `${node.id}:${target.port}`;
    const matchedContainer = resolveUniquePortContainer(containers, target.port);
    const hasVerifiedPortOwner =
      matchedContainer !== null &&
      (containerPublishesTcpPort(matchedContainer, target.port) ||
        containerOwnsPort(matchedContainer, target.port));
    if (hasVerifiedPortOwner && isLiteLlmContainer(matchedContainer)) {
      return null;
    }
    const containerName = matchedContainer?.name ?? null;
    const directNonLoopbackHosts = new Set<string>();

    const recordDirectHost = (out: {
      res: HttpProbeResponse | null;
      via: EngineVia;
      directHostProbed: string | null;
    }) => {
      if (
        out.res &&
        out.via === "direct" &&
        out.directHostProbed &&
        !isLoopbackBind(out.directHostProbed)
      ) {
        const canonical = canonicalizeReachableHost(out.directHostProbed);
        if (canonical) {
          directNonLoopbackHosts.add(canonical);
        }
      }
    };

    // Fast path 1: ComfyUI (:8188) — probe /system_stats & /queue first, but fall
    // through to standard OpenAI/engine discovery if ComfyUI fingerprint is absent
    // (especially for explicit http-endpoint / llmPorts or non-ComfyUI HTTP servers on :8188).
    if (target.port === 8188) {
      const [statsOut, queueOut] = await Promise.all([
        fetchEp("/system_stats"),
        fetchEp("/queue"),
      ]);
      if (isStale()) return null;
      recordDirectHost(statsOut);
      recordDirectHost(queueOut);
      const statsJson = safeJsonObject(statsOut.res);
      const queueJson = safeJsonObject(queueOut.res);
      if (statsJson && (statsJson.system || statsJson.devices)) {
        const snap = this.parseComfyUi(
          engineId,
          node.id,
          target.port,
          statsOut.via,
          statsJson,
          queueJson,
          containerName,
        );
        snap.httpReachable = true;
        return { engine: snap, directNonLoopbackHosts };
      }
      if (
        !statsOut.res &&
        !queueOut.res &&
        node.platform !== "http-endpoint" &&
        target.priority < 3
      ) {
        return null;
      }
    }

    // Exclusion-only guard for suspected LiteLLM proxy targets (:4000 or litellm hint):
    // probe /health/readiness first (never /health, which in LiteLLM triggers live
    // billable upstream model completion checks) and skip if LiteLLM-specific evidence
    // is present on any status code (including 503). If readiness is inconclusive
    // (timeout, 401/403, or non-JSON 5xx), still suppress /health so an auth-gated
    // or slow LiteLLM proxy never receives billable /health probes.
    let skipHealthProbe = false;
    if (
      target.port === 4000 ||
      (target.processHint ?? "").toLowerCase().includes("litellm")
    ) {
      const readyOut = await fetchEp("/health/readiness");
      if (isStale()) return null;
      const readyJson = parseAnyStatusJsonObject(readyOut.res);
      if (isLiteLlmReadinessPayload(readyJson)) {
        return null;
      }
      const readyStatus = readyOut.res?.status ?? null;
      const readinessRuledOutLiteLlm =
        readyStatus === 404 ||
        readyStatus === 405 ||
        (readyStatus !== null &&
          readyStatus >= 200 &&
          readyStatus < 300 &&
          readyJson !== null);
      if (!readinessRuledOutLiteLlm) {
        skipHealthProbe = true;
      }
    }

    // Fast path 2: LocalCode (:11435) — only exposes /v1/models (no /health or /metrics)
    if ((target.processHint ?? "").toLowerCase().includes("localcode")) {
      const modelsOutLc = await fetchEp("/v1/models");
      if (isStale()) return null;
      recordDirectHost(modelsOutLc);
      const modelsJsonLc = safeJsonObject(modelsOutLc.res);
      if (modelsJsonLc && Array.isArray(modelsJsonLc.data)) {
        const snap = this.parseLocalCode(
          engineId,
          node.id,
          target.port,
          modelsOutLc.via,
          modelsJsonLc,
          containerName,
        );
        snap.httpReachable = true;
        return { engine: snap, directNonLoopbackHosts };
      }
      const lcAuth = evaluateProbeAuthOutcome({
        modelsStatus: modelsOutLc.res?.status ?? null,
      });
      if (lcAuth.inferenceAuthStatus !== null) {
        const snap = this.parseLocalCode(
          engineId,
          node.id,
          target.port,
          modelsOutLc.via,
          null,
          containerName,
        );
        snap.httpReachable = true;
        applyProbeAuthOutcome(snap, lcAuth);
        return { engine: snap, directNonLoopbackHosts };
      }
      if (!modelsOutLc.res) {
        return {
          engine: this.buildUnreachableProcessSnapshot(
            engineId,
            node.id,
            target.port,
            "localcode",
            target.processHint,
            containerName,
          ),
          directNonLoopbackHosts,
        };
      }
      return null;
    }

    // Parallel probe of standard endpoints
    const [healthOut, modelsOut, metricsOut] = await Promise.all([
      skipHealthProbe
        ? Promise.resolve({
            res: null,
            via: "direct" as EngineVia,
            directHostProbed: null,
          })
        : fetchEp("/health"),
      fetchEp("/v1/models"),
      fetchEp("/metrics"),
    ]);
    if (isStale()) return null;
    recordDirectHost(healthOut);
    recordDirectHost(modelsOut);
    recordDirectHost(metricsOut);

    const via: EngineVia =
      metricsOut.res
        ? metricsOut.via
        : modelsOut.res
          ? modelsOut.via
          : healthOut.via;

    const healthJson = safeJsonObject(healthOut.res);
    const modelsJson = safeJsonObject(modelsOut.res);
    let prom = isPrometheusResponse(metricsOut.res)
      ? parsePrometheusText(metricsOut.res!.body)
      : null;

    const isHttp2xx = (res: HttpProbeResponse | null): boolean =>
      Boolean(res && res.status >= 200 && res.status < 300);

    let anyHttpReachable = Boolean(
      healthOut.res || modelsOut.res || metricsOut.res,
    );
    let anyHttp2xx =
      isHttp2xx(healthOut.res) ||
      isHttp2xx(modelsOut.res) ||
      isHttp2xx(metricsOut.res);

    // Optional Ollama / llama.cpp / oMLX / mlx-serve / Sushi / Strata extra probes
    let apiPsJson: Record<string, unknown> | null = null;
    let apiTagsJson: Record<string, unknown> | null = null;
    let apiVersionJson: Record<string, unknown> | null = null;
    let mlxMetricsJson: Record<string, unknown> | null = null;
    let sushiMetricsJson: Record<string, unknown> | null = null;
    let sushiPropsJson: Record<string, unknown> | null = null;
    let omlxStatusJson: Record<string, unknown> | null = null;
    let omlxModelsStatusJson: Record<string, unknown> | null = null;
    let strataMetricsJson: Record<string, unknown> | null = null;
    let strataStatusJson: Record<string, unknown> | null = null;
    let tundraMetricsJson: Record<string, unknown> | null = null;
    let tundraStatusJson: Record<string, unknown> | null = null;
    let splashStatusJson: Record<string, unknown> | null = null;
    let mtplxSnapshotJson: Record<string, unknown> | null = null;
    let mtplxSnapshotStatus: number | null = null;
    let slotsJson: unknown[] | null = null;

    const procLower = (target.processHint ?? "").toLowerCase();

    // Detect MTPLX ahead of Nativ, luce_server, Splash, vLLM, llama.cpp, and generic OpenAI.
    // MTPLX exposes JSON /metrics with `tool_parse_counters` + `latest`/`recent` (never Prometheus),
    // distinct `/health` fields (`load_mtp` + `mtp_enabled` or `generation_mode` + `verify_strategy`),
    // `/v1/models` `owned_by === "mtplx"`, or `mtplx` / `MTPLXApp` process hints.
    const jsonMetrics = !prom ? safeJsonObject(metricsOut.res) : null;
    const looksLikeMtplx =
      isMtplxHealthJson(healthJson) ||
      isMtplxMetricsJson(jsonMetrics) ||
      (Array.isArray(modelsJson?.data) &&
        modelsJson!.data.some(
          (m) =>
            isPlainObject(m) &&
            String(m.owned_by ?? "").trim().toLowerCase() === "mtplx",
        )) ||
      isMtplxProcess(procLower);

    // Nativ 0.4.3 registers upstream MLX-VLM routes before its own overlay.
    // Only check the schema for ambiguous MLX-VLM payloads, and never invoke
    // the management operations that distinguish the two implementations.
    const nativMetrics = jsonMetrics;
    const nativProcess = isNativProcess(procLower);
    const authRequired = [healthOut, modelsOut, metricsOut].some(
      ({ res }) => res?.status === 401 || res?.status === 403,
    );
    let looksLikeNativ =
      !looksLikeMtplx && (nativProcess || isNativOverlay(nativMetrics));
    if (!looksLikeMtplx && !looksLikeNativ && isMlxVlmMetrics(nativMetrics)) {
      const schema = await fetchEp("/openapi.json");
      if (isStale()) return null;
      looksLikeNativ = isNativSchema(safeJsonObject(schema.res));
    }
    if (looksLikeNativ) {
      if (!anyHttpReachable || (!anyHttp2xx && !authRequired)) {
        return {
          engine: this.buildUnreachableProcessSnapshot(
            engineId, node.id, target.port, "nativ", target.processHint, null,
          ),
          directNonLoopbackHosts,
        };
      }
      const nativAuth = evaluateProbeAuthOutcome({
        modelsStatus: modelsOut.res?.status ?? null,
        healthStatus: healthOut.res?.status ?? null,
        metricsStatus: metricsOut.res?.status ?? null,
      });
      const snapshot = parseNativ(
        engineId, node.id, target.port, via, healthJson, modelsJson, nativMetrics,
        authRequired, !anyHttp2xx || (healthOut.res?.status ?? 0) >= 500,
      );
      const rates = this.computeRates(
        engineId, now, snapshot.outputTokensTotal, snapshot.promptTokensTotal,
        null, null, null,
      );
      // Counters advance on completion. Do not present a past turn's speed
      // as streaming throughput, or a zero delta as a stalled active request.
      const idle = snapshot.activeRequests === 0;
      snapshot.decodeTps = idle ? 0 : rates.decodeDeltaTps || null;
      snapshot.prefillTps = idle ? 0 : rates.prefillDeltaTps || null;
      snapshot.httpReachable = true;
      snapshot.extra = { ...snapshot.extra, httpReachable: true };
      applyProbeAuthOutcome(snapshot, nativAuth);
      return { engine: snapshot, directNonLoopbackHosts };
    }

    // Native `luce_server` detection (BEFORE LuceboxPrivateAPI proxy, llama.cpp, and generic OpenAI):
    // Trigger on `luce_server` process hint OR non-proxy ports whose `/props` exposes `build_info: "luce-*"`
    // or `server.name === "luce-dflash"`.
    const isLuceServerProcess = procLower.includes("luce_server");
    const hasLuceProxyHeaderOrError =
      hasLuceboxServerHeader(healthOut.res) ||
      hasLuceboxServerHeader(modelsOut.res) ||
      hasLuceboxProxyError(healthOut.res) ||
      hasLuceboxProxyError(modelsOut.res);
    const hasOtherPromBackend =
      prom !== null &&
      (prom.hasPrefix("tensorfold:") ||
        prom.hasPrefix("ds41_") ||
        prom.hasPrefix("hyperflare_") ||
        prom.hasPrefix("flare_") ||
        prom.hasPrefix("sushi:") ||
        prom.hasPrefix("mlx_serve:") ||
        prom.hasPrefix("strata:") ||
        prom.hasPrefix("tundra:") ||
        prom.hasPrefix("splash_") ||
        prom.hasPrefix("nemochonk_") ||
        prom.hasPrefix("vllm:") ||
        prom.hasPrefix("sglang:"));
    const hasOtherProcBackend =
      procLower.includes("sushi") ||
      procLower.includes("mlx") ||
      procLower.includes("omlx") ||
      procLower.includes("ollama") ||
      procLower.includes("anemll") ||
      procLower.includes("localcode") ||
      procLower.includes("strata") ||
      isTundraProcess(procLower) ||
      isSplashProcess(procLower) ||
      procLower.includes("mtplx") ||
      procLower.includes("nemochonk") ||
      procLower.includes("kaillm") ||
      procLower.includes("vllm") ||
      procLower.includes("sglang") ||
      procLower.includes("tensorfold") ||
      procLower.includes("ds41") ||
      procLower.includes("hyperflare");
    const hasOtherModelOwner =
      Array.isArray(modelsJson?.data) &&
      modelsJson!.data.some((m) => {
        if (!isPlainObject(m)) return false;
        const owner = String(m.owned_by ?? "").trim().toLowerCase();
        return (
          owner === "sushi" ||
          owner === "mlx-serve" ||
          owner === "omlx" ||
          owner === "anemll-forge" ||
          owner === "anemll" ||
          owner === "ds41" ||
          owner === "strata" ||
          owner === "tundra" ||
          owner === "splash" ||
          owner === "mtplx" ||
          owner === "kaillm" ||
          owner === "vllm" ||
          owner === "local"
        );
      });
    const hasOtherHealthSignature =
      isMtplxHealthJson(healthJson) ||
      hasSplashServerHeader(healthOut.res) ||
      hasSplashServerHeader(modelsOut.res) ||
      hasSplashServerHeader(metricsOut.res) ||
      hasTundraServerHeader(healthOut.res) ||
      hasTundraServerHeader(modelsOut.res) ||
      hasTundraServerHeader(metricsOut.res) ||
      (jsonMetrics !== null &&
        String(jsonMetrics.product ?? "").trim().toLowerCase() === "tundra") ||
      (healthJson !== null &&
        ("engine_pool" in healthJson ||
          "ane_bonded_compile_mode" in healthJson ||
          "copy_draft_accepted_total" in healthJson ||
          ("kv_capacity_tokens" in healthJson &&
            "kv_paged" in healthJson &&
            "max_slots" in healthJson) ||
          String(healthJson.service ?? "").toLowerCase() === "strata" ||
          String(healthJson.service ?? "").toLowerCase() === "tundra" ||
          String(healthJson.status ?? "").toLowerCase() ===
            "engine_exit_overdue" ||
          String(healthJson.backend ?? "")
            .toLowerCase()
            .includes("tensorfold")));

    const shouldProbeLuceServer =
      isLuceServerProcess ||
      (!looksLikeMtplx &&
        !hasLuceProxyHeaderOrError &&
        !hasOtherPromBackend &&
        !hasOtherProcBackend &&
        !hasOtherModelOwner &&
        !hasOtherHealthSignature &&
        (node.platform === "lucebox" ||
          hasLuceboxModelsOwner(modelsJson) ||
          (anyHttp2xx &&
            (isValidLuceboxHealthJson(healthJson) ||
              (Array.isArray(modelsJson?.data) &&
                modelsJson!.data.length > 0)))));

    if (shouldProbeLuceServer) {
      const propsOut = await fetchEp("/props");
      if (isStale()) return null;
      recordDirectHost(propsOut);
      if (propsOut.res) anyHttpReachable = true;
      if (isHttp2xx(propsOut.res)) anyHttp2xx = true;
      const lucePropsJson = safeJsonObject(propsOut.res);
      if (isLuceServerProps(lucePropsJson)) {
        const [statusOut, thermalOut, residencyOut] = await Promise.all([
          fetchEp("/status/json"),
          fetchEp("/v1/lucebox/thermal"),
          fetchEp("/v1/residency"),
        ]);
        if (isStale()) return null;
        recordDirectHost(statusOut);
        recordDirectHost(thermalOut);
        recordDirectHost(residencyOut);

        const luceVia: EngineVia = propsOut.res ? propsOut.via : via;
        const snapshot = parseLuceServer({
          engineId,
          nodeId: node.id,
          port: target.port,
          via: luceVia,
          propsJson: lucePropsJson,
          statusJson: safeJsonObject(statusOut.res),
          thermalJson: safeJsonObject(thermalOut.res),
          residencyJson: safeJsonObject(residencyOut.res),
          modelsJson,
          containerName,
          tokenStateStore: this.luceServerTokens,
          now,
        });
        snapshot.httpReachable = true;
        snapshot.extra = { ...(snapshot.extra ?? {}), httpReachable: true };
        return { engine: snapshot, directNonLoopbackHosts };
      }

      // Cleanly ignore auxiliary `luce_server` ports (e.g. :8090 returning
      // `{"error":"no route /props"}` with no `/v1/models`) instead of emitting
      // a broken engine card.
      const propsErrObj = parseAnyStatusJsonObject(propsOut.res);
      const isNoRouteProps = Boolean(
        propsErrObj &&
          typeof propsErrObj.error === "string" &&
          propsErrObj.error.trim().length > 0,
      );
      const hasValidModels =
        Array.isArray(modelsJson?.data) && modelsJson!.data.length > 0;
      if (isLuceServerProcess && (isNoRouteProps || !hasValidModels)) {
        return null;
      }
    }

    const isLucebox = looksLikeLucebox({
      healthRes: healthOut.res,
      modelsRes: modelsOut.res,
      metricsRes: metricsOut.res,
      modelsJson,
      processHint: target.processHint,
    });
    if (isLucebox) {
      // Security (P0-1): Generic EngineProbe port discovery NEVER sends stored
      // credentials (`apiKey` is strictly scoped to LuceboxCollector against
      // the exact configured LuceBox origin).
      const snapshot = parseLucebox({
        engineId,
        nodeId: node.id,
        port: target.port,
        via,
        healthRes: healthOut.res,
        modelsRes: modelsOut.res,
        containerName,
      });
      return { engine: snapshot, directNonLoopbackHosts };
    }

    const looksLikeTensorFold =
      (prom && prom.hasPrefix("tensorfold:")) ||
      (healthJson &&
        (String(healthJson.backend ?? "")
          .toLowerCase()
          .includes("tensorfold") ||
          (isPlainObject(healthJson.live) &&
            typeof healthJson.live.decode_tokens_per_second === "number")));

    const looksLikeDs41Fast =
      (prom !== null && prom.hasPrefix("ds41_")) ||
      (Array.isArray(modelsJson?.data) &&
        modelsJson!.data.some(
          (m) =>
            isPlainObject(m) &&
            String(m.owned_by ?? "").toLowerCase() === "ds41",
        )) ||
      procLower.includes("ds41");

    const hasHyperflareProcessHint =
      procLower.includes("hyperflare") ||
      procLower === "flare" ||
      procLower.startsWith("flare-") ||
      procLower.endsWith("/flare") ||
      procLower.includes("flare-helios");

    let looksLikeHyperflare =
      (prom !== null &&
        (prom.hasPrefix("hyperflare_") || prom.hasPrefix("flare_"))) ||
      (Array.isArray(modelsJson?.data) &&
        modelsJson!.data.some(
          (m) => isPlainObject(m) && ("hyperflare" in m || "flare" in m),
        )) ||
      (hasHyperflareProcessHint &&
        healthJson !== null &&
        (String(healthJson.status ?? "").toLowerCase() === "ok" ||
          String(healthJson.status ?? "").toLowerCase() === "sleeping"));

    const looksLikeSushi =
      (prom !== null && prom.hasPrefix("sushi:")) ||
      (Array.isArray(modelsJson?.data) &&
        modelsJson!.data.some(
          (m) => isPlainObject(m) && m.owned_by === "sushi",
        )) ||
      procLower === "sushi" ||
      procLower.startsWith("sushi-") ||
      procLower.endsWith("/sushi");

    const looksLikeMlxServe =
      !looksLikeSushi &&
      ((prom !== null && prom.hasPrefix("mlx_serve:")) ||
        (Array.isArray(modelsJson?.data) &&
          modelsJson!.data.some(
            (m) => isPlainObject(m) && m.owned_by === "mlx-serve",
          )) ||
        procLower.includes("mlx-serve"));

    const looksLikeOmlx =
      (healthJson !== null && "engine_pool" in healthJson) ||
      (Array.isArray(modelsJson?.data) &&
        modelsJson!.data.some(
          (m) => isPlainObject(m) && m.owned_by === "omlx",
        )) ||
      procLower.includes("omlx");

    const looksLikeAnemllForge =
      (Array.isArray(modelsJson?.data) &&
        modelsJson!.data.some(
          (m) =>
            isPlainObject(m) &&
            (m.owned_by === "anemll-forge" || m.owned_by === "anemll"),
        )) ||
      (healthJson !== null &&
        ("ane_bonded_compile_mode" in healthJson ||
          "slru_slots" in healthJson ||
          "shexp_zone" in healthJson ||
          ("kv_cache_dtype" in healthJson && "soc_class" in healthJson) ||
          ("active_context_entry" in healthJson &&
            "model_release" in healthJson))) ||
      procLower.includes("anemll");

    const looksLikeLocalCode =
      procLower.includes("localcode") ||
      Boolean(
        healthOut.res?.body.includes(
          "This server only has /v1/responses, /v1/messages, /v1/chat/completions, /v1/models.",
        ),
      ) ||
      (modelsJson !== null &&
        "first_id" in modelsJson &&
        "last_id" in modelsJson &&
        Array.isArray(modelsJson.data) &&
        modelsJson.data.some(
          (m) =>
            isPlainObject(m) &&
            m.owned_by === "local" &&
            String(m.id ?? "").endsWith(".ckpt"),
        ));

    const looksLikeSplash =
      !looksLikeMtplx &&
      ((prom !== null && prom.hasPrefix("splash_")) ||
        (Array.isArray(modelsJson?.data) &&
          modelsJson!.data.some(
            (m) =>
              isPlainObject(m) &&
              String(m.owned_by ?? "").trim().toLowerCase() === "splash",
          )) ||
        hasSplashServerHeader(healthOut.res) ||
        hasSplashServerHeader(modelsOut.res) ||
        hasSplashServerHeader(metricsOut.res) ||
        (healthJson !== null &&
          String(healthJson.status ?? "").trim().toLowerCase() ===
            "engine_exit_overdue") ||
        isSplashProcess(procLower));

    const hasStrongTundraHttp =
      (healthJson !== null &&
        String(healthJson.service ?? "").toLowerCase() === "tundra") ||
      (prom !== null && prom.hasPrefix("tundra:")) ||
      (Array.isArray(modelsJson?.data) &&
        modelsJson!.data.some(
          (m) =>
            isPlainObject(m) &&
            String(m.owned_by ?? "").toLowerCase() === "tundra",
        )) ||
      (jsonMetrics !== null &&
        String(jsonMetrics.product ?? "").trim().toLowerCase() === "tundra") ||
      hasTundraServerHeader(healthOut.res) ||
      hasTundraServerHeader(modelsOut.res) ||
      hasTundraServerHeader(metricsOut.res);

    const hasStrongStrataHttp =
      (healthJson !== null &&
        String(healthJson.service ?? "").toLowerCase() === "strata") ||
      (prom !== null && prom.hasPrefix("strata:")) ||
      (Array.isArray(modelsJson?.data) &&
        modelsJson!.data.some(
          (m) =>
            isPlainObject(m) &&
            String(m.owned_by ?? "").toLowerCase() === "strata",
        ));

    const hasStrongNemoChonkHttp =
      (prom !== null && prom.hasPrefix("nemochonk_")) ||
      (healthJson !== null &&
        ("copy_draft_accepted_total" in healthJson ||
          ("kv_capacity_tokens" in healthJson &&
            "kv_paged" in healthJson &&
            "max_slots" in healthJson)));

    const looksLikeNemoChonk =
      !looksLikeMtplx &&
      !looksLikeSplash &&
      (hasStrongNemoChonkHttp ||
        (!hasStrongTundraHttp &&
          !hasStrongStrataHttp &&
          (procLower.includes("nemochonk") ||
            (matchedContainer !== null &&
              containerMatchesBackend(matchedContainer, "nemochonk")))));

    const looksLikeTundra =
      !looksLikeMtplx &&
      !looksLikeSplash &&
      !looksLikeNemoChonk &&
      (hasStrongTundraHttp ||
        (!hasStrongStrataHttp && isTundraProcess(procLower)));

    const looksLikeStrata =
      !looksLikeMtplx &&
      !looksLikeSplash &&
      !looksLikeNemoChonk &&
      !looksLikeTundra &&
      (hasStrongStrataHttp ||
        procLower === "strata" ||
        procLower.startsWith("strata-") ||
        procLower.endsWith("/strata"));

    const hasVllmMetrics = prom?.hasPrefix("vllm:") ?? false;
    const firstModel = Array.isArray(modelsJson?.data) ? modelsJson.data[0] : null;
    const metricModel = !firstModel && hasVllmMetrics
      ? (prom?.getAll("vllm:num_requests_running")[0] ??
          prom?.getAll("vllm:prompt_tokens_total")[0] ??
          prom?.getAll("vllm:generation_tokens_total")[0])?.labels.model_name
      : undefined;
    const looksLikeSglang = prom !== null && prom.hasPrefix("sglang:");
    const directKaiLlmContainer =
      matchedContainer !== null && isKaiLlmContainer(matchedContainer);
    const directLooksLikeKaiLlm =
      !looksLikeMtplx &&
      !looksLikeSplash &&
      !looksLikeNemoChonk &&
      !looksLikeTundra &&
      !looksLikeStrata && !looksLikeMlxServe && !looksLikeSushi &&
      (isKaiLlmProcess(procLower) ||
        directKaiLlmContainer ||
        (isPlainObject(firstModel) &&
          (firstModel.owned_by === "kaillm" ||
            (isKaiLlmAlias(firstModel.id) && (firstModel.owned_by === "vllm" || hasVllmMetrics)))) ||
        isKaiLlmAlias(metricModel));

    // Stabilize a previously container-confirmed kaiLLM listener across transient
    // slow-poll Docker omissions (containers === []) ONLY while the same listener
    // PID, process hint, model, and monotonic vLLM counters hold within the grace window.
    let prevKaiContainerGrace = false;
    const prevKai = this.confirmedKaiLlm.get(engineId);
    if (
      !directKaiLlmContainer &&
      prevKai &&
      !looksLikeMtplx &&
      !looksLikeSplash &&
      !looksLikeNemoChonk &&
      !looksLikeTundra &&
      !looksLikeStrata &&
      !looksLikeMlxServe &&
      !looksLikeSushi &&
      !looksLikeSglang &&
      hasVllmMetrics &&
      containers.length === 0 &&
      containerName === null &&
      now - prevKai.confirmedAt <= KAILLM_CONTAINER_GRACE_MS
    ) {
      const pidMatches =
        prevKai.pids.length > 0
          ? target.pids.some((p) => prevKai.pids.includes(p))
          : target.pids.length === 0;
      const procMatches =
        !prevKai.processHint || !procLower || prevKai.processHint === procLower;
      const curModel =
        (isPlainObject(firstModel) && typeof firstModel.id === "string"
          ? firstModel.id
          : null) ??
        (typeof metricModel === "string" ? metricModel : null);
      const modelMatches =
        !prevKai.model || !curModel || prevKai.model === curModel;
      const curPrompt =
        prom?.getValue("vllm:prompt_tokens_total", undefined, "sum") ?? null;
      const curOutput =
        prom?.getValue("vllm:generation_tokens_total", undefined, "sum") ?? null;
      const countersMonotonic =
        !(
          curPrompt !== null &&
          prevKai.promptTokens !== null &&
          curPrompt < prevKai.promptTokens
        ) &&
        !(
          curOutput !== null &&
          prevKai.outputTokens !== null &&
          curOutput < prevKai.outputTokens
        );
      if (pidMatches && procMatches && modelMatches && countersMonotonic) {
        prevKaiContainerGrace = true;
      } else {
        this.confirmedKaiLlm.delete(engineId);
      }
    } else if (!directKaiLlmContainer && prevKai) {
      this.confirmedKaiLlm.delete(engineId);
    }

    const stabilizedKaiLlm = !directLooksLikeKaiLlm && prevKaiContainerGrace;
    const looksLikeKaiLlm = directLooksLikeKaiLlm || stabilizedKaiLlm;
    const looksLikeVllm =
      !looksLikeMtplx &&
      !looksLikeSplash &&
      !looksLikeNemoChonk &&
      !looksLikeMlxServe &&
      !looksLikeSushi &&
      !looksLikeTundra &&
      !looksLikeStrata &&
      !looksLikeKaiLlm &&
      hasVllmMetrics;
    const looksLikeLlamaCpp =
      !looksLikeMtplx &&
      !looksLikeSplash &&
      !looksLikeNemoChonk &&
      !looksLikeTundra &&
      !looksLikeStrata &&
      !looksLikeKaiLlm &&
      ((prom !== null && prom.hasPrefix("llamacpp:")) ||
        (Array.isArray(modelsJson?.data) &&
          modelsJson!.data.some(
            (m) =>
              isPlainObject(m) &&
              String(m.owned_by ?? "").toLowerCase() === "llamacpp",
          )));

    let extraInferenceAuthStatus: AuthStatusCode | null = null;
    let extraTelemetryAuthStatus: AuthStatusCode | null = null;
    const recordExtraTelemetryAuth = (status: number | null | undefined) => {
      const code = toAuthStatusCode(status);
      if (code !== null && extraTelemetryAuthStatus === null) {
        extraTelemetryAuthStatus = code;
      }
    };
    const recordExtraInferenceAuth = (status: number | null | undefined) => {
      const code = toAuthStatusCode(status);
      if (code !== null && extraInferenceAuthStatus === null) {
        extraInferenceAuthStatus = code;
      }
    };

    if (looksLikeMtplx) {
      const mtplxAuthBlocked =
        healthOut.res?.status === 401 ||
        healthOut.res?.status === 403 ||
        metricsOut.res?.status === 401 ||
        metricsOut.res?.status === 403 ||
        modelsOut.res?.status === 401 ||
        modelsOut.res?.status === 403;
      if (!mtplxAuthBlocked) {
        const snapOut = await fetchEp("/v1/mtplx/snapshot");
        if (isStale()) return null;
        recordDirectHost(snapOut);
        recordExtraTelemetryAuth(snapOut.res?.status);
        if (snapOut.res) anyHttpReachable = true;
        if (isHttp2xx(snapOut.res)) anyHttp2xx = true;
        mtplxSnapshotStatus = snapOut.res?.status ?? null;
        const parsedSnap = safeJsonObject(snapOut.res);
        if (isMtplxSnapshotJson(parsedSnap)) {
          mtplxSnapshotJson = parsedSnap;
        }
      }
    } else if (looksLikeSplash) {
      const splashAuthBlocked =
        metricsOut.res?.status === 401 ||
        metricsOut.res?.status === 403 ||
        modelsOut.res?.status === 401 ||
        modelsOut.res?.status === 403;
      if (!splashAuthBlocked) {
        const statusOut = await fetchEp("/status");
        if (isStale()) return null;
        recordDirectHost(statusOut);
        recordExtraTelemetryAuth(statusOut.res?.status);
        if (statusOut.res) anyHttpReachable = true;
        if (isHttp2xx(statusOut.res)) anyHttp2xx = true;
        const parsedStatus = safeJsonObject(statusOut.res);
        if (isSplashStatusJson(parsedStatus)) {
          splashStatusJson = parsedStatus;
        }
      }
    } else if (looksLikeTundra) {
      tundraMetricsJson = safeJsonObject(metricsOut.res);
      const authBlocked =
        metricsOut.res?.status === 401 ||
        metricsOut.res?.status === 403 ||
        modelsOut.res?.status === 401 ||
        modelsOut.res?.status === 403;
      if (!authBlocked) {
        const [statusOut, promOut] = await Promise.all([
          fetchEp("/v1/status"),
          prom === null
            ? fetchEp("/metrics?format=prometheus")
            : Promise.resolve({ res: null, via, directHostProbed: null }),
        ]);
        if (isStale()) return null;
        recordDirectHost(statusOut);
        recordDirectHost(promOut);
        recordExtraTelemetryAuth(statusOut.res?.status);
        recordExtraTelemetryAuth(promOut.res?.status);
        if (statusOut.res || promOut.res) anyHttpReachable = true;
        if (isHttp2xx(statusOut.res) || isHttp2xx(promOut.res)) {
          anyHttp2xx = true;
        }
        tundraStatusJson = safeJsonObject(statusOut.res);
        if (prom === null && isPrometheusResponse(promOut.res)) {
          prom = parsePrometheusText(promOut.res!.body);
        }
      }
    } else if (looksLikeStrata) {
      strataMetricsJson = safeJsonObject(metricsOut.res);
      const authBlocked =
        metricsOut.res?.status === 401 ||
        metricsOut.res?.status === 403 ||
        modelsOut.res?.status === 401 ||
        modelsOut.res?.status === 403;
      if (!authBlocked) {
        const [statusOut, promOut] = await Promise.all([
          fetchEp("/v1/status"),
          prom === null
            ? fetchEp("/metrics?format=prometheus")
            : Promise.resolve({ res: null, via, directHostProbed: null }),
        ]);
        if (isStale()) return null;
        recordDirectHost(statusOut);
        recordDirectHost(promOut);
        recordExtraTelemetryAuth(statusOut.res?.status);
        recordExtraTelemetryAuth(promOut.res?.status);
        if (statusOut.res || promOut.res) anyHttpReachable = true;
        if (isHttp2xx(statusOut.res) || isHttp2xx(promOut.res)) {
          anyHttp2xx = true;
        }
        strataStatusJson = safeJsonObject(statusOut.res);
        if (prom === null && isPrometheusResponse(promOut.res)) {
          prom = parsePrometheusText(promOut.res!.body);
        }
      }
    } else if (looksLikeSushi) {
      const metricsDisabled = metricsOut.res?.status === 503;
      const [metricsJsonOut, propsOut] = await Promise.all([
        metricsDisabled
          ? Promise.resolve({ res: null, via, directHostProbed: null })
          : fetchEp("/metrics.json"),
        fetchEp("/props"),
      ]);
      if (isStale()) return null;
      recordDirectHost(metricsJsonOut);
      recordDirectHost(propsOut);
      recordExtraTelemetryAuth(metricsJsonOut.res?.status);
      recordExtraTelemetryAuth(propsOut.res?.status);
      if (metricsJsonOut.res || propsOut.res) anyHttpReachable = true;
      if (isHttp2xx(metricsJsonOut.res) || isHttp2xx(propsOut.res)) {
        anyHttp2xx = true;
      }
      sushiMetricsJson = safeJsonObject(metricsJsonOut.res);
      sushiPropsJson = safeJsonObject(propsOut.res);
    } else if (looksLikeOmlx) {
      const [statusOut, modelsStatusOut] = await Promise.all([
        fetchEp("/api/status"),
        fetchEp("/v1/models/status"),
      ]);
      if (isStale()) return null;
      recordDirectHost(statusOut);
      recordDirectHost(modelsStatusOut);
      recordExtraTelemetryAuth(statusOut.res?.status);
      recordExtraTelemetryAuth(modelsStatusOut.res?.status);
      if (statusOut.res || modelsStatusOut.res) anyHttpReachable = true;
      if (isHttp2xx(statusOut.res) || isHttp2xx(modelsStatusOut.res)) {
        anyHttp2xx = true;
      }
      omlxStatusJson = safeJsonObject(statusOut.res);
      omlxModelsStatusJson = safeJsonObject(modelsStatusOut.res);
    } else if (looksLikeMlxServe) {
      const metricsDisabled = metricsOut.res?.status === 503;
      const [verOut, metricsJsonOut] = await Promise.all([
        fetchEp("/api/version"),
        metricsDisabled
          ? Promise.resolve({ res: null, via, directHostProbed: null })
          : fetchEp("/metrics.json"),
      ]);
      if (isStale()) return null;
      recordDirectHost(verOut);
      recordDirectHost(metricsJsonOut);
      recordExtraTelemetryAuth(verOut.res?.status);
      recordExtraTelemetryAuth(metricsJsonOut.res?.status);
      if (verOut.res || metricsJsonOut.res) anyHttpReachable = true;
      if (isHttp2xx(verOut.res) || isHttp2xx(metricsJsonOut.res)) {
        anyHttp2xx = true;
      }
      apiVersionJson = safeJsonObject(verOut.res);
      mlxMetricsJson = safeJsonObject(metricsJsonOut.res);
      if (!mlxMetricsJson) {
        const psOut = await fetchEp("/api/ps");
        if (isStale()) return null;
        recordDirectHost(psOut);
        recordExtraTelemetryAuth(psOut.res?.status);
        if (psOut.res) anyHttpReachable = true;
        if (isHttp2xx(psOut.res)) anyHttp2xx = true;
        apiPsJson = safeJsonObject(psOut.res);
      }
    } else if (
      !looksLikeMtplx &&
      !looksLikeSplash &&
      !looksLikeNemoChonk &&
      !looksLikeTensorFold &&
      !looksLikeDs41Fast &&
      !looksLikeHyperflare &&
      !looksLikeAnemllForge &&
      !looksLikeKaiLlm &&
      !looksLikeVllm &&
      !looksLikeSglang
    ) {
      if (target.port === 11434 || procLower.includes("ollama")) {
        const [psOut, tagsOut] = await Promise.all([
          fetchEp("/api/ps"),
          fetchEp("/api/tags"),
        ]);
        if (isStale()) return null;
        recordDirectHost(psOut);
        recordDirectHost(tagsOut);
        recordExtraInferenceAuth(psOut.res?.status);
        recordExtraInferenceAuth(tagsOut.res?.status);
        if (psOut.res || tagsOut.res) anyHttpReachable = true;
        if (isHttp2xx(psOut.res) || isHttp2xx(tagsOut.res)) anyHttp2xx = true;
        apiPsJson = safeJsonObject(psOut.res);
        apiTagsJson = safeJsonObject(tagsOut.res);
        if (
          Array.isArray(apiTagsJson?.models) &&
          (apiTagsJson!.models as unknown[]).some((m) => {
            if (!isPlainObject(m) || !isPlainObject(m.details)) return false;
            const fmt = String(m.details.format ?? "").toLowerCase();
            return fmt === "hyperflare" || fmt === "flare";
          })
        ) {
          looksLikeHyperflare = true;
        }
      } else if (looksLikeLlamaCpp || procLower.includes("llama")) {
        const slotsOut = await fetchEp("/slots");
        if (isStale()) return null;
        recordDirectHost(slotsOut);
        recordExtraTelemetryAuth(slotsOut.res?.status);
        if (slotsOut.res) anyHttpReachable = true;
        if (isHttp2xx(slotsOut.res)) anyHttp2xx = true;
        slotsJson = safeJsonArray(slotsOut.res);
      }
    }

    if (isStale()) return null;

    const hasParsedPayload = Boolean(
      healthJson ||
        modelsJson ||
        prom ||
        apiPsJson ||
        apiTagsJson ||
        apiVersionJson ||
        mlxMetricsJson ||
        sushiMetricsJson ||
        sushiPropsJson ||
        omlxStatusJson ||
        omlxModelsStatusJson ||
        strataMetricsJson ||
        strataStatusJson ||
        tundraMetricsJson ||
        tundraStatusJson ||
        splashStatusJson ||
        mtplxSnapshotJson ||
        (looksLikeMtplx && jsonMetrics) ||
        slotsJson,
    );

    // M7: Separate process presence from HTTP reachability — if a process hint matched
    // but ALL HTTP probes failed (or returned only errors with zero parsed data),
    // return degraded/unreachable instead of fake "online"!
    const mtplxAuthGated =
      looksLikeMtplx &&
      anyHttpReachable &&
      [
        healthOut.res?.status,
        modelsOut.res?.status,
        metricsOut.res?.status,
        mtplxSnapshotStatus,
      ].some((s) => s === 401 || s === 403);
    const buildHttpEndpointAuthSnapshot = (
      statusCode: 401 | 403,
    ): EngineSnapshot => ({
      id: engineId,
      nodeId: node.id,
      port: target.port,
      endpoint: null,
      bindAddress: null,
      via: "direct",
      backend: "openai-compat",
      version: null,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status: "degraded",
      httpReachable: false,
      directHttpReachable: false,
      model: null,
      models: [],
      activeModels: [],
      currentlyActiveModels: [],
      residentModels: [],
      contextLength: null,
      modalities: ["text"],
      vision: null,
      drafter: null,
      parallelSlots: null,
      slots: {
        total: null,
        running: null,
        waiting: null,
        prefilling: null,
        decoding: null,
        idle: null,
      },
      decodeTps: null,
      prefillTps: null,
      cachedPrefillTps: null,
      kvCachePct: null,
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
      promptTokensTotal: null,
      cachedTokensTotal: null,
      outputTokensTotal: null,
      activeRequests: null,
      deviceMemBytes: null,
      deviceMemPeakBytes: null,
      uptimeSec: null,
      containerName,
      extra: {
        httpReachable: false,
        authRequired: true,
        authStatusCode: statusCode,
        authStatus: statusCode === 403 ? "forbidden" : "unauthorized",
        authScope: "inference",
        httpStatus: statusCode,
      },
    });

    const httpEndpointAuthStatus: 401 | 403 | null =
      modelsOut.res?.status === 401 || modelsOut.res?.status === 403
        ? modelsOut.res.status
        : healthOut.res?.status === 401 || healthOut.res?.status === 403
          ? healthOut.res.status
          : metricsOut.res?.status === 401 || metricsOut.res?.status === 403
            ? metricsOut.res.status
            : null;

    if (
      !anyHttpReachable ||
      (!anyHttp2xx && !hasParsedPayload && !mtplxAuthGated)
    ) {
      if (node.platform === "http-endpoint" && httpEndpointAuthStatus !== null) {
        return {
          engine: buildHttpEndpointAuthSnapshot(httpEndpointAuthStatus),
          directNonLoopbackHosts,
        };
      }
      const hintedBackend: EngineBackend | null = looksLikeMtplx
        ? "mtplx"
        : looksLikeSplash
          ? "splash"
        : looksLikeNemoChonk
          ? "nemochonk"
        : looksLikeTundra
          ? "tundra"
        : looksLikeStrata
          ? "strata"
        : looksLikeKaiLlm
          ? "kaillm"
        : looksLikeSushi
          ? "sushi"
        : looksLikeMlxServe
          ? "mlx-serve"
        : looksLikeOmlx
          ? "omlx"
          : looksLikeAnemllForge
            ? "anemll-forge"
            : looksLikeDs41Fast
              ? "ds41-fast"
            : hasHyperflareProcessHint
              ? "hyperflare"
            : looksLikeLocalCode
              ? "localcode"
              : procLower.includes("tensorfold")
                ? "tensorfold"
                : procLower.includes("vllm")
                  ? "vllm"
                  : procLower.includes("sglang")
                    ? "sglang"
                    : procLower.includes("ollama")
                      ? "ollama"
                      : procLower.includes("llama")
                        ? "llama.cpp"
                        : null;
      if (hintedBackend) {
        return {
          engine: this.buildUnreachableProcessSnapshot(
            engineId,
            node.id,
            target.port,
            hintedBackend,
            target.processHint,
            containerName,
          ),
          directNonLoopbackHosts,
        };
      }
      return null;
    }

    // If none of our probes yielded valid inference data, skip this port
    const hasOpenAiModels =
      Array.isArray(modelsJson?.data) && modelsJson!.data.length > 0;
    const hasOpenAiCatalogList =
      node.platform === "http-endpoint" &&
      isPlainObject(modelsJson) &&
      Array.isArray(modelsJson.data) &&
      String(modelsJson.object ?? "").toLowerCase() === "list";
    const hasOllama =
      Array.isArray(apiPsJson?.models) || Array.isArray(apiTagsJson?.models);
    if (
      !looksLikeMtplx &&
      !looksLikeSplash &&
      !looksLikeNemoChonk &&
      !looksLikeTensorFold &&
      !looksLikeDs41Fast &&
      !looksLikeHyperflare &&
      !looksLikeTundra &&
      !looksLikeStrata &&
      !looksLikeSushi &&
      !looksLikeMlxServe &&
      !looksLikeOmlx &&
      !looksLikeAnemllForge &&
      !looksLikeLocalCode &&
      !looksLikeKaiLlm &&
      !looksLikeVllm &&
      !looksLikeSglang &&
      !looksLikeLlamaCpp &&
      !hasOpenAiModels &&
      !hasOpenAiCatalogList &&
      !hasOllama &&
      !slotsJson
    ) {
      if (node.platform === "http-endpoint" && httpEndpointAuthStatus !== null) {
        return {
          engine: buildHttpEndpointAuthSnapshot(httpEndpointAuthStatus),
          directNonLoopbackHosts,
        };
      }
      return null;
    }

    let snapshot: EngineSnapshot;
    if (looksLikeTensorFold) {
      snapshot = this.parseTensorFold(
        engineId,
        node.id,
        target.port,
        via,
        healthJson,
        modelsJson,
        prom,
        containerName,
        now,
      );
    } else if (looksLikeDs41Fast) {
      snapshot = this.parseDs41Fast(
        engineId,
        node.id,
        target.port,
        via,
        healthJson,
        modelsJson,
        prom,
        containerName,
        now,
      );
    } else if (looksLikeHyperflare) {
      snapshot = this.parseHyperflare(
        engineId,
        node.id,
        target.port,
        via,
        healthJson,
        modelsJson,
        apiTagsJson,
        prom,
        containerName,
        now,
      );
    } else if (looksLikeNemoChonk) {
      snapshot = this.parseNemoChonk(
        engineId,
        node.id,
        target.port,
        via,
        healthJson,
        healthOut.res?.status ?? null,
        modelsJson,
        modelsOut.res?.status ?? null,
        prom,
        metricsOut.res?.status ?? null,
        containerName,
        now,
      );
    } else if (looksLikeMtplx) {
      snapshot = this.parseMtplx(
        engineId,
        node.id,
        target.port,
        via,
        healthJson,
        healthOut.res?.status ?? null,
        modelsJson,
        modelsOut.res?.status ?? null,
        jsonMetrics,
        metricsOut.res?.status ?? null,
        mtplxSnapshotJson,
        mtplxSnapshotStatus,
        containerName,
        now,
      );
    } else if (looksLikeSplash) {
      snapshot = this.parseSplash(
        engineId,
        node.id,
        target.port,
        via,
        healthJson,
        healthOut.res?.status ?? null,
        modelsJson,
        modelsOut.res?.status ?? null,
        prom,
        metricsOut.res?.status ?? null,
        splashStatusJson,
        containerName,
        now,
      );
    } else if (looksLikeTundra) {
      snapshot = this.parseTundra(
        engineId,
        node.id,
        target.port,
        via,
        healthJson,
        modelsJson,
        prom,
        tundraMetricsJson,
        tundraStatusJson,
        metricsOut.res?.status === 401 ||
          metricsOut.res?.status === 403 ||
          modelsOut.res?.status === 401 ||
          modelsOut.res?.status === 403,
        containerName,
        now,
      );
    } else if (looksLikeStrata) {
      snapshot = this.parseStrata(
        engineId,
        node.id,
        target.port,
        via,
        healthJson,
        modelsJson,
        prom,
        strataMetricsJson,
        strataStatusJson,
        metricsOut.res?.status === 401 ||
          metricsOut.res?.status === 403 ||
          modelsOut.res?.status === 401 ||
          modelsOut.res?.status === 403,
        containerName,
        now,
      );
    } else if (looksLikeSushi) {
      snapshot = this.parseSushi(
        engineId,
        node.id,
        target.port,
        via,
        healthJson,
        healthOut.res?.status ?? null,
        modelsJson,
        prom,
        sushiMetricsJson,
        sushiPropsJson,
        metricsOut.res?.status === 503,
        containerName,
        now,
      );
    } else if (looksLikeMlxServe) {
      snapshot = this.parseMlxServe(
        engineId,
        node.id,
        target.port,
        via,
        healthJson,
        modelsJson,
        prom,
        mlxMetricsJson,
        apiPsJson,
        apiVersionJson,
        metricsOut.res?.status === 503,
        containerName,
        now,
      );
    } else if (looksLikeOmlx) {
      snapshot = this.parseOmlx(
        engineId,
        node.id,
        target.port,
        via,
        healthJson,
        omlxStatusJson,
        omlxModelsStatusJson,
        modelsJson,
        containerName,
        now,
      );
    } else if (looksLikeAnemllForge) {
      snapshot = this.parseAnemllForge(
        engineId,
        node.id,
        target.port,
        via,
        healthJson,
        modelsJson,
        containerName,
      );
    } else if (looksLikeLocalCode) {
      snapshot = this.parseLocalCode(
        engineId,
        node.id,
        target.port,
        via,
        modelsJson,
        containerName,
      );
    } else if (looksLikeKaiLlm || looksLikeVllm) {
      // Only infer a missing catalog from a served name, never override an
      // explicitly empty catalog or expose the model's filesystem root.
      const catalog = looksLikeKaiLlm && metricModel && !Array.isArray(modelsJson?.data)
        ? { data: [{ id: metricModel }] }
        : modelsJson;
      snapshot = this.parseVllm(
        engineId,
        node.id,
        target.port,
        via,
        catalog,
        prom ?? parsePrometheusText(""),
        containerName,
        now,
        looksLikeKaiLlm ? "kaillm" : "vllm",
      );
      const rawServedModel = snapshot.model;
      if (looksLikeKaiLlm) {
        if (directKaiLlmContainer && matchedContainer) {
          applyKaiLlmGgufModelName(snapshot, matchedContainer.command);
        } else if (prevKaiContainerGrace && prevKai?.ggufModel) {
          applyKaiLlmGgufModelName(snapshot, prevKai.ggufModel, {
            isResolvedName: true,
          });
        }
      }
      if (directKaiLlmContainer && containerName) {
        this.confirmedKaiLlm.set(engineId, {
          containerName,
          pids: [...target.pids],
          processHint: procLower || null,
          model: rawServedModel,
          ggufModel:
            snapshot.model && snapshot.model !== rawServedModel
              ? snapshot.model
              : null,
          promptTokens: snapshot.promptTokensTotal,
          outputTokens: snapshot.outputTokensTotal,
          confirmedAt: now,
        });
      } else if (prevKaiContainerGrace && prevKai) {
        // Keep the original confirmedAt timestamp so the grace window stays strictly bounded.
        this.confirmedKaiLlm.set(engineId, {
          ...prevKai,
          promptTokens:
            snapshot.promptTokensTotal !== null
              ? snapshot.promptTokensTotal
              : prevKai.promptTokens,
          outputTokens:
            snapshot.outputTokensTotal !== null
              ? snapshot.outputTokensTotal
              : prevKai.outputTokens,
        });
      } else if (!looksLikeKaiLlm) {
        this.confirmedKaiLlm.delete(engineId);
      }
      if (looksLikeKaiLlm) {
        if ((healthOut.res?.status ?? 0) >= 500) snapshot.status = "degraded";
        const dtype = prom?.getAll("vllm:cache_config_info")[0]?.labels.cache_dtype;
        snapshot.extra = {
          ...(snapshot.extra ?? {}),
          backendSummary: "kaiLLM · vLLM",
          ...(dtype && dtype !== "auto" ? { kvCacheDtype: dtype } : {}),
          authRequired: [modelsOut, metricsOut].some(({ res }) =>
            res?.status === 401 || res?.status === 403),
        };
      }
    } else if (looksLikeSglang) {
      snapshot = this.parseSglang(
        engineId,
        node.id,
        target.port,
        via,
        modelsJson,
        prom!,
        containerName,
        now,
      );
    } else if (looksLikeLlamaCpp || slotsJson) {
      snapshot = this.parseLlamaCpp(
        engineId,
        node.id,
        target.port,
        via,
        modelsJson,
        prom,
        slotsJson,
        containerName,
        now,
      );
    } else if (hasOllama) {
      snapshot = this.parseOllama(
        engineId,
        node.id,
        target.port,
        via,
        apiPsJson,
        apiTagsJson,
        containerName,
      );
    } else {
      snapshot = this.parseGenericOpenAi(
        engineId,
        node.id,
        target,
        via,
        healthJson,
        modelsJson,
        prom,
        containerName,
        now,
      );
    }

    if (snapshot.backend !== "vllm" && snapshot.backend !== "kaillm") {
      this.confirmedKaiLlm.delete(engineId);
      this.vllmCachedSources.delete(engineId);
    }
    if (snapshot.backend !== "llama.cpp") {
      this.llamaSlotState.delete(`${node.id}:${target.port}`);
    }
    if (snapshot.backend !== "tensorfold") {
      this.tensorFoldAuthoritativeCounters.delete(engineId);
    }
    snapshot.httpReachable = true;
    snapshot.extra = {
      ...(snapshot.extra ?? {}),
      httpReachable: true,
    };
    const probeAuth = evaluateProbeAuthOutcome({
      modelsStatus: modelsOut.res?.status ?? null,
      healthStatus: healthOut.res?.status ?? null,
      metricsStatus: metricsOut.res?.status ?? null,
      extraInferenceStatus: extraInferenceAuthStatus,
      extraTelemetryStatus: extraTelemetryAuthStatus,
    });
    applyProbeAuthOutcome(snapshot, probeAuth);
    return { engine: snapshot, directNonLoopbackHosts };
  }

  private computeRates(
    engineId: string,
    now: number,
    outputTokens: number | null,
    promptTokens: number | null,
    cachedTokens: number | null,
    mtpDrafted: number | null,
    mtpAccepted: number | null,
    cachedMetricSource: string | null = null,
    promptIncludesCached = true,
    outputMetricSource: string | null = null,
    promptMetricSource: string | null = null,
  ): {
    decodeDeltaTps: number | null;
    prefillDeltaTps: number | null;
    cachedPrefillDeltaTps: number | null;
    mtpRecentAcceptPct: number | null;
  } {
    const prev = this.prevCounters.get(engineId);
    this.prevCounters.set(engineId, {
      ts: now,
      outputTokens,
      promptTokens,
      cachedTokens,
      outputMetricSource:
        outputTokens !== null
          ? (outputMetricSource ?? prev?.outputMetricSource ?? null)
          : null,
      promptMetricSource:
        promptTokens !== null
          ? (promptMetricSource ?? prev?.promptMetricSource ?? null)
          : null,
      cachedMetricSource: cachedMetricSource ?? prev?.cachedMetricSource ?? null,
      mtpDrafted,
      mtpAccepted,
    });

    if (!prev || now <= prev.ts) {
      return {
        decodeDeltaTps: null,
        prefillDeltaTps: null,
        cachedPrefillDeltaTps: null,
        mtpRecentAcceptPct: null,
      };
    }

    const dtSec = (now - prev.ts) / 1000;
    // Reject tiny poll intervals (< 0.5s) and stale gaps (> 30s) that distort counter-derived TPS
    if (dtSec < 0.5 || dtSec > 30) {
      return {
        decodeDeltaTps: null,
        prefillDeltaTps: null,
        cachedPrefillDeltaTps: null,
        mtpRecentAcceptPct: null,
      };
    }

    const rate = (cur: number | null, old: number | null): number | null => {
      if (cur === null || old === null) return null;
      if (cur < old) return null; // Counter reset
      return round1((cur - old) / dtSec);
    };

    const outputSourceChanged = Boolean(
      prev.outputMetricSource &&
        outputMetricSource &&
        prev.outputMetricSource !== outputMetricSource,
    );
    const promptSourceChanged = Boolean(
      prev.promptMetricSource &&
        promptMetricSource &&
        prev.promptMetricSource !== promptMetricSource,
    );
    const cachedSourceChanged = Boolean(
      prev.cachedMetricSource &&
        cachedMetricSource &&
        prev.cachedMetricSource !== cachedMetricSource,
    );

    const rawDecodeDeltaTps = outputSourceChanged
      ? null
      : rate(outputTokens, prev.outputTokens);
    const decodeDeltaTps =
      rawDecodeDeltaTps !== null &&
      rawDecodeDeltaTps <= MAX_PLAUSIBLE_DECODE_TPS
        ? rawDecodeDeltaTps
        : null;

    const cachedPrefillDeltaTps = cachedSourceChanged
      ? null
      : rate(cachedTokens, prev.cachedTokens);

    let rawPrefillDeltaTps: number | null = null;
    if (
      !promptSourceChanged &&
      promptTokens !== null &&
      prev.promptTokens !== null &&
      promptTokens >= prev.promptTokens
    ) {
      const deltaPrompt = promptTokens - prev.promptTokens;
      if (promptIncludesCached && cachedTokens !== null) {
        if (cachedSourceChanged) {
          rawPrefillDeltaTps = null;
        } else if (prev.cachedTokens !== null) {
          if (cachedTokens < prev.cachedTokens) {
            // Cached counter reset — cannot trust uncached prompt delta on this tick
            rawPrefillDeltaTps = null;
          } else {
            const deltaCached = cachedTokens - prev.cachedTokens;
            const uncachedDelta = Math.max(0, deltaPrompt - deltaCached);
            rawPrefillDeltaTps = round1(uncachedDelta / dtSec);
          }
        } else {
          // Cached counter just appeared with no prior baseline
          rawPrefillDeltaTps = round1(deltaPrompt / dtSec);
        }
      } else {
        rawPrefillDeltaTps = round1(deltaPrompt / dtSec);
      }
    }
    const prefillDeltaTps =
      rawPrefillDeltaTps !== null &&
      rawPrefillDeltaTps <= MAX_PLAUSIBLE_PREFILL_TPS
        ? rawPrefillDeltaTps
        : null;

    let mtpRecentAcceptPct: number | null = null;
    if (
      mtpDrafted !== null &&
      prev.mtpDrafted !== null &&
      mtpAccepted !== null &&
      prev.mtpAccepted !== null
    ) {
      const dDraft = mtpDrafted - prev.mtpDrafted;
      const dAcc = mtpAccepted - prev.mtpAccepted;
      if (dDraft > 0 && dAcc >= 0) {
        mtpRecentAcceptPct = round1(Math.min(100, (dAcc / dDraft) * 100));
      }
    }

    return {
      decodeDeltaTps,
      prefillDeltaTps,
      cachedPrefillDeltaTps,
      mtpRecentAcceptPct,
    };
  }

  private extractOpenAiModelDetails(modelsJson: Record<string, unknown> | null): {
    models: string[];
    primaryModel: string | null;
    contextLength: number | null;
    modalities: string[];
    firstObj: Record<string, unknown> | null;
  } {
    const data = Array.isArray(modelsJson?.data)
      ? (modelsJson!.data as Record<string, unknown>[])
      : [];
    const models = data
      .map((m) => (typeof m?.id === "string" ? m.id : null))
      .filter((id): id is string => id !== null);
    const first = data[0] ?? null;

    const hfObj =
      (first?.hyperflare as Record<string, unknown> | undefined) ??
      (first?.flare as Record<string, unknown> | undefined);
    let contextLength: number | null = null;
    const rawCtx =
      first?.context_length ??
      first?.max_context_length ??
      first?.max_model_len ??
      first?.context_window ??
      hfObj?.max_model_len;
    if (typeof rawCtx === "number" && Number.isFinite(rawCtx)) {
      contextLength = rawCtx;
    }

    const modalities: string[] = [];
    const caps = first?.capabilities as Record<string, unknown> | undefined;
    if (Array.isArray(hfObj?.input_modalities)) {
      for (const m of hfObj.input_modalities) {
        if (typeof m === "string") modalities.push(m);
      }
    } else if (Array.isArray(first?.modalities)) {
      for (const m of first.modalities) {
        if (typeof m === "string") modalities.push(m);
      }
    } else if (Array.isArray(first?.input)) {
      for (const m of first.input) {
        if (typeof m === "string") {
          modalities.push(m === "image" ? "vision" : m);
        }
      }
    } else if (caps && typeof caps === "object") {
      modalities.push("text");
      if (caps.vision) modalities.push("vision");
      if (caps.reasoning) modalities.push("reasoning");
      if (caps.tools || caps.function_calling) modalities.push("tools");
    }
    if (first?.vision === true && !modalities.includes("vision")) {
      if (!modalities.includes("text")) modalities.push("text");
      modalities.push("vision");
    }

    return {
      models,
      primaryModel: models[0] ?? null,
      contextLength,
      modalities: Array.from(new Set(modalities)),
      firstObj: first,
    };
  }

  private parseTensorFold(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    health: Record<string, unknown> | null,
    modelsJson: Record<string, unknown> | null,
    prom: PromRegistry | null,
    containerName: string | null,
    now: number,
  ): EngineSnapshot {
    const oai = this.extractOpenAiModelDetails(modelsJson);
    const live = (health?.live as Record<string, unknown> | undefined) ?? {};
    const mem = (health?.memory as Record<string, unknown> | undefined) ?? {};

    const modelInfoSamples = prom?.getAll("tensorfold:model_info") ?? [];
    const positiveModelInfoSamples = modelInfoSamples.filter(
      (s) => Number.isFinite(s.value) && s.value > 0,
    );
    const positiveModelInfoModels = Array.from(
      new Set(
        positiveModelInfoSamples
          .map((s) =>
            typeof s.labels?.model === "string" ? s.labels.model.trim() : "",
          )
          .filter((m) => m.length > 0),
      ),
    );
    const modelInfoLabels =
      (positiveModelInfoSamples[0] ?? modelInfoSamples[0])?.labels ?? null;
    const modelInfoModel = positiveModelInfoModels[0] ?? null;
    const healthModel =
      typeof health?.model === "string" && health.model.trim()
        ? health.model.trim()
        : null;

    // Separate catalog (`models`), loaded (`residentModels`), and primary (`model`)
    // using explicit loading evidence (`tensorfold:model_loaded`, positive `tensorfold:model_info`,
    // and `/health.model`) rather than marking an entire multi-model catalog resident.
    const rawModelLoaded = prom?.getValue("tensorfold:model_loaded") ?? null;
    const model =
      healthModel ||
      (rawModelLoaded !== 0 ? modelInfoModel : null) ||
      oai.primaryModel ||
      modelInfoModel ||
      null;
    const models =
      oai.models.length > 0
        ? oai.models
        : positiveModelInfoModels.length > 0
          ? positiveModelInfoModels
          : model
            ? [model]
            : [];

    let residentModels: string[];
    if (rawModelLoaded === 0) {
      residentModels = [];
    } else if (positiveModelInfoModels.length > 0) {
      residentModels = positiveModelInfoModels;
    } else if (healthModel !== null) {
      residentModels = [healthModel];
    } else if (
      modelInfoSamples.length > 0 &&
      positiveModelInfoSamples.length === 0
    ) {
      residentModels = [];
    } else if (oai.models.length === 1) {
      residentModels = oai.models;
    } else {
      residentModels = [];
    }

    const version =
      typeof health?.version === "string" ? health.version : null;
    const warming = Boolean(health?.warming);
    const rawStatus = String(health?.status ?? "ok").toLowerCase();
    const status: EngineSnapshot["status"] = warming
      ? "warming"
      : rawStatus === "ok" || rawStatus === "healthy" || rawStatus === "ready"
        ? "online"
        : "degraded";

    const parallelSlots =
      (typeof health?.max_batch_size === "number"
        ? health.max_batch_size
        : null) ??
      prom?.getFirstOf(["tensorfold:lanes", "tensorfold:max_batch_size"]) ??
      null;

    const running =
      prom?.getValue("tensorfold:requests_running") ??
      (typeof live.connections === "number" ? live.connections : null);
    const waiting =
      prom?.getValue("tensorfold:requests_waiting") ??
      (typeof live.waiting === "number" ? live.waiting : null);
    const prefilling = prom?.getValue("tensorfold:requests_prefilling") ?? null;
    const decoding = prom?.getValue("tensorfold:requests_decoding") ?? null;
    const idle =
      parallelSlots !== null && running !== null
        ? Math.max(0, parallelSlots - running)
        : null;

    // Cumulative token counters (v1.3.2 / v1.4.2 / v1.4.7).
    // Keep EngineSnapshot cumulative totals anchored on generation_tokens_total /
    // prompt_tokens_total / prompt_tokens_cached_total. Once authoritative generation
    // counters have been observed on an endpoint, NEVER substitute scheduler_tokens_total
    // when a generation counter temporarily drops out (scheduler includes speculative/
    // in-flight tokens and would trigger a false counter reset when generation returns).
    const rawGenerationTokensTotal =
      prom?.getFirstOf(["tensorfold:generation_tokens_total"]) ?? null;
    const schedulerDecodeTokens =
      prom?.getValue("tensorfold:scheduler_tokens_total", { mode: "decode" }) ??
      null;

    const rawPromptTokensTotal =
      prom?.getFirstOf(["tensorfold:prompt_tokens_total"]) ?? null;
    const prefillComputeTokensTotal =
      prom?.getValue("tensorfold:scheduler_tokens_total", {
        mode: "prefill_compute",
      }) ?? null;

    const rawPromptCachedTokensTotal =
      prom?.getFirstOf(["tensorfold:prompt_tokens_cached_total"]) ?? null;
    const schedulerPrefillCacheTokens =
      prom?.getValue("tensorfold:scheduler_tokens_total", {
        mode: "prefill_cache",
      }) ?? null;

    let tfSeen = this.tensorFoldAuthoritativeCounters.get(engineId);
    if (
      rawGenerationTokensTotal !== null ||
      rawPromptTokensTotal !== null ||
      rawPromptCachedTokensTotal !== null
    ) {
      tfSeen = {
        output: (tfSeen?.output ?? false) || rawGenerationTokensTotal !== null,
        prompt: (tfSeen?.prompt ?? false) || rawPromptTokensTotal !== null,
        cached:
          (tfSeen?.cached ?? false) || rawPromptCachedTokensTotal !== null,
        lastSeenAt: now,
      };
      this.tensorFoldAuthoritativeCounters.set(engineId, tfSeen);
      if (this.tensorFoldAuthoritativeCounters.size > MAX_COUNTER_ENTRIES) {
        pruneBoundedMap(
          this.tensorFoldAuthoritativeCounters,
          MAX_COUNTER_ENTRIES,
          (st) => st.lastSeenAt,
        );
      }
    } else if (tfSeen) {
      tfSeen.lastSeenAt = now;
    }

    const outputTokensTotal =
      rawGenerationTokensTotal !== null
        ? rawGenerationTokensTotal
        : tfSeen?.output
          ? null
          : schedulerDecodeTokens;
    const outputCounterSource =
      rawGenerationTokensTotal !== null
        ? "generation"
        : outputTokensTotal !== null
          ? "scheduler"
          : undefined;

    const promptTokensTotal =
      rawPromptTokensTotal !== null
        ? rawPromptTokensTotal
        : tfSeen?.prompt
          ? null
          : prefillComputeTokensTotal;
    const promptCounterSource =
      rawPromptTokensTotal !== null
        ? "generation"
        : promptTokensTotal !== null
          ? "scheduler"
          : undefined;

    const cachedTokensTotal =
      rawPromptCachedTokensTotal !== null
        ? rawPromptCachedTokensTotal
        : tfSeen?.cached
          ? null
          : schedulerPrefillCacheTokens;
    const cachedCounterSource =
      rawPromptCachedTokensTotal !== null
        ? "generation"
        : cachedTokensTotal !== null
          ? "scheduler"
          : undefined;

    const tokenCounterSources: EngineTokenCounterSources | undefined =
      promptCounterSource || cachedCounterSource || outputCounterSource
        ? {
            ...(promptCounterSource ? { prompt: promptCounterSource } : {}),
            ...(cachedCounterSource ? { cached: cachedCounterSource } : {}),
            ...(outputCounterSource ? { output: outputCounterSource } : {}),
          }
        : undefined;

    const promptIncludesCached =
      rawPromptTokensTotal !== null ||
      Boolean(tfSeen?.prompt) ||
      cachedTokensTotal === null;

    // MTP / Speculative decoding
    const mtpDraftedTotal =
      prom?.getFirstOf([
        "tensorfold:mtp_drafted_total",
        "tensorfold:spec_decode_num_draft_tokens_total",
      ]) ?? null;
    const mtpAcceptedTotal =
      prom?.getFirstOf([
        "tensorfold:mtp_accepted_total",
        "tensorfold:spec_decode_num_accepted_tokens_total",
      ]) ?? null;

    // For live rates, prefer per-step scheduler_tokens_total counters over
    // generation_tokens_total / prompt_tokens_total, which only flush in bursts on
    // request completion (e.g. +11k tokens in one 2.5s poll -> fake 4,355 tok/s spike).
    // Tag each dimension with its source ("scheduler" vs "generation") so transient
    // scheduler dropout -> return re-seeds cleanly instead of diffing scheduler against
    // generation and emitting a spurious TPS spike.
    const usingSchedulerDecode = schedulerDecodeTokens !== null;
    const rateOutputTokens = schedulerDecodeTokens ?? rawGenerationTokensTotal;
    const rateOutputSource =
      schedulerDecodeTokens !== null
        ? "scheduler"
        : rawGenerationTokensTotal !== null
          ? "generation"
          : null;
    const ratePromptTokens = prefillComputeTokensTotal ?? rawPromptTokensTotal;
    const ratePromptSource =
      prefillComputeTokensTotal !== null
        ? "scheduler"
        : rawPromptTokensTotal !== null
          ? "generation"
          : null;
    const rateCachedTokens =
      schedulerPrefillCacheTokens ?? rawPromptCachedTokensTotal;
    const rateCachedSource =
      schedulerPrefillCacheTokens !== null
        ? "scheduler"
        : rawPromptCachedTokensTotal !== null
          ? "generation"
          : null;
    const ratePromptIncludesCached =
      prefillComputeTokensTotal !== null
        ? false
        : rawPromptTokensTotal !== null || rateCachedTokens === null;

    const rates = this.computeRates(
      engineId,
      now,
      rateOutputTokens,
      ratePromptTokens,
      rateCachedTokens,
      mtpDraftedTotal,
      mtpAcceptedTotal,
      rateCachedSource,
      ratePromptIncludesCached,
      rateOutputSource,
      ratePromptSource,
    );

    // When scheduler_tokens_total{mode="decode"} is unavailable and we fall back to
    // completion-only generation_tokens_total, clamp idle completion ticks (running === 0)
    // so finishing a long request cannot emit a bogus completion-burst decode spike.
    const effectiveDecodeDeltaTps =
      !usingSchedulerDecode && running === 0
        ? rates.decodeDeltaTps !== null
          ? 0
          : null
        : rates.decodeDeltaTps;

    const healthDecode =
      typeof live.decode_tokens_per_second === "number" &&
      Number.isFinite(live.decode_tokens_per_second) &&
      live.decode_tokens_per_second >= 0 &&
      live.decode_tokens_per_second <= MAX_PLAUSIBLE_DECODE_TPS
        ? round1(live.decode_tokens_per_second)
        : null;
    const healthPrefill =
      typeof live.prefill_tokens_per_second === "number" &&
      Number.isFinite(live.prefill_tokens_per_second) &&
      live.prefill_tokens_per_second >= 0 &&
      live.prefill_tokens_per_second <= MAX_PLAUSIBLE_PREFILL_TPS
        ? round1(live.prefill_tokens_per_second)
        : null;

    const decodeTps =
      healthDecode !== null && healthDecode > 0
        ? healthDecode
        : effectiveDecodeDeltaTps !== null && effectiveDecodeDeltaTps > 0
          ? effectiveDecodeDeltaTps
          : healthDecode ?? effectiveDecodeDeltaTps;

    const prefillTps =
      healthPrefill !== null && healthPrefill > 0
        ? healthPrefill
        : rates.prefillDeltaTps !== null && rates.prefillDeltaTps > 0
          ? rates.prefillDeltaTps
          : healthPrefill ?? rates.prefillDeltaTps;

    // KV cache %
    let kvCachePct: number | null = null;
    const kvRatio = prom?.getValue("tensorfold:kv_cache_usage_ratio") ?? null;
    const kvPerc = prom?.getValue("tensorfold:kv_cache_usage_perc") ?? null;
    if (kvPerc !== null) {
      // Some builds emit 0..100, some emit 0..1
      kvCachePct = round1(kvPerc <= 1 && kvRatio !== null && Math.abs(kvPerc - kvRatio) < 1e-6 ? kvPerc * 100 : kvPerc);
    } else if (kvRatio !== null) {
      kvCachePct = round1(kvRatio * 100);
    }

    const kvCacheUsedBytes =
      prom?.getValue("tensorfold:prompt_cache_bytes") ??
      (typeof mem.cache === "number" ? mem.cache : null);

    let prefixCacheHitPct: number | null = null;
    if (
      promptTokensTotal !== null &&
      cachedTokensTotal !== null &&
      promptTokensTotal + cachedTokensTotal > 0
    ) {
      // Note: prompt_tokens_total may include or exclude cached tokens depending on version; clamp to 100%
      const denom =
        promptTokensTotal >= cachedTokensTotal
          ? promptTokensTotal
          : promptTokensTotal + cachedTokensTotal;
      if (denom > 0) {
        prefixCacheHitPct = round1(
          Math.min(100, (cachedTokensTotal / denom) * 100),
        );
      }
    }

    const mtpAcceptPct =
      rates.mtpRecentAcceptPct ??
      (mtpDraftedTotal !== null &&
      mtpAcceptedTotal !== null &&
      mtpDraftedTotal > 0
        ? round1(Math.min(100, (mtpAcceptedTotal / mtpDraftedTotal) * 100))
        : null);

    const ttftMedianSec =
      prom?.getHistogramQuantile(
        "tensorfold:time_to_first_token_seconds",
        0.5,
      ) ?? null;
    const ttftP95Sec =
      prom?.getHistogramQuantile(
        "tensorfold:time_to_first_token_seconds",
        0.95,
      ) ?? null;
    const tpotMedianSec =
      prom?.getHistogramQuantile(
        "tensorfold:time_per_output_token_seconds",
        0.5,
      ) ??
      prom?.getHistogramQuantile(
        "tensorfold:inter_token_latency_seconds",
        0.5,
      ) ??
      null;

    const deviceMemBytes =
      prom?.getValue("tensorfold:device_memory_bytes") ??
      (typeof mem.active === "number" ? mem.active : null);
    const deviceMemPeakBytes =
      prom?.getValue("tensorfold:device_memory_peak_bytes") ??
      (typeof mem.peak === "number" ? mem.peak : null);

    const promBackend =
      typeof modelInfoLabels?.backend === "string" &&
      modelInfoLabels.backend.trim()
        ? modelInfoLabels.backend.trim()
        : null;
    const healthBackend =
      typeof health?.backend === "string" && health.backend.trim()
        ? health.backend.trim()
        : null;

    const rawUptime = prom?.getValue("tensorfold:uptime_seconds") ?? null;
    const uptimeSec =
      rawUptime !== null && Number.isFinite(rawUptime) && rawUptime >= 0
        ? rawUptime
        : null;

    const lastDecodeTpsRaw =
      prom?.getValue("tensorfold:last_decode_tokens_per_second") ?? null;
    const lastDecodeTps =
      lastDecodeTpsRaw !== null &&
      Number.isFinite(lastDecodeTpsRaw) &&
      lastDecodeTpsRaw > 0 &&
      lastDecodeTpsRaw <= MAX_PLAUSIBLE_DECODE_TPS
        ? round1(lastDecodeTpsRaw)
        : undefined;

    const lastPrefillTpsRaw =
      prom?.getValue("tensorfold:last_prefill_tokens_per_second") ?? null;
    const lastPrefillTps =
      lastPrefillTpsRaw !== null &&
      Number.isFinite(lastPrefillTpsRaw) &&
      lastPrefillTpsRaw > 0 &&
      lastPrefillTpsRaw <= MAX_PLAUSIBLE_PREFILL_TPS
        ? round1(lastPrefillTpsRaw)
        : undefined;

    const rawThermal = prom?.getValue("tensorfold:thermal_state") ?? null;
    const thermalState =
      rawThermal !== null &&
      Number.isFinite(rawThermal) &&
      rawThermal >= 0 &&
      rawThermal <= 6
        ? Math.round(rawThermal)
        : null;
    let thermalStateLabel: string | undefined;
    if (thermalState !== null) {
      const backendLow = (promBackend ?? healthBackend)?.toLowerCase();
      if (backendLow === "localfrontier-ios" || backendLow === "metal") {
        const iosLabels: Record<number, string> = {
          0: "Nominal",
          1: "Fair",
          2: "Serious",
          3: "Critical",
        };
        thermalStateLabel = iosLabels[thermalState] ?? `Level ${thermalState}`;
      } else if (backendLow === "localfrontier-android" || backendLow === "vulkan") {
        const androidLabels: Record<number, string> = {
          0: "Nominal",
          1: "Light",
          2: "Moderate",
          3: "Severe",
          4: "Critical",
          5: "Emergency",
          6: "Shutdown",
        };
        thermalStateLabel =
          androidLabels[thermalState] ?? `Level ${thermalState}`;
      } else {
        const genericLabels: Record<number, string> = {
          0: "Nominal",
          1: "Light",
          2: "Moderate",
          3: "Serious",
        };
        thermalStateLabel =
          thermalState >= 4
            ? "Critical"
            : (genericLabels[thermalState] ?? `Level ${thermalState}`);
      }
    }

    const rawMemAvail = prom?.getValue("tensorfold:memory_available_bytes") ?? null;
    const memoryAvailableBytes =
      rawMemAvail !== null && Number.isFinite(rawMemAvail) && rawMemAvail >= 0
        ? rawMemAvail
        : undefined;

    const vision =
      typeof health?.vision === "boolean"
        ? health.vision
        : oai.modalities.includes("vision")
          ? true
          : null;
    const drafter =
      mtpDraftedTotal !== null
        ? true
        : null;

    const modalities = oai.modalities.slice();
    if (vision && !modalities.includes("vision")) modalities.push("vision");
    if (modalities.length === 0) modalities.push("text");

    const activeRequests =
      running ?? prom?.getValue("tensorfold:http_requests_active") ?? null;

    const hasActivitySignal =
      (activeRequests ?? 0) > 0 ||
      (waiting ?? 0) > 0 ||
      (decodeTps ?? 0) > 0.1 ||
      (prefillTps ?? 0) > 1;
    let tfActiveModels: string[] = [];
    if (rawModelLoaded !== 0 && residentModels.length > 0 && hasActivitySignal) {
      if (residentModels.length === 1) {
        tfActiveModels = [residentModels[0]];
      } else if (healthModel !== null && residentModels.includes(healthModel)) {
        tfActiveModels = [healthModel];
      }
    }

    return {
      id: engineId,
      nodeId,
      port,
      via,
      backend: "tensorfold",
      version,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status,
      model,
      models,
      activeModels: tfActiveModels,
      currentlyActiveModels: tfActiveModels,
      residentModels,
      promptIncludesCached,
      contextLength: oai.contextLength,
      modalities,
      vision,
      drafter,
      parallelSlots,
      slots: {
        total: parallelSlots,
        running,
        waiting,
        prefilling,
        decoding,
        idle,
      },
      decodeTps,
      prefillTps,
      cachedPrefillTps: rates.cachedPrefillDeltaTps,
      kvCachePct,
      kvCacheUsedBytes,
      kvCacheTotalBytes: null,
      kvPagesTotal: null,
      kvPagesFree: null,
      kvPagesCached: null,
      prefixCacheHitPct,
      mtpDraftedTotal,
      mtpAcceptedTotal,
      mtpAcceptPct,
      ttftMedianSec: ttftMedianSec !== null ? round2(ttftMedianSec) : null,
      ttftP95Sec: ttftP95Sec !== null ? round2(ttftP95Sec) : null,
      tpotMedianSec: tpotMedianSec !== null ? round2(tpotMedianSec) : null,
      promptTokensTotal,
      cachedTokensTotal,
      outputTokensTotal,
      ...(tokenCounterSources ? { tokenCounterSources } : {}),
      activeRequests,
      deviceMemBytes,
      deviceMemPeakBytes,
      uptimeSec,
      containerName,
      extra: {
        backendLabel: promBackend ?? healthBackend ?? "tensorfold",
        promptCacheStates: prom?.getValue("tensorfold:prompt_cache_states"),
        openConnections: prom?.getValue("tensorfold:open_connections"),
        device: health?.device ?? null,
        ...(lastDecodeTps !== undefined ? { lastDecodeTps } : {}),
        ...(lastPrefillTps !== undefined ? { lastPrefillTps } : {}),
        ...(thermalState !== null ? { thermalState, thermalStateLabel } : {}),
        ...(memoryAvailableBytes !== undefined ? { memoryAvailableBytes } : {}),
      },
    };
  }

  private parseDs41Fast(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    health: Record<string, unknown> | null,
    modelsJson: Record<string, unknown> | null,
    prom: PromRegistry | null,
    containerName: string | null,
    now: number,
  ): EngineSnapshot {
    const oai = this.extractOpenAiModelDetails(modelsJson);

    const rawStatus = String(health?.status ?? "ok").toLowerCase();
    const status: EngineSnapshot["status"] =
      rawStatus === "ok" || rawStatus === "healthy" || rawStatus === "ready"
        ? "online"
        : "degraded";

    const parallelSlots = prom?.getValue("ds41_slots_total") ?? null;
    const running = prom?.getValue("ds41_active_slots") ?? null;
    const waiting = prom?.getValue("ds41_queue_depth") ?? null;
    const idle =
      parallelSlots !== null && running !== null
        ? Math.max(0, parallelSlots - running)
        : null;

    // Cumulative token counters
    const outputTokensTotal =
      prom?.getValue("ds41_emitted_tokens_total") ?? null;
    const prefillComputedTotal =
      prom?.getValue("ds41_prefix_prefilled_tokens_total") ?? null;
    const cachedTokensTotal =
      prom?.getValue("ds41_prefix_reused_tokens_total") ?? null;
    const promptTokensTotal =
      prom?.getValue("ds41_prompt_tokens_total") ??
      (prefillComputedTotal !== null && cachedTokensTotal !== null
        ? prefillComputedTotal + cachedTokensTotal
        : prefillComputedTotal);

    // Speculative decoding / MTP + SAM counters
    const mtpDraftedTotal = prom?.getValue("ds41_draft_tokens_total") ?? null;
    const mtpAcceptedTotal =
      prom?.getValue("ds41_accepted_tokens_total") ?? null;
    const samAcceptedTotal = prom?.getValue("ds41_sam_accepted_total") ?? null;
    const specSlotStepsTotal =
      prom?.getValue("ds41_spec_slot_steps_total") ?? null;

    const rates = this.computeRates(
      engineId,
      now,
      outputTokensTotal,
      prefillComputedTotal ?? promptTokensTotal,
      cachedTokensTotal,
      mtpDraftedTotal,
      mtpAcceptedTotal,
      null,
      prefillComputedTotal === null,
    );

    // KV cache occupancy in tokens
    const kvUsedTokens = prom?.getValue("ds41_kv_used_tokens") ?? null;
    const kvPoolTokens = prom?.getValue("ds41_kv_pool_tokens") ?? null;
    const kvCachePct =
      kvUsedTokens !== null && kvPoolTokens !== null && kvPoolTokens > 0
        ? round2(Math.max(0, Math.min(100, (kvUsedTokens / kvPoolTokens) * 100)))
        : null;

    // Prefix cache hit % (prefer token-level reuse ratio; fallback to request hit ratio)
    const prefixHits = prom?.getValue("ds41_prefix_cache_hits") ?? null;
    const prefixMisses = prom?.getValue("ds41_prefix_cache_misses") ?? null;
    const prefixRequestHitPct =
      prefixHits !== null &&
      prefixMisses !== null &&
      prefixHits + prefixMisses > 0
        ? round1(Math.min(100, (prefixHits / (prefixHits + prefixMisses)) * 100))
        : null;

    let prefixCacheHitPct: number | null = null;
    if (
      cachedTokensTotal !== null &&
      promptTokensTotal !== null &&
      promptTokensTotal > 0
    ) {
      const denom =
        promptTokensTotal >= cachedTokensTotal
          ? promptTokensTotal
          : promptTokensTotal + cachedTokensTotal;
      prefixCacheHitPct = round1(
        Math.min(100, (cachedTokensTotal / denom) * 100),
      );
    } else if (prefixRequestHitPct !== null) {
      prefixCacheHitPct = prefixRequestHitPct;
    }

    const mtpAcceptPct =
      rates.mtpRecentAcceptPct ??
      (mtpDraftedTotal !== null &&
      mtpAcceptedTotal !== null &&
      mtpDraftedTotal > 0
        ? round1(Math.min(100, (mtpAcceptedTotal / mtpDraftedTotal) * 100))
        : null);

    const ttftMedianSec =
      prom?.getHistogramQuantile("ds41_time_to_first_token_seconds", 0.5) ??
      null;
    const ttftP95Sec =
      prom?.getHistogramQuantile("ds41_time_to_first_token_seconds", 0.95) ??
      null;
    const reqDurationMedianSec =
      prom?.getHistogramQuantile("ds41_request_duration_seconds", 0.5) ?? null;
    const reqDurationP95Sec =
      prom?.getHistogramQuantile("ds41_request_duration_seconds", 0.95) ?? null;

    const drafter =
      (mtpDraftedTotal !== null && mtpDraftedTotal > 0) ||
      (specSlotStepsTotal !== null && specSlotStepsTotal > 0)
        ? true
        : null;

    const visionImagesEncoded =
      prom?.getValue("ds41_vision_images_total", { result: "encoded" }) ?? null;
    const visionImagesCached =
      prom?.getValue("ds41_vision_images_total", { result: "cached" }) ?? null;
    const visionCacheBytes = prom?.getValue("ds41_vision_cache_bytes") ?? null;
    const visionCacheImages =
      prom?.getValue("ds41_vision_cache_images") ?? null;
    const hasVisionMetrics =
      (visionImagesEncoded !== null && visionImagesEncoded > 0) ||
      (visionImagesCached !== null && visionImagesCached > 0) ||
      (visionCacheImages !== null && visionCacheImages > 0);

    const modalities = oai.modalities.slice();
    if (hasVisionMetrics && !modalities.includes("vision")) {
      modalities.push("vision");
    }
    if (modalities.length === 0) modalities.push("text");

    const requestsCompletedOk =
      prom?.getValue("ds41_requests_completed_total", { outcome: "ok" }) ??
      null;
    const requestsCompletedCancelled =
      prom?.getValue("ds41_requests_completed_total", {
        outcome: "cancelled",
      }) ?? null;
    const requestsCompletedError =
      prom?.getValue("ds41_requests_completed_total", { outcome: "error" }) ??
      null;

    const ds41ActiveModels =
      oai.primaryModel &&
      ((running ?? 0) > 0 ||
        (waiting ?? 0) > 0 ||
        (rates.decodeDeltaTps ?? 0) > 0.1 ||
        (rates.prefillDeltaTps ?? 0) > 1)
        ? [oai.primaryModel]
        : [];

    return {
      id: engineId,
      nodeId,
      port,
      via,
      backend: "ds41-fast",
      version: typeof health?.version === "string" ? health.version : null,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status,
      model: oai.primaryModel,
      models: oai.models,
      activeModels: ds41ActiveModels,
      currentlyActiveModels: ds41ActiveModels,
      residentModels: oai.models,
      promptIncludesCached: true,
      contextLength: oai.contextLength,
      modalities,
      vision: modalities.includes("vision") ? true : null,
      drafter,
      parallelSlots,
      slots: {
        total: parallelSlots,
        running,
        waiting,
        prefilling: null,
        decoding: running,
        idle,
      },
      decodeTps: rates.decodeDeltaTps,
      prefillTps: rates.prefillDeltaTps,
      cachedPrefillTps: rates.cachedPrefillDeltaTps,
      kvCachePct,
      kvCacheUsedBytes: null,
      kvCacheTotalBytes: null,
      kvPagesTotal: null,
      kvPagesFree: null,
      kvPagesCached: null,
      prefixCacheHitPct,
      mtpDraftedTotal,
      mtpAcceptedTotal,
      mtpAcceptPct,
      ttftMedianSec: ttftMedianSec !== null ? round2(ttftMedianSec) : null,
      ttftP95Sec: ttftP95Sec !== null ? round2(ttftP95Sec) : null,
      tpotMedianSec: null,
      promptTokensTotal,
      cachedTokensTotal,
      outputTokensTotal,
      activeRequests: running,
      deviceMemBytes: null,
      deviceMemPeakBytes: null,
      uptimeSec: null,
      containerName,
      extra: {
        kvUsedTokens,
        kvPoolTokens,
        prefillComputedTotal,
        stepsTotal: prom?.getValue("ds41_steps_total") ?? null,
        specSlotStepsTotal,
        samAcceptedTotal,
        avgAcceptedDraftsPerStep:
          prom?.getValue("ds41_avg_accepted_drafts_per_step") ?? null,
        avgEmittedTokensPerStep:
          prom?.getValue("ds41_avg_emitted_tokens_per_step") ?? null,
        prefixCacheHits: prefixHits,
        prefixCacheMisses: prefixMisses,
        prefixRequestHitPct,
        numericalFaultsTotal:
          prom?.getValue("ds41_numerical_faults_total") ?? null,
        requestsCompletedOk,
        requestsCompletedCancelled,
        requestsCompletedError,
        requestDurationMedianSec:
          reqDurationMedianSec !== null ? round2(reqDurationMedianSec) : null,
        requestDurationP95Sec:
          reqDurationP95Sec !== null ? round2(reqDurationP95Sec) : null,
        visionCacheBytes,
        visionCacheImages,
      },
    };
  }

  private parseHyperflare(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    health: Record<string, unknown> | null,
    modelsJson: Record<string, unknown> | null,
    apiTagsJson: Record<string, unknown> | null,
    prom: PromRegistry | null,
    containerName: string | null,
    now: number,
  ): EngineSnapshot {
    const oai = this.extractOpenAiModelDetails(modelsJson);
    const hfMeta =
      (oai.firstObj?.hyperflare as Record<string, unknown> | undefined) ??
      (oai.firstObj?.flare as Record<string, unknown> | undefined) ??
      {};

    // Fallback model discovery from Ollama-compatible /api/tags when /v1/models is empty/auth-gated
    let models = oai.models;
    let primaryModel = oai.primaryModel;
    if (models.length === 0 && Array.isArray(apiTagsJson?.models)) {
      const tagModels = (apiTagsJson!.models as unknown[])
        .map((m) => {
          if (!isPlainObject(m)) return null;
          if (typeof m.name === "string" && m.name) return m.name;
          if (typeof m.model === "string" && m.model) return m.model;
          return null;
        })
        .filter((id): id is string => id !== null);
      if (tagModels.length > 0) {
        models = tagModels;
        primaryModel = tagModels[0];
      }
    }

    const getMetric = (suffix: string): number | null =>
      prom ? prom.getFirstOf([`hyperflare_${suffix}`, `flare_${suffix}`]) : null;
    const getHistQuantile = (suffix: string, q: number): number | null =>
      prom
        ? (prom.getHistogramQuantile(`hyperflare_${suffix}`, q) ??
          prom.getHistogramQuantile(`flare_${suffix}`, q))
        : null;

    const healthStatus = String(health?.status ?? "ok").toLowerCase();
    const sleeping = getMetric("sleeping") === 1 || healthStatus === "sleeping";
    const healthOk = !health || healthStatus === "ok" || healthStatus === "sleeping";
    const status: EngineSnapshot["status"] = sleeping
      ? "warming"
      : healthOk
        ? "online"
        : "degraded";

    const running = getMetric("active_requests");
    const pending = getMetric("pending_requests");
    const parked = getMetric("parked_requests");
    const swapped = getMetric("swapped_requests");
    // In Hyperflare, swapped_requests is a subset of parked_requests (do not sum parked + swapped).
    const waiting =
      pending !== null && parked !== null
        ? pending + parked
        : (pending ?? parked);
    const idle = getMetric("free_request_slots");
    const maxConc =
      typeof hfMeta.max_concurrency === "number"
        ? hfMeta.max_concurrency
        : running !== null && idle !== null
          ? running + idle
          : null;

    const outputTokensTotal = getMetric("generated_tokens_total");
    const promptTokensTotal = getMetric("prefill_tokens_total");
    const cachedTokensTotal = getMetric("cache_reused_tokens_total");

    const mtpDraftedTotal = getMetric("verification_draft_tokens_total");
    const mtpAcceptedTotal = getMetric("accepted_draft_tokens_total");

    const rates = this.computeRates(
      engineId,
      now,
      outputTokensTotal,
      promptTokensTotal,
      cachedTokensTotal,
      mtpDraftedTotal,
      mtpAcceptedTotal,
      null,
      false,
    );

    const lastMinGen = getMetric("generated_tokens_last_minute");
    const decodeTps =
      rates.decodeDeltaTps !== null
        ? rates.decodeDeltaTps
        : lastMinGen !== null
          ? round1(lastMinGen / 60)
          : null;

    const kvPagesTotal = getMetric("total_kv_pages");
    const kvPagesFree = getMetric("free_kv_pages");
    const kvPagesCached = getMetric("cached_kv_pages");
    const kvUsageRatio = getMetric("kv_cache_usage_ratio");
    const kvCachePct =
      kvPagesTotal !== null && kvPagesFree !== null && kvPagesTotal > 0
        ? round1(
            Math.max(
              0,
              Math.min(100, ((kvPagesTotal - kvPagesFree) / kvPagesTotal) * 100),
            ),
          )
        : kvUsageRatio !== null
          ? round1(Math.max(0, Math.min(100, kvUsageRatio * 100)))
          : null;

    const cacheLookups = getMetric("cache_lookups_total");
    const cacheHits = getMetric("cache_hits_total");
    const cacheLookupTokens = getMetric("cache_lookup_tokens_total");
    const prefixCacheHitPct =
      cacheLookups !== null && cacheHits !== null && cacheLookups > 0
        ? round1(Math.min(100, (cacheHits / cacheLookups) * 100))
        : cacheLookupTokens !== null &&
            cachedTokensTotal !== null &&
            cacheLookupTokens > 0
          ? round1(Math.min(100, (cachedTokensTotal / cacheLookupTokens) * 100))
          : null;

    const mtpAcceptPct =
      rates.mtpRecentAcceptPct ??
      (mtpDraftedTotal !== null &&
      mtpAcceptedTotal !== null &&
      mtpDraftedTotal > 0
        ? round1(Math.min(100, (mtpAcceptedTotal / mtpDraftedTotal) * 100))
        : null);

    const rawFirstResp = getMetric("first_response_median_seconds");
    const ttftMedianSec =
      (rawFirstResp !== null && rawFirstResp > 0 ? rawFirstResp : null) ??
      getHistQuantile("time_to_first_token_seconds", 0.5) ??
      getHistQuantile("time_to_first_response_seconds", 0.5) ??
      null;
    const ttftP95Sec =
      getHistQuantile("time_to_first_token_seconds", 0.95) ??
      getHistQuantile("time_to_first_response_seconds", 0.95) ??
      null;
    const tpotMedianSec =
      getHistQuantile("time_per_output_token_seconds", 0.5) ??
      getHistQuantile("inter_token_latency_seconds", 0.5) ??
      null;

    const uptimeSec = getMetric("uptime_seconds");
    const vision = oai.modalities.some((m) =>
      m.toLowerCase().includes("image") || m.toLowerCase().includes("vision"),
    );

    const hostCacheMemoryBytes = getMetric("host_cache_memory_bytes");
    const hostCacheDiskBytes = getMetric("host_cache_disk_bytes");
    const engramGathersTotal = getMetric("engram_gathers_total");
    const engramGatherNsTotal = getMetric("engram_gather_nanoseconds_total");

    const hfActiveModels =
      primaryModel &&
      ((running ?? 0) > 0 ||
        (waiting ?? 0) > 0 ||
        (decodeTps ?? 0) > 0.1 ||
        (rates.prefillDeltaTps ?? 0) > 1)
        ? [primaryModel]
        : [];

    return {
      id: engineId,
      nodeId,
      port,
      via,
      backend: "hyperflare",
      version: null,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status,
      model: primaryModel,
      models,
      activeModels: hfActiveModels,
      currentlyActiveModels: hfActiveModels,
      residentModels: models,
      // P1-8: Hyperflare `prefill_tokens_total` counts uncached prefill tokens separately from `cache_reused_tokens_total`
      promptIncludesCached: false,
      contextLength: oai.contextLength,
      modalities: oai.modalities.length > 0 ? oai.modalities : ["text"],
      vision,
      drafter: mtpDraftedTotal !== null && mtpDraftedTotal > 0 ? true : null,
      parallelSlots: maxConc,
      slots: {
        total: maxConc,
        running,
        waiting,
        prefilling: null,
        decoding: running,
        idle,
      },
      decodeTps,
      prefillTps: rates.prefillDeltaTps,
      cachedPrefillTps: rates.cachedPrefillDeltaTps,
      kvCachePct,
      kvCacheUsedBytes: null,
      kvCacheTotalBytes: null,
      kvPagesTotal,
      kvPagesFree,
      kvPagesCached,
      prefixCacheHitPct,
      mtpDraftedTotal,
      mtpAcceptedTotal,
      mtpAcceptPct,
      ttftMedianSec: ttftMedianSec !== null ? round2(ttftMedianSec) : null,
      ttftP95Sec: ttftP95Sec !== null ? round2(ttftP95Sec) : null,
      tpotMedianSec: tpotMedianSec !== null ? round2(tpotMedianSec) : null,
      promptTokensTotal,
      cachedTokensTotal,
      outputTokensTotal,
      activeRequests: running,
      deviceMemBytes: null,
      deviceMemPeakBytes: null,
      uptimeSec,
      containerName,
      extra: {
        sleeping,
        sleepLevel: typeof health?.level === "number" ? health.level : null,
        generatedTokensLastMinute: lastMinGen,
        kvPageTokens: getMetric("kv_page_tokens"),
        prefillChunkSize: hfMeta.prefill_chunk_size ?? null,
        pendingRequests: pending,
        parkedRequests: parked,
        swappedRequests: swapped,
        hostCacheMemoryBytes,
        hostCacheDiskBytes,
        engramGathersTotal,
        engramGatherNsTotal,
      },
    };
  }

  private parseNemoChonk(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    health: Record<string, unknown> | null,
    healthStatus: number | null,
    modelsJson: Record<string, unknown> | null,
    modelsStatus: number | null,
    prom: PromRegistry | null,
    metricsStatus: number | null,
    containerName: string | null,
    now: number,
  ): EngineSnapshot {
    const oai = this.extractOpenAiModelDetails(modelsJson);
    const promModelName =
      (prom?.getAll("vllm:num_requests_running")[0] ??
        prom?.getAll("vllm:prompt_tokens_total")[0] ??
        prom?.getAll("vllm:generation_tokens_total")[0] ??
        prom?.getAll("nemochonk_prompt_tokens_cached_total")[0] ??
        prom?.getAll("nemochonk_max_model_len")[0] ??
        prom?.getAll("nemochonk_max_slots")[0])?.labels.model_name ?? null;
    const models =
      oai.models.length > 0
        ? oai.models
        : promModelName
          ? [promModelName]
          : [];

    const nemochonkUp = prom?.getValue("nemochonk_up", undefined, "first") ?? null;
    const rawHealthStatus =
      typeof health?.status === "string"
        ? health.status.trim().toLowerCase()
        : null;
    const authRequired =
      healthStatus === 401 ||
      healthStatus === 403 ||
      modelsStatus === 401 ||
      modelsStatus === 403 ||
      metricsStatus === 401 ||
      metricsStatus === 403;

    const isWarming =
      nemochonkUp === 0 ||
      rawHealthStatus === "loading" ||
      rawHealthStatus === "warming";
    const isExplicitUnhealthy =
      (healthStatus !== null && healthStatus >= 500) ||
      (rawHealthStatus !== null &&
        rawHealthStatus !== "ok" &&
        rawHealthStatus !== "healthy" &&
        rawHealthStatus !== "ready" &&
        rawHealthStatus !== "loading" &&
        rawHealthStatus !== "warming");
    const isHealthySignal =
      nemochonkUp === 1 ||
      rawHealthStatus === "ok" ||
      rawHealthStatus === "healthy" ||
      rawHealthStatus === "ready";
    const status: EngineSnapshot["status"] = isWarming
      ? "warming"
      : isExplicitUnhealthy
        ? "degraded"
        : isHealthySignal
          ? "online"
          : authRequired
            ? "degraded"
            : prom !== null || Array.isArray(modelsJson?.data)
              ? "online"
              : "degraded";

    const activeRequests =
      prom?.getValue("vllm:num_requests_running", undefined, "sum") ??
      finiteNonNegInt(health?.active_sessions);
    const waitingRequests =
      prom?.getValue("vllm:num_requests_waiting", undefined, "sum") ??
      finiteNonNegInt(health?.pending_requests);
    const maxConcurrency =
      prom?.getValue("nemochonk_max_slots", undefined, "first") ??
      finiteNonNegInt(health?.max_slots);
    const idleSlots =
      maxConcurrency !== null && activeRequests !== null
        ? Math.max(0, maxConcurrency - activeRequests)
        : null;

    const contextLength =
      prom?.getValue("nemochonk_max_model_len", undefined, "first") ??
      finiteNonNegInt(health?.max_seq_len) ??
      oai.contextLength;

    const kvRatio =
      prom?.getFirstOf(
        ["vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc"],
        undefined,
        "first",
      ) ?? null;
    const kvUsedTokens = finiteNonNegInt(health?.kv_used_tokens);
    const kvCapacityTokens = finiteNonNegInt(health?.kv_capacity_tokens);
    const kvPaged = typeof health?.kv_paged === "boolean" ? health.kv_paged : null;
    const kvUsedPages = finiteNonNegInt(health?.kv_used_pages);
    const kvTotalPages = finiteNonNegInt(health?.kv_total_pages);
    const kvCachePct =
      kvRatio !== null
        ? round1(Math.max(0, Math.min(100, kvRatio <= 1 ? kvRatio * 100 : kvRatio)))
        : kvUsedTokens !== null &&
            kvCapacityTokens !== null &&
            kvCapacityTokens > 0
          ? round1(Math.max(0, Math.min(100, (kvUsedTokens / kvCapacityTokens) * 100)))
          : null;
    const kvPagesFree =
      kvTotalPages !== null && kvUsedPages !== null
        ? Math.max(0, kvTotalPages - kvUsedPages)
        : null;

    const promOutput =
      prom?.getValue("vllm:generation_tokens_total", undefined, "sum") ?? null;
    const healthOutput = finiteNonNegInt(health?.generation_tokens_total);
    const outputTokensTotal = promOutput ?? healthOutput;
    const outputSource =
      promOutput !== null
        ? "vllm:generation_tokens_total"
        : healthOutput !== null
          ? "nemochonk_health_generation"
          : null;

    const promPrompt =
      prom?.getValue("vllm:prompt_tokens_total", undefined, "sum") ?? null;
    const healthPrompt = finiteNonNegInt(health?.prompt_tokens_total);
    const promptTokensTotal = promPrompt ?? healthPrompt;
    const promptSource =
      promPrompt !== null
        ? "vllm:prompt_tokens_total"
        : healthPrompt !== null
          ? "nemochonk_health_prompt"
          : null;

    // Strictly prefer nemochonk_prompt_tokens_cached_total from /metrics;
    // fall back to health.cached_tokens_total ONLY when /metrics is absent.
    // Never fall back to request hit count vllm:prefix_cache_hits_total.
    const promCached =
      prom?.getValue("nemochonk_prompt_tokens_cached_total", undefined, "sum") ??
      null;
    const healthCached = finiteNonNegInt(health?.cached_tokens_total);
    const cachedTokensTotal =
      promCached !== null
        ? promCached
        : prom === null && healthCached !== null
          ? healthCached
          : null;
    const cachedMetricSource =
      promCached !== null
        ? "nemochonk_prompt_tokens_cached_total"
        : prom === null && healthCached !== null
          ? "nemochonk_health_cached"
          : null;

    const prefixHits =
      prom?.getValue("vllm:prefix_cache_hits_total", undefined, "sum") ??
      finiteNonNegInt(health?.prefix_cache_hits);
    const prefixQueries =
      prom?.getValue("vllm:prefix_cache_queries_total", undefined, "sum") ??
      finiteNonNegInt(health?.prefix_cache_queries);
    const prefixCacheHitPct =
      prefixHits !== null && prefixQueries !== null && prefixQueries > 0
        ? round1(Math.min(100, (prefixHits / prefixQueries) * 100))
        : cachedTokensTotal !== null &&
            promptTokensTotal !== null &&
            promptTokensTotal > 0
          ? round1(Math.min(100, (cachedTokensTotal / promptTokensTotal) * 100))
          : null;

    const mtpDraftedTotal =
      prom?.getValue("nemochonk_mtp_drafted_total", undefined, "sum") ??
      finiteNonNegInt(health?.mtp_drafted_total);
    const mtpAcceptedTotal =
      prom?.getValue("nemochonk_mtp_accepted_total", undefined, "sum") ??
      finiteNonNegInt(health?.mtp_accepted_total);
    const copyDraftAcceptedTotal =
      prom?.getValue("nemochonk_copy_draft_accepted_total", undefined, "sum") ??
      finiteNonNegInt(health?.copy_draft_accepted_total);

    const rates = this.computeRates(
      engineId,
      now,
      outputTokensTotal,
      promptTokensTotal,
      cachedTokensTotal,
      mtpDraftedTotal,
      mtpAcceptedTotal,
      cachedMetricSource,
      true,
      outputSource,
      promptSource,
    );

    const mtpAcceptPct =
      rates.mtpRecentAcceptPct ??
      (mtpDraftedTotal !== null &&
      mtpDraftedTotal > 0 &&
      mtpAcceptedTotal !== null
        ? round1(Math.min(100, (mtpAcceptedTotal / mtpDraftedTotal) * 100))
        : null);

    const perModel = prom
      ? this.extractPromPerModelActivity(
          engineId,
          prom,
          {
            running: ["vllm:num_requests_running"],
            waiting: ["vllm:num_requests_waiting"],
            genTokens: ["vllm:generation_tokens_total"],
            promptTokens: ["vllm:prompt_tokens_total"],
            cachedTokens: ["nemochonk_prompt_tokens_cached_total"],
          },
          models,
          now,
        )
      : {
          activeModels: [] as string[],
          currentlyActiveModels: [] as string[],
          mostRecentModel: null as string | null,
        };

    const primaryModel =
      perModel.activeModels[0] ??
      perModel.mostRecentModel ??
      models[0] ??
      null;
    const singleLive =
      primaryModel &&
      ((activeRequests ?? 0) > 0 ||
        (waitingRequests ?? 0) > 0 ||
        (rates.decodeDeltaTps ?? 0) > 0.1 ||
        (rates.prefillDeltaTps ?? 0) > 1)
        ? [primaryModel]
        : [];
    const currentlyActiveModels =
      perModel.currentlyActiveModels.length > 0
        ? perModel.currentlyActiveModels
        : singleLive;
    const activeModels =
      perModel.activeModels.length > 0 ? perModel.activeModels : singleLive;
    const residentModels = status === "warming" ? [] : models;

    const vision =
      typeof health?.vision === "boolean"
        ? health.vision
        : oai.modalities.includes("vision")
          ? true
          : null;
    const modalities: string[] =
      oai.modalities.length > 0 ? [...oai.modalities] : ["text"];
    if (vision === true && !modalities.includes("vision")) {
      modalities.push("vision");
    }

    const device =
      typeof health?.device === "string" && health.device.trim()
        ? health.device.trim()
        : null;
    const sm =
      typeof health?.sm === "string" && health.sm.trim()
        ? health.sm.trim()
        : null;

    const tokenCounterSources: EngineTokenCounterSources | undefined =
      promptSource || cachedMetricSource || outputSource
        ? {
            ...(promptSource ? { prompt: promptSource } : {}),
            ...(cachedMetricSource ? { cached: cachedMetricSource } : {}),
            ...(outputSource ? { output: outputSource } : {}),
          }
        : undefined;

    const ttftMedianSec =
      prom?.getHistogramQuantile("vllm:time_to_first_token_seconds", 0.5) ??
      null;
    const ttftP95Sec =
      prom?.getHistogramQuantile("vllm:time_to_first_token_seconds", 0.95) ??
      null;
    const tpotMedianSec =
      prom?.getHistogramQuantile("vllm:inter_token_latency_seconds", 0.5) ??
      prom?.getHistogramQuantile("vllm:time_per_output_token_seconds", 0.5) ??
      null;

    const extra: Record<string, unknown> = {
      backendSummary: device
        ? `NemoChonk-Engine · ${device}${sm ? ` (SM ${sm})` : ""}`
        : "NemoChonk-Engine",
      ...(cachedMetricSource ? { cachedMetricSource } : {}),
      ...(kvUsedTokens !== null ? { kvUsedTokens } : {}),
      ...(kvCapacityTokens !== null
        ? { kvCapacityTokens, kvPoolTokens: kvCapacityTokens }
        : {}),
      ...(kvPaged !== null ? { kvPaged } : {}),
      ...(kvUsedPages !== null ? { kvUsedPages } : {}),
      ...(kvTotalPages !== null ? { kvTotalPages } : {}),
      ...(copyDraftAcceptedTotal !== null ? { copyDraftAcceptedTotal } : {}),
      ...(vision !== null ? { vision } : {}),
      ...(device !== null ? { device } : {}),
      ...(sm !== null ? { sm } : {}),
      ...(prefixHits !== null ? { prefixCacheHits: prefixHits } : {}),
      ...(prefixQueries !== null ? { prefixCacheQueries: prefixQueries } : {}),
      ...(authRequired ? { authRequired: true } : {}),
    };

    return {
      id: engineId,
      nodeId,
      port,
      via,
      backend: "nemochonk",
      version:
        typeof health?.version === "string" && health.version.trim()
          ? health.version.trim()
          : null,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status,
      model: primaryModel,
      models,
      activeModels,
      currentlyActiveModels,
      residentModels,
      promptIncludesCached: true,
      contextLength,
      modalities,
      vision,
      drafter:
        mtpDraftedTotal !== null || copyDraftAcceptedTotal !== null
          ? true
          : null,
      parallelSlots: maxConcurrency,
      slots: {
        total: maxConcurrency,
        running: activeRequests,
        waiting: waitingRequests,
        prefilling: null,
        decoding: null,
        idle: idleSlots,
      },
      decodeTps: rates.decodeDeltaTps,
      prefillTps: rates.prefillDeltaTps,
      cachedPrefillTps: rates.cachedPrefillDeltaTps,
      kvCachePct,
      kvCacheUsedBytes: null,
      kvCacheTotalBytes: null,
      kvPagesTotal: kvTotalPages,
      kvPagesFree,
      kvPagesCached: null,
      prefixCacheHitPct,
      mtpDraftedTotal,
      mtpAcceptedTotal,
      mtpAcceptPct,
      ttftMedianSec: ttftMedianSec !== null ? round2(ttftMedianSec) : null,
      ttftP95Sec: ttftP95Sec !== null ? round2(ttftP95Sec) : null,
      tpotMedianSec: tpotMedianSec !== null ? round2(tpotMedianSec) : null,
      promptTokensTotal,
      cachedTokensTotal,
      outputTokensTotal,
      ...(tokenCounterSources ? { tokenCounterSources } : {}),
      activeRequests,
      queuedRequests: waitingRequests,
      deviceMemBytes: null,
      deviceMemPeakBytes: null,
      uptimeSec: null,
      containerName,
      extra,
    };
  }

  private parseTundra(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    health: Record<string, unknown> | null,
    modelsJson: Record<string, unknown> | null,
    prom: PromRegistry | null,
    metricsJson: Record<string, unknown> | null,
    statusJson: Record<string, unknown> | null,
    authBlocked: boolean,
    containerName: string | null,
    now: number,
  ): EngineSnapshot {
    return this.parseStrataFamily(
      "tundra",
      engineId,
      nodeId,
      port,
      via,
      health,
      modelsJson,
      prom,
      metricsJson,
      statusJson,
      authBlocked,
      containerName,
      now,
    );
  }

  private parseStrata(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    health: Record<string, unknown> | null,
    modelsJson: Record<string, unknown> | null,
    prom: PromRegistry | null,
    metricsJson: Record<string, unknown> | null,
    statusJson: Record<string, unknown> | null,
    authBlocked: boolean,
    containerName: string | null,
    now: number,
  ): EngineSnapshot {
    return this.parseStrataFamily(
      "strata",
      engineId,
      nodeId,
      port,
      via,
      health,
      modelsJson,
      prom,
      metricsJson,
      statusJson,
      authBlocked,
      containerName,
      now,
    );
  }

  private parseStrataFamily(
    backend: "strata" | "tundra",
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    health: Record<string, unknown> | null,
    modelsJson: Record<string, unknown> | null,
    prom: PromRegistry | null,
    metricsJson: Record<string, unknown> | null,
    statusJson: Record<string, unknown> | null,
    authBlocked: boolean,
    containerName: string | null,
    now: number,
  ): EngineSnapshot {
    const metricPrefix = backend === "tundra" ? "tundra" : "strata";
    const displayName = backend === "tundra" ? "Tundra" : "Strata";
    const numOrNull = (v: unknown): number | null =>
      typeof v === "number" && Number.isFinite(v) ? v : null;
    const validNonNegCount = (v: number | null): number | null =>
      v !== null && Number.isFinite(v) && v >= 0 ? Math.floor(v) : null;

    const oai = this.extractOpenAiModelDetails(modelsJson);
    const metricsEngine = isPlainObject(metricsJson?.engine)
      ? (metricsJson!.engine as Record<string, unknown>)
      : null;
    const metricsLive = isPlainObject(metricsJson?.live)
      ? (metricsJson!.live as Record<string, unknown>)
      : null;
    const metricsTotals = isPlainObject(metricsJson?.totals)
      ? (metricsJson!.totals as Record<string, unknown>)
      : null;
    const metricsHw = isPlainObject(metricsJson?.hardware)
      ? (metricsJson!.hardware as Record<string, unknown>)
      : null;
    const metricsRequests = Array.isArray(metricsJson?.requests)
      ? (metricsJson!.requests as Record<string, unknown>[])
      : [];
    const lastReq =
      metricsRequests.length > 0 && isPlainObject(metricsRequests[0])
        ? metricsRequests[0]
        : null;

    const statusContext = isPlainObject(statusJson?.context)
      ? (statusJson!.context as Record<string, unknown>)
      : null;
    const statusConcurrency = isPlainObject(statusJson?.concurrency)
      ? (statusJson!.concurrency as Record<string, unknown>)
      : null;
    const statusVision = isPlainObject(statusJson?.vision)
      ? (statusJson!.vision as Record<string, unknown>)
      : null;
    const statusImageGen = isPlainObject(statusJson?.image_generation)
      ? (statusJson!.image_generation as Record<string, unknown>)
      : null;
    const statusActivity = isPlainObject(statusJson?.activity)
      ? (statusJson!.activity as Record<string, unknown>)
      : null;
    const statusLastTimings = isPlainObject(statusJson?.last_timings)
      ? (statusJson!.last_timings as Record<string, unknown>)
      : null;
    const statusKv = isPlainObject(statusJson?.kv)
      ? (statusJson!.kv as Record<string, unknown>)
      : null;
    const statusMachine = isPlainObject(statusJson?.machine)
      ? (statusJson!.machine as Record<string, unknown>)
      : null;
    const statusMachineGpu = isPlainObject(statusMachine?.gpu)
      ? (statusMachine!.gpu as Record<string, unknown>)
      : null;

    // Exclude alias duplicates from primary list while preserving non-alias models
    const rawModelsData = Array.isArray(modelsJson?.data)
      ? (modelsJson!.data as Record<string, unknown>[])
      : [];
    const canonicalModelEntries = rawModelsData.filter(
      (m) => isPlainObject(m) && !("alias_of" in m),
    );
    const canonicalModels = canonicalModelEntries
      .map((m) => (typeof m.id === "string" ? m.id : null))
      .filter((id): id is string => id !== null);
    const readCatalogStatus = (m: Record<string, unknown>): string | null => {
      if (isPlainObject(m.status) && typeof m.status.value === "string") {
        return m.status.value.trim().toLowerCase();
      }
      if (typeof m.status === "string") {
        return m.status.trim().toLowerCase();
      }
      return null;
    };
    const isCatalogStatusUnloaded = (st: string | null | undefined): boolean =>
      st === "unloaded" || st === "not_loaded";
    const catalogStatusById = new Map<string, string>();
    for (const m of canonicalModelEntries) {
      if (typeof m.id !== "string") continue;
      const st = readCatalogStatus(m);
      if (st) catalogStatusById.set(m.id, st);
    }
    const catalogAllUnloaded =
      canonicalModelEntries.length > 0 &&
      canonicalModelEntries.every((m) =>
        isCatalogStatusUnloaded(readCatalogStatus(m)),
      );
    const catalogAnyLoaded = canonicalModelEntries.some(
      (m) => readCatalogStatus(m) === "loaded",
    );

    const primaryModel =
      (typeof health?.model === "string" && health.model.trim()) ||
      (typeof statusJson?.model === "string" && statusJson.model.trim()) ||
      (typeof metricsEngine?.model === "string" && metricsEngine.model.trim()) ||
      canonicalModels[0] ||
      oai.primaryModel ||
      null;

    const models = Array.from(
      new Set([
        ...(primaryModel ? [primaryModel] : []),
        ...(canonicalModels.length > 0 ? canonicalModels : oai.models),
      ]),
    );

    // Determine live state ("unloaded" | "idle" | "reading" | "generating")
    // Keep Prometheus and JSON /metrics live evidence coherent: prefer Prometheus
    // when present, allow compatible JSON fields only when Prometheus omits them
    // and agrees on activity/phase, and NEVER revive stale JSON active state
    // when Prometheus reports idle/0 running or a different phase (P2).
    let promLiveState: string | null = null;
    if (prom) {
      for (const candidate of ["generating", "reading", "idle", "unloaded"]) {
        if (prom.getValue(`${metricPrefix}:live_state`, { state: candidate }) === 1) {
          promLiveState = candidate;
          break;
        }
      }
    }
    const jsonLiveState: string | null =
      typeof metricsLive?.state === "string" ? metricsLive.state : null;
    const promRunningRaw = validNonNegCount(
      prom?.getValue("vllm:num_requests_running", undefined, "sum") ?? null,
    );
    const promTokSRaw = prom?.getValue(`${metricPrefix}:live_tok_s`) ?? null;
    const promPrefillTokSRaw =
      prom?.getValue(`${metricPrefix}:live_prefill_tok_s_mean`) ?? null;
    const hasPromLive = Boolean(
      prom &&
        (promLiveState !== null ||
          promRunningRaw !== null ||
          promTokSRaw !== null),
    );
    const hasJsonLive = Boolean(metricsLive);
    const jsonIsActiveState =
      jsonLiveState === "reading" || jsonLiveState === "generating";
    const jsonRunningRaw = validNonNegCount(numOrNull(metricsLive?.running));
    const rawJsonSlotsArr = Array.isArray(metricsLive?.slots)
      ? (metricsLive!.slots as Record<string, unknown>[])
      : null;
    const rawJsonActiveSlots = rawJsonSlotsArr
      ? rawJsonSlotsArr.filter(
          (s) =>
            isPlainObject(s) &&
            (s.state === "reading" ||
              s.state === "generating" ||
              s.state === "decoding"),
        ).length
      : null;
    const jsonInferredRunning =
      jsonRunningRaw ??
      (rawJsonActiveSlots !== null && rawJsonActiveSlots > 0
        ? rawJsonActiveSlots
        : null);
    const promJsonRunningConflict =
      promRunningRaw !== null &&
      ((jsonInferredRunning !== null &&
        jsonInferredRunning !== promRunningRaw) ||
        (rawJsonActiveSlots !== null && rawJsonActiveSlots > promRunningRaw));
    const jsonLiveCompatible =
      hasJsonLive &&
      (!hasPromLive ||
        (!promJsonRunningConflict &&
          promRunningRaw !== 0 &&
          promLiveState !== "idle" &&
          promLiveState !== "unloaded" &&
          (promLiveState === null ||
            jsonLiveState === null ||
            promLiveState === jsonLiveState) &&
          !(
            promRunningRaw !== null &&
            promRunningRaw > 0 &&
            (jsonLiveState === "idle" || jsonLiveState === "unloaded")
          )));

    let liveState: string | null = hasPromLive
      ? (promLiveState ??
          (promRunningRaw === 0
            ? jsonLiveState === "unloaded"
              ? "unloaded"
              : "idle"
            : jsonLiveCompatible
              ? jsonLiveState
              : null))
      : jsonLiveState;

    const explicitBackendLoaded =
      health?.loaded === true ||
      health?.model_loaded === true ||
      statusJson?.loaded === true ||
      statusJson?.model_loaded === true ||
      metricsEngine?.loaded === true ||
      metricsEngine?.model_loaded === true;
    const explicitUnloaded =
      health?.loaded === false ||
      health?.model_loaded === false ||
      statusJson?.loaded === false ||
      statusJson?.model_loaded === false ||
      metricsEngine?.loaded === false ||
      metricsEngine?.model_loaded === false ||
      liveState === "unloaded" ||
      (!explicitBackendLoaded && catalogAllUnloaded);
    const explicitLoaded =
      !explicitUnloaded && (explicitBackendLoaded || catalogAnyLoaded);
    const isLoaded = explicitUnloaded
      ? false
      : explicitLoaded
        ? true
        : liveState !== "unloaded";
    if (!isLoaded) {
      liveState = "unloaded";
    }

    const rawHealthStatus = String(health?.status ?? "ok").toLowerCase();
    const status: EngineSnapshot["status"] =
      rawHealthStatus === "loading" || rawHealthStatus === "warming"
        ? "warming"
        : rawHealthStatus === "ok" ||
            rawHealthStatus === "healthy" ||
            rawHealthStatus === "ready"
          ? "online"
          : "degraded";

    const rawEngineVersion =
      (typeof statusJson?.engine === "string" && statusJson.engine.trim()) ||
      (typeof metricsEngine?.version === "string" &&
        metricsEngine.version.trim()) ||
      (typeof health?.version === "string" && health.version.trim()) ||
      null;
    const rawProductVersion =
      (typeof statusJson?.product_version === "string" &&
        statusJson.product_version.trim()) ||
      (typeof metricsJson?.product_version === "string" &&
        metricsJson.product_version.trim()) ||
      (typeof health?.version === "string" && health.version.trim()) ||
      null;
    const rawPreferredVersion =
      backend === "tundra"
        ? (rawProductVersion ?? rawEngineVersion)
        : rawEngineVersion;
    let version: string | null = rawPreferredVersion;
    if (rawPreferredVersion) {
      const semverMatch = /(\d+\.\d+\.\d+(?:[-+][0-9a-zA-Z.]+)?)$/.exec(
        rawPreferredVersion,
      );
      if (semverMatch) version = semverMatch[1];
    }

    const contextLength =
      numOrNull(health?.max_context) ??
      numOrNull(statusJson?.cache_max_tokens) ??
      numOrNull(statusContext?.native) ??
      prom?.getValue(`${metricPrefix}:engine_max_context`) ??
      numOrNull(metricsEngine?.max_context) ??
      oai.contextLength;

    // Vision & modalities
    const firstArch = isPlainObject(oai.firstObj?.architecture)
      ? (oai.firstObj!.architecture as Record<string, unknown>)
      : null;
    const archInputMods = Array.isArray(firstArch?.input_modalities)
      ? firstArch!.input_modalities.filter((x): x is string => typeof x === "string")
      : [];
    const vision =
      typeof health?.images === "boolean"
        ? health.images
        : typeof statusVision?.enabled === "boolean"
          ? statusVision.enabled
          : typeof metricsEngine?.images === "boolean"
            ? metricsEngine.images
            : archInputMods.includes("image") ||
                oai.modalities.includes("vision")
              ? true
              : null;
    const imageGenEnabled =
      health?.image_generation === true || statusImageGen?.enabled === true;

    const modalities: string[] = ["text"];
    if (vision === true && !modalities.includes("vision")) {
      modalities.push("vision");
    }
    if (imageGenEnabled && !modalities.includes("image-gen")) {
      modalities.push("image-gen");
    }

    // Cumulative token counters (vllm:prompt_tokens_total / totals.prompt_tokens include reused prefix tokens)
    const promptTokensTotal =
      prom?.getValue("vllm:prompt_tokens_total", undefined, "sum") ??
      numOrNull(metricsTotals?.prompt_tokens) ??
      null;
    const cachedTokensTotal =
      prom?.getValue("vllm:prefix_cache_hits_total", undefined, "sum") ??
      numOrNull(metricsTotals?.reused) ??
      null;
    const outputTokensTotal =
      prom?.getValue("vllm:generation_tokens_total", undefined, "sum") ??
      numOrNull(metricsTotals?.output_tokens) ??
      null;

    // Speculative decoding / DFlash 2 / MTP counters
    const mtpDraftedTotal =
      prom?.getValue(
        "vllm:spec_decode_num_draft_tokens_total",
        undefined,
        "sum",
      ) ??
      prom?.getValue(`${metricPrefix}:drafts_offered_total`, undefined, "sum") ??
      numOrNull(metricsTotals?.drafts_offered) ??
      null;
    const mtpAcceptedTotal =
      prom?.getValue(
        "vllm:spec_decode_num_accepted_tokens_total",
        undefined,
        "sum",
      ) ??
      prom?.getValue(`${metricPrefix}:drafts_accepted_total`, undefined, "sum") ??
      numOrNull(metricsTotals?.drafts_accepted) ??
      null;

    const rates = this.computeRates(
      engineId,
      now,
      outputTokensTotal,
      promptTokensTotal,
      cachedTokensTotal,
      mtpDraftedTotal,
      mtpAcceptedTotal,
    );

    // Live throughput gauges (reported in real-time while streaming, before finished totals increment).
    // Prefer Prometheus gauges when present; fall back to JSON gauges ONLY when
    // JSON live state is compatible with the Prometheus snapshot.
    const liveDecodeRaw =
      promTokSRaw ?? (jsonLiveCompatible ? numOrNull(metricsLive?.tok_s) : null);
    const livePrefillRaw =
      promPrefillTokSRaw ??
      (jsonLiveCompatible ? numOrNull(metricsLive?.prefill_tok_s_mean) : null);
    const liveDecode =
      liveDecodeRaw !== null && liveDecodeRaw <= MAX_PLAUSIBLE_DECODE_TPS
        ? round1(Math.max(0, liveDecodeRaw))
        : null;
    const livePrefill =
      livePrefillRaw !== null && livePrefillRaw <= MAX_PLAUSIBLE_PREFILL_TPS
        ? round1(Math.max(0, livePrefillRaw))
        : null;

    let decodeTps =
      liveDecode !== null && liveDecode > 0
        ? liveDecode
        : rates.decodeDeltaTps !== null && rates.decodeDeltaTps > 0
          ? rates.decodeDeltaTps
          : (liveDecode ?? rates.decodeDeltaTps);

    let prefillTps =
      livePrefill !== null && livePrefill > 0
        ? livePrefill
        : rates.prefillDeltaTps !== null && rates.prefillDeltaTps > 0
          ? rates.prefillDeltaTps
          : (livePrefill ?? rates.prefillDeltaTps);

    let cachedPrefillTps = rates.cachedPrefillDeltaTps;

    // Batch slots & request queue
    const statusInFlight = validNonNegCount(numOrNull(statusActivity?.in_flight));
    const hasLiveMetrics = hasPromLive || hasJsonLive;
    const hasActivityEvidence = hasLiveMetrics || statusInFlight !== null;
    const liveSlotsArr =
      jsonLiveCompatible && Array.isArray(metricsLive?.slots)
        ? (metricsLive!.slots as Record<string, unknown>[])
        : null;

    const promSlotIdle = validNonNegCount(
      prom?.getValue(`${metricPrefix}:live_slots`, { state: "idle" }) ?? null,
    );
    const promSlotReading = validNonNegCount(
      prom?.getValue(`${metricPrefix}:live_slots`, { state: "reading" }) ?? null,
    );
    const promSlotGenerating = validNonNegCount(
      prom?.getValue(`${metricPrefix}:live_slots`, { state: "generating" }) ??
        null,
    );
    const promSlotsTotal =
      promSlotIdle !== null ||
      promSlotReading !== null ||
      promSlotGenerating !== null
        ? (promSlotIdle ?? 0) +
          (promSlotReading ?? 0) +
          (promSlotGenerating ?? 0)
        : null;

    const jsonSlotsReading = liveSlotsArr
      ? liveSlotsArr.filter(
          (s) => isPlainObject(s) && s.state === "reading",
        ).length
      : null;
    const jsonSlotsGenerating = liveSlotsArr
      ? liveSlotsArr.filter(
          (s) =>
            isPlainObject(s) &&
            (s.state === "generating" || s.state === "decoding"),
        ).length
      : null;
    const jsonSlotsIdle = liveSlotsArr
      ? liveSlotsArr.filter((s) => isPlainObject(s) && s.state === "idle").length
      : null;

    const parallelSlots =
      validNonNegCount(numOrNull(statusConcurrency?.serving)) ??
      validNonNegCount(numOrNull(metricsLive?.parallel)) ??
      (liveSlotsArr && liveSlotsArr.length > 0 ? liveSlotsArr.length : null) ??
      (promSlotsTotal !== null && promSlotsTotal > 0 ? promSlotsTotal : null) ??
      (hasLiveMetrics ? 1 : null);

    let prefilling: number | null;
    let decoding: number | null;
    let running: number | null;
    let waiting: number | null;

    if (hasPromLive) {
      prefilling =
        promSlotReading ??
        jsonSlotsReading ??
        (liveState === "reading" ? 1 : liveState !== null ? 0 : null);
      decoding =
        promSlotGenerating ??
        jsonSlotsGenerating ??
        (liveState === "generating" ? 1 : liveState !== null ? 0 : null);
      running =
        promRunningRaw ??
        (liveState === "reading" || liveState === "generating" ? 1 : 0);
      const promWaiting = validNonNegCount(
        prom?.getValue("vllm:num_requests_waiting", undefined, "sum") ?? null,
      );
      const jsonQueued = jsonLiveCompatible ? numOrNull(metricsLive?.queued) : null;
      const jsonWaiting = jsonLiveCompatible ? numOrNull(metricsLive?.waiting) : null;
      waiting =
        promWaiting ??
        (jsonQueued !== null || jsonWaiting !== null
          ? Math.max(0, Math.floor((jsonQueued ?? 0) + (jsonWaiting ?? 0)))
          : null);
    } else if (hasJsonLive) {
      prefilling =
        jsonSlotsReading ?? (liveState === "reading" ? 1 : 0);
      decoding =
        jsonSlotsGenerating ?? (liveState === "generating" ? 1 : 0);
      running =
        validNonNegCount(numOrNull(metricsLive?.running)) ??
        (liveState === "reading" || liveState === "generating" ? 1 : 0);
      const jsonQueued = numOrNull(metricsLive?.queued);
      const jsonWaiting = numOrNull(metricsLive?.waiting);
      waiting =
        jsonQueued !== null || jsonWaiting !== null
          ? Math.max(0, Math.floor((jsonQueued ?? 0) + (jsonWaiting ?? 0)))
          : null;
    } else if (statusInFlight !== null) {
      // /v1/status reports in_flight without phase breakdown or live TPS:
      // keep running/waiting/idle coherent and phase/TPS honestly null when active.
      running =
        parallelSlots !== null
          ? Math.min(statusInFlight, parallelSlots)
          : statusInFlight;
      waiting =
        parallelSlots !== null
          ? Math.max(0, statusInFlight - parallelSlots)
          : statusInFlight === 0
            ? 0
            : null;
      prefilling = statusInFlight === 0 ? 0 : null;
      decoding = statusInFlight === 0 ? 0 : null;
    } else {
      running = null;
      waiting = null;
      prefilling = null;
      decoding = null;
    }

    // Strata/Tundra's solo path runs outside batch slots (live_slots stays idle=1 while running=1 & live_state=generating/reading)
    if (running !== null && running > 0) {
      const slotActive = (prefilling ?? 0) + (decoding ?? 0);
      if (slotActive < running) {
        const soloActive = running - slotActive;
        if (liveState === "reading") {
          prefilling = (prefilling ?? 0) + soloActive;
        } else if (liveState === "generating") {
          decoding = (decoding ?? 0) + soloActive;
        }
      } else if (slotActive > running) {
        // Hard coherence guard: active phase slot counts must never exceed running
        if (liveState === "reading") {
          prefilling = running;
          decoding = 0;
        } else if (liveState === "generating") {
          decoding = running;
          prefilling = 0;
        } else {
          prefilling = null;
          decoding = null;
        }
      }
    }

    // Prioritize explicit unloaded (`loaded === false` / `model_loaded === false`) and
    // observed idle (`running === 0` with no waiting/active slots) over lingering gauges
    // or trailing counter-delta rates (P2).
    const explicitlyIdle =
      !isLoaded ||
      (running === 0 &&
        (waiting ?? 0) === 0 &&
        (liveState === "idle" ||
          (liveState !== "reading" &&
            liveState !== "generating" &&
            (prefilling ?? 0) === 0 &&
            (decoding ?? 0) === 0)));

    if (!isLoaded) {
      running = hasActivityEvidence ? 0 : null;
      waiting = hasActivityEvidence ? 0 : null;
      prefilling = hasActivityEvidence ? 0 : null;
      decoding = hasActivityEvidence ? 0 : null;
      decodeTps = hasLiveMetrics ? 0 : null;
      prefillTps = hasLiveMetrics ? 0 : null;
      cachedPrefillTps = null;
    } else if (explicitlyIdle) {
      prefilling = hasActivityEvidence ? 0 : null;
      decoding = hasActivityEvidence ? 0 : null;
      decodeTps = hasActivityEvidence ? 0 : null;
      prefillTps = hasActivityEvidence ? 0 : null;
      cachedPrefillTps = null;
    } else if (running === 0) {
      // Never report positive decoding/prefilling when observed running === 0
      prefilling = hasActivityEvidence ? 0 : null;
      decoding = hasActivityEvidence ? 0 : null;
    }

    const idle =
      parallelSlots !== null && running !== null
        ? Math.max(0, parallelSlots - running)
        : (promSlotIdle ?? jsonSlotsIdle ?? null);

    // KV cache usage % (vllm:kv_cache_usage_perc is emitted in 0..1 fraction by Strata/Tundra).
    // Only reuse JSON live prompt/generated counts when JSON live state is compatible
    // with Prometheus (same active phase — never mix JSON generating counts into a
    // newer Prometheus reading request).
    let kvCachePct: number | null = null;
    const kvRaw = prom?.getValue("vllm:kv_cache_usage_perc") ?? null;
    const jsonContextCoherent =
      jsonLiveCompatible &&
      jsonIsActiveState &&
      (promLiveState === null || promLiveState === jsonLiveState);
    const strataLivePromptTok =
      !explicitlyIdle && jsonContextCoherent && metricsLive
        ? numOrNull(metricsLive.prompt_tokens)
        : null;
    const strataLiveGenTok =
      !explicitlyIdle && jsonContextCoherent && metricsLive
        ? numOrNull(metricsLive.generated)
        : null;
    // Require explicit observed prompt_tokens > 0 (never turn missing prompt_tokens into 0!)
    const observedContextTokens =
      running === 1 &&
      strataLivePromptTok !== null &&
      strataLivePromptTok > 0 &&
      (liveState === "reading" ||
        (strataLiveGenTok !== null && strataLiveGenTok >= 0))
        ? Math.round(strataLivePromptTok + (strataLiveGenTok ?? 0))
        : null;
    if (kvRaw !== null) {
      kvCachePct = round1(Math.min(100, Math.max(0, kvRaw <= 1 ? kvRaw * 100 : kvRaw)));
    } else if (
      contextLength !== null &&
      contextLength > 0 &&
      jsonContextCoherent &&
      metricsLive
    ) {
      const usedTok =
        (numOrNull(metricsLive.prompt_tokens) ?? 0) +
        (numOrNull(metricsLive.generated) ?? 0);
      kvCachePct = round1(Math.min(100, Math.max(0, (usedTok / contextLength) * 100)));
    } else if (hasLiveMetrics && liveState === "idle") {
      kvCachePct = 0;
    }

    // Prefix cache hit %
    const prefixQueries =
      prom?.getValue("vllm:prefix_cache_queries_total", undefined, "sum") ??
      promptTokensTotal;
    const prefixHits =
      prom?.getValue("vllm:prefix_cache_hits_total", undefined, "sum") ??
      cachedTokensTotal;
    let prefixCacheHitPct: number | null = null;
    if (
      prefixQueries !== null &&
      prefixHits !== null &&
      prefixQueries > 0
    ) {
      prefixCacheHitPct = round1(
        Math.min(100, Math.max(0, (prefixHits / prefixQueries) * 100)),
      );
    }

    const mtpAcceptPct =
      rates.mtpRecentAcceptPct ??
      (mtpDraftedTotal !== null &&
      mtpAcceptedTotal !== null &&
      mtpDraftedTotal > 0
        ? round1(Math.min(100, (mtpAcceptedTotal / mtpDraftedTotal) * 100))
        : null);

    const draftingRaw =
      typeof metricsEngine?.drafting === "string"
        ? metricsEngine.drafting.trim().toLowerCase()
        : "";
    const draftingDisabled =
      draftingRaw === "off" || draftingRaw === "none" || draftingRaw === "false";
    const statusLastDraftN = numOrNull(statusLastTimings?.draft_n);
    const draftingEnabled =
      (mtpDraftedTotal !== null && mtpDraftedTotal > 0) ||
      (statusLastDraftN !== null && statusLastDraftN > 0) ||
      (draftingRaw !== "" && !draftingDisabled);
    const drafter = draftingEnabled
      ? true
      : draftingDisabled
        ? false
        : null;
    const speculativeMode =
      draftingRaw !== "" && !draftingDisabled ? draftingRaw : null;

    // Latency histograms from Prometheus
    const ttftMedianSec =
      prom?.getHistogramQuantile("vllm:time_to_first_token_seconds", 0.5) ??
      null;
    const ttftP95Sec =
      prom?.getHistogramQuantile("vllm:time_to_first_token_seconds", 0.95) ??
      null;
    const tpotMedianSec =
      prom?.getHistogramQuantile("vllm:inter_token_latency_seconds", 0.5) ??
      null;

    // Device memory footprint
    const promGpuMemUsed =
      prom?.getValue(`${metricPrefix}:gpu_mem_used_bytes`, undefined, "sum") ??
      null;
    const statusGpuMemMiB = numOrNull(statusMachineGpu?.used_mib);
    const deviceMemBytes =
      promGpuMemUsed !== null && promGpuMemUsed > 0
        ? Math.round(promGpuMemUsed)
        : numOrNull(metricsHw?.gpu_mem_used) ??
          (statusGpuMemMiB !== null && statusGpuMemMiB > 0
            ? Math.round(statusGpuMemMiB * 1024 * 1024)
            : null);

    const uptimeSec = numOrNull(statusJson?.uptime_s);

    // Last-turn speed & expert cache telemetry (shown by EngineDetailCard when idle)
    const lastDecodeTpsRaw =
      prom?.getValue(`${metricPrefix}:last_decode_tok_s`) ??
      numOrNull(lastReq?.decode_tok_s) ??
      numOrNull(statusLastTimings?.predicted_per_second) ??
      null;
    const lastPrefillTpsRaw =
      numOrNull(statusLastTimings?.prompt_per_second) ??
      numOrNull(lastReq?.prefill_tok_s) ??
      null;
    const lastExpertHitRate =
      prom?.getValue(`${metricPrefix}:last_hit_rate`) ??
      numOrNull(lastReq?.hit_rate) ??
      null;

    // Resolve KV cache dtype from /metrics JSON (`kv_dtype` / `kv`) or /v1/status (`kv.engine` / `kv.effective`)
    let rawKvDtype: string | null =
      typeof metricsEngine?.kv_dtype === "string" &&
      metricsEngine.kv_dtype.trim()
        ? metricsEngine.kv_dtype.trim()
        : typeof metricsEngine?.kv === "string" && metricsEngine.kv.trim()
          ? metricsEngine.kv.trim()
          : null;
    if (!rawKvDtype && statusKv) {
      if (Array.isArray(statusKv.engine)) {
        const kvFlagIdx = statusKv.engine.findIndex(
          (item) => typeof item === "string" && item.trim() === "--kv",
        );
        const kvFlagVal =
          kvFlagIdx >= 0 ? statusKv.engine[kvFlagIdx + 1] : null;
        if (typeof kvFlagVal === "string" && kvFlagVal.trim()) {
          rawKvDtype = kvFlagVal.trim();
        }
      }
      if (
        !rawKvDtype &&
        typeof statusKv.effective === "string" &&
        statusKv.effective.trim()
      ) {
        rawKvDtype = statusKv.effective.trim();
      }
    }
    const kvCacheDtype = rawKvDtype;

    const isActiveNow =
      !explicitlyIdle &&
      isLoaded &&
      ((running ?? 0) > 0 ||
        (waiting ?? 0) > 0 ||
        liveState === "reading" ||
        liveState === "generating" ||
        (decodeTps ?? 0) > 0.1 ||
        (prefillTps ?? 0) > 1);
    const activeModels = isActiveNow && primaryModel ? [primaryModel] : [];
    const residentModels = models.filter((id) => {
      const st = catalogStatusById.get(id);
      if (st === "loaded") {
        // Preserve independently loaded secondary models (e.g. Tundra image
        // generation service) even while the primary chat LLM is unloaded.
        if (!isLoaded && id === primaryModel) return false;
        return true;
      }
      if (!isLoaded) return false;
      if (
        isCatalogStatusUnloaded(st) &&
        !(explicitBackendLoaded && id === primaryModel)
      ) {
        return false;
      }
      return true;
    });

    const family =
      typeof health?.family === "string" && health.family.trim()
        ? health.family.trim()
        : null;
    const authRequired =
      health?.api_key === true || authBlocked;

    return {
      id: engineId,
      nodeId,
      port,
      via,
      backend,
      version,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status,
      model: primaryModel,
      models,
      activeModels,
      currentlyActiveModels: activeModels,
      residentModels,
      promptIncludesCached: true,
      contextLength,
      observedContextTokens,
      modalities,
      vision,
      drafter,
      parallelSlots,
      slots: {
        total: parallelSlots,
        running,
        waiting,
        prefilling,
        decoding,
        idle,
      },
      decodeTps,
      prefillTps,
      cachedPrefillTps,
      kvCachePct,
      kvCacheUsedBytes: null,
      kvCacheTotalBytes: null,
      kvPagesTotal: null,
      kvPagesFree: null,
      kvPagesCached: null,
      prefixCacheHitPct,
      mtpDraftedTotal,
      mtpAcceptedTotal,
      mtpAcceptPct,
      ttftMedianSec: ttftMedianSec !== null ? round2(ttftMedianSec) : null,
      ttftP95Sec: ttftP95Sec !== null ? round2(ttftP95Sec) : null,
      tpotMedianSec: tpotMedianSec !== null ? round2(tpotMedianSec) : null,
      promptTokensTotal,
      cachedTokensTotal,
      outputTokensTotal,
      activeRequests: running,
      deviceMemBytes,
      deviceMemPeakBytes: null,
      uptimeSec,
      containerName,
      extra: {
        family,
        engineBinary: rawEngineVersion,
        ...(rawProductVersion ? { productVersion: rawProductVersion } : {}),
        liveState,
        loaded: isLoaded,
        authRequired,
        kvCacheDtype,
        ...(speculativeMode ? { speculativeMode } : {}),
        backendSummary: family ? `${displayName} · ${family}` : displayName,
        lastDecodeTps:
          lastDecodeTpsRaw !== null ? round1(lastDecodeTpsRaw) : null,
        lastPrefillTps:
          lastPrefillTpsRaw !== null ? round1(lastPrefillTpsRaw) : null,
        lastExpertHitRate:
          lastExpertHitRate !== null ? round1(lastExpertHitRate) : null,
        requestsTotal:
          prom?.getValue("vllm:request_success_total", undefined, "sum") ??
          prom?.getValue(`${metricPrefix}:requests_total`, undefined, "sum") ??
          numOrNull(metricsTotals?.requests) ??
          null,
      },
    };
  }

  private parseMtplx(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    health: Record<string, unknown> | null,
    healthStatus: number | null,
    modelsJson: Record<string, unknown> | null,
    modelsStatus: number | null,
    metricsJson: Record<string, unknown> | null,
    metricsStatus: number | null,
    snapshotJson: Record<string, unknown> | null,
    snapshotStatus: number | null,
    containerName: string | null,
    now: number,
  ): EngineSnapshot {
    const oai = this.extractOpenAiModelDetails(modelsJson);
    const rawModelsData = Array.isArray(modelsJson?.data)
      ? (modelsJson!.data as unknown[]).filter(isPlainObject)
      : [];

    const authStatusCode: 401 | 403 | null =
      [healthStatus, modelsStatus, metricsStatus, snapshotStatus].includes(403)
        ? 403
        : [healthStatus, modelsStatus, metricsStatus, snapshotStatus].includes(401)
          ? 401
          : null;
    const authRequired = authStatusCode !== null;
    const hasAny2xx = [
      healthStatus,
      modelsStatus,
      metricsStatus,
      snapshotStatus,
    ].some((s) => s !== null && s >= 200 && s < 300);

    const startupObj = isPlainObject(health?.startup)
      ? (health!.startup as Record<string, unknown>)
      : null;
    const warmupObj = isPlainObject(health?.warmup)
      ? (health!.warmup as Record<string, unknown>)
      : null;
    const rawHealthStatus =
      typeof health?.status === "string"
        ? health.status.trim().toLowerCase()
        : null;

    const isDegraded =
      health?.ok === false ||
      (healthStatus !== null && healthStatus >= 500) ||
      (authRequired && !hasAny2xx);
    const isWarming =
      !isDegraded &&
      (startupObj?.ready === false ||
        health?.loading === true ||
        rawHealthStatus === "loading" ||
        rawHealthStatus === "warming" ||
        warmupObj?.in_progress === true ||
        warmupObj?.status === "warming");
    const status: EngineSnapshot["status"] = isDegraded
      ? "degraded"
      : isWarming
        ? "warming"
        : "online";

    // Primary model & catalog (NEVER read local filesystem `model_path`!)
    const primaryModel =
      sanitizeMtplxModelId(snapshotJson?.model_id) ??
      sanitizeMtplxModelId(health?.model) ??
      oai.primaryModel;
    const models = Array.from(
      new Set([...(primaryModel ? [primaryModel] : []), ...oai.models]),
    );

    const rawCtx =
      finiteNonNegInt(snapshotJson?.context_window) ??
      finiteNonNegInt(health?.execution_window) ??
      finiteNonNegInt(health?.context_window) ??
      oai.contextLength;
    const contextLength = rawCtx !== null && rawCtx > 0 ? rawCtx : null;

    // Vision & modalities
    const healthVisionObj = isPlainObject(health?.vision)
      ? (health!.vision as Record<string, unknown>)
      : null;
    const firstModelEntry = rawModelsData[0] ?? null;
    const vision: boolean | null =
      healthVisionObj && typeof healthVisionObj.enabled === "boolean"
        ? healthVisionObj.enabled
        : typeof health?.vision === "boolean"
          ? health.vision
          : typeof firstModelEntry?.supports_vision === "boolean"
            ? firstModelEntry.supports_vision
            : oai.modalities.includes("vision")
              ? true
              : null;
    const modalitiesSet = new Set<string>(
      oai.modalities.length > 0 ? oai.modalities : ["text"],
    );
    if (vision === true) modalitiesSet.add("vision");
    const modalities = Array.from(modalitiesSet);

    // Slots & in-flight activity (strictly aggregate numeric stats — NEVER export raw in_flight!)
    const inFlightArr = Array.isArray(snapshotJson?.in_flight)
      ? (snapshotJson!.in_flight as unknown[]).filter(isPlainObject)
      : null;

    let prefilling: number | null = inFlightArr !== null ? 0 : null;
    let decoding: number | null = inFlightArr !== null ? 0 : null;
    let inFlightOutputTokensSum = 0;
    let maxTogetherTokS: number | null = null;
    let sumPerReqDecodeTokS = 0;
    let hasPerReqDecodeTokS = false;
    let sumInFlightPrefillTokS = 0;
    let hasInFlightPrefillTokS = false;

    if (inFlightArr !== null) {
      for (const item of inFlightArr) {
        const prefillState = isPlainObject(item.prefill_state)
          ? (item.prefill_state as Record<string, unknown>)
          : null;
        const phase =
          typeof prefillState?.phase === "string"
            ? prefillState.phase.trim().toLowerCase()
            : null;
        const isPrefilling = phase === "started" || phase === "chunk";
        if (isPrefilling) {
          prefilling = (prefilling ?? 0) + 1;
          const pTokS = finiteNumber(prefillState?.prefill_tok_s);
          if (
            pTokS !== null &&
            pTokS > 0 &&
            pTokS <= MAX_PLAUSIBLE_PREFILL_TPS
          ) {
            sumInFlightPrefillTokS += pTokS;
            hasInFlightPrefillTokS = true;
          }
        } else {
          decoding = (decoding ?? 0) + 1;
          const lp = isPlainObject(item.last_progress)
            ? (item.last_progress as Record<string, unknown>)
            : null;
          const compToks = finiteNonNegInt(lp?.completion_tokens);
          if (compToks !== null) {
            inFlightOutputTokensSum += compToks;
          }
          const togetherTokS = finiteNumber(lp?.together_tok_s);
          if (
            togetherTokS !== null &&
            togetherTokS > 0 &&
            togetherTokS <= MAX_PLAUSIBLE_DECODE_TPS
          ) {
            maxTogetherTokS =
              maxTogetherTokS === null
                ? togetherTokS
                : Math.max(maxTogetherTokS, togetherTokS);
          }
          const perReqTokS =
            finiteNumber(lp?.phase_tok_s) ??
            finiteNumber(lp?.decode_tok_s) ??
            finiteNumber(lp?.tok_s);
          if (
            perReqTokS !== null &&
            perReqTokS > 0 &&
            perReqTokS <= MAX_PLAUSIBLE_DECODE_TPS
          ) {
            sumPerReqDecodeTokS += perReqTokS;
            hasPerReqDecodeTokS = true;
          }
        }
      }
    }

    const schedulerObj = isPlainObject(snapshotJson?.scheduler)
      ? (snapshotJson!.scheduler as Record<string, unknown>)
      : isPlainObject(health?.scheduler)
        ? (health!.scheduler as Record<string, unknown>)
        : null;
    const waitingRequests =
      finiteNonNegInt(schedulerObj?.queued_requests) ??
      finiteNonNegInt(schedulerObj?.waiting) ??
      finiteNonNegInt(schedulerObj?.queue_depth);
    const totalSlots =
      finiteNonNegInt(schedulerObj?.max_concurrent) ??
      finiteNonNegInt(schedulerObj?.max_slots);
    const activeRequests =
      finiteNonNegInt(snapshotJson?.active_requests) ??
      finiteNonNegInt(health?.active_requests) ??
      finiteNonNegInt(health?.foreground_active) ??
      (inFlightArr !== null ? inFlightArr.length : null);
    const idleSlots =
      totalSlots !== null && activeRequests !== null
        ? Math.max(0, totalSlots - activeRequests)
        : null;

    // Cumulative token accounting (STRICT TokenStore contract):
    // Anchor strictly on monotonic `snapshot.lifetime` counters; NEVER mix transient
    // `in_flight` token counts into TokenStore baselines!
    // Verified in upstream MTPLX (`prompt_tokens` includes `cached_tokens`, `new_prefill = prompt - cached`).
    const lifetimeObj = isPlainObject(snapshotJson?.lifetime)
      ? (snapshotJson!.lifetime as Record<string, unknown>)
      : null;
    const outputTokensTotal = finiteNonNegInt(
      lifetimeObj?.completion_tokens_total,
    );
    const rawPromptTokensTotal = finiteNonNegInt(
      lifetimeObj?.prompt_tokens_total,
    );
    const cachedTokensTotal = finiteNonNegInt(lifetimeObj?.cached_tokens_total);
    const promptTokensTotal =
      rawPromptTokensTotal !== null
        ? cachedTokensTotal !== null
          ? Math.max(rawPromptTokensTotal, cachedTokensTotal)
          : rawPromptTokensTotal
        : null;

    const cachedMetricSource =
      cachedTokensTotal !== null ? "mtplx_lifetime_cached" : null;
    const promptMetricSource =
      promptTokensTotal !== null ? "mtplx_lifetime_prompt" : null;
    const outputMetricSource =
      outputTokensTotal !== null ? "mtplx_lifetime_completion" : null;

    const tokenCounterSources: EngineTokenCounterSources | undefined =
      promptMetricSource || cachedMetricSource || outputMetricSource
        ? {
            ...(promptMetricSource ? { prompt: promptMetricSource } : {}),
            ...(cachedMetricSource ? { cached: cachedMetricSource } : {}),
            ...(outputMetricSource ? { output: outputMetricSource } : {}),
          }
        : undefined;

    // Live rate tracking uses (lifetime.completion_tokens_total + inFlightOutputTokensSum)
    // purely for smooth live streaming decode delta (kept strictly separate from outputTokensTotal!).
    const rateOutputTokens =
      outputTokensTotal !== null
        ? outputTokensTotal + inFlightOutputTokensSum
        : null;
    const rates = this.computeRates(
      engineId,
      now,
      rateOutputTokens,
      promptTokensTotal,
      cachedTokensTotal,
      null,
      null,
      cachedMetricSource,
      true,
      rateOutputTokens !== null ? "mtplx_live_completion" : null,
      promptMetricSource,
    );

    const inFlightDecodeTps =
      maxTogetherTokS !== null
        ? round1(maxTogetherTokS)
        : hasPerReqDecodeTokS
          ? round1(Math.min(MAX_PLAUSIBLE_DECODE_TPS, sumPerReqDecodeTokS))
          : null;
    const inFlightPrefillTps = hasInFlightPrefillTokS
      ? round1(Math.min(MAX_PLAUSIBLE_PREFILL_TPS, sumInFlightPrefillTokS))
      : null;

    const isIdle = activeRequests === 0;
    let decodeTps: number | null;
    let prefillTps: number | null;
    let cachedPrefillTps: number | null;
    if (isIdle) {
      decodeTps = 0;
      prefillTps = 0;
      cachedPrefillTps = rates.cachedPrefillDeltaTps !== null ? 0 : null;
    } else if (activeRequests !== null && activeRequests > 0) {
      decodeTps =
        inFlightDecodeTps ??
        (rates.decodeDeltaTps !== null && rates.decodeDeltaTps > 0
          ? rates.decodeDeltaTps
          : decoding === 0 && (prefilling ?? 0) > 0
            ? 0
            : null);
      prefillTps =
        inFlightPrefillTps ??
        (rates.prefillDeltaTps !== null && rates.prefillDeltaTps > 0
          ? rates.prefillDeltaTps
          : prefilling === 0 && (decoding ?? 0) > 0
            ? 0
            : null);
      cachedPrefillTps = rates.cachedPrefillDeltaTps;
    } else {
      decodeTps = null;
      prefillTps = null;
      cachedPrefillTps = null;
    }

    // Completed turn stats (kept in `extra` ONLY — NEVER surfaced as live TPS when idle!)
    const latestObj = isPlainObject(snapshotJson?.latest)
      ? (snapshotJson!.latest as Record<string, unknown>)
      : isPlainObject(metricsJson?.latest)
        ? (metricsJson!.latest as Record<string, unknown>)
        : null;
    const recentArr = Array.isArray(snapshotJson?.recent)
      ? (snapshotJson!.recent as unknown[]).filter(isPlainObject)
      : Array.isArray(metricsJson?.recent)
        ? (metricsJson!.recent as unknown[]).filter(isPlainObject)
        : [];

    const lastDecodeTpsRaw =
      finiteNumber(latestObj?.decode_tok_s) ?? finiteNumber(latestObj?.tok_s);
    const lastPrefillTpsRaw = finiteNumber(latestObj?.prefill_tok_s);

    // MTP / Speculative decoding
    const generationMode =
      typeof health?.generation_mode === "string" &&
      health.generation_mode.trim()
        ? health.generation_mode.trim().toLowerCase()
        : null;
    const settingsObj = isPlainObject(snapshotJson?.settings)
      ? (snapshotJson!.settings as Record<string, unknown>)
      : null;
    const drafter: boolean | null =
      health?.mtp_enabled === true ||
      health?.load_mtp === true ||
      generationMode === "block-drafter"
        ? true
        : health?.mtp_enabled === false &&
            health?.load_mtp === false &&
            generationMode !== "block-drafter"
          ? false
          : null;
    const mtpDepth =
      finiteNonNegInt(health?.depth) ??
      finiteNonNegInt(settingsObj?.depth) ??
      finiteNonNegInt(latestObj?.mtp_depth) ??
      finiteNonNegInt(latestObj?.speculative_depth);

    let sumRecentDrafted = 0;
    let sumRecentAccepted = 0;
    for (const row of recentArr) {
      const drafted = finiteNonNegInt(row.drafted_tokens);
      const accepted = finiteNonNegInt(row.accepted_drafts);
      if (drafted !== null && drafted > 0 && accepted !== null) {
        sumRecentDrafted += drafted;
        sumRecentAccepted += accepted;
      }
    }
    if (sumRecentDrafted === 0 && latestObj) {
      const drafted = finiteNonNegInt(latestObj.drafted_tokens);
      const accepted = finiteNonNegInt(latestObj.accepted_drafts);
      if (drafted !== null && drafted > 0 && accepted !== null) {
        sumRecentDrafted = drafted;
        sumRecentAccepted = accepted;
      }
    }
    const mtpAcceptPct =
      sumRecentDrafted > 0
        ? round1(Math.min(100, (sumRecentAccepted / sumRecentDrafted) * 100))
        : null;

    // Prefix cache hit % & Session Bank KV cache + SSD cold tier
    const prefixCacheHitPct =
      promptTokensTotal !== null &&
      promptTokensTotal > 0 &&
      cachedTokensTotal !== null
        ? round1(
            Math.max(
              0,
              Math.min(100, (cachedTokensTotal / promptTokensTotal) * 100),
            ),
          )
        : null;

    const sessionBankObj = isPlainObject(snapshotJson?.session_bank)
      ? (snapshotJson!.session_bank as Record<string, unknown>)
      : isPlainObject(health?.session_bank)
        ? (health!.session_bank as Record<string, unknown>)
        : null;
    const sessionBankBytes = finiteNonNegInt(sessionBankObj?.total_nbytes);
    const sessionBankMaxBytes =
      finiteNonNegInt(sessionBankObj?.effective_max_bytes) ??
      finiteNonNegInt(sessionBankObj?.max_bytes);
    const sessionBankEntries =
      finiteNonNegInt(sessionBankObj?.entries) ??
      (Array.isArray(sessionBankObj?.prefixes)
        ? sessionBankObj!.prefixes.length
        : null);
    const kvCacheUsedBytes = sessionBankBytes;
    const kvCacheTotalBytes = sessionBankMaxBytes;
    const kvCachePct =
      sessionBankBytes !== null &&
      sessionBankMaxBytes !== null &&
      sessionBankMaxBytes > 0
        ? round1(
            Math.max(
              0,
              Math.min(100, (sessionBankBytes / sessionBankMaxBytes) * 100),
            ),
          )
        : null;

    const coldTierObj = isPlainObject(sessionBankObj?.cold_tier)
      ? (sessionBankObj!.cold_tier as Record<string, unknown>)
      : isPlainObject(health?.ssd_session_cache)
        ? (health!.ssd_session_cache as Record<string, unknown>)
        : null;
    const coldTierEnabled = coldTierObj !== null && coldTierObj.enabled !== false;
    const ssdCacheUsedBytes = coldTierEnabled
      ? (finiteNonNegInt(coldTierObj!.physical_bytes) ??
        finiteNonNegInt(coldTierObj!.bytes))
      : null;
    const ssdCacheLimitBytes = coldTierEnabled
      ? (finiteNonNegInt(coldTierObj!.effective_max_bytes) ??
        finiteNonNegInt(coldTierObj!.max_bytes))
      : null;

    // TTFT median & p95 from recent[] (fallback latest.ttft_s)
    const ttftSamples: number[] = [];
    for (const row of recentArr) {
      const v = finiteNumber(row.ttft_s);
      if (v !== null && v > 0) ttftSamples.push(v);
    }
    if (ttftSamples.length === 0) {
      const latestTtft = finiteNumber(latestObj?.ttft_s);
      if (latestTtft !== null && latestTtft > 0) ttftSamples.push(latestTtft);
    }
    ttftSamples.sort((a, b) => a - b);
    const rawTtftP50 = computeSortedQuantile(ttftSamples, 0.5);
    const rawTtftP95 = computeSortedQuantile(ttftSamples, 0.95);
    const ttftMedianSec = rawTtftP50 !== null ? round3(rawTtftP50) : null;
    const ttftP95Sec = rawTtftP95 !== null ? round3(rawTtftP95) : null;

    // Metal memory & uptime
    const memObj = isPlainObject(snapshotJson?.mem)
      ? (snapshotJson!.mem as Record<string, unknown>)
      : null;
    const memOk = memObj !== null && memObj.ok !== false;
    const activeMemBytes = memOk
      ? finiteNonNegInt(memObj!.active_memory_bytes)
      : null;
    const cacheMemBytes = memOk
      ? finiteNonNegInt(memObj!.cache_memory_bytes)
      : null;
    const deviceMemBytes =
      activeMemBytes !== null
        ? activeMemBytes + (cacheMemBytes ?? 0)
        : finiteNonNegInt(latestObj?.peak_memory_bytes);
    const deviceMemPeakBytes =
      (memOk ? finiteNonNegInt(memObj!.peak_memory_bytes) : null) ??
      finiteNonNegInt(latestObj?.peak_memory_bytes);

    const rawUptime =
      finiteNumber(lifetimeObj?.uptime_s) ??
      finiteNumber(snapshotJson?.uptime_s);
    const uptimeSec =
      rawUptime !== null && rawUptime >= 0 ? Math.floor(rawUptime) : null;

    // Residency & live activity
    const hasChatModel = health?.chat_enabled !== false;
    const residentModels =
      status === "warming" || !hasChatModel || !primaryModel ? [] : models;
    const isActiveNow =
      status !== "warming" &&
      Boolean(primaryModel) &&
      ((activeRequests ?? 0) > 0 ||
        (decodeTps ?? 0) > 0.1 ||
        (prefillTps ?? 0) > 1);
    const currentlyActiveModels =
      isActiveNow && primaryModel ? [primaryModel] : [];
    const activeModels = currentlyActiveModels;

    // Safe aggregate extra metadata (strict privacy hygiene: NO raw in_flight, sessions, prefixes, recent, or model_path!)
    const rawProfile = snapshotJson?.profile ?? health?.profile;
    const profileName =
      isPlainObject(rawProfile) &&
      typeof rawProfile.name === "string" &&
      rawProfile.name.trim()
        ? rawProfile.name.trim()
        : typeof rawProfile === "string" && rawProfile.trim()
          ? rawProfile.trim()
          : null;
    const runtimeMode =
      typeof health?.runtime_mode === "string" && health.runtime_mode.trim()
        ? health.runtime_mode.trim()
        : null;
    const reasoningEffort =
      typeof snapshotJson?.resolved_reasoning_effort === "string" &&
      snapshotJson.resolved_reasoning_effort.trim()
        ? snapshotJson.resolved_reasoning_effort.trim()
        : null;
    const lossless =
      typeof health?.lossless === "boolean" ? health.lossless : null;
    const joulesPerTokenRaw = finiteNumber(lifetimeObj?.joules_per_token);
    const speculativeMode =
      generationMode === "block-drafter"
        ? "dflash2"
        : drafter === true
          ? "mtp"
          : null;

    const summaryParts = ["MTPLX", "Metal"];
    if (generationMode === "block-drafter") {
      summaryParts.push("DFlash2");
    } else if (drafter === true) {
      summaryParts.push(mtpDepth && mtpDepth > 0 ? `MTP D${mtpDepth}` : "MTP");
    }
    if (lossless === false) {
      summaryParts.push("S-Mode");
    }

    const extra: Record<string, unknown> = {
      httpReachable: true,
      backendSummary: summaryParts.join(" · "),
      ...(speculativeMode !== null ? { speculativeMode } : {}),
      ...(mtpDepth !== null ? { mtpDepth } : {}),
      ...(generationMode !== null ? { generationMode } : {}),
      ...(lossless !== null ? { lossless } : {}),
      ...(profileName !== null ? { profile: profileName } : {}),
      ...(runtimeMode !== null ? { runtimeMode } : {}),
      ...(reasoningEffort !== null ? { reasoningEffort } : {}),
      ...(vision !== null ? { vision } : {}),
      ...(sessionBankBytes !== null ? { sessionBankBytes } : {}),
      ...(sessionBankEntries !== null ? { sessionBankEntries } : {}),
      ...(ssdCacheUsedBytes !== null ? { ssdCacheUsedBytes } : {}),
      ...(ssdCacheLimitBytes !== null ? { ssdCacheLimitBytes } : {}),
      ...(joulesPerTokenRaw !== null && joulesPerTokenRaw > 0
        ? { joulesPerToken: round3(joulesPerTokenRaw) }
        : {}),
      ...(lastDecodeTpsRaw !== null && lastDecodeTpsRaw > 0
        ? { lastDecodeTps: round1(lastDecodeTpsRaw) }
        : {}),
      ...(lastPrefillTpsRaw !== null && lastPrefillTpsRaw > 0
        ? { lastPrefillTps: round1(lastPrefillTpsRaw) }
        : {}),
      ...(cachedMetricSource ? { cachedMetricSource } : {}),
      ...(authRequired ? { authRequired: true } : {}),
      ...(authStatusCode !== null ? { authStatusCode } : {}),
    };

    return {
      id: engineId,
      nodeId,
      port,
      via,
      backend: "mtplx",
      version: null,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status,
      model: primaryModel,
      models,
      activeModels,
      currentlyActiveModels,
      residentModels,
      promptIncludesCached: true,
      contextLength,
      modalities,
      vision,
      drafter,
      parallelSlots: totalSlots,
      slots: {
        total: totalSlots,
        running: activeRequests,
        waiting: waitingRequests,
        prefilling,
        decoding,
        idle: idleSlots,
      },
      decodeTps,
      prefillTps,
      cachedPrefillTps,
      kvCachePct,
      kvCacheUsedBytes,
      kvCacheTotalBytes,
      kvPagesTotal: null,
      kvPagesFree: null,
      kvPagesCached: null,
      prefixCacheHitPct,
      mtpDraftedTotal: null,
      mtpAcceptedTotal: null,
      mtpAcceptPct,
      ttftMedianSec,
      ttftP95Sec,
      tpotMedianSec: null,
      promptTokensTotal,
      cachedTokensTotal,
      outputTokensTotal,
      ...(tokenCounterSources ? { tokenCounterSources } : {}),
      activeRequests,
      queuedRequests: waitingRequests,
      deviceMemBytes,
      deviceMemPeakBytes,
      uptimeSec,
      httpReachable: true,
      containerName,
      extra,
    };
  }

  private parseSplash(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    health: Record<string, unknown> | null,
    healthStatus: number | null,
    modelsJson: Record<string, unknown> | null,
    modelsStatus: number | null,
    prom: PromRegistry | null,
    metricsStatus: number | null,
    statusJson: Record<string, unknown> | null,
    containerName: string | null,
    now: number,
  ): EngineSnapshot {
    const oai = this.extractOpenAiModelDetails(modelsJson);
    const rawModelsData = Array.isArray(modelsJson?.data)
      ? (modelsJson!.data as unknown[]).filter(isPlainObject)
      : [];

    const instanceObj = isPlainObject(statusJson?.instance)
      ? (statusJson!.instance as Record<string, unknown>)
      : null;
    const metalObj = isPlainObject(statusJson?.metal)
      ? (statusJson!.metal as Record<string, unknown>)
      : null;
    const weightsObj = isPlainObject(statusJson?.weights)
      ? (statusJson!.weights as Record<string, unknown>)
      : null;
    const schedulerObj = isPlainObject(statusJson?.scheduler)
      ? (statusJson!.scheduler as Record<string, unknown>)
      : null;
    const frontendObj = isPlainObject(statusJson?.frontend)
      ? (statusJson!.frontend as Record<string, unknown>)
      : null;
    const admissionObj = isPlainObject(statusJson?.admission)
      ? (statusJson!.admission as Record<string, unknown>)
      : null;
    const kvObj = isPlainObject(statusJson?.kv)
      ? (statusJson!.kv as Record<string, unknown>)
      : null;
    const cacheObj = isPlainObject(statusJson?.cache)
      ? (statusJson!.cache as Record<string, unknown>)
      : null;
    const metricsObj = isPlainObject(statusJson?.metrics)
      ? (statusJson!.metrics as Record<string, unknown>)
      : null;
    const memoryPlanObj = isPlainObject(statusJson?.memory_plan)
      ? (statusJson!.memory_plan as Record<string, unknown>)
      : null;
    const memoryPlanModelObj = isPlainObject(memoryPlanObj?.model)
      ? (memoryPlanObj!.model as Record<string, unknown>)
      : null;
    const memoryPlanModelMemoryObj = isPlainObject(memoryPlanModelObj?.memory)
      ? (memoryPlanModelObj!.memory as Record<string, unknown>)
      : null;
    const memoryPlanBudgetObj = isPlainObject(memoryPlanObj?.budget)
      ? (memoryPlanObj!.budget as Record<string, unknown>)
      : null;
    const memoryActualObj = isPlainObject(statusJson?.memory_actual)
      ? (statusJson!.memory_actual as Record<string, unknown>)
      : null;
    const diskObj = isPlainObject(statusJson?.disk)
      ? (statusJson!.disk as Record<string, unknown>)
      : null;
    const kvSpillObj = isPlainObject(statusJson?.kv_spill)
      ? (statusJson!.kv_spill as Record<string, unknown>)
      : null;
    const kvSpillPagesObj = isPlainObject(kvSpillObj?.pages)
      ? (kvSpillObj!.pages as Record<string, unknown>)
      : null;
    const gpuShareObj = isPlainObject(statusJson?.gpu_share)
      ? (statusJson!.gpu_share as Record<string, unknown>)
      : null;
    const aneFfnObj = isPlainObject(statusJson?.ane_ffn)
      ? (statusJson!.ane_ffn as Record<string, unknown>)
      : null;
    const identityObj = isPlainObject(statusJson?.identity)
      ? (statusJson!.identity as Record<string, unknown>)
      : null;
    const identityKvObj = isPlainObject(identityObj?.kv)
      ? (identityObj!.kv as Record<string, unknown>)
      : null;

    // Status
    const rawHealthStatus =
      typeof health?.status === "string"
        ? health.status.trim().toLowerCase()
        : null;
    const metalHealthyProm =
      prom?.getValue("splash_metal_healthy", undefined, "first") ?? null;
    const metalHealthyStatus =
      typeof metalObj?.healthy === "boolean" ? metalObj.healthy : null;
    const readyProm =
      prom?.getValue("splash_ready", undefined, "first") ?? null;
    const readyStatus =
      typeof statusJson?.ready === "boolean" ? statusJson.ready : null;
    const weightsReleased = weightsObj?.released === true;
    const weightsRestoring = weightsObj?.restoring === true;

    const authStatusCode: 401 | 403 | null =
      modelsStatus === 403 || metricsStatus === 403 || healthStatus === 403
        ? 403
        : modelsStatus === 401 || metricsStatus === 401 || healthStatus === 401
          ? 401
          : null;
    const authRequired = authStatusCode !== null;

    const isDegraded =
      metalHealthyProm === 0 ||
      metalHealthyStatus === false ||
      rawHealthStatus === "engine_exit_overdue" ||
      (healthStatus !== null && healthStatus >= 500) ||
      (rawHealthStatus !== null &&
        rawHealthStatus !== "ok" &&
        rawHealthStatus !== "healthy" &&
        rawHealthStatus !== "ready");
    const isWarming =
      !isDegraded &&
      (readyProm === 0 || readyStatus === false || weightsRestoring);
    const status: EngineSnapshot["status"] = isDegraded
      ? "degraded"
      : isWarming
        ? "warming"
        : "online";

    // Primary model (prefer non-alias item without `root`, else `root` target, else status)
    const primaryEntry =
      rawModelsData.find(
        (m) =>
          typeof m.id === "string" && m.id.trim().length > 0 && !("root" in m),
      ) ??
      rawModelsData[0] ??
      null;
    const rootModelFromAlias =
      rawModelsData
        .map((m) =>
          typeof m.root === "string" && m.root.trim() ? m.root.trim() : null,
        )
        .find((r): r is string => r !== null) ?? null;

    const primaryModel =
      (primaryEntry &&
      !("root" in primaryEntry) &&
      typeof primaryEntry.id === "string" &&
      primaryEntry.id.trim()
        ? primaryEntry.id.trim()
        : null) ??
      rootModelFromAlias ??
      (primaryEntry &&
      typeof primaryEntry.id === "string" &&
      primaryEntry.id.trim()
        ? primaryEntry.id.trim()
        : null) ??
      (typeof instanceObj?.model === "string" && instanceObj.model.trim()
        ? instanceObj.model.trim()
        : null) ??
      (typeof memoryPlanModelObj?.model_name === "string" &&
      memoryPlanModelObj.model_name.trim()
        ? memoryPlanModelObj.model_name.trim()
        : null);

    const canonicalModels = rawModelsData
      .filter(
        (m) =>
          !("root" in m) && typeof m.id === "string" && m.id.trim().length > 0,
      )
      .map((m) => (m.id as string).trim());
    const models = Array.from(
      new Set([...(primaryModel ? [primaryModel] : []), ...canonicalModels]),
    );

    // Modalities & vision
    const modalities: string[] = [];
    if (Array.isArray(primaryEntry?.input_modalities)) {
      for (const m of primaryEntry!.input_modalities) {
        if (typeof m === "string" && m.trim()) {
          const low = m.trim().toLowerCase();
          modalities.push(low === "image" ? "vision" : low);
        }
      }
    }
    if (modalities.length === 0) modalities.push("text");
    const visionWeightsBytes = finiteNonNegInt(
      memoryPlanModelMemoryObj?.vision_weights_bytes,
    );
    const vision: boolean | null =
      typeof primaryEntry?.vision === "boolean"
        ? primaryEntry.vision
        : modalities.includes("vision")
          ? true
          : visionWeightsBytes !== null && visionWeightsBytes > 0
            ? true
            : null;
    if (vision === true && !modalities.includes("vision")) {
      modalities.push("vision");
    }
    if (primaryEntry?.reasoning === true && !modalities.includes("reasoning")) {
      modalities.push("reasoning");
    }
    const uniqueModalities = Array.from(new Set(modalities));

    // Slots & queue (NEVER copy or leak raw statusJson.active_requests!)
    const prefilling =
      prom?.getValue("splash_scheduler_prefilling", undefined, "first") ??
      finiteNonNegInt(schedulerObj?.prefilling);
    const decoding =
      prom?.getValue("splash_scheduler_decoding", undefined, "first") ??
      finiteNonNegInt(schedulerObj?.decoding);
    const frontendActive =
      prom?.getValue("splash_frontend_active", undefined, "first") ??
      finiteNonNegInt(frontendObj?.active);
    const activeRequestsCount = Array.isArray(statusJson?.active_requests)
      ? statusJson!.active_requests.length
      : null;
    const schedulerRunning =
      prefilling !== null || decoding !== null
        ? (prefilling ?? 0) + (decoding ?? 0)
        : null;
    const activeRequests =
      schedulerRunning ?? frontendActive ?? activeRequestsCount;

    const schedQueued =
      prom?.getValue("splash_scheduler_queued", undefined, "first") ??
      finiteNonNegInt(schedulerObj?.queued);
    const schedWaitRes =
      prom?.getValue("splash_scheduler_waiting_resources", undefined, "first") ??
      finiteNonNegInt(schedulerObj?.waiting_resources);
    const schedWaitPrefix =
      prom?.getValue("splash_scheduler_waiting_prefix", undefined, "first") ??
      finiteNonNegInt(schedulerObj?.waiting_prefix);
    const schedWaitMask =
      prom?.getValue("splash_scheduler_waiting_mask", undefined, "first") ??
      finiteNonNegInt(schedulerObj?.waiting_mask);
    const schedulerWaiting =
      schedQueued !== null ||
      schedWaitRes !== null ||
      schedWaitPrefix !== null ||
      schedWaitMask !== null
        ? (schedQueued ?? 0) +
          (schedWaitRes ?? 0) +
          (schedWaitPrefix ?? 0) +
          (schedWaitMask ?? 0)
        : null;
    const frontendWaiting =
      prom?.getValue("splash_frontend_waiting", undefined, "first") ??
      finiteNonNegInt(frontendObj?.waiting);
    const admissionWaiting = finiteNonNegInt(admissionObj?.waiting);
    const waitingRequests =
      schedulerWaiting ?? frontendWaiting ?? admissionWaiting;

    const maxConcurrency =
      finiteNonNegInt(memoryPlanBudgetObj?.concurrent_requests) ??
      finiteNonNegInt(memoryPlanBudgetObj?.maximum_batch_width);
    const idleSlots =
      maxConcurrency !== null && activeRequests !== null
        ? Math.max(0, maxConcurrency - activeRequests)
        : null;

    // Context & KV cache
    const contextLength =
      finiteNonNegInt(primaryEntry?.max_model_len) ??
      finiteNonNegInt(primaryEntry?.context_length) ??
      oai.contextLength ??
      finiteNonNegInt(statusJson?.maximum_context_tokens) ??
      finiteNonNegInt(memoryPlanObj?.maximum_context_tokens);

    const kvCapacityPages = finiteNonNegInt(
      memoryPlanBudgetObj?.kv_capacity_pages,
    );
    const kvPagesAllocated =
      prom?.getValue("splash_kv_pages_allocated", undefined, "first") ??
      finiteNonNegInt(kvObj?.pages_allocated);
    const kvPagesActive =
      prom?.getValue("splash_kv_pages_active", undefined, "first") ??
      finiteNonNegInt(kvObj?.pages_active);
    const kvPagesCached =
      prom?.getValue("splash_kv_pages_cache", undefined, "first") ??
      finiteNonNegInt(kvObj?.pages_cache);
    const kvPagesFreeAlloc =
      prom?.getValue("splash_kv_free_allocated_pages", undefined, "first") ??
      finiteNonNegInt(kvObj?.pages_free);
    const kvPagesTotal = kvCapacityPages ?? kvPagesAllocated;
    const kvPagesFree =
      kvCapacityPages !== null && kvPagesActive !== null
        ? Math.max(0, kvCapacityPages - kvPagesActive)
        : kvPagesFreeAlloc !== null
          ? kvPagesFreeAlloc
          : kvPagesTotal !== null && kvPagesActive !== null
            ? Math.max(0, kvPagesTotal - kvPagesActive)
            : null;

    const kvActiveBytes =
      prom?.getValue("splash_kv_active_bytes", undefined, "first") ??
      finiteNonNegInt(kvObj?.active_bytes);
    const kvAllocatedBytes =
      prom?.getValue("splash_kv_allocated_bytes", undefined, "first") ??
      finiteNonNegInt(kvObj?.allocated_bytes);
    const kvCapacityBytes = finiteNonNegInt(
      memoryPlanBudgetObj?.kv_capacity_bytes,
    );
    const kvCacheUsedBytes = kvActiveBytes ?? kvAllocatedBytes;
    const kvCacheTotalBytes = kvCapacityBytes ?? kvAllocatedBytes;
    const kvCachePct =
      kvPagesActive !== null && kvPagesTotal !== null && kvPagesTotal > 0
        ? round1(
            Math.max(0, Math.min(100, (kvPagesActive / kvPagesTotal) * 100)),
          )
        : kvActiveBytes !== null &&
            kvCapacityBytes !== null &&
            kvCapacityBytes > 0
          ? round1(
              Math.max(
                0,
                Math.min(100, (kvActiveBytes / kvCapacityBytes) * 100),
              ),
            )
          : null;

    // Token counters & strict conservation:
    // - splash_prefill_input_tokens_total is ALREADY UNCACHED (computed prefill)
    // - splash_cache_reused_tokens_total is CACHED prefix tokens
    // - splash_cache_prompt_tokens_total is INCLUSIVE (uncached + cached)
    const promOutput =
      prom?.getValue("splash_decode_output_tokens_total", undefined, "first") ??
      null;
    const statusOutput = finiteNonNegInt(metricsObj?.decode_output_tokens);
    const outputTokensTotal = promOutput ?? statusOutput;
    const outputMetricSource =
      promOutput !== null
        ? "splash_decode_output_tokens_total"
        : statusOutput !== null
          ? "splash_status_decode_output_tokens"
          : null;

    const promCached =
      prom?.getValue("splash_cache_reused_tokens_total", undefined, "first") ??
      null;
    const statusCached = finiteNonNegInt(cacheObj?.reused_tokens);
    const cachedTokensTotal = promCached ?? statusCached;
    const cachedMetricSource =
      promCached !== null
        ? "splash_cache_reused_tokens_total"
        : statusCached !== null
          ? "splash_status_cache_reused_tokens"
          : null;

    const promPrefill =
      prom?.getValue("splash_prefill_input_tokens_total", undefined, "first") ??
      null;
    const statusPrefill = finiteNonNegInt(metricsObj?.prefill_input_tokens);
    const explicitPrefillTotal = promPrefill ?? statusPrefill;

    const promCachePrompt =
      prom?.getValue("splash_cache_prompt_tokens_total", undefined, "first") ??
      null;
    const statusCachePrompt = finiteNonNegInt(cacheObj?.prompt_tokens);
    const inclusivePromptTotal = promCachePrompt ?? statusCachePrompt;

    // DFlash2 speculative decoding counters
    const mtpDraftedTotal =
      prom?.getValue("splash_drafted_tokens_total", undefined, "first") ??
      finiteNonNegInt(metricsObj?.drafted_tokens);
    const mtpAcceptedTotal =
      prom?.getValue("splash_accepted_draft_tokens_total", undefined, "first") ??
      finiteNonNegInt(metricsObj?.accepted_draft_tokens);
    const draftAcceptanceRatio =
      prom?.getValue("splash_draft_acceptance_ratio", undefined, "first") ??
      finiteNumber(metricsObj?.draft_acceptance_rate);
    const draftWeightsBytes = finiteNonNegInt(
      memoryPlanModelMemoryObj?.draft_weights_bytes,
    );

    // Live rates: prefer explicit uncached prefill counter (promptIncludesCached=false)
    // so computeRates NEVER double-subtracts cached reused_tokens!
    const useExplicitPrefillForRates = explicitPrefillTotal !== null;
    const ratePromptTokens = useExplicitPrefillForRates
      ? explicitPrefillTotal
      : inclusivePromptTotal;
    const ratePromptIncludesCached = !useExplicitPrefillForRates;
    const ratePromptMetricSource = useExplicitPrefillForRates
      ? promPrefill !== null
        ? "splash_prefill_input"
        : "splash_status_prefill_input"
      : inclusivePromptTotal !== null
        ? promCachePrompt !== null
          ? "splash_cache_prompt"
          : "splash_status_cache_prompt"
        : null;

    const rates = this.computeRates(
      engineId,
      now,
      outputTokensTotal,
      ratePromptTokens,
      cachedTokensTotal,
      mtpDraftedTotal,
      mtpAcceptedTotal,
      cachedMetricSource,
      ratePromptIncludesCached,
      outputMetricSource,
      ratePromptMetricSource,
    );

    // Never report lifetime averages as live TPS when idle; store them only in extra.
    const avgDecodeTpsRaw =
      prom?.getValue("splash_decode_tokens_per_second", undefined, "first") ??
      finiteNumber(metricsObj?.decode_tokens_per_second);
    const avgPrefillTpsRaw =
      prom?.getValue("splash_prefill_tokens_per_second", undefined, "first") ??
      finiteNumber(metricsObj?.prefill_tokens_per_second);

    const isIdle = weightsReleased || activeRequests === 0;
    const decodeTps = isIdle ? 0 : rates.decodeDeltaTps;
    const prefillTps = isIdle ? 0 : rates.prefillDeltaTps;
    const cachedPrefillTps = isIdle
      ? rates.cachedPrefillDeltaTps !== null
        ? 0
        : null
      : rates.cachedPrefillDeltaTps;

    // Cumulative TokenStore promptTokensTotal MUST always be inclusive (>= cachedTokensTotal)
    let promptTokensTotal: number | null = null;
    let promptCounterSource: string | null = null;
    if (
      inclusivePromptTotal !== null &&
      inclusivePromptTotal >= (cachedTokensTotal ?? 0)
    ) {
      promptTokensTotal = inclusivePromptTotal;
      promptCounterSource =
        promCachePrompt !== null
          ? "splash_cache_prompt_tokens_total"
          : "splash_status_cache_prompt_tokens";
    } else if (explicitPrefillTotal !== null) {
      promptTokensTotal = explicitPrefillTotal + (cachedTokensTotal ?? 0);
      promptCounterSource =
        cachedTokensTotal !== null
          ? "splash_prefill_plus_cached"
          : promPrefill !== null
            ? "splash_prefill_input_tokens_total"
            : "splash_status_prefill_input_tokens";
    } else if (cachedTokensTotal !== null) {
      promptTokensTotal = cachedTokensTotal;
      promptCounterSource = cachedMetricSource;
    }

    const tokenCounterSources: EngineTokenCounterSources | undefined =
      promptCounterSource || cachedMetricSource || outputMetricSource
        ? {
            ...(promptCounterSource ? { prompt: promptCounterSource } : {}),
            ...(cachedMetricSource ? { cached: cachedMetricSource } : {}),
            ...(outputMetricSource ? { output: outputMetricSource } : {}),
          }
        : undefined;

    // Prefix cache hit rate
    const tokenHitRatio =
      prom?.getValue("splash_cache_token_hit_ratio", undefined, "first") ??
      finiteNumber(cacheObj?.token_hit_rate);
    const cacheHits =
      prom?.getValue("splash_cache_hits_total", undefined, "first") ??
      finiteNonNegInt(cacheObj?.hits);
    const cacheColdMisses =
      prom?.getValue("splash_cache_cold_misses_total", undefined, "first") ??
      finiteNonNegInt(cacheObj?.cold_misses);
    const hasCacheSamples =
      (inclusivePromptTotal !== null && inclusivePromptTotal > 0) ||
      (cacheHits !== null &&
        cacheColdMisses !== null &&
        cacheHits + cacheColdMisses > 0);
    const prefixCacheHitPct =
      tokenHitRatio !== null &&
      tokenHitRatio >= 0 &&
      tokenHitRatio <= 1 &&
      (tokenHitRatio > 0 || hasCacheSamples)
        ? round1(tokenHitRatio * 100)
        : cachedTokensTotal !== null &&
            inclusivePromptTotal !== null &&
            inclusivePromptTotal > 0
          ? round1(
              Math.min(100, (cachedTokensTotal / inclusivePromptTotal) * 100),
            )
          : cacheHits !== null &&
              cacheColdMisses !== null &&
              cacheHits + cacheColdMisses > 0
            ? round1(
                Math.min(100, (cacheHits / (cacheHits + cacheColdMisses)) * 100),
              )
            : null;

    // Speculative decoding (DFlash2)
    const mtpAcceptPct =
      rates.mtpRecentAcceptPct ??
      (draftAcceptanceRatio !== null &&
      draftAcceptanceRatio >= 0 &&
      draftAcceptanceRatio <= 1 &&
      (draftAcceptanceRatio > 0 ||
        (mtpDraftedTotal !== null && mtpDraftedTotal > 0))
        ? round1(draftAcceptanceRatio * 100)
        : mtpDraftedTotal !== null &&
            mtpDraftedTotal > 0 &&
            mtpAcceptedTotal !== null
          ? round1(Math.min(100, (mtpAcceptedTotal / mtpDraftedTotal) * 100))
          : null);
    const drafter: boolean | null =
      (mtpDraftedTotal !== null && mtpDraftedTotal > 0) ||
      (draftWeightsBytes !== null && draftWeightsBytes > 0)
        ? true
        : draftWeightsBytes === 0
          ? false
          : null;

    // Latencies (ms -> sec, only when > 0)
    const ttftObj = isPlainObject(metricsObj?.ttft_ms)
      ? (metricsObj!.ttft_ms as Record<string, unknown>)
      : null;
    const itlObj = isPlainObject(metricsObj?.itl_ms)
      ? (metricsObj!.itl_ms as Record<string, unknown>)
      : null;
    const ttftP50Ms =
      prom?.getValue("splash_ttft_p50_milliseconds", undefined, "first") ??
      finiteNumber(ttftObj?.p50);
    const ttftP95Ms =
      prom?.getValue("splash_ttft_p95_milliseconds", undefined, "first") ??
      finiteNumber(ttftObj?.p95);
    const itlP50Ms =
      prom?.getValue("splash_itl_p50_milliseconds", undefined, "first") ??
      finiteNumber(itlObj?.p50);
    const itlP95Ms =
      prom?.getValue("splash_itl_p95_milliseconds", undefined, "first") ??
      finiteNumber(itlObj?.p95);

    const ttftMedianSec =
      ttftP50Ms !== null && ttftP50Ms > 0 ? round3(ttftP50Ms / 1000) : null;
    const ttftP95Sec =
      ttftP95Ms !== null && ttftP95Ms > 0 ? round3(ttftP95Ms / 1000) : null;
    const tpotMedianSec =
      itlP50Ms !== null && itlP50Ms > 0 ? round3(itlP50Ms / 1000) : null;
    const tpotP95Sec =
      itlP95Ms !== null && itlP95Ms > 0 ? round3(itlP95Ms / 1000) : null;

    // Memory & uptime
    const deviceMemBytes =
      prom?.getValue("splash_memory_current_bytes", undefined, "first") ??
      finiteNonNegInt(memoryActualObj?.current_bytes);
    const deviceMemPeakBytes =
      prom?.getValue("splash_memory_peak_bytes", undefined, "first") ??
      finiteNonNegInt(memoryActualObj?.peak_bytes);
    const startedAtSec = finiteNumber(instanceObj?.started_at);
    const uptimeSec =
      startedAtSec !== null && startedAtSec > 0
        ? Math.max(0, Math.floor(now / 1000 - startedAtSec))
        : null;

    // Residency & live activity
    const isActiveNow =
      !weightsReleased &&
      status !== "warming" &&
      Boolean(primaryModel) &&
      ((activeRequests ?? 0) > 0 ||
        (waitingRequests ?? 0) > 0 ||
        (decodeTps ?? 0) > 0.1 ||
        (prefillTps ?? 0) > 1);
    const residentModels =
      weightsReleased || status === "warming" ? [] : models;
    const currentlyActiveModels =
      isActiveNow && primaryModel ? [primaryModel] : [];
    const activeModels = currentlyActiveModels;

    // Hardware & cache extras (strictly aggregate; zero raw active_requests!)
    const ssdCacheUsedBytes =
      prom?.getValue("splash_disk_used_bytes", undefined, "first") ??
      finiteNonNegInt(diskObj?.used_bytes);
    const ssdCacheLimitBytes =
      prom?.getValue("splash_disk_limit_bytes", undefined, "first") ??
      finiteNonNegInt(diskObj?.limit_bytes);
    const ssdReusedTokens =
      prom?.getValue("splash_cache_reused_disk_tokens_total", undefined, "first") ??
      finiteNonNegInt(cacheObj?.reused_disk_tokens);
    const kvSpillBytes = finiteNonNegInt(kvSpillPagesObj?.spilled_bytes);
    const gpuSharePct =
      prom?.getValue("splash_gpu_share_percent", undefined, "first") ??
      finiteNumber(gpuShareObj?.percent);
    const aneFfnState =
      typeof aneFfnObj?.state === "string" && aneFfnObj.state.trim()
        ? aneFfnObj.state.trim().toLowerCase()
        : null;
    const aneFfnShare = finiteNumber(aneFfnObj?.share);
    const aneFfnEvaluations = finiteNonNegInt(aneFfnObj?.evaluations);
    const kvCacheDtype =
      (typeof memoryPlanModelObj?.kv_format === "string" &&
      memoryPlanModelObj.kv_format.trim()
        ? memoryPlanModelObj.kv_format.trim()
        : null) ??
      (typeof identityKvObj?.format === "string" &&
      identityKvObj.format.trim()
        ? identityKvObj.format.trim()
        : null);
    const kvPoolTokens = finiteNonNegInt(
      memoryPlanBudgetObj?.kv_capacity_tokens,
    );

    const summaryParts = ["Splash", "Metal"];
    if (aneFfnState === "active") summaryParts.push("ANE");
    if (drafter === true) summaryParts.push("DFlash2");

    const extra: Record<string, unknown> = {
      httpReachable: true,
      backendSummary: summaryParts.join(" · "),
      ...(drafter === true ? { speculativeMode: "dflash2" } : {}),
      ...(ssdCacheUsedBytes !== null ? { ssdCacheUsedBytes } : {}),
      ...(ssdCacheLimitBytes !== null ? { ssdCacheLimitBytes } : {}),
      ...(ssdReusedTokens !== null ? { ssdReusedTokens } : {}),
      ...(kvSpillBytes !== null ? { kvSpillBytes } : {}),
      ...(gpuSharePct !== null ? { gpuSharePct } : {}),
      ...(aneFfnState !== null ? { aneFfnState } : {}),
      ...(aneFfnShare !== null ? { aneFfnShare } : {}),
      ...(aneFfnEvaluations !== null ? { aneFfnEvaluations } : {}),
      ...(weightsObj !== null && typeof weightsObj.released === "boolean"
        ? { weightsReleased: weightsObj.released }
        : {}),
      ...(weightsObj !== null && typeof weightsObj.restoring === "boolean"
        ? { weightsRestoring: weightsObj.restoring }
        : {}),
      ...(kvCacheDtype !== null ? { kvCacheDtype } : {}),
      ...(kvPoolTokens !== null ? { kvPoolTokens } : {}),
      ...(vision !== null ? { vision } : {}),
      ...(avgDecodeTpsRaw !== null && avgDecodeTpsRaw > 0
        ? { avgDecodeTps: round1(avgDecodeTpsRaw) }
        : {}),
      ...(avgPrefillTpsRaw !== null && avgPrefillTpsRaw > 0
        ? { avgPrefillTps: round1(avgPrefillTpsRaw) }
        : {}),
      ...(tpotP95Sec !== null ? { tpotP95Sec } : {}),
      ...(cachedMetricSource ? { cachedMetricSource } : {}),
      ...(authRequired ? { authRequired: true } : {}),
      ...(authStatusCode !== null ? { authStatusCode } : {}),
    };

    return {
      id: engineId,
      nodeId,
      port,
      via,
      backend: "splash",
      version: null,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status,
      model: primaryModel,
      models,
      activeModels,
      currentlyActiveModels,
      residentModels,
      promptIncludesCached: true,
      contextLength,
      modalities: uniqueModalities,
      vision,
      drafter,
      parallelSlots: maxConcurrency,
      slots: {
        total: maxConcurrency,
        running: activeRequests,
        waiting: waitingRequests,
        prefilling,
        decoding,
        idle: idleSlots,
      },
      decodeTps,
      prefillTps,
      cachedPrefillTps,
      kvCachePct,
      kvCacheUsedBytes,
      kvCacheTotalBytes,
      kvPagesTotal,
      kvPagesFree,
      kvPagesCached,
      prefixCacheHitPct,
      mtpDraftedTotal,
      mtpAcceptedTotal,
      mtpAcceptPct,
      ttftMedianSec,
      ttftP95Sec,
      tpotMedianSec,
      promptTokensTotal,
      cachedTokensTotal,
      outputTokensTotal,
      ...(tokenCounterSources ? { tokenCounterSources } : {}),
      activeRequests,
      queuedRequests: waitingRequests,
      deviceMemBytes,
      deviceMemPeakBytes,
      uptimeSec,
      httpReachable: true,
      containerName,
      extra,
    };
  }

  private parseSushi(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    health: Record<string, unknown> | null,
    healthStatus: number | null,
    modelsJson: Record<string, unknown> | null,
    prom: PromRegistry | null,
    metricsJson: Record<string, unknown> | null,
    propsJson: Record<string, unknown> | null,
    metricsDisabled: boolean,
    containerName: string | null,
    now: number,
  ): EngineSnapshot {
    const numOrNull = (v: unknown): number | null =>
      typeof v === "number" && Number.isFinite(v) ? v : null;

    const data = Array.isArray(modelsJson?.data)
      ? (modelsJson!.data as Record<string, unknown>[])
      : [];
    const loadedItems = data.filter(
      (m) =>
        m?.loaded === true ||
        m?.state === "ready" ||
        m?.state === "loading",
    );
    const readyItems = data.filter(
      (m) =>
        m?.state === "ready" || (m?.loaded === true && m?.state !== "loading"),
    );
    const loadingItems = data.filter((m) => m?.state === "loading");
    const loadedNames = loadedItems
      .map((m) => (typeof m.id === "string" ? m.id : null))
      .filter((id): id is string => id !== null);
    const allNames = data
      .map((m) => (typeof m?.id === "string" ? m.id : null))
      .filter((id): id is string => id !== null);
    const modelById = new Map<string, Record<string, unknown>>();
    for (const item of data) {
      if (typeof item?.id === "string") modelById.set(item.id, item);
    }

    const residentBytesSum = loadedItems.reduce(
      (sum, m) =>
        sum + (typeof m.bytes_resident === "number" ? m.bytes_resident : 0),
      0,
    );

    const gauges = isPlainObject(metricsJson?.gauges)
      ? (metricsJson!.gauges as Record<string, unknown>)
      : null;
    const counters = isPlainObject(metricsJson?.counters)
      ? (metricsJson!.counters as Record<string, unknown>)
      : null;
    const speculativeObj = isPlainObject(metricsJson?.speculative)
      ? (metricsJson!.speculative as Record<string, unknown>)
      : null;
    const prefixTiersObj = isPlainObject(metricsJson?.prefix_cache_tiers)
      ? (metricsJson!.prefix_cache_tiers as Record<string, unknown>)
      : null;
    const histogramsObj = isPlainObject(metricsJson?.histograms)
      ? (metricsJson!.histograms as Record<string, unknown>)
      : null;

    const propsSettings = isPlainObject(propsJson?.settings)
      ? (propsJson!.settings as Record<string, unknown>)
      : null;
    const propsMemory = isPlainObject(propsJson?.memory)
      ? (propsJson!.memory as Record<string, unknown>)
      : null;
    const propsGenSettings = isPlainObject(
      propsJson?.default_generation_settings,
    )
      ? (propsJson!.default_generation_settings as Record<string, unknown>)
      : null;
    const propsModelInfo = isPlainObject(propsJson?.model_info)
      ? (propsJson!.model_info as Record<string, unknown>)
      : null;
    const propsUpdate = isPlainObject(propsJson?.update)
      ? (propsJson!.update as Record<string, unknown>)
      : null;
    const propsFastModel = isPlainObject(propsJson?.fast_model)
      ? (propsJson!.fast_model as Record<string, unknown>)
      : null;
    const propsMtp = isPlainObject(propsSettings?.mtp)
      ? (propsSettings!.mtp as Record<string, unknown>)
      : null;
    const propsVision = isPlainObject(propsSettings?.vision)
      ? (propsSettings!.vision as Record<string, unknown>)
      : null;
    const propsKvCache = isPlainObject(propsSettings?.kv_cache)
      ? (propsSettings!.kv_cache as Record<string, unknown>)
      : null;
    const propsPrefixCache = isPlainObject(propsSettings?.prefix_cache)
      ? (propsSettings!.prefix_cache as Record<string, unknown>)
      : null;

    // Live token counters:
    // - sushi:generation_tokens_live is cumulative across completed + in-flight requests
    // - sushi:prefill_tokens_total (+ sushi:prefill_tokens_live) is already uncached
    // - vllm:prompt_tokens_total is inclusive (uncached prefill + cached prefix tokens)
    const explicitGenLive =
      prom?.getValue("sushi:generation_tokens_live", undefined, "sum") ??
      numOrNull(gauges?.generation_tokens_live) ??
      null;
    const outputTokensTotal =
      prom?.getValue("vllm:generation_tokens_total", undefined, "sum") ??
      numOrNull(counters?.generation_tokens_total) ??
      null;
    const genLive = explicitGenLive ?? outputTokensTotal;
    const rateOutputSource =
      explicitGenLive !== null
        ? "sushi_gen_live"
        : outputTokensTotal !== null
          ? "vllm_gen"
          : null;

    const explicitPrefillTotal =
      prom?.getValue("sushi:prefill_tokens_total", undefined, "sum") ??
      numOrNull(counters?.prefill_tokens_total) ??
      null;
    const fallbackPromptTotal =
      prom?.getValue("vllm:prompt_tokens_total", undefined, "sum") ??
      numOrNull(counters?.prompt_tokens_total) ??
      null;
    const prefillInFlight =
      prom?.getValue("sushi:prefill_tokens_live", undefined, "sum") ??
      numOrNull(gauges?.prefill_tokens_live) ??
      0;
    const cachedTokensTotal =
      prom?.getValue("sushi:prefix_cache_tokens_total", undefined, "sum") ??
      numOrNull(counters?.prefix_cache_tokens_total) ??
      null;

    let prefillLive: number | null = null;
    let ratePromptIncludesCached = true;
    let ratePromptSource: string | null = null;
    if (explicitPrefillTotal !== null) {
      prefillLive = explicitPrefillTotal + prefillInFlight;
      ratePromptIncludesCached = false;
      ratePromptSource = "sushi_prefill_live";
    } else if (fallbackPromptTotal !== null) {
      prefillLive = fallbackPromptTotal + prefillInFlight;
      ratePromptIncludesCached = true;
      ratePromptSource = "vllm_prompt";
    }

    const promptTokensTotal =
      fallbackPromptTotal ??
      (explicitPrefillTotal !== null
        ? explicitPrefillTotal + (cachedTokensTotal ?? 0)
        : null);

    // Speculative / MTP totals across all drafting modes (mtp, dspark, dflash, dfly2)
    let rawSpecDrafted =
      prom?.getValue("sushi:spec_drafted_tokens_total", undefined, "sum") ??
      null;
    let rawSpecAccepted =
      prom?.getValue("sushi:spec_accepted_tokens_total", undefined, "sum") ??
      null;
    const specModes: Record<
      string,
      { requests: number; rounds: number; drafted: number; accepted: number }
    > = {};
    if (speculativeObj) {
      let sumDrafted = 0;
      let sumAccepted = 0;
      let sawSpec = false;
      for (const mode of ["mtp", "dspark", "dflash", "dfly2"]) {
        const entry = speculativeObj[mode];
        if (!isPlainObject(entry)) continue;
        sawSpec = true;
        const d = numOrNull(entry.drafted) ?? 0;
        const a = numOrNull(entry.accepted) ?? 0;
        const r = numOrNull(entry.rounds) ?? 0;
        const reqs = numOrNull(entry.requests) ?? 0;
        sumDrafted += d;
        sumAccepted += a;
        if (d > 0 || r > 0 || reqs > 0) {
          specModes[mode] = {
            requests: reqs,
            rounds: r,
            drafted: d,
            accepted: a,
          };
        }
      }
      if (sawSpec) {
        if (rawSpecDrafted === null) rawSpecDrafted = sumDrafted;
        if (rawSpecAccepted === null) rawSpecAccepted = sumAccepted;
      }
    }
    const mtpDraftedTotal =
      rawSpecDrafted !== null && rawSpecDrafted > 0 ? rawSpecDrafted : null;
    const mtpAcceptedTotal =
      mtpDraftedTotal !== null && rawSpecAccepted !== null
        ? rawSpecAccepted
        : null;

    const rates = this.computeRates(
      engineId,
      now,
      genLive,
      prefillLive,
      cachedTokensTotal,
      mtpDraftedTotal,
      mtpAcceptedTotal,
      cachedTokensTotal !== null ? "sushi_prefix_cache" : null,
      ratePromptIncludesCached,
      rateOutputSource,
      ratePromptSource,
    );

    const mtpAcceptPct =
      rates.mtpRecentAcceptPct ??
      (mtpDraftedTotal !== null &&
      mtpAcceptedTotal !== null &&
      mtpDraftedTotal > 0
        ? round1(Math.min(100, (mtpAcceptedTotal / mtpDraftedTotal) * 100))
        : null);

    // Live sessions from /metrics.json
    const liveReqsByModel = new Map<string, number>();
    const liveGenByModel = new Map<string, number>();
    const liveKvByModel = new Map<string, number>();
    const cachedKvByModel = new Map<string, number>();
    let liveSessionsTotal = 0;
    let liveSessionStateBytes = 0;
    let liveContextTokensSum = 0;
    let liveContextLengthSum = 0;
    let sessionContextLength: number | null = null;
    let liveObservedCtxSum = 0;
    let liveObservedCtxCount = 0;
    let liveObservedCtxMissing = false;
    const activeSessionsSummary: Array<{
      model: string;
      phase: string;
      contextTokens: number;
      contextLength: number;
      generatedTokens: number;
      elapsedSeconds: number | null;
      stateBytes: number;
    }> = [];

    const sessionsArr = Array.isArray(metricsJson?.sessions)
      ? (metricsJson!.sessions as Record<string, unknown>[])
      : [];
    for (const s of sessionsArr) {
      const m = typeof s?.model === "string" ? s.model : null;
      if (!m) continue;
      const phase = typeof s.phase === "string" ? s.phase.toLowerCase() : "";
      const reqId = numOrNull(s.request_id) ?? 0;
      const stateBytes = numOrNull(s.state_bytes) ?? 0;
      const genTok = numOrNull(s.generated_tokens) ?? 0;
      const rawCtxTok = numOrNull(s.context_tokens);
      const ctxTok = rawCtxTok ?? 0;
      const ctxLen = numOrNull(s.context_length) ?? 0;
      const isLive =
        (phase !== "" && phase !== "cached" && phase !== "idle") || reqId > 0;
      if (isLive) {
        liveSessionsTotal += 1;
        liveReqsByModel.set(m, (liveReqsByModel.get(m) ?? 0) + 1);
        liveGenByModel.set(m, (liveGenByModel.get(m) ?? 0) + genTok);
        liveKvByModel.set(m, (liveKvByModel.get(m) ?? 0) + stateBytes);
        liveSessionStateBytes += stateBytes;
        if (ctxLen > 0) {
          liveContextTokensSum += ctxTok;
          liveContextLengthSum += ctxLen;
          if (sessionContextLength === null) sessionContextLength = ctxLen;
        }
        if (rawCtxTok !== null && rawCtxTok > 0) {
          liveObservedCtxSum += rawCtxTok;
          liveObservedCtxCount += 1;
        } else {
          liveObservedCtxMissing = true;
        }
        activeSessionsSummary.push({
          model: m,
          phase: phase || "active",
          contextTokens: ctxTok,
          contextLength: ctxLen,
          generatedTokens: genTok,
          elapsedSeconds: numOrNull(s.elapsed_seconds),
          stateBytes,
        });
      } else if (stateBytes > 0) {
        cachedKvByModel.set(m, (cachedKvByModel.get(m) ?? 0) + stateBytes);
      }
    }

    const totalSlots =
      prom?.getValue("sushi:max_concurrent") ??
      numOrNull(gauges?.max_concurrent) ??
      numOrNull(propsJson?.total_slots) ??
      numOrNull(propsSettings?.max_concurrent) ??
      null;
    const validNonNegCount = (v: number | null): number | null =>
      v !== null && Number.isFinite(v) && v >= 0 ? Math.floor(v) : null;
    const prefilling = validNonNegCount(
      prom?.getValue("sushi:requests_prefilling", undefined, "sum") ??
        numOrNull(gauges?.requests_prefilling) ??
        null,
    );
    const nativeDecoding = validNonNegCount(
      prom?.getValue("sushi:requests_decoding", undefined, "sum") ??
        numOrNull(gauges?.requests_decoding) ??
        null,
    );
    // P2-9: When `vllm:num_requests_running` is absent, derive active running count
    // from Sushi's validated native `prefilling + decoding` phase counters.
    const nativePhaseTotal =
      prefilling !== null && nativeDecoding !== null
        ? prefilling + nativeDecoding
        : prefilling !== null
          ? prefilling
          : nativeDecoding !== null
            ? nativeDecoding
            : null;
    const running =
      prom?.getValue("vllm:num_requests_running", undefined, "sum") ??
      numOrNull(gauges?.requests_running) ??
      nativePhaseTotal ??
      (metricsJson ? liveSessionsTotal : null);
    const waiting =
      prom?.getValue("vllm:num_requests_waiting", undefined, "sum") ??
      numOrNull(gauges?.requests_waiting) ??
      null;
    const decoding =
      nativeDecoding ??
      (running !== null && prefilling !== null
        ? Math.max(0, running - prefilling)
        : running);
    const idle =
      totalSlots !== null && running !== null
        ? Math.max(0, totalSlots - running)
        : null;

    // Per-model activity tracking
    const actMap = this.getEngineModelActivity(engineId);
    const trackedModels = new Set<string>([
      ...loadedNames,
      ...liveReqsByModel.keys(),
    ]);
    const nowActiveRanked: Array<{
      model: string;
      running: number;
      liveGen: number;
    }> = [];

    for (const m of trackedModels) {
      const prev = actMap.get(m);
      const run = liveReqsByModel.get(m) ?? 0;
      const liveGen = liveGenByModel.get(m) ?? 0;
      const isActiveNow = run > 0;
      actMap.set(m, {
        lastActiveAt: isActiveNow ? now : (prev?.lastActiveAt ?? 0),
        lastObservedAt: now,
        lastGenTokens: liveGen > 0 ? liveGen : (prev?.lastGenTokens ?? null),
        lastPromptTokens: prev?.lastPromptTokens ?? null,
        lastAccessSec: prev?.lastAccessSec ?? null,
        liveTps: isActiveNow ? (rates.decodeDeltaTps ?? 0) : 0,
        runningReqs: run,
      });
      if (isActiveNow) {
        nowActiveRanked.push({ model: m, running: run, liveGen });
      }
    }

    let activeModels: string[] = [];
    let currentlyActiveModels: string[] = [];
    if (nowActiveRanked.length > 0) {
      nowActiveRanked.sort(
        (a, b) =>
          b.running - a.running ||
          b.liveGen - a.liveGen ||
          (liveKvByModel.get(b.model) ?? 0) - (liveKvByModel.get(a.model) ?? 0),
      );
      currentlyActiveModels = nowActiveRanked.map((x) => x.model);
      activeModels = currentlyActiveModels;
    } else if (
      loadedNames.length === 1 &&
      ((running ?? 0) > 0 ||
        (waiting ?? 0) > 0 ||
        (rates.decodeDeltaTps ?? 0) > 0.1 ||
        (rates.prefillDeltaTps ?? 0) > 1)
    ) {
      currentlyActiveModels = [loadedNames[0]];
      activeModels = [loadedNames[0]];
      const prev = actMap.get(loadedNames[0]);
      actMap.set(loadedNames[0], {
        lastActiveAt: now,
        lastObservedAt: now,
        lastGenTokens: prev?.lastGenTokens ?? null,
        lastPromptTokens: prev?.lastPromptTokens ?? null,
        lastAccessSec: prev?.lastAccessSec ?? null,
        liveTps: rates.decodeDeltaTps ?? 0,
        runningReqs: running ?? 1,
      });
    } else {
      const recentActive: Array<{ model: string; lastActiveAt: number }> = [];
      for (const m of loadedNames) {
        const rec = actMap.get(m);
        if (
          rec &&
          rec.lastActiveAt > 0 &&
          now - rec.lastActiveAt <= RECENT_ACTIVE_WINDOW_MS
        ) {
          recentActive.push({ model: m, lastActiveAt: rec.lastActiveAt });
        }
      }
      if (recentActive.length > 0) {
        recentActive.sort((a, b) => b.lastActiveAt - a.lastActiveAt);
        activeModels = recentActive.map((x) => x.model);
      }
    }

    const activeRank = new Map<string, number>(
      activeModels.map((m, idx) => [m, idx]),
    );
    // P2-11: Preserve empty residentModels (`[]`) when 0 models are loaded & none are currently running
    const orderedResidentModels = Array.from(
      new Set([...currentlyActiveModels, ...loadedNames]),
    ).sort((a, b) => {
      const aAct = activeRank.get(a);
      const bAct = activeRank.get(b);
      if (aAct !== undefined || bAct !== undefined) {
        return (aAct ?? 1e9) - (bAct ?? 1e9);
      }
      const aLast = actMap.get(a)?.lastActiveAt ?? 0;
      const bLast = actMap.get(b)?.lastActiveAt ?? 0;
      if (aLast !== bLast) return bLast - aLast;
      const aKv = (liveKvByModel.get(a) ?? 0) + (cachedKvByModel.get(a) ?? 0);
      const bKv = (liveKvByModel.get(b) ?? 0) + (cachedKvByModel.get(b) ?? 0);
      if (aKv !== bKv) return bKv - aKv;
      const aBytes = numOrNull(modelById.get(a)?.bytes_resident) ?? 0;
      const bBytes = numOrNull(modelById.get(b)?.bytes_resident) ?? 0;
      return bBytes - aBytes;
    });

    const fastActiveModel =
      typeof propsFastModel?.active === "string" && propsFastModel.active.trim()
        ? propsFastModel.active.trim()
        : null;
    const primaryModel =
      activeModels[0] ??
      orderedResidentModels[0] ??
      fastActiveModel ??
      allNames[0] ??
      null;
    const primaryItem =
      (primaryModel ? modelById.get(primaryModel) : null) ??
      loadedItems[0] ??
      data[0] ??
      null;

    const contextLength =
      sessionContextLength ??
      numOrNull(primaryItem?.context_length) ??
      numOrNull(primaryItem?.max_model_len) ??
      numOrNull(propsGenSettings?.n_ctx) ??
      numOrNull(propsModelInfo?.max_position_embeddings) ??
      null;

    const modalities: string[] = [];
    if (Array.isArray(primaryItem?.input_modalities)) {
      for (const m of primaryItem.input_modalities) {
        if (typeof m === "string" && !modalities.includes(m)) {
          modalities.push(m);
        }
      }
    }
    if (Array.isArray(primaryItem?.capabilities)) {
      for (const c of primaryItem.capabilities) {
        if (c === "vision" && !modalities.includes("vision")) {
          modalities.push("vision");
        }
        if (c === "reasoning" && !modalities.includes("reasoning")) {
          modalities.push("reasoning");
        }
      }
    }
    if (modalities.length === 0) modalities.push("text");

    const primaryMeta = isPlainObject(primaryItem?.meta)
      ? (primaryItem!.meta as Record<string, unknown>)
      : {};
    const vision =
      propsVision?.loaded === true ||
      modalities.includes("vision") ||
      modalities.includes("image")
        ? true
        : propsVision?.loaded === false
          ? false
          : null;
    const propsDrafterName =
      typeof propsSettings?.drafter === "string"
        ? propsSettings.drafter.trim().toLowerCase()
        : "";
    const hasDrafter =
      propsMtp?.loaded === true ||
      primaryMeta.mtp_loaded === true ||
      primaryMeta.drafter_loaded === true ||
      (propsDrafterName !== "" && propsDrafterName !== "none") ||
      mtpDraftedTotal !== null;
    const drafter = hasDrafter
      ? true
      : propsMtp?.loaded === false &&
          (propsDrafterName === "" || propsDrafterName === "none")
        ? false
        : null;

    // KV cache usage
    const kvCacheUsedBytes =
      numOrNull(propsMemory?.kv_cache_bytes) ??
      (liveSessionStateBytes > 0 ? liveSessionStateBytes : null);
    const kvCachePct =
      liveContextLengthSum > 0
        ? round1(
            Math.min(
              100,
              Math.max(0, (liveContextTokensSum / liveContextLengthSum) * 100),
            ),
          )
        : null;

    // Prefix cache hit %
    const prefixQueries =
      prom?.getValue("vllm:prefix_cache_queries_total", undefined, "sum") ??
      numOrNull(counters?.prefix_cache_queries_total) ??
      null;
    const prefixHits =
      prom?.getValue("vllm:prefix_cache_hits_total", undefined, "sum") ??
      numOrNull(counters?.prefix_cache_hits_total) ??
      null;
    let prefixCacheHitPct: number | null = null;
    if (prefixQueries !== null && prefixHits !== null && prefixQueries > 0) {
      prefixCacheHitPct = round1(
        Math.min(100, (prefixHits / prefixQueries) * 100),
      );
    } else if (
      promptTokensTotal !== null &&
      promptTokensTotal > 0 &&
      cachedTokensTotal !== null &&
      cachedTokensTotal > 0
    ) {
      prefixCacheHitPct = round1(
        Math.min(100, (cachedTokensTotal / promptTokensTotal) * 100),
      );
    }

    // TTFT histogram quantiles (Prometheus primary, /metrics.json histograms fallback)
    const jsonHistQuantile = (
      hist: unknown,
      q: number,
    ): number | null => {
      if (!isPlainObject(hist)) return null;
      const count = numOrNull(hist.count);
      const bounds = Array.isArray(hist.bounds) ? hist.bounds : null;
      const counts = Array.isArray(hist.bucket_counts)
        ? hist.bucket_counts
        : null;
      if (!count || count <= 0 || !bounds || !counts) return null;
      const targetRank = q * count;
      let prevBound = 0;
      let prevCount = 0;
      for (let i = 0; i < bounds.length && i < counts.length; i++) {
        const b = numOrNull(bounds[i]);
        const c = numOrNull(counts[i]);
        if (b === null || c === null) continue;
        if (c >= targetRank) {
          const span = c - prevCount;
          if (span <= 0) return b;
          const frac = Math.max(0, Math.min(1, (targetRank - prevCount) / span));
          return prevBound + frac * (b - prevBound);
        }
        prevBound = b;
        prevCount = c;
      }
      return prevBound > 0 ? prevBound : null;
    };

    const ttftMedianRaw =
      prom?.getHistogramQuantile("vllm:time_to_first_token_seconds", 0.5) ??
      jsonHistQuantile(histogramsObj?.time_to_first_token_seconds, 0.5);
    const ttftP95Raw =
      prom?.getHistogramQuantile("vllm:time_to_first_token_seconds", 0.95) ??
      jsonHistQuantile(histogramsObj?.time_to_first_token_seconds, 0.95);

    // Device / Metal memory footprint
    const memoryMb =
      prom?.getValue("sushi:memory_mb") ?? numOrNull(gauges?.memory_mb) ?? null;
    const mlxActiveBytes =
      prom?.getValue("sushi:mlx_active_bytes") ??
      numOrNull(gauges?.mlx_active_bytes) ??
      null;
    const deviceMemBytes =
      numOrNull(propsMemory?.process_metal_bytes) ??
      numOrNull(propsMemory?.process_active_bytes) ??
      mlxActiveBytes ??
      (memoryMb !== null && memoryMb > 0
        ? Math.round(memoryMb * 1024 * 1024)
        : null) ??
      (residentBytesSum > 0 ? residentBytesSum : null);
    const deviceMemPeakBytes =
      numOrNull(propsMemory?.process_peak_bytes) ??
      numOrNull(propsMemory?.peak_bytes) ??
      null;

    // Version & status
    const version =
      (typeof propsSettings?.version === "string" &&
        propsSettings.version.trim()) ||
      (typeof propsUpdate?.current === "string" &&
        propsUpdate.current.trim()) ||
      (typeof health?.version === "string" && health.version.trim()) ||
      null;

    const status: EngineSnapshot["status"] =
      healthStatus === 503 ||
      (loadingItems.length > 0 && readyItems.length === 0)
        ? "warming"
        : "online";

    const decodeEffBwMbps =
      prom?.getValue("sushi:decode_eff_bw_mbps") ??
      numOrNull(gauges?.decode_eff_bw_mbps) ??
      null;
    const socPeakBwGbps =
      prom?.getValue("sushi:soc_peak_mem_bw_gbps") ??
      numOrNull(gauges?.soc_peak_mem_bw_gbps) ??
      null;
    const ssdReadMbps =
      prom?.getValue("sushi:ssd_read_mbps") ??
      numOrNull(gauges?.ssd_read_mbps) ??
      null;
    const batchedGroupSize =
      prom?.getValue("sushi:batched_group_size") ??
      numOrNull(gauges?.batched_group_size) ??
      null;
    const hotCacheBytes =
      prom?.getValue("sushi:prefix_cache_hot_bytes") ??
      numOrNull(prefixTiersObj?.hot_bytes) ??
      null;

    return {
      id: engineId,
      nodeId,
      port,
      via,
      backend: "sushi",
      version,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status,
      model: primaryModel,
      models:
        orderedResidentModels.length > 0
          ? orderedResidentModels
          : allNames.slice(0, 12),
      activeModels,
      currentlyActiveModels,
      residentModels: orderedResidentModels,
      promptIncludesCached: true,
      contextLength,
      observedContextTokens:
        !liveObservedCtxMissing &&
        liveObservedCtxCount > 0 &&
        (running === null || liveObservedCtxCount >= running)
          ? Math.round(liveObservedCtxSum / liveObservedCtxCount)
          : null,
      modalities,
      vision,
      drafter,
      parallelSlots: totalSlots,
      slots: {
        total: totalSlots,
        running,
        waiting,
        prefilling,
        decoding,
        idle,
      },
      decodeTps: rates.decodeDeltaTps,
      prefillTps: rates.prefillDeltaTps,
      cachedPrefillTps: rates.cachedPrefillDeltaTps,
      kvCachePct,
      kvCacheUsedBytes,
      kvCacheTotalBytes: null,
      kvPagesTotal: null,
      kvPagesFree: null,
      kvPagesCached: null,
      prefixCacheHitPct,
      mtpDraftedTotal,
      mtpAcceptedTotal,
      mtpAcceptPct,
      ttftMedianSec: ttftMedianRaw !== null ? round2(ttftMedianRaw) : null,
      ttftP95Sec: ttftP95Raw !== null ? round2(ttftP95Raw) : null,
      tpotMedianSec: null,
      promptTokensTotal,
      cachedTokensTotal,
      outputTokensTotal,
      activeRequests: running,
      deviceMemBytes,
      deviceMemPeakBytes,
      uptimeSec: null,
      containerName,
      extra: {
        metricsEnabled:
          !metricsDisabled && (prom !== null || metricsJson !== null),
        engine:
          (typeof propsSettings?.engine === "string" && propsSettings.engine) ||
          (typeof primaryMeta.engine === "string" && primaryMeta.engine) ||
          "sushi-cooler",
        serverVersionHash:
          typeof propsJson?.server_version === "string"
            ? propsJson.server_version
            : null,
        architecture:
          (typeof primaryMeta.architecture === "string" &&
            primaryMeta.architecture) ||
          (typeof propsGenSettings?.model === "string" &&
            propsGenSettings.model) ||
          null,
        quantization:
          typeof primaryMeta.quantization === "string"
            ? primaryMeta.quantization
            : null,
        kvCacheScheme:
          (typeof propsKvCache?.scheme === "string" && propsKvCache.scheme) ||
          (typeof propsSettings?.kv_quant === "string" &&
            `kv${propsSettings.kv_quant}`) ||
          null,
        decodeEffBwGBs:
          decodeEffBwMbps !== null && decodeEffBwMbps > 0
            ? round1(decodeEffBwMbps / 1000)
            : null,
        socPeakMemBwGBs: socPeakBwGbps,
        ssdReadMBps: ssdReadMbps,
        batchedGroupSize,
        mtpDepth: numOrNull(propsMtp?.depth),
        speculative: Object.keys(specModes).length > 0 ? specModes : null,
        hotCacheBytes,
        prefixCacheDiskUsedBytes: numOrNull(propsPrefixCache?.disk_used_bytes),
        prefixCacheDiskEntries: numOrNull(propsPrefixCache?.disk_entries),
        prefixCacheTierHits: isPlainObject(prefixTiersObj?.hits)
          ? prefixTiersObj!.hits
          : null,
        loadedCount: orderedResidentModels.length,
        availableCount: allNames.length,
        activeSessions: activeSessionsSummary,
      },
    };
  }

  private parseMlxServe(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    health: Record<string, unknown> | null,
    modelsJson: Record<string, unknown> | null,
    prom: PromRegistry | null,
    metricsJson: Record<string, unknown> | null,
    apiPsJson: Record<string, unknown> | null,
    apiVersion: Record<string, unknown> | null,
    metricsDisabled: boolean,
    containerName: string | null,
    now: number,
  ): EngineSnapshot {
    const data = Array.isArray(modelsJson?.data)
      ? (modelsJson!.data as Record<string, unknown>[])
      : [];
    const loadedItems = data.filter((m) => m?.loaded === true);
    const loadedNames = loadedItems
      .map((m) => (typeof m.id === "string" ? m.id : null))
      .filter((id): id is string => id !== null);
    const allNames = data
      .map((m) => (typeof m?.id === "string" ? m.id : null))
      .filter((id): id is string => id !== null);
    const loadedById = new Map<string, Record<string, unknown>>();
    for (const item of data) {
      if (typeof item?.id === "string") loadedById.set(item.id, item);
    }

    // Resident bytes from /v1/models or Prometheus
    const residentBytesSum = loadedItems.reduce(
      (sum, m) =>
        sum + (typeof m.bytes_resident === "number" ? m.bytes_resident : 0),
      0,
    );
    const gauges =
      (metricsJson?.gauges as Record<string, unknown> | undefined) ?? null;
    const counters =
      (metricsJson?.counters as Record<string, unknown> | undefined) ?? null;
    const numOrNull = (v: unknown): number | null =>
      typeof v === "number" && Number.isFinite(v) ? v : null;

    const weightsBytes =
      prom?.getValue("mlx_serve:weights_live_bytes", undefined, "sum") ??
      numOrNull(gauges?.weights_live_bytes) ??
      null;
    const liveKvBytes =
      prom?.getValue("mlx_serve:live_kv_bytes", undefined, "sum") ??
      numOrNull(gauges?.live_kv_bytes) ??
      null;
    const hotCacheBytes =
      prom?.getValue("mlx_serve:hot_cache_bytes", undefined, "sum") ??
      numOrNull(gauges?.hot_cache_bytes) ??
      null;
    const mlxActiveBytes =
      prom?.getValue("mlx_serve:mlx_active_bytes", undefined, "sum") ??
      numOrNull(gauges?.mlx_active_bytes) ??
      null;
    const deviceMemBytes =
      weightsBytes !== null
        ? weightsBytes + (liveKvBytes ?? 0)
        : mlxActiveBytes ?? (residentBytesSum > 0 ? residentBytesSum : null);

    // Live token counters:
    // - mlx_serve:generation_tokens_live is cumulative (completed + in-flight)
    // - mlx_serve:prefill_tokens_total (+ mlx_serve:prefill_tokens_live) is already uncached
    // - vllm:prompt_tokens_total is inclusive (uncached prefill + cached prefix tokens)
    const explicitGenLive =
      prom?.getValue("mlx_serve:generation_tokens_live", undefined, "sum") ??
      numOrNull(gauges?.generation_tokens_live) ??
      null;
    const outputTokensTotal =
      prom?.getValue("vllm:generation_tokens_total", undefined, "sum") ??
      numOrNull(counters?.generation_tokens_total) ??
      null;
    const genLive = explicitGenLive ?? outputTokensTotal;
    const rateOutputSource =
      explicitGenLive !== null
        ? "mlx_gen_live"
        : outputTokensTotal !== null
          ? "vllm_gen"
          : null;

    const explicitPrefillTotal =
      prom?.getValue("mlx_serve:prefill_tokens_total", undefined, "sum") ??
      numOrNull(counters?.prefill_tokens_total) ??
      null;
    const fallbackPromptTotal =
      prom?.getValue("vllm:prompt_tokens_total", undefined, "sum") ??
      numOrNull(counters?.prompt_tokens_total) ??
      null;
    const prefillInFlight =
      prom?.getValue("mlx_serve:prefill_tokens_live", undefined, "sum") ??
      numOrNull(gauges?.prefill_tokens_live) ??
      0;
    const cachedTokensTotal =
      prom?.getValue("mlx_serve:prefix_cache_tokens_total", undefined, "sum") ??
      numOrNull(counters?.prefix_cache_tokens_total) ??
      null;

    let prefillLive: number | null = null;
    let ratePromptIncludesCached = true;
    let ratePromptSource: string | null = null;
    if (explicitPrefillTotal !== null) {
      prefillLive = explicitPrefillTotal + prefillInFlight;
      ratePromptIncludesCached = false;
      ratePromptSource = "mlx_prefill_live";
    } else if (fallbackPromptTotal !== null) {
      prefillLive = fallbackPromptTotal + prefillInFlight;
      ratePromptIncludesCached = true;
      ratePromptSource = "vllm_prompt";
    }

    // Keep cumulative lifetime totals strictly separate from transient live/in-flight gauges
    // (`generation_tokens_live`, `prefill_tokens_live`) so omitted counters or aborted in-flight
    // requests never trigger false counter resets or lifetime double-counting.
    const promptTokensTotal =
      fallbackPromptTotal ??
      (explicitPrefillTotal !== null
        ? explicitPrefillTotal + (cachedTokensTotal ?? 0)
        : null);

    const rates = this.computeRates(
      engineId,
      now,
      genLive,
      prefillLive,
      cachedTokensTotal,
      null,
      null,
      cachedTokensTotal !== null ? "mlx_prefix_cache" : null,
      ratePromptIncludesCached,
      rateOutputSource,
      ratePromptSource,
    );

    const running =
      prom?.getValue("vllm:num_requests_running", undefined, "sum") ??
      numOrNull(gauges?.requests_running) ??
      null;
    const waiting =
      prom?.getValue("vllm:num_requests_waiting", undefined, "sum") ??
      numOrNull(gauges?.requests_waiting) ??
      null;
    const prefilling =
      prom?.getValue("mlx_serve:requests_prefilling", undefined, "sum") ??
      numOrNull(gauges?.requests_prefilling) ??
      null;
    const decoding =
      running !== null && prefilling !== null
        ? Math.max(0, running - prefilling)
        : running;

    // Per-model live activity discovery:
    // 1. /metrics.json `sessions` (live decode/prefill/waiting sessions vs cached prefix entries)
    // 2. /metrics.json `usage` (per-model cumulative counters + live delta tracking)
    // 3. Prometheus per-model labels fallback (if a future mlx-serve adds labels)
    // 4. /api/ps order fallback when metrics are disabled
    const liveReqsByModel = new Map<string, number>();
    const liveGenByModel = new Map<string, number>();
    const liveKvByModel = new Map<string, number>();
    const cachedKvByModel = new Map<string, number>();
    const usageByModel = new Map<
      string,
      { requests: number; prompt: number; cached: number; gen: number }
    >();

    const sessionsArr = Array.isArray(metricsJson?.sessions)
      ? (metricsJson!.sessions as Record<string, unknown>[])
      : [];
    for (const s of sessionsArr) {
      const m = typeof s?.model === "string" ? s.model : null;
      if (!m) continue;
      const phase = typeof s.phase === "string" ? s.phase.toLowerCase() : "";
      const reqId = typeof s.request_id === "number" ? s.request_id : 0;
      const stateBytes = typeof s.state_bytes === "number" ? s.state_bytes : 0;
      const genTok =
        typeof s.generated_tokens === "number" ? s.generated_tokens : 0;
      const isLive =
        (phase !== "" && phase !== "cached" && phase !== "idle") || reqId > 0;
      if (isLive) {
        liveReqsByModel.set(m, (liveReqsByModel.get(m) ?? 0) + 1);
        liveGenByModel.set(m, (liveGenByModel.get(m) ?? 0) + genTok);
        liveKvByModel.set(m, (liveKvByModel.get(m) ?? 0) + stateBytes);
      } else if (stateBytes > 0) {
        cachedKvByModel.set(m, (cachedKvByModel.get(m) ?? 0) + stateBytes);
      }
    }

    const usageArr = Array.isArray(metricsJson?.usage)
      ? (metricsJson!.usage as Record<string, unknown>[])
      : [];
    const nonNegNum = (v: unknown): number =>
      typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : 0;
    for (const u of usageArr) {
      const m = typeof u?.model === "string" ? u.model : null;
      if (!m) continue;
      usageByModel.set(m, {
        requests: nonNegNum(u.requests),
        prompt: nonNegNum(u.prompt_tokens),
        cached: nonNegNum(u.cached_tokens),
        gen: nonNegNum(u.generation_tokens),
      });
    }

    const promPerModel = this.extractPromPerModelActivity(
      engineId,
      prom,
      {
        running: ["vllm:num_requests_running"],
        waiting: ["vllm:num_requests_waiting"],
        genTokens: [
          "mlx_serve:generation_tokens_live",
          "vllm:generation_tokens_total",
        ],
        promptTokens: [
          "mlx_serve:prefill_tokens_total",
          "vllm:prompt_tokens_total",
        ],
        liveKvBytes: ["mlx_serve:live_kv_bytes"],
      },
      loadedNames,
      now,
    );

    const actMap = this.getEngineModelActivity(engineId);
    const trackedModels = new Set<string>([
      ...loadedNames,
      ...liveReqsByModel.keys(),
      ...usageByModel.keys(),
    ]);

    const nowActiveRanked: Array<{
      model: string;
      running: number;
      tps: number;
      liveGen: number;
    }> = [];

    for (const m of trackedModels) {
      const prev = actMap.get(m);
      const run = liveReqsByModel.get(m) ?? 0;
      const u = usageByModel.get(m);
      const liveGen = liveGenByModel.get(m) ?? 0;
      const combinedGen = u !== undefined ? u.gen + liveGen : null;
      const combinedPrompt = u !== undefined ? u.prompt : null;

      let tps = 0;
      let hasDelta = false;
      if (prev && now > prev.lastObservedAt) {
        const dtSec = (now - prev.lastObservedAt) / 1000;
        if (dtSec >= 0.25 && dtSec <= 120) {
          if (
            combinedGen !== null &&
            prev.lastGenTokens !== null &&
            combinedGen > prev.lastGenTokens
          ) {
            tps = round1((combinedGen - prev.lastGenTokens) / dtSec);
            hasDelta = true;
          }
          if (
            combinedPrompt !== null &&
            prev.lastPromptTokens !== null &&
            combinedPrompt > prev.lastPromptTokens
          ) {
            hasDelta = true;
          }
        }
      }

      const isActiveNow = run > 0 || hasDelta;
      const nextRec: ModelActivityRecord = {
        lastActiveAt: isActiveNow ? now : (prev?.lastActiveAt ?? 0),
        lastObservedAt: now,
        lastGenTokens: combinedGen ?? prev?.lastGenTokens ?? null,
        lastPromptTokens: combinedPrompt ?? prev?.lastPromptTokens ?? null,
        lastAccessSec: prev?.lastAccessSec ?? null,
        liveTps: isActiveNow ? tps : 0,
        runningReqs: run,
      };
      actMap.set(m, nextRec);

      if (isActiveNow) {
        nowActiveRanked.push({ model: m, running: run, tps, liveGen });
      }
    }

    let activeModels: string[] = [];
    let currentlyActiveModels: string[] = [];
    if (nowActiveRanked.length > 0) {
      nowActiveRanked.sort(
        (a, b) =>
          b.running - a.running ||
          b.tps - a.tps ||
          b.liveGen - a.liveGen ||
          (liveKvByModel.get(b.model) ?? 0) - (liveKvByModel.get(a.model) ?? 0),
      );
      currentlyActiveModels = nowActiveRanked.map((x) => x.model);
      activeModels = currentlyActiveModels;
    } else if (promPerModel.currentlyActiveModels.length > 0) {
      currentlyActiveModels = promPerModel.currentlyActiveModels;
      activeModels = promPerModel.activeModels;
    } else if (
      loadedNames.length === 1 &&
      ((running ?? 0) > 0 ||
        (waiting ?? 0) > 0 ||
        (rates.decodeDeltaTps ?? 0) > 0.1 ||
        (rates.prefillDeltaTps ?? 0) > 1)
    ) {
      // Single loaded model with active engine counters
      currentlyActiveModels = [loadedNames[0]];
      activeModels = [loadedNames[0]];
      const prev = actMap.get(loadedNames[0]);
      actMap.set(loadedNames[0], {
        lastActiveAt: now,
        lastObservedAt: now,
        lastGenTokens: prev?.lastGenTokens ?? null,
        lastPromptTokens: prev?.lastPromptTokens ?? null,
        lastAccessSec: prev?.lastAccessSec ?? null,
        liveTps: rates.decodeDeltaTps ?? 0,
        runningReqs: running ?? 1,
      });
    } else if (promPerModel.activeModels.length > 0) {
      activeModels = promPerModel.activeModels;
    } else {
      // Keep recently active model(s) across brief inter-request gaps (20s window)
      const recentActive: Array<{ model: string; lastActiveAt: number }> = [];
      for (const m of loadedNames) {
        const rec = actMap.get(m);
        if (rec && rec.lastActiveAt > 0 && now - rec.lastActiveAt <= RECENT_ACTIVE_WINDOW_MS) {
          recentActive.push({ model: m, lastActiveAt: rec.lastActiveAt });
        }
      }
      if (recentActive.length > 0) {
        recentActive.sort((a, b) => b.lastActiveAt - a.lastActiveAt);
        activeModels = recentActive.map((x) => x.model);
      }
    }

    // /api/ps order (strip :latest tag) as tie-breaker when metrics are unavailable
    const psOrder = new Map<string, number>();
    if (Array.isArray(apiPsJson?.models)) {
      (apiPsJson!.models as Record<string, unknown>[]).forEach((entry, idx) => {
        const rawName = String(entry?.name ?? entry?.model ?? "");
        const cleanName = rawName.replace(/:latest$/i, "");
        if (cleanName && !psOrder.has(cleanName)) {
          psOrder.set(cleanName, idx);
        }
      });
    }

    // Order resident models: active first, then most recently active / highest usage / cached KV / ps order / bytes_resident
    const activeSet = new Set(activeModels);
    const activeRank = new Map<string, number>(
      activeModels.map((m, idx) => [m, idx]),
    );
    // P2-11: Preserve empty residentModels (`[]`) when 0 models are loaded & none are currently running
    const orderedResidentModels = Array.from(
      new Set([...currentlyActiveModels, ...loadedNames]),
    ).sort((a, b) => {
      const aAct = activeRank.get(a);
      const bAct = activeRank.get(b);
      if (aAct !== undefined || bAct !== undefined) {
        return (aAct ?? 1e9) - (bAct ?? 1e9);
      }
      const aLast = actMap.get(a)?.lastActiveAt ?? 0;
      const bLast = actMap.get(b)?.lastActiveAt ?? 0;
      if (aLast !== bLast) return bLast - aLast;

      const aKv =
        (liveKvByModel.get(a) ?? 0) +
        (cachedKvByModel.get(a) ?? 0) +
        (promPerModel.kvBytesByModel.get(a) ?? 0);
      const bKv =
        (liveKvByModel.get(b) ?? 0) +
        (cachedKvByModel.get(b) ?? 0) +
        (promPerModel.kvBytesByModel.get(b) ?? 0);
      if (aKv !== bKv) return bKv - aKv;

      const aUsage = usageByModel.get(a);
      const bUsage = usageByModel.get(b);
      const aTok = (aUsage?.gen ?? 0) + (aUsage?.prompt ?? 0);
      const bTok = (bUsage?.gen ?? 0) + (bUsage?.prompt ?? 0);
      if (aTok !== bTok) return bTok - aTok;

      const aPs = psOrder.get(a);
      const bPs = psOrder.get(b);
      if (aPs !== undefined || bPs !== undefined) {
        return (aPs ?? 1e9) - (bPs ?? 1e9);
      }

      const aBytes =
        typeof loadedById.get(a)?.bytes_resident === "number"
          ? (loadedById.get(a)!.bytes_resident as number)
          : 0;
      const bBytes =
        typeof loadedById.get(b)?.bytes_resident === "number"
          ? (loadedById.get(b)!.bytes_resident as number)
          : 0;
      return bBytes - aBytes;
    });

    const primaryModel =
      activeModels[0] ??
      promPerModel.mostRecentModel ??
      orderedResidentModels[0] ??
      allNames[0] ??
      null;
    const primaryItem =
      (primaryModel ? loadedById.get(primaryModel) : null) ??
      loadedItems[0] ??
      data[0] ??
      null;

    const rawCtx = primaryItem?.context_length ?? primaryItem?.max_model_len;
    const contextLength =
      typeof rawCtx === "number" && Number.isFinite(rawCtx) ? rawCtx : null;

    const modalities: string[] = [];
    if (Array.isArray(primaryItem?.input_modalities)) {
      for (const m of primaryItem.input_modalities) {
        if (typeof m === "string") modalities.push(m);
      }
    }
    if (Array.isArray(primaryItem?.capabilities)) {
      for (const c of primaryItem.capabilities) {
        if (c === "vision" && !modalities.includes("vision")) modalities.push("vision");
        if (c === "reasoning" && !modalities.includes("reasoning")) modalities.push("reasoning");
      }
    }
    if (modalities.length === 0) modalities.push("text");

    const meta = (primaryItem?.meta as Record<string, unknown> | undefined) ?? {};
    const vision =
      modalities.includes("vision") || modalities.includes("image")
        ? true
        : null;
    const drafter =
      Boolean(meta.mtp_loaded || meta.drafter_loaded) ? true : null;

    // Per-model cumulative token counters for accurate TokenStore attribution.
    // Strictly sourced from cumulative `/metrics.json` `usage` entries — NEVER mix or
    // substitute transient in-flight session gauges (`liveGenByModel`) into cumulative
    // lifetime counters when `usage` is omitted.
    const perModelTokens: PerModelTokenUsage[] = [];
    if (usageByModel.size > 0) {
      for (const [m, u] of usageByModel.entries()) {
        const promptTok = u.prompt;
        const cachedTok = u.cached;
        const outputTok = u.gen;
        if (promptTok > 0 || outputTok > 0 || activeSet.has(m)) {
          perModelTokens.push({
            model: m,
            promptTokens: promptTok,
            cachedTokens: cachedTok,
            outputTokens: outputTok,
            active: activeSet.has(m),
          });
        }
      }
    }

    const prefixQueries =
      prom?.getValue("vllm:prefix_cache_queries_total", undefined, "sum") ??
      numOrNull(counters?.prefix_cache_queries_total) ??
      null;
    const prefixHits =
      prom?.getValue("vllm:prefix_cache_hits_total", undefined, "sum") ??
      numOrNull(counters?.prefix_cache_hits_total) ??
      null;
    const prefixCacheHitPct =
      prefixQueries !== null && prefixHits !== null && prefixQueries > 0
        ? round1(Math.min(100, (prefixHits / prefixQueries) * 100))
        : null;

    const ttftMedianSec =
      prom?.getHistogramQuantile("vllm:time_to_first_token_seconds", 0.5) ?? null;
    const ttftP95Sec =
      prom?.getHistogramQuantile("vllm:time_to_first_token_seconds", 0.95) ?? null;

    const startTimeSec =
      prom?.getValue("mlx_serve:process_start_time_seconds") ??
      numOrNull(gauges?.process_start_time_seconds) ??
      null;
    const uptimeSec =
      startTimeSec !== null && startTimeSec > 0
        ? Math.max(0, Math.floor(now / 1000 - startTimeSec))
        : null;

    const version =
      (typeof apiVersion?.version === "string" && apiVersion.version) ||
      (typeof health?.version === "string" && health.version) ||
      null;

    return {
      id: engineId,
      nodeId,
      port,
      via,
      backend: "mlx-serve",
      version,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status: "online",
      model: primaryModel,
      models:
        orderedResidentModels.length > 0
          ? orderedResidentModels
          : allNames.slice(0, 12),
      activeModels,
      currentlyActiveModels,
      residentModels: orderedResidentModels,
      promptIncludesCached: true,
      perModelTokens: perModelTokens.length > 0 ? perModelTokens : undefined,
      contextLength,
      modalities,
      vision,
      drafter,
      parallelSlots: null,
      slots: {
        total: null,
        running,
        waiting,
        prefilling,
        decoding,
        idle: null,
      },
      decodeTps: rates.decodeDeltaTps,
      prefillTps: rates.prefillDeltaTps,
      cachedPrefillTps: rates.cachedPrefillDeltaTps,
      kvCachePct: null,
      kvCacheUsedBytes: liveKvBytes,
      kvCacheTotalBytes: null,
      kvPagesTotal: null,
      kvPagesFree: null,
      kvPagesCached: null,
      prefixCacheHitPct,
      mtpDraftedTotal: null,
      mtpAcceptedTotal: null,
      mtpAcceptPct: null,
      ttftMedianSec: ttftMedianSec !== null ? round2(ttftMedianSec) : null,
      ttftP95Sec: ttftP95Sec !== null ? round2(ttftP95Sec) : null,
      tpotMedianSec: null,
      promptTokensTotal,
      cachedTokensTotal,
      outputTokensTotal,
      activeRequests: running,
      deviceMemBytes,
      deviceMemPeakBytes: null,
      uptimeSec,
      containerName,
      extra: {
        metricsEnabled: !metricsDisabled && (prom !== null || metricsJson !== null),
        loadedCount: orderedResidentModels.length,
        availableCount: allNames.length,
        hotCacheBytes,
        activeSessions: Array.from(liveReqsByModel.entries()).map(
          ([model, count]) => ({
            model,
            requests: count,
            generatedTokens: liveGenByModel.get(model) ?? 0,
          }),
        ),
      },
    };
  }

  private parseOmlx(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    health: Record<string, unknown> | null,
    statusJson: Record<string, unknown> | null,
    modelsStatusJson: Record<string, unknown> | null,
    modelsJson: Record<string, unknown> | null,
    containerName: string | null,
    now: number,
  ): EngineSnapshot {
    const oai = this.extractOpenAiModelDetails(modelsJson);
    const oaiById = new Map<string, Record<string, unknown>>();
    if (Array.isArray(modelsJson?.data)) {
      for (const item of modelsJson!.data as Record<string, unknown>[]) {
        if (typeof item?.id === "string") oaiById.set(item.id, item);
      }
    }

    const statusModels = Array.isArray(modelsStatusJson?.models)
      ? (modelsStatusJson!.models as Record<string, unknown>[])
      : [];
    const statusById = new Map<string, Record<string, unknown>>();
    const loadedFromStatus: Array<{ id: string; lastAccess: number; size: number }> = [];
    for (const m of statusModels) {
      if (typeof m?.id !== "string") continue;
      statusById.set(m.id, m);
      if (m.loaded === true) {
        loadedFromStatus.push({
          id: m.id,
          lastAccess: typeof m.last_access === "number" ? m.last_access : 0,
          size:
            typeof m.actual_size === "number"
              ? m.actual_size
              : typeof m.estimated_size === "number"
                ? m.estimated_size
                : 0,
        });
      }
    }

    const loadedModelsRaw = Array.isArray(statusJson?.loaded_models)
      ? (statusJson!.loaded_models as unknown[]).map(String)
      : [];
    const defaultModel =
      typeof statusJson?.default_model === "string"
        ? statusJson.default_model
        : typeof health?.default_model === "string"
          ? health.default_model
          : null;

    const activeReq =
      typeof statusJson?.active_requests === "number"
        ? statusJson.active_requests
        : null;
    const waitingReq =
      typeof statusJson?.waiting_requests === "number"
        ? statusJson.waiting_requests
        : null;

    const promptTokensTotal =
      typeof statusJson?.total_prompt_tokens === "number"
        ? statusJson.total_prompt_tokens
        : null;
    const outputTokensTotal =
      typeof statusJson?.total_completion_tokens === "number"
        ? statusJson.total_completion_tokens
        : null;
    const cachedTokensTotal =
      typeof statusJson?.total_cached_tokens === "number"
        ? statusJson.total_cached_tokens
        : null;

    const rates = this.computeRates(
      engineId,
      now,
      outputTokensTotal,
      promptTokensTotal,
      cachedTokensTotal,
      null,
      null,
      null,
      true,
    );

    const avgGenTps =
      typeof statusJson?.avg_generation_tps === "number" &&
      Number.isFinite(statusJson.avg_generation_tps) &&
      statusJson.avg_generation_tps > 0 &&
      statusJson.avg_generation_tps <= MAX_PLAUSIBLE_DECODE_TPS
        ? round1(statusJson.avg_generation_tps)
        : null;
    const avgPrefillTps =
      typeof statusJson?.avg_prefill_tps === "number" &&
      Number.isFinite(statusJson.avg_prefill_tps) &&
      statusJson.avg_prefill_tps > 0 &&
      statusJson.avg_prefill_tps <= MAX_PLAUSIBLE_PREFILL_TPS
        ? round1(statusJson.avg_prefill_tps)
        : null;

    // oMLX updates cumulative token counters in completion bursts rather than streaming per-token;
    // prefer oMLX's measured avg_generation_tps while active and clamp completion-burst delta spikes.
    const decodeTps =
      activeReq !== null && activeReq > 0
        ? (avgGenTps ?? rates.decodeDeltaTps)
        : rates.decodeDeltaTps !== null && rates.decodeDeltaTps > 0
          ? avgGenTps !== null && rates.decodeDeltaTps > avgGenTps * 2
            ? avgGenTps
            : rates.decodeDeltaTps
          : (rates.decodeDeltaTps ?? 0);

    const prefillTps =
      rates.prefillDeltaTps !== null && rates.prefillDeltaTps > 0
        ? avgPrefillTps !== null && rates.prefillDeltaTps > avgPrefillTps * 2
          ? avgPrefillTps
          : rates.prefillDeltaTps
        : rates.prefillDeltaTps;

    // Sort resident models by most-recent `last_access` from /v1/models/status
    loadedFromStatus.sort(
      (a, b) => b.lastAccess - a.lastAccess || b.size - a.size,
    );
    const residentModels =
      loadedFromStatus.length > 0
        ? loadedFromStatus.map((x) => x.id)
        : loadedModelsRaw;

    // Track per-model `last_access` changes across polls to detect the active model(s)
    const actMap = this.getEngineModelActivity(engineId);
    const newlyAccessed: string[] = [];
    for (const entry of loadedFromStatus) {
      const prev = actMap.get(entry.id);
      const advanced =
        prev !== undefined &&
        prev.lastAccessSec !== null &&
        entry.lastAccess > prev.lastAccessSec;
      actMap.set(entry.id, {
        lastActiveAt: advanced ? now : (prev?.lastActiveAt ?? 0),
        lastObservedAt: now,
        lastGenTokens: prev?.lastGenTokens ?? null,
        lastPromptTokens: prev?.lastPromptTokens ?? null,
        lastAccessSec: entry.lastAccess > 0 ? entry.lastAccess : (prev?.lastAccessSec ?? null),
        liveTps: advanced ? (decodeTps ?? 0) : 0,
        runningReqs: advanced ? (activeReq ?? 1) : 0,
      });
      if (advanced) newlyAccessed.push(entry.id);
    }

    const isEngineActive =
      (activeReq !== null && activeReq > 0) ||
      (waitingReq !== null && waitingReq > 0) ||
      (rates.decodeDeltaTps !== null && rates.decodeDeltaTps > 0.1) ||
      (rates.prefillDeltaTps !== null && rates.prefillDeltaTps > 1);

    let activeModels: string[] = [];
    let currentlyActiveModels: string[] = [];
    if (isEngineActive) {
      if (newlyAccessed.length > 0) {
        currentlyActiveModels = newlyAccessed;
        activeModels = newlyAccessed;
      } else if (residentModels.length > 0) {
        // Most recently accessed loaded model is the active one
        currentlyActiveModels = [residentModels[0]];
        activeModels = [residentModels[0]];
        const prev = actMap.get(residentModels[0]);
        actMap.set(residentModels[0], {
          lastActiveAt: now,
          lastObservedAt: now,
          lastGenTokens: prev?.lastGenTokens ?? null,
          lastPromptTokens: prev?.lastPromptTokens ?? null,
          lastAccessSec: prev?.lastAccessSec ?? null,
          liveTps: decodeTps ?? 0,
          runningReqs: activeReq ?? 1,
        });
      } else if (defaultModel) {
        currentlyActiveModels = [defaultModel];
        activeModels = [defaultModel];
      }
    } else {
      // Keep recently active model across brief inter-request gaps (20s) in `activeModels`,
      // while `currentlyActiveModels` remains empty (P2-11).
      const recent = residentModels.filter((m) => {
        const rec = actMap.get(m);
        return rec && rec.lastActiveAt > 0 && now - rec.lastActiveAt <= RECENT_ACTIVE_WINDOW_MS;
      });
      activeModels = recent;
    }

    const primaryModel =
      activeModels[0] ?? residentModels[0] ?? defaultModel ?? oai.primaryModel;
    const models =
      residentModels.length > 0
        ? residentModels
        : oai.models.length > 0
          ? oai.models
          : primaryModel
            ? [primaryModel]
            : [];

    // oMLX server_metrics.py emits `cache_efficiency` as 0..100 percentage (`cached / prompt * 100`).
    // When prefix caching is disabled in oMLX settings (e.g. `cache.enabled = false`),
    // `total_cached_tokens` stays 0 and `cache_efficiency` is 0.0 — report `null` instead
    // of a misleading "Cache 0%" pill.
    let prefixCacheHitPct: number | null = null;
    if (
      promptTokensTotal !== null &&
      promptTokensTotal > 0 &&
      cachedTokensTotal !== null &&
      cachedTokensTotal > 0
    ) {
      prefixCacheHitPct = round1(
        Math.min(100, (cachedTokensTotal / promptTokensTotal) * 100),
      );
    } else if (
      typeof statusJson?.cache_efficiency === "number" &&
      Number.isFinite(statusJson.cache_efficiency) &&
      statusJson.cache_efficiency > 0
    ) {
      prefixCacheHitPct = round1(Math.min(100, statusJson.cache_efficiency));
    }

    const enginePool =
      (health?.engine_pool as Record<string, unknown> | undefined) ?? {};
    const deviceMemBytes =
      typeof statusJson?.model_memory_used === "number"
        ? statusJson.model_memory_used
        : typeof enginePool.current_model_memory === "number"
          ? enginePool.current_model_memory
          : null;

    const primaryStatus = primaryModel ? statusById.get(primaryModel) : null;
    const primaryOai = primaryModel ? oaiById.get(primaryModel) : oai.firstObj;
    const rawOmlxCtx =
      primaryStatus?.model_context_length ??
      primaryStatus?.max_context_window ??
      primaryOai?.max_model_len ??
      oai.contextLength;
    const contextLength =
      typeof rawOmlxCtx === "number" && Number.isFinite(rawOmlxCtx)
        ? rawOmlxCtx
        : oai.contextLength;

    const isVlm =
      primaryStatus?.model_type === "vlm" || primaryOai?.model_type === "vlm";
    const modalities = oai.modalities.slice();
    if (isVlm && !modalities.includes("vision")) modalities.push("vision");
    if (modalities.length === 0) modalities.push("text");

    const version =
      typeof statusJson?.version === "string" ? statusJson.version : null;
    const uptimeSec =
      typeof statusJson?.uptime_seconds === "number"
        ? Math.floor(statusJson.uptime_seconds)
        : null;

    return {
      id: engineId,
      nodeId,
      port,
      via,
      backend: "omlx",
      version,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status: "online",
      model: primaryModel,
      models,
      activeModels,
      currentlyActiveModels,
      residentModels,
      promptIncludesCached: true,
      contextLength,
      modalities,
      vision: isVlm ? true : null,
      drafter: primaryModel?.toLowerCase().includes("mtp") ? true : null,
      parallelSlots: null,
      slots: {
        total: null,
        running: activeReq,
        waiting: waitingReq,
        prefilling: null,
        decoding: activeReq,
        idle: null,
      },
      decodeTps,
      prefillTps,
      cachedPrefillTps: rates.cachedPrefillDeltaTps,
      kvCachePct: null,
      kvCacheUsedBytes: null,
      kvCacheTotalBytes: null,
      kvPagesTotal: null,
      kvPagesFree: null,
      kvPagesCached: null,
      prefixCacheHitPct,
      mtpDraftedTotal: null,
      mtpAcceptedTotal: null,
      mtpAcceptPct: null,
      ttftMedianSec: null,
      ttftP95Sec: null,
      tpotMedianSec: null,
      promptTokensTotal,
      cachedTokensTotal,
      outputTokensTotal,
      activeRequests: activeReq,
      deviceMemBytes,
      deviceMemPeakBytes: null,
      uptimeSec,
      containerName,
      extra: {
        avgGenerationTps: avgGenTps,
        avgPrefillTps: avgPrefillTps,
        modelMemoryMax: statusJson?.model_memory_max ?? null,
        modelsDiscovered: statusJson?.models_discovered ?? null,
        anePrefill: statusJson?.ane_prefill ?? null,
        prefixCacheInactive:
          promptTokensTotal !== null &&
          promptTokensTotal > 0 &&
          (cachedTokensTotal === 0 || cachedTokensTotal === null),
      },
    };
  }

  private parseComfyUi(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    statsJson: Record<string, unknown>,
    queueJson: Record<string, unknown> | null,
    containerName: string | null,
  ): EngineSnapshot {
    const sys = (statsJson.system as Record<string, unknown> | undefined) ?? {};
    const running = Array.isArray(queueJson?.queue_running)
      ? queueJson!.queue_running.length
      : 0;
    const waiting = Array.isArray(queueJson?.queue_pending)
      ? queueJson!.queue_pending.length
      : 0;

    return {
      id: engineId,
      nodeId,
      port,
      via,
      backend: "comfyui",
      version:
        typeof sys.comfyui_version === "string" ? sys.comfyui_version : null,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status: "online",
      model: "ComfyUI Pipeline",
      models: ["ComfyUI Pipeline"],
      activeModels: running > 0 ? ["ComfyUI Pipeline"] : [],
      currentlyActiveModels: running > 0 ? ["ComfyUI Pipeline"] : [],
      residentModels: ["ComfyUI Pipeline"],
      contextLength: null,
      modalities: ["image", "video"],
      vision: true,
      drafter: null,
      parallelSlots: null,
      slots: {
        total: null,
        running,
        waiting,
        prefilling: null,
        decoding: running,
        idle: null,
      },
      decodeTps: null,
      prefillTps: null,
      cachedPrefillTps: null,
      kvCachePct: null,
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
      promptTokensTotal: null,
      cachedTokensTotal: null,
      outputTokensTotal: null,
      activeRequests: running,
      deviceMemBytes: null,
      deviceMemPeakBytes: null,
      uptimeSec: null,
      containerName,
      extra: {
        pytorchVersion: sys.pytorch_version ?? null,
      },
    };
  }

  private parseVllm(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    modelsJson: Record<string, unknown> | null,
    prom: PromRegistry,
    containerName: string | null,
    now: number,
    backend: "vllm" | "kaillm",
  ): EngineSnapshot {
    const oai = this.extractOpenAiModelDetails(modelsJson);
    const running = prom.getValue("vllm:num_requests_running", undefined, "sum");
    const waiting = prom.getValue("vllm:num_requests_waiting", undefined, "sum");
    const kvRatio = prom.getFirstOf(
      ["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"],
      undefined,
      "first",
    );
    const outputTokensTotal = prom.getValue(
      "vllm:generation_tokens_total",
      undefined,
      "sum",
    );
    const promptTokensTotal = prom.getValue(
      "vllm:prompt_tokens_total",
      undefined,
      "sum",
    );
    const prefixHits = prom.getValue(
      "vllm:prefix_cache_hits_total",
      undefined,
      "sum",
    );
    const prefixQueries = prom.getValue(
      "vllm:prefix_cache_queries_total",
      undefined,
      "sum",
    );
    // Prefix lookups measure cache effectiveness. Use actual reused prompt
    // tokens for accounting; only use legacy prefix_cache_hits_total for plain
    // vLLM if prompt_tokens_cached_total has never been observed for this endpoint.
    const endpointKey = `${nodeId}:${port}`;
    const promptCached = prom.getValue(
      "vllm:prompt_tokens_cached_total",
      undefined,
      "sum",
    );
    const prevCachedSource = this.vllmCachedSources.get(endpointKey);
    let cachedTokensTotal: number | null = null;
    let cachedMetricSource: VllmCachedMetricSource | undefined;
    let resolvedCachedPromMetric: string | null = null;
    if (promptCached !== null) {
      cachedTokensTotal = promptCached;
      cachedMetricSource = "prompt_tokens_cached_total";
      resolvedCachedPromMetric = "vllm:prompt_tokens_cached_total";
      this.vllmCachedSources.set(endpointKey, {
        source: "prompt_tokens_cached_total",
        hasSeenAuthoritative: true,
        lastObservedAt: now,
      });
    } else {
      // Check for a single deterministic custom `*_prompt_tokens_cached_total`
      // counter (e.g. `nemochonk_prompt_tokens_cached_total`). Standard
      // `vllm:prompt_tokens_cached_total` always takes strict precedence, and
      // once an authoritative counter has been seen on this endpoint we do not
      // silently fall back to a different metric on transient dropout.
      const customCachedCandidates = prom
        .getMatchingNames(CUSTOM_VLLM_CACHED_METRIC_RE)
        .filter(
          (name) =>
            name !== "vllm:prompt_tokens_cached_total" &&
            prom.getValue(name, undefined, "sum") !== null,
        );
      const customCachedName =
        customCachedCandidates.length === 1 ? customCachedCandidates[0] : null;
      const customCachedVal =
        customCachedName !== null
          ? prom.getValue(customCachedName, undefined, "sum")
          : null;

      if (
        customCachedName !== null &&
        customCachedVal !== null &&
        (!prevCachedSource?.hasSeenAuthoritative ||
          prevCachedSource.source === customCachedName)
      ) {
        cachedTokensTotal = customCachedVal;
        cachedMetricSource = customCachedName;
        resolvedCachedPromMetric = customCachedName;
        this.vllmCachedSources.set(endpointKey, {
          source: customCachedName,
          hasSeenAuthoritative: true,
          lastObservedAt: now,
        });
      } else if (
        backend === "vllm" &&
        prefixHits !== null &&
        !prevCachedSource?.hasSeenAuthoritative
      ) {
        cachedTokensTotal = prefixHits;
        cachedMetricSource = "prefix_cache_hits_total";
        resolvedCachedPromMetric = "vllm:prefix_cache_hits_total";
        this.vllmCachedSources.set(endpointKey, {
          source: "prefix_cache_hits_total",
          hasSeenAuthoritative: false,
          lastObservedAt: now,
        });
      }
    }
    const mtpDraftedTotal = prom.getValue(
      "vllm:spec_decode_num_draft_tokens_total", undefined, "sum",
    );
    const mtpAcceptedTotal = prom.getValue(
      "vllm:spec_decode_num_accepted_tokens_total", undefined, "sum",
    );
    const rates = this.computeRates(
      engineId,
      now,
      outputTokensTotal,
      promptTokensTotal,
      cachedTokensTotal,
      mtpDraftedTotal,
      mtpAcceptedTotal,
      cachedMetricSource ?? null,
    );

    const perModel = this.extractPromPerModelActivity(
      engineId,
      prom,
      {
        running: ["vllm:num_requests_running"],
        waiting: ["vllm:num_requests_waiting"],
        genTokens: ["vllm:generation_tokens_total"],
        promptTokens: ["vllm:prompt_tokens_total"],
        ...(resolvedCachedPromMetric
          ? { cachedTokens: [resolvedCachedPromMetric] }
          : {}),
      },
      oai.models,
      now,
    );
    const vllmPrimary =
      perModel.activeModels[0] ?? perModel.mostRecentModel ?? oai.primaryModel;
    const vllmSingleLive =
      vllmPrimary &&
      ((running ?? 0) > 0 ||
        (waiting ?? 0) > 0 ||
        (rates.decodeDeltaTps ?? 0) > 0.1 ||
        (rates.prefillDeltaTps ?? 0) > 1)
        ? [vllmPrimary]
        : [];
    const vllmCurrentlyActive =
      perModel.currentlyActiveModels.length > 0
        ? perModel.currentlyActiveModels
        : vllmSingleLive;
    const vllmActive =
      perModel.activeModels.length > 0
        ? perModel.activeModels
        : vllmSingleLive;

    return {
      id: engineId,
      nodeId,
      port,
      via,
      backend,
      version: null,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status: "online",
      model: vllmPrimary,
      models: oai.models,
      activeModels: vllmActive,
      currentlyActiveModels: vllmCurrentlyActive,
      residentModels: oai.models,
      promptIncludesCached: true,
      contextLength: oai.contextLength,
      modalities: oai.modalities.length > 0 ? oai.modalities : ["text"],
      vision: null,
      drafter: mtpDraftedTotal !== null ? true : null,
      parallelSlots: null,
      slots: {
        total: null,
        running,
        waiting,
        prefilling: null,
        decoding: backend === "kaillm" ? null : running,
        idle: null,
      },
      decodeTps: rates.decodeDeltaTps,
      prefillTps: rates.prefillDeltaTps,
      cachedPrefillTps: rates.cachedPrefillDeltaTps,
      kvCachePct: kvRatio !== null
        ? round1(Math.max(0, Math.min(100, kvRatio <= 1 ? kvRatio * 100 : kvRatio)))
        : null,
      kvCacheUsedBytes: null,
      kvCacheTotalBytes: null,
      kvPagesTotal: null,
      kvPagesFree: null,
      kvPagesCached: null,
      prefixCacheHitPct:
        prefixHits !== null && prefixQueries !== null && prefixQueries > 0
          ? round1(Math.min(100, (prefixHits / prefixQueries) * 100))
          : cachedMetricSource &&
              cachedMetricSource !== "prefix_cache_hits_total" &&
              promptTokensTotal !== null &&
              promptTokensTotal > 0 &&
              cachedTokensTotal !== null &&
              cachedTokensTotal > 0
            ? round1(Math.min(100, (cachedTokensTotal / promptTokensTotal) * 100))
            : null,
      mtpDraftedTotal,
      mtpAcceptedTotal,
      mtpAcceptPct: rates.mtpRecentAcceptPct ??
        (mtpDraftedTotal !== null && mtpDraftedTotal > 0 && mtpAcceptedTotal !== null
          ? round1(Math.min(100, (mtpAcceptedTotal / mtpDraftedTotal) * 100))
          : null),
      ttftMedianSec: prom.getHistogramQuantile(
        "vllm:time_to_first_token_seconds",
        0.5,
      ),
      ttftP95Sec: prom.getHistogramQuantile(
        "vllm:time_to_first_token_seconds",
        0.95,
      ),
      tpotMedianSec:
        prom.getHistogramQuantile("vllm:inter_token_latency_seconds", 0.5) ??
        prom.getHistogramQuantile("vllm:time_per_output_token_seconds", 0.5),
      promptTokensTotal,
      cachedTokensTotal,
      outputTokensTotal,
      activeRequests: running,
      deviceMemBytes: null,
      deviceMemPeakBytes: null,
      uptimeSec: null,
      containerName,
      ...(cachedMetricSource ? { extra: { cachedMetricSource } } : {}),
    };
  }

  private parseSglang(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    modelsJson: Record<string, unknown> | null,
    prom: PromRegistry,
    containerName: string | null,
    now: number,
  ): EngineSnapshot {
    const oai = this.extractOpenAiModelDetails(modelsJson);
    const running = prom.getValue("sglang:num_running_reqs", undefined, "sum");
    const waiting = prom.getValue("sglang:num_queue_reqs", undefined, "sum");
    const tokenUsage = prom.getValue("sglang:token_usage");
    const genThroughput = prom.getValue("sglang:gen_throughput");
    const outputTokensTotal = prom.getValue(
      "sglang:generation_tokens_total",
      undefined,
      "sum",
    );
    const promptTokensTotal = prom.getValue(
      "sglang:prompt_tokens_total",
      undefined,
      "sum",
    );
    const cachedTokensTotal = prom.getValue(
      "sglang:cached_tokens_total",
      undefined,
      "sum",
    );
    const rates = this.computeRates(
      engineId,
      now,
      outputTokensTotal,
      promptTokensTotal,
      cachedTokensTotal,
      null,
      null,
    );

    const perModel = this.extractPromPerModelActivity(
      engineId,
      prom,
      {
        running: ["sglang:num_running_reqs"],
        waiting: ["sglang:num_queue_reqs"],
        genTokens: ["sglang:generation_tokens_total"],
        promptTokens: ["sglang:prompt_tokens_total"],
      },
      oai.models,
      now,
    );
    const sglPrimary =
      perModel.activeModels[0] ?? perModel.mostRecentModel ?? oai.primaryModel;
    const sglDecode =
      genThroughput !== null ? round1(genThroughput) : rates.decodeDeltaTps;
    const sglSingleLive =
      sglPrimary &&
      ((running ?? 0) > 0 ||
        (waiting ?? 0) > 0 ||
        (sglDecode ?? 0) > 0.1 ||
        (rates.prefillDeltaTps ?? 0) > 1)
        ? [sglPrimary]
        : [];
    const sglCurrentlyActive =
      perModel.currentlyActiveModels.length > 0
        ? perModel.currentlyActiveModels
        : sglSingleLive;
    const sglActive =
      perModel.activeModels.length > 0
        ? perModel.activeModels
        : sglSingleLive;

    return {
      id: engineId,
      nodeId,
      port,
      via,
      backend: "sglang",
      version: null,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status: "online",
      model: sglPrimary,
      models: oai.models,
      activeModels: sglActive,
      currentlyActiveModels: sglCurrentlyActive,
      residentModels: oai.models,
      promptIncludesCached: true,
      contextLength: oai.contextLength,
      modalities: oai.modalities.length > 0 ? oai.modalities : ["text"],
      vision: null,
      drafter: null,
      parallelSlots: null,
      slots: {
        total: null,
        running,
        waiting,
        prefilling: null,
        decoding: running,
        idle: null,
      },
      decodeTps:
        genThroughput !== null ? round1(genThroughput) : rates.decodeDeltaTps,
      prefillTps: rates.prefillDeltaTps,
      cachedPrefillTps: rates.cachedPrefillDeltaTps,
      kvCachePct:
        tokenUsage !== null
          ? round1(tokenUsage <= 1 ? tokenUsage * 100 : tokenUsage)
          : null,
      kvCacheUsedBytes: null,
      kvCacheTotalBytes: null,
      kvPagesTotal: null,
      kvPagesFree: null,
      kvPagesCached: null,
      prefixCacheHitPct: null,
      mtpDraftedTotal: null,
      mtpAcceptedTotal: null,
      mtpAcceptPct: null,
      ttftMedianSec: prom.getHistogramQuantile(
        "sglang:time_to_first_token_seconds",
        0.5,
      ),
      ttftP95Sec: prom.getHistogramQuantile(
        "sglang:time_to_first_token_seconds",
        0.95,
      ),
      tpotMedianSec: prom.getHistogramQuantile(
        "sglang:inter_token_latency_seconds",
        0.5,
      ),
      promptTokensTotal,
      cachedTokensTotal,
      outputTokensTotal,
      activeRequests: running,
      deviceMemBytes: null,
      deviceMemPeakBytes: null,
      uptimeSec: null,
      containerName,
    };
  }

  private parseLlamaCpp(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    modelsJson: Record<string, unknown> | null,
    prom: PromRegistry | null,
    slotsJson: unknown[] | null,
    containerName: string | null,
    now: number,
    slotStateStore?: Map<string, LlamaSlotEndpointState>,
  ): EngineSnapshot {
    const oai = this.extractOpenAiModelDetails(modelsJson);
    const waiting = prom?.getValue("llamacpp:requests_deferred") ?? null;
    const promOutputTokensTotal =
      prom?.getValue("llamacpp:tokens_predicted_total") ?? null;
    const promPromptTokensTotal =
      prom?.getValue("llamacpp:prompt_tokens_total") ?? null;
    const predSec = prom?.getValue("llamacpp:predicted_tokens_seconds") ?? null;
    const promptSec = prom?.getValue("llamacpp:prompt_tokens_seconds") ?? null;
    const rawPromKvRatio =
      prom?.getValue("llamacpp:kv_cache_usage_ratio") ?? null;
    const promKvCachePct =
      rawPromKvRatio !== null && rawPromKvRatio >= 0
        ? round1(
            Math.max(
              0,
              Math.min(
                100,
                rawPromKvRatio <= 1 ? rawPromKvRatio * 100 : rawPromKvRatio,
              ),
            ),
          )
        : null;

    const hasPromMetrics =
      promOutputTokensTotal !== null ||
      promPromptTokensTotal !== null ||
      predSec !== null ||
      promptSec !== null;

    interface ParsedLlamaSlot {
      slotId: number;
      nCtx: number | null;
      speculative: boolean;
      isProcessing: boolean;
      taskId: number | null;
      observedContextTokens: number | null;
      promptTokens: number;
      promptProcessed: number;
      promptCached: number;
      decoded: number;
    }

    const parsedSlots: ParsedLlamaSlot[] | null = slotsJson
      ? slotsJson
          .map((raw, idx): ParsedLlamaSlot | null => {
            if (!isPlainObject(raw)) return null;
            const slotId = finiteNonNegInt(raw.id) ?? idx;
            const rawNCtx = finiteNumber(raw.n_ctx);
            const nCtx =
              rawNCtx !== null && rawNCtx > 0 ? Math.round(rawNCtx) : null;
            const speculative = raw.speculative === true;
            const isProcessing = Boolean(raw.is_processing);
            const rawTaskId = finiteNumber(raw.id_task);
            const taskId = rawTaskId !== null ? Math.trunc(rawTaskId) : null;

            const rawPromptTokens = finiteNumber(raw.n_prompt_tokens);
            const promptTokens =
              rawPromptTokens !== null && rawPromptTokens >= 0
                ? Math.round(rawPromptTokens)
                : 0;
            const rawPromptProcessed = finiteNumber(
              raw.n_prompt_tokens_processed,
            );
            const promptProcessed =
              rawPromptProcessed !== null && rawPromptProcessed >= 0
                ? Math.round(rawPromptProcessed)
                : 0;
            const rawPromptCached = finiteNumber(raw.n_prompt_tokens_cache);
            const promptCached =
              rawPromptCached !== null && rawPromptCached >= 0
                ? Math.round(rawPromptCached)
                : 0;
            let fullPrompt: number | null = null;
            if (rawPromptTokens !== null && rawPromptTokens > 0) {
              fullPrompt = Math.round(rawPromptTokens);
            } else if (
              rawPromptProcessed !== null &&
              rawPromptProcessed >= 0 &&
              rawPromptCached !== null &&
              rawPromptCached >= 0 &&
              rawPromptProcessed + rawPromptCached > 0
            ) {
              fullPrompt = Math.round(rawPromptProcessed + rawPromptCached);
            }

            let decoded = 0;
            if (
              Array.isArray(raw.next_token) &&
              raw.next_token.length > 0 &&
              isPlainObject(raw.next_token[0])
            ) {
              const d = finiteNumber(raw.next_token[0].n_decoded);
              if (d !== null && d >= 0) decoded = Math.round(d);
            } else if (isPlainObject(raw.next_token)) {
              const d = finiteNumber(
                (raw.next_token as Record<string, unknown>).n_decoded,
              );
              if (d !== null && d >= 0) decoded = Math.round(d);
            } else {
              const d = finiteNumber(raw.n_decoded);
              if (d !== null && d >= 0) decoded = Math.round(d);
            }

            return {
              slotId,
              nCtx,
              speculative,
              isProcessing,
              taskId,
              observedContextTokens:
                fullPrompt !== null ? fullPrompt + decoded : null,
              promptTokens,
              promptProcessed,
              promptCached,
              decoded,
            };
          })
          .filter((s): s is ParsedLlamaSlot => s !== null)
      : null;

    const total = parsedSlots !== null ? parsedSlots.length : null;
    const running =
      parsedSlots !== null
        ? parsedSlots.filter((s) => s.isProcessing).length
        : prom?.getValue("llamacpp:requests_processing") ?? null;

    // Always enrich missing hardware/slot fields from `/slots` when present
    let contextLength = oai.contextLength;
    let observedContextTokens: number | null = null;
    let kvCachePct: number | null = promKvCachePct;
    let prefilling: number | null = null;
    let decoding: number | null = running;
    let drafter: boolean | null = null;
    const extra: Record<string, unknown> = {};

    if (parsedSlots !== null) {
      let maxCtx: number | null = null;
      let sumCtx = 0;
      let sumKvTokens = 0;
      let activeObservedCtxSum = 0;
      let activeObservedCtxCount = 0;
      let activeObservedCtxMissing = false;
      let prefillCount = 0;
      let decodeCount = 0;
      let anySpeculative = false;

      for (const s of parsedSlots) {
        if (s.nCtx !== null) {
          if (maxCtx === null || s.nCtx > maxCtx) maxCtx = s.nCtx;
          sumCtx += s.nCtx;
        }
        const slotKv = Math.max(
          s.promptTokens,
          s.promptProcessed + s.promptCached + s.decoded,
        );
        if (slotKv > 0) {
          sumKvTokens += slotKv;
        }
        if (s.isProcessing) {
          if (
            s.observedContextTokens !== null &&
            s.observedContextTokens > 0
          ) {
            activeObservedCtxSum += s.observedContextTokens;
            activeObservedCtxCount += 1;
          } else {
            activeObservedCtxMissing = true;
          }
          if (s.decoded === 0) {
            prefillCount++;
          } else {
            decodeCount++;
          }
        }
        if (s.speculative) {
          anySpeculative = true;
        }
      }

      if (!activeObservedCtxMissing && activeObservedCtxCount > 0) {
        observedContextTokens = Math.round(
          activeObservedCtxSum / activeObservedCtxCount,
        );
      }

      if (contextLength === null && maxCtx !== null) {
        contextLength = maxCtx;
      }
      if (kvCachePct === null && sumCtx > 0) {
        kvCachePct = round1(
          Math.max(0, Math.min(100, (sumKvTokens / sumCtx) * 100)),
        );
      }
      prefilling = prefillCount;
      decoding = decodeCount;
      if (anySpeculative && drafter === null) {
        drafter = true;
        extra.speculative = true;
      }
    }

    const store = slotStateStore ?? this.llamaSlotState;
    const slotKey = `${nodeId}:${port}`;

    let outputTokensTotal: number | null = null;
    let promptTokensTotal: number | null = null;
    let cachedTokensTotal: number | null = null;
    let tokenCounterSource: string | undefined;
    let tokenCounterEpochId: string | undefined;
    let decodeTps: number | null = null;
    let prefillTps: number | null = null;
    let liveDecodeDeltaTps: number | null = null;
    let livePrefillDeltaTps: number | null = null;

    if (hasPromMetrics) {
      // Prometheus `/metrics` remains authoritative whenever `--metrics` is enabled.
      store.delete(slotKey);
      tokenCounterSource = "prometheus";
      outputTokensTotal = promOutputTokensTotal;
      promptTokensTotal = promPromptTokensTotal;
      const rates = this.computeRates(
        engineId,
        now,
        outputTokensTotal,
        promptTokensTotal,
        null,
        null,
        null,
      );
      liveDecodeDeltaTps = rates.decodeDeltaTps;
      livePrefillDeltaTps = rates.prefillDeltaTps;
      decodeTps =
        rates.decodeDeltaTps !== null
          ? rates.decodeDeltaTps
          : predSec !== null
            ? round1(predSec)
            : null;
      prefillTps =
        rates.prefillDeltaTps !== null
          ? rates.prefillDeltaTps
          : promptSec !== null
            ? round1(promptSec)
            : null;
    } else if (parsedSlots !== null) {
      // Fallback when `llama-server` runs without `--metrics`: derive live TPS
      // and monotonic cumulative token totals from `/slots` task progress deltas.
      const prevState = store.get(slotKey);
      const hasPrevPoll = prevState !== undefined;
      const epochId = prevState?.epochId || crypto.randomUUID();
      const dtSec =
        prevState && now > prevState.lastTs
          ? (now - prevState.lastTs) / 1000
          : null;
      const validDt = dtSec !== null && dtSec >= 0.5 && dtSec <= 30;

      let totalDOut = 0;
      let totalDPrefill = 0;
      let totalDCached = 0;
      const nextSlots = new Map<number, LlamaSlotProgress>();

      for (const s of parsedSlots) {
        if (!s.isProcessing) continue;

        nextSlots.set(s.slotId, {
          taskId: s.taskId,
          decoded: s.decoded,
          promptProcessed: s.promptProcessed,
          promptCached: s.promptCached,
        });

        if (!hasPrevPoll || dtSec === null || dtSec <= 0) {
          // Very first poll (or non-advancing timestamp): seed baselines only (zero spike).
          continue;
        }

        const prevSlot = prevState.slots.get(s.slotId);
        const isSameTask =
          prevSlot !== undefined &&
          (s.taskId !== null && prevSlot.taskId !== null
            ? prevSlot.taskId === s.taskId
            : s.taskId === null &&
              prevSlot.taskId === null &&
              s.decoded >= prevSlot.decoded &&
              s.promptProcessed >= prevSlot.promptProcessed &&
              s.promptCached >= prevSlot.promptCached);

        if (isSameTask && prevSlot) {
          totalDOut += Math.max(0, s.decoded - prevSlot.decoded);
          totalDPrefill += Math.max(
            0,
            s.promptProcessed - prevSlot.promptProcessed,
          );
          totalDCached += Math.max(0, s.promptCached - prevSlot.promptCached);
        } else {
          // Brand-new task started on this slot since previous poll.
          const maxPlausibleNewDecoded =
            MAX_PLAUSIBLE_DECODE_TPS * Math.min(dtSec, 30);
          if (s.decoded > 0 && s.decoded <= maxPlausibleNewDecoded) {
            totalDOut += s.decoded;
          }
          totalDPrefill += Math.max(0, s.promptProcessed);
          totalDCached += Math.max(0, s.promptCached);
        }
      }

      const cumulativeOutput =
        (prevState?.cumulativeOutput ?? 0) + totalDOut;
      const cumulativeUncachedPrompt =
        (prevState?.cumulativeUncachedPrompt ?? 0) + totalDPrefill;
      const cumulativeCachedPrompt =
        (prevState?.cumulativeCachedPrompt ?? 0) + totalDCached;

      store.set(slotKey, {
        lastTs: prevState ? Math.max(prevState.lastTs, now) : now,
        epochId,
        slots: nextSlots,
        cumulativeOutput,
        cumulativeUncachedPrompt,
        cumulativeCachedPrompt,
      });
      if (store.size > MAX_COUNTER_ENTRIES) {
        pruneBoundedMap(store, MAX_COUNTER_ENTRIES, (st) => st.lastTs);
      }

      if (running === 0) {
        decodeTps = 0;
        prefillTps = 0;
      } else if (validDt && dtSec !== null) {
        const rawDecode = round1(totalDOut / dtSec);
        decodeTps = rawDecode <= MAX_PLAUSIBLE_DECODE_TPS ? rawDecode : null;
        const rawPrefill = round1(totalDPrefill / dtSec);
        prefillTps =
          rawPrefill <= MAX_PLAUSIBLE_PREFILL_TPS ? rawPrefill : null;
      } else {
        decodeTps = null;
        prefillTps = null;
      }

      liveDecodeDeltaTps = decodeTps;
      livePrefillDeltaTps = prefillTps;
      outputTokensTotal = cumulativeOutput > 0 ? cumulativeOutput : null;
      cachedTokensTotal =
        cumulativeCachedPrompt > 0 ? cumulativeCachedPrompt : null;
      const totalPromptCum = cumulativeUncachedPrompt + cumulativeCachedPrompt;
      promptTokensTotal = totalPromptCum > 0 ? totalPromptCum : null;
      tokenCounterSource = "slots";
      tokenCounterEpochId = epochId;
      extra.telemetrySource = "slots-fallback";
    }

    const llamaActiveModels =
      oai.primaryModel &&
      ((running ?? 0) > 0 ||
        (waiting ?? 0) > 0 ||
        (liveDecodeDeltaTps ?? 0) > 0.1 ||
        (livePrefillDeltaTps ?? 0) > 1)
        ? [oai.primaryModel]
        : [];

    return {
      id: engineId,
      nodeId,
      port,
      via,
      backend: "llama.cpp",
      version: null,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status: "online",
      model: oai.primaryModel,
      models: oai.models,
      activeModels: llamaActiveModels,
      currentlyActiveModels: llamaActiveModels,
      residentModels: oai.models,
      promptIncludesCached: true,
      contextLength,
      observedContextTokens,
      modalities: oai.modalities.length > 0 ? oai.modalities : ["text"],
      vision: null,
      drafter,
      parallelSlots: total,
      slots: {
        total,
        running,
        waiting,
        prefilling,
        decoding,
        idle:
          total !== null && running !== null
            ? Math.max(0, total - running)
            : null,
      },
      decodeTps,
      prefillTps,
      cachedPrefillTps: null,
      kvCachePct,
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
      promptTokensTotal,
      cachedTokensTotal,
      outputTokensTotal,
      ...(tokenCounterSource ? { tokenCounterSource } : {}),
      ...(tokenCounterEpochId ? { tokenCounterEpochId } : {}),
      activeRequests: running,
      deviceMemBytes: null,
      deviceMemPeakBytes: null,
      uptimeSec: null,
      containerName,
      ...(Object.keys(extra).length > 0 ? { extra } : {}),
    };
  }

  private parseOllama(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    apiPs: Record<string, unknown> | null,
    apiTags: Record<string, unknown> | null,
    containerName: string | null,
  ): EngineSnapshot {
    const runningModels = Array.isArray(apiPs?.models)
      ? (apiPs!.models as Record<string, unknown>[])
      : [];
    const availModels = Array.isArray(apiTags?.models)
      ? (apiTags!.models as Record<string, unknown>[])
      : [];

    const loadedNames = runningModels
      .map((m) => String(m.name ?? m.model ?? ""))
      .filter(Boolean);
    const allNames = Array.from(
      new Set([
        ...loadedNames,
        ...availModels
          .map((m) => String(m.name ?? m.model ?? ""))
          .filter(Boolean),
      ]),
    );
    const totalVramBytes = runningModels.reduce(
      (sum, m) =>
        sum + (typeof m.size_vram === "number" ? m.size_vram : 0),
      0,
    );

    return {
      id: engineId,
      nodeId,
      port,
      via,
      backend: "ollama",
      version: null,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status: "online",
      model: loadedNames[0] ?? allNames[0] ?? null,
      models: allNames,
      activeModels: [],
      currentlyActiveModels: [],
      residentModels: loadedNames,
      contextLength: null,
      modalities: ["text"],
      vision: null,
      drafter: null,
      parallelSlots: null,
      slots: {
        total: null,
        running: null,
        waiting: null,
        prefilling: null,
        decoding: null,
        idle: null,
      },
      decodeTps: null,
      prefillTps: null,
      cachedPrefillTps: null,
      kvCachePct: null,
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
      promptTokensTotal: null,
      cachedTokensTotal: null,
      outputTokensTotal: null,
      activeRequests: null,
      deviceMemBytes: totalVramBytes > 0 ? totalVramBytes : null,
      deviceMemPeakBytes: null,
      uptimeSec: null,
      containerName,
      extra: {
        loadedModels: loadedNames,
      },
    };
  }

  private parseAnemllForge(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    health: Record<string, unknown> | null,
    modelsJson: Record<string, unknown> | null,
    containerName: string | null,
  ): EngineSnapshot {
    const oai = this.extractOpenAiModelDetails(modelsJson);
    const finiteNum = (v: unknown): number | null =>
      typeof v === "number" && Number.isFinite(v) ? v : null;

    const model =
      (typeof health?.model === "string" && health.model) ||
      oai.primaryModel ||
      null;
    const models = oai.models.length > 0 ? oai.models : model ? [model] : [];

    const rawStatus = String(health?.status ?? "ok").toLowerCase();
    const status: EngineSnapshot["status"] =
      rawStatus === "loading" || rawStatus === "warming"
        ? "warming"
        : rawStatus === "ok" || rawStatus === "healthy" || rawStatus === "ready"
          ? "online"
          : "degraded";

    let version: string | null = null;
    if (typeof health?.version === "string" && health.version.trim()) {
      version = health.version.trim();
    } else if (
      typeof health?.model_release === "string" &&
      health.model_release.trim()
    ) {
      const m = /(?:^|[-_])v(\d+\.\d+(?:\.\d+)?(?:[-+][0-9a-zA-Z.]+)?)$/i.exec(
        health.model_release.trim(),
      );
      if (m) version = m[1];
    }

    const contextLength =
      finiteNum(health?.context) ??
      finiteNum(health?.ctx) ??
      finiteNum(health?.active_context_entry) ??
      oai.contextLength;

    const position = finiteNum(health?.position);
    const kvCachePct =
      position !== null && contextLength !== null && contextLength > 0
        ? round1(Math.min(100, Math.max(0, (position / contextLength) * 100)))
        : null;

    const prefillLive = isPlainObject(health?.prefill_live)
      ? health!.prefill_live
      : null;
    const decodeLive = isPlainObject(health?.decode_live)
      ? health!.decode_live
      : null;
    const lastPrefill = isPlainObject(health?.prefill) ? health!.prefill : null;
    const lastDecode = isPlainObject(health?.decode) ? health!.decode : null;
    const msPerCycle = isPlainObject(lastDecode?.ms_per_cycle)
      ? lastDecode!.ms_per_cycle
      : null;
    const liveMsPerCycle = isPlainObject(decodeLive?.recent_ms_per_cycle)
      ? decodeLive!.recent_ms_per_cycle
      : null;

    const isPrefillingNow = Boolean(
      prefillLive && prefillLive.active !== false,
    );
    const isDecodingNow = Boolean(decodeLive && decodeLive.active !== false);
    const isBusy =
      Boolean(health?.busy) || isPrefillingNow || isDecodingNow;

    const liveDecodeTpsRaw =
      finiteNum(decodeLive?.tokens_per_second) ??
      finiteNum(liveMsPerCycle?.recent_tps);
    const livePrefillTpsRaw = finiteNum(prefillLive?.tokens_per_second);

    const decodeTps = isDecodingNow
      ? liveDecodeTpsRaw !== null
        ? round1(liveDecodeTpsRaw)
        : 0
      : health
        ? 0
        : null;
    const prefillTps = isPrefillingNow
      ? livePrefillTpsRaw !== null
        ? round1(livePrefillTpsRaw)
        : 0
      : health
        ? 0
        : null;

    const lastDecodeTps = finiteNum(lastDecode?.tokens_per_second);
    const lastPrefillTps = finiteNum(lastPrefill?.tokens_per_second);
    const lastDecodeTokPerCall =
      finiteNum(lastDecode?.tokens_per_call) ??
      finiteNum(msPerCycle?.tok_per_cyc);
    const lastDecodeCycles =
      finiteNum(lastDecode?.cycles) ?? finiteNum(msPerCycle?.cycles);
    const lastDecodeSlruHitPct =
      finiteNum(lastDecode?.slru_hit_percent) ??
      finiteNum(msPerCycle?.slru_hit_pct);

    const vision =
      typeof oai.firstObj?.vision === "boolean"
        ? oai.firstObj.vision
        : oai.modalities.includes("vision")
          ? true
          : null;
    const modalities =
      oai.modalities.length > 0
        ? oai.modalities
        : vision
          ? ["text", "vision"]
          : ["text"];

    const drafter =
      (lastDecodeTokPerCall !== null && lastDecodeTokPerCall > 1.05) ||
      finiteNum(msPerCycle?.mtp_ms) !== null
        ? true
        : null;

    const ramGb = finiteNum(health?.ram_gb);
    const deviceMemBytes =
      ramGb !== null && ramGb > 0
        ? Math.round(ramGb * 1000 * 1024 * 1024)
        : null;

    const residentModels = status === "online" ? models : [];
    const activeModels = isBusy && model ? [model] : [];

    const hasHealth = health !== null;
    const running = hasHealth ? (isBusy ? 1 : 0) : null;

    const slruSlots = isPlainObject(health?.slru_slots)
      ? {
          total: finiteNum(health!.slru_slots.total),
          filled: finiteNum(health!.slru_slots.filled),
          active: finiteNum(health!.slru_slots.active),
        }
      : null;

    return {
      id: engineId,
      nodeId,
      port,
      via,
      backend: "anemll-forge",
      version,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status,
      model,
      models,
      activeModels,
      currentlyActiveModels: activeModels,
      residentModels,
      contextLength,
      modalities,
      vision,
      drafter,
      parallelSlots: hasHealth ? 1 : null,
      slots: {
        total: hasHealth ? 1 : null,
        running,
        waiting: null,
        prefilling: hasHealth ? (isPrefillingNow ? 1 : 0) : null,
        decoding: hasHealth ? (isDecodingNow ? 1 : 0) : null,
        idle: hasHealth ? (isBusy ? 0 : 1) : null,
      },
      decodeTps,
      prefillTps,
      cachedPrefillTps: null,
      kvCachePct,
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
      promptTokensTotal: null,
      cachedTokensTotal: null,
      outputTokensTotal: null,
      activeRequests: running,
      deviceMemBytes,
      deviceMemPeakBytes: null,
      uptimeSec: null,
      containerName,
      extra: {
        backendSummary:
          typeof health?.backend === "string" ? health.backend : null,
        modelRelease:
          typeof health?.model_release === "string"
            ? health.model_release
            : null,
        socClass:
          typeof health?.soc_class === "string" ? health.soc_class : null,
        socGeneration:
          typeof health?.soc_generation === "string"
            ? health.soc_generation
            : null,
        aneBondedCompileMode: finiteNum(health?.ane_bonded_compile_mode),
        kvCacheDtype:
          typeof health?.kv_cache_dtype === "string"
            ? health.kv_cache_dtype
            : null,
        kvCacheFormats: Array.isArray(health?.kv_cache_formats)
          ? health!.kv_cache_formats.filter((x): x is string => typeof x === "string")
          : null,
        kvUsedTokens: position,
        kvPoolTokens: contextLength,
        aneShExp:
          typeof health?.ane_shexp === "boolean" ? health.ane_shexp : null,
        adaptiveShExp:
          typeof health?.adaptive_shexp === "string"
            ? health.adaptive_shexp
            : null,
        shexpZone:
          typeof health?.shexp_zone === "string" ? health.shexp_zone : null,
        thermal:
          typeof health?.thermal === "string" ? health.thermal : null,
        wiredPct: finiteNum(health?.wired_pct),
        availMb: finiteNum(health?.avail_mb),
        compressedMb: finiteNum(health?.compressed_mb),
        slruSlots,
        lastPrefillTps:
          lastPrefillTps !== null ? round1(lastPrefillTps) : null,
        lastPrefillTokens: finiteNum(lastPrefill?.tokens),
        lastPrefillCachedTokens: finiteNum(lastPrefill?.cached_tokens),
        lastPrefillSeconds: finiteNum(lastPrefill?.seconds),
        lastDecodeTps: lastDecodeTps !== null ? round1(lastDecodeTps) : null,
        lastDecodeTokens: finiteNum(lastDecode?.tokens),
        lastDecodeSeconds: finiteNum(lastDecode?.seconds),
        lastDecodeCycles,
        lastDecodeTokPerCall:
          lastDecodeTokPerCall !== null ? round2(lastDecodeTokPerCall) : null,
        lastDecodeSlruHitPct:
          lastDecodeSlruHitPct !== null ? round1(lastDecodeSlruHitPct) : null,
        lastDecodeCycleMs: finiteNum(msPerCycle?.cycle_ms),
        lastDecodeTrunkGpuMs: finiteNum(msPerCycle?.trunk_gpu_ms),
        lastDecodeMtpMs: finiteNum(msPerCycle?.mtp_ms),
        lastDecodeAneMs: finiteNum(msPerCycle?.ane_ms),
        prefillLive: isPrefillingNow ? prefillLive : null,
        decodeLive: isDecodingNow ? decodeLive : null,
        modelBuild:
          typeof health?.model_build === "string" ? health.model_build : null,
        targetGraph:
          typeof health?.target_graph === "string" ? health.target_graph : null,
        power: isPlainObject(health?.power) ? health!.power : null,
      },
    };
  }

  private parseLocalCode(
    engineId: string,
    nodeId: string,
    port: number,
    via: EngineVia,
    modelsJson: Record<string, unknown> | null,
    containerName: string | null,
  ): EngineSnapshot {
    const oai = this.extractOpenAiModelDetails(modelsJson);

    return {
      id: engineId,
      nodeId,
      port,
      via,
      backend: "localcode",
      version: null,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status: "online",
      model: oai.primaryModel,
      models: oai.models,
      activeModels: [],
      currentlyActiveModels: [],
      residentModels: oai.models,
      contextLength: oai.contextLength,
      modalities: oai.modalities.length > 0 ? oai.modalities : ["text"],
      vision: oai.modalities.includes("vision") ? true : null,
      drafter: null,
      parallelSlots: null,
      slots: {
        total: null,
        running: null,
        waiting: null,
        prefilling: null,
        decoding: null,
        idle: null,
      },
      decodeTps: null,
      prefillTps: null,
      cachedPrefillTps: null,
      kvCachePct: null,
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
      promptTokensTotal: null,
      cachedTokensTotal: null,
      outputTokensTotal: null,
      activeRequests: null,
      deviceMemBytes: null,
      deviceMemPeakBytes: null,
      uptimeSec: null,
      containerName,
      extra: {
        telemetryAvailable: false,
        apis: ["/v1/responses", "/v1/messages", "/v1/chat/completions", "/v1/models"],
      },
    };
  }

  private parseGenericOpenAi(
    engineId: string,
    nodeId: string,
    target: ProbeTarget,
    via: EngineVia,
    health: Record<string, unknown> | null,
    modelsJson: Record<string, unknown> | null,
    prom: PromRegistry | null,
    containerName: string | null,
    now: number,
  ): EngineSnapshot {
    const oai = this.extractOpenAiModelDetails(modelsJson);
    const proc = (target.processHint ?? "").toLowerCase();
    let backend: EngineBackend = "openai-compat";
    if (proc.includes("nemochonk")) {
      backend = "nemochonk";
    } else if (isMtplxProcess(proc)) {
      backend = "mtplx";
    } else if (isSplashProcess(proc)) {
      backend = "splash";
    } else if (isTundraProcess(proc)) {
      backend = "tundra";
    } else if (proc === "strata" || proc.startsWith("strata-") || proc.endsWith("/strata")) {
      backend = "strata";
    } else if (isKaiLlmProcess(proc)) {
      backend = "kaillm";
    } else if (proc === "sushi" || proc.startsWith("sushi-") || proc.endsWith("/sushi")) {
      backend = "sushi";
    } else if (
      proc.includes("hyperflare") ||
      proc === "flare" ||
      proc.startsWith("flare-") ||
      proc.endsWith("/flare") ||
      proc.includes("flare-helios")
    ) {
      backend = "hyperflare";
    } else if (proc.includes("omlx")) backend = "omlx";
    else if (proc.includes("anemll")) backend = "anemll-forge";
    else if (proc.includes("mlx")) backend = "mlx-serve";

    const outputTokensTotal =
      prom?.getFirstOf([
        "mlx_serve_generation_tokens_total",
        "generation_tokens_total",
      ]) ?? null;
    const promptTokensTotal =
      prom?.getFirstOf([
        "mlx_serve_prompt_tokens_total",
        "prompt_tokens_total",
      ]) ?? null;

    const rates = this.computeRates(
      engineId,
      now,
      outputTokensTotal,
      promptTokensTotal,
      null,
      null,
      null,
    );

    return {
      id: engineId,
      nodeId,
      port: target.port,
      via,
      backend,
      version: typeof health?.version === "string" ? health.version : null,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      status: "online",
      model: oai.primaryModel,
      models: oai.models,
      activeModels: [],
      currentlyActiveModels: [],
      residentModels: oai.models,
      contextLength: oai.contextLength,
      modalities: oai.modalities.length > 0 ? oai.modalities : ["text"],
      vision: oai.modalities.includes("vision") ? true : null,
      drafter: null,
      parallelSlots: null,
      slots: {
        total: null,
        running: null,
        waiting: null,
        prefilling: null,
        decoding: null,
        idle: null,
      },
      decodeTps: rates.decodeDeltaTps,
      prefillTps: rates.prefillDeltaTps,
      cachedPrefillTps: null,
      kvCachePct: null,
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
      promptTokensTotal,
      cachedTokensTotal: null,
      outputTokensTotal,
      activeRequests: null,
      deviceMemBytes: null,
      deviceMemPeakBytes: null,
      uptimeSec: null,
      containerName,
    };
  }
}
