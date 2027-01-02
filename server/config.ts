import crypto from "node:crypto";
import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import type {
  ConfigResponse,
  NodeConfig,
  NodeConnectionMode,
  PlatformType,
  PowerMeterConfig,
  PowerMeterType,
} from "../shared/types.ts";

const CONFIG_DIR = path.resolve(process.cwd(), "config");
const NODES_FILE = path.join(CONFIG_DIR, "nodes.json");
const DEFAULT_LUCEBOX_API_PORT = 8081;
const DEFAULT_HTTP_ENDPOINT_API_PORT = 8080;
const DEFAULT_HOME_ASSISTANT_PORT = 8123;

function supportsHttpApiKey(platform: unknown, connection: unknown): boolean {
  return (
    (platform === "lucebox" || platform === "http-endpoint") &&
    connection === "http"
  );
}

function defaultHttpApiPort(platform: PlatformType): number {
  return platform === "http-endpoint"
    ? DEFAULT_HTTP_ENDPOINT_API_PORT
    : DEFAULT_LUCEBOX_API_PORT;
}

export interface AppConfig {
  pollIntervalMs: number;
  nodes: NodeConfig[];
  powerMeters?: PowerMeterConfig[];
}

const DEFAULT_CONFIG: AppConfig = {
  pollIntervalMs: 2500,
  nodes: [],
  powerMeters: [],
};

const VALID_PLATFORMS = new Set<PlatformType>([
  "dgx-spark",
  "apple-silicon",
  "linux-gpu",
  "lucebox",
  "http-endpoint",
]);

const VALID_CONNECTIONS = new Set<NodeConnectionMode>(["ssh", "local", "http"]);

const VALID_POWER_METER_TYPES = new Set<PowerMeterType>([
  "meross-lan",
  "shelly-gen2",
  "tasmota",
  "home-assistant",
  "http-json",
]);

const VALID_POWER_METER_SCHEMES = new Set<"http" | "https">(["http", "https"]);

const ALLOWED_POWER_METER_KEYS = new Set<string>([
  "id",
  "name",
  "type",
  "host",
  "port",
  "scheme",
  "path",
  "jsonPath",
  "wattsScale",
  "channel",
  "entityId",
  "nodeIds",
  "enabled",
  "secret",
  "notes",
]);

const SAFE_JSON_PATH_RE = /^[a-zA-Z0-9._-]{1,128}$/;
const SAFE_ENTITY_ID_RE = /^[a-zA-Z0-9_.-]{1,128}$/;
const FORBIDDEN_JSON_PATH_SEGMENTS = new Set([
  "__proto__",
  "constructor",
  "prototype",
]);

const ALLOWED_NODE_KEYS = new Set<string>([
  "id",
  "name",
  "platform",
  "host",
  "connection",
  "isLocal",
  "lanIp",
  "tailscaleIp",
  "ringIp",
  "sshUser",
  "sshPort",
  "apiPort",
  "webUiPort",
  "apiKey",
  "sleepTolerant",
  "scanModelCaches",
  "modelDirs",
  "enabled",
  "order",
  "tags",
  "llmPorts",
  "extraPorts",
  "ignoredPorts",
  "notes",
]);

// Safe identifiers / SSH targets: never start with '-', never contain whitespace, control, or shell metacharacters.
const SAFE_NODE_ID_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/;
const SAFE_SSH_HOSTNAME_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,252}$/;
const SAFE_SSH_USER_RE = /^[a-zA-Z0-9_][a-zA-Z0-9._-]{0,63}$/;
const CONTROL_CHARS_RE = /[\x00-\x1f\x7f]/;
const UNSAFE_MODEL_DIR_CHARS_RE = /[\x00-\x1f\x7f`$;|&<>'"\\*?[\]~]/;
const MAX_MODEL_DIRS_PER_NODE = 16;
const MAX_MODEL_DIR_LENGTH = 256;

export class ConfigValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ConfigValidationError";
  }
}

export class ConfigNotFoundError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ConfigNotFoundError";
  }
}

export class ConfigPersistenceError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ConfigPersistenceError";
  }
}

export function isPlainObject(val: unknown): val is Record<string, unknown> {
  if (typeof val !== "object" || val === null || Array.isArray(val)) {
    return false;
  }
  const proto = Object.getPrototypeOf(val);
  return proto === Object.prototype || proto === null;
}

export function isValidPort(port: unknown): port is number {
  return (
    typeof port === "number" &&
    Number.isInteger(port) &&
    port >= 1 &&
    port <= 65535
  );
}

export function normalizeSshHost(host: string): string {
  const trimmed = host.trim();
  if (trimmed.startsWith("[") && trimmed.endsWith("]")) {
    const inner = trimmed.slice(1, -1);
    if (net.isIPv6(inner)) {
      return inner;
    }
  }
  return trimmed;
}

function parseIpv6ToHextets(raw: string): number[] | null {
  if (!net.isIPv6(raw)) return null;
  const lower = raw.toLowerCase();
  const doubleColonParts = lower.split("::");
  if (doubleColonParts.length > 2) return null;

  const parseGroups = (part: string): number[] | null => {
    if (!part) return [];
    const tokens = part.split(":");
    const out: number[] = [];
    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      if (tok.includes(".")) {
        if (i !== tokens.length - 1 || !net.isIPv4(tok)) return null;
        const octets = tok.split(".").map(Number);
        if (octets.length !== 4 || octets.some((o) => !Number.isInteger(o) || o < 0 || o > 255)) {
          return null;
        }
        out.push((octets[0] << 8) | octets[1], (octets[2] << 8) | octets[3]);
      } else {
        if (!/^[0-9a-f]{1,4}$/.test(tok)) return null;
        out.push(parseInt(tok, 16));
      }
    }
    return out;
  };

  if (doubleColonParts.length === 1) {
    const groups = parseGroups(doubleColonParts[0]);
    return groups && groups.length === 8 ? groups : null;
  }

  const left = parseGroups(doubleColonParts[0]);
  const right = parseGroups(doubleColonParts[1]);
  if (!left || !right) return null;
  const missing = 8 - (left.length + right.length);
  if (missing < 1) return null;
  return [...left, ...new Array<number>(missing).fill(0), ...right];
}

/**
 * Canonicalize a host/IP literal (bracketed or unbracketed, with optional IPv6
 * zone ID) into a normalized lowercase form. IPv4-mapped IPv6 addresses in BOTH
 * dotted (`::ffff:127.0.0.1`, `::ffff:0.0.0.0`) and hex (`::ffff:7f00:1`,
 * `::ffff:0:0`, `0:0:0:0:0:ffff:7f00:0001`) notation are converted to canonical
 * dotted-quad IPv4 before wildcard/loopback classification.
 */
export function canonicalizeHostLiteral(raw: string): string {
  let host = raw.trim();
  if (!host) return "";
  if (host.startsWith("[") && host.endsWith("]")) {
    host = host.slice(1, -1).trim();
  }
  const zoneIdx = host.indexOf("%");
  if (zoneIdx !== -1) {
    host = host.slice(0, zoneIdx).trim();
  }
  const lower = host.toLowerCase();
  if (lower.includes(":")) {
    const hextets = parseIpv6ToHextets(lower);
    if (hextets) {
      const isIpv4Mapped =
        hextets[0] === 0 &&
        hextets[1] === 0 &&
        hextets[2] === 0 &&
        hextets[3] === 0 &&
        hextets[4] === 0 &&
        hextets[5] === 0xffff;
      if (isIpv4Mapped) {
        const a = (hextets[6] >> 8) & 0xff;
        const b = hextets[6] & 0xff;
        const c = (hextets[7] >> 8) & 0xff;
        const d = hextets[7] & 0xff;
        return `${a}.${b}.${c}.${d}`;
      }
      if (hextets.every((h) => h === 0)) {
        return "::";
      }
      if (
        hextets[0] === 0 &&
        hextets[1] === 0 &&
        hextets[2] === 0 &&
        hextets[3] === 0 &&
        hextets[4] === 0 &&
        hextets[5] === 0 &&
        hextets[6] === 0 &&
        hextets[7] === 1
      ) {
        return "::1";
      }
    }
  }
  return lower;
}

export interface DestinationHostClassification {
  canonical: string;
  isWildcard: boolean;
  isLoopback: boolean;
  isReachableDestination: boolean;
}

export function isWildcardHost(host: string | null | undefined): boolean {
  if (!host) return false;
  const canonical = canonicalizeHostLiteral(host);
  return canonical === "0.0.0.0" || canonical === "::" || canonical === "*";
}

export function isLoopbackHost(host: string | null | undefined): boolean {
  if (!host) return false;
  const canonical = canonicalizeHostLiteral(host);
  return (
    canonical === "localhost" ||
    canonical === "localhost." ||
    canonical === "::1" ||
    (net.isIPv4(canonical) && canonical.startsWith("127."))
  );
}

/**
 * Shared destination eligibility classifier used by ConfigStore, LuceboxCollector,
 * EngineProbe, and Agent API so wildcard (`0.0.0.0`, `::`, `::0`, `::ffff:0.0.0.0`,
 * `::ffff:0:0`) and loopback (`localhost`, `127.0.0.0/8`, `::1`, `::ffff:127.0.0.1`,
 * `::ffff:7f00:1`) literals are classified identically everywhere.
 */
export function classifyDestinationHost(
  host: string | null | undefined,
): DestinationHostClassification {
  if (!host || !host.trim()) {
    return {
      canonical: "",
      isWildcard: false,
      isLoopback: false,
      isReachableDestination: false,
    };
  }
  const canonical = canonicalizeHostLiteral(host);
  const isWildcard =
    canonical === "0.0.0.0" || canonical === "::" || canonical === "*";
  const isLoopback =
    canonical === "localhost" ||
    canonical === "localhost." ||
    canonical === "::1" ||
    (net.isIPv4(canonical) && canonical.startsWith("127."));
  return {
    canonical,
    isWildcard,
    isLoopback,
    isReachableDestination: canonical.length > 0 && !isWildcard && !isLoopback,
  };
}

export function isSafeSshHost(host: unknown): host is string {
  if (typeof host !== "string") return false;
  const trimmed = host.trim();
  if (!trimmed || trimmed !== host) return false;
  if (trimmed.startsWith("-") || trimmed.includes("..")) return false;
  if (CONTROL_CHARS_RE.test(trimmed)) return false;
  if (trimmed.startsWith("[") && trimmed.endsWith("]")) {
    const inner = trimmed.slice(1, -1);
    return inner.length <= 45 && net.isIPv6(inner);
  }
  if (trimmed.includes(":")) {
    return trimmed.length <= 45 && net.isIPv6(trimmed);
  }
  return SAFE_SSH_HOSTNAME_RE.test(trimmed);
}

export function isSafeSshUser(user: unknown): user is string {
  if (typeof user !== "string") return false;
  const trimmed = user.trim();
  if (!trimmed || trimmed !== user) return false;
  if (trimmed.startsWith("-")) return false;
  if (CONTROL_CHARS_RE.test(trimmed)) return false;
  return SAFE_SSH_USER_RE.test(trimmed);
}

function validateOptionalIpOrHost(
  val: unknown,
  fieldName: string,
): string | undefined {
  if (val === undefined || val === null || val === "") return undefined;
  if (typeof val !== "string") {
    throw new ConfigValidationError(`${fieldName} must be a string`);
  }
  const trimmed = val.trim();
  if (!trimmed) return undefined;
  if (!isSafeSshHost(trimmed)) {
    throw new ConfigValidationError(
      `Invalid ${fieldName}: contains disallowed characters or leading '-'`,
    );
  }
  const normalized = normalizeSshHost(trimmed);
  if (isWildcardHost(normalized)) {
    throw new ConfigValidationError(
      `Invalid ${fieldName}: wildcard address ('${normalized}') cannot be used as a host destination`,
    );
  }
  return normalized;
}

function validateOptionalPortArray(
  val: unknown,
  fieldName: string,
): number[] | undefined {
  if (val === undefined || val === null) return undefined;
  if (!Array.isArray(val)) {
    throw new ConfigValidationError(`${fieldName} must be an array of ports`);
  }
  if (val.length > 32) {
    throw new ConfigValidationError(`${fieldName} cannot exceed 32 ports`);
  }
  const dedup = new Set<number>();
  for (const item of val) {
    if (!isValidPort(item)) {
      throw new ConfigValidationError(
        `Invalid port in ${fieldName}: must be an integer between 1 and 65535`,
      );
    }
    dedup.add(item);
  }
  return Array.from(dedup);
}

function validateOptionalTags(val: unknown): string[] | undefined {
  if (val === undefined || val === null) return undefined;
  if (!Array.isArray(val)) {
    throw new ConfigValidationError("tags must be an array of strings");
  }
  if (val.length > 32) {
    throw new ConfigValidationError("tags cannot exceed 32 items");
  }
  const result: string[] = [];
  for (const item of val) {
    if (typeof item !== "string") {
      throw new ConfigValidationError("Each tag must be a string");
    }
    const trimmed = item.trim();
    if (!trimmed) continue;
    if (trimmed.length > 64 || CONTROL_CHARS_RE.test(trimmed)) {
      throw new ConfigValidationError(`Invalid tag '${trimmed.slice(0, 24)}'`);
    }
    if (!result.includes(trimmed)) result.push(trimmed);
  }
  return result;
}

function validateOptionalModelDirs(val: unknown): string[] | undefined {
  if (val === undefined || val === null) return undefined;
  if (!Array.isArray(val)) {
    throw new ConfigValidationError(
      "modelDirs must be an array of absolute directory paths",
    );
  }
  if (val.length > MAX_MODEL_DIRS_PER_NODE) {
    throw new ConfigValidationError(
      `modelDirs cannot exceed ${MAX_MODEL_DIRS_PER_NODE} paths`,
    );
  }
  const result: string[] = [];
  for (const item of val) {
    if (typeof item !== "string") {
      throw new ConfigValidationError("Each modelDirs entry must be a string");
    }
    if (UNSAFE_MODEL_DIR_CHARS_RE.test(item)) {
      throw new ConfigValidationError(
        "Invalid modelDirs entry: contains control characters or disallowed shell metacharacters",
      );
    }
    const trimmed = item.trim();
    if (!trimmed) {
      throw new ConfigValidationError(
        "Invalid modelDirs entry: path must not be empty or whitespace-only",
      );
    }
    if (trimmed.length > MAX_MODEL_DIR_LENGTH) {
      throw new ConfigValidationError(
        `Invalid modelDirs entry: path cannot exceed ${MAX_MODEL_DIR_LENGTH} characters`,
      );
    }
    if (!trimmed.startsWith("/")) {
      throw new ConfigValidationError(
        "Invalid modelDirs entry: must be an absolute path starting with '/'",
      );
    }
    const segments = trimmed.split("/");
    if (
      trimmed.includes("..") ||
      segments.includes("..") ||
      segments.includes(".")
    ) {
      throw new ConfigValidationError(
        "Invalid modelDirs entry: dot segments ('.' or '..') are forbidden",
      );
    }
    const normalized =
      trimmed.length > 1 ? trimmed.replace(/\/+$/, "") || "/" : trimmed;
    if (normalized === "/") {
      throw new ConfigValidationError(
        "Invalid modelDirs entry: root '/' cannot be scanned directly; specify a dedicated model directory",
      );
    }
    if (!result.includes(normalized)) {
      result.push(normalized);
    }
  }
  return result.length > 0 ? result : undefined;
}

function assertAllowedKeys(
  raw: Record<string, unknown>,
  strictUnknownKeys: boolean,
): void {
  if (!strictUnknownKeys) return;
  const unknown = Object.keys(raw).filter((k) => !ALLOWED_NODE_KEYS.has(k));
  if (unknown.length > 0) {
    throw new ConfigValidationError(
      `Unknown node field(s): ${unknown.join(", ")}`,
    );
  }
}

export function validateNodeConfig(
  raw: unknown,
  opts: {
    defaultOrder?: number;
    strictUnknownKeys?: boolean;
  } = {},
): NodeConfig {
  if (!isPlainObject(raw)) {
    throw new ConfigValidationError("Node configuration must be a JSON object");
  }
  assertAllowedKeys(raw, opts.strictUnknownKeys ?? true);

  if (typeof raw.id !== "string") {
    throw new ConfigValidationError("Node id is required");
  }
  const id = raw.id.trim();
  if (!SAFE_NODE_ID_RE.test(id)) {
    throw new ConfigValidationError(
      "Invalid node id (must start with alphanumeric and use only letters, digits, ., _, -)",
    );
  }

  const rawName = raw.name === undefined ? id : raw.name;
  if (typeof rawName !== "string") {
    throw new ConfigValidationError("Node name must be a string");
  }
  const name = rawName.trim() || id;
  if (name.length > 120 || CONTROL_CHARS_RE.test(name)) {
    throw new ConfigValidationError("Invalid node name");
  }

  const platform = (raw.platform ?? "dgx-spark") as PlatformType;
  if (typeof platform !== "string" || !VALID_PLATFORMS.has(platform)) {
    throw new ConfigValidationError(
      `Unsupported platform '${String(platform)}' (expected dgx-spark, apple-silicon, linux-gpu, lucebox, or http-endpoint)`,
    );
  }

  const rawHost = raw.host === undefined ? id : raw.host;
  if (typeof rawHost !== "string") {
    throw new ConfigValidationError("Node host must be a string");
  }
  const rawHostStr = rawHost.trim();
  if (!isSafeSshHost(rawHostStr)) {
    throw new ConfigValidationError(
      "Invalid host: must be a hostname or IP without leading '-', whitespace, or shell characters",
    );
  }
  const host = normalizeSshHost(rawHostStr);
  if (isWildcardHost(host)) {
    throw new ConfigValidationError(
      `Invalid host: wildcard address ('${host}') cannot be used as a node destination`,
    );
  }

  if (raw.isLocal !== undefined && typeof raw.isLocal !== "boolean") {
    throw new ConfigValidationError("isLocal must be a boolean");
  }

  const rawConn =
    raw.connection ??
    (raw.isLocal === true
      ? "local"
      : platform === "lucebox" || platform === "http-endpoint"
        ? "http"
        : "ssh");
  if (
    typeof rawConn !== "string" ||
    !VALID_CONNECTIONS.has(rawConn as NodeConnectionMode)
  ) {
    throw new ConfigValidationError(
      `Unsupported connection mode '${String(rawConn)}' (expected ssh, local, or http)`,
    );
  }
  const connection = rawConn as NodeConnectionMode;

  if (platform === "lucebox" && raw.isLocal === true) {
    throw new ConfigValidationError(
      "Platform 'lucebox' cannot use isLocal=true (supports connection 'http' or 'ssh')",
    );
  }
  if (platform === "lucebox" && connection === "local") {
    throw new ConfigValidationError(
      `Platform 'lucebox' does not support connection 'local' (expected 'http' or 'ssh')`,
    );
  }
  if (platform === "http-endpoint" && raw.isLocal === true) {
    throw new ConfigValidationError(
      "Platform 'http-endpoint' cannot use isLocal=true (supports connection 'http' only)",
    );
  }
  if (platform === "http-endpoint" && connection !== "http") {
    throw new ConfigValidationError(
      `Platform 'http-endpoint' only supports connection 'http' (got '${connection}')`,
    );
  }
  if (
    connection === "http" &&
    platform !== "lucebox" &&
    platform !== "http-endpoint"
  ) {
    throw new ConfigValidationError(
      `Connection 'http' is only supported for platforms 'lucebox' and 'http-endpoint' (got platform '${platform}')`,
    );
  }

  const isLocal = connection === "local" ? true : undefined;

  let sshUser: string | undefined;
  if (raw.sshUser !== undefined && raw.sshUser !== null && raw.sshUser !== "") {
    if (typeof raw.sshUser !== "string") {
      throw new ConfigValidationError("sshUser must be a string");
    }
    const trimmedUser = raw.sshUser.trim();
    if (!isSafeSshUser(trimmedUser)) {
      throw new ConfigValidationError(
        "Invalid sshUser: must not start with '-' or contain whitespace/shell characters",
      );
    }
    sshUser = trimmedUser;
  }

  let sshPort: number | undefined;
  if (raw.sshPort !== undefined && raw.sshPort !== null) {
    if (!isValidPort(raw.sshPort)) {
      throw new ConfigValidationError(
        "Invalid sshPort: must be an integer between 1 and 65535",
      );
    }
    sshPort = raw.sshPort;
  }

  let apiPort: number | undefined;
  if (raw.apiPort !== undefined && raw.apiPort !== null) {
    if (!isValidPort(raw.apiPort)) {
      throw new ConfigValidationError(
        "Invalid apiPort: must be an integer between 1 and 65535",
      );
    }
    apiPort = raw.apiPort;
  }

  let webUiPort: number | undefined;
  if (raw.webUiPort !== undefined && raw.webUiPort !== null) {
    if (!isValidPort(raw.webUiPort)) {
      throw new ConfigValidationError(
        "Invalid webUiPort: must be an integer between 1 and 65535",
      );
    }
    webUiPort = raw.webUiPort;
  }

  let apiKey: string | undefined;
  if (raw.apiKey !== undefined && raw.apiKey !== null && raw.apiKey !== "") {
    if (typeof raw.apiKey !== "string") {
      throw new ConfigValidationError("apiKey must be a string");
    }
    if (CONTROL_CHARS_RE.test(raw.apiKey)) {
      throw new ConfigValidationError(
        "Invalid apiKey: must not contain control characters or newlines",
      );
    }
    const trimmedKey = raw.apiKey.trim();
    if (trimmedKey.length > 512) {
      throw new ConfigValidationError(
        "Invalid apiKey: must not exceed 512 characters",
      );
    }
    if (trimmedKey.length > 0) {
      if (!supportsHttpApiKey(platform, connection)) {
        throw new ConfigValidationError(
          "apiKey is only supported for platforms 'lucebox' and 'http-endpoint' with connection 'http'",
        );
      }
      apiKey = trimmedKey;
    }
  }

  if (raw.sleepTolerant !== undefined && typeof raw.sleepTolerant !== "boolean") {
    throw new ConfigValidationError("sleepTolerant must be a boolean");
  }
  const sleepTolerant = raw.sleepTolerant === true ? true : undefined;

  if (
    raw.scanModelCaches !== undefined &&
    raw.scanModelCaches !== null &&
    typeof raw.scanModelCaches !== "boolean"
  ) {
    throw new ConfigValidationError("scanModelCaches must be a boolean");
  }
  const scanModelCaches = raw.scanModelCaches === true ? true : undefined;

  const modelDirs = validateOptionalModelDirs(raw.modelDirs);

  if (raw.enabled !== undefined && typeof raw.enabled !== "boolean") {
    throw new ConfigValidationError("enabled must be a boolean");
  }
  const enabled = raw.enabled ?? true;

  let order: number;
  if (raw.order === undefined || raw.order === null) {
    order = opts.defaultOrder ?? 0;
  } else if (
    typeof raw.order !== "number" ||
    !Number.isInteger(raw.order) ||
    raw.order < -1000 ||
    raw.order > 100000
  ) {
    throw new ConfigValidationError(
      "order must be an integer between -1000 and 100000",
    );
  } else {
    order = raw.order;
  }

  let notes: string | undefined;
  if (raw.notes !== undefined && raw.notes !== null) {
    if (typeof raw.notes !== "string") {
      throw new ConfigValidationError("notes must be a string");
    }
    if (raw.notes.length > 1000 || raw.notes.includes("\x00")) {
      throw new ConfigValidationError("Invalid notes field");
    }
    notes = raw.notes;
  }

  const node: NodeConfig = {
    id,
    name,
    platform,
    host,
    connection,
    enabled,
    order,
  };

  if (isLocal) node.isLocal = true;
  const lanIp = validateOptionalIpOrHost(raw.lanIp, "lanIp");
  if (lanIp !== undefined) node.lanIp = lanIp;
  const tailscaleIp = validateOptionalIpOrHost(raw.tailscaleIp, "tailscaleIp");
  if (tailscaleIp !== undefined) node.tailscaleIp = tailscaleIp;
  const ringIp = validateOptionalIpOrHost(raw.ringIp, "ringIp");
  if (ringIp !== undefined) node.ringIp = ringIp;
  if (sshUser !== undefined) node.sshUser = sshUser;
  if (sshPort !== undefined) node.sshPort = sshPort;
  if (apiPort !== undefined) node.apiPort = apiPort;
  if (webUiPort !== undefined) node.webUiPort = webUiPort;
  if (apiKey !== undefined) node.apiKey = apiKey;
  if (sleepTolerant === true) node.sleepTolerant = true;
  if (scanModelCaches === true) node.scanModelCaches = true;
  if (modelDirs !== undefined) node.modelDirs = modelDirs;

  const tags = validateOptionalTags(raw.tags);
  if (tags !== undefined) node.tags = tags;

  const llmPorts = validateOptionalPortArray(raw.llmPorts, "llmPorts");
  if (llmPorts !== undefined) node.llmPorts = llmPorts;
  const extraPorts = validateOptionalPortArray(raw.extraPorts, "extraPorts");
  if (extraPorts !== undefined) node.extraPorts = extraPorts;
  const ignoredPorts = validateOptionalPortArray(
    raw.ignoredPorts,
    "ignoredPorts",
  );
  if (ignoredPorts !== undefined) node.ignoredPorts = ignoredPorts;
  if (notes !== undefined) node.notes = notes;

  return node;
}

export function redactNodeConfig(node: NodeConfig): NodeConfig {
  const copy = structuredClone(node);
  const hasApiKey = typeof copy.apiKey === "string" && copy.apiKey.length > 0;
  delete copy.apiKey;
  copy.hasApiKey = hasApiKey;
  return copy;
}

export function effectivePowerMeterPort(
  meter: Pick<PowerMeterConfig, "type" | "scheme" | "port">,
): number {
  if (meter.port !== undefined) return meter.port;
  if (meter.type === "home-assistant") return DEFAULT_HOME_ASSISTANT_PORT;
  return (meter.scheme ?? "http") === "https" ? 443 : 80;
}

function assertAllowedPowerMeterKeys(
  raw: Record<string, unknown>,
  strictUnknownKeys: boolean,
): void {
  if (!strictUnknownKeys) return;
  const unknown = Object.keys(raw).filter(
    (k) => !ALLOWED_POWER_METER_KEYS.has(k),
  );
  if (unknown.length > 0) {
    throw new ConfigValidationError(
      `Unknown power meter field(s): ${unknown.join(", ")}`,
    );
  }
}

export function validatePowerMeterConfig(
  raw: unknown,
  opts: {
    strictUnknownKeys?: boolean;
  } = {},
): PowerMeterConfig {
  if (!isPlainObject(raw)) {
    throw new ConfigValidationError(
      "Power meter configuration must be a JSON object",
    );
  }
  assertAllowedPowerMeterKeys(raw, opts.strictUnknownKeys ?? true);

  if (typeof raw.id !== "string") {
    throw new ConfigValidationError("Power meter id is required");
  }
  const id = raw.id.trim();
  if (!SAFE_NODE_ID_RE.test(id)) {
    throw new ConfigValidationError(
      "Invalid power meter id (must start with alphanumeric and use only letters, digits, ., _, -)",
    );
  }

  if (typeof raw.name !== "string") {
    throw new ConfigValidationError("Power meter name is required");
  }
  const name = raw.name.trim();
  if (!name || name.length > 120 || CONTROL_CHARS_RE.test(name)) {
    throw new ConfigValidationError(
      "Invalid power meter name (must be non-empty, <=120 chars, and contain no control characters)",
    );
  }

  if (
    typeof raw.type !== "string" ||
    !VALID_POWER_METER_TYPES.has(raw.type as PowerMeterType)
  ) {
    throw new ConfigValidationError(
      `Unsupported power meter type '${String(raw.type)}' (expected meross-lan, shelly-gen2, tasmota, home-assistant, or http-json)`,
    );
  }
  const type = raw.type as PowerMeterType;

  if (typeof raw.host !== "string") {
    throw new ConfigValidationError("Power meter host is required");
  }
  if (CONTROL_CHARS_RE.test(raw.host)) {
    throw new ConfigValidationError(
      "Invalid power meter host: must not contain control characters",
    );
  }
  const rawHostStr = raw.host.trim();
  if (
    !rawHostStr ||
    /\s/.test(rawHostStr) ||
    rawHostStr.includes("://") ||
    rawHostStr.includes("/") ||
    !isSafeSshHost(rawHostStr)
  ) {
    throw new ConfigValidationError(
      "Invalid power meter host: must be a hostname or IP without scheme, path, whitespace, or disallowed characters",
    );
  }
  const host = normalizeSshHost(rawHostStr);
  if (isWildcardHost(host)) {
    throw new ConfigValidationError(
      `Invalid power meter host: wildcard address ('${host}') cannot be used as a meter destination`,
    );
  }

  let port: number | undefined;
  if (raw.port !== undefined && raw.port !== null) {
    if (!isValidPort(raw.port)) {
      throw new ConfigValidationError(
        "Invalid power meter port: must be an integer between 1 and 65535",
      );
    }
    port = raw.port;
  }

  let scheme: "http" | "https" | undefined;
  if (raw.scheme !== undefined && raw.scheme !== null && raw.scheme !== "") {
    if (
      typeof raw.scheme !== "string" ||
      !VALID_POWER_METER_SCHEMES.has(raw.scheme as "http" | "https")
    ) {
      throw new ConfigValidationError(
        `Invalid power meter scheme '${String(raw.scheme)}' (expected 'http' or 'https')`,
      );
    }
    scheme = raw.scheme as "http" | "https";
  }

  let meterPath: string | undefined;
  if (raw.path !== undefined && raw.path !== null && raw.path !== "") {
    if (typeof raw.path !== "string") {
      throw new ConfigValidationError("Power meter path must be a string");
    }
    if (CONTROL_CHARS_RE.test(raw.path) || /\s/.test(raw.path)) {
      throw new ConfigValidationError(
        "Invalid power meter path: must not contain whitespace or control characters",
      );
    }
    if (!raw.path.startsWith("/") || raw.path.length > 512) {
      throw new ConfigValidationError(
        "Invalid power meter path: must start with '/' and not exceed 512 characters",
      );
    }
    meterPath = raw.path;
  }

  let jsonPath: string | undefined;
  if (raw.jsonPath !== undefined && raw.jsonPath !== null && raw.jsonPath !== "") {
    if (typeof raw.jsonPath !== "string") {
      throw new ConfigValidationError("Power meter jsonPath must be a string");
    }
    const trimmedJsonPath = raw.jsonPath.trim();
    if (
      !SAFE_JSON_PATH_RE.test(trimmedJsonPath) ||
      trimmedJsonPath.startsWith(".") ||
      trimmedJsonPath.endsWith(".") ||
      trimmedJsonPath.includes("..")
    ) {
      throw new ConfigValidationError(
        "Invalid power meter jsonPath: must be <=128 chars using only [a-zA-Z0-9._-] with non-empty segments",
      );
    }
    const segments = trimmedJsonPath.split(".");
    if (segments.some((seg) => FORBIDDEN_JSON_PATH_SEGMENTS.has(seg))) {
      throw new ConfigValidationError(
        "Invalid power meter jsonPath: forbidden property segment",
      );
    }
    jsonPath = trimmedJsonPath;
  }

  let wattsScale: number | undefined;
  if (raw.wattsScale !== undefined && raw.wattsScale !== null) {
    if (
      typeof raw.wattsScale !== "number" ||
      !Number.isFinite(raw.wattsScale) ||
      raw.wattsScale <= 0
    ) {
      throw new ConfigValidationError(
        "Invalid power meter wattsScale: must be a finite positive number",
      );
    }
    wattsScale = raw.wattsScale;
  }

  let channel: number | undefined;
  if (raw.channel !== undefined && raw.channel !== null) {
    if (
      typeof raw.channel !== "number" ||
      !Number.isInteger(raw.channel) ||
      raw.channel < 0 ||
      raw.channel > 32
    ) {
      throw new ConfigValidationError(
        "Invalid power meter channel: must be an integer between 0 and 32",
      );
    }
    channel = raw.channel;
  }

  let entityId: string | undefined;
  if (raw.entityId !== undefined && raw.entityId !== null && raw.entityId !== "") {
    if (typeof raw.entityId !== "string") {
      throw new ConfigValidationError("Power meter entityId must be a string");
    }
    const trimmedEntityId = raw.entityId.trim();
    if (
      CONTROL_CHARS_RE.test(raw.entityId) ||
      !SAFE_ENTITY_ID_RE.test(trimmedEntityId) ||
      trimmedEntityId === "." ||
      trimmedEntityId === ".." ||
      trimmedEntityId.includes("..")
    ) {
      throw new ConfigValidationError(
        "Invalid power meter entityId: must use only [a-zA-Z0-9_.-], must not be '.' or contain '..', and must not exceed 128 characters",
      );
    }
    entityId = trimmedEntityId;
  }
  if (type === "home-assistant" && !entityId) {
    throw new ConfigValidationError(
      "entityId is required for 'home-assistant' power meters",
    );
  }

  if (!Array.isArray(raw.nodeIds) || raw.nodeIds.length === 0) {
    throw new ConfigValidationError(
      "Power meter nodeIds must be a non-empty array of node IDs",
    );
  }
  if (raw.nodeIds.length > 64) {
    throw new ConfigValidationError(
      "Power meter nodeIds cannot exceed 64 nodes",
    );
  }
  const seenNodeIds = new Set<string>();
  const nodeIds: string[] = [];
  for (const rawNodeId of raw.nodeIds) {
    if (typeof rawNodeId !== "string") {
      throw new ConfigValidationError(
        "Each entry in power meter nodeIds must be a string",
      );
    }
    const trimmedNodeId = rawNodeId.trim();
    if (!SAFE_NODE_ID_RE.test(trimmedNodeId)) {
      throw new ConfigValidationError(
        `Invalid nodeId '${trimmedNodeId.slice(0, 32)}' in power meter nodeIds`,
      );
    }
    if (seenNodeIds.has(trimmedNodeId)) {
      throw new ConfigValidationError(
        `Duplicate nodeId '${trimmedNodeId}' in power meter nodeIds`,
      );
    }
    seenNodeIds.add(trimmedNodeId);
    nodeIds.push(trimmedNodeId);
  }

  if (raw.enabled !== undefined && typeof raw.enabled !== "boolean") {
    throw new ConfigValidationError("Power meter enabled must be a boolean");
  }
  const enabled = raw.enabled ?? true;

  let secret: string | undefined;
  if (raw.secret !== undefined && raw.secret !== null && raw.secret !== "") {
    if (typeof raw.secret !== "string") {
      throw new ConfigValidationError("Power meter secret must be a string");
    }
    if (CONTROL_CHARS_RE.test(raw.secret)) {
      throw new ConfigValidationError(
        "Invalid power meter secret: must not contain control characters or newlines",
      );
    }
    const trimmedSecret = raw.secret.trim();
    if (!trimmedSecret) {
      throw new ConfigValidationError(
        "Invalid power meter secret: must be a non-empty string",
      );
    }
    if (trimmedSecret.length > 512) {
      throw new ConfigValidationError(
        "Invalid power meter secret: must not exceed 512 characters",
      );
    }
    secret = trimmedSecret;
  }

  let notes: string | undefined;
  if (raw.notes !== undefined && raw.notes !== null) {
    if (typeof raw.notes !== "string") {
      throw new ConfigValidationError("Power meter notes must be a string");
    }
    if (raw.notes.length > 1000 || raw.notes.includes("\x00")) {
      throw new ConfigValidationError("Invalid power meter notes field");
    }
    notes = raw.notes;
  }

  const meter: PowerMeterConfig = {
    id,
    name,
    type,
    host,
    nodeIds,
    enabled,
  };
  if (port !== undefined) meter.port = port;
  if (scheme !== undefined) meter.scheme = scheme;
  if (meterPath !== undefined) meter.path = meterPath;
  if (jsonPath !== undefined) meter.jsonPath = jsonPath;
  if (wattsScale !== undefined) meter.wattsScale = wattsScale;
  if (channel !== undefined) meter.channel = channel;
  if (entityId !== undefined) meter.entityId = entityId;
  if (secret !== undefined) meter.secret = secret;
  if (notes !== undefined) meter.notes = notes;
  return meter;
}

export function redactPowerMeterConfig(
  meter: PowerMeterConfig,
): PowerMeterConfig {
  const copy = structuredClone(meter);
  const hasSecret = typeof copy.secret === "string" && copy.secret.length > 0;
  delete copy.secret;
  copy.hasSecret = hasSecret;
  return copy;
}

function assertNoOverlappingEnabledMeterNodes(
  meters: readonly PowerMeterConfig[],
): void {
  const ownerByNodeId = new Map<string, string>();
  for (const meter of meters) {
    if (!meter.enabled) continue;
    for (const nodeId of meter.nodeIds) {
      const existingOwner = ownerByNodeId.get(nodeId);
      if (existingOwner && existingOwner !== meter.id) {
        throw new ConfigValidationError(
          `Node '${nodeId}' is already assigned to enabled power meter '${existingOwner}' (cannot assign a node to multiple enabled power meters)`,
        );
      }
      ownerByNodeId.set(nodeId, meter.id);
    }
  }
}

export interface ConfigStoreOptions {
  filePath?: string;
  inMemoryConfig?: AppConfig;
}

export class ConfigStore {
  private config: AppConfig;
  private nodesFile: string;
  private corruptFilePreserved = false;
  private loadIssues: string[] = [];
  private inMemoryOnly = false;

  constructor(inMemoryConfigOrOptions?: AppConfig | ConfigStoreOptions) {
    this.nodesFile = NODES_FILE;
    if (
      inMemoryConfigOrOptions &&
      typeof inMemoryConfigOrOptions === "object" &&
      "nodes" in inMemoryConfigOrOptions &&
      Array.isArray(inMemoryConfigOrOptions.nodes)
    ) {
      this.inMemoryOnly = true;
      this.config = {
        ...structuredClone(inMemoryConfigOrOptions),
        powerMeters: Array.isArray(inMemoryConfigOrOptions.powerMeters)
          ? structuredClone(inMemoryConfigOrOptions.powerMeters)
          : [],
      };
    } else if (
      inMemoryConfigOrOptions &&
      typeof inMemoryConfigOrOptions === "object"
    ) {
      const opts = inMemoryConfigOrOptions as ConfigStoreOptions;
      if (opts.filePath) {
        this.nodesFile = opts.filePath;
      }
      if (opts.inMemoryConfig) {
        this.inMemoryOnly = true;
        this.config = {
          ...structuredClone(opts.inMemoryConfig),
          powerMeters: Array.isArray(opts.inMemoryConfig.powerMeters)
            ? structuredClone(opts.inMemoryConfig.powerMeters)
            : [],
        };
      } else {
        this.config = this.load();
      }
    } else {
      this.config = this.load();
    }
  }

  getLoadIssues(): string[] {
    return this.loadIssues.slice();
  }

  private assertWritable(): void {
    if (this.inMemoryOnly) return;
    if (this.corruptFilePreserved) {
      throw new ConfigPersistenceError(
        `Refusing to overwrite corrupt ${path.basename(this.nodesFile)}; fix or remove the corrupt file and restart`,
      );
    }
    if (this.loadIssues.length > 0) {
      const preview = this.loadIssues.slice(0, 5).join("; ");
      const more =
        this.loadIssues.length > 5
          ? ` (+${this.loadIssues.length - 5} more)`
          : "";
      throw new ConfigPersistenceError(
        `Refusing to overwrite ${path.basename(this.nodesFile)} because ${this.loadIssues.length} invalid or duplicate node entry issue(s) were skipped on load (${preview}${more}); fix the file and restart`,
      );
    }
  }

  private ensureParentDir(): void {
    const dir = path.dirname(this.nodesFile);
    const created = fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
    if (created) {
      let cur = path.resolve(dir);
      const root = path.resolve(created);
      while (true) {
        try {
          fs.chmodSync(cur, 0o700);
        } catch {
          // Ignore chmod failure on unsupported filesystems
        }
        if (cur === root) break;
        const parent = path.dirname(cur);
        if (parent === cur) break;
        cur = parent;
      }
    }
  }

  private backupCorruptFile(): void {
    let fd: number | null = null;
    try {
      if (!fs.existsSync(this.nodesFile)) return;
      const rawBytes = fs.readFileSync(this.nodesFile);
      const backupPath = `${this.nodesFile}.corrupt.${Date.now()}.${crypto.randomBytes(4).toString("hex")}`;
      fd = fs.openSync(
        backupPath,
        fs.constants.O_WRONLY | fs.constants.O_CREAT | fs.constants.O_EXCL,
        0o600,
      );
      fs.writeFileSync(fd, rawBytes);
      fs.closeSync(fd);
      fd = null;
      fs.chmodSync(backupPath, 0o600);
      console.error(
        `[config] CRITICAL: Preserved corrupt nodes.json backup at ${backupPath}`,
      );
    } catch (backupErr) {
      if (fd !== null) {
        try {
          fs.closeSync(fd);
        } catch {
          // Ignore close failure
        }
      }
      const errCode =
        backupErr &&
        typeof backupErr === "object" &&
        "code" in backupErr &&
        typeof (backupErr as { code?: unknown }).code === "string"
          ? (backupErr as { code: string }).code
          : backupErr instanceof Error
            ? backupErr.name
            : "UnknownError";
      console.error(
        `[config] Failed to back up corrupt config/nodes.json (${errCode})`,
      );
    }
  }

  private load(): AppConfig {
    this.loadIssues = [];
    if (!fs.existsSync(this.nodesFile)) {
      try {
        this.ensureParentDir();
        this.persistAtomic(DEFAULT_CONFIG);
      } catch (err) {
        console.error("[config] Failed to initialize config/nodes.json:", err);
      }
      return structuredClone(DEFAULT_CONFIG);
    }

    let parsed: unknown;
    try {
      const raw = fs.readFileSync(this.nodesFile, "utf8");
      parsed = JSON.parse(raw);
    } catch (err) {
      const isSyntaxErr = err instanceof SyntaxError;
      const errCode =
        err &&
        typeof err === "object" &&
        "code" in err &&
        typeof (err as { code?: unknown }).code === "string"
          ? (err as { code: string }).code
          : null;
      const safeReason = isSyntaxErr
        ? "Invalid JSON syntax in nodes.json (details redacted for secret safety)"
        : errCode
          ? `Failed to read nodes.json (${errCode})`
          : "Unreadable or invalid JSON in nodes.json (details redacted for secret safety)";
      console.error(
        `[config] CRITICAL: config/nodes.json is corrupt or unreadable — refusing to overwrite with empty fleet (${safeReason})`,
      );
      this.corruptFilePreserved = true;
      this.loadIssues.push(safeReason);
      this.backupCorruptFile();
      return structuredClone(DEFAULT_CONFIG);
    }

    if (!isPlainObject(parsed)) {
      console.error(
        "[config] CRITICAL: config/nodes.json root must be a JSON object — preserving corrupt file.",
      );
      this.corruptFilePreserved = true;
      this.loadIssues.push("Root JSON value must be an object");
      this.backupCorruptFile();
      return structuredClone(DEFAULT_CONFIG);
    }

    const pollIntervalMs =
      typeof parsed.pollIntervalMs === "number" &&
      Number.isFinite(parsed.pollIntervalMs) &&
      parsed.pollIntervalMs >= 1000 &&
      parsed.pollIntervalMs <= 60_000
        ? Math.round(parsed.pollIntervalMs)
        : 2500;

    if (parsed.nodes !== undefined && !Array.isArray(parsed.nodes)) {
      console.error(
        "[config] CRITICAL: config/nodes.json 'nodes' field is not an array — preserving corrupt file.",
      );
      this.corruptFilePreserved = true;
      this.loadIssues.push("'nodes' field must be an array");
      this.backupCorruptFile();
      return { pollIntervalMs, nodes: [], powerMeters: [] };
    }

    if (
      parsed.powerMeters !== undefined &&
      !Array.isArray(parsed.powerMeters)
    ) {
      console.error(
        "[config] CRITICAL: config/nodes.json 'powerMeters' field is not an array — preserving corrupt file.",
      );
      this.corruptFilePreserved = true;
      this.loadIssues.push("'powerMeters' field must be an array");
      this.backupCorruptFile();
      return { pollIntervalMs, nodes: [], powerMeters: [] };
    }

    const rawNodes = Array.isArray(parsed.nodes) ? parsed.nodes : [];
    const seenIds = new Set<string>();
    const validNodes: NodeConfig[] = [];

    for (let i = 0; i < rawNodes.length; i++) {
      try {
        const validated = validateNodeConfig(rawNodes[i], {
          defaultOrder: i,
          strictUnknownKeys: false,
        });
        if (seenIds.has(validated.id)) {
          const issue = `Duplicate node id '${validated.id}' at entry #${i}`;
          this.loadIssues.push(issue);
          console.error(`[config] Skipping ${issue} in ${this.nodesFile}`);
          continue;
        }
        seenIds.add(validated.id);
        validNodes.push(validated);
      } catch (err) {
        const reason = err instanceof Error ? err.message : String(err);
        const issue = `Invalid node entry #${i}: ${reason}`;
        this.loadIssues.push(issue);
        console.error(`[config] Skipping ${issue} in ${this.nodesFile}`);
      }
    }

    const rawMeters = Array.isArray(parsed.powerMeters)
      ? parsed.powerMeters
      : [];
    const seenMeterIds = new Set<string>();
    const enabledMeterNodeOwner = new Map<string, string>();
    const validMeters: PowerMeterConfig[] = [];

    for (let i = 0; i < rawMeters.length; i++) {
      try {
        const validated = validatePowerMeterConfig(rawMeters[i], {
          strictUnknownKeys: false,
        });
        if (seenMeterIds.has(validated.id)) {
          const issue = `Duplicate power meter id '${validated.id}' at entry #${i}`;
          this.loadIssues.push(issue);
          console.error(`[config] Skipping ${issue} in ${this.nodesFile}`);
          continue;
        }
        if (validated.enabled) {
          const conflict = validated.nodeIds.find((nid) =>
            enabledMeterNodeOwner.has(nid),
          );
          if (conflict) {
            const issue = `Power meter '${validated.id}' overlaps enabled meter '${enabledMeterNodeOwner.get(conflict)}' on node '${conflict}'`;
            this.loadIssues.push(issue);
            console.error(`[config] Skipping ${issue} in ${this.nodesFile}`);
            continue;
          }
          for (const nid of validated.nodeIds) {
            enabledMeterNodeOwner.set(nid, validated.id);
          }
        }
        seenMeterIds.add(validated.id);
        validMeters.push(validated);
      } catch (err) {
        const reason = err instanceof Error ? err.message : String(err);
        const issue = `Invalid power meter entry #${i}: ${reason}`;
        this.loadIssues.push(issue);
        console.error(`[config] Skipping ${issue} in ${this.nodesFile}`);
      }
    }

    if (this.loadIssues.length > 0) {
      console.error(
        `[config] CRITICAL: ${this.nodesFile} loaded with ${this.loadIssues.length} invalid/duplicate entry issue(s) — blocking writes/mutations until resolved`,
      );
    }

    validNodes.sort((a, b) => a.order - b.order);
    return { pollIntervalMs, nodes: validNodes, powerMeters: validMeters };
  }

  private persistAtomic(nextConfig: AppConfig): void {
    const tmp = `${this.nodesFile}.tmp.${process.pid}.${Date.now()}.${crypto.randomBytes(6).toString("hex")}`;
    let fd: number | null = null;
    try {
      this.ensureParentDir();
      const payload = JSON.stringify(nextConfig, null, 2) + "\n";
      fd = fs.openSync(
        tmp,
        fs.constants.O_WRONLY | fs.constants.O_CREAT | fs.constants.O_EXCL,
        0o600,
      );
      fs.writeFileSync(fd, payload, "utf8");
      fs.closeSync(fd);
      fd = null;
      fs.chmodSync(tmp, 0o600);
      fs.renameSync(tmp, this.nodesFile);
    } catch (err) {
      if (fd !== null) {
        try {
          fs.closeSync(fd);
        } catch {
          // Ignore close failure
        }
      }
      try {
        if (fs.existsSync(tmp)) fs.unlinkSync(tmp);
      } catch {
        // Ignore cleanup failure
      }
      const msg = err instanceof Error ? err.message : String(err);
      console.error("[config] Failed to persist config/nodes.json:", err);
      throw new ConfigPersistenceError(`Failed to save configuration: ${msg}`);
    }
  }

  private commitConfig(nextConfig: AppConfig): void {
    if (this.inMemoryOnly) {
      this.config = nextConfig;
      return;
    }
    this.assertWritable();
    this.persistAtomic(nextConfig);
    this.config = nextConfig;
  }

  save(): void {
    this.commitConfig(this.config);
  }

  get(): ConfigResponse {
    return {
      pollIntervalMs: this.config.pollIntervalMs,
      nodes: structuredClone(this.config.nodes),
      powerMeters: structuredClone(this.config.powerMeters ?? []),
    };
  }

  getRedacted(): ConfigResponse {
    return {
      pollIntervalMs: this.config.pollIntervalMs,
      nodes: this.config.nodes.map((n) => redactNodeConfig(n)),
      powerMeters: (this.config.powerMeters ?? []).map((m) =>
        redactPowerMeterConfig(m),
      ),
    };
  }

  getRedactedConfig(): ConfigResponse {
    return this.getRedacted();
  }

  getNodes(): NodeConfig[] {
    return this.config.nodes
      .slice()
      .sort((a, b) => a.order - b.order)
      .map((n) => structuredClone(n));
  }

  getPowerMeters(): PowerMeterConfig[] {
    return (this.config.powerMeters ?? []).map((m) => structuredClone(m));
  }

  getPollIntervalMs(): number {
    return this.config.pollIntervalMs;
  }

  addNode(input: unknown): NodeConfig {
    this.assertWritable();
    if (!isPlainObject(input)) {
      throw new ConfigValidationError("Request body must be a JSON object");
    }

    const maxOrder = this.config.nodes.reduce(
      (max, n) => Math.max(max, n.order ?? 0),
      -1,
    );

    const node = validateNodeConfig(input, {
      defaultOrder: maxOrder + 1,
      strictUnknownKeys: true,
    });

    if (this.config.nodes.some((n) => n.id === node.id)) {
      throw new ConfigValidationError(`Node '${node.id}' already exists`);
    }

    const nextNodes = [...this.config.nodes, node].sort(
      (a, b) => a.order - b.order,
    );
    const nextConfig: AppConfig = {
      pollIntervalMs: this.config.pollIntervalMs,
      nodes: nextNodes,
      powerMeters: structuredClone(this.config.powerMeters ?? []),
    };

    this.commitConfig(nextConfig);
    return structuredClone(node);
  }

  updateNode(id: string, patch: unknown): NodeConfig {
    this.assertWritable();
    if (!isPlainObject(patch)) {
      throw new ConfigValidationError("Request body must be a JSON object");
    }
    assertAllowedKeys(patch, true);

    if ("id" in patch && patch.id !== undefined && patch.id !== id) {
      throw new ConfigValidationError("Node id is immutable");
    }

    const idx = this.config.nodes.findIndex((n) => n.id === id);
    if (idx === -1) {
      throw new ConfigNotFoundError(`Node '${id}' not found`);
    }

    const current = this.config.nodes[idx];
    // Explicitly merge only allowlisted keys (no raw object spread of untrusted body)
    const merged: Record<string, unknown> = {
      id: current.id,
      name: current.name,
      platform: current.platform,
      host: current.host,
      connection: current.connection,
      isLocal: current.isLocal,
      lanIp: current.lanIp,
      tailscaleIp: current.tailscaleIp,
      ringIp: current.ringIp,
      sshUser: current.sshUser,
      sshPort: current.sshPort,
      apiPort: current.apiPort,
      webUiPort: current.webUiPort,
      apiKey: current.apiKey,
      sleepTolerant: current.sleepTolerant,
      scanModelCaches: current.scanModelCaches,
      modelDirs: current.modelDirs,
      enabled: current.enabled,
      order: current.order,
      tags: current.tags,
      llmPorts: current.llmPorts,
      extraPorts: current.extraPorts,
      ignoredPorts: current.ignoredPorts,
      notes: current.notes,
    };

    const apiKeyProvided =
      Object.prototype.hasOwnProperty.call(patch, "apiKey") &&
      patch.apiKey !== undefined;

    for (const key of ALLOWED_NODE_KEYS) {
      if (key === "id") continue;
      if (!Object.prototype.hasOwnProperty.call(patch, key)) continue;
      if (key === "apiKey") {
        // Omitted or undefined preserves existing stored apiKey ONLY on same-origin edits;
        // "" or null explicitly clears it.
        if (patch.apiKey === undefined) continue;
        merged.apiKey =
          patch.apiKey === "" || patch.apiKey === null
            ? undefined
            : patch.apiKey;
        continue;
      }
      merged[key] = patch[key];
    }

    // Keep connection/isLocal coherent if caller toggles only one of them
    if (
      Object.prototype.hasOwnProperty.call(patch, "connection") &&
      !Object.prototype.hasOwnProperty.call(patch, "isLocal")
    ) {
      merged.isLocal = patch.connection === "local";
    } else if (
      Object.prototype.hasOwnProperty.call(patch, "isLocal") &&
      !Object.prototype.hasOwnProperty.call(patch, "connection")
    ) {
      if (patch.isLocal === true) {
        merged.connection = "local";
      } else if (current.connection === "local") {
        merged.connection =
          merged.platform === "lucebox" || merged.platform === "http-endpoint"
            ? "http"
            : "ssh";
      }
    }

    // P0-1: Leaving a credentialed HTTP mode or switching platform automatically clears any
    // stored apiKey when not explicitly passed (explicit non-empty apiKey on unsupported nodes
    // is rejected by validateNodeConfig).
    if (
      !apiKeyProvided &&
      (!supportsHttpApiKey(merged.platform, merged.connection) ||
        current.platform !== merged.platform)
    ) {
      merged.apiKey = undefined;
    }

    const updated = validateNodeConfig(merged, {
      defaultOrder: current.order,
      strictUnknownKeys: true,
    });

    // P0-1: Never forward a stored apiKey to a different host or effective apiPort!
    const hadStoredKey =
      supportsHttpApiKey(current.platform, current.connection) &&
      typeof current.apiKey === "string" &&
      current.apiKey.length > 0;
    if (
      hadStoredKey &&
      updated.platform === current.platform &&
      updated.connection === "http" &&
      !apiKeyProvided
    ) {
      const prevHost = normalizeSshHost(current.host).toLowerCase();
      const nextHost = normalizeSshHost(updated.host).toLowerCase();
      const prevApiPort = current.apiPort ?? defaultHttpApiPort(current.platform);
      const nextApiPort = updated.apiPort ?? defaultHttpApiPort(updated.platform);
      if (prevHost !== nextHost || prevApiPort !== nextApiPort) {
        const label =
          updated.platform === "http-endpoint" ? "HTTP endpoint" : "LuceBox";
        throw new ConfigValidationError(
          `Changing host or apiPort on a ${label} node with a stored apiKey requires re-entering apiKey or explicitly clearing it (apiKey: null or "")`,
        );
      }
    }

    const nextNodes = this.config.nodes.slice();
    nextNodes[idx] = updated;
    nextNodes.sort((a, b) => a.order - b.order);

    const nextConfig: AppConfig = {
      pollIntervalMs: this.config.pollIntervalMs,
      nodes: nextNodes,
      powerMeters: structuredClone(this.config.powerMeters ?? []),
    };

    this.commitConfig(nextConfig);
    return structuredClone(updated);
  }

  reorderNodes(orderedIds: unknown): NodeConfig[] {
    this.assertWritable();
    if (!Array.isArray(orderedIds)) {
      throw new ConfigValidationError("orderedIds must be an array of node IDs");
    }

    const existingById = new Map<string, NodeConfig>(
      this.config.nodes.map((n) => [n.id, n]),
    );
    const seen = new Set<string>();
    const validatedIds: string[] = [];

    for (const rawId of orderedIds) {
      if (typeof rawId !== "string" || rawId.length === 0) {
        throw new ConfigValidationError(
          "Each entry in orderedIds must be a non-empty string node ID",
        );
      }
      if (seen.has(rawId)) {
        throw new ConfigValidationError(
          `Duplicate node id '${rawId}' in orderedIds`,
        );
      }
      if (!existingById.has(rawId)) {
        throw new ConfigValidationError(
          `Unknown node id '${rawId}' in orderedIds`,
        );
      }
      seen.add(rawId);
      validatedIds.push(rawId);
    }

    if (seen.size !== existingById.size) {
      const missing = this.config.nodes
        .map((n) => n.id)
        .filter((id) => !seen.has(id));
      throw new ConfigValidationError(
        `orderedIds must include every configured node id (missing: ${missing.join(", ")})`,
      );
    }

    const nextNodes: NodeConfig[] = validatedIds.map((id, idx) => ({
      ...structuredClone(existingById.get(id)!),
      order: idx,
    }));

    const nextConfig: AppConfig = {
      pollIntervalMs: this.config.pollIntervalMs,
      nodes: nextNodes,
      powerMeters: structuredClone(this.config.powerMeters ?? []),
    };

    this.commitConfig(nextConfig);
    return nextNodes.map((n) => structuredClone(n));
  }

  removeNode(id: string): boolean {
    this.assertWritable();
    const idx = this.config.nodes.findIndex((n) => n.id === id);
    if (idx === -1) return false;

    const nextNodes = this.config.nodes.slice();
    nextNodes.splice(idx, 1);

    const nextConfig: AppConfig = {
      pollIntervalMs: this.config.pollIntervalMs,
      nodes: nextNodes,
      powerMeters: structuredClone(this.config.powerMeters ?? []),
    };

    this.commitConfig(nextConfig);
    return true;
  }

  deleteNode(id: string): boolean {
    return this.removeNode(id);
  }

  addPowerMeter(input: unknown): PowerMeterConfig {
    this.assertWritable();
    if (!isPlainObject(input)) {
      throw new ConfigValidationError("Request body must be a JSON object");
    }

    const meter = validatePowerMeterConfig(input, { strictUnknownKeys: true });
    const currentMeters = this.config.powerMeters ?? [];
    if (currentMeters.some((m) => m.id === meter.id)) {
      throw new ConfigValidationError(`Power meter '${meter.id}' already exists`);
    }

    const nextMeters = [...currentMeters, meter];
    assertNoOverlappingEnabledMeterNodes(nextMeters);

    const nextConfig: AppConfig = {
      pollIntervalMs: this.config.pollIntervalMs,
      nodes: structuredClone(this.config.nodes),
      powerMeters: nextMeters,
    };

    this.commitConfig(nextConfig);
    return structuredClone(meter);
  }

  updatePowerMeter(id: string, patch: unknown): PowerMeterConfig {
    this.assertWritable();
    if (!isPlainObject(patch)) {
      throw new ConfigValidationError("Request body must be a JSON object");
    }
    assertAllowedPowerMeterKeys(patch, true);

    if ("id" in patch && patch.id !== undefined && patch.id !== id) {
      throw new ConfigValidationError("Power meter id is immutable");
    }

    const currentMeters = this.config.powerMeters ?? [];
    const idx = currentMeters.findIndex((m) => m.id === id);
    if (idx === -1) {
      throw new ConfigNotFoundError(`Power meter '${id}' not found`);
    }

    const current = currentMeters[idx];
    const merged: Record<string, unknown> = {
      id: current.id,
      name: current.name,
      type: current.type,
      host: current.host,
      port: current.port,
      scheme: current.scheme,
      path: current.path,
      jsonPath: current.jsonPath,
      wattsScale: current.wattsScale,
      channel: current.channel,
      entityId: current.entityId,
      nodeIds: current.nodeIds,
      enabled: current.enabled,
      secret: current.secret,
      notes: current.notes,
    };

    const secretProvided =
      Object.prototype.hasOwnProperty.call(patch, "secret") &&
      patch.secret !== undefined;

    for (const key of ALLOWED_POWER_METER_KEYS) {
      if (key === "id") continue;
      if (!Object.prototype.hasOwnProperty.call(patch, key)) continue;
      if (key === "secret") {
        if (patch.secret === undefined) continue;
        merged.secret =
          patch.secret === "" || patch.secret === null
            ? undefined
            : patch.secret;
        continue;
      }
      merged[key] = patch[key];
    }

    const updated = validatePowerMeterConfig(merged, {
      strictUnknownKeys: true,
    });

    const hadStoredSecret =
      typeof current.secret === "string" && current.secret.length > 0;
    if (hadStoredSecret && !secretProvided) {
      const prevType = current.type;
      const nextType = updated.type;
      const prevScheme = current.scheme ?? "http";
      const nextScheme = updated.scheme ?? "http";
      const prevHost = normalizeSshHost(current.host).toLowerCase();
      const nextHost = normalizeSshHost(updated.host).toLowerCase();
      const prevPort = effectivePowerMeterPort(current);
      const nextPort = effectivePowerMeterPort(updated);
      if (
        prevType !== nextType ||
        prevScheme !== nextScheme ||
        prevHost !== nextHost ||
        prevPort !== nextPort
      ) {
        throw new ConfigValidationError(
          'Changing type, scheme, host, or port on a power meter with a stored secret requires re-entering secret or explicitly clearing it (secret: null or "")',
        );
      }
    }

    const nextMeters = currentMeters.slice();
    nextMeters[idx] = updated;
    assertNoOverlappingEnabledMeterNodes(nextMeters);

    const nextConfig: AppConfig = {
      pollIntervalMs: this.config.pollIntervalMs,
      nodes: structuredClone(this.config.nodes),
      powerMeters: nextMeters,
    };

    this.commitConfig(nextConfig);
    return structuredClone(updated);
  }

  deletePowerMeter(id: string): boolean {
    this.assertWritable();
    const currentMeters = this.config.powerMeters ?? [];
    const idx = currentMeters.findIndex((m) => m.id === id);
    if (idx === -1) return false;

    const nextMeters = currentMeters.slice();
    nextMeters.splice(idx, 1);

    const nextConfig: AppConfig = {
      pollIntervalMs: this.config.pollIntervalMs,
      nodes: structuredClone(this.config.nodes),
      powerMeters: nextMeters,
    };

    this.commitConfig(nextConfig);
    return true;
  }

  removePowerMeter(id: string): boolean {
    return this.deletePowerMeter(id);
  }
}

export function getConfigDir(): string {
  return CONFIG_DIR;
}
