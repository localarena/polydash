import crypto from "node:crypto";
import type {
  PowerMeterConfig,
  PowerMeterSnapshot,
} from "../../shared/types.ts";
import { effectivePowerMeterPort, normalizeSshHost } from "../config.ts";

const DEFAULT_TIMEOUT_MS = 4000;
const DEFAULT_MEROSS_RETRY_DELAY_MS = 250;

const FORBIDDEN_PATH_SEGMENTS = new Set([
  "__proto__",
  "constructor",
  "prototype",
]);

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

function round3(n: number): number {
  return Math.round(n * 1000) / 1000;
}

function md5Hex(input: string): string {
  return crypto.createHash("md5").update(input, "utf8").digest("hex");
}

function toFiniteNumber(val: unknown): number | null {
  if (typeof val === "number") {
    return Number.isFinite(val) ? val : null;
  }
  if (typeof val === "string") {
    const trimmed = val.trim();
    if (!trimmed) return null;
    const parsed = Number(trimmed);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function formatUrlHost(host: string): string {
  const norm = normalizeSshHost(host);
  if (norm.includes(":") && !norm.startsWith("[")) {
    return `[${norm}]`;
  }
  return norm;
}

function buildOrigin(meter: PowerMeterConfig): string {
  const scheme = meter.scheme ?? "http";
  const urlHost = formatUrlHost(meter.host);
  const port = effectivePowerMeterPort(meter);
  const isDefaultSchemePort =
    (scheme === "http" && port === 80) || (scheme === "https" && port === 443);
  return isDefaultSchemePort
    ? `${scheme}://${urlHost}`
    : `${scheme}://${urlHost}:${port}`;
}

const MAX_ERROR_CAUSE_NODES = 16;

function extractErrorCauseCode(err: unknown): string | null {
  if (!err || typeof err !== "object") return null;
  const seen = new Set<unknown>();
  const queue: unknown[] = [(err as { cause?: unknown }).cause];
  while (queue.length > 0 && seen.size < MAX_ERROR_CAUSE_NODES) {
    const cur = queue.shift();
    if (!cur || typeof cur !== "object" || seen.has(cur)) continue;
    seen.add(cur);
    const rec = cur as {
      code?: unknown;
      cause?: unknown;
      errors?: unknown;
    };
    if (
      typeof rec.code === "string" &&
      /^[A-Z][A-Z0-9_]{1,39}$/.test(rec.code.trim())
    ) {
      return rec.code.trim();
    }
    if (Array.isArray(rec.errors)) {
      for (const nested of rec.errors.slice(0, 4)) {
        queue.push(nested);
      }
    }
    if (rec.cause !== undefined) {
      queue.push(rec.cause);
    }
  }
  return null;
}

function sanitizeErrorMessage(err: unknown, secret?: string): string {
  let msg =
    err instanceof Error
      ? err.message || err.name
      : typeof err === "string"
        ? err
        : String(err);
  const causeCode = extractErrorCauseCode(err);
  if (causeCode && !msg.toUpperCase().includes(causeCode)) {
    msg = `${msg} (${causeCode})`;
  }
  if (secret && secret.length > 0 && msg.includes(secret)) {
    msg = msg.split(secret).join("[REDACTED]");
  }
  return msg.replace(/[\x00-\x1f\x7f]/g, " ").trim().slice(0, 240);
}

function isTransientNetworkError(err: unknown): boolean {
  if (!err || typeof err !== "object") return false;
  const e = err as {
    name?: unknown;
    code?: unknown;
    message?: unknown;
    cause?: { code?: unknown; message?: unknown } | undefined;
  };
  const parts = [
    typeof e.name === "string" ? e.name : "",
    typeof e.code === "string" ? e.code : "",
    typeof e.message === "string" ? e.message : "",
    typeof e.cause?.code === "string" ? e.cause.code : "",
    typeof e.cause?.message === "string" ? e.cause.message : "",
  ]
    .join(" ")
    .toUpperCase();
  return (
    parts.includes("ECONNRESET") ||
    parts.includes("UND_ERR_SOCKET") ||
    parts.includes("EPIPE") ||
    parts.includes("SOCKET HANG UP") ||
    parts.includes("OTHER SIDE CLOSED") ||
    parts.includes("EMPTY REPLY") ||
    parts.includes("FETCH FAILED")
  );
}

function sleepMs(ms: number): Promise<void> {
  if (ms <= 0) return Promise.resolve();
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export function computeMeterOverhead(
  watts: number | null,
  sensorPowerW: number | null,
): number | null {
  if (
    watts === null ||
    sensorPowerW === null ||
    !Number.isFinite(watts) ||
    !Number.isFinite(sensorPowerW)
  ) {
    return null;
  }
  return Math.max(0, round1(watts - sensorPowerW));
}

export interface MerossRequestBody {
  header: {
    from: string;
    messageId: string;
    method: "GET";
    namespace: string;
    payloadVersion: 1;
    timestamp: number;
    sign: string;
    triggerSrc: "polydash";
  };
  payload: Record<string, unknown>;
}

export function buildMerossRequest(
  meter: PowerMeterConfig,
  namespace: string,
  opts?: { nowSec?: number; messageId?: string },
): MerossRequestBody {
  const scheme = meter.scheme ?? "http";
  const urlHost = formatUrlHost(meter.host);
  const messageId = opts?.messageId ?? crypto.randomBytes(16).toString("hex");
  const timestamp = opts?.nowSec ?? Math.floor(Date.now() / 1000);
  const sign = md5Hex(`${messageId}${meter.secret ?? ""}${timestamp}`);
  const payload: Record<string, unknown> =
    meter.channel !== undefined && meter.channel > 0
      ? { channel: meter.channel }
      : {};
  return {
    header: {
      from: `${scheme}://${urlHost}/config`,
      messageId,
      method: "GET",
      namespace,
      payloadVersion: 1,
      timestamp,
      sign,
      triggerSrc: "polydash",
    },
    payload,
  };
}

function parseMerossElectricityRecord(
  raw: unknown,
  channel: number,
): { watts: number; voltageV: number | null; currentA: number | null } | null {
  let entry: Record<string, unknown> | null = null;
  if (Array.isArray(raw)) {
    const matched = raw.find(
      (item) =>
        item &&
        typeof item === "object" &&
        toFiniteNumber((item as Record<string, unknown>).channel) === channel,
    );
    const chosen = matched ?? (channel === 0 ? raw[0] : undefined);
    if (chosen && typeof chosen === "object" && !Array.isArray(chosen)) {
      entry = chosen as Record<string, unknown>;
    }
  } else if (raw && typeof raw === "object") {
    entry = raw as Record<string, unknown>;
  }
  if (!entry) return null;

  const rawPower = toFiniteNumber(entry.power);
  if (rawPower === null) return null;

  const rawVoltage = toFiniteNumber(entry.voltage);
  const rawCurrent = toFiniteNumber(entry.current);

  const watts = round1(rawPower / 1000);
  const voltageV =
    rawVoltage !== null
      ? round1(rawVoltage > 10_000 ? rawVoltage / 1000 : rawVoltage / 10)
      : null;
  const currentA = rawCurrent !== null ? round3(rawCurrent / 1000) : null;
  return { watts, voltageV, currentA };
}

function makeBaseSnapshot(
  meter: PowerMeterConfig,
  status: PowerMeterSnapshot["status"],
  pollLatencyMs: number | null,
  observedAt: number | null,
  error: string | null,
  readings?: {
    watts?: number | null;
    voltageV?: number | null;
    currentA?: number | null;
    energyKwh?: number | null;
  },
): PowerMeterSnapshot {
  const snap: PowerMeterSnapshot = {
    id: meter.id,
    name: meter.name,
    type: meter.type,
    host: meter.host,
    nodeIds: meter.nodeIds.slice(),
    status,
    scope: "wall-ac",
    watts: readings?.watts ?? null,
    voltageV: readings?.voltageV ?? null,
    currentA: readings?.currentA ?? null,
    sensorPowerW: null,
    overheadW: null,
    observedAt,
    pollLatencyMs,
    error,
  };
  if (readings?.energyKwh !== undefined) {
    snap.energyKwh = readings.energyKwh;
  }
  return snap;
}

async function fetchMerossNamespace(
  url: string,
  meter: PowerMeterConfig,
  namespace: string,
  fetchImpl: typeof fetch,
  timeoutMs: number,
  retryDelayMs: number,
): Promise<Record<string, unknown>> {
  let lastErr: unknown = null;
  for (let attempt = 0; attempt < 2; attempt++) {
    const body = buildMerossRequest(meter, namespace);
    try {
      const res = await fetchImpl(url, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Connection: "close",
        },
        body: JSON.stringify(body),
        redirect: "error",
        signal: AbortSignal.timeout(timeoutMs),
      });
      const text = await res.text();
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      if (!text.trim()) {
        throw new Error("Empty reply from Meross plug");
      }
      const parsed = JSON.parse(text) as unknown;
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error("Invalid JSON response from Meross plug");
      }
      return parsed as Record<string, unknown>;
    } catch (err) {
      lastErr = err;
      if (attempt === 0 && isTransientNetworkError(err)) {
        await sleepMs(retryDelayMs);
        continue;
      }
      throw err;
    }
  }
  throw lastErr;
}

async function pollMerossLan(
  meter: PowerMeterConfig,
  fetchImpl: typeof fetch,
  timeoutMs: number,
  retryDelayMs: number,
  startedAt: number,
): Promise<PowerMeterSnapshot> {
  const origin = buildOrigin(meter);
  const reqPath = meter.path ?? "/config";
  const url = `${origin}${reqPath}`;
  const channel = meter.channel ?? 0;

  const data = await fetchMerossNamespace(
    url,
    meter,
    "Appliance.Control.Electricity",
    fetchImpl,
    timeoutMs,
    retryDelayMs,
  );
  const now = Date.now();
  const latency = Math.max(0, now - startedAt);
  const payload =
    data.payload && typeof data.payload === "object" && !Array.isArray(data.payload)
      ? (data.payload as Record<string, unknown>)
      : {};

  const errObj =
    payload.error && typeof payload.error === "object"
      ? (payload.error as Record<string, unknown>)
      : null;
  if (errObj) {
    const code = toFiniteNumber(errObj.code);
    if (code === 5001) {
      return makeBaseSnapshot(
        meter,
        "degraded",
        latency,
        now,
        "Meross authentication failed (sign error 5001 — check local key)",
      );
    }
    const detail =
      typeof errObj.detail === "string" && errObj.detail.trim()
        ? `: ${errObj.detail.trim().slice(0, 80)}`
        : "";
    return makeBaseSnapshot(
      meter,
      "degraded",
      latency,
      now,
      `Meross plug error${code !== null ? ` ${code}` : ""}${detail}`,
    );
  }

  let parsed = parseMerossElectricityRecord(payload.electricity, channel);
  if (!parsed) {
    // Fallback once to Appliance.Control.ElectricityX (newer multi-channel / Matter-era firmware)
    const fallbackData = await fetchMerossNamespace(
      url,
      meter,
      "Appliance.Control.ElectricityX",
      fetchImpl,
      timeoutMs,
      retryDelayMs,
    );
    const fbNow = Date.now();
    const fbLatency = Math.max(0, fbNow - startedAt);
    const fbPayload =
      fallbackData.payload &&
      typeof fallbackData.payload === "object" &&
      !Array.isArray(fallbackData.payload)
        ? (fallbackData.payload as Record<string, unknown>)
        : {};
    const fbErr =
      fbPayload.error && typeof fbPayload.error === "object"
        ? (fbPayload.error as Record<string, unknown>)
        : null;
    if (fbErr) {
      const code = toFiniteNumber(fbErr.code);
      if (code === 5001) {
        return makeBaseSnapshot(
          meter,
          "degraded",
          fbLatency,
          fbNow,
          "Meross authentication failed (sign error 5001 — check local key)",
        );
      }
      return makeBaseSnapshot(
        meter,
        "degraded",
        fbLatency,
        fbNow,
        `Meross plug error${code !== null ? ` ${code}` : ""}`,
      );
    }
    parsed = parseMerossElectricityRecord(fbPayload.electricity, channel);
    if (!parsed) {
      return makeBaseSnapshot(
        meter,
        "degraded",
        fbLatency,
        fbNow,
        "Meross response missing electricity power reading",
      );
    }
    const scaledWatts =
      meter.wattsScale !== undefined
        ? round1(parsed.watts * meter.wattsScale)
        : parsed.watts;
    return makeBaseSnapshot(meter, "online", fbLatency, fbNow, null, {
      watts: scaledWatts >= 0 ? scaledWatts : 0,
      voltageV: parsed.voltageV,
      currentA: parsed.currentA,
    });
  }

  const scaledWatts =
    meter.wattsScale !== undefined
      ? round1(parsed.watts * meter.wattsScale)
      : parsed.watts;
  return makeBaseSnapshot(meter, "online", latency, now, null, {
    watts: scaledWatts >= 0 ? scaledWatts : 0,
    voltageV: parsed.voltageV,
    currentA: parsed.currentA,
  });
}

async function fetchJsonGet(
  url: string,
  fetchImpl: typeof fetch,
  timeoutMs: number,
  secret?: string,
): Promise<
  | { ok: true; data: unknown }
  | { ok: false; status: number; authError: boolean }
> {
  const headers: Record<string, string> = {
    Accept: "application/json",
  };
  if (secret) {
    headers.Authorization = `Bearer ${secret}`;
  }
  const res = await fetchImpl(url, {
    method: "GET",
    headers,
    redirect: "error",
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (res.status === 401 || res.status === 403) {
    return { ok: false, status: res.status, authError: true };
  }
  if (!res.ok) {
    return { ok: false, status: res.status, authError: false };
  }
  const data = (await res.json()) as unknown;
  return { ok: true, data };
}

async function pollShellyGen2(
  meter: PowerMeterConfig,
  fetchImpl: typeof fetch,
  timeoutMs: number,
  startedAt: number,
): Promise<PowerMeterSnapshot> {
  const origin = buildOrigin(meter);
  const channel = meter.channel ?? 0;
  const reqPath = meter.path ?? `/rpc/Switch.GetStatus?id=${channel}`;
  const res = await fetchJsonGet(
    `${origin}${reqPath}`,
    fetchImpl,
    timeoutMs,
    meter.secret,
  );
  const now = Date.now();
  const latency = Math.max(0, now - startedAt);
  if (!res.ok) {
    return makeBaseSnapshot(
      meter,
      res.authError ? "degraded" : "offline",
      latency,
      res.authError ? now : null,
      res.authError
        ? `Shelly authentication failed (HTTP ${res.status})`
        : `Shelly HTTP ${res.status}`,
    );
  }
  if (!res.data || typeof res.data !== "object" || Array.isArray(res.data)) {
    return makeBaseSnapshot(
      meter,
      "degraded",
      latency,
      now,
      "Shelly response was not a JSON object",
    );
  }
  const obj = res.data as Record<string, unknown>;
  const rawPower =
    toFiniteNumber(obj.apower) ?? toFiniteNumber(obj.act_power);
  if (rawPower === null) {
    return makeBaseSnapshot(
      meter,
      "degraded",
      latency,
      now,
      "Shelly response missing apower / act_power field",
    );
  }
  const watts = round1(rawPower * (meter.wattsScale ?? 1));
  const rawVoltage = toFiniteNumber(obj.voltage);
  const rawCurrent = toFiniteNumber(obj.current);
  const aenergy =
    obj.aenergy && typeof obj.aenergy === "object"
      ? (obj.aenergy as Record<string, unknown>)
      : null;
  const rawWh =
    toFiniteNumber(aenergy?.total) ?? toFiniteNumber(obj.total_act_energy);
  return makeBaseSnapshot(meter, "online", latency, now, null, {
    watts: watts >= 0 ? watts : 0,
    voltageV: rawVoltage !== null ? round1(rawVoltage) : null,
    currentA: rawCurrent !== null ? round3(rawCurrent) : null,
    energyKwh: rawWh !== null ? round3(rawWh / 1000) : null,
  });
}

function extractTasmotaMetric(val: unknown, channel: number): number | null {
  if (Array.isArray(val)) {
    return toFiniteNumber(val[channel] ?? (channel === 0 ? val[0] : null));
  }
  return toFiniteNumber(val);
}

async function pollTasmota(
  meter: PowerMeterConfig,
  fetchImpl: typeof fetch,
  timeoutMs: number,
  startedAt: number,
): Promise<PowerMeterSnapshot> {
  const origin = buildOrigin(meter);
  const reqPath = meter.path ?? "/cm?cmnd=Status%208";
  const res = await fetchJsonGet(
    `${origin}${reqPath}`,
    fetchImpl,
    timeoutMs,
    meter.secret,
  );
  const now = Date.now();
  const latency = Math.max(0, now - startedAt);
  if (!res.ok) {
    return makeBaseSnapshot(
      meter,
      res.authError ? "degraded" : "offline",
      latency,
      res.authError ? now : null,
      res.authError
        ? `Tasmota authentication failed (HTTP ${res.status})`
        : `Tasmota HTTP ${res.status}`,
    );
  }
  const root =
    res.data && typeof res.data === "object" && !Array.isArray(res.data)
      ? (res.data as Record<string, unknown>)
      : null;
  const statusSns =
    root?.StatusSNS &&
    typeof root.StatusSNS === "object" &&
    !Array.isArray(root.StatusSNS)
      ? (root.StatusSNS as Record<string, unknown>)
      : null;
  const energy =
    statusSns?.ENERGY &&
    typeof statusSns.ENERGY === "object" &&
    !Array.isArray(statusSns.ENERGY)
      ? (statusSns.ENERGY as Record<string, unknown>)
      : null;
  if (!energy) {
    return makeBaseSnapshot(
      meter,
      "degraded",
      latency,
      now,
      "Tasmota response missing StatusSNS.ENERGY",
    );
  }
  const channel = meter.channel ?? 0;
  const rawPower = extractTasmotaMetric(energy.Power, channel);
  if (rawPower === null) {
    return makeBaseSnapshot(
      meter,
      "degraded",
      latency,
      now,
      "Tasmota response missing StatusSNS.ENERGY.Power",
    );
  }
  const watts = round1(rawPower * (meter.wattsScale ?? 1));
  const rawVoltage = extractTasmotaMetric(energy.Voltage, channel);
  const rawCurrent = extractTasmotaMetric(energy.Current, channel);
  const rawTotal = extractTasmotaMetric(energy.Total, channel);
  return makeBaseSnapshot(meter, "online", latency, now, null, {
    watts: watts >= 0 ? watts : 0,
    voltageV: rawVoltage !== null ? round1(rawVoltage) : null,
    currentA: rawCurrent !== null ? round3(rawCurrent) : null,
    energyKwh: rawTotal !== null ? round3(rawTotal) : null,
  });
}

async function pollHomeAssistant(
  meter: PowerMeterConfig,
  fetchImpl: typeof fetch,
  timeoutMs: number,
  startedAt: number,
): Promise<PowerMeterSnapshot> {
  if (!meter.path) {
    const rawEntityId = (meter.entityId ?? "").trim();
    if (
      !rawEntityId ||
      rawEntityId === "." ||
      rawEntityId === ".." ||
      rawEntityId.includes("..") ||
      rawEntityId.includes("/") ||
      rawEntityId.includes("\\")
    ) {
      return makeBaseSnapshot(
        meter,
        "degraded",
        0,
        Date.now(),
        "Invalid Home Assistant entityId",
      );
    }
  }
  const origin = buildOrigin(meter);
  const reqPath =
    meter.path ?? `/api/states/${encodeURIComponent(meter.entityId ?? "")}`;
  const res = await fetchJsonGet(
    `${origin}${reqPath}`,
    fetchImpl,
    timeoutMs,
    meter.secret,
  );
  const now = Date.now();
  const latency = Math.max(0, now - startedAt);
  if (!res.ok) {
    return makeBaseSnapshot(
      meter,
      res.authError ? "degraded" : "offline",
      latency,
      res.authError ? now : null,
      res.authError
        ? `Home Assistant authentication failed (HTTP ${res.status})`
        : `Home Assistant HTTP ${res.status}`,
    );
  }
  if (!res.data || typeof res.data !== "object" || Array.isArray(res.data)) {
    return makeBaseSnapshot(
      meter,
      "degraded",
      latency,
      now,
      "Home Assistant response was not a JSON object",
    );
  }
  const obj = res.data as Record<string, unknown>;
  const rawState = toFiniteNumber(obj.state);
  if (rawState === null) {
    const stateLabel =
      typeof obj.state === "string" ? obj.state.slice(0, 32) : "non-numeric";
    return makeBaseSnapshot(
      meter,
      "degraded",
      latency,
      now,
      `Home Assistant entity state is unavailable (${stateLabel})`,
    );
  }
  const attrs =
    obj.attributes &&
    typeof obj.attributes === "object" &&
    !Array.isArray(obj.attributes)
      ? (obj.attributes as Record<string, unknown>)
      : {};
  let wattsValue: number;
  if (meter.wattsScale !== undefined) {
    wattsValue = rawState * meter.wattsScale;
  } else {
    const unit =
      typeof attrs.unit_of_measurement === "string"
        ? attrs.unit_of_measurement.trim()
        : "";
    if (unit === "kW" || unit === "kw") {
      wattsValue = rawState * 1000;
    } else if (unit === "mW") {
      wattsValue = rawState / 1000;
    } else {
      wattsValue = rawState;
    }
  }
  const watts = round1(wattsValue);
  return makeBaseSnapshot(meter, "online", latency, now, null, {
    watts: watts >= 0 ? watts : 0,
    voltageV: null,
    currentA: null,
  });
}

export function resolveSafeJsonPath(
  root: unknown,
  dotPath: string,
): { ok: true; value: unknown } | { ok: false; error: string } {
  const trimmed = dotPath.trim();
  if (!trimmed || trimmed.startsWith(".") || trimmed.endsWith(".")) {
    return { ok: false, error: "Invalid jsonPath: empty segment" };
  }
  const segments = trimmed.split(".");
  for (const seg of segments) {
    if (!seg) {
      return { ok: false, error: "Invalid jsonPath: empty segment" };
    }
    if (FORBIDDEN_PATH_SEGMENTS.has(seg)) {
      return {
        ok: false,
        error: `Invalid jsonPath: forbidden property segment '${seg}'`,
      };
    }
  }
  let cur: unknown = root;
  for (const seg of segments) {
    if (cur === null || cur === undefined || typeof cur !== "object") {
      return { ok: false, error: `jsonPath '${trimmed}' not found` };
    }
    if (Array.isArray(cur)) {
      if (!/^\d+$/.test(seg)) {
        return { ok: false, error: `jsonPath '${trimmed}' expected array index` };
      }
      const idx = Number(seg);
      if (idx < 0 || idx >= cur.length) {
        return { ok: false, error: `jsonPath '${trimmed}' index out of range` };
      }
      cur = cur[idx];
    } else {
      if (!Object.prototype.hasOwnProperty.call(cur, seg)) {
        return { ok: false, error: `jsonPath '${trimmed}' not found` };
      }
      cur = (cur as Record<string, unknown>)[seg];
    }
  }
  return { ok: true, value: cur };
}

async function pollHttpJson(
  meter: PowerMeterConfig,
  fetchImpl: typeof fetch,
  timeoutMs: number,
  startedAt: number,
): Promise<PowerMeterSnapshot> {
  const jsonPath = meter.jsonPath ?? "power";
  // Validate path segments before even issuing the HTTP request
  const pathCheck = jsonPath
    .trim()
    .split(".")
    .find((seg) => !seg || FORBIDDEN_PATH_SEGMENTS.has(seg));
  if (pathCheck !== undefined) {
    const now = Date.now();
    return makeBaseSnapshot(
      meter,
      "degraded",
      0,
      now,
      `Invalid jsonPath: forbidden or empty property segment`,
    );
  }

  const origin = buildOrigin(meter);
  const reqPath = meter.path ?? "/";
  const res = await fetchJsonGet(
    `${origin}${reqPath}`,
    fetchImpl,
    timeoutMs,
    meter.secret,
  );
  const now = Date.now();
  const latency = Math.max(0, now - startedAt);
  if (!res.ok) {
    return makeBaseSnapshot(
      meter,
      res.authError ? "degraded" : "offline",
      latency,
      res.authError ? now : null,
      res.authError
        ? `HTTP JSON meter authentication failed (HTTP ${res.status})`
        : `HTTP JSON meter HTTP ${res.status}`,
    );
  }

  const extracted = resolveSafeJsonPath(res.data, jsonPath);
  if (!extracted.ok) {
    return makeBaseSnapshot(meter, "degraded", latency, now, extracted.error);
  }
  const rawPower = toFiniteNumber(extracted.value);
  if (rawPower === null) {
    return makeBaseSnapshot(
      meter,
      "degraded",
      latency,
      now,
      `jsonPath '${jsonPath}' did not resolve to a numeric value`,
    );
  }
  const watts = round1(rawPower * (meter.wattsScale ?? 1));
  return makeBaseSnapshot(meter, "online", latency, now, null, {
    watts: watts >= 0 ? watts : 0,
    voltageV: null,
    currentA: null,
  });
}

export interface PollPowerMeterOptions {
  fetchImpl?: typeof fetch;
  timeoutMs?: number;
  retryDelayMs?: number;
}

export async function pollPowerMeter(
  meter: PowerMeterConfig,
  opts?: PollPowerMeterOptions,
): Promise<PowerMeterSnapshot> {
  const fetchImpl = opts?.fetchImpl ?? globalThis.fetch;
  const timeoutMs = opts?.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const retryDelayMs = opts?.retryDelayMs ?? DEFAULT_MEROSS_RETRY_DELAY_MS;
  const startedAt = Date.now();

  try {
    switch (meter.type) {
      case "meross-lan":
        return await pollMerossLan(
          meter,
          fetchImpl,
          timeoutMs,
          retryDelayMs,
          startedAt,
        );
      case "shelly-gen2":
        return await pollShellyGen2(meter, fetchImpl, timeoutMs, startedAt);
      case "tasmota":
        return await pollTasmota(meter, fetchImpl, timeoutMs, startedAt);
      case "home-assistant":
        return await pollHomeAssistant(meter, fetchImpl, timeoutMs, startedAt);
      case "http-json":
        return await pollHttpJson(meter, fetchImpl, timeoutMs, startedAt);
      default: {
        const now = Date.now();
        return makeBaseSnapshot(
          meter,
          "degraded",
          0,
          now,
          `Unsupported power meter type '${String(meter.type)}'`,
        );
      }
    }
  } catch (err) {
    const latency = Math.max(0, Date.now() - startedAt);
    return makeBaseSnapshot(
      meter,
      "offline",
      latency,
      null,
      sanitizeErrorMessage(err, meter.secret),
    );
  }
}

export { round2 };
