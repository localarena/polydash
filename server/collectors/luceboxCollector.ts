import net from "node:net";
import type {
  EngineSnapshot,
  ListeningPort,
  NodeConfig,
  NodeSnapshot,
  NodeStaticInfo,
  UnavailableMetric,
} from "../../shared/types.ts";
import { makeUnsupportedStorageObservation } from "../../shared/storage.ts";
import { classifyDestinationHost, isPlainObject } from "../config.ts";
import type { NodeCollector } from "./collectorInterface.ts";
import {
  evaluateLuceboxApiOutcome,
  parseLucebox,
} from "./engineProbe.ts";
import {
  directHttpGet,
  formatHostForUrl,
  HostBackoff,
  type HttpProbeResponse,
} from "./ssh.ts";

export const DEFAULT_LUCEBOX_API_PORT = 8081;
export const DEFAULT_LUCEBOX_WEBUI_PORT = 7744;

const POLL_TIMEOUT_MS = 4000;
const GiB = 1024 ** 3;

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

function round3(n: number): number {
  return Math.round(n * 1000) / 1000;
}

function finiteNumber(val: unknown): number | null {
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

export type LuceboxHttpGetFn = (
  host: string,
  port: number,
  urlPath: string,
  timeoutMs?: number,
  headers?: Record<string, string>,
  signal?: AbortSignal,
) => Promise<HttpProbeResponse | null>;

export interface LuceboxCollectorOptions {
  httpGet?: LuceboxHttpGetFn;
}

const LUCEBOX_UNAVAILABLE_METRICS: UnavailableMetric[] = [
  {
    metric: "gpu",
    reason: "Not exposed by LuceBox HTTP-only appliance API",
  },
  {
    metric: "memory",
    reason: "Not exposed by LuceBox HTTP-only appliance API",
  },
  {
    metric: "cpu",
    reason: "Not exposed by LuceBox HTTP-only appliance API",
  },
  {
    metric: "thermals",
    reason: "Not exposed by LuceBox HTTP-only appliance API",
  },
  {
    metric: "power",
    reason: "Not exposed by LuceBox HTTP-only appliance API",
  },
  {
    metric: "storage",
    reason: "Not exposed by LuceBox HTTP-only appliance API",
  },
  {
    metric: "fans",
    reason: "Not exposed by LuceBox HTTP-only appliance API",
  },
  {
    metric: "rdma",
    reason: "Not exposed by LuceBox HTTP-only appliance API",
  },
  {
    metric: "engine.telemetry",
    reason:
      "LuceBox API exposes /health, /v1/models, /v1/lucebox/thermal, and /v1/residency only (no KV-cache or token counters)",
  },
];

function isTailscaleCgnatIp(ip: string): boolean {
  if (net.isIP(ip) !== 4) return false;
  const parts = ip.split(".").map(Number);
  return parts.length === 4 && parts[0] === 100 && parts[1] >= 64 && parts[1] <= 127;
}

function detectIpsFromConfig(cfg: NodeConfig): {
  lanIp: string | null;
  tailscaleIp: string | null;
} {
  let lanIp = cfg.lanIp?.trim() || null;
  let tailscaleIp = cfg.tailscaleIp?.trim() || null;
  const host = cfg.host.trim();
  const hostDest = classifyDestinationHost(host);
  if (net.isIP(hostDest.canonical) !== 0 && hostDest.isReachableDestination) {
    if (isTailscaleCgnatIp(hostDest.canonical)) {
      if (!tailscaleIp) tailscaleIp = hostDest.canonical;
    } else if (!lanIp) {
      lanIp = hostDest.canonical;
    }
  }
  return { lanIp, tailscaleIp };
}

function resolveProbeHost(cfg: NodeConfig): string {
  return cfg.host.trim();
}

function buildUrl(host: string, port: number): string | null {
  const trimmed = host.trim();
  if (!trimmed) return null;
  let hostPart: string;
  try {
    hostPart = formatHostForUrl(trimmed);
  } catch {
    hostPart =
      trimmed.includes(":") && !trimmed.startsWith("[")
        ? `[${trimmed}]`
        : trimmed;
  }
  return `http://${hostPart}:${port}`;
}

function safeJsonObject(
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

function isTargetChanged(a: NodeConfig, b: NodeConfig): boolean {
  return (
    a.platform !== b.platform ||
    a.host !== b.host ||
    a.connection !== b.connection ||
    (a.apiPort ?? DEFAULT_LUCEBOX_API_PORT) !==
      (b.apiPort ?? DEFAULT_LUCEBOX_API_PORT) ||
    (a.webUiPort ?? DEFAULT_LUCEBOX_WEBUI_PORT) !==
      (b.webUiPort ?? DEFAULT_LUCEBOX_WEBUI_PORT) ||
    (a.apiKey ?? "") !== (b.apiKey ?? "")
  );
}

/**
 * HTTP-only telemetry collector for LuceBox hardware appliances.
 * Strictly uses HTTP `GET` (LuceBox returns `501` on `HEAD`/`OPTIONS`):
 * - `GET http://<host>:<apiPort>/health` (Bearer auth when `apiKey` configured)
 * - `GET http://<host>:<apiPort>/v1/models` (Bearer auth when `apiKey` configured)
 * - `GET http://<host>:<webUiPort>/health` (unauthenticated liveness check)
 *
 * Emits honest `null`s for unavailable hardware/engine metrics and NEVER logs
 * or exposes `apiKey` in snapshots, errors, or `extra`.
 */
export class LuceboxCollector implements NodeCollector {
  private config: NodeConfig;
  private configGen = 0;
  private readonly httpGet: LuceboxHttpGetFn;
  private readonly customHttpGet: boolean;
  private backoff = new HostBackoff();
  private sampleSeq = 0;
  private lastSnapshot: NodeSnapshot;
  private inFlightAbort: AbortController | null = null;
  private disposed = false;

  constructor(
    config: NodeConfig,
    httpGetOrOptions?: LuceboxHttpGetFn | LuceboxCollectorOptions,
  ) {
    this.config = structuredClone(config);
    if (typeof httpGetOrOptions === "function") {
      this.httpGet = httpGetOrOptions;
      this.customHttpGet = true;
    } else if (httpGetOrOptions?.httpGet) {
      this.httpGet = httpGetOrOptions.httpGet;
      this.customHttpGet = true;
    } else {
      this.httpGet = directHttpGet;
      this.customHttpGet = false;
    }
    this.lastSnapshot = this.makeInitialSnapshot(this.config);
  }

  get nodeId(): string {
    return this.config.id;
  }

  private buildStaticInfo(cfg: NodeConfig): NodeStaticInfo {
    const { lanIp, tailscaleIp } = detectIpsFromConfig(cfg);
    return {
      hostname: cfg.host,
      os: "LuceBox Appliance (HTTP API)",
      kernel: null,
      arch: "lucebox",
      chipLabel: "LuceBox",
      cpuModel: null,
      cpuCores: null,
      gpuModel: null,
      gpuCoreCount: null,
      tflopsFp16: null,
      driverVersion: null,
      cudaVersion: null,
      lanIp,
      tailscaleIp,
      ringIp: cfg.ringIp ?? null,
      totalMemoryBytes: null,
    };
  }

  private resolveWebUiUrl(cfg: NodeConfig): string | null {
    const webUiPort = cfg.webUiPort ?? DEFAULT_LUCEBOX_WEBUI_PORT;
    return buildUrl(resolveProbeHost(cfg), webUiPort);
  }

  private makeInitialSnapshot(cfg: NodeConfig): NodeSnapshot {
    return {
      id: cfg.id,
      name: cfg.name,
      platform: cfg.platform,
      host: cfg.host,
      webUiUrl: this.resolveWebUiUrl(cfg),
      status: "offline",
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      lastSeenTs: null,
      sampleSeq: 0,
      observedAt: null,
      stale: false,
      initializing: true,
      collectorSource: "unknown",
      pollLatencyMs: null,
      error: "Initializing...",
      uptimeSec: null,
      staticInfo: this.buildStaticInfo(cfg),
      gpu: null,
      memory: null,
      cpu: null,
      ane: null,
      thermals: null,
      storage: [],
      storageObservation: makeUnsupportedStorageObservation(),
      diskIo: [],
      network: [],
      rdma: [],
      engines: [],
      containers: [],
      dockerStatus: null,
      listeningPorts: [],
      alerts: [],
      unavailable: LUCEBOX_UNAVAILABLE_METRICS.map((u) => ({ ...u })),
      recentHistory: [],
    };
  }

  private abortInFlight(): void {
    if (this.inFlightAbort) {
      this.inFlightAbort.abort();
      this.inFlightAbort = null;
    }
  }

  updateConfig(config: NodeConfig): void {
    const nextCfg = structuredClone(config);
    const { scanModelCaches: _ps, modelDirs: _pm, ...prevHw } = this.config;
    const { scanModelCaches: _ns, modelDirs: _nm, ...nextHw } = nextCfg;
    if (JSON.stringify(prevHw) === JSON.stringify(nextHw)) {
      this.config = nextCfg;
      return;
    }
    const changed = isTargetChanged(this.config, nextCfg);
    this.config = nextCfg;
    this.configGen += 1;

    if (changed) {
      this.abortInFlight();
      this.backoff = new HostBackoff();
      this.lastSnapshot = this.makeInitialSnapshot(nextCfg);
    } else {
      this.lastSnapshot = {
        ...this.lastSnapshot,
        name: nextCfg.name,
        host: nextCfg.host,
        platform: nextCfg.platform,
        webUiUrl: this.resolveWebUiUrl(nextCfg),
        staticInfo: this.buildStaticInfo(nextCfg),
      };
    }
  }

  getLastSnapshot(): NodeSnapshot {
    return this.lastSnapshot;
  }

  dispose(): void {
    this.disposed = true;
    this.configGen += 1;
    this.abortInFlight();
  }

  async poll(): Promise<NodeSnapshot> {
    if (this.disposed) {
      return this.lastSnapshot;
    }
    if (!this.customHttpGet && !this.backoff.canAttempt()) {
      return this.lastSnapshot;
    }

    const cfg = { ...this.config };
    const pollGen = this.configGen;
    const probeHost = resolveProbeHost(cfg);
    const probeDest = classifyDestinationHost(probeHost);
    const apiPort = cfg.apiPort ?? DEFAULT_LUCEBOX_API_PORT;
    const webUiPort = cfg.webUiPort ?? DEFAULT_LUCEBOX_WEBUI_PORT;
    const webUiUrl = buildUrl(probeHost, webUiPort);
    const endpoint = buildUrl(probeHost, apiPort);

    this.abortInFlight();
    const ac = new AbortController();
    this.inFlightAbort = ac;

    const authHeaders =
      typeof cfg.apiKey === "string" && cfg.apiKey.length > 0
        ? { Authorization: `Bearer ${cfg.apiKey}` }
        : undefined;

    const startMs = Date.now();
    let healthRes: HttpProbeResponse | null = null;
    let modelsRes: HttpProbeResponse | null = null;
    let webUiRes: HttpProbeResponse | null = null;
    let thermalRes: HttpProbeResponse | null = null;
    let residencyRes: HttpProbeResponse | null = null;
    let outcome = evaluateLuceboxApiOutcome({});

    try {
      [healthRes, modelsRes, webUiRes] = await Promise.all([
        this.httpGet(
          probeHost,
          apiPort,
          "/health",
          POLL_TIMEOUT_MS,
          authHeaders,
          ac.signal,
        ).catch(() => null),
        this.httpGet(
          probeHost,
          apiPort,
          "/v1/models",
          POLL_TIMEOUT_MS,
          authHeaders,
          ac.signal,
        ).catch(() => null),
        this.httpGet(
          probeHost,
          webUiPort,
          "/health",
          POLL_TIMEOUT_MS,
          undefined,
          ac.signal,
        ).catch(() => null),
      ]);

      if (this.disposed || this.configGen !== pollGen) {
        return this.lastSnapshot;
      }

      // P1-1: Single validated outcome shared across polling, parser, and reachability.
      // Suppress optional /v1/lucebox/thermal & /v1/residency whenever /health OR /v1/models fails.
      outcome = evaluateLuceboxApiOutcome({ healthRes, modelsRes });

      if (outcome.apiOk) {
        [thermalRes, residencyRes] = await Promise.all([
          this.httpGet(
            probeHost,
            apiPort,
            "/v1/lucebox/thermal",
            POLL_TIMEOUT_MS,
            authHeaders,
            ac.signal,
          ).catch(() => null),
          this.httpGet(
            probeHost,
            apiPort,
            "/v1/residency",
            POLL_TIMEOUT_MS,
            authHeaders,
            ac.signal,
          ).catch(() => null),
        ]);
      }
    } finally {
      if (this.inFlightAbort === ac) {
        this.inFlightAbort = null;
      }
    }

    if (this.disposed || this.configGen !== pollGen) {
      return this.lastSnapshot;
    }

    const now = Date.now();
    const latencyMs = Math.max(1, now - startMs);

    // P1-1: webUiReachable is true ONLY when :7744/health returned HTTP 200 {"ok":true}
    const webUiJson =
      webUiRes && webUiRes.status === 200 ? safeJsonObject(webUiRes) : null;
    const webUiReachable = Boolean(webUiJson && webUiJson.ok === true);

    const apiResponded = outcome.apiResponded;
    const webUiResponded = Boolean(webUiRes);
    const anyResponded = apiResponded || webUiResponded;

    let status: NodeSnapshot["status"];
    let error: string | null = null;

    if (outcome.apiOk) {
      status = "online";
      error = null;
    } else if (outcome.authStatusCode === 401) {
      status = "degraded";
      error = authHeaders
        ? `LuceBox API (:${apiPort}) rejected API key (HTTP 401)`
        : `LuceBox API (:${apiPort}) requires an API key (HTTP 401)`;
    } else if (outcome.authStatusCode === 403) {
      status = "degraded";
      error = authHeaders
        ? `LuceBox API (:${apiPort}) denied access for API key (HTTP 403)`
        : `LuceBox API (:${apiPort}) denied access (HTTP 403)`;
    } else if (webUiReachable && !apiResponded) {
      status = "degraded";
      error = `LuceBox Management UI (:${webUiPort}) is reachable, but inference API (:${apiPort}) did not respond`;
    } else if (apiResponded) {
      status = "degraded";
      if (outcome.failureReason === "health_http_error") {
        error = `LuceBox API (:${apiPort}) /health returned HTTP ${outcome.healthStatus}`;
      } else if (outcome.failureReason === "models_http_error") {
        error = `LuceBox API (:${apiPort}) /v1/models returned HTTP ${outcome.modelsStatus}`;
      } else if (outcome.failureReason === "health_invalid") {
        error = `LuceBox API (:${apiPort}) /health reported unhealthy or unrecognized response${outcome.healthStatus !== null ? ` (HTTP ${outcome.healthStatus})` : ""}`;
      } else if (outcome.failureReason === "models_invalid") {
        error = `LuceBox API (:${apiPort}) /v1/models returned invalid catalog payload${outcome.modelsStatus !== null ? ` (HTTP ${outcome.modelsStatus})` : ""}`;
      } else if (outcome.failureReason === "unrecognized_server") {
        error = `LuceBox API (:${apiPort}) returned unrecognized non-LuceBox response (HTTP ${outcome.httpStatus ?? 200})`;
      } else {
        error = `LuceBox API (:${apiPort}) returned HTTP ${outcome.httpStatus}`;
      }
    } else if (anyResponded) {
      status = "degraded";
      error = `LuceBox Management UI (:${webUiPort}) returned HTTP ${webUiRes?.status}`;
    } else {
      status = "offline";
      error = `Unable to reach LuceBox API (:${apiPort}) or Management UI (:${webUiPort})`;
    }

    const engines: EngineSnapshot[] = [];
    if (apiResponded) {
      const parsedEngine = parseLucebox({
        engineId: `${cfg.id}:${apiPort}`,
        nodeId: cfg.id,
        port: apiPort,
        via: "direct",
        healthRes,
        modelsRes,
        outcome,
        endpoint,
        bindAddress: probeHost || null,
        webUiUrl,
        webUiReachable,
        directHttpReachable: outcome.apiOk && probeDest.isReachableDestination,
      });

      const nextExtra: Record<string, unknown> = {
        ...(parsedEngine.extra ?? {}),
        webUiUrl,
        webUiReachable,
      };

      // Parse optional live /v1/lucebox/thermal telemetry (strictly non-fatal)
      const thermalJson =
        outcome.apiOk &&
        thermalRes &&
        thermalRes.status >= 200 &&
        thermalRes.status < 300
          ? safeJsonObject(thermalRes)
          : null;
      if (thermalJson) {
        const active = finiteNumber(thermalJson.active);
        const queued = finiteNumber(thermalJson.queued);
        const phase =
          typeof thermalJson.phase === "string" && thermalJson.phase.trim()
            ? thermalJson.phase.trim().toLowerCase()
            : null;
        const decodeTokS = finiteNumber(thermalJson.decode_tok_s);
        const prefillTokS = finiteNumber(thermalJson.prefill_tok_s);
        const duty60s = finiteNumber(thermalJson.duty_60s);
        const queuedPromptTokens = finiteNumber(
          thermalJson.queued_prompt_tokens,
        );

        if (active !== null && active >= 0) {
          const activeInt = Math.round(active);
          parsedEngine.activeRequests = activeInt;
          parsedEngine.slots.running = activeInt;
        }
        if (queued !== null && queued >= 0) {
          const queuedInt = Math.round(queued);
          parsedEngine.queuedRequests = queuedInt;
          parsedEngine.slots.waiting = queuedInt;
        }

        // P2-2: Explicit `phase` takes precedence over `active`; active === 0 always zeros live TPS.
        const hasActive = active !== null && active > 0;
        const isDecoding =
          hasActive && (phase === "decode" || phase === "mixed");
        const isPrefilling =
          hasActive && (phase === "prefill" || phase === "mixed");

        if (decodeTokS !== null && decodeTokS >= 0) {
          const emaDecode = round1(decodeTokS);
          nextExtra.emaDecodeTps = emaDecode;
          parsedEngine.decodeTps = isDecoding ? emaDecode : 0;
        }
        if (prefillTokS !== null && prefillTokS >= 0) {
          const emaPrefill = round1(prefillTokS);
          nextExtra.emaPrefillTps = emaPrefill;
          parsedEngine.prefillTps = isPrefilling ? emaPrefill : 0;
        }
        if (phase !== null) {
          nextExtra.phase = phase;
        }
        if (duty60s !== null && duty60s >= 0) {
          nextExtra.duty60s = round3(duty60s);
        }
        if (queuedPromptTokens !== null && queuedPromptTokens >= 0) {
          nextExtra.queuedPromptTokens = Math.round(queuedPromptTokens);
        }
      }

      // Parse optional live /v1/residency telemetry (strictly non-fatal)
      // P2-3: Separate catalog `models` from `residentModels`; handle `released` and `supported: false`.
      const residencyJson =
        outcome.apiOk &&
        residencyRes &&
        residencyRes.status >= 200 &&
        residencyRes.status < 300
          ? safeJsonObject(residencyRes)
          : null;
      if (residencyJson) {
        const rawState =
          typeof residencyJson.state === "string" && residencyJson.state.trim()
            ? residencyJson.state.trim()
            : null;
        const stateLower = rawState ? rawState.toLowerCase() : null;
        if (rawState) {
          nextExtra.residentState = rawState;
        }

        const supported = residencyJson.supported !== false;
        if (!supported) {
          nextExtra.residencySupported = false;
        }

        const gpuRows = Array.isArray(residencyJson.gpus)
          ? residencyJson.gpus.filter((g): g is Record<string, unknown> =>
              isPlainObject(g),
            )
          : null;
        const allGpusReleased =
          gpuRows !== null &&
          gpuRows.length > 0 &&
          gpuRows.every((g) => g.released === true);
        const isReleased = stateLower === "released" || allGpusReleased;

        if (isReleased) {
          // Clear residentModels & currentlyActiveModels while keeping catalog `models` intact
          parsedEngine.residentModels = [];
          parsedEngine.currentlyActiveModels = [];
        }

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
          parsedEngine.vramUsedGiB = round1(totalResidentBytes / GiB);
          parsedEngine.deviceMemBytes = Math.round(totalResidentBytes);

          const nonZeroGpus = activeGpus.filter((g) => (g.bytes as number) > 0);
          nextExtra.residentGpuCount = nonZeroGpus.length;
          if (nonZeroGpus.length > 0) {
            nextExtra.residentGpus = nonZeroGpus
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
          // supported === false MUST keep honest null VRAM/deviceMemBytes (never 0)
          parsedEngine.vramUsedGiB = null;
          parsedEngine.deviceMemBytes = null;
        }
      }

      parsedEngine.extra = nextExtra;
      engines.push(parsedEngine);
    }

    const listeningPorts: ListeningPort[] = [];
    if (apiResponded) {
      listeningPorts.push({
        port: apiPort,
        bind: probeHost || "127.0.0.1",
        process: "LuceboxPrivateAPI",
        pid: null,
      });
    }
    if (webUiResponded) {
      listeningPorts.push({
        port: webUiPort,
        bind: probeHost || "127.0.0.1",
        process: "LuceboxManage",
        pid: null,
      });
    }

    if (status === "offline") {
      if (!this.customHttpGet) {
        this.backoff.recordFailure(now);
      }
      this.lastSnapshot = {
        ...this.lastSnapshot,
        id: cfg.id,
        name: cfg.name,
        platform: cfg.platform,
        host: cfg.host,
        webUiUrl,
        status: "offline",
        stale: true,
        initializing: false,
        pollLatencyMs: null,
        error,
        staticInfo: this.buildStaticInfo(cfg),
        gpu: null,
        memory: null,
        cpu: null,
        ane: null,
        thermals: null,
        storage: [],
        storageObservation: makeUnsupportedStorageObservation(),
        diskIo: [],
        network: [],
        rdma: [],
        engines: [],
        containers: [],
        dockerStatus: null,
        listeningPorts: [],
        unavailable: LUCEBOX_UNAVAILABLE_METRICS.map((u) => ({ ...u })),
      };
      return this.lastSnapshot;
    }

    this.backoff.recordSuccess();
    this.sampleSeq += 1;

    this.lastSnapshot = {
      id: cfg.id,
      name: cfg.name,
      platform: cfg.platform,
      host: cfg.host,
      webUiUrl,
      status,
      role: "standalone",
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      lastSeenTs: now,
      sampleSeq: this.sampleSeq,
      observedAt: now,
      stale: false,
      initializing: false,
      collectorSource: "lucebox-http",
      pollLatencyMs: latencyMs,
      error,
      uptimeSec: null,
      staticInfo: this.buildStaticInfo(cfg),
      gpu: null,
      memory: null,
      cpu: null,
      ane: null,
      thermals: null,
      storage: [],
      storageObservation: makeUnsupportedStorageObservation(),
      diskIo: [],
      network: [],
      rdma: [],
      engines,
      containers: [],
      dockerStatus: null,
      listeningPorts,
      alerts: [],
      unavailable: LUCEBOX_UNAVAILABLE_METRICS.map((u) => ({ ...u })),
      recentHistory: this.lastSnapshot.recentHistory,
    };

    return this.lastSnapshot;
  }
}
