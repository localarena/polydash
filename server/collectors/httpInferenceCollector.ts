import net from "node:net";
import type {
  ListeningPort,
  NodeConfig,
  NodeSnapshot,
  NodeStaticInfo,
  UnavailableMetric,
} from "../../shared/types.ts";
import { makeUnsupportedStorageObservation } from "../../shared/storage.ts";
import { classifyDestinationHost } from "../config.ts";
import type { NodeCollector } from "./collectorInterface.ts";
import { EngineProbe } from "./engineProbe.ts";
import { directHttpGet, formatHostForUrl, HostBackoff } from "./ssh.ts";

export const DEFAULT_HTTP_ENDPOINT_API_PORT = 8080;
const MAX_CONFIGURED_PORTS = 12;

const HTTP_ENDPOINT_UNAVAILABLE_METRICS: UnavailableMetric[] = [
  {
    metric: "gpu",
    reason: "Not exposed by HTTP-only inference endpoint (no SSH collector)",
  },
  {
    metric: "memory",
    reason: "Not exposed by HTTP-only inference endpoint (no SSH collector)",
  },
  {
    metric: "cpu",
    reason: "Not exposed by HTTP-only inference endpoint (no SSH collector)",
  },
  {
    metric: "thermals",
    reason: "Not exposed by HTTP-only inference endpoint (no SSH collector)",
  },
  {
    metric: "power",
    reason: "Not exposed by HTTP-only inference endpoint (no SSH collector)",
  },
  {
    metric: "storage",
    reason: "Not exposed by HTTP-only inference endpoint (no SSH collector)",
  },
  {
    metric: "fans",
    reason: "Not exposed by HTTP-only inference endpoint (no SSH collector)",
  },
  {
    metric: "rdma",
    reason: "Not exposed by HTTP-only inference endpoint (no SSH collector)",
  },
];

export interface HttpInferenceCollectorOptions {
  httpGet?: typeof directHttpGet;
}

function isTailscaleCgnatIp(ip: string): boolean {
  if (net.isIP(ip) !== 4) return false;
  const parts = ip.split(".").map(Number);
  return (
    parts.length === 4 && parts[0] === 100 && parts[1] >= 64 && parts[1] <= 127
  );
}

function detectIpsFromConfig(cfg: NodeConfig): {
  lanIp: string | null;
  tailscaleIp: string | null;
} {
  let lanIp = cfg.lanIp?.trim() || null;
  let tailscaleIp = cfg.tailscaleIp?.trim() || null;
  const hostDest = classifyDestinationHost(cfg.host.trim());
  if (net.isIP(hostDest.canonical) !== 0 && hostDest.isReachableDestination) {
    if (isTailscaleCgnatIp(hostDest.canonical)) {
      if (!tailscaleIp) tailscaleIp = hostDest.canonical;
    } else if (!lanIp) {
      lanIp = hostDest.canonical;
    }
  }
  return { lanIp, tailscaleIp };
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

export function resolveHttpEndpointPorts(cfg: NodeConfig): number[] {
  const ignored = new Set(cfg.ignoredPorts ?? []);
  const ports: number[] = [];
  const add = (p: number | undefined) => {
    if (
      typeof p === "number" &&
      Number.isInteger(p) &&
      p >= 1 &&
      p <= 65535 &&
      !ignored.has(p) &&
      !ports.includes(p)
    ) {
      ports.push(p);
    }
  };
  const effectiveApiPort = cfg.apiPort ?? DEFAULT_HTTP_ENDPOINT_API_PORT;
  add(effectiveApiPort);
  for (const p of cfg.llmPorts ?? []) add(p);
  for (const p of cfg.extraPorts ?? []) add(p);
  return ports.slice(0, MAX_CONFIGURED_PORTS);
}

function samePortList(a: number[] | undefined, b: number[] | undefined): boolean {
  const aa = a ?? [];
  const bb = b ?? [];
  if (aa.length !== bb.length) return false;
  for (let i = 0; i < aa.length; i += 1) {
    if (aa[i] !== bb[i]) return false;
  }
  return true;
}

function isTargetChanged(a: NodeConfig, b: NodeConfig): boolean {
  return (
    a.platform !== b.platform ||
    a.host !== b.host ||
    a.connection !== b.connection ||
    (a.apiPort ?? DEFAULT_HTTP_ENDPOINT_API_PORT) !==
      (b.apiPort ?? DEFAULT_HTTP_ENDPOINT_API_PORT) ||
    (a.webUiPort ?? null) !== (b.webUiPort ?? null) ||
    (a.apiKey ?? "") !== (b.apiKey ?? "") ||
    !samePortList(a.llmPorts, b.llmPorts) ||
    !samePortList(a.extraPorts, b.extraPorts) ||
    !samePortList(a.ignoredPorts, b.ignoredPorts)
  );
}

/**
 * Zero-SSH HTTP-only inference endpoint collector (e.g. mobile/appliance servers
 * such as LocalFrontier on iPhone/iPad/Android, standalone OpenAI-compatible,
 * TensorFold, or Prometheus-enabled endpoints).
 *
 * Security invariants:
 * - Never invokes SSH fallback (`connection: "http"` enforced in `EngineProbe`).
 * - Optional Bearer `apiKey` is origin-scoped strictly to the effective `apiPort`
 *   (default `8080`) via `directHeadersByPort` — never forwarded to `llmPorts`,
 *   `extraPorts`, `webUiPort`, or generic `EngineProbe` callers, and never logged
 *   or emitted into snapshots, errors, or `extra`.
 * - Rejects wildcard destinations (`0.0.0.0`, `::`, `::ffff:0.0.0.0`, `::ffff:0:0`).
 * - Relies on `directHttpGet` (`redirect: "error"`, bounded timeout & body size).
 * - Emits honest `null`s for unavailable hardware telemetry (no fabricated zeros).
 */
export class HttpInferenceCollector implements NodeCollector {
  private config: NodeConfig;
  private configGen = 0;
  private readonly engineProbe: EngineProbe;
  private readonly httpGet: typeof directHttpGet;
  private readonly customHttpGet: boolean;
  private backoff = new HostBackoff();
  private sampleSeq = 0;
  private lastSnapshot: NodeSnapshot;
  private inFlightAbort: AbortController | null = null;
  private disposed = false;

  constructor(
    config: NodeConfig,
    engineProbe: EngineProbe = new EngineProbe(),
    options?: HttpInferenceCollectorOptions,
  ) {
    this.config = structuredClone(config);
    this.engineProbe = engineProbe;
    if (options?.httpGet) {
      this.httpGet = options.httpGet;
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
      os: "HTTP Inference Endpoint",
      kernel: null,
      arch: null,
      chipLabel: "HTTP API",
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
    if (cfg.webUiPort === undefined) return null;
    const host = cfg.host.trim();
    if (!host || classifyDestinationHost(host).isWildcard) return null;
    return buildUrl(host, cfg.webUiPort);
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
      unavailable: HTTP_ENDPOINT_UNAVAILABLE_METRICS.map((u) => ({ ...u })),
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
    if (JSON.stringify(this.config) === JSON.stringify(nextCfg)) {
      return;
    }
    const prevId = this.config.id;
    const changed = isTargetChanged(this.config, nextCfg);
    this.config = nextCfg;

    if (changed) {
      this.configGen += 1;
      // Invalidate EngineProbe generation BEFORE aborting in-flight requests so
      // any synchronous abort listener or late completion cannot touch shared state.
      this.engineProbe.removeNode(prevId);
      if (nextCfg.id !== prevId) {
        this.engineProbe.removeNode(nextCfg.id);
      }
      this.abortInFlight();
      this.backoff = new HostBackoff();
      this.lastSnapshot = this.makeInitialSnapshot(nextCfg);
    } else {
      const nextSnap: NodeSnapshot = {
        ...this.lastSnapshot,
        name: nextCfg.name,
        host: nextCfg.host,
        platform: nextCfg.platform,
        webUiUrl: this.resolveWebUiUrl(nextCfg),
        staticInfo: this.buildStaticInfo(nextCfg),
      };
      this.lastSnapshot = nextSnap;
    }
  }

  getLastSnapshot(): NodeSnapshot {
    return this.lastSnapshot;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.configGen += 1;
    this.engineProbe.removeNode(this.config.id);
    this.abortInFlight();
  }

  async poll(): Promise<NodeSnapshot> {
    if (this.disposed) {
      return this.lastSnapshot;
    }
    if (!this.customHttpGet && !this.backoff.canAttempt()) {
      return this.lastSnapshot;
    }

    const cfg = structuredClone(this.config);
    const pollGen = this.configGen;
    const probeHost = cfg.host.trim();
    const probeDest = classifyDestinationHost(probeHost);
    const webUiUrl = this.resolveWebUiUrl(cfg);
    const ports = resolveHttpEndpointPorts(cfg);

    if (!probeHost || probeDest.isWildcard || ports.length === 0) {
      if (!this.customHttpGet) {
        this.backoff.recordFailure(Date.now());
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
        error: probeDest.isWildcard
          ? "Wildcard host destination is not allowed"
          : "No HTTP inference ports configured",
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
        unavailable: HTTP_ENDPOINT_UNAVAILABLE_METRICS.map((u) => ({ ...u })),
      };
      return this.lastSnapshot;
    }

    const probeNode: NodeConfig = {
      ...cfg,
      // Explicitly omit apiKey on probeNode so EngineProbe never reads credentials
      // from NodeConfig; pass Bearer auth solely via origin-scoped directHeadersByPort.
      apiKey: undefined,
      connection: "http",
      isLocal: undefined,
      llmPorts: ports,
      extraPorts: [],
    };
    const effectiveApiPort = cfg.apiPort ?? DEFAULT_HTTP_ENDPOINT_API_PORT;
    const ignored = new Set(cfg.ignoredPorts ?? []);
    const directHeadersByPort =
      typeof cfg.apiKey === "string" &&
      cfg.apiKey.length > 0 &&
      !ignored.has(effectiveApiPort) &&
      ports.includes(effectiveApiPort)
        ? new Map<number, Record<string, string>>([
            [effectiveApiPort, { Authorization: `Bearer ${cfg.apiKey}` }],
          ])
        : undefined;
    const syntheticListeners: ListeningPort[] = ports.map((port) => ({
      port,
      bind: probeHost,
      process: null,
      pid: null,
    }));

    this.abortInFlight();
    const ac = new AbortController();
    this.inFlightAbort = ac;

    const startMs = Date.now();
    let engines: Awaited<ReturnType<EngineProbe["probeNodeEngines"]>> = [];

    try {
      engines = await this.engineProbe.probeNodeEngines(
        probeNode,
        probeHost,
        syntheticListeners,
        [],
        probeHost,
        {
          directHttpGetFn: this.httpGet,
          ...(directHeadersByPort ? { directHeadersByPort } : {}),
          signal: ac.signal,
        },
      );
    } finally {
      if (this.inFlightAbort === ac) {
        this.inFlightAbort = null;
      }
    }

    if (this.disposed || ac.signal.aborted || this.configGen !== pollGen) {
      return this.lastSnapshot;
    }

    // Re-read latest metadata in case a metadata-only updateConfig arrived mid-poll
    const liveCfg = this.config;
    const latestWebUiUrl = this.resolveWebUiUrl(liveCfg);
    const now = Date.now();
    const latencyMs = Math.max(1, now - startMs);

    if (engines.length === 0) {
      if (!this.customHttpGet) {
        this.backoff.recordFailure(now);
      }
      const portList = ports.map((p) => `:${p}`).join(", ");
      const nextSnap: NodeSnapshot = {
        ...this.lastSnapshot,
        id: liveCfg.id,
        name: liveCfg.name,
        platform: liveCfg.platform,
        host: liveCfg.host,
        webUiUrl: latestWebUiUrl,
        status: "offline",
        stale: true,
        initializing: false,
        pollLatencyMs: null,
        error: `Unable to reach HTTP inference endpoint (${portList})`,
        staticInfo: this.buildStaticInfo(liveCfg),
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
        unavailable: HTTP_ENDPOINT_UNAVAILABLE_METRICS.map((u) => ({ ...u })),
      };
      this.lastSnapshot = nextSnap;
      return this.lastSnapshot;
    }

    this.backoff.recordSuccess();
    this.sampleSeq += 1;

    const hasOnlineEngine = engines.some(
      (e) => e.status === "online" || e.status === "warming",
    );
    const authEngine =
      engines.find(
        (e) => e.status === "degraded" && e.extra?.authRequired === true,
      ) ?? engines.find((e) => e.extra?.authRequired === true);
    const authCode =
      authEngine?.extra?.authStatusCode === 401 ||
      authEngine?.extra?.authStatusCode === 403
        ? authEngine.extra.authStatusCode
        : null;

    let status: NodeSnapshot["status"] = "online";
    let error: string | null = null;
    if (!hasOnlineEngine) {
      status = "degraded";
      if (authCode === 401) {
        error = `HTTP inference endpoint requires authentication (HTTP 401)`;
      } else if (authCode === 403) {
        error = `HTTP inference endpoint denied access (HTTP 403)`;
      } else {
        error = "HTTP inference endpoint reported degraded status";
      }
    }

    const listeningPorts: ListeningPort[] = engines
      .filter((e) => typeof e.port === "number" && e.port >= 1 && e.port <= 65535)
      .map((e) => ({
        port: e.port!,
        bind: probeHost,
        process: e.backend,
        pid: null,
      }));

    const nextSnap: NodeSnapshot = {
      id: liveCfg.id,
      name: liveCfg.name,
      platform: liveCfg.platform,
      host: liveCfg.host,
      webUiUrl: latestWebUiUrl,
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
      collectorSource: "http-inference",
      pollLatencyMs: latencyMs,
      error,
      uptimeSec: null,
      staticInfo: this.buildStaticInfo(liveCfg),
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
      unavailable: HTTP_ENDPOINT_UNAVAILABLE_METRICS.map((u) => ({ ...u })),
      recentHistory: this.lastSnapshot.recentHistory,
    };

    this.lastSnapshot = nextSnap;
    return this.lastSnapshot;
  }
}
