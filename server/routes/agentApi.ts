import express from "express";
import type {
  AgentDiscoveryResponse,
  AgentEndpointSummary,
  AgentEndpointsResponse,
  AgentModelState,
  AgentNodeAvailability,
  AgentNodeDetailResponse,
  AgentNodeEligibilityCheck,
  AgentNodeEngineSummary,
  AgentNodeSummary,
  AgentNodesResponse,
  AgentPlacementCandidate,
  AgentPlacementConstraints,
  AgentPlacementGroup,
  AgentPlacementIneligible,
  AgentPlacementPrefer,
  AgentPlacementResponse,
  AgentStorageVolume,
  ClusterSnapshot,
  EngineBackend,
  EngineSnapshot,
  ModelArtifactFormat,
  NodeConfig,
  NodeModelInventory,
  NodeSnapshot,
  PlatformType,
  RdmaPort,
} from "../../shared/types.ts";
import { buildAgentModelsResponse } from "../../shared/modelInventory.ts";
import { estimateFleetTokenCosts } from "../../shared/pricing.ts";
import {
  classifyMount,
  isNetworkStorageVolume,
  isRedactedOrPrivateMount,
  isVolumeUsableForCapacity,
  redactMountForDisplay,
  selectPrimaryStorageVolume,
} from "../../shared/storage.ts";
import { APP_VERSION } from "../../shared/version.ts";
import {
  classifyDestinationHost,
  isPlainObject,
  type ConfigStore,
} from "../config.ts";
import type { ClusterManager } from "../store/clusterManager.ts";

const GiB = 1024 ** 3;
const CONTROL_CHARS_RE = /[\x00-\x1f\x7f]/;
const DEFAULT_FREE_MAX_GPU_UTIL_PCT = 15;
const BUSY_GPU_UTIL_PCT = 50;

export const PLACEMENT_LIMITS = {
  minAvailableMemoryGiB: { min: 0, max: 1_000_000 },
  minAvailableStorageGiB: { min: 0, max: 10_000_000 },
  maxGpuUtilPct: { min: 0, max: 100 },
  maxActiveRequests: { min: 0, max: 10_000 },
  minNodes: { min: 1, max: 16 },
} as const;

const VALID_PLATFORMS = new Set<PlatformType>([
  "dgx-spark",
  "apple-silicon",
  "linux-gpu",
  "lucebox",
  "http-endpoint",
]);

const VALID_AVAILABILITIES = new Set<AgentNodeAvailability>([
  "free",
  "active",
  "busy",
  "unknown",
  "offline",
  "stale",
]);

const VALID_PREFERS = new Set<AgentPlacementPrefer>([
  "memory",
  "storage",
  "gpu-headroom",
  "balanced",
]);

const VALID_MODEL_FORMATS = new Set<ModelArtifactFormat>([
  "gguf",
  "mlx",
  "safetensors",
  "ollama",
  "pytorch",
  "unknown",
]);

const VALID_MODEL_STATES = new Set<AgentModelState>([
  "cached",
  "catalog",
  "loaded",
  "active",
]);

const PLACEMENT_ALLOWED_KEYS = new Set<string>([
  "minAvailableMemoryGiB",
  "minAvailableStorageGiB",
  "mount",
  "requireFree",
  "maxGpuUtilPct",
  "maxActiveRequests",
  "requireDocker",
  "requireRdma",
  "platform",
  "exclude",
  "minNodes",
  "prefer",
]);

const NODE_CHECK_ALLOWED_KEYS = new Set<string>([
  "minAvailableMemoryGiB",
  "minAvailableStorageGiB",
  "mount",
  "requireFree",
  "maxGpuUtilPct",
  "maxActiveRequests",
  "requireDocker",
  "requireRdma",
]);

class AgentApiValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "AgentApiValidationError";
  }
}

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

function bytesToGiB(bytes: number | null | undefined): number | null {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) {
    return null;
  }
  return round1(bytes / GiB);
}

function isThunderboltRdmaPort(node: NodeSnapshot, port: RdmaPort): boolean {
  const linkLayer = (port.linkLayer ?? "").toLowerCase();
  const hca = (port.hca ?? "").toLowerCase();
  const netdev = (port.netdev ?? "").toLowerCase();
  if (linkLayer.includes("thunderbolt")) return true;
  if (/^rdma_en\d+/i.test(hca)) return true;
  if (node.platform === "apple-silicon") return true;
  return hca.includes("tb") || netdev.includes("thunderbolt");
}

function isEndpointLoopbackOnly(eng: EngineSnapshot): boolean {
  if (classifyDestinationHost(eng.bindAddress).isLoopback) return true;
  if (eng.endpoint) {
    try {
      const parsed = new URL(eng.endpoint);
      return classifyDestinationHost(parsed.hostname).isLoopback;
    } catch {
      return false;
    }
  }
  return false;
}

function resolveServedModels(eng: EngineSnapshot): {
  servedModel?: string | null;
  servedModels?: string[];
} {
  const extraServed =
    typeof eng.extra?.servedModel === "string" &&
    eng.extra.servedModel.trim().length > 0
      ? eng.extra.servedModel.trim()
      : null;
  const servedModel =
    eng.servedModel !== undefined
      ? eng.servedModel
      : extraServed ?? undefined;

  let servedModels: string[] | undefined;
  if (Array.isArray(eng.servedModels)) {
    servedModels = eng.servedModels.slice();
  } else if (typeof servedModel === "string" && servedModel.length > 0) {
    servedModels = [servedModel];
  }

  return {
    ...(servedModel !== undefined ? { servedModel } : {}),
    ...(servedModels !== undefined ? { servedModels } : {}),
  };
}

function computeSlotsAvailable(eng: EngineSnapshot): number | null {
  if (eng.slots.idle !== null && Number.isFinite(eng.slots.idle)) {
    return Math.max(0, eng.slots.idle);
  }
  const total = eng.slots.total ?? eng.parallelSlots;
  const running = eng.slots.running ?? eng.activeRequests;
  if (
    total !== null &&
    running !== null &&
    Number.isFinite(total) &&
    Number.isFinite(running)
  ) {
    return Math.max(0, total - running);
  }
  return null;
}

function computeEngineActiveRequests(eng: EngineSnapshot): number {
  const direct =
    eng.activeRequests !== null && Number.isFinite(eng.activeRequests)
      ? eng.activeRequests
      : null;
  const running =
    eng.slots.running !== null && Number.isFinite(eng.slots.running)
      ? eng.slots.running
      : null;
  if (direct !== null || running !== null) {
    return Math.max(direct ?? 0, running ?? 0);
  }
  const prefilling =
    eng.slots.prefilling !== null && Number.isFinite(eng.slots.prefilling)
      ? eng.slots.prefilling
      : null;
  const decoding =
    eng.slots.decoding !== null && Number.isFinite(eng.slots.decoding)
      ? eng.slots.decoding
      : null;
  if (prefilling !== null || decoding !== null) {
    return Math.max(0, (prefilling ?? 0) + (decoding ?? 0));
  }
  return 0;
}

function computeEffectiveGpuUtil(node: NodeSnapshot): number | null {
  let maxUtil: number | null =
    node.gpu?.utilPct !== null &&
    node.gpu?.utilPct !== undefined &&
    Number.isFinite(node.gpu.utilPct)
      ? node.gpu.utilPct
      : null;

  if (Array.isArray(node.gpu?.devices) && node.gpu.devices.length > 0) {
    for (const dev of node.gpu.devices) {
      if (dev.utilPct !== null && Number.isFinite(dev.utilPct)) {
        maxUtil = maxUtil === null ? dev.utilPct : Math.max(maxUtil, dev.utilPct);
      }
    }
  }
  return maxUtil;
}

function isValidHttpUrl(url: string | null | undefined): boolean {
  if (!url || typeof url !== "string") return false;
  try {
    const parsed = new URL(url);
    return (
      (parsed.protocol === "http:" || parsed.protocol === "https:") &&
      parsed.hostname.length > 0 &&
      !classifyDestinationHost(parsed.hostname).isWildcard
    );
  } catch {
    return false;
  }
}

function isReachableEndpointUrl(url: string | null | undefined): boolean {
  if (!url || typeof url !== "string") return false;
  try {
    const parsed = new URL(url);
    return (
      (parsed.protocol === "http:" || parsed.protocol === "https:") &&
      parsed.hostname.length > 0 &&
      classifyDestinationHost(parsed.hostname).isReachableDestination
    );
  } catch {
    return false;
  }
}

function formatGiBForReason(bytes: number, requiredGiB: number): string {
  const exactGiB = bytes / GiB;
  const r1 = round1(exactGiB);
  if (r1 >= requiredGiB && exactGiB < requiredGiB) {
    return exactGiB.toFixed(2);
  }
  return String(r1);
}

function computeNodeActiveRequests(node: NodeSnapshot): number {
  let sum = 0;
  for (const eng of node.engines) {
    if (eng.role === "sidecar") continue;
    sum += computeEngineActiveRequests(eng);
  }
  return sum;
}

function normalizeMountPath(mount: string): string {
  const trimmed = mount.trim();
  if (trimmed.length > 1 && trimmed.endsWith("/")) {
    return trimmed.slice(0, -1);
  }
  return trimmed;
}

function findVolumeForMount(
  node: AgentNodeSummary,
  mount: string | null,
  rawNode?: NodeSnapshot | null,
  nowMs: number = Date.now(),
): AgentStorageVolume | null {
  if (!mount) {
    if (!node.storage.mainMount) return null;
    if (rawNode) {
      const rawPrimary = selectPrimaryStorageVolume(
        rawNode.storage,
        rawNode.platform,
      );
      if (
        !rawPrimary ||
        !isVolumeUsableForCapacity(
          rawPrimary,
          rawNode.storageObservation,
          nowMs,
        )
      ) {
        return null;
      }
    }
    return (
      node.storage.volumes.find(
        (v) => v.mount === node.storage.mainMount && v.scope !== "network",
      ) ?? null
    );
  }
  // Never match explicit mount lookups against redacted/private home paths
  if (isRedactedOrPrivateMount(mount)) {
    return null;
  }
  const normalized = normalizeMountPath(mount);
  if (rawNode) {
    const rawVol = findRawVolumeForMount(rawNode, mount);
    if (
      !rawVol ||
      !isVolumeUsableForCapacity(rawVol, rawNode.storageObservation, nowMs)
    ) {
      return null;
    }
  }
  return (
    node.storage.volumes.find(
      (v) =>
        !isRedactedOrPrivateMount(v.mount) &&
        normalizeMountPath(v.mount) === normalized,
    ) ?? null
  );
}

function findRawVolumeForMount(
  rawNode: NodeSnapshot,
  mount: string | null,
): NodeSnapshot["storage"][number] | null {
  const vols = rawNode.storage;
  if (vols.length === 0) return null;
  if (!mount) {
    return selectPrimaryStorageVolume(vols, rawNode.platform);
  }
  // Never match explicit mount lookups against redacted/private home paths
  if (isRedactedOrPrivateMount(mount)) {
    return null;
  }
  const normalized = normalizeMountPath(mount);
  return (
    vols.find(
      (v) =>
        !isRedactedOrPrivateMount(v.mount) &&
        normalizeMountPath(v.mount) === normalized,
    ) ?? null
  );
}

function normalizeNodeLookupKey(value: string): string {
  const lower = value.trim().toLowerCase();
  return lower.endsWith(".local") ? lower.slice(0, -6) : lower;
}

function matchesNodeIdentifier(
  node: AgentNodeSummary,
  query: string,
): boolean {
  const raw = query.trim().toLowerCase();
  if (!raw) return false;
  const norm = normalizeNodeLookupKey(raw);
  const candidates = [node.id, node.name, node.sshHost];
  for (const cand of candidates) {
    const cLower = cand.trim().toLowerCase();
    if (cLower === raw || normalizeNodeLookupKey(cLower) === norm) {
      return true;
    }
  }
  return false;
}

type NodeResolveResult =
  | { kind: "found"; node: AgentNodeSummary }
  | { kind: "not_found" }
  | { kind: "ambiguous"; matches: AgentNodeSummary[] };

/**
 * Resolve a single node by exact `id` FIRST across all nodes, falling back to
 * `name` / `sshHost` aliases (with or without `.local`) and reporting `ambiguous`
 * when 2+ nodes match an alias.
 */
function resolveNodeByIdentifier(
  summaries: AgentNodeSummary[],
  query: string,
): NodeResolveResult {
  const trimmed = query.trim();
  if (!trimmed) return { kind: "not_found" };
  const lower = trimmed.toLowerCase();

  // 1. Exact case-sensitive ID match
  const exactCase = summaries.find((n) => n.id === trimmed);
  if (exactCase) return { kind: "found", node: exactCase };

  // 1b. Case-insensitive ID match — return 409 ambiguous if >1 node matches
  const idInsensitiveMatches = summaries.filter(
    (n) => n.id.toLowerCase() === lower,
  );
  if (idInsensitiveMatches.length === 1) {
    return { kind: "found", node: idInsensitiveMatches[0] };
  }
  if (idInsensitiveMatches.length > 1) {
    return { kind: "ambiguous", matches: idInsensitiveMatches };
  }

  // 2. Alias match (name / sshHost, with or without .local)
  const norm = normalizeNodeLookupKey(lower);
  const matches = summaries.filter((n) => {
    const aliases = [n.name, n.sshHost];
    return aliases.some((cand) => {
      const cLower = cand.trim().toLowerCase();
      return cLower === lower || normalizeNodeLookupKey(cLower) === norm;
    });
  });

  if (matches.length === 0) return { kind: "not_found" };
  if (matches.length === 1) return { kind: "found", node: matches[0] };
  return { kind: "ambiguous", matches };
}

interface NodeEnrichedContext {
  snapshot: ClusterSnapshot;
  nodeById: Map<string, NodeSnapshot>;
  configById: Map<string, NodeConfig>;
  rdmaPeersByNode: Map<string, Set<string>>;
  tpPeersByNode: Map<string, Set<string>>;
}

function buildContext(
  snapshot: ClusterSnapshot,
  configs: NodeConfig[],
): NodeEnrichedContext {
  const nodeById = new Map<string, NodeSnapshot>();
  for (const n of snapshot.nodes) {
    nodeById.set(n.id, n);
  }
  const configById = new Map<string, NodeConfig>();
  for (const c of configs) {
    configById.set(c.id, c);
  }

  const rdmaPeersByNode = new Map<string, Set<string>>();
  const addRdmaPeer = (a: string, b: string) => {
    let setA = rdmaPeersByNode.get(a);
    if (!setA) {
      setA = new Set<string>();
      rdmaPeersByNode.set(a, setA);
    }
    setA.add(b);
  };

  for (const link of snapshot.topology.links) {
    if (link.kind !== "roce" && link.kind !== "thunderbolt") continue;
    if (link.stale || link.inferred) continue;
    if (link.state !== "up" && link.state !== "degraded") continue;
    addRdmaPeer(link.sourceNodeId, link.targetNodeId);
    addRdmaPeer(link.targetNodeId, link.sourceNodeId);
  }

  const tpPeersByNode = new Map<string, Set<string>>();
  const addTpGroupMembers = (members: string[]) => {
    for (const m of members) {
      let set = tpPeersByNode.get(m);
      if (!set) {
        set = new Set<string>();
        tpPeersByNode.set(m, set);
      }
      for (const other of members) {
        if (other !== m) set.add(other);
      }
    }
  };

  for (const group of snapshot.topology.tpGroups) {
    addTpGroupMembers([group.headNodeId, ...group.followerNodeIds]);
  }
  for (const n of snapshot.nodes) {
    if ((n.role === "head" || n.role === "follower") && n.peerNodeId) {
      addTpGroupMembers([n.id, n.peerNodeId]);
    }
  }

  return {
    snapshot,
    nodeById,
    configById,
    rdmaPeersByNode,
    tpPeersByNode,
  };
}

function summarizeNode(
  node: NodeSnapshot,
  ctx: NodeEnrichedContext,
  now: number,
): AgentNodeSummary {
  const cfg = ctx.configById.get(node.id);
  const observedAt = node.observedAt ?? node.lastSeenTs ?? null;
  const ageMs =
    observedAt !== null && Number.isFinite(observedAt)
      ? Math.max(0, now - observedAt)
      : null;

  const isLocal = Boolean(cfg?.isLocal || cfg?.connection === "local");
  const isOffline =
    Boolean(node.initializing) ||
    node.status === "offline" ||
    node.status === "sleeping";
  const isStale = Boolean(node.stale);

  // Availability + busyReasons
  let availability: AgentNodeAvailability = "free";
  const busyReasons: string[] = [];

  if (isOffline) {
    availability = "offline";
    if (node.initializing) {
      busyReasons.push("Node is initializing");
    } else if (node.error) {
      busyReasons.push(`Node is ${node.status}: ${node.error}`);
    } else {
      busyReasons.push(`Node is ${node.status}`);
    }
  } else if (isStale) {
    availability = "stale";
    busyReasons.push(
      ageMs !== null
        ? `Telemetry is stale (${Math.round(ageMs / 1000)}s old)`
        : "Telemetry is stale",
    );
  } else {
    const rawGpuUtil = computeEffectiveGpuUtil(node);
    const gpuUtilDisplay = rawGpuUtil !== null ? round1(rawGpuUtil) : null;
    const localReqs = computeNodeActiveRequests(node);

    let isBusy = false;
    let isActive = false;

    if (rawGpuUtil !== null && rawGpuUtil >= BUSY_GPU_UTIL_PCT) {
      isBusy = true;
      busyReasons.push(
        `GPU utilization ${gpuUtilDisplay}% (>= ${BUSY_GPU_UTIL_PCT}%)`,
      );
    }
    if (localReqs > 0) {
      isBusy = true;
      busyReasons.push(
        `${localReqs} active inference request${localReqs === 1 ? "" : "s"}`,
      );
    }

    // Check active TP peer / head busy state (consistent > DEFAULT_FREE_MAX_GPU_UTIL_PCT boundary)
    const tpPeers = ctx.tpPeersByNode.get(node.id);
    if (tpPeers && tpPeers.size > 0) {
      for (const peerId of tpPeers) {
        const peer = ctx.nodeById.get(peerId);
        if (!peer || peer.status !== "online" || peer.stale || peer.initializing) {
          continue;
        }
        const peerGpu = computeEffectiveGpuUtil(peer);
        const peerReqs = computeNodeActiveRequests(peer);
        if (peerReqs > 0) {
          isBusy = true;
          busyReasons.push(
            `TP ${node.role} peer '${peer.id}' has ${peerReqs} active request${peerReqs === 1 ? "" : "s"}`,
          );
        } else if (peerGpu !== null && peerGpu >= BUSY_GPU_UTIL_PCT) {
          isBusy = true;
          busyReasons.push(
            `TP ${node.role} peer '${peer.id}' GPU busy (${round1(peerGpu)}%)`,
          );
        } else if (
          !isBusy &&
          peerGpu !== null &&
          peerGpu > DEFAULT_FREE_MAX_GPU_UTIL_PCT
        ) {
          isActive = true;
          busyReasons.push(
            `TP ${node.role} peer '${peer.id}' GPU active (${round1(peerGpu)}%)`,
          );
        }
      }
    }

    if (
      !isBusy &&
      rawGpuUtil !== null &&
      rawGpuUtil > DEFAULT_FREE_MAX_GPU_UTIL_PCT
    ) {
      isActive = true;
      busyReasons.push(
        `GPU utilization ${gpuUtilDisplay}% (> ${DEFAULT_FREE_MAX_GPU_UTIL_PCT}%)`,
      );
    }

    if (isBusy) {
      availability = "busy";
    } else if (rawGpuUtil === null) {
      availability = "unknown";
      busyReasons.push("GPU utilization telemetry unavailable");
    } else if (isActive) {
      availability = "active";
    } else {
      availability = "free";
    }
  }

  // Memory
  const mem = node.memory;
  const memTotalGiB = mem ? bytesToGiB(mem.totalBytes) : null;
  const memUsedGiB = mem ? bytesToGiB(mem.usedBytes) : null;
  const memGpuUsedGiB = mem ? bytesToGiB(mem.gpuUsedBytes) : null;
  const memAvailBytes = mem ? (mem.availableBytes ?? mem.freeBytes) : null;
  const memAvailableGiB = mem ? bytesToGiB(memAvailBytes) : null;
  const memUsedPct =
    mem && mem.totalBytes > 0
      ? round1((mem.usedBytes / mem.totalBytes) * 100)
      : null;

  // Storage (redacted mounts; preserve undefined scope on display-only fallback volumes;
  // populate primary summary ONLY when the selected primary local volume is fresh & usable)
  const hasStorageObs = node.storageObservation !== undefined;
  const volumes: AgentStorageVolume[] = node.storage.map((v) => {
    const scope =
      v.scope !== undefined
        ? v.scope
        : hasStorageObs
          ? undefined
          : classifyMount(v.device, v.fsType).scope;
    return {
      mount: redactMountForDisplay(v.mount),
      totalGiB: round1(v.totalBytes / GiB),
      availableGiB: round1(v.availBytes / GiB),
      usedPct: round1(v.usedPct),
      fsType: v.fsType ?? null,
      ...(scope !== undefined ? { scope } : {}),
    };
  });
  const usableLocalRawVols = node.storage.filter(
    (v) =>
      !isNetworkStorageVolume(v) &&
      isVolumeUsableForCapacity(v, node.storageObservation, now),
  );
  const mainRawVol = selectPrimaryStorageVolume(
    usableLocalRawVols,
    node.platform,
  );
  const mainVol: AgentStorageVolume | null = mainRawVol
    ? {
        mount: redactMountForDisplay(mainRawVol.mount),
        totalGiB: round1(mainRawVol.totalBytes / GiB),
        availableGiB: round1(mainRawVol.availBytes / GiB),
        usedPct: round1(mainRawVol.usedPct),
        fsType: mainRawVol.fsType ?? null,
        ...(mainRawVol.scope !== undefined ? { scope: mainRawVol.scope } : {}),
      }
    : null;

  // Docker
  const runningNames = Array.from(
    new Set(
      node.containers
        .filter(
          (c) =>
            c.state.toLowerCase() === "running" ||
            c.status.toLowerCase().startsWith("up"),
        )
        .map((c) => c.name),
    ),
  );
  const nodeReadyForWorkload =
    node.status === "online" && !isStale && !isOffline;

  let docker: AgentNodeSummary["docker"];
  if (node.dockerStatus !== undefined && node.dockerStatus !== null) {
    docker = {
      installed: node.dockerStatus.installed,
      running: node.dockerStatus.running,
      canHostContainer: Boolean(
        nodeReadyForWorkload &&
          node.dockerStatus.installed &&
          node.dockerStatus.running,
      ),
      version: node.dockerStatus.version,
      runningContainers: node.dockerStatus.runningContainers,
      totalContainers: node.dockerStatus.totalContainers,
      runningNames,
    };
  } else if (node.containers.length > 0) {
    docker = {
      installed: true,
      running: true,
      canHostContainer: nodeReadyForWorkload,
      version: null,
      runningContainers: runningNames.length,
      totalContainers: node.containers.length,
      runningNames,
    };
  } else {
    docker = {
      installed: null,
      running: null,
      canHostContainer: false,
      version: null,
      runningContainers: 0,
      totalContainers: null,
      runningNames: [],
    };
  }

  // Interconnect
  let roceUpPorts = 0;
  let tbRdmaUpPorts = 0;
  for (const port of node.rdma) {
    if (port.state.toUpperCase() !== "ACTIVE") continue;
    if (isThunderboltRdmaPort(node, port)) {
      tbRdmaUpPorts += 1;
    } else {
      roceUpPorts += 1;
    }
  }
  const rdmaPeers = Array.from(ctx.rdmaPeersByNode.get(node.id) ?? []).sort();

  // Engines
  const engines: AgentNodeEngineSummary[] = node.engines.map((eng) => ({
    backend: eng.backend,
    model: eng.model,
    ...resolveServedModels(eng),
    activeModels: eng.activeModels ? eng.activeModels.slice() : [],
    role: eng.role,
    endpoint: eng.endpoint ?? null,
    loopbackOnly: isEndpointLoopbackOnly(eng),
    status: eng.status,
    decodeTps: eng.decodeTps,
    activeRequests: eng.activeRequests,
    slotsAvailable: computeSlotsAvailable(eng),
  }));

  // Health
  let criticalCount = 0;
  let warningCount = 0;
  const alerts = node.alerts.map((a) => {
    if (a.severity === "critical") criticalCount += 1;
    else if (a.severity === "warning") warningCount += 1;
    return {
      severity: a.severity,
      title: a.title,
    };
  });

  return {
    id: node.id,
    name: node.name,
    platform: node.platform,
    chip: node.staticInfo.chipLabel,
    status: node.status,
    stale: isStale,
    ...(node.sleepTolerant === true ? { sleepTolerant: true } : {}),
    observedAt,
    ageMs,
    sshHost: cfg?.host ?? node.host,
    lanIp: node.staticInfo.lanIp ?? cfg?.lanIp ?? null,
    tailscaleIp: node.staticInfo.tailscaleIp ?? cfg?.tailscaleIp ?? null,
    ...(node.webUiUrl ? { webUiUrl: node.webUiUrl } : {}),
    isLocal,
    availability,
    busyReasons,
    gpu: {
      model: node.gpu?.name ?? node.staticInfo.gpuModel ?? null,
      utilPct: (() => {
        const effective = computeEffectiveGpuUtil(node);
        return effective !== null ? round1(effective) : null;
      })(),
      tempC:
        node.gpu?.tempC !== null && node.gpu?.tempC !== undefined
          ? round1(node.gpu.tempC)
          : null,
      powerW:
        node.gpu?.powerW !== null && node.gpu?.powerW !== undefined
          ? round1(node.gpu.powerW)
          : null,
      dramBandwidthGBs:
        node.gpu?.dramBandwidthGBs !== null &&
        node.gpu?.dramBandwidthGBs !== undefined
          ? round1(node.gpu.dramBandwidthGBs)
          : null,
      throttling: Boolean(node.gpu?.throttling),
    },
    cpu: {
      utilPct:
        node.cpu?.utilPct !== null && node.cpu?.utilPct !== undefined
          ? round1(node.cpu.utilPct)
          : null,
      cores: node.cpu?.cores ?? node.staticInfo.cpuCores ?? null,
      clusterUtil: node.cpu?.clusterUtil
        ? {
            e:
              node.cpu.clusterUtil.e !== null &&
              node.cpu.clusterUtil.e !== undefined
                ? round1(node.cpu.clusterUtil.e)
                : null,
            p:
              node.cpu.clusterUtil.p !== null &&
              node.cpu.clusterUtil.p !== undefined
                ? round1(node.cpu.clusterUtil.p)
                : null,
            s:
              node.cpu.clusterUtil.s !== null &&
              node.cpu.clusterUtil.s !== undefined
                ? round1(node.cpu.clusterUtil.s)
                : null,
          }
        : null,
      cpuPowerW:
        (node.cpu?.cpuPowerW ?? node.cpu?.powerW) !== null &&
        (node.cpu?.cpuPowerW ?? node.cpu?.powerW) !== undefined
          ? round1((node.cpu?.cpuPowerW ?? node.cpu?.powerW)!)
          : null,
      tempC:
        node.cpu?.tempC !== null && node.cpu?.tempC !== undefined
          ? round1(node.cpu.tempC)
          : null,
    },
    ane: node.ane
      ? {
          utilPct:
            node.ane.utilPct !== null && node.ane.utilPct !== undefined
              ? round1(node.ane.utilPct)
              : null,
          powerW:
            node.ane.powerW !== null && node.ane.powerW !== undefined
              ? round1(node.ane.powerW)
              : null,
          capableEngine: node.ane.capableEngine ?? null,
          activeEngine: node.ane.activeEngine ?? null,
          source: node.ane.source,
        }
      : null,
    memory: {
      unified: mem ? mem.unified : true,
      totalGiB: memTotalGiB,
      usedGiB: memUsedGiB,
      gpuUsedGiB: memGpuUsedGiB,
      availableGiB: memAvailableGiB,
      usedPct: memUsedPct,
      pressureLevel: mem ? mem.pressureLevel : "unknown",
    },
    storage: {
      mainMount: mainVol?.mount ?? null,
      totalGiB: mainVol?.totalGiB ?? null,
      availableGiB: mainVol?.availableGiB ?? null,
      usedPct: mainVol?.usedPct ?? null,
      volumes,
    },
    docker,
    interconnect: {
      roceUpPorts,
      tbRdmaUpPorts,
      rdmaPeers,
      tpGroup: node.clusterGroup,
      tpRole: node.role,
      tpPeerNodeId: node.peerNodeId,
    },
    engines,
    health: {
      ok: criticalCount === 0 && !isOffline && !isStale,
      criticalCount,
      warningCount,
      alerts,
    },
  };
}

// ---------------------------------------------------------------------------
// Strict Input Parsers & Validators
// ---------------------------------------------------------------------------

function extractSingleQueryValue(
  raw: unknown,
  fieldName: string,
): string | undefined {
  if (raw === undefined) return undefined;
  if (Array.isArray(raw)) {
    throw new AgentApiValidationError(
      `Query parameter '${fieldName}' must not be repeated`,
    );
  }
  if (typeof raw !== "string") {
    throw new AgentApiValidationError(
      `Query parameter '${fieldName}' must be a string`,
    );
  }
  const trimmed = raw.trim();
  if (!trimmed) {
    throw new AgentApiValidationError(
      `Query parameter '${fieldName}' must not be empty`,
    );
  }
  return trimmed;
}

function parseOptionalBoolean(
  raw: unknown,
  fieldName: string,
  fromQuery: boolean,
): boolean | undefined {
  if (raw === undefined || raw === null) return undefined;
  if (!fromQuery) {
    if (typeof raw !== "boolean") {
      throw new AgentApiValidationError(`'${fieldName}' must be a boolean`);
    }
    return raw;
  }
  const str = extractSingleQueryValue(raw, fieldName);
  if (str === undefined) return undefined;
  const lower = str.toLowerCase();
  if (lower === "true" || lower === "1") return true;
  if (lower === "false" || lower === "0") return false;
  throw new AgentApiValidationError(
    `Query parameter '${fieldName}' must be a boolean (true/false)`,
  );
}

function parseOptionalNumber(
  raw: unknown,
  fieldName: string,
  opts: {
    fromQuery: boolean;
    min?: number;
    max?: number;
    integer?: boolean;
  },
): number | undefined {
  if (raw === undefined || raw === null) return undefined;
  let num: number;
  if (opts.fromQuery) {
    const str = extractSingleQueryValue(raw, fieldName);
    if (str === undefined) return undefined;
    if (!/^[+-]?(\d+\.?\d*|\.\d+)$/.test(str)) {
      throw new AgentApiValidationError(
        `'${fieldName}' must be a valid finite number`,
      );
    }
    num = Number(str);
  } else {
    if (typeof raw !== "number" || !Number.isFinite(raw)) {
      throw new AgentApiValidationError(
        `'${fieldName}' must be a finite number`,
      );
    }
    num = raw;
  }
  if (!Number.isFinite(num)) {
    throw new AgentApiValidationError(
      `'${fieldName}' must be a finite number`,
    );
  }
  if (opts.integer && !Number.isInteger(num)) {
    throw new AgentApiValidationError(`'${fieldName}' must be an integer`);
  }
  if (opts.min !== undefined && num < opts.min) {
    throw new AgentApiValidationError(
      `'${fieldName}' must be >= ${opts.min}`,
    );
  }
  if (opts.max !== undefined && num > opts.max) {
    throw new AgentApiValidationError(
      `'${fieldName}' must be <= ${opts.max}`,
    );
  }
  return num;
}

function parseOptionalStringList(
  raw: unknown,
  fieldName: string,
  fromQuery: boolean,
): string[] | undefined {
  if (raw === undefined || raw === null) return undefined;
  const items: string[] = [];
  if (fromQuery) {
    const rawArr = Array.isArray(raw) ? raw : [raw];
    for (const entry of rawArr) {
      if (typeof entry !== "string") {
        throw new AgentApiValidationError(
          `Query parameter '${fieldName}' must be a string`,
        );
      }
      for (const part of entry.split(",")) {
        const trimmed = part.trim();
        if (trimmed) items.push(trimmed);
      }
    }
  } else if (typeof raw === "string") {
    for (const part of raw.split(",")) {
      const trimmed = part.trim();
      if (trimmed) items.push(trimmed);
    }
  } else if (Array.isArray(raw)) {
    if (raw.length > 64) {
      throw new AgentApiValidationError(
        `'${fieldName}' cannot contain more than 64 entries`,
      );
    }
    for (const entry of raw) {
      if (typeof entry !== "string") {
        throw new AgentApiValidationError(
          `'${fieldName}' entries must be strings`,
        );
      }
      const trimmed = entry.trim();
      if (!trimmed) {
        throw new AgentApiValidationError(
          `'${fieldName}' entries must not be empty`,
        );
      }
      items.push(trimmed);
    }
  } else {
    throw new AgentApiValidationError(
      `'${fieldName}' must be a string or array of strings`,
    );
  }
  for (const item of items) {
    if (item.length > 128 || CONTROL_CHARS_RE.test(item)) {
      throw new AgentApiValidationError(
        `Invalid value in '${fieldName}'`,
      );
    }
  }
  if (items.length === 0) {
    throw new AgentApiValidationError(`'${fieldName}' must not be empty`);
  }
  return Array.from(new Set(items));
}

function parseOptionalMount(
  raw: unknown,
  fromQuery: boolean,
): string | undefined {
  if (raw === undefined || raw === null) return undefined;
  let str: string;
  if (fromQuery) {
    const v = extractSingleQueryValue(raw, "mount");
    if (v === undefined) return undefined;
    str = v;
  } else {
    if (typeof raw !== "string") {
      throw new AgentApiValidationError("'mount' must be a string");
    }
    str = raw.trim();
  }
  if (!str || str.length > 256 || !str.startsWith("/") || CONTROL_CHARS_RE.test(str)) {
    throw new AgentApiValidationError(
      "'mount' must be an absolute mount path starting with '/'",
    );
  }
  return redactMountForDisplay(normalizeMountPath(str));
}

function parsePlatforms(
  raw: unknown,
  fromQuery: boolean,
): PlatformType[] | undefined {
  const list = parseOptionalStringList(raw, "platform", fromQuery);
  if (!list) return undefined;
  const platforms: PlatformType[] = [];
  for (const item of list) {
    const lower = item.toLowerCase() as PlatformType;
    if (!VALID_PLATFORMS.has(lower)) {
      throw new AgentApiValidationError(
        `Unsupported platform '${item}' (allowed: dgx-spark, apple-silicon, linux-gpu, lucebox, http-endpoint)`,
      );
    }
    if (!platforms.includes(lower)) platforms.push(lower);
  }
  return platforms;
}

function parsePlacementConstraints(
  input: Record<string, unknown>,
  fromQuery: boolean,
  allowedKeys: Set<string>,
): AgentPlacementConstraints {
  const unknown = Object.keys(input).filter((k) => !allowedKeys.has(k));
  if (unknown.length > 0) {
    throw new AgentApiValidationError(
      `Unknown parameter(s): ${unknown.join(", ")} (allowed: ${Array.from(allowedKeys).join(", ")})`,
    );
  }

  const minAvailableMemoryGiB =
    parseOptionalNumber(input.minAvailableMemoryGiB, "minAvailableMemoryGiB", {
      fromQuery,
      min: PLACEMENT_LIMITS.minAvailableMemoryGiB.min,
      max: PLACEMENT_LIMITS.minAvailableMemoryGiB.max,
    }) ?? null;

  const minAvailableStorageGiB =
    parseOptionalNumber(
      input.minAvailableStorageGiB,
      "minAvailableStorageGiB",
      {
        fromQuery,
        min: PLACEMENT_LIMITS.minAvailableStorageGiB.min,
        max: PLACEMENT_LIMITS.minAvailableStorageGiB.max,
      },
    ) ?? null;

  const mount = parseOptionalMount(input.mount, fromQuery) ?? null;

  const requireFree =
    parseOptionalBoolean(input.requireFree, "requireFree", fromQuery) ?? true;

  const explicitMaxGpu = parseOptionalNumber(
    input.maxGpuUtilPct,
    "maxGpuUtilPct",
    {
      fromQuery,
      min: PLACEMENT_LIMITS.maxGpuUtilPct.min,
      max: PLACEMENT_LIMITS.maxGpuUtilPct.max,
    },
  );
  const maxGpuUtilPct =
    explicitMaxGpu !== undefined
      ? explicitMaxGpu
      : requireFree
        ? DEFAULT_FREE_MAX_GPU_UTIL_PCT
        : null;

  const explicitMaxReqs = parseOptionalNumber(
    input.maxActiveRequests,
    "maxActiveRequests",
    {
      fromQuery,
      min: PLACEMENT_LIMITS.maxActiveRequests.min,
      max: PLACEMENT_LIMITS.maxActiveRequests.max,
      integer: true,
    },
  );
  const maxActiveRequests =
    explicitMaxReqs !== undefined ? explicitMaxReqs : requireFree ? 0 : null;

  const requireDocker =
    parseOptionalBoolean(input.requireDocker, "requireDocker", fromQuery) ??
    false;

  const requireRdma =
    parseOptionalBoolean(input.requireRdma, "requireRdma", fromQuery) ?? false;

  const platform = parsePlatforms(input.platform, fromQuery) ?? null;
  const exclude = parseOptionalStringList(input.exclude, "exclude", fromQuery) ?? [];

  const minNodes =
    parseOptionalNumber(input.minNodes, "minNodes", {
      fromQuery,
      min: PLACEMENT_LIMITS.minNodes.min,
      max: PLACEMENT_LIMITS.minNodes.max,
      integer: true,
    }) ?? 1;

  let prefer: AgentPlacementPrefer = "balanced";
  if (input.prefer !== undefined && input.prefer !== null) {
    const rawPrefer = fromQuery
      ? extractSingleQueryValue(input.prefer, "prefer")
      : typeof input.prefer === "string"
        ? input.prefer.trim()
        : null;
    if (!rawPrefer || !VALID_PREFERS.has(rawPrefer as AgentPlacementPrefer)) {
      throw new AgentApiValidationError(
        `Invalid 'prefer' value '${String(input.prefer)}' (allowed: memory, storage, gpu-headroom, balanced)`,
      );
    }
    prefer = rawPrefer as AgentPlacementPrefer;
  }

  return {
    minAvailableMemoryGiB,
    minAvailableStorageGiB,
    mount,
    requireFree,
    maxGpuUtilPct,
    maxActiveRequests,
    requireDocker,
    requireRdma,
    platform,
    exclude,
    minNodes,
    prefer,
  };
}

// ---------------------------------------------------------------------------
// Placement Eligibility, Scoring & RDMA Group Solver
// ---------------------------------------------------------------------------

export function isNodeFree(summary: AgentNodeSummary): boolean {
  return summary.availability === "free";
}

export function evaluateNodeEligibility(
  summary: AgentNodeSummary,
  rawNode: NodeSnapshot,
  constraints: AgentPlacementConstraints,
  ctx?: NodeEnrichedContext,
  nowMs: number = Date.now(),
): AgentNodeEligibilityCheck {
  const reasons: string[] = [];

  // Exclude list
  if (
    constraints.exclude.some((ex) => matchesNodeIdentifier(summary, ex))
  ) {
    reasons.push("Node excluded by request");
  }

  // Platform filter
  if (
    constraints.platform &&
    !constraints.platform.includes(summary.platform)
  ) {
    reasons.push(
      `Platform '${summary.platform}' not in [${constraints.platform.join(", ")}]`,
    );
  }

  // Online / freshness checks
  if (summary.availability === "offline") {
    reasons.push(summary.busyReasons[0] ?? "Node is offline");
  } else if (summary.availability === "stale") {
    reasons.push(summary.busyReasons[0] ?? "Telemetry is stale");
  } else if (constraints.requireFree && summary.status !== "online") {
    reasons.push(
      `Node status is '${summary.status}' (requires 'online')`,
    );
  }

  // Critical alerts check when requireFree is true
  if (constraints.requireFree && summary.health.criticalCount > 0) {
    const titles = summary.health.alerts
      .filter((a) => a.severity === "critical")
      .map((a) => a.title)
      .join(", ");
    reasons.push(
      `Has ${summary.health.criticalCount} critical alert(s): ${titles}`,
    );
  }

  // Local GPU utilization ceiling (decoupled from default 15% availability classification)
  const rawGpuUtil = computeEffectiveGpuUtil(rawNode);
  if (constraints.maxGpuUtilPct !== null) {
    if (rawGpuUtil === null) {
      if (summary.availability !== "offline" && summary.availability !== "stale") {
        reasons.push("GPU utilization telemetry unavailable");
      }
    } else if (rawGpuUtil > constraints.maxGpuUtilPct) {
      reasons.push(
        `GPU utilization ${round1(rawGpuUtil)}% exceeds maxGpuUtilPct (${constraints.maxGpuUtilPct}%)`,
      );
    }
  } else if (
    constraints.requireFree &&
    rawGpuUtil === null &&
    summary.availability !== "offline" &&
    summary.availability !== "stale"
  ) {
    reasons.push("GPU utilization telemetry unavailable");
  }

  // Local active requests ceiling (decoupled from default availability classification)
  const localActiveReqs = computeNodeActiveRequests(rawNode);
  if (constraints.maxActiveRequests !== null) {
    if (localActiveReqs > constraints.maxActiveRequests) {
      reasons.push(
        `Active requests (${localActiveReqs}) exceeds maxActiveRequests (${constraints.maxActiveRequests})`,
      );
    }
  }

  // Separate TP follower/peer checks from local GPU/request thresholds so explicit
  // maxGpuUtilPct / maxActiveRequests overrides apply consistently and never get
  // silently overridden by the default 15% availability==="free" bucket.
  if (
    constraints.requireFree &&
    summary.availability !== "offline" &&
    summary.availability !== "stale"
  ) {
    if (ctx) {
      const tpPeers = ctx.tpPeersByNode.get(rawNode.id);
      if (tpPeers && tpPeers.size > 0) {
        for (const peerId of tpPeers) {
          const peer = ctx.nodeById.get(peerId);
          if (
            !peer ||
            peer.status !== "online" ||
            peer.stale ||
            peer.initializing
          ) {
            continue;
          }
          const peerReqs = computeNodeActiveRequests(peer);
          if (
            constraints.maxActiveRequests !== null &&
            peerReqs > constraints.maxActiveRequests
          ) {
            reasons.push(
              `TP ${rawNode.role} peer '${peer.id}' has ${peerReqs} active request${peerReqs === 1 ? "" : "s"} (exceeds maxActiveRequests=${constraints.maxActiveRequests})`,
            );
          }
          const peerGpu = computeEffectiveGpuUtil(peer);
          if (
            constraints.maxGpuUtilPct !== null &&
            peerGpu !== null &&
            peerGpu > constraints.maxGpuUtilPct
          ) {
            reasons.push(
              `TP ${rawNode.role} peer '${peer.id}' GPU utilization ${round1(peerGpu)}% exceeds maxGpuUtilPct (${constraints.maxGpuUtilPct}%)`,
            );
          }
        }
      }
    } else {
      const tpReasons = summary.busyReasons.filter((r) => r.startsWith("TP "));
      for (const tpReason of tpReasons) {
        reasons.push(tpReason);
      }
    }
  }

  // Memory requirement (P1-3: compare RAW bytes, never rounded 1-decimal GiB!)
  if (constraints.minAvailableMemoryGiB !== null) {
    const rawMemAvailBytes = rawNode.memory
      ? (rawNode.memory.availableBytes ?? rawNode.memory.freeBytes)
      : null;
    if (rawMemAvailBytes === null || !Number.isFinite(rawMemAvailBytes)) {
      reasons.push("Available memory telemetry unavailable");
    } else {
      const requiredBytes = constraints.minAvailableMemoryGiB * GiB;
      if (rawMemAvailBytes < requiredBytes) {
        const shownGiB = formatGiBForReason(
          rawMemAvailBytes,
          constraints.minAvailableMemoryGiB,
        );
        reasons.push(
          `Available memory ${shownGiB} GiB < required ${constraints.minAvailableMemoryGiB} GiB`,
        );
      }
    }
  }

  // Storage / Mount requirement (P1-3: compare RAW bytes, never rounded 1-decimal GiB!)
  // Enforces storageObservation usability (rejects stale/unavailable/unverified display-only volumes),
  // refuses matching against redacted private home paths, and never enumerates available mounts.
  if (constraints.mount !== null || constraints.minAvailableStorageGiB !== null) {
    const safeRequestedMount =
      constraints.mount !== null
        ? redactMountForDisplay(constraints.mount)
        : null;
    if (safeRequestedMount !== null && isRedactedOrPrivateMount(safeRequestedMount)) {
      reasons.push(
        `Mount '${safeRequestedMount}' cannot be matched against private redacted paths`,
      );
    } else {
      const rawVol = findRawVolumeForMount(rawNode, constraints.mount);
      if (!rawVol) {
        if (safeRequestedMount !== null) {
          reasons.push(`Mount '${safeRequestedMount}' not found on node`);
        } else {
          reasons.push("Local storage telemetry unavailable");
        }
      } else if (
        !isVolumeUsableForCapacity(rawVol, rawNode.storageObservation, nowMs)
      ) {
        const scopeLabel =
          rawVol.scope === "network"
            ? "Network storage"
            : rawVol.scope === "local"
              ? "Local storage"
              : "Storage";
        reasons.push(
          `${scopeLabel} telemetry is stale, unverified, or unavailable`,
        );
      } else if (constraints.minAvailableStorageGiB !== null) {
        const requiredBytes = constraints.minAvailableStorageGiB * GiB;
        if (rawVol.availBytes < requiredBytes) {
          const shownGiB = formatGiBForReason(
            rawVol.availBytes,
            constraints.minAvailableStorageGiB,
          );
          const safeVolMount = redactMountForDisplay(rawVol.mount);
          reasons.push(
            `Available storage on '${safeVolMount}' is ${shownGiB} GiB < required ${constraints.minAvailableStorageGiB} GiB`,
          );
        }
      }
    }
  }

  // Docker requirement
  if (constraints.requireDocker && !summary.docker.canHostContainer) {
    if (summary.docker.installed === false) {
      reasons.push("Docker is not installed");
    } else if (summary.docker.running === false) {
      reasons.push("Docker daemon is installed but not running");
    } else if (summary.docker.installed === null) {
      reasons.push("Docker daemon status unknown (not detected as running)");
    } else {
      reasons.push("Node cannot host Docker containers in its current state");
    }
  }

  // RDMA requirement
  if (constraints.requireRdma) {
    const totalUpRdma =
      summary.interconnect.roceUpPorts + summary.interconnect.tbRdmaUpPorts;
    if (totalUpRdma === 0) {
      reasons.push("No active RoCEv2 or Thunderbolt RDMA ports");
    }
  }

  return {
    eligible: reasons.length === 0,
    reasons,
  };
}

function buildCandidateSummary(
  node: AgentNodeSummary,
  mount: string | null,
  rawNode?: NodeSnapshot | null,
  nowMs: number = Date.now(),
): string {
  const parts: string[] = [node.availability];
  if (node.memory.availableGiB !== null) {
    parts.push(`${node.memory.availableGiB} GiB RAM free`);
  }
  const vol = findVolumeForMount(node, mount, rawNode, nowMs);
  if (vol) {
    parts.push(`${vol.availableGiB} GiB free on ${vol.mount}`);
  }
  if (node.gpu.utilPct !== null) {
    parts.push(`GPU ${node.gpu.utilPct}%`);
  }
  if (node.docker.canHostContainer) {
    parts.push("Docker ready");
  }
  if (node.interconnect.roceUpPorts > 0) {
    parts.push(`${node.interconnect.roceUpPorts}×RoCE UP`);
  } else if (node.interconnect.tbRdmaUpPorts > 0) {
    parts.push(`${node.interconnect.tbRdmaUpPorts}×TB5 RDMA UP`);
  }
  return parts.join(" · ");
}

function scoreEligibleNodes(
  nodes: AgentNodeSummary[],
  constraints: AgentPlacementConstraints,
  nodeById?: ReadonlyMap<string, NodeSnapshot>,
  nowMs: number = Date.now(),
): AgentPlacementCandidate[] {
  if (nodes.length === 0) return [];

  let maxMem = 1;
  let maxDisk = 1;
  for (const n of nodes) {
    if (n.memory.availableGiB !== null && n.memory.availableGiB > maxMem) {
      maxMem = n.memory.availableGiB;
    }
    const vol = findVolumeForMount(
      n,
      constraints.mount,
      nodeById?.get(n.id),
      nowMs,
    );
    if (vol && vol.availableGiB > maxDisk) {
      maxDisk = vol.availableGiB;
    }
  }

  const weights =
    constraints.prefer === "memory"
      ? { mem: 0.7, disk: 0.1, gpu: 0.2 }
      : constraints.prefer === "storage"
        ? { mem: 0.15, disk: 0.7, gpu: 0.15 }
        : constraints.prefer === "gpu-headroom"
          ? { mem: 0.2, disk: 0.1, gpu: 0.7 }
          : { mem: 0.4, disk: 0.25, gpu: 0.35 };

  const candidates: AgentPlacementCandidate[] = nodes.map((n) => {
    const rawNode = nodeById?.get(n.id);
    const memRatio = Math.max(0, (n.memory.availableGiB ?? 0) / maxMem);
    const vol = findVolumeForMount(n, constraints.mount, rawNode, nowMs);
    const diskRatio = Math.max(0, (vol?.availableGiB ?? 0) / maxDisk);
    const gpuUtil = n.gpu.utilPct ?? 50;
    const gpuHeadroom = Math.max(0, Math.min(1, (100 - gpuUtil) / 100));

    let score =
      (weights.mem * memRatio +
        weights.disk * diskRatio +
        weights.gpu * gpuHeadroom) *
      100;

    if (n.availability === "active") score -= 8;
    else if (n.availability === "busy") score -= 22;
    if (n.gpu.throttling) score -= 10;
    if (n.health.warningCount > 0) score -= Math.min(8, n.health.warningCount * 3);
    if (n.health.criticalCount > 0) score -= 20;

    const clamped = round1(Math.max(0, Math.min(100, score)));
    return {
      node: n,
      score: clamped,
      summary: buildCandidateSummary(n, constraints.mount, rawNode, nowMs),
    };
  });

  candidates.sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    const memDiff =
      (b.node.memory.availableGiB ?? 0) - (a.node.memory.availableGiB ?? 0);
    if (memDiff !== 0) return memDiff;
    return a.node.id.localeCompare(b.node.id);
  });

  return candidates;
}

interface RdmaEdge {
  target: string;
  kind: "roce" | "thunderbolt";
}

export function findBestPlacementGroup(
  eligible: AgentPlacementCandidate[],
  snapshot: ClusterSnapshot,
  constraints: AgentPlacementConstraints,
  nowMs: number = Date.now(),
): AgentPlacementGroup | null {
  const k = constraints.minNodes;
  if (eligible.length < k) return null;

  const eligibleById = new Map(eligible.map((c) => [c.node.id, c]));
  const rawNodeById = new Map(snapshot.nodes.map((n) => [n.id, n]));

  // Build adjacency map for CONFIRMED active RDMA links (RoCEv2 / TB5 RDMA) among eligible nodes.
  // P1-2: Exclude `inferred` visual-only links from strict RDMA group placement!
  const adj = new Map<string, RdmaEdge[]>();
  for (const c of eligible) {
    adj.set(c.node.id, []);
  }
  for (const link of snapshot.topology.links) {
    if (link.kind !== "roce" && link.kind !== "thunderbolt") continue;
    if (link.stale || link.inferred) continue;
    if (link.state !== "up" && link.state !== "degraded") continue;
    if (!eligibleById.has(link.sourceNodeId) || !eligibleById.has(link.targetNodeId)) {
      continue;
    }
    adj.get(link.sourceNodeId)!.push({
      target: link.targetNodeId,
      kind: link.kind,
    });
    adj.get(link.targetNodeId)!.push({
      target: link.sourceNodeId,
      kind: link.kind,
    });
  }

  // Find connected components over eligible nodes
  const visited = new Set<string>();
  const components: string[][] = [];
  for (const c of eligible) {
    if (visited.has(c.node.id)) continue;
    const comp: string[] = [];
    const queue = [c.node.id];
    visited.add(c.node.id);
    while (queue.length > 0) {
      const cur = queue.shift()!;
      comp.push(cur);
      for (const edge of adj.get(cur) ?? []) {
        if (!visited.has(edge.target)) {
          visited.add(edge.target);
          queue.push(edge.target);
        }
      }
    }
    if (comp.length >= k) {
      components.push(comp);
    }
  }

  // Evaluate connected subsets of size k from each qualifying component
  const buildGroupObj = (
    nodeIds: string[],
    connected: boolean,
  ): AgentPlacementGroup => {
    const members = nodeIds
      .map((id) => eligibleById.get(id)!)
      .sort((a, b) => b.score - a.score || a.node.id.localeCompare(b.node.id));
    const memberSet = new Set(nodeIds);
    const kinds = new Set<"roce" | "thunderbolt">();
    let internalEdges = 0;
    for (const id of nodeIds) {
      for (const edge of adj.get(id) ?? []) {
        if (memberSet.has(edge.target) && id < edge.target) {
          kinds.add(edge.kind);
          internalEdges += 1;
        }
      }
    }
    const interconnect: AgentPlacementGroup["interconnect"] = !connected
      ? "none"
      : kinds.size === 1
        ? Array.from(kinds)[0]!
        : kinds.size > 1
          ? "mixed"
          : "none";

    const avgScore =
      members.reduce((sum, m) => sum + m.score, 0) / members.length;
    const totalAvailableMemoryGiB = round1(
      members.reduce((sum, m) => sum + (m.node.memory.availableGiB ?? 0), 0),
    );
    const diskAvail = members
      .map(
        (m) =>
          findVolumeForMount(
            m.node,
            constraints.mount,
            rawNodeById.get(m.node.id),
            nowMs,
          )?.availableGiB ?? null,
      )
      .filter((v): v is number => v !== null);
    const minAvailableStorageGiB =
      diskAvail.length === members.length ? round1(Math.min(...diskAvail)) : null;

    // Slight bonus for higher mesh connectivity (e.g., direct clique / ring segment)
    const densityBonus = connected ? Math.min(5, internalEdges) : 0;
    const groupScore = round1(Math.min(100, avgScore + densityBonus));

    const fabricLabel =
      interconnect === "roce"
        ? "RoCEv2 mesh"
        : interconnect === "thunderbolt"
          ? "TB5 RDMA link"
          : interconnect === "mixed"
            ? "mixed RDMA"
            : "non-RDMA";

    const summary = `${members.map((m) => m.node.id).join(" + ")} (${fabricLabel} · ${totalAvailableMemoryGiB} GiB combined RAM free${minAvailableStorageGiB !== null ? ` · min ${minAvailableStorageGiB} GiB disk free` : ""})`;

    return {
      nodeIds: members.map((m) => m.node.id),
      nodes: members.map((m) => m.node),
      interconnect,
      connected,
      score: groupScore,
      totalAvailableMemoryGiB,
      minAvailableStorageGiB,
      summary,
    };
  };

  const best: {
    connected: {
      group: AgentPlacementGroup;
      edgeCount: number;
    } | null;
  } = { connected: null };

  for (const comp of components) {
    // Sort component members by individual score desc
    const sortedComp = comp
      .slice()
      .sort(
        (a, b) =>
          (eligibleById.get(b)?.score ?? 0) - (eligibleById.get(a)?.score ?? 0),
      );

    // Search connected subsets of size k starting from each seed in the component
    // (bounded cleanly for small cluster sizes <= 16)
    const seenSubsets = new Set<string>();
    const considerSubset = (subset: string[]) => {
      const key = subset.slice().sort().join(",");
      if (seenSubsets.has(key)) return;
      seenSubsets.add(key);

      const memberSet = new Set(subset);
      let edgeCount = 0;
      for (const id of subset) {
        for (const edge of adj.get(id) ?? []) {
          if (memberSet.has(edge.target) && id < edge.target) {
            edgeCount += 1;
          }
        }
      }
      const group = buildGroupObj(subset, true);
      const cur = best.connected;
      if (
        !cur ||
        group.score > cur.group.score ||
        (group.score === cur.group.score && edgeCount > cur.edgeCount) ||
        (group.score === cur.group.score &&
          edgeCount === cur.edgeCount &&
          group.totalAvailableMemoryGiB > cur.group.totalAvailableMemoryGiB)
      ) {
        best.connected = { group, edgeCount };
      }
    };

    // P1-1: Fast short-circuit when k === component.length (O(1) instead of k! permutations)
    if (k === sortedComp.length) {
      considerSubset(sortedComp);
      continue;
    }

    const runGreedyExpansion = () => {
      for (const seed of sortedComp) {
        const subset = [seed];
        const subsetSet = new Set(subset);
        while (subset.length < k) {
          let bestNext: string | null = null;
          let bestNextScore = -1;
          for (const id of subset) {
            for (const edge of adj.get(id) ?? []) {
              if (subsetSet.has(edge.target)) continue;
              const sc = eligibleById.get(edge.target)?.score ?? 0;
              if (
                sc > bestNextScore ||
                (sc === bestNextScore &&
                  bestNext !== null &&
                  edge.target.localeCompare(bestNext) < 0)
              ) {
                bestNextScore = sc;
                bestNext = edge.target;
              }
            }
          }
          if (!bestNext) break;
          subset.push(bestNext);
          subsetSet.add(bestNext);
        }
        if (subset.length === k) {
          considerSubset(subset);
        }
      }
    };

    if (sortedComp.length <= 12) {
      // P1-1: Memoize canonical intermediate subsets + enforce hard expansion budget
      // so worst-case latency on dense graphs (e.g. K12) stays well under 5ms!
      const MAX_EXPANSIONS = 5000;
      let expansions = 0;
      let budgetExhausted = false;
      const visitedIntermediate = new Set<string>();

      const dfs = (subset: string[], frontier: Set<string>) => {
        if (budgetExhausted) return;
        expansions += 1;
        if (expansions > MAX_EXPANSIONS) {
          budgetExhausted = true;
          return;
        }
        if (subset.length === k) {
          considerSubset(subset);
          return;
        }
        const candidates = Array.from(frontier).sort(
          (a, b) =>
            (eligibleById.get(b)?.score ?? 0) -
              (eligibleById.get(a)?.score ?? 0) || a.localeCompare(b),
        );
        for (const next of candidates) {
          if (budgetExhausted) return;
          const nextSubset = [...subset, next];
          const canonicalKey = nextSubset.slice().sort().join(",");
          if (visitedIntermediate.has(canonicalKey)) continue;
          visitedIntermediate.add(canonicalKey);

          if (nextSubset.length === k) {
            considerSubset(nextSubset);
            if (seenSubsets.size >= 500) {
              budgetExhausted = true;
              return;
            }
            continue;
          }

          const nextFrontier = new Set(frontier);
          nextFrontier.delete(next);
          for (const edge of adj.get(next) ?? []) {
            if (!nextSubset.includes(edge.target)) {
              nextFrontier.add(edge.target);
            }
          }
          dfs(nextSubset, nextFrontier);
        }
      };

      for (const seed of sortedComp) {
        if (budgetExhausted) break;
        visitedIntermediate.add(seed);
        const initFrontier = new Set<string>();
        for (const edge of adj.get(seed) ?? []) {
          initFrontier.add(edge.target);
        }
        dfs([seed], initFrontier);
      }

      if (budgetExhausted) {
        // Deterministic greedy fallback guarantees strong high-score coverage if budget hit
        runGreedyExpansion();
      }
    } else {
      runGreedyExpansion();
    }
  }

  if (best.connected) {
    return best.connected.group;
  }

  // If RDMA was explicitly required, do NOT return an unconnected group
  if (constraints.requireRdma) {
    return null;
  }

  // Otherwise fall back to top k eligible nodes
  return buildGroupObj(
    eligible.slice(0, k).map((c) => c.node.id),
    false,
  );
}

// ---------------------------------------------------------------------------
// Inference Endpoints Builder
// ---------------------------------------------------------------------------

interface InternalEndpointRow extends AgentEndpointSummary {
  _isLocalNode: boolean;
  _parentFreshOnline: boolean;
  _inferenceAuthBlocked: boolean;
}

export function buildEndpointCatalog(
  snapshot: ClusterSnapshot,
  configs: NodeConfig[],
): InternalEndpointRow[] {
  const configById = new Map(configs.map((c) => [c.id, c]));
  const rows: InternalEndpointRow[] = [];

  for (const node of snapshot.nodes) {
    const cfg = configById.get(node.id);
    const isLocalNode = Boolean(cfg?.isLocal || cfg?.connection === "local");
    const parentFreshOnline =
      node.status === "online" && !node.stale && !node.initializing;

    for (const eng of node.engines) {
      // P2-11: Preserve explicitly empty `residentModels: []` (NEVER fall back to full installed catalog!)
      const residentModels = Array.isArray(eng.residentModels)
        ? eng.residentModels.slice()
        : eng.models.length > 0
          ? eng.models.slice()
          : eng.model
            ? [eng.model]
            : [];

      const currentlyActiveModels = Array.isArray(eng.currentlyActiveModels)
        ? eng.currentlyActiveModels.slice()
        : undefined;

      const inferenceAuthBlocked =
        eng.extra?.authScope === "inference" ||
        (eng.extra?.authRequired === true &&
          eng.extra?.authScope !== "telemetry") ||
        (eng.extra?.authProtected === true &&
          eng.extra?.authScope !== "telemetry");

      rows.push({
        nodeId: node.id,
        nodeName: node.name,
        platform: node.platform,
        backend: eng.backend,
        version: eng.version,
        status: eng.status,
        model: eng.model,
        ...resolveServedModels(eng),
        activeModels: eng.activeModels ? eng.activeModels.slice() : [],
        ...(currentlyActiveModels !== undefined
          ? { currentlyActiveModels }
          : {}),
        residentModels,
        endpoint: eng.endpoint ?? null,
        bindAddress: eng.bindAddress ?? null,
        loopbackOnly: isEndpointLoopbackOnly(eng),
        ...(eng.httpReachable !== undefined
          ? { httpReachable: eng.httpReachable }
          : {}),
        ...(eng.directHttpReachable !== undefined
          ? { directHttpReachable: eng.directHttpReachable }
          : {}),
        contextLength: eng.contextLength,
        vision: eng.vision,
        drafter: eng.drafter,
        decodeTps: eng.decodeTps,
        prefillTps: eng.prefillTps,
        activeRequests: eng.activeRequests,
        waitingRequests: eng.slots.waiting,
        slotsTotal: eng.slots.total ?? eng.parallelSlots,
        slotsAvailable: computeSlotsAvailable(eng),
        kvCachePct: eng.kvCachePct,
        tpSize: eng.tpSize,
        role: eng.role,
        _isLocalNode: isLocalNode,
        _parentFreshOnline: parentFreshOnline,
        _inferenceAuthBlocked: inferenceAuthBlocked,
      });
    }
  }

  rows.sort((a, b) => {
    const statusOrder = (s: AgentEndpointSummary["status"]) =>
      s === "online" ? 0 : s === "warming" ? 1 : s === "degraded" ? 2 : 3;
    const sDiff = statusOrder(a.status) - statusOrder(b.status);
    if (sDiff !== 0) return sDiff;
    const reqDiff = (b.activeRequests ?? 0) - (a.activeRequests ?? 0);
    if (reqDiff !== 0) return reqDiff;
    const tpsDiff = (b.decodeTps ?? 0) - (a.decodeTps ?? 0);
    if (tpsDiff !== 0) return tpsDiff;
    return a.nodeId.localeCompare(b.nodeId);
  });

  return rows;
}

// ---------------------------------------------------------------------------
// OpenAPI 3.1 Specification
// ---------------------------------------------------------------------------

function buildOpenApiSpec(
  version: string,
  opts?: { readAuthRequired?: boolean },
): Record<string, unknown> {
  const readAuthRequired = Boolean(opts?.readAuthRequired);
  const errorSchema = {
    type: "object",
    required: ["error"],
    properties: {
      error: { type: "string" },
      availableNodeIds: {
        type: "array",
        items: { type: "string" },
      },
      matchingNodeIds: {
        type: "array",
        items: { type: "string" },
      },
    },
  };

  const placementQueryParams = [
    {
      name: "minAvailableMemoryGiB",
      in: "query",
      schema: {
        type: "number",
        minimum: PLACEMENT_LIMITS.minAvailableMemoryGiB.min,
        maximum: PLACEMENT_LIMITS.minAvailableMemoryGiB.max,
      },
      description: "Minimum available unified/system memory in GiB (evaluated against raw bytes).",
    },
    {
      name: "minAvailableStorageGiB",
      in: "query",
      schema: {
        type: "number",
        minimum: PLACEMENT_LIMITS.minAvailableStorageGiB.min,
        maximum: PLACEMENT_LIMITS.minAvailableStorageGiB.max,
      },
      description: "Minimum available disk space in GiB on the target mount (evaluated against raw bytes).",
    },
    {
      name: "mount",
      in: "query",
      schema: { type: "string" },
      description:
        "Mount path to check storage against (defaults to '/' on Linux/DGX or '/System/Volumes/Data' on macOS).",
    },
    {
      name: "requireFree",
      in: "query",
      schema: { type: "boolean", default: true },
      description:
        "Require online, fresh telemetry, no critical alerts, and GPU/request activity within thresholds.",
    },
    {
      name: "maxGpuUtilPct",
      in: "query",
      schema: {
        type: "number",
        minimum: PLACEMENT_LIMITS.maxGpuUtilPct.min,
        maximum: PLACEMENT_LIMITS.maxGpuUtilPct.max,
      },
      description:
        "Maximum allowed GPU utilization % (inclusive <= boundary; defaults to 15 when requireFree is true).",
    },
    {
      name: "maxActiveRequests",
      in: "query",
      schema: {
        type: "integer",
        minimum: PLACEMENT_LIMITS.maxActiveRequests.min,
        maximum: PLACEMENT_LIMITS.maxActiveRequests.max,
      },
      description:
        "Maximum allowed active inference requests (defaults to 0 when requireFree is true).",
    },
    {
      name: "requireDocker",
      in: "query",
      schema: { type: "boolean", default: false },
      description:
        "Require a running Docker daemon capable of hosting containers.",
    },
    {
      name: "requireRdma",
      in: "query",
      schema: { type: "boolean", default: false },
      description:
        "Require active RoCEv2 or Thunderbolt 5 RDMA interconnect (and confirmed connected RDMA mesh when minNodes > 1).",
    },
    {
      name: "platform",
      in: "query",
      schema: { type: "string" },
      description:
        "Platform filter (comma-separated or repeated): dgx-spark, apple-silicon, linux-gpu, lucebox, http-endpoint.",
    },
    {
      name: "exclude",
      in: "query",
      schema: { type: "string" },
      description:
        "Node IDs/names/hosts to exclude (comma-separated or repeated).",
    },
    {
      name: "minNodes",
      in: "query",
      schema: {
        type: "integer",
        minimum: PLACEMENT_LIMITS.minNodes.min,
        maximum: PLACEMENT_LIMITS.minNodes.max,
        default: 1,
      },
      description:
        "Number of nodes needed. When > 1, also solves for connected RDMA peer groups.",
    },
    {
      name: "prefer",
      in: "query",
      schema: {
        type: "string",
        enum: ["memory", "storage", "gpu-headroom", "balanced"],
        default: "balanced",
      },
      description: "Scoring preference for ranking eligible nodes.",
    },
  ];

  const nodeCheckQueryParams = placementQueryParams.filter((p) =>
    NODE_CHECK_ALLOWED_KEYS.has(p.name),
  );

  const unauthorizedResponse = readAuthRequired
    ? {
        "401": {
          description:
            "Unauthorized: valid Bearer token (POLYDASH_READ_TOKEN or POLYDASH_TOKEN) or polydash_session cookie required when POLYDASH_AUTH_READ is enabled",
          content: { "application/json": { schema: errorSchema } },
        },
      }
    : {};

  return {
    openapi: "3.1.0",
    info: {
      title: "polydash Agent & Placement API",
      version,
      description: readAuthRequired
        ? "Read-only, token-efficient cluster discovery, workload placement, and live inference endpoint catalog API. Read authentication is enabled on this server (POLYDASH_AUTH_READ): /api/agent/*, /api/snapshot, /api/nodes/:id/history, /ws, and root discovery docs (/llms.txt, /llms-full.txt, /AGENTS.md, /.well-known/agent.json) all require Authorization: Bearer <POLYDASH_READ_TOKEN|POLYDASH_TOKEN> or a polydash_session cookie. Only /api/health, /api/auth/status, /api/auth/session, /api/auth/logout, and static SPA shell assets remain public."
        : "Read-only, token-efficient cluster discovery, workload placement, and live inference endpoint catalog API for lab agents and automation scripts.",
    },
    servers: [{ url: "/" }],
    security: readAuthRequired
      ? [{ bearerAuth: [] }, { sessionCookie: [] }]
      : [{}, { bearerAuth: [] }, { sessionCookie: [] }],
    paths: {
      "/api/agent": {
        get: {
          operationId: "getAgentDiscovery",
          summary: "Discover Agent API endpoints and live cluster counts",
          responses: {
            "200": {
              description: "Discovery document with live fleet summary counts",
              content: {
                "application/json": {
                  schema: { $ref: "#/components/schemas/AgentDiscoveryResponse" },
                },
              },
            },
            ...unauthorizedResponse,
          },
        },
      },
      "/api/agent/openapi.json": {
        get: {
          operationId: "getAgentOpenApiSpec",
          summary: "OpenAPI 3.1 JSON specification for /api/agent/*",
          responses: {
            "200": {
              description: "OpenAPI 3.1 specification document",
              content: {
                "application/json": {
                  schema: { type: "object" },
                },
              },
            },
            ...unauthorizedResponse,
          },
        },
      },
      "/api/agent/nodes": {
        get: {
          operationId: "listAgentNodes",
          summary: "List concise, token-efficient node summaries across the lab",
          parameters: [
            {
              name: "platform",
              in: "query",
              schema: { type: "string" },
              description:
                "Filter by platform (comma-separated): dgx-spark, apple-silicon, linux-gpu, lucebox, http-endpoint.",
            },
            {
              name: "availability",
              in: "query",
              schema: { type: "string" },
              description:
                "Filter by availability (comma-separated): free, active, busy, unknown, offline, stale.",
            },
            {
              name: "dockerOnly",
              in: "query",
              schema: { type: "boolean" },
              description: "Only include nodes where docker.canHostContainer is true.",
            },
            {
              name: "freeOnly",
              in: "query",
              schema: { type: "boolean" },
              description: "Only include nodes with availability === 'free'.",
            },
          ],
          responses: {
            "200": {
              description: "Filtered node summaries",
              content: {
                "application/json": {
                  schema: { $ref: "#/components/schemas/AgentNodesResponse" },
                },
              },
            },
            "400": {
              description: "Invalid query parameter",
              content: { "application/json": { schema: errorSchema } },
            },
            ...unauthorizedResponse,
          },
        },
      },
      "/api/agent/nodes/{id}": {
        get: {
          operationId: "getAgentNode",
          summary:
            "Get a single node summary by id, name (with/without .local), or sshHost, with optional eligibility check",
          parameters: [
            {
              name: "id",
              in: "path",
              required: true,
              schema: { type: "string" },
              description: "Node id, hostname/name (with or without .local), or sshHost.",
            },
            ...nodeCheckQueryParams,
          ],
          responses: {
            "200": {
              description: "Node summary and optional eligibility check",
              content: {
                "application/json": {
                  schema: { $ref: "#/components/schemas/AgentNodeDetailResponse" },
                },
              },
            },
            "400": {
              description: "Invalid query parameter",
              content: { "application/json": { schema: errorSchema } },
            },
            ...unauthorizedResponse,
            "404": {
              description: "Node not found",
              content: { "application/json": { schema: errorSchema } },
            },
            "409": {
              description: "Ambiguous node alias matching multiple nodes",
              content: { "application/json": { schema: errorSchema } },
            },
          },
        },
      },
      "/api/agent/placement": {
        get: {
          operationId: "queryPlacementGet",
          summary: "Solve workload placement constraints via query parameters",
          parameters: placementQueryParams,
          responses: {
            "200": {
              description: "Placement solution with eligible/ineligible breakdown",
              content: {
                "application/json": {
                  schema: { $ref: "#/components/schemas/AgentPlacementResponse" },
                },
              },
            },
            "400": {
              description: "Invalid placement constraint",
              content: { "application/json": { schema: errorSchema } },
            },
            ...unauthorizedResponse,
          },
        },
        post: {
          operationId: "queryPlacementPost",
          summary:
            "Solve workload placement constraints via JSON body (read-only, 16kb limit)",
          requestBody: {
            required: false,
            content: {
              "application/json": {
                schema: { $ref: "#/components/schemas/AgentPlacementRequest" },
              },
            },
          },
          responses: {
            "200": {
              description: "Placement solution with eligible/ineligible breakdown",
              content: {
                "application/json": {
                  schema: { $ref: "#/components/schemas/AgentPlacementResponse" },
                },
              },
            },
            "400": {
              description: "Invalid JSON or placement constraint",
              content: { "application/json": { schema: errorSchema } },
            },
            ...unauthorizedResponse,
            "413": {
              description: "Request body exceeds 16kb limit",
              content: { "application/json": { schema: errorSchema } },
            },
            "415": {
              description: "Unsupported Content-Type for non-empty request body",
              content: { "application/json": { schema: errorSchema } },
            },
          },
        },
      },
      "/api/agent/endpoints": {
        get: {
          operationId: "listAgentEndpoints",
          summary: "List live inference endpoints across all nodes",
          parameters: [
            {
              name: "model",
              in: "query",
              schema: { type: "string" },
              description:
                "Case-insensitive substring match against model, servedModel / servedModels (routable API IDs), resident, and active models.",
            },
            {
              name: "backend",
              in: "query",
              schema: { type: "string" },
              description:
                "Filter by backend name (comma-separated across 22 backends: ds41-fast, tensorfold, hyperflare, nemochonk, strata, tundra, splash, mtplx, nativ, mlx-serve, omlx, sushi, anemll-forge, kaillm, vllm, sglang, llama.cpp, ollama, comfyui, localcode, lucebox, openai-compat; legacy alias 'flare' maps to 'hyperflare').",
            },
            {
              name: "node",
              in: "query",
              schema: { type: "string" },
              description: "Filter by node id, name (with/without .local), or sshHost.",
            },
            {
              name: "reachableOnly",
              in: "query",
              schema: { type: "boolean", default: false },
              description:
                'Return only engines with status === "online" (excluding offline, degraded, and warming engines) on fresh online parent nodes with positive direct HTTP reachability (directHttpReachable: true), a validated non-loopback, non-wildcard HTTP(S) endpoint URL, and non-loopback bind.',
            },
            {
              name: "activeOnly",
              in: "query",
              schema: { type: "boolean", default: false },
              description:
                "Require a fresh online parent node, non-offline engine, and active requests, live TPS, or currentlyActiveModels.",
            },
            {
              name: "includeSidecars",
              in: "query",
              schema: { type: "boolean", default: false },
              description: "Include sidecar engines (excluded by default).",
            },
          ],
          responses: {
            "200": {
              description: "Catalog of live inference endpoints",
              content: {
                "application/json": {
                  schema: { $ref: "#/components/schemas/AgentEndpointsResponse" },
                },
              },
            },
            "400": {
              description: "Invalid query parameter",
              content: { "application/json": { schema: errorSchema } },
            },
            ...unauthorizedResponse,
          },
        },
      },
      "/api/agent/models": {
        get: {
          operationId: "listAgentModels",
          summary:
            "List unified opt-in on-disk cached models and live-served engine models across nodes",
          parameters: [
            {
              name: "model",
              in: "query",
              schema: { type: "string" },
              description:
                "Case-insensitive substring match against modelId, displayName, and servedModel.",
            },
            {
              name: "format",
              in: "query",
              schema: {
                type: "string",
                enum: ["gguf", "mlx", "safetensors", "ollama", "pytorch", "unknown"],
              },
              description: "Filter by model artifact format.",
            },
            {
              name: "node",
              in: "query",
              schema: { type: "string" },
              description: "Filter by node id, name (with/without .local), or sshHost.",
            },
            {
              name: "state",
              in: "query",
              schema: {
                type: "string",
                enum: ["cached", "catalog", "loaded", "active"],
              },
              description:
                "Filter by independent model state flag (cached on disk on opted-in nodes, in engine catalog, resident/loaded in memory, or actively generating).",
            },
          ],
          responses: {
            "200": {
              description:
                "Unified opt-in cached and live-served model inventory (never exposes raw paths or non-opted-in on-disk caches)",
              content: {
                "application/json": {
                  schema: { $ref: "#/components/schemas/AgentModelsResponse" },
                },
              },
            },
            "400": {
              description: "Invalid query parameter",
              content: { "application/json": { schema: errorSchema } },
            },
            ...unauthorizedResponse,
          },
        },
      },
    },
    components: {
      securitySchemes: {
        bearerAuth: {
          type: "http",
          scheme: "bearer",
          description:
            "Bearer token using POLYDASH_READ_TOKEN (least-privilege read-only) or POLYDASH_TOKEN (admin + read) when POLYDASH_AUTH_READ is enabled.",
        },
        sessionCookie: {
          type: "apiKey",
          in: "cookie",
          name: "polydash_session",
          description:
            "HttpOnly SameSite=Strict browser session cookie minted via POST /api/auth/session.",
        },
      },
      schemas: {
        AgentDiscoveryResponse: {
          type: "object",
          required: [
            "name",
            "version",
            "generatedAt",
            "readOnly",
            "openapiUrl",
            "docsHint",
            "cluster",
            "endpoints",
          ],
          properties: {
            name: { type: "string" },
            version: { type: "string" },
            generatedAt: { type: "integer" },
            readOnly: { type: "boolean", const: true },
            openapiUrl: { type: "string" },
            docsHint: { type: "string" },
            cluster: {
              type: "object",
              required: [
                "nodesTotal",
                "nodesOnline",
                "freeNodes",
                "activeNodes",
                "busyNodes",
                "dockerReadyNodes",
                "activeEndpoints",
              ],
              properties: {
                nodesTotal: { type: "integer" },
                nodesOnline: { type: "integer" },
                freeNodes: { type: "integer" },
                activeNodes: { type: "integer" },
                busyNodes: { type: "integer" },
                unknownNodes: { type: "integer" },
                dockerReadyNodes: { type: "integer" },
                activeEndpoints: { type: "integer" },
                estimatedApiCostUsd: {
                  type: "number",
                  description:
                    "Estimated hosted API equivalent cost in USD across all tracked tokens.",
                },
              },
            },
            endpoints: {
              type: "array",
              items: {
                type: "object",
                required: ["method", "path", "description"],
                properties: {
                  method: { type: "string", enum: ["GET", "POST"] },
                  path: { type: "string" },
                  description: { type: "string" },
                  queryParams: { type: "array", items: { type: "string" } },
                  bodyFields: { type: "array", items: { type: "string" } },
                },
              },
            },
          },
        },
        AgentStorageVolume: {
          type: "object",
          required: ["mount", "totalGiB", "availableGiB", "usedPct"],
          properties: {
            mount: { type: "string" },
            totalGiB: { type: "number" },
            availableGiB: { type: "number" },
            usedPct: { type: "number" },
            fsType: {
              type: ["string", "null"],
              description:
                "Optional filesystem type (e.g. 'ext4', 'apfs', 'nfs4', 'smbfs').",
            },
            scope: {
              type: "string",
              enum: ["local", "network"],
              description:
                "Explicit local vs. network mount classification. Default placement without an explicit 'mount' selects local volumes only.",
            },
          },
        },
        AgentNodeEngineSummary: {
          type: "object",
          required: [
            "backend",
            "model",
            "activeModels",
            "role",
            "endpoint",
            "loopbackOnly",
            "status",
            "decodeTps",
            "activeRequests",
            "slotsAvailable",
          ],
          properties: {
            backend: { type: "string" },
            model: { type: ["string", "null"] },
            servedModel: {
              type: ["string", "null"],
              description:
                "Optional routable OpenAI API model ID when distinct from the display model name (e.g. 'kaillm' when model displays a GGUF name).",
            },
            servedModels: {
              type: "array",
              items: { type: "string" },
              description:
                "Optional list of routable OpenAI API model IDs when distinct from display model names.",
            },
            activeModels: { type: "array", items: { type: "string" } },
            role: {
              type: "string",
              enum: ["head", "follower", "standalone", "sidecar"],
            },
            endpoint: { type: ["string", "null"] },
            loopbackOnly: { type: "boolean" },
            status: {
              type: "string",
              enum: ["online", "warming", "degraded", "offline"],
            },
            decodeTps: { type: ["number", "null"] },
            activeRequests: { type: ["integer", "null"] },
            slotsAvailable: { type: ["integer", "null"] },
          },
        },
        AgentNodeSummary: {
          type: "object",
          required: [
            "id",
            "name",
            "platform",
            "chip",
            "status",
            "stale",
            "observedAt",
            "ageMs",
            "sshHost",
            "lanIp",
            "tailscaleIp",
            "isLocal",
            "availability",
            "busyReasons",
            "gpu",
            "cpu",
            "ane",
            "memory",
            "storage",
            "docker",
            "interconnect",
            "engines",
            "health",
          ],
          properties: {
            id: { type: "string" },
            name: { type: "string" },
            platform: {
              type: "string",
              enum: [
                "dgx-spark",
                "apple-silicon",
                "linux-gpu",
                "lucebox",
                "http-endpoint",
              ],
            },
            chip: { type: "string" },
            status: {
              type: "string",
              enum: ["online", "degraded", "offline", "sleeping"],
            },
            stale: { type: "boolean" },
            sleepTolerant: {
              type: "boolean",
              description:
                'Present and true only when the node is configured as sleep-tolerant (suppresses critical offline alerts while still honestly reporting status: "offline", stale: true, and availability: "offline").',
            },
            observedAt: { type: ["integer", "null"] },
            ageMs: { type: ["integer", "null"] },
            sshHost: { type: "string" },
            lanIp: { type: ["string", "null"] },
            tailscaleIp: { type: ["string", "null"] },
            webUiUrl: {
              type: ["string", "null"],
              description:
                "Optional appliance management Web UI URL (for example, LuceBox :7744).",
            },
            isLocal: { type: "boolean" },
            availability: {
              type: "string",
              enum: ["free", "active", "busy", "unknown", "offline", "stale"],
            },
            busyReasons: { type: "array", items: { type: "string" } },
            gpu: {
              type: "object",
              properties: {
                model: { type: ["string", "null"] },
                utilPct: { type: ["number", "null"] },
                tempC: { type: ["number", "null"] },
                powerW: { type: ["number", "null"] },
                dramBandwidthGBs: { type: ["number", "null"] },
                throttling: { type: "boolean" },
              },
            },
            cpu: {
              type: "object",
              required: ["utilPct", "cores", "clusterUtil", "cpuPowerW", "tempC"],
              properties: {
                utilPct: { type: ["number", "null"] },
                cores: { type: ["integer", "null"] },
                clusterUtil: {
                  type: ["object", "null"],
                  properties: {
                    e: { type: ["number", "null"] },
                    p: { type: ["number", "null"] },
                    s: { type: ["number", "null"] },
                  },
                },
                cpuPowerW: { type: ["number", "null"] },
                tempC: { type: ["number", "null"] },
              },
            },
            ane: {
              type: ["object", "null"],
              properties: {
                utilPct: { type: ["number", "null"] },
                powerW: { type: ["number", "null"] },
                capableEngine: { type: ["string", "null"] },
                activeEngine: { type: ["string", "null"] },
                source: {
                  type: "string",
                  enum: ["mactop", "ioreg", "powermetrics", "engine", "unavailable"],
                },
              },
            },
            memory: {
              type: "object",
              properties: {
                unified: { type: "boolean" },
                totalGiB: { type: ["number", "null"] },
                usedGiB: { type: ["number", "null"] },
                gpuUsedGiB: { type: ["number", "null"] },
                availableGiB: { type: ["number", "null"] },
                usedPct: { type: ["number", "null"] },
                pressureLevel: {
                  type: "string",
                  enum: ["normal", "warning", "critical", "unknown"],
                },
              },
            },
            storage: {
              type: "object",
              properties: {
                mainMount: { type: ["string", "null"] },
                totalGiB: { type: ["number", "null"] },
                availableGiB: { type: ["number", "null"] },
                usedPct: { type: ["number", "null"] },
                volumes: {
                  type: "array",
                  items: { $ref: "#/components/schemas/AgentStorageVolume" },
                },
              },
            },
            docker: {
              type: "object",
              required: [
                "installed",
                "running",
                "canHostContainer",
                "version",
                "runningContainers",
                "totalContainers",
                "runningNames",
              ],
              properties: {
                installed: { type: ["boolean", "null"] },
                running: { type: ["boolean", "null"] },
                canHostContainer: { type: "boolean" },
                version: { type: ["string", "null"] },
                runningContainers: { type: "integer" },
                totalContainers: { type: ["integer", "null"] },
                runningNames: { type: "array", items: { type: "string" } },
              },
            },
            interconnect: {
              type: "object",
              properties: {
                roceUpPorts: { type: "integer" },
                tbRdmaUpPorts: { type: "integer" },
                rdmaPeers: { type: "array", items: { type: "string" } },
                tpGroup: { type: ["string", "null"] },
                tpRole: {
                  type: "string",
                  enum: ["head", "follower", "standalone"],
                },
                tpPeerNodeId: { type: ["string", "null"] },
              },
            },
            engines: {
              type: "array",
              items: { $ref: "#/components/schemas/AgentNodeEngineSummary" },
            },
            health: {
              type: "object",
              properties: {
                ok: { type: "boolean" },
                criticalCount: { type: "integer" },
                warningCount: { type: "integer" },
                alerts: {
                  type: "array",
                  items: {
                    type: "object",
                    properties: {
                      severity: {
                        type: "string",
                        enum: ["info", "warning", "critical"],
                      },
                      title: { type: "string" },
                    },
                  },
                },
              },
            },
          },
        },
        AgentNodesResponse: {
          type: "object",
          required: ["generatedAt", "count", "totalNodes", "nodes"],
          properties: {
            generatedAt: { type: "integer" },
            count: { type: "integer" },
            totalNodes: { type: "integer" },
            nodes: {
              type: "array",
              items: { $ref: "#/components/schemas/AgentNodeSummary" },
            },
          },
        },
        AgentNodeEligibilityCheck: {
          type: "object",
          required: ["eligible", "reasons"],
          properties: {
            eligible: { type: "boolean" },
            reasons: { type: "array", items: { type: "string" } },
          },
        },
        AgentNodeDetailResponse: {
          type: "object",
          required: ["generatedAt", "node"],
          properties: {
            generatedAt: { type: "integer" },
            node: { $ref: "#/components/schemas/AgentNodeSummary" },
            check: { $ref: "#/components/schemas/AgentNodeEligibilityCheck" },
          },
        },
        AgentPlacementRequest: {
          type: "object",
          additionalProperties: false,
          properties: {
            minAvailableMemoryGiB: {
              type: "number",
              minimum: PLACEMENT_LIMITS.minAvailableMemoryGiB.min,
              maximum: PLACEMENT_LIMITS.minAvailableMemoryGiB.max,
            },
            minAvailableStorageGiB: {
              type: "number",
              minimum: PLACEMENT_LIMITS.minAvailableStorageGiB.min,
              maximum: PLACEMENT_LIMITS.minAvailableStorageGiB.max,
            },
            mount: { type: "string" },
            requireFree: { type: "boolean", default: true },
            maxGpuUtilPct: {
              type: "number",
              minimum: PLACEMENT_LIMITS.maxGpuUtilPct.min,
              maximum: PLACEMENT_LIMITS.maxGpuUtilPct.max,
            },
            maxActiveRequests: {
              type: "integer",
              minimum: PLACEMENT_LIMITS.maxActiveRequests.min,
              maximum: PLACEMENT_LIMITS.maxActiveRequests.max,
            },
            requireDocker: { type: "boolean", default: false },
            requireRdma: { type: "boolean", default: false },
            platform: {
              oneOf: [
                {
                  type: "string",
                  enum: [
                    "dgx-spark",
                    "apple-silicon",
                    "linux-gpu",
                    "lucebox",
                    "http-endpoint",
                  ],
                },
                {
                  type: "array",
                  items: {
                    type: "string",
                    enum: [
                      "dgx-spark",
                      "apple-silicon",
                      "linux-gpu",
                      "lucebox",
                      "http-endpoint",
                    ],
                  },
                },
              ],
            },
            exclude: {
              oneOf: [
                { type: "string" },
                { type: "array", items: { type: "string" } },
              ],
            },
            minNodes: {
              type: "integer",
              minimum: PLACEMENT_LIMITS.minNodes.min,
              maximum: PLACEMENT_LIMITS.minNodes.max,
              default: 1,
            },
            prefer: {
              type: "string",
              enum: ["memory", "storage", "gpu-headroom", "balanced"],
              default: "balanced",
            },
          },
        },
        AgentPlacementCandidate: {
          type: "object",
          required: ["node", "score", "summary"],
          properties: {
            node: { $ref: "#/components/schemas/AgentNodeSummary" },
            score: { type: "number" },
            summary: { type: "string" },
          },
        },
        AgentPlacementIneligible: {
          type: "object",
          required: ["id", "name", "availability", "reasons"],
          properties: {
            id: { type: "string" },
            name: { type: "string" },
            availability: {
              type: "string",
              enum: ["free", "active", "busy", "unknown", "offline", "stale"],
            },
            reasons: { type: "array", items: { type: "string" } },
          },
        },
        AgentPlacementGroup: {
          type: "object",
          required: [
            "nodeIds",
            "nodes",
            "interconnect",
            "connected",
            "score",
            "totalAvailableMemoryGiB",
            "minAvailableStorageGiB",
            "summary",
          ],
          properties: {
            nodeIds: { type: "array", items: { type: "string" } },
            nodes: {
              type: "array",
              items: { $ref: "#/components/schemas/AgentNodeSummary" },
            },
            interconnect: {
              type: "string",
              enum: ["roce", "thunderbolt", "mixed", "none"],
            },
            connected: { type: "boolean" },
            score: { type: "number" },
            totalAvailableMemoryGiB: { type: "number" },
            minAvailableStorageGiB: { type: ["number", "null"] },
            summary: { type: "string" },
          },
        },
        AgentPlacementResponse: {
          type: "object",
          required: [
            "ok",
            "generatedAt",
            "constraints",
            "recommended",
            "eligible",
            "ineligible",
          ],
          properties: {
            ok: { type: "boolean" },
            generatedAt: { type: "integer" },
            constraints: { type: "object" },
            recommended: {
              oneOf: [
                { $ref: "#/components/schemas/AgentPlacementCandidate" },
                { type: "null" },
              ],
            },
            recommendedGroup: {
              oneOf: [
                { $ref: "#/components/schemas/AgentPlacementGroup" },
                { type: "null" },
              ],
            },
            groupFailureReason: { type: ["string", "null"] },
            eligible: {
              type: "array",
              items: { $ref: "#/components/schemas/AgentPlacementCandidate" },
            },
            ineligible: {
              type: "array",
              items: { $ref: "#/components/schemas/AgentPlacementIneligible" },
            },
          },
        },
        AgentEndpointSummary: {
          type: "object",
          required: [
            "nodeId",
            "nodeName",
            "platform",
            "backend",
            "version",
            "status",
            "model",
            "activeModels",
            "residentModels",
            "endpoint",
            "bindAddress",
            "loopbackOnly",
            "contextLength",
            "vision",
            "drafter",
            "decodeTps",
            "prefillTps",
            "activeRequests",
            "waitingRequests",
            "slotsTotal",
            "slotsAvailable",
            "kvCachePct",
            "tpSize",
            "role",
          ],
          properties: {
            nodeId: { type: "string" },
            nodeName: { type: "string" },
            platform: { type: "string" },
            backend: { type: "string" },
            version: { type: ["string", "null"] },
            status: {
              type: "string",
              enum: ["online", "warming", "degraded", "offline"],
            },
            model: { type: ["string", "null"] },
            servedModel: {
              type: ["string", "null"],
              description:
                "Optional routable OpenAI API model ID when distinct from the display model name (e.g. 'kaillm' when model displays a GGUF name).",
            },
            servedModels: {
              type: "array",
              items: { type: "string" },
              description:
                "Optional list of routable OpenAI API model IDs when distinct from display model names.",
            },
            activeModels: { type: "array", items: { type: "string" } },
            currentlyActiveModels: { type: "array", items: { type: "string" } },
            residentModels: { type: "array", items: { type: "string" } },
            endpoint: { type: ["string", "null"] },
            bindAddress: { type: ["string", "null"] },
            loopbackOnly: { type: "boolean" },
            httpReachable: { type: "boolean" },
            directHttpReachable: { type: "boolean" },
            contextLength: { type: ["integer", "null"] },
            vision: { type: ["boolean", "null"] },
            drafter: { type: ["boolean", "null"] },
            decodeTps: { type: ["number", "null"] },
            prefillTps: { type: ["number", "null"] },
            activeRequests: { type: ["integer", "null"] },
            waitingRequests: { type: ["integer", "null"] },
            slotsTotal: { type: ["integer", "null"] },
            slotsAvailable: { type: ["integer", "null"] },
            kvCachePct: { type: ["number", "null"] },
            tpSize: { type: ["integer", "null"] },
            role: {
              type: "string",
              enum: ["head", "follower", "standalone", "sidecar"],
            },
          },
        },
        AgentEndpointsResponse: {
          type: "object",
          required: ["generatedAt", "count", "endpoints"],
          properties: {
            generatedAt: { type: "integer" },
            count: { type: "integer" },
            endpoints: {
              type: "array",
              items: { $ref: "#/components/schemas/AgentEndpointSummary" },
            },
          },
        },
        AgentModelEntry: {
          type: "object",
          required: [
            "nodeId",
            "nodeName",
            "platform",
            "modelId",
            "displayName",
            "format",
            "quantization",
            "rootKind",
            "rootLabel",
            "logicalBytes",
            "allocatedBytes",
            "incompleteBytes",
            "complete",
            "auxiliary",
            "backend",
            "endpoint",
            "states",
          ],
          properties: {
            nodeId: { type: "string" },
            nodeName: { type: "string" },
            platform: { type: "string" },
            modelId: { type: "string" },
            displayName: { type: "string" },
            servedModel: { type: ["string", "null"] },
            format: {
              type: "string",
              enum: ["gguf", "mlx", "safetensors", "ollama", "pytorch", "unknown"],
            },
            quantization: { type: ["string", "null"] },
            rootKind: {
              type: ["string", "null"],
              enum: ["hf-cache", "ollama", "lmstudio", "mlx-cache", "custom", null],
            },
            rootLabel: { type: ["string", "null"] },
            logicalBytes: { type: ["integer", "null"] },
            allocatedBytes: { type: ["integer", "null"] },
            incompleteBytes: { type: ["integer", "null"] },
            complete: { type: ["boolean", "null"] },
            auxiliary: { type: "boolean" },
            backend: { type: ["string", "null"] },
            endpoint: { type: ["string", "null"] },
            states: {
              type: "object",
              required: ["cached", "catalog", "loaded", "active"],
              properties: {
                cached: { type: "boolean" },
                catalog: { type: "boolean" },
                loaded: { type: "boolean" },
                active: { type: "boolean" },
              },
            },
          },
        },
        AgentModelsResponse: {
          type: "object",
          required: [
            "generatedAt",
            "count",
            "scannedNodes",
            "disabledNodes",
            "unsupportedNodes",
            "models",
          ],
          properties: {
            generatedAt: { type: "integer" },
            count: { type: "integer" },
            scannedNodes: { type: "integer" },
            disabledNodes: { type: "integer" },
            unsupportedNodes: { type: "integer" },
            models: {
              type: "array",
              items: { $ref: "#/components/schemas/AgentModelEntry" },
            },
          },
        },
      },
    },
  };
}

// ---------------------------------------------------------------------------
// Router Factory
// ---------------------------------------------------------------------------

export interface AgentClusterSource {
  getLastSnapshot(): ClusterSnapshot;
  getModelInventories?(): ReadonlyMap<string, NodeModelInventory>;
}

export function createAgentApiRouter(
  clusterManager: AgentClusterSource,
  configStore: Pick<ConfigStore, "getNodes">,
  opts?: { readAuthRequired?: boolean },
): express.Router {
  const router = express.Router();
  const readAuthRequired = Boolean(opts?.readAuthRequired);

  // P1-3: Align Content-Type validation with JSON parser (application/json and application/*+json)
  router.use("/placement", (req, res, next) => {
    if (req.method === "POST") {
      const contentLength = Number(req.headers["content-length"] ?? 0);
      const hasBody =
        (Number.isFinite(contentLength) && contentLength > 0) ||
        req.headers["transfer-encoding"] !== undefined;
      if (
        hasBody &&
        !req.is("application/json") &&
        !req.is("application/*+json")
      ) {
        res.status(415).json({
          error:
            "Unsupported Media Type: POST /api/agent/placement requires Content-Type: application/json or application/*+json",
        });
        return;
      }
    }
    next();
  });

  // Strict 16kb JSON body cap for read-only POST /api/agent/placement (matching application/*+json)
  router.use(
    express.json({
      limit: "16kb",
      type: ["application/json", "application/*+json"],
    }),
  );

  const getSummaries = () => {
    const now = Date.now();
    const snapshot = clusterManager.getLastSnapshot();
    const configs = configStore.getNodes();
    const ctx = buildContext(snapshot, configs);
    const summaries = snapshot.nodes.map((node) =>
      summarizeNode(node, ctx, now),
    );
    return { now, snapshot, configs, ctx, summaries };
  };

  // 1. GET /api/agent — concise discovery document + quick live counts
  router.get("/", (_req, res) => {
    const { now, snapshot, configs, summaries } = getSummaries();
    const endpoints = buildEndpointCatalog(snapshot, configs).filter(
      (e) =>
        e._parentFreshOnline &&
        e.role !== "sidecar" &&
        e.status !== "offline" &&
        e.httpReachable !== false &&
        isValidHttpUrl(e.endpoint),
    );

    let freeNodes = 0;
    let activeNodes = 0;
    let busyNodes = 0;
    let unknownNodes = 0;
    let dockerReadyNodes = 0;
    for (const s of summaries) {
      if (s.availability === "free") freeNodes += 1;
      else if (s.availability === "active") activeNodes += 1;
      else if (s.availability === "busy") busyNodes += 1;
      else if (s.availability === "unknown") unknownNodes += 1;
      if (s.docker.canHostContainer) dockerReadyNodes += 1;
    }

    const fleetTokenCost = estimateFleetTokenCosts(
      snapshot.tokenTotals,
      snapshot.tokenSummary,
      snapshot.pricingState?.rates,
    );
    const estimatedApiCostUsd =
      Math.round(fleetTokenCost.totalCostUsd * 100) / 100;

    const payload: AgentDiscoveryResponse = {
      name: "polydash Agent & Placement API",
      version: snapshot.version,
      generatedAt: now,
      readOnly: true,
      openapiUrl: "/api/agent/openapi.json",
      docsHint:
        "See /llms.txt, /llms-full.txt, /AGENTS.md, /.well-known/agent.json, or /api/agent/openapi.json.",
      cluster: {
        nodesTotal: summaries.length,
        nodesOnline: snapshot.summary.nodesOnline,
        freeNodes,
        activeNodes,
        busyNodes,
        unknownNodes,
        dockerReadyNodes,
        activeEndpoints: endpoints.length,
        estimatedApiCostUsd,
      },
      endpoints: [
        {
          method: "GET",
          path: "/api/agent",
          description: "Discovery document and live cluster availability counts.",
        },
        {
          method: "GET",
          path: "/api/agent/openapi.json",
          description: "Complete OpenAPI 3.1 JSON specification.",
        },
        {
          method: "GET",
          path: "/api/agent/nodes",
          description:
            "Token-efficient summary of all nodes (no sparkline history; includes local/network storage volume fsType & scope).",
          queryParams: ["platform", "availability", "dockerOnly", "freeOnly"],
        },
        {
          method: "GET",
          path: "/api/agent/nodes/:id",
          description:
            "Single node lookup (by id, name with/without .local, or sshHost) with optional eligibility check.",
          queryParams: Array.from(NODE_CHECK_ALLOWED_KEYS),
        },
        {
          method: "GET",
          path: "/api/agent/placement",
          description:
            "Solve single-node or multi-node RDMA placement constraints via query parameters.",
          queryParams: Array.from(PLACEMENT_ALLOWED_KEYS),
        },
        {
          method: "POST",
          path: "/api/agent/placement",
          description:
            "Solve single-node or multi-node RDMA placement constraints via JSON body (read-only, 16kb limit).",
          bodyFields: Array.from(PLACEMENT_ALLOWED_KEYS),
        },
        {
          method: "GET",
          path: "/api/agent/endpoints",
          description: "Catalog of live inference endpoints across the cluster.",
          queryParams: [
            "model",
            "backend",
            "node",
            "reachableOnly",
            "activeOnly",
            "includeSidecars",
          ],
        },
        {
          method: "GET",
          path: "/api/agent/models",
          description:
            "Unified catalog of opt-in on-disk cached models and live-served engine models with independent cached/catalog/loaded/active states.",
          queryParams: ["model", "format", "node", "state"],
        },
      ],
    };

    res.json(payload);
  });

  // 2. GET /api/agent/openapi.json — OpenAPI 3.1 spec
  router.get("/openapi.json", (_req, res) => {
    const snap = clusterManager.getLastSnapshot();
    res.json(buildOpenApiSpec(snap.version, { readAuthRequired }));
  });

  // 3. GET /api/agent/nodes — filtered concise node list
  router.get("/nodes", (req, res) => {
    try {
      const allowed = new Set([
        "platform",
        "availability",
        "dockerOnly",
        "freeOnly",
      ]);
      const query = req.query as Record<string, unknown>;
      const unknown = Object.keys(query).filter((k) => !allowed.has(k));
      if (unknown.length > 0) {
        throw new AgentApiValidationError(
          `Unknown query parameter(s): ${unknown.join(", ")} (allowed: platform, availability, dockerOnly, freeOnly)`,
        );
      }

      const platforms = parsePlatforms(query.platform, true);
      const availList = parseOptionalStringList(
        query.availability,
        "availability",
        true,
      );
      let availabilities: Set<AgentNodeAvailability> | null = null;
      if (availList) {
        availabilities = new Set<AgentNodeAvailability>();
        for (const item of availList) {
          const lower = item.toLowerCase() as AgentNodeAvailability;
          if (!VALID_AVAILABILITIES.has(lower)) {
            throw new AgentApiValidationError(
              `Invalid availability '${item}' (allowed: free, active, busy, unknown, offline, stale)`,
            );
          }
          availabilities.add(lower);
        }
      }
      const dockerOnly =
        parseOptionalBoolean(query.dockerOnly, "dockerOnly", true) ?? false;
      const freeOnly =
        parseOptionalBoolean(query.freeOnly, "freeOnly", true) ?? false;

      const { now, summaries } = getSummaries();
      const filtered = summaries.filter((node) => {
        if (platforms && !platforms.includes(node.platform)) return false;
        if (availabilities && !availabilities.has(node.availability)) {
          return false;
        }
        if (dockerOnly && !node.docker.canHostContainer) return false;
        if (freeOnly && !isNodeFree(node)) return false;
        return true;
      });

      const payload: AgentNodesResponse = {
        generatedAt: now,
        count: filtered.length,
        totalNodes: summaries.length,
        nodes: filtered,
      };
      res.json(payload);
    } catch (err) {
      if (err instanceof AgentApiValidationError) {
        res.status(400).json({ error: err.message });
        return;
      }
      throw err;
    }
  });

  // 4. GET /api/agent/nodes/:id — single node lookup + optional eligibility check
  router.get("/nodes/:id", (req, res) => {
    try {
      const { now, ctx, summaries } = getSummaries();
      const targetId = req.params.id;
      const resolved = resolveNodeByIdentifier(summaries, targetId);
      if (resolved.kind === "not_found") {
        res.status(404).json({
          error: `Node '${targetId}' not found`,
          availableNodeIds: summaries.map((n) => n.id),
        });
        return;
      }
      if (resolved.kind === "ambiguous") {
        res.status(409).json({
          error: `Ambiguous node identifier '${targetId}' matched multiple nodes; use an exact node id`,
          matchingNodeIds: resolved.matches.map((m) => m.id),
        });
        return;
      }
      const found = resolved.node;

      const query = req.query as Record<string, unknown>;
      const hasCheckParams = Object.keys(query).length > 0;
      let check: AgentNodeEligibilityCheck | undefined;
      if (hasCheckParams) {
        const constraints = parsePlacementConstraints(
          query,
          true,
          NODE_CHECK_ALLOWED_KEYS,
        );
        const rawNode = ctx.nodeById.get(found.id)!;
        check = evaluateNodeEligibility(found, rawNode, constraints, ctx, now);
      }

      const payload: AgentNodeDetailResponse = {
        generatedAt: now,
        node: found,
        ...(check ? { check } : {}),
      };
      res.json(payload);
    } catch (err) {
      if (err instanceof AgentApiValidationError) {
        res.status(400).json({ error: err.message });
        return;
      }
      throw err;
    }
  });

  // 5. GET & POST /api/agent/placement — smart workload placement solver
  const handlePlacement = (
    input: Record<string, unknown>,
    fromQuery: boolean,
    res: express.Response,
  ) => {
    try {
      const constraints = parsePlacementConstraints(
        input,
        fromQuery,
        PLACEMENT_ALLOWED_KEYS,
      );
      const { now, snapshot, ctx, summaries } = getSummaries();

      const eligibleSummaries: AgentNodeSummary[] = [];
      const ineligible: AgentPlacementIneligible[] = [];

      for (const summary of summaries) {
        const rawNode = ctx.nodeById.get(summary.id)!;
        const result = evaluateNodeEligibility(
          summary,
          rawNode,
          constraints,
          ctx,
          now,
        );
        if (result.eligible) {
          eligibleSummaries.push(summary);
        } else {
          ineligible.push({
            id: summary.id,
            name: summary.name,
            availability: summary.availability,
            reasons: result.reasons,
          });
        }
      }

      const eligible = scoreEligibleNodes(
        eligibleSummaries,
        constraints,
        ctx.nodeById,
        now,
      );

      let recommendedGroup: AgentPlacementGroup | null | undefined;
      let groupFailureReason: string | undefined;
      let ok: boolean;
      let recommended: AgentPlacementCandidate | null;

      if (constraints.minNodes > 1) {
        recommendedGroup = findBestPlacementGroup(
          eligible,
          snapshot,
          constraints,
          now,
        );
        ok = recommendedGroup !== null;
        if (recommendedGroup && recommendedGroup.nodeIds.length > 0) {
          const leadId = recommendedGroup.nodeIds[0];
          recommended =
            eligible.find((c) => c.node.id === leadId) ?? eligible[0] ?? null;
        } else {
          // Never return a non-null recommended node when minNodes > 1 fails
          recommended = null;
          if (eligible.length < constraints.minNodes) {
            groupFailureReason = `Only ${eligible.length} eligible node(s) available; required minNodes=${constraints.minNodes}`;
          } else if (constraints.requireRdma) {
            groupFailureReason = `${eligible.length} eligible node(s) found, but no confirmed connected RDMA peer group of size >= ${constraints.minNodes}`;
          } else {
            groupFailureReason = `Unable to assemble a placement group of size ${constraints.minNodes}`;
          }
        }
      } else {
        ok = eligible.length >= 1;
        recommended = eligible[0] ?? null;
      }

      const payload: AgentPlacementResponse = {
        ok,
        generatedAt: now,
        constraints,
        recommended,
        ...(constraints.minNodes > 1 ? { recommendedGroup } : {}),
        ...(groupFailureReason ? { groupFailureReason } : {}),
        eligible,
        ineligible,
      };
      res.json(payload);
    } catch (err) {
      if (err instanceof AgentApiValidationError) {
        res.status(400).json({ error: err.message });
        return;
      }
      throw err;
    }
  };

  router.get("/placement", (req, res) => {
    handlePlacement(req.query as Record<string, unknown>, true, res);
  });

  router.post("/placement", (req, res) => {
    const contentLength = Number(req.headers["content-length"] ?? 0);
    const hasBody =
      (Number.isFinite(contentLength) && contentLength > 0) ||
      req.headers["transfer-encoding"] !== undefined;
    const body = req.body;
    if (body === undefined) {
      if (hasBody) {
        res.status(415).json({
          error:
            "Unsupported Media Type: non-empty request body was not parsed as JSON",
        });
        return;
      }
      handlePlacement({}, false, res);
      return;
    }
    if (!isPlainObject(body)) {
      res.status(400).json({
        error: "Request body must be a JSON object of placement constraints",
      });
      return;
    }
    handlePlacement(body, false, res);
  });

  // 6. GET /api/agent/endpoints — live inference endpoint catalog
  router.get("/endpoints", (req, res) => {
    try {
      const allowed = new Set([
        "model",
        "backend",
        "node",
        "reachableOnly",
        "activeOnly",
        "includeSidecars",
      ]);
      const query = req.query as Record<string, unknown>;
      const unknown = Object.keys(query).filter((k) => !allowed.has(k));
      if (unknown.length > 0) {
        throw new AgentApiValidationError(
          `Unknown query parameter(s): ${unknown.join(", ")} (allowed: model, backend, node, reachableOnly, activeOnly, includeSidecars)`,
        );
      }

      const modelFilter = extractSingleQueryValue(query.model, "model")?.toLowerCase();
      const backendList = parseOptionalStringList(query.backend, "backend", true);
      const backendSet = backendList
        ? new Set(
            backendList.map((b) => {
              const lower = b.toLowerCase();
              return (lower === "flare" ? "hyperflare" : lower) as EngineBackend;
            }),
          )
        : null;
      const nodeFilter = extractSingleQueryValue(query.node, "node");
      const reachableOnly =
        parseOptionalBoolean(query.reachableOnly, "reachableOnly", true) ??
        false;
      const activeOnly =
        parseOptionalBoolean(query.activeOnly, "activeOnly", true) ?? false;
      const includeSidecars =
        parseOptionalBoolean(query.includeSidecars, "includeSidecars", true) ??
        false;

      const { now, snapshot, configs, summaries } = getSummaries();
      const summaryById = new Map(summaries.map((s) => [s.id, s]));
      const catalog = buildEndpointCatalog(snapshot, configs);

      const filtered: AgentEndpointSummary[] = [];
      for (const row of catalog) {
        if (!includeSidecars && row.role === "sidecar") continue;

        if (nodeFilter) {
          const nodeSummary = summaryById.get(row.nodeId);
          if (!nodeSummary || !matchesNodeIdentifier(nodeSummary, nodeFilter)) {
            continue;
          }
        }

        if (backendSet && !backendSet.has(row.backend.toLowerCase() as EngineBackend)) {
          continue;
        }

        if (modelFilter) {
          const haystacks = [
            row.model ?? "",
            row.servedModel ?? "",
            ...(row.servedModels ?? []),
            ...row.activeModels,
            ...(row.currentlyActiveModels ?? []),
            ...row.residentModels,
          ];
          const matched = haystacks.some((m) =>
            m.toLowerCase().includes(modelFilter),
          );
          if (!matched) continue;
        }

        if (reachableOnly) {
          // P1-6 & R11 P1-1/P2-1 & R13 P2 & P1 #2: Require fresh online parent node, strictly online
          // engine (excluding warming, degraded, and offline), inference access not auth-gated,
          // positive direct HTTP reachability, valid reachable (non-wildcard/non-loopback) URL,
          // and non-loopback bind.
          if (!row._parentFreshOnline) continue;
          if (row.status !== "online") continue;
          if (row._inferenceAuthBlocked) continue;
          if (row.directHttpReachable !== true) continue;
          if (!isReachableEndpointUrl(row.endpoint)) continue;
          if (row.loopbackOnly) continue;
        }

        if (activeOnly) {
          // P1-6 & P2-11: Require fresh online parent node + non-offline engine + live activity (never stale cache)
          if (!row._parentFreshOnline) continue;
          if (row.status === "offline") continue;
          const hasCurrentlyActive =
            row.currentlyActiveModels !== undefined &&
            row.currentlyActiveModels.length > 0;
          const isActive =
            (row.activeRequests ?? 0) > 0 ||
            (row.decodeTps ?? 0) > 0 ||
            (row.prefillTps ?? 0) > 0 ||
            hasCurrentlyActive;
          if (!isActive) continue;
        }

        const {
          _isLocalNode: _unusedLocal,
          _parentFreshOnline: _unusedFresh,
          _inferenceAuthBlocked: _unusedAuthBlocked,
          ...clean
        } = row;
        filtered.push(clean);
      }

      const payload: AgentEndpointsResponse = {
        generatedAt: now,
        count: filtered.length,
        endpoints: filtered,
      };
      res.json(payload);
    } catch (err) {
      if (err instanceof AgentApiValidationError) {
        res.status(400).json({ error: err.message });
        return;
      }
      throw err;
    }
  });

  // 7. GET /api/agent/models — unified opt-in cached + live-served model inventory
  router.get("/models", (req, res) => {
    res.setHeader("Cache-Control", "no-store");
    try {
      const allowed = new Set(["model", "format", "node", "state"]);
      const query = req.query as Record<string, unknown>;
      const unknown = Object.keys(query).filter((k) => !allowed.has(k));
      if (unknown.length > 0) {
        throw new AgentApiValidationError(
          `Unknown query parameter(s): ${unknown.join(", ")} (allowed: model, format, node, state)`,
        );
      }

      const modelFilter = extractSingleQueryValue(query.model, "model");
      const nodeFilter = extractSingleQueryValue(query.node, "node");
      const rawFormat = extractSingleQueryValue(query.format, "format");
      let formatFilter: ModelArtifactFormat | undefined;
      if (rawFormat !== undefined) {
        const lower = rawFormat.toLowerCase() as ModelArtifactFormat;
        if (!VALID_MODEL_FORMATS.has(lower)) {
          throw new AgentApiValidationError(
            `Invalid format '${rawFormat}' (allowed: gguf, mlx, safetensors, ollama, pytorch, unknown)`,
          );
        }
        formatFilter = lower;
      }

      const rawState = extractSingleQueryValue(query.state, "state");
      let stateFilter: AgentModelState | undefined;
      if (rawState !== undefined) {
        const lower = rawState.toLowerCase() as AgentModelState;
        if (!VALID_MODEL_STATES.has(lower)) {
          throw new AgentApiValidationError(
            `Invalid state '${rawState}' (allowed: cached, catalog, loaded, active)`,
          );
        }
        stateFilter = lower;
      }

      const now = Date.now();
      const snapshot = clusterManager.getLastSnapshot();
      const configs = configStore.getNodes();
      const inventories = clusterManager.getModelInventories
        ? clusterManager.getModelInventories()
        : new Map<string, NodeModelInventory>();

      const payload = buildAgentModelsResponse(snapshot, inventories, configs, {
        model: modelFilter,
        format: formatFilter,
        node: nodeFilter,
        state: stateFilter,
        nowMs: now,
      });
      res.json(payload);
    } catch (err) {
      if (err instanceof AgentApiValidationError) {
        res.status(400).json({ error: err.message });
        return;
      }
      throw err;
    }
  });

  // Router-level JSON parse / body limit error handler
  router.use(
    (
      err: unknown,
      _req: express.Request,
      res: express.Response,
      next: express.NextFunction,
    ) => {
      if (err && typeof err === "object") {
        const e = err as { type?: string; status?: number; message?: string };
        if (e.type === "entity.too.large" || e.status === 413) {
          res.status(413).json({
            error: "Request body exceeds 16kb limit",
          });
          return;
        }
        if (e.type === "entity.parse.failed" || e.status === 400) {
          res.status(400).json({
            error: "Invalid JSON request body",
          });
          return;
        }
      }
      next(err);
    },
  );

  return router;
}

// ---------------------------------------------------------------------------
// HTTP Agent Discovery Routes (/llms.txt, /llms-full.txt, /AGENTS.md, /.well-known/agent.json)
// ---------------------------------------------------------------------------

const SAFE_HOST_HEADER_RE =
  /^[a-zA-Z0-9._-]+(?::[0-9]{1,5})?$|^\[[0-9a-fA-F:]+\](?::[0-9]{1,5})?$/;

function resolveBaseUrl(req: express.Request): string {
  const configuredPublic = process.env.POLYDASH_PUBLIC_URL?.trim();
  if (configuredPublic) {
    try {
      const parsed = new URL(configuredPublic);
      if (parsed.protocol === "http:" || parsed.protocol === "https:") {
        return parsed.origin + parsed.pathname.replace(/\/+$/, "");
      }
    } catch {
      // Ignore invalid POLYDASH_PUBLIC_URL and fall back to request host
    }
  }
  const hostHeader =
    typeof req.headers.host === "string" ? req.headers.host.trim() : "";
  if (hostHeader && SAFE_HOST_HEADER_RE.test(hostHeader)) {
    const proto = req.protocol === "https" ? "https" : "http";
    return `${proto}://${hostHeader}`;
  }
  return "http://127.0.0.1:5555";
}

function buildLlmsTxt(baseUrl: string, readAuthRequired: boolean): string {
  const authLine = readAuthRequired
    ? "All `/api/agent/*` endpoints are strictly read-only (`16kb` JSON body cap on `POST /api/agent/placement`, HTTP `400` on invalid inputs). **Read authentication is enabled (`POLYDASH_AUTH_READ`)**: `/api/agent/*`, `/api/snapshot`, `/api/nodes/:id/history`, `/ws`, and root discovery docs (`/llms.txt`, `/llms-full.txt`, `/AGENTS.md`, `/.well-known/agent.json`) all require `Authorization: Bearer <POLYDASH_READ_TOKEN>` (least-privilege read token) or admin `<POLYDASH_TOKEN>`, or a `polydash_session` cookie minted via `POST /api/auth/session`. Only `/api/health`, `/api/auth/status`, `/api/auth/session`, `/api/auth/logout`, and static SPA shell assets remain public."
    : "All `/api/agent/*` endpoints are strictly read-only (unauthenticated by default on this instance, `16kb` JSON body cap on `POST /api/agent/placement`, HTTP `400` on invalid inputs). When `POLYDASH_AUTH_READ` is enabled, `/api/*` (except `/api/health` and `/api/auth/{status,session,logout}`), discovery docs, and `/ws` require `Authorization: Bearer <POLYDASH_READ_TOKEN>` (or admin `<POLYDASH_TOKEN>`).";

  const authHeaderExample = readAuthRequired
    ? ` -H "Authorization: Bearer $POLYDASH_READ_TOKEN"`
    : "";

  return `# polydash

> Read-only Agent & Placement API for the local GPU, Apple Silicon, and LuceBox appliance compute lab (DGX Spark RoCEv2 ring, Apple Silicon Macs, Linux GPUs, and LuceBox appliances). Query machine availability, unified memory and storage headroom, Docker daemon readiness, connected RDMA peer groups, and live LLM inference endpoints across 22 backends.

${authLine}

## Documentation & Discovery

- [Full Agent Manual](${baseUrl}/llms-full.txt): Self-contained API reference with all parameters, JSON response shapes, and copy-pasteable curl recipes
- [AGENTS.md](${baseUrl}/AGENTS.md): Concise operational rules and commands for coding agents
- [OpenAPI 3.1 Specification](${baseUrl}/api/agent/openapi.json): Complete machine-readable OpenAPI 3.1 JSON schema
- [Well-Known Agent Card](${baseUrl}/.well-known/agent.json): Structured JSON discovery metadata
- [Live JSON Discovery](${baseUrl}/api/agent): Live fleet availability counts and endpoint index

## API Endpoints

- \`GET ${baseUrl}/api/agent\`: Concise JSON discovery document with live cluster counts (\`nodesOnline\`, \`freeNodes\`, \`busyNodes\`, \`dockerReadyNodes\`, \`activeEndpoints\`)
- \`GET ${baseUrl}/api/agent/nodes\`: Token-efficient node summaries (no sparkline history; includes \`storage.volumes[]\` with \`fsType\` and \`scope: "local" | "network"\`, plus optional \`sleepTolerant: true\` for nodes that may sleep without raising offline alerts); filters: \`platform\`, \`availability\`, \`dockerOnly\`, \`freeOnly\`
- \`GET ${baseUrl}/api/agent/nodes/:id\`: Single node lookup (matches \`id\`, \`name\` with/without \`.local\`, or \`sshHost\`, case-insensitive; returns \`409\` on ambiguous case-folded IDs or aliases) + optional requirement check (\`minAvailableMemoryGiB\`, \`minAvailableStorageGiB\`, \`mount\`, \`requireFree\`, \`maxGpuUtilPct\`, \`maxActiveRequests\`, \`requireDocker\`, \`requireRdma\`)
- \`GET ${baseUrl}/api/agent/placement\` & \`POST ${baseUrl}/api/agent/placement\`: Workload placement solver for single nodes or multi-node connected RoCEv2 / TB5 RDMA peer groups (\`minNodes\`, \`requireRdma\`, \`requireDocker\`, \`minAvailableMemoryGiB\`, \`minAvailableStorageGiB\`, \`mount\`, \`requireFree\`, \`maxGpuUtilPct\`, \`maxActiveRequests\`, \`platform\`, \`exclude\`, \`prefer\`)
- \`GET ${baseUrl}/api/agent/endpoints\`: Live inference endpoint catalog; filters: \`model\`, \`backend\`, \`node\`, \`reachableOnly\`, \`activeOnly\`, \`includeSidecars\`
- \`GET ${baseUrl}/api/agent/models\`: Unified opt-in on-disk cached and live-served model inventory (independent \`cached\`/\`catalog\`/\`loaded\`/\`active\` flags); filters: \`model\`, \`format\`, \`node\`, \`state\`

## Quick Examples

- Free machines: \`curl -s${authHeaderExample} '${baseUrl}/api/agent/nodes?freeOnly=true'\`
- Docker-ready machines: \`curl -s${authHeaderExample} '${baseUrl}/api/agent/nodes?dockerOnly=true'\`
- Placement (>=100 GiB RAM, >=500 GiB disk, Docker): \`curl -s${authHeaderExample} '${baseUrl}/api/agent/placement?minAvailableMemoryGiB=100&minAvailableStorageGiB=500&requireDocker=true'\`
- 2-node RDMA pair: \`curl -s${authHeaderExample} '${baseUrl}/api/agent/placement?minNodes=2&requireRdma=true'\`
- Reachable model endpoints: \`curl -s${authHeaderExample} '${baseUrl}/api/agent/endpoints?reachableOnly=true'\`
- Cached & loaded models: \`curl -s${authHeaderExample} '${baseUrl}/api/agent/models?state=cached'\`
`;
}

function buildLlmsFullTxt(baseUrl: string, readAuthRequired: boolean): string {
  const authOverview = readAuthRequired
    ? "**Authentication:** **Required (`POLYDASH_AUTH_READ` enabled).** All read endpoints (`/api/agent/*`, `/api/snapshot`, `/api/nodes/:id/history`, `/ws`) AND root discovery docs (`/llms.txt`, `/llms-full.txt`, `/AGENTS.md`, `/.well-known/agent.json`) require `Authorization: Bearer <POLYDASH_READ_TOKEN>` (least-privilege read-only token) or admin `<POLYDASH_TOKEN>`, or a `polydash_session` HttpOnly cookie minted via `POST /api/auth/session`. Only `/api/health`, `/api/auth/status`, `/api/auth/session`, `/api/auth/logout`, and static SPA shell assets remain public. Admin endpoints (`GET /api/config`, `POST/PATCH/DELETE /api/nodes`) require admin `POLYDASH_TOKEN`."
    : "**Authentication:** None required on this instance (`POLYDASH_AUTH_READ` is not enabled). Every `/api/agent/*` route (including `POST /api/agent/placement`) is strictly read-only with zero state mutations. If the operator enables `POLYDASH_AUTH_READ`, `/api/*` (except `/api/health` and `/api/auth/{status,session,logout}`), root discovery docs, and `/ws` require `Authorization: Bearer <POLYDASH_READ_TOKEN>` (or admin `<POLYDASH_TOKEN>`).";

  const authFlag = readAuthRequired
    ? ` -H "Authorization: Bearer $POLYDASH_READ_TOKEN"`
    : "";

  return `# polydash — Full Agent & Placement API Manual

> Self-contained manual for AI coding agents and automation scripts querying live lab telemetry, workload placement, Docker readiness, RDMA interconnects, and inference endpoints from \`${baseUrl}\`.

## Overview & Conventions

- **Base URL:** \`${baseUrl}\`
- ${authOverview}
- **Validation:** Strict parameter and JSON body validation (\`16kb\` cap; supports \`application/json\` and \`application/*+json\`). Invalid or unknown parameters return HTTP \`400\` \`{ "error": "..." }\`; unsupported media types return HTTP \`415\`; oversized bodies return HTTP \`413\`; unknown node lookups return HTTP \`404\` with \`availableNodeIds\`; ambiguous case-folded IDs or aliases return HTTP \`409\` with \`matchingNodeIds\`.
- **Machine-Readable Schema:** \`${baseUrl}/api/agent/openapi.json\` (OpenAPI 3.1.0)
- **Other Discovery Docs:** \`${baseUrl}/llms.txt\`, \`${baseUrl}/AGENTS.md\`, \`${baseUrl}/.well-known/agent.json\`

## Availability States

Every node in \`/api/agent/nodes\` reports \`availability\` and \`busyReasons: string[]\`:

- \`offline\`: Node is offline, sleeping, or still initializing. Nodes configured with \`sleepTolerant: true\` suppress critical offline alerts while still reporting \`status: "offline"\`, \`stale: true\`, and \`availability: "offline"\` (and remain excluded from \`freeOnly=true\`, placement, and \`reachableOnly=true\`).
- \`stale\`: Telemetry is older than the staleness threshold.
- \`unknown\`: Node is online and fresh, but GPU utilization telemetry is unavailable (excluded from \`freeOnly=true\`).
- \`busy\`: GPU utilization \`>= 50%\`, OR active inference requests \`> 0\`, OR part of an active Tensor Parallel (TP) group whose head/peer is busy.
- \`active\`: GPU utilization \`> 15%\` (or TP peer \`> 15%\`) without meeting \`busy\` criteria.
- \`free\`: Online, fresh telemetry, GPU \`<= 15%\`, and \`0\` active requests.

---

## Endpoints Reference

### 1. \`GET /api/agent\`

Returns discovery metadata and live cluster counts:

\`\`\`json
{
  "name": "polydash Agent & Placement API",
  "version": "${APP_VERSION}",
  "generatedAt": 1700000000000,
  "readOnly": true,
  "openapiUrl": "/api/agent/openapi.json",
  "docsHint": "See /llms.txt, /llms-full.txt, /AGENTS.md, /.well-known/agent.json, or /api/agent/openapi.json.",
  "cluster": {
    "nodesTotal": 6,
    "nodesOnline": 6,
    "freeNodes": 2,
    "activeNodes": 1,
    "busyNodes": 3,
    "unknownNodes": 0,
    "dockerReadyNodes": 6,
    "activeEndpoints": 5
  },
  "endpoints": []
}
\`\`\`

### 2. \`GET /api/agent/nodes\`

Returns token-efficient summaries for all nodes (no bulky sparkline arrays).

**Query parameters (all optional):**
- \`platform\`: comma-separated list of \`dgx-spark\`, \`apple-silicon\`, \`linux-gpu\`, \`lucebox\`, \`http-endpoint\`
- \`availability\`: comma-separated list of \`free\`, \`active\`, \`busy\`, \`unknown\`, \`offline\`, \`stale\`
- \`dockerOnly\`: \`true\` | \`false\` — only nodes with \`docker.canHostContainer === true\`
- \`freeOnly\`: \`true\` | \`false\` — only nodes with \`availability === "free"\`

**Response shape:**
\`\`\`json
{
  "generatedAt": 1700000000000,
  "count": 6,
  "totalNodes": 6,
  "nodes": [
    {
      "id": "spark-1",
      "name": "DGX Spark 1",
      "platform": "dgx-spark",
      "chip": "NVIDIA GB10 Grace Blackwell",
      "status": "online",
      "stale": false,
      "observedAt": 1700000000000,
      "ageMs": 420,
      "sshHost": "spark-1",
      "lanIp": "192.0.2.11",
      "tailscaleIp": "100.64.0.11",
      "isLocal": false,
      "availability": "free",
      "busyReasons": [],
      "gpu": {
        "model": "NVIDIA GB10",
        "utilPct": 0,
        "tempC": 41,
        "powerW": 14.2,
        "dramBandwidthGBs": null,
        "throttling": false
      },
      "memory": {
        "unified": true,
        "totalGiB": 123.2,
        "usedGiB": 92.4,
        "gpuUsedGiB": 78.2,
        "availableGiB": 30.8,
        "usedPct": 75.0,
        "pressureLevel": "normal"
      },
      "storage": {
        "mainMount": "/",
        "totalGiB": 3660.0,
        "availableGiB": 1840.0,
        "usedPct": 49.7,
        "volumes": [{ "mount": "/", "totalGiB": 3660.0, "availableGiB": 1840.0, "usedPct": 49.7, "fsType": "ext4", "scope": "local" }]
      },
      "docker": {
        "installed": true,
        "running": true,
        "canHostContainer": true,
        "version": "28.1.1",
        "runningContainers": 1,
        "totalContainers": 2,
        "runningNames": ["ds41-fast-head"]
      },
      "interconnect": {
        "roceUpPorts": 4,
        "tbRdmaUpPorts": 0,
        "rdmaPeers": ["spark-2", "spark-4"],
        "tpGroup": "ds41-tp4",
        "tpRole": "head",
        "tpPeerNodeId": null
      },
      "engines": [
        {
          "backend": "ds41-fast",
          "model": "DeepSeek-V4.1-Flash",
          "activeModels": [],
          "role": "head",
          "endpoint": "http://192.0.2.11:8000",
          "loopbackOnly": false,
          "status": "online",
          "decodeTps": null,
          "activeRequests": 0,
          "slotsAvailable": 64
        }
      ],
      "health": {
        "ok": true,
        "criticalCount": 0,
        "warningCount": 0,
        "alerts": []
      }
    }
  ]
}
\`\`\`

### 3. \`GET /api/agent/nodes/:id\`

Looks up a single node by exact \`id\` first, falling back to \`name\` (with or without \`.local\`) or \`sshHost\` (case-insensitive). Returns \`404\` with \`availableNodeIds\` if not found, or \`409\` with \`matchingNodeIds\` if an alias is ambiguous.

**Optional requirement check query parameters:**
\`minAvailableMemoryGiB\`, \`minAvailableStorageGiB\`, \`mount\`, \`requireFree\`, \`maxGpuUtilPct\`, \`maxActiveRequests\`, \`requireDocker\`, \`requireRdma\`.

When any check parameter is supplied, the response includes:
\`\`\`json
{
  "generatedAt": 1700000000000,
  "node": { "id": "spark-1" },
  "check": {
    "eligible": false,
    "reasons": ["Available memory 30.8 GiB < required 100 GiB"]
  }
}
\`\`\`

### 4. \`GET /api/agent/placement\` & \`POST /api/agent/placement\`

Evaluates every node against workload constraints (comparing raw bytes for memory and storage), ranks eligible candidates, solves connected multi-node RDMA peer groups when \`minNodes > 1\`, and explains every rejection in \`ineligible[].reasons\`.

**Constraint parameters (query params on GET or JSON object on POST):**

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| \`minAvailableMemoryGiB\` | number (\`0..1000000\`) | \`null\` | Minimum available unified/system memory in GiB |
| \`minAvailableStorageGiB\` | number (\`0..10000000\`) | \`null\` | Minimum available disk space in GiB on target mount |
| \`mount\` | string (starts with \`/\`) | main volume | Specific mount path (\`/\` on Linux/DGX, \`/System/Volumes/Data\` on macOS by default, or e.g. \`/Volumes/Models\`) |
| \`requireFree\` | boolean | \`true\` | Requires online, fresh telemetry, zero critical alerts, GPU \`<= maxGpuUtilPct\`, requests \`<= maxActiveRequests\`, and non-busy TP group |
| \`maxGpuUtilPct\` | number (\`0..100\`) | \`15\` if \`requireFree\`, else \`null\` | Maximum allowed GPU utilization % |
| \`maxActiveRequests\` | integer (\`0..10000\`) | \`0\` if \`requireFree\`, else \`null\` | Maximum allowed active inference requests |
| \`requireDocker\` | boolean | \`false\` | Requires \`docker.canHostContainer === true\` |
| \`requireRdma\` | boolean | \`false\` | Requires active RoCEv2 or TB5 RDMA ports (and confirmed connected RDMA mesh when \`minNodes > 1\`) |
| \`platform\` | string or string[] | \`null\` | Allowed platforms: \`dgx-spark\`, \`apple-silicon\`, \`linux-gpu\`, \`lucebox\`, \`http-endpoint\` |
| \`exclude\` | string or string[] | \`[]\` | Node IDs/names/sshHosts to exclude |
| \`minNodes\` | integer (\`1..16\`) | \`1\` | Number of nodes required; \`> 1\` populates \`recommendedGroup\` |
| \`prefer\` | enum | \`"balanced"\` | Scoring preference: \`"memory"\`, \`"storage"\`, \`"gpu-headroom"\`, \`"balanced"\` |

**Response shape:**
\`\`\`json
{
  "ok": true,
  "generatedAt": 1700000000000,
  "constraints": {},
  "recommended": { "node": { "id": "spark-4" }, "score": 92.4, "summary": "free · 48.2 GiB RAM free" },
  "recommendedGroup": {
    "nodeIds": ["spark-4", "spark-3"],
    "nodes": [],
    "interconnect": "roce",
    "connected": true,
    "score": 95.1,
    "totalAvailableMemoryGiB": 96.4,
    "minAvailableStorageGiB": 1820.0,
    "summary": "spark-4 + spark-3 (RoCEv2 mesh · 96.4 GiB combined RAM free · min 1820 GiB disk free)"
  },
  "eligible": [{ "node": { "id": "spark-4" }, "score": 92.4, "summary": "free · 48.2 GiB RAM free" }],
  "ineligible": [{ "id": "mini-ane", "name": "Mac mini ANE", "availability": "busy", "reasons": ["GPU utilization 82% exceeds maxGpuUtilPct (15%)"] }]
}
\`\`\`
(\`recommendedGroup\` is included whenever \`minNodes > 1\`. When \`minNodes > 1\` cannot be satisfied, \`ok\` is \`false\`, \`recommended\` is \`null\`, and \`groupFailureReason\` explains why.)

### 5. \`GET /api/agent/endpoints\`

Returns live inference endpoints across the lab.

**Query parameters (all optional):**
- \`model\`: case-insensitive substring match against \`model\`, \`servedModel\`, \`servedModels[]\`, \`activeModels[]\`, \`currentlyActiveModels[]\`, and \`residentModels[]\` (so engines like \`kaillm\` match both the GGUF display name and the routable \`servedModel\` API ID such as \`"kaillm"\`)
- \`backend\`: comma-separated backend filter across 22 supported backends (\`ds41-fast\`, \`tensorfold\`, \`hyperflare\`, \`nemochonk\`, \`strata\`, \`tundra\`, \`splash\`, \`mtplx\`, \`nativ\`, \`mlx-serve\`, \`omlx\`, \`sushi\`, \`anemll-forge\`, \`kaillm\`, \`vllm\`, \`sglang\`, \`llama.cpp\`, \`ollama\`, \`comfyui\`, \`localcode\`, \`lucebox\`, \`openai-compat\`; legacy alias \`flare\` maps to \`hyperflare\`)
- \`node\`: match by node \`id\`, \`name\` (with/without \`.local\`), or \`sshHost\`
- \`reachableOnly\`: \`true\` | \`false\` (default \`false\`) — returns only engines with \`status === "online"\` (excluding \`offline\`, \`degraded\`, and \`warming\` engines) on fresh online parent nodes with positive direct HTTP reachability (\`directHttpReachable: true\`), a validated non-loopback, non-wildcard HTTP(S) endpoint URL, and non-loopback bind
- \`activeOnly\`: \`true\` | \`false\` (default \`false\`) — requires fresh online parent node, non-offline engine, and active requests, live TPS, or \`currentlyActiveModels\`
- \`includeSidecars\`: \`true\` | \`false\` (default \`false\`) — include sidecar engines

**Response shape:**
\`\`\`json
{
  "generatedAt": 1700000000000,
  "count": 4,
  "endpoints": [
    {
      "nodeId": "spark-1",
      "nodeName": "DGX Spark 1",
      "platform": "dgx-spark",
      "backend": "ds41-fast",
      "version": null,
      "status": "online",
      "model": "DeepSeek-V4.1-Flash",
      "activeModels": [],
      "currentlyActiveModels": [],
      "residentModels": ["DeepSeek-V4.1-Flash"],
      "endpoint": "http://192.0.2.11:8000",
      "bindAddress": "0.0.0.0",
      "loopbackOnly": false,
      "httpReachable": true,
      "contextLength": 131072,
      "vision": false,
      "drafter": true,
      "decodeTps": null,
      "prefillTps": null,
      "activeRequests": 0,
      "waitingRequests": 0,
      "slotsTotal": 64,
      "slotsAvailable": 64,
      "kvCachePct": 0,
      "tpSize": 4,
      "role": "head"
    }
  ]
}
\`\`\`

### 6. \`GET /api/agent/models\`

Returns a unified catalog of on-disk cached models (strictly from nodes opted in via \`scanModelCaches: true\`) and live-served engine models with 4 independent boolean state flags (\`cached\`, \`catalog\`, \`loaded\`, \`active\`). Raw home directories and configured filesystem paths are never exposed (only safe logical \`rootLabel\` identifiers such as \`hf-cache\`, \`ollama\`, \`lmstudio\`, \`mlx-cache\`, \`custom-1\`).

**Query parameters (all optional):**
- \`model\`: case-insensitive substring match against \`modelId\`, \`displayName\`, and \`servedModel\`
- \`format\`: \`gguf\` | \`mlx\` | \`safetensors\` | \`ollama\` | \`pytorch\` | \`unknown\`
- \`node\`: match by node \`id\`, \`name\` (with/without \`.local\`), or \`sshHost\`
- \`state\`: \`cached\` | \`catalog\` | \`loaded\` | \`active\`

### 7. \`GET /api/agent/openapi.json\`

Returns the complete OpenAPI 3.1.0 JSON specification for all \`/api/agent/*\` routes.

### Related Telemetry Endpoints

- \`GET /api/snapshot\`: Full live cluster snapshot including sparkline history arrays (protected by read auth when \`POLYDASH_AUTH_READ\` is enabled).
- \`GET /api/nodes/:id/history?range=2h|24h\`: Rolling time-series history for a single node (protected by read auth when \`POLYDASH_AUTH_READ\` is enabled).
- \`GET /api/health\`: Lightweight health summary (always public).

---

## Copy-Pasteable \`curl\` Recipes

### Live cluster summary
\`\`\`bash
curl -s${authFlag} '${baseUrl}/api/agent' | jq '{cluster, openapiUrl}'
\`\`\`

### List currently free nodes
\`\`\`bash
curl -s${authFlag} '${baseUrl}/api/agent/nodes?freeOnly=true' \\
  | jq '.nodes[] | {id, platform, avail: .availability, memFreeGiB: .memory.availableGiB, diskFreeGiB: .storage.availableGiB, docker: .docker.canHostContainer}'
\`\`\`

### List Docker-ready nodes
\`\`\`bash
curl -s${authFlag} '${baseUrl}/api/agent/nodes?dockerOnly=true' \\
  | jq '.nodes[] | {id, availability, docker}'
\`\`\`

### Check a specific node against requirements
\`\`\`bash
curl -s${authFlag} '${baseUrl}/api/agent/nodes/studio-1?minAvailableMemoryGiB=200&requireDocker=true' \\
  | jq '{id: .node.id, availability: .node.availability, check}'
\`\`\`

### Find a node with >= 100 GiB RAM, >= 500 GiB disk, and Docker
\`\`\`bash
curl -s${authFlag} -X POST '${baseUrl}/api/agent/placement' \\
  -H 'Content-Type: application/json' \\
  -d '{"minAvailableMemoryGiB":100,"minAvailableStorageGiB":500,"requireFree":true,"requireDocker":true,"prefer":"memory"}' \\
  | jq '{ok, recommended: (.recommended | {id: .node.id, score, summary}), ineligible}'
\`\`\`

### Check a specific mount (e.g. \`/Volumes/Models\`)
\`\`\`bash
curl -s${authFlag} '${baseUrl}/api/agent/placement?mount=/Volumes/Models&minAvailableStorageGiB=500&requireFree=false' \\
  | jq '{ok, eligible: [.eligible[] | {id: .node.id, summary}], ineligible}'
\`\`\`

### Find a 2-node connected RoCEv2 or TB5 RDMA pair
\`\`\`bash
curl -s${authFlag} -X POST '${baseUrl}/api/agent/placement' \\
  -H 'Content-Type: application/json' \\
  -d '{"minNodes":2,"requireRdma":true,"requireFree":true,"prefer":"balanced"}' \\
  | jq '{ok, recommendedGroup: (.recommendedGroup | {nodeIds, interconnect, connected, totalAvailableMemoryGiB, summary}), ineligible}'
\`\`\`

### Discover live, network-reachable inference endpoints
\`\`\`bash
curl -s${authFlag} '${baseUrl}/api/agent/endpoints?reachableOnly=true' \\
  | jq '.endpoints[] | {nodeId, backend, model, endpoint, activeRequests, slotsAvailable}'
\`\`\`

### Search endpoints by model substring
\`\`\`bash
curl -s${authFlag} '${baseUrl}/api/agent/endpoints?model=qwen&reachableOnly=true' | jq .
\`\`\`

### Query opt-in cached and live-served models
\`\`\`bash
curl -s${authFlag} '${baseUrl}/api/agent/models?state=cached' | jq '.models[] | {nodeId, displayName, format, quantization, rootLabel, states}'
\`\`\`

### Fetch single-node time-series history (2h or 24h)
\`\`\`bash
curl -s${authFlag} '${baseUrl}/api/nodes/spark-1/history?range=2h' | jq '{nodeId, range, count: (.points | length)}'
\`\`\`
`;
}

function buildAgentsMd(baseUrl: string, readAuthRequired: boolean): string {
  const authRule = readAuthRequired
    ? "1. **Strictly read-only (read auth enabled):** Every `/api/agent/*` endpoint (including `POST /api/agent/placement`) performs zero mutations. This instance enables `POLYDASH_AUTH_READ`: `/api/agent/*`, `/api/snapshot`, `/api/nodes/:id/history`, `/ws`, and root discovery docs (`/llms.txt`, `/llms-full.txt`, `/AGENTS.md`, `/.well-known/agent.json`) all require `-H \"Authorization: Bearer $POLYDASH_READ_TOKEN\"` (least-privilege read token) or admin `$POLYDASH_TOKEN` (only `/api/health`, `/api/auth/{status,session,logout}`, and static SPA shell assets are public)."
    : "1. **Strictly read-only:** Every `/api/agent/*` endpoint (including `POST /api/agent/placement`) performs zero mutations and requires **no auth token** on this instance (if `POLYDASH_AUTH_READ` is enabled by the operator, pass `Authorization: Bearer $POLYDASH_READ_TOKEN` or admin `$POLYDASH_TOKEN` for `/api/*`, discovery docs, and `/ws`).";

  const authFlag = readAuthRequired
    ? ` -H "Authorization: Bearer $POLYDASH_READ_TOKEN"`
    : "";

  return `# polydash — Agent Instructions

> Live, read-only lab telemetry and workload placement API at \`${baseUrl}\`. Always query \`polydash\` instead of guessing which machine is free, has enough unified RAM or disk space, can run Docker, or is serving a specific LLM.

## Rules for Coding Agents

${authRule}
2. **Use \`/api/agent/placement\` before scheduling work:** Pass your real constraints (\`minAvailableMemoryGiB\`, \`minAvailableStorageGiB\`, \`mount\`, \`requireDocker\`, \`requireRdma\`, \`minNodes\`, \`platform\`). Default storage checks evaluate local volumes only (\`scope !== "network"\`); pass an explicit \`mount\` to target a specific volume or network share. Explicit \`maxGpuUtilPct\` / \`maxActiveRequests\` ceilings override the default 15% / 0 thresholds. If \`ok\` is \`false\`, inspect \`ineligible[].reasons\` to explain why no host qualifies or relax \`requireFree=false\` when co-locating.
3. **Check reachability for model calls:** Use \`GET /api/agent/endpoints?reachableOnly=true\` so only engines with \`status === "online"\` (excluding \`offline\`, \`degraded\`, and \`warming\`) on fresh online parent nodes with positive direct HTTP reachability, validated non-loopback/non-wildcard endpoint URLs, and non-loopback binds are returned (filtering out stale/offline nodes, SSH-tunnel-only/unverified endpoints, remote \`127.0.0.1\` loopback-only endpoints, and sidecars).
4. **Fuzzy node lookup:** \`GET /api/agent/nodes/:id\` matches exact \`id\` first, then case-insensitive \`id\` / \`name\` (with or without \`.local\`) / \`sshHost\` (returning \`409\` on ambiguity) and supports inline requirement checks.
5. **Prefer \`/api/agent/*\` over \`/api/snapshot\`:** \`/api/agent/*\` omits bulky sparkline history arrays to stay token-efficient.
6. **Respect \`sleepTolerant\` nodes:** Nodes reporting \`sleepTolerant: true\` on \`/api/agent/nodes\` are expected to sleep or go offline without critical offline alerts, while still honestly reporting \`status: "offline"\`, \`stale: true\`, and \`availability: "offline"\` (excluded from \`freeOnly=true\`, placement, and \`reachableOnly=true\`).

## Key Commands

\`\`\`bash
# Quick cluster counts
curl -s${authFlag} '${baseUrl}/api/agent' | jq .cluster

# Free machines right now
curl -s${authFlag} '${baseUrl}/api/agent/nodes?freeOnly=true' | jq '.nodes[] | {id, platform, memGiB: .memory.availableGiB, diskGiB: .storage.availableGiB, docker: .docker.canHostContainer}'

# Solve single-node placement (RAM + disk + Docker)
curl -s${authFlag} -X POST '${baseUrl}/api/agent/placement' -H 'Content-Type: application/json' \\
  -d '{"minAvailableMemoryGiB":100,"minAvailableStorageGiB":500,"requireDocker":true,"prefer":"memory"}'

# Solve 2-node connected RDMA pair (RoCEv2 or TB5 RDMA)
curl -s${authFlag} -X POST '${baseUrl}/api/agent/placement' -H 'Content-Type: application/json' \\
  -d '{"minNodes":2,"requireRdma":true,"requireFree":true}'

# Live network-reachable inference endpoints across 22 backends (including lucebox)
curl -s${authFlag} '${baseUrl}/api/agent/endpoints?reachableOnly=true' | jq '.endpoints[] | {nodeId, backend, model, endpoint, slotsAvailable}'

# Unified opt-in on-disk cached + live-served models across nodes
curl -s${authFlag} '${baseUrl}/api/agent/models?state=cached' | jq '.models[] | {nodeId, displayName, format, quantization, rootLabel, states}'
\`\`\`

## Discovery & Full Reference

- [llms.txt](${baseUrl}/llms.txt)
- [llms-full.txt](${baseUrl}/llms-full.txt)
- [OpenAPI 3.1 Spec](${baseUrl}/api/agent/openapi.json)
- [Agent Card](${baseUrl}/.well-known/agent.json)
`;
}

export function createAgentDiscoveryRouter(
  clusterManager: AgentClusterSource,
  opts?: { readAuthRequired?: boolean },
): express.Router {
  const router = express.Router();
  const readAuthRequired = Boolean(opts?.readAuthRequired);

  router.get("/llms.txt", (req, res) => {
    const baseUrl = resolveBaseUrl(req);
    res.setHeader("Content-Type", "text/markdown; charset=utf-8");
    res.send(buildLlmsTxt(baseUrl, readAuthRequired));
  });

  router.get("/llms-full.txt", (req, res) => {
    const baseUrl = resolveBaseUrl(req);
    res.setHeader("Content-Type", "text/markdown; charset=utf-8");
    res.send(buildLlmsFullTxt(baseUrl, readAuthRequired));
  });

  router.get("/AGENTS.md", (req, res) => {
    const baseUrl = resolveBaseUrl(req);
    res.setHeader("Content-Type", "text/markdown; charset=utf-8");
    res.send(buildAgentsMd(baseUrl, readAuthRequired));
  });

  router.get("/.well-known/agent.json", (req, res) => {
    const baseUrl = resolveBaseUrl(req);
    const snap = clusterManager.getLastSnapshot();
    res.json({
      name: "polydash",
      description:
        "Read-only live cluster telemetry, workload placement solver, Docker readiness, RDMA topology, and LLM inference endpoint catalog across 22 backends (DGX Spark, Linux GPU, Apple Silicon, and LuceBox appliances).",
      version: snap.version,
      baseUrl,
      readOnly: true,
      auth: readAuthRequired
        ? {
            required: true,
            type: "bearer",
            schemes: ["bearer", "cookie"],
            header: "Authorization",
            cookie: "polydash_session",
            readTokenEnv: "POLYDASH_READ_TOKEN",
            adminTokenEnv: "POLYDASH_TOKEN",
            discoveryDocsProtected: true,
            publicEndpoints: [
              "/api/health",
              "/api/auth/status",
              "/api/auth/session",
              "/api/auth/logout",
            ],
          }
        : {
            required: false,
            type: "none",
            optionalSchemes: ["bearer", "cookie"],
            discoveryDocsProtected: false,
          },
      capabilities: [
        "node-availability",
        "unified-memory-headroom",
        "storage-volume-headroom",
        "docker-readiness",
        "rdma-topology-placement",
        "inference-endpoint-discovery",
        "opt-in-model-library",
      ],
      docs: {
        llmsTxt: `${baseUrl}/llms.txt`,
        llmsFullTxt: `${baseUrl}/llms-full.txt`,
        agentsMd: `${baseUrl}/AGENTS.md`,
        openapi: `${baseUrl}/api/agent/openapi.json`,
        discovery: `${baseUrl}/api/agent`,
      },
      endpoints: [
        {
          method: "GET",
          path: "/api/agent",
          url: `${baseUrl}/api/agent`,
          description: "Live cluster summary counts and API index.",
        },
        {
          method: "GET",
          path: "/api/agent/openapi.json",
          url: `${baseUrl}/api/agent/openapi.json`,
          description: "Complete OpenAPI 3.1 JSON specification.",
        },
        {
          method: "GET",
          path: "/api/agent/nodes",
          url: `${baseUrl}/api/agent/nodes`,
          description:
            "Token-efficient summary of all lab nodes (including per-volume fsType and local/network scope).",
        },
        {
          method: "GET",
          path: "/api/agent/nodes/:id",
          url: `${baseUrl}/api/agent/nodes/{id}`,
          description: "Single node lookup and optional eligibility check.",
        },
        {
          method: "GET",
          path: "/api/agent/placement",
          url: `${baseUrl}/api/agent/placement`,
          description: "Solve single-node or multi-node RDMA placement via query params.",
        },
        {
          method: "POST",
          path: "/api/agent/placement",
          url: `${baseUrl}/api/agent/placement`,
          description: "Solve single-node or multi-node RDMA placement via JSON body.",
        },
        {
          method: "GET",
          path: "/api/agent/endpoints",
          url: `${baseUrl}/api/agent/endpoints`,
          description: "Live inference endpoint catalog across all nodes.",
        },
        {
          method: "GET",
          path: "/api/agent/models",
          url: `${baseUrl}/api/agent/models`,
          description:
            "Unified catalog of opt-in on-disk cached models and live-served engine models.",
        },
      ],
    });
  });

  return router;
}
