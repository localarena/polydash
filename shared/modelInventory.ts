import {
  getNodeStaleThresholdMs,
  NODE_STALE_MS,
  type AgentModelEntry,
  type AgentModelState,
  type AgentModelsResponse,
  type ClusterSnapshot,
  type DuplicateCandidateCopy,
  type DuplicateCandidateGroup,
  type DuplicateConfidence,
  type EngineBackend,
  type EngineSnapshot,
  type ModelArtifactFormat,
  type ModelEntryStates,
  type ModelInventoryEntry,
  type ModelInventoryOverview,
  type NodeConfig,
  type NodeModelInventory,
  type NodeSnapshot,
  type StorageVendorFilter,
} from "./types.ts";
import { detectNodeEnergyVendor } from "./energyAccounting.ts";
import {
  extractGgufQuantization,
  isAuxiliaryGgufBasename,
  normalizeGgufFilename,
} from "./gguf.ts";

const CONTROL_CHARS_RE = /[\x00-\x1f\x7f]/g;
const PRIVATE_HOME_PREFIX_RE = /(?:^|\/)(?:Users|home)\/[^/]+/gi;
const QUANT_STRIP_RE =
  /(?:^|[-_./:\s])(UD-I?Q[1-8]_[0-9A-Z]+(?:_[A-Z0-9]+)?|I?Q[1-8]_[0-9A-Z]+(?:_[A-Z0-9]+)?|TQ[12]_[0-9A-Z]+|FROST\d+(?:\.\d+)?|NVFP4|MXFP4|MXFP8|FP8(?:_E[45]M[23])?|FP4(?:_E2M1)?|BF16|FP16|FP32|F16|F32|INT8|INT4|W4A16|W8A8|W4A8|AWQ|GPTQ|EXL2|[23468]bit)(?=$|[-_./:\s])/gi;
const FORMAT_SUFFIX_RE = /(?:[-_.]?(?:gguf|mlx|safetensors|fp16|bf16))+$/i;

/**
 * Deterministic short opaque ID (`mdl-<12-hex-chars>` / `dup-<12-hex-chars>`)
 * with zero Node-only imports (browser + server safe).
 */
export function makeOpaqueModelId(prefix: string, seed: string): string {
  let h1 = 0x811c9dc5 >>> 0;
  let h2 = 0x01000193 >>> 0;
  let h3 = 0x9e3779b9 >>> 0;
  for (let i = 0; i < seed.length; i += 1) {
    const c = seed.charCodeAt(i);
    h1 ^= c;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 ^= c + ((i * 31) & 0xff);
    h2 = Math.imul(h2, 0x85ebca6b) >>> 0;
    h3 = Math.imul(h3 ^ (c + 0x9e3779b9), 0xc2b2ae35) >>> 0;
  }
  h1 = (h1 ^ (h1 >>> 16)) >>> 0;
  h1 = Math.imul(h1, 0x85ebca6b) >>> 0;
  h1 = (h1 ^ (h1 >>> 13)) >>> 0;
  h2 = (h2 ^ (h2 >>> 15)) >>> 0;
  h2 = Math.imul(h2, 0xc2b2ae35) >>> 0;
  h2 = (h2 ^ (h2 >>> 16)) >>> 0;
  h3 = (h3 ^ (h3 >>> 16)) >>> 0;
  h3 = Math.imul(h3, 0x27d4eb2d) >>> 0;
  h3 = (h3 ^ (h3 >>> 15)) >>> 0;

  const hex =
    (h1 >>> 0).toString(16).padStart(8, "0") +
    ((h2 ^ h3) >>> 0).toString(16).padStart(8, "0");
  return `${prefix}-${hex.slice(0, 12)}`;
}

/**
 * Sanitize a model identifier or display name so no control chars, path
 * traversals, or per-user home directory paths (`/Users/<name>`, `/home/<name>`)
 * can ever enter API responses.
 */
export function sanitizeModelDisplayName(raw: string): string {
  if (typeof raw !== "string") return "unknown-model";
  let cleaned = raw
    .replace(CONTROL_CHARS_RE, "")
    .replace(/\\/g, "/")
    .trim();
  if (!cleaned) return "unknown-model";

  // Strip any accidental leading absolute/relative home or deep nested directory paths,
  // capping to at most 2 safe path segments (`org/model`) so arbitrary folder trees never leak.
  cleaned = cleaned.replace(PRIVATE_HOME_PREFIX_RE, "");
  const parts = cleaned
    .split("/")
    .map((p) => p.trim())
    .filter((p) => p.length > 0 && p !== "." && p !== "..");
  cleaned = parts.length >= 2 ? parts.slice(-2).join("/") : (parts[0] ?? "");

  cleaned = cleaned.replace(/^\/+|\/+$/g, "").trim();
  if (!cleaned) return "unknown-model";
  return cleaned.length > 160 ? cleaned.slice(0, 160) : cleaned;
}

function stripOrgPrefix(name: string): string {
  const slash = name.lastIndexOf("/");
  if (slash >= 0 && slash < name.length - 1) {
    return name.slice(slash + 1);
  }
  return name;
}

/**
 * Normalize a model name into a canonical family key (lowercase, no org prefix,
 * no `.gguf`, no quantization token, no `-gguf`/`-mlx` suffix, collapsed separators)
 * for cross-root/cross-format matching and duplicate candidate detection.
 */
export function canonicalizeModelFamilyKey(raw: string): string {
  const safe = sanitizeModelDisplayName(raw);
  const ggufNorm = normalizeGgufFilename(safe) ?? safe;
  let leaf = stripOrgPrefix(ggufNorm).trim().toLowerCase();
  // Preserve ollama tag size indicator like `:32b` by converting `:` to `-`
  leaf = leaf.replace(/:/g, "-");
  leaf = leaf.replace(QUANT_STRIP_RE, "");
  leaf = leaf.replace(FORMAT_SUFFIX_RE, "");
  leaf = leaf
    .replace(/[^a-z0-9.]+/g, "-")
    .replace(/-{2,}/g, "-")
    .replace(/^-+|-+$/g, "");
  return leaf || safe.toLowerCase();
}

/**
 * Human-readable canonical model label preserving case & org namespace when
 * available, without `.gguf` or trailing shard suffixes.
 */
export function canonicalizeModelLabel(raw: string): string {
  const safe = sanitizeModelDisplayName(raw);
  const ggufNorm = normalizeGgufFilename(safe);
  const base = ggufNorm ?? safe;
  return base.replace(QUANT_STRIP_RE, "").replace(/[-_.]{2,}/g, "-").replace(/^[-_.]+|[-_.]+$/g, "") || base;
}

function normalizeModelMatchToken(raw: string): string {
  const safe = sanitizeModelDisplayName(raw);
  const ggufNorm = normalizeGgufFilename(safe) ?? safe;
  return ggufNorm
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9./:-]+/g, "-")
    .replace(/-{2,}/g, "-")
    .replace(/^-+|-+$/g, "");
}

function extractQuantForMatch(raw: string): string | null {
  return extractGgufQuantization(raw);
}

/**
 * Determine whether a cached on-disk model entry matches a live engine model ID.
 * - Auxiliary files (mmproj/draft/dflash/lora/cvec) only match exact IDs.
 * - Primary models match exact normalized ID, leaf name (ignoring org prefix),
 *   or canonical family when quantization does not conflict.
 */
export function doesModelMatchEngineModelId(
  entry: Pick<ModelInventoryEntry, "modelId" | "displayName" | "quantization" | "auxiliary" | "format">,
  engineModelId: string,
): boolean {
  if (!engineModelId || typeof engineModelId !== "string") return false;
  const engNorm = normalizeModelMatchToken(engineModelId);
  if (!engNorm) return false;

  const entryIds = [
    normalizeModelMatchToken(entry.modelId),
    normalizeModelMatchToken(entry.displayName),
  ].filter((s) => s.length > 0);

  // 1. Exact match (with or without org prefix)
  const engLeaf = stripOrgPrefix(engNorm);
  for (const cand of entryIds) {
    if (cand === engNorm) return true;
    const candLeaf = stripOrgPrefix(cand);
    if (candLeaf === engLeaf && candLeaf.length >= 3) return true;
  }

  // Auxiliary artifacts never fuzzy-match primary model names
  if (entry.auxiliary || isAuxiliaryGgufBasename(engineModelId)) {
    return false;
  }

  // 2. Canonical family match ONLY when quantization does not conflict
  const entryFam = canonicalizeModelFamilyKey(entry.modelId);
  const engFam = canonicalizeModelFamilyKey(engineModelId);
  if (!entryFam || !engFam || entryFam !== engFam) {
    return false;
  }

  const entryQuant = (entry.quantization ?? extractQuantForMatch(entry.modelId))?.toLowerCase() ?? null;
  const engQuant = extractQuantForMatch(engineModelId)?.toLowerCase() ?? null;
  if (entryQuant && engQuant && entryQuant !== engQuant) {
    return false;
  }

  return true;
}

function getNodeObservedAt(node: NodeSnapshot): number | null {
  if (
    typeof node.observedAt === "number" &&
    Number.isFinite(node.observedAt) &&
    node.observedAt > 0
  ) {
    return node.observedAt;
  }
  if (
    typeof node.lastSeenTs === "number" &&
    Number.isFinite(node.lastSeenTs) &&
    node.lastSeenTs > 0
  ) {
    return node.lastSeenTs;
  }
  return null;
}

function isNodeInitializing(node: NodeSnapshot): boolean {
  if (node.initializing === true) return true;
  if (getNodeObservedAt(node) !== null) return false;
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

function isNodeFreshOnline(
  node: NodeSnapshot,
  nowMs: number,
  pollIntervalMs: number,
): boolean {
  if (node.status !== "online" || isNodeInitializing(node) || node.stale === true) {
    return false;
  }
  const observedAt = getNodeObservedAt(node);
  if (observedAt === null) return false;
  const thresholdMs = Math.max(
    NODE_STALE_MS,
    getNodeStaleThresholdMs(pollIntervalMs),
  );
  return nowMs - observedAt <= thresholdMs;
}

function collectEngineModelSets(eng: EngineSnapshot): {
  catalog: string[];
  loaded: string[];
  active: string[];
  servedModel: string | null;
} {
  const servedModel =
    typeof eng.servedModel === "string" && eng.servedModel.trim().length > 0
      ? eng.servedModel.trim()
      : typeof eng.extra?.servedModel === "string" &&
          eng.extra.servedModel.trim().length > 0
        ? eng.extra.servedModel.trim()
        : null;

  const catalogSet = new Set<string>();
  if (eng.model) catalogSet.add(eng.model);
  if (Array.isArray(eng.models)) {
    for (const m of eng.models) if (m) catalogSet.add(m);
  }
  if (servedModel) catalogSet.add(servedModel);
  if (Array.isArray(eng.servedModels)) {
    for (const m of eng.servedModels) if (m) catalogSet.add(m);
  }

  // Strictly preserve explicitly empty residentModels: [] (never collapse catalog into loaded!)
  const loadedSet = new Set<string>();
  if (Array.isArray(eng.residentModels)) {
    for (const m of eng.residentModels) if (m) loadedSet.add(m);
  } else if (eng.model) {
    loadedSet.add(eng.model);
  } else if (Array.isArray(eng.models)) {
    for (const m of eng.models) if (m) loadedSet.add(m);
  }

  // Strictly preserve currentlyActiveModels when present
  const activeSet = new Set<string>();
  if (Array.isArray(eng.currentlyActiveModels)) {
    for (const m of eng.currentlyActiveModels) if (m) activeSet.add(m);
  } else {
    const engineIsGenerating =
      (eng.activeRequests ?? 0) > 0 ||
      (eng.decodeTps ?? 0) > 0 ||
      (eng.prefillTps ?? 0) > 0;
    if (engineIsGenerating) {
      if (Array.isArray(eng.activeModels) && eng.activeModels.length > 0) {
        for (const m of eng.activeModels) if (m) activeSet.add(m);
      } else if (eng.model) {
        activeSet.add(eng.model);
      }
    }
  }

  return {
    catalog: Array.from(catalogSet),
    loaded: Array.from(loadedSet),
    active: Array.from(activeSet),
    servedModel,
  };
}

export interface LiveEngineMatchResult {
  states: ModelEntryStates;
  backend: EngineBackend | null;
  endpoint: string | null;
  servedModel: string | null;
}

/**
 * Compute live overlapping state flags (`cached`, `catalog`, `loaded`, `active`)
 * for an on-disk `ModelInventoryEntry` against a node's live engines.
 * Keeps all 4 flags strictly independent.
 */
export function matchLiveEngineStates(
  entry: ModelInventoryEntry,
  node: NodeSnapshot,
  isFreshOnline: boolean,
): LiveEngineMatchResult {
  const states: ModelEntryStates = {
    cached: entry.states.cached,
    catalog: false,
    loaded: false,
    active: false,
  };
  let matchedBackend: EngineBackend | null = null;
  let matchedEndpoint: string | null = null;
  let matchedServedModel: string | null = null;
  let bestPriority = 0;

  if (!isFreshOnline || !Array.isArray(node.engines)) {
    return {
      states,
      backend: null,
      endpoint: null,
      servedModel: null,
    };
  }

  for (const eng of node.engines) {
    if (eng.status === "offline" || eng.role === "sidecar") continue;
    const sets = collectEngineModelSets(eng);
    const inCatalog = sets.catalog.some((m) =>
      doesModelMatchEngineModelId(entry, m),
    );
    const inLoaded = sets.loaded.some((m) =>
      doesModelMatchEngineModelId(entry, m),
    );
    const inActive = sets.active.some((m) =>
      doesModelMatchEngineModelId(entry, m),
    );

    if (inCatalog) states.catalog = true;
    if (inLoaded) states.loaded = true;
    if (inActive) states.active = true;

    const prio = inActive ? 3 : inLoaded ? 2 : inCatalog ? 1 : 0;
    if (prio > bestPriority) {
      bestPriority = prio;
      matchedBackend = eng.backend;
      matchedEndpoint = eng.endpoint ?? null;
      matchedServedModel = sets.servedModel;
    }
  }

  return {
    states,
    backend: matchedBackend,
    endpoint: matchedEndpoint,
    servedModel: matchedServedModel,
  };
}

interface CandidateCopyRef {
  uid: string;
  nodeId: string;
  nodeName: string;
  nodeTruncated: boolean;
  entry: ModelInventoryEntry;
  canonicalFamily: string;
  canonicalLabel: string;
}

function toDuplicateCopy(ref: CandidateCopyRef): DuplicateCandidateCopy {
  return {
    nodeId: ref.nodeId,
    nodeName: ref.nodeName,
    rootLabel: ref.entry.rootLabel,
    logicalBytes: ref.entry.logicalBytes,
    allocatedBytes: ref.entry.allocatedBytes,
    states: { ...ref.entry.states },
  };
}

function buildDuplicateGroup(
  seed: string,
  canonicalModel: string,
  format: ModelArtifactFormat,
  quantization: string | null,
  confidence: DuplicateConfidence,
  evidence: string,
  refs: CandidateCopyRef[],
): DuplicateCandidateGroup {
  const sortedRefs = refs
    .slice()
    .sort(
      (a, b) =>
        a.nodeId.localeCompare(b.nodeId) ||
        a.entry.rootLabel.localeCompare(b.entry.rootLabel) ||
        a.entry.id.localeCompare(b.entry.id),
    );
  const copies = sortedRefs.map(toDuplicateCopy);
  const totalLogicalBytes = copies.reduce((s, c) => s + c.logicalBytes, 0);
  const maxCopyBytes = copies.reduce(
    (m, c) => Math.max(m, c.logicalBytes),
    0,
  );
  const excessLogicalBytes = Math.max(0, totalLogicalBytes - maxCopyBytes);

  return {
    id: makeOpaqueModelId("dup", seed),
    canonicalModel,
    format,
    quantization,
    confidence,
    evidence,
    copies,
    copyCount: copies.length,
    totalLogicalBytes,
    excessLogicalBytes,
  };
}

function confidenceRank(c: DuplicateConfidence): number {
  return c === "verified" ? 0 : c === "probable" ? 1 : 2;
}

/**
 * Compute conservative Duplicate Candidates across scanned nodes with 3 explicit
 * confidence tiers (`verified`, `probable`, `possible`), distinguishing logical
 * vs. allocated bytes and NEVER claiming exact reclaimable capacity from
 * filename similarity.
 *
 * - Auxiliary artifacts (`auxiliary === true`) and incomplete downloads
 *   (`complete === false`) are excluded.
 * - `verified`: exact matching non-null `contentDigest`, OR exact same HF repo
 *   `modelId` + non-null commit `revision` + identical `logicalBytes`.
 * - `probable`: same canonical model + same `format` + matching `quantization`
 *   and `logicalBytes` within ±2% (not already grouped as `verified`).
 * - `possible`: same canonical model family across different formats,
 *   quantizations, or >2% size differences (not already all in one higher-confidence group).
 */
export function computeDuplicateCandidates(
  nodes: readonly NodeModelInventory[],
): DuplicateCandidateGroup[] {
  const allRefs: CandidateCopyRef[] = [];

  for (const node of nodes) {
    if (!Array.isArray(node.models) || node.models.length === 0) continue;
    for (const entry of node.models) {
      if (entry.auxiliary || !entry.complete || entry.logicalBytes <= 0) {
        continue;
      }
      allRefs.push({
        uid: `${node.nodeId}\0${entry.rootLabel}\0${entry.id}`,
        nodeId: node.nodeId,
        nodeName: node.nodeName,
        nodeTruncated: Boolean(node.truncated || node.status === "truncated"),
        entry,
        canonicalFamily: canonicalizeModelFamilyKey(entry.modelId),
        canonicalLabel: canonicalizeModelLabel(entry.displayName || entry.modelId),
      });
    }
  }

  if (allRefs.length < 2) return [];

  const groups: DuplicateCandidateGroup[] = [];
  const coveredSets: Set<string>[] = [];

  const isAlreadyCoveredBySingleGroup = (uids: string[]): boolean => {
    for (const existing of coveredSets) {
      if (uids.every((u) => existing.has(u))) {
        return true;
      }
    }
    return false;
  };

  // Tier 1: VERIFIED (matching cryptographic contentDigest OR exact HF repo + revision + bytes)
  // Never promote entries from truncated node scans into `verified` duplicates!
  const verifiedByKey = new Map<string, { refs: CandidateCopyRef[]; evidence: string }>();
  for (const ref of allRefs) {
    if (ref.nodeTruncated) continue;
    const digest = ref.entry.contentDigest?.trim().toLowerCase() || null;
    if (digest && digest.length >= 12) {
      const key = `digest:${digest}`;
      let bucket = verifiedByKey.get(key);
      if (!bucket) {
        const shortDigest = digest.length > 20 ? `${digest.slice(0, 19)}…` : digest;
        bucket = {
          refs: [],
          evidence: `Matching content digest (${shortDigest}); logical bytes shown`,
        };
        verifiedByKey.set(key, bucket);
      }
      bucket.refs.push(ref);
      continue;
    }

    const rev = ref.entry.revision?.trim().toLowerCase() || null;
    if (
      ref.entry.rootKind === "hf-cache" &&
      rev &&
      /^[0-9a-f]{7,64}$/.test(rev)
    ) {
      const key = `hf-rev:${ref.entry.modelId.toLowerCase()}@${rev}:${ref.entry.logicalBytes}`;
      let bucket = verifiedByKey.get(key);
      if (!bucket) {
        bucket = {
          refs: [],
          evidence: `Matching HF repo & commit revision (${rev.slice(0, 8)}) with identical logical size`,
        };
        verifiedByKey.set(key, bucket);
      }
      bucket.refs.push(ref);
    }
  }

  const verifiedUids = new Set<string>();
  for (const [key, bucket] of verifiedByKey.entries()) {
    if (bucket.refs.length < 2) continue;
    const first = bucket.refs[0]!;
    const formats = new Set(bucket.refs.map((r) => r.entry.format));
    const quants = new Set(bucket.refs.map((r) => r.entry.quantization ?? ""));
    const format: ModelArtifactFormat =
      formats.size === 1 ? first.entry.format : first.entry.format;
    const quantization =
      quants.size === 1 ? (first.entry.quantization ?? null) : null;
    groups.push(
      buildDuplicateGroup(
        `verified:${key}`,
        first.entry.displayName || first.canonicalLabel,
        format,
        quantization,
        "verified",
        bucket.evidence,
        bucket.refs,
      ),
    );
    const uidSet = new Set(bucket.refs.map((r) => r.uid));
    coveredSets.push(uidSet);
    for (const u of uidSet) verifiedUids.add(u);
  }

  // Tier 2: PROBABLE (same canonical model + format + quantization + logical size within ±2%)
  const probableBuckets = new Map<string, CandidateCopyRef[]>();
  for (const ref of allRefs) {
    const quantKey = (ref.entry.quantization ?? "").toLowerCase();
    const key = `${ref.canonicalFamily}\0${ref.entry.format}\0${quantKey}`;
    let arr = probableBuckets.get(key);
    if (!arr) {
      arr = [];
      probableBuckets.set(key, arr);
    }
    arr.push(ref);
  }

  for (const [key, refs] of probableBuckets.entries()) {
    if (refs.length < 2) continue;
    // Cluster by logicalBytes within ±2% (sorted ascending)
    const sorted = refs
      .slice()
      .sort((a, b) => a.entry.logicalBytes - b.entry.logicalBytes);
    const clusters: CandidateCopyRef[][] = [];
    for (const ref of sorted) {
      const lastCluster = clusters[clusters.length - 1];
      if (
        lastCluster &&
        lastCluster[0]!.entry.logicalBytes > 0 &&
        ref.entry.logicalBytes <= lastCluster[0]!.entry.logicalBytes * 1.02
      ) {
        lastCluster.push(ref);
      } else {
        clusters.push([ref]);
      }
    }

    for (let ci = 0; ci < clusters.length; ci += 1) {
      const cluster = clusters[ci]!;
      if (cluster.length < 2) continue;
      const uids = cluster.map((r) => r.uid);
      if (isAlreadyCoveredBySingleGroup(uids)) continue;

      const first = cluster[0]!;
      const quantText = first.entry.quantization
        ? `, quantization ${first.entry.quantization}`
        : "";
      groups.push(
        buildDuplicateGroup(
          `probable:${key}:${ci}`,
          first.entry.displayName || first.canonicalLabel,
          first.entry.format,
          first.entry.quantization,
          "probable",
          `Same model, format (${first.entry.format})${quantText}, and matching logical size (±2%); verify content before removing`,
          cluster,
        ),
      );
      coveredSets.push(new Set(uids));
    }
  }

  // Tier 3: POSSIBLE (same canonical model family across formats, quantizations, or differing sizes)
  const familyBuckets = new Map<string, CandidateCopyRef[]>();
  for (const ref of allRefs) {
    if (!ref.canonicalFamily || ref.canonicalFamily.length < 3) continue;
    let arr = familyBuckets.get(ref.canonicalFamily);
    if (!arr) {
      arr = [];
      familyBuckets.set(ref.canonicalFamily, arr);
    }
    arr.push(ref);
  }

  for (const [famKey, refs] of familyBuckets.entries()) {
    if (refs.length < 2) continue;
    const uids = refs.map((r) => r.uid);
    if (isAlreadyCoveredBySingleGroup(uids)) continue;

    const first = refs[0]!;
    const formats = Array.from(new Set(refs.map((r) => r.entry.format))).sort();
    const quants = Array.from(
      new Set(
        refs
          .map((r) => r.entry.quantization)
          .filter((q): q is string => Boolean(q)),
      ),
    ).sort();

    const formatDetail =
      formats.length > 1
        ? `formats (${formats.join(" vs ")})`
        : `format (${formats[0]})`;
    const quantDetail =
      quants.length > 1
        ? ` and quantizations (${quants.join(" vs ")})`
        : quants.length === 1
          ? ` (${quants[0]})`
          : "";

    groups.push(
      buildDuplicateGroup(
        `possible:${famKey}`,
        first.canonicalLabel,
        formats.length === 1 ? formats[0]! : first.entry.format,
        quants.length === 1 ? quants[0]! : null,
        "possible",
        `Same base model family across ${formatDetail}${quantDetail}; logical bytes only — exact reclaimable space unverified`,
        refs,
      ),
    );
    coveredSets.push(new Set(uids));
  }

  groups.sort(
    (a, b) =>
      confidenceRank(a.confidence) - confidenceRank(b.confidence) ||
      b.excessLogicalBytes - a.excessLogicalBytes ||
      a.canonicalModel.localeCompare(b.canonicalModel) ||
      a.id.localeCompare(b.id),
  );

  return groups;
}

export interface BuildModelInventoryOverviewOptions {
  vendor?: StorageVendorFilter;
  nowMs?: number;
  nodeConfigs?: readonly NodeConfig[];
}

function isHttpOnlyNode(
  node: NodeSnapshot,
  cfg?: NodeConfig,
): boolean {
  if (cfg?.connection === "http") return true;
  if (
    node.collectorSource === "lucebox-http" ||
    node.collectorSource === "http-inference"
  ) {
    return true;
  }
  return node.platform === "http-endpoint";
}

function makeEmptyNodeInventory(
  node: Pick<NodeSnapshot, "id" | "name" | "platform">,
  status: NodeModelInventory["status"],
): NodeModelInventory {
  return {
    nodeId: node.id,
    nodeName: node.name,
    platform: node.platform,
    status,
    scannedAt: null,
    truncated: false,
    rootsScanned: 0,
    rootsSkippedUnsafe: 0,
    totalLogicalBytes: null,
    totalAllocatedBytes: null,
    incompleteBytes: 0,
    orphanBlobCandidateBytes: null,
    models: null,
  };
}

/**
 * Pure vendor-aware builder for `ModelInventoryOverview` attached to
 * `StorageOverviewResponse.modelInventory` in `GET /api/storage`.
 */
export function buildModelInventoryOverview(
  snapshot: ClusterSnapshot,
  rawInventories: ReadonlyMap<string, NodeModelInventory>,
  options?: BuildModelInventoryOverviewOptions,
): ModelInventoryOverview {
  const vendor: StorageVendorFilter = options?.vendor ?? "all";
  const nowMs = options?.nowMs ?? Date.now();
  const pollIntervalMs = snapshot.pollIntervalMs || 2500;
  const configById = new Map(
    (options?.nodeConfigs ?? []).map((c) => [c.id, c]),
  );

  const matchedNodes = snapshot.nodes.filter((node) => {
    if (vendor === "all") return true;
    return detectNodeEnergyVendor(node) === vendor;
  });

  let enabledNodes = 0;
  let scannedNodes = 0;
  let disabledNodes = 0;
  let unsupportedNodes = 0;
  let totalLogicalBytes = 0;
  let totalAllocatedSum = 0;
  let hasAnyAllocated = false;
  let allScannedHaveAllocated = true;
  let totalIncompleteBytes = 0;

  const nodeInventories: NodeModelInventory[] = [];

  for (const node of matchedNodes) {
    const cfg = configById.get(node.id);
    const raw = rawInventories.get(node.id);
    const freshOnline = isNodeFreshOnline(node, nowMs, pollIntervalMs);

    if (isHttpOnlyNode(node, cfg) || raw?.status === "unsupported") {
      unsupportedNodes += 1;
      nodeInventories.push(makeEmptyNodeInventory(node, "unsupported"));
      continue;
    }

    const optedIn =
      cfg !== undefined
        ? cfg.scanModelCaches === true
        : raw !== undefined && raw.status !== "disabled";

    if (!optedIn) {
      disabledNodes += 1;
      nodeInventories.push(makeEmptyNodeInventory(node, "disabled"));
      continue;
    }

    enabledNodes += 1;

    if (!freshOnline) {
      nodeInventories.push(makeEmptyNodeInventory(node, "offline"));
      continue;
    }

    if (!raw || raw.status === "disabled") {
      nodeInventories.push(makeEmptyNodeInventory(node, "partial"));
      continue;
    }

    if (raw.status === "offline" || raw.status === "error") {
      nodeInventories.push({
        ...raw,
        nodeName: node.name,
        orphanBlobCandidateBytes: null,
        models: null,
      });
      continue;
    }

    // Enrich cached entries with live engine states (4 independent flags)
    const enrichedModels = Array.isArray(raw.models)
      ? raw.models.map((entry) => {
          const match = matchLiveEngineStates(entry, node, freshOnline);
          return {
            ...entry,
            modelId: sanitizeModelDisplayName(entry.modelId),
            displayName: sanitizeModelDisplayName(entry.displayName),
            states: match.states,
          };
        })
      : null;

    // Enforce invariant: orphanBlobCandidateBytes is strictly null on truncated/partial/error scans
    const safeOrphanBytes =
      raw.status === "ok" && !raw.truncated
        ? raw.orphanBlobCandidateBytes
        : null;

    const inv: NodeModelInventory = {
      ...raw,
      nodeName: node.name,
      orphanBlobCandidateBytes: safeOrphanBytes,
      models: enrichedModels,
    };

    if (inv.scannedAt !== null) {
      scannedNodes += 1;
    }
    if (inv.totalLogicalBytes !== null && Number.isFinite(inv.totalLogicalBytes)) {
      totalLogicalBytes += inv.totalLogicalBytes;
    }
    if (inv.totalAllocatedBytes !== null && Number.isFinite(inv.totalAllocatedBytes)) {
      totalAllocatedSum += inv.totalAllocatedBytes;
      hasAnyAllocated = true;
    } else if (enrichedModels && enrichedModels.length > 0) {
      allScannedHaveAllocated = false;
    }
    if (Number.isFinite(inv.incompleteBytes) && inv.incompleteBytes > 0) {
      totalIncompleteBytes += inv.incompleteBytes;
    }

    nodeInventories.push(inv);
  }

  const duplicateCandidates = computeDuplicateCandidates(nodeInventories);

  return {
    enabledNodes,
    scannedNodes,
    disabledNodes,
    unsupportedNodes,
    totalLogicalBytes,
    totalAllocatedBytes:
      hasAnyAllocated && allScannedHaveAllocated ? totalAllocatedSum : null,
    totalIncompleteBytes,
    duplicateCandidates,
    nodes: nodeInventories,
  };
}

export interface AgentModelsFilter {
  model?: string;
  format?: ModelArtifactFormat;
  node?: string;
  state?: AgentModelState;
  nowMs?: number;
}

function normalizeNodeLookupKey(value: string): string {
  const lower = value.trim().toLowerCase();
  return lower.endsWith(".local") ? lower.slice(0, -6) : lower;
}

function matchesNodeFilter(
  node: NodeSnapshot,
  cfg: NodeConfig | undefined,
  query: string,
): boolean {
  const raw = query.trim().toLowerCase();
  if (!raw) return false;
  const norm = normalizeNodeLookupKey(raw);
  const candidates = [node.id, node.name, cfg?.host ?? node.host];
  return candidates.some((c) => {
    const lower = c.trim().toLowerCase();
    return lower === raw || normalizeNodeLookupKey(lower) === norm;
  });
}

function inferFormatFromEngine(
  backend: EngineBackend,
  modelName: string,
): ModelArtifactFormat {
  const lower = modelName.toLowerCase();
  if (lower.endsWith(".gguf") || backend === "llama.cpp" || backend === "kaillm" || backend === "tundra") {
    return "gguf";
  }
  if (backend === "ollama") return "ollama";
  if (
    backend === "mlx-serve" ||
    backend === "omlx" ||
    backend === "nativ" ||
    backend === "mtplx" ||
    backend === "anemll-forge" ||
    lower.includes("mlx-community/")
  ) {
    return "mlx";
  }
  if (backend === "vllm" || backend === "sglang" || backend === "ds41-fast" || backend === "hyperflare" || backend === "nemochonk") {
    return "safetensors";
  }
  return "unknown";
}

/**
 * Build unified read-only `GET /api/agent/models` response combining:
 * - On-disk cached models ONLY from nodes opted in via `scanModelCaches: true`
 * - Live-served engine models (`catalog` / `loaded` / `active`) across fresh online nodes
 *   (merged with matching cached entries when both exist on the same node).
 */
export function buildAgentModelsResponse(
  snapshot: ClusterSnapshot,
  rawInventories: ReadonlyMap<string, NodeModelInventory>,
  configs: readonly NodeConfig[],
  filters?: AgentModelsFilter,
): AgentModelsResponse {
  const nowMs = filters?.nowMs ?? Date.now();
  const pollIntervalMs = snapshot.pollIntervalMs || 2500;
  const configById = new Map(configs.map((c) => [c.id, c]));

  let scannedNodes = 0;
  let disabledNodes = 0;
  let unsupportedNodes = 0;

  const allEntries: AgentModelEntry[] = [];

  for (const node of snapshot.nodes) {
    const cfg = configById.get(node.id);
    const raw = rawInventories.get(node.id);
    const freshOnline = isNodeFreshOnline(node, nowMs, pollIntervalMs);

    const httpOnly = isHttpOnlyNode(node, cfg) || raw?.status === "unsupported";
    const optedIn = !httpOnly && cfg?.scanModelCaches === true;

    if (httpOnly) {
      unsupportedNodes += 1;
    } else if (!optedIn) {
      disabledNodes += 1;
    } else if (
      freshOnline &&
      raw &&
      raw.scannedAt !== null &&
      (raw.status === "ok" || raw.status === "partial" || raw.status === "truncated")
    ) {
      scannedNodes += 1;
    }

    const nodeCachedEntries: AgentModelEntry[] = [];
    const matchedEngineModels = new Set<string>();

    // 1. On-disk cached models (STRICTLY opt-in nodes only!)
    if (
      optedIn &&
      freshOnline &&
      raw &&
      Array.isArray(raw.models) &&
      (raw.status === "ok" || raw.status === "partial" || raw.status === "truncated")
    ) {
      for (const entry of raw.models) {
        const match = matchLiveEngineStates(entry, node, freshOnline);
        if (match.states.catalog || match.states.loaded || match.states.active) {
          for (const eng of node.engines) {
            if (eng.status === "offline") continue;
            const sets = collectEngineModelSets(eng);
            for (const m of [...sets.catalog, ...sets.loaded, ...sets.active]) {
              if (doesModelMatchEngineModelId(entry, m)) {
                matchedEngineModels.add(`${eng.id}\0${m.toLowerCase()}`);
              }
            }
          }
        }
        nodeCachedEntries.push({
          nodeId: node.id,
          nodeName: node.name,
          platform: node.platform,
          modelId: sanitizeModelDisplayName(entry.modelId),
          displayName: sanitizeModelDisplayName(entry.displayName),
          ...(match.servedModel ? { servedModel: match.servedModel } : {}),
          format: entry.format,
          quantization: entry.quantization,
          rootKind: entry.rootKind,
          rootLabel: entry.rootLabel,
          logicalBytes: entry.logicalBytes,
          allocatedBytes: entry.allocatedBytes,
          incompleteBytes: entry.incompleteBytes,
          complete: entry.complete,
          auxiliary: entry.auxiliary,
          backend: match.backend,
          endpoint: match.endpoint,
          states: match.states,
        });
      }
    }

    // 2. Live-served engine models not already represented by a cached entry on this node
    const nodeServedEntries: AgentModelEntry[] = [];
    if (freshOnline && Array.isArray(node.engines)) {
      const seenServedKey = new Set<string>();
      for (const eng of node.engines) {
        if (eng.status === "offline" || eng.role === "sidecar") continue;
        const sets = collectEngineModelSets(eng);
        const primaryModels = Array.from(
          new Set([
            ...(eng.model ? [eng.model] : []),
            ...(Array.isArray(eng.models) ? eng.models : []),
            ...(Array.isArray(eng.residentModels) ? eng.residentModels : []),
            ...(Array.isArray(eng.currentlyActiveModels)
              ? eng.currentlyActiveModels
              : []),
          ]),
        ).filter((m) => typeof m === "string" && m.trim().length > 0);

        for (const m of primaryModels) {
          if (matchedEngineModels.has(`${eng.id}\0${m.toLowerCase()}`)) {
            continue;
          }
          const dedupKey = `${eng.backend}\0${m.toLowerCase()}`;
          if (seenServedKey.has(dedupKey)) continue;
          seenServedKey.add(dedupKey);

          const safeName = sanitizeModelDisplayName(m);
          const inCatalog = sets.catalog.includes(m);
          const inLoaded = sets.loaded.includes(m);
          const inActive = sets.active.includes(m);
          const servedForEntry =
            sets.servedModel && eng.model === m ? sets.servedModel : null;

          nodeServedEntries.push({
            nodeId: node.id,
            nodeName: node.name,
            platform: node.platform,
            modelId: safeName,
            displayName: safeName,
            ...(servedForEntry ? { servedModel: servedForEntry } : {}),
            format: inferFormatFromEngine(eng.backend, safeName),
            quantization: extractGgufQuantization(safeName),
            rootKind: null,
            rootLabel: null,
            logicalBytes: null,
            allocatedBytes: null,
            incompleteBytes: null,
            complete: null,
            auxiliary: isAuxiliaryGgufBasename(safeName),
            backend: eng.backend,
            endpoint: eng.endpoint ?? null,
            states: {
              cached: false,
              catalog: inCatalog,
              loaded: inLoaded,
              active: inActive,
            },
          });
        }
      }
    }

    const combinedForNode = [...nodeCachedEntries, ...nodeServedEntries];
    for (const item of combinedForNode) {
      if (filters?.node && !matchesNodeFilter(node, cfg, filters.node)) {
        continue;
      }
      if (filters?.format && item.format !== filters.format) {
        continue;
      }
      if (filters?.state && item.states[filters.state] !== true) {
        continue;
      }
      if (filters?.model) {
        const q = filters.model.trim().toLowerCase();
        const haystacks = [
          item.modelId,
          item.displayName,
          item.servedModel ?? "",
        ];
        if (!haystacks.some((h) => h.toLowerCase().includes(q))) {
          continue;
        }
      }
      allEntries.push(item);
    }
  }

  allEntries.sort((a, b) => {
    const score = (s: ModelEntryStates) =>
      (s.active ? 8 : 0) + (s.loaded ? 4 : 0) + (s.catalog ? 2 : 0) + (s.cached ? 1 : 0);
    const diff = score(b.states) - score(a.states);
    if (diff !== 0) return diff;
    return (
      a.nodeId.localeCompare(b.nodeId) ||
      a.displayName.localeCompare(b.displayName) ||
      (a.rootLabel ?? "").localeCompare(b.rootLabel ?? "")
    );
  });

  return {
    generatedAt: nowMs,
    count: allEntries.length,
    scannedNodes,
    disabledNodes,
    unsupportedNodes,
    models: allEntries,
  };
}
