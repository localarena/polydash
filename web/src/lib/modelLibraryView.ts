import type {
  ModelArtifactFormat,
  ModelInventoryEntry,
  ModelInventoryOverview,
  NodeModelInventory,
  NodeModelInventoryStatus,
  NodeSnapshot,
  NodeStorageOverview,
  PlatformType,
} from '../../../shared/types.ts';
import {
  canonicalizeModelFamilyKey,
  sanitizeModelDisplayName,
} from '../../../shared/modelInventory.ts';

export const MAX_MODEL_DIRS_PER_NODE = 16;
export const MAX_MODEL_DIR_LENGTH = 256;
const UNSAFE_MODEL_DIR_CHARS_RE = /[\x00-\x1f\x7f`$;|&<>'"\\*?[\]~]/;

export type ModelFormatFilter =
  | 'all'
  | 'gguf'
  | 'mlx'
  | 'safetensors'
  | 'ollama'
  | 'pytorch';

export type ModelStateFilter =
  | 'all'
  | 'cached'
  | 'catalog'
  | 'loaded'
  | 'active';

export interface ModelDirsValidationResult {
  ok: boolean;
  dirs: string[];
  error: string | null;
}

/**
 * Client-side validator for `modelDirs` textarea input matching `server/config.ts`
 * `validateOptionalModelDirs` rules (1 path per line, absolute `/...`, max 16,
 * max 256 chars, no `..` traversal, no control chars or shell metacharacters).
 */
export function parseAndValidateModelDirsText(
  rawText: string,
): ModelDirsValidationResult {
  const lines = rawText.split(/\r?\n/);
  const result: string[] = [];

  for (let i = 0; i < lines.length; i += 1) {
    const rawLine = lines[i]!;
    const trimmed = rawLine.trim();
    if (!trimmed) continue;

    if (UNSAFE_MODEL_DIR_CHARS_RE.test(rawLine)) {
      return {
        ok: false,
        dirs: [],
        error: `Line ${i + 1}: contains control characters or disallowed shell metacharacters.`,
      };
    }
    if (trimmed.length > MAX_MODEL_DIR_LENGTH) {
      return {
        ok: false,
        dirs: [],
        error: `Line ${i + 1}: path cannot exceed ${MAX_MODEL_DIR_LENGTH} characters.`,
      };
    }
    if (!trimmed.startsWith('/')) {
      return {
        ok: false,
        dirs: [],
        error: `Line ${i + 1}: must be an absolute path starting with '/'.`,
      };
    }
    const segments = trimmed.split('/');
    if (
      trimmed.includes('..') ||
      segments.includes('..') ||
      segments.includes('.')
    ) {
      return {
        ok: false,
        dirs: [],
        error: `Line ${i + 1}: dot segments ('.' or '..') are forbidden.`,
      };
    }

    const normalized =
      trimmed.length > 1 ? trimmed.replace(/\/+$/, '') || '/' : trimmed;
    if (normalized === '/') {
      return {
        ok: false,
        dirs: [],
        error: `Line ${i + 1}: root '/' cannot be scanned; specify a subdirectory path.`,
      };
    }
    if (!result.includes(normalized)) {
      result.push(normalized);
    }
    if (result.length > MAX_MODEL_DIRS_PER_NODE) {
      return {
        ok: false,
        dirs: [],
        error: `At most ${MAX_MODEL_DIRS_PER_NODE} custom model directories are allowed per node.`,
      };
    }
  }

  return { ok: true, dirs: result, error: null };
}

export function formatModelDirsForTextarea(
  dirs: readonly string[] | undefined | null,
): string {
  if (!Array.isArray(dirs) || dirs.length === 0) return '';
  return dirs.join('\n');
}

export interface FlattenedModelRow {
  key: string;
  nodeId: string;
  nodeName: string;
  platform: PlatformType;
  nodeStatus: NodeModelInventoryStatus;
  nodeTruncated: boolean;
  entry: ModelInventoryEntry;
}

function stateSortScore(entry: ModelInventoryEntry): number {
  return (
    (entry.states.active ? 8 : 0) +
    (entry.states.loaded ? 4 : 0) +
    (entry.states.catalog ? 2 : 0) +
    (entry.states.cached ? 1 : 0)
  );
}

/**
 * Flatten per-node `ModelInventoryOverview` into deterministic display rows,
 * re-sanitizing display names so raw private paths can never leak into UI output.
 */
export function flattenModelInventoryRows(
  overview: ModelInventoryOverview | null | undefined,
): FlattenedModelRow[] {
  if (!overview || !Array.isArray(overview.nodes)) return [];
  const rows: FlattenedModelRow[] = [];

  for (const node of overview.nodes) {
    if (!Array.isArray(node.models) || node.models.length === 0) continue;
    for (let idx = 0; idx < node.models.length; idx += 1) {
      const entry = node.models[idx]!;
      const safeDisplayName = sanitizeModelDisplayName(
        entry.displayName || entry.modelId,
      );
      const safeModelId = sanitizeModelDisplayName(entry.modelId);
      rows.push({
        key: `${node.nodeId}:${entry.rootLabel}:${entry.id}:${idx}`,
        nodeId: node.nodeId,
        nodeName: node.nodeName,
        platform: node.platform,
        nodeStatus: node.status,
        nodeTruncated: node.truncated === true,
        entry: {
          ...entry,
          modelId: safeModelId,
          displayName: safeDisplayName,
        },
      });
    }
  }

  rows.sort((a, b) => {
    const scoreDiff = stateSortScore(b.entry) - stateSortScore(a.entry);
    if (scoreDiff !== 0) return scoreDiff;
    if (b.entry.logicalBytes !== a.entry.logicalBytes) {
      return b.entry.logicalBytes - a.entry.logicalBytes;
    }
    return (
      a.entry.displayName.localeCompare(b.entry.displayName, undefined, {
        numeric: true,
        sensitivity: 'base',
      }) ||
      a.nodeName.localeCompare(b.nodeName, undefined, {
        numeric: true,
        sensitivity: 'base',
      })
    );
  });

  return rows;
}

export function filterModelInventoryRows(
  rows: readonly FlattenedModelRow[],
  filters: {
    search: string;
    format: ModelFormatFilter;
    state: ModelStateFilter;
    nodeId: string;
  },
): FlattenedModelRow[] {
  const terms = filters.search
    .trim()
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);

  return rows.filter((row) => {
    if (filters.format !== 'all' && row.entry.format !== filters.format) {
      return false;
    }
    if (filters.state !== 'all' && row.entry.states[filters.state] !== true) {
      return false;
    }
    if (filters.nodeId !== 'all' && row.nodeId !== filters.nodeId) {
      return false;
    }
    if (terms.length > 0) {
      const hay = [
        row.entry.displayName,
        row.entry.modelId,
        row.entry.format,
        row.entry.quantization ?? '',
        row.entry.rootLabel,
        row.nodeName,
        row.nodeId,
      ]
        .join(' ')
        .toLowerCase();
      if (!terms.every((t) => hay.includes(t))) {
        return false;
      }
    }
    return true;
  });
}

/**
 * Sum `orphanBlobCandidateBytes` ONLY across complete, non-truncated nodes
 * where the scanner produced a non-null number. Returns `null` when unavailable.
 */
export function computeTotalOrphanBlobCandidateBytes(
  overview: ModelInventoryOverview | null | undefined,
): number | null {
  if (!overview || !Array.isArray(overview.nodes)) return null;
  let total = 0;
  let hasAny = false;
  for (const node of overview.nodes) {
    if (
      node.status === 'ok' &&
      !node.truncated &&
      typeof node.orphanBlobCandidateBytes === 'number' &&
      Number.isFinite(node.orphanBlobCandidateBytes) &&
      node.orphanBlobCandidateBytes >= 0
    ) {
      total += node.orphanBlobCandidateBytes;
      hasAny = true;
    }
  }
  return hasAny ? total : null;
}

export function getTruncatedInventoryNodes(
  overview: ModelInventoryOverview | null | undefined,
): NodeModelInventory[] {
  if (!overview || !Array.isArray(overview.nodes)) return [];
  return overview.nodes.filter((n) => n.truncated === true);
}

export function formatModelArtifactFormat(format: ModelArtifactFormat): string {
  switch (format) {
    case 'gguf':
      return 'GGUF';
    case 'mlx':
      return 'MLX';
    case 'safetensors':
      return 'Safetensors';
    case 'ollama':
      return 'Ollama';
    case 'pytorch':
      return 'PyTorch';
    default:
      return 'Unknown';
  }
}

export type FitFactorTone = 'ok' | 'tight' | 'insufficient' | 'unknown';

export interface FitFactorResult {
  status: FitFactorTone;
  label: string;
  detail: string | null;
}

export type CachedFitStatus =
  | 'cached'
  | 'not-cached'
  | 'scanned'
  | 'disabled'
  | 'unsupported'
  | 'unknown';

export interface NodeFitEvaluation {
  nodeId: string;
  nodeName: string;
  platform: PlatformType;
  disk: FitFactorResult;
  memory: FitFactorResult;
  cached: {
    status: CachedFitStatus;
    label: string;
    detail: string | null;
  };
}

export interface ModelFitTarget {
  weightGiB: number;
  modelId?: string | null;
  displayName?: string | null;
  quantization?: string | null;
}

const GIB = 1024 ** 3;
const DISK_HEADROOM_MULTIPLIER = 1.1;

function formatGiBCompact(bytes: number): string {
  const gib = bytes / GIB;
  if (gib >= 1024) return `${(gib / 1024).toFixed(2)} TiB`;
  if (gib >= 100) return `${gib.toFixed(0)} GiB`;
  return `${gib.toFixed(1)} GiB`;
}

function extractOrgNamespace(name: string): string | null {
  const slash = name.indexOf('/');
  if (slash <= 0) return null;
  return name.slice(0, slash).toLowerCase();
}

function getLargestSingleLocalVolume(
  node: NodeStorageOverview,
): { mount: string; availBytes: number } | null {
  if (!Array.isArray(node.localVolumes) || node.localVolumes.length === 0) {
    return null;
  }
  let best: { mount: string; availBytes: number } | null = null;
  for (const vol of node.localVolumes) {
    if (vol.scope === 'network') continue;
    if (
      typeof vol.availBytes !== 'number' ||
      !Number.isFinite(vol.availBytes) ||
      vol.availBytes < 0 ||
      typeof vol.totalBytes !== 'number' ||
      !Number.isFinite(vol.totalBytes) ||
      vol.totalBytes <= 0
    ) {
      continue;
    }
    if (!best || vol.availBytes > best.availBytes) {
      best = { mount: vol.mount, availBytes: vol.availBytes };
    }
  }
  return best;
}

interface NodeCacheMatchSummary {
  hasCompleteMatch: boolean;
  hasIncompleteMatch: boolean;
}

function matchTargetModelInNodeCache(
  nodeInv: NodeModelInventory,
  target: ModelFitTarget,
): NodeCacheMatchSummary {
  if (!Array.isArray(nodeInv.models) || nodeInv.models.length === 0) {
    return { hasCompleteMatch: false, hasIncompleteMatch: false };
  }
  const targetModelRaw = target.modelId || target.displayName;
  if (!targetModelRaw) {
    return { hasCompleteMatch: false, hasIncompleteMatch: false };
  }
  const targetNorm = sanitizeModelDisplayName(targetModelRaw).toLowerCase();
  const targetOrg = extractOrgNamespace(targetNorm);
  const targetFamily = canonicalizeModelFamilyKey(targetModelRaw);
  const targetQuant = target.quantization?.toLowerCase() ?? null;

  let hasCompleteMatch = false;
  let hasIncompleteMatch = false;

  for (const entry of nodeInv.models) {
    if (!entry.states.cached) continue;
    const entryModel = sanitizeModelDisplayName(entry.modelId).toLowerCase();
    const entryDisplay = sanitizeModelDisplayName(entry.displayName).toLowerCase();

    let matched = false;
    if (entryModel === targetNorm || entryDisplay === targetNorm) {
      matched = true;
    } else if (!entry.auxiliary) {
      const entryOrg = extractOrgNamespace(entryModel);
      const orgConflict = Boolean(targetOrg && entryOrg && targetOrg !== entryOrg);
      const entryFamily = canonicalizeModelFamilyKey(entry.modelId);
      const entryQuant = entry.quantization?.toLowerCase() ?? null;
      const quantConflict = Boolean(targetQuant && entryQuant && targetQuant !== entryQuant);
      if (!orgConflict && !quantConflict && entryFamily && entryFamily === targetFamily) {
        matched = true;
      }
    }

    if (matched) {
      if (entry.complete === true) {
        hasCompleteMatch = true;
      } else {
        hasIncompleteMatch = true;
      }
    }
  }

  return { hasCompleteMatch, hasIncompleteMatch };
}

/**
 * Honest Multi-Factor Fit evaluation per node.
 * Strictly separates:
 * 1. Local Disk Headroom (largest SINGLE eligible local filesystem vs target + 10% headroom — NEVER summed across drives)
 * 2. Estimated Memory Headroom (available RAM for unified memory or free VRAM)
 * 3. Cached Status (requires complete artifact AND complete non-truncated scan for "Already cached")
 * Never outputs a "will run" verdict; KV cache, context length, and runtime
 * overhead are explicitly unknown and excluded.
 */
export function evaluateModelFitPerNode(
  target: ModelFitTarget,
  storageNodes: readonly NodeStorageOverview[],
  modelInventory: ModelInventoryOverview | undefined,
  liveNodes: readonly NodeSnapshot[] | undefined,
): NodeFitEvaluation[] {
  if (!Number.isFinite(target.weightGiB) || target.weightGiB <= 0) return [];

  const targetBytes = target.weightGiB * GIB;
  const requiredDiskBytes = targetBytes * DISK_HEADROOM_MULTIPLIER;

  const invById = new Map<string, NodeModelInventory>();
  for (const inv of modelInventory?.nodes ?? []) {
    invById.set(inv.nodeId, inv);
  }
  const liveById = new Map<string, NodeSnapshot>();
  for (const live of liveNodes ?? []) {
    liveById.set(live.id, live);
  }

  return storageNodes.map((node) => {
    // 1. Local Disk Headroom — strictly largest SINGLE eligible local filesystem
    let disk: FitFactorResult;
    if (node.storageState === 'ok' || node.storageState === 'partial') {
      const largestVol = getLargestSingleLocalVolume(node);
      if (largestVol !== null) {
        const avail = largestVol.availBytes;
        const mountNote = largestVol.mount ? `${largestVol.mount}: ` : '';
        if (avail >= requiredDiskBytes) {
          disk = {
            status: 'ok',
            label: `${formatGiBCompact(avail)} free`,
            detail: `${mountNote}meets ${formatGiBCompact(requiredDiskBytes)} (+10% headroom)`,
          };
        } else if (avail >= targetBytes) {
          disk = {
            status: 'tight',
            label: `Tight (${formatGiBCompact(avail)} free)`,
            detail: `${mountNote}below +10% headroom (${formatGiBCompact(requiredDiskBytes)})`,
          };
        } else {
          disk = {
            status: 'insufficient',
            label: `Short (${formatGiBCompact(avail)} free)`,
            detail: `${mountNote}largest single local fs needs ${formatGiBCompact(requiredDiskBytes)} (+10% headroom)`,
          };
        }
      } else {
        disk = {
          status: 'unknown',
          label: 'Unavailable',
          detail: 'No single eligible local filesystem reported',
        };
      }
    } else if (node.storageState === 'unsupported') {
      disk = {
        status: 'unknown',
        label: 'Unsupported (HTTP-only)',
        detail: 'No local disk telemetry',
      };
    } else if (node.storageState === 'offline' || node.storageState === 'stale') {
      disk = {
        status: 'unknown',
        label: node.storageState === 'offline' ? 'Offline' : 'Stale',
        detail: 'Local disk availability unverified',
      };
    } else {
      disk = {
        status: 'unknown',
        label: 'Unavailable',
        detail: 'No usable local volume reported',
      };
    }

    // 2. Estimated Memory Headroom (weights only — KV & runtime overhead unknown)
    const live = liveById.get(node.nodeId);
    let memory: FitFactorResult;
    if (!live || live.status !== 'online' || live.stale === true) {
      memory = {
        status: 'unknown',
        label:
          node.storageState === 'offline'
            ? 'Offline'
            : node.storageState === 'stale'
              ? 'Stale'
              : 'Unavailable',
        detail: 'Live RAM/VRAM telemetry unavailable',
      };
    } else {
      const unifiedMem = live.memory?.unified === true;
      const unifiedAvail =
        typeof live.memory?.availableBytes === 'number' &&
        Number.isFinite(live.memory.availableBytes)
          ? live.memory.availableBytes
          : null;
      const freeVram =
        typeof live.gpu?.vramFreeBytes === 'number' &&
        Number.isFinite(live.gpu.vramFreeBytes)
          ? live.gpu.vramFreeBytes
          : null;

      const usableMemBytes = unifiedMem
        ? unifiedAvail
        : (freeVram ?? unifiedAvail);
      const basisLabel = unifiedMem
        ? 'unified RAM avail'
        : freeVram !== null
          ? 'free VRAM'
          : 'RAM avail';

      if (usableMemBytes === null) {
        memory = {
          status: 'unknown',
          label: 'Unavailable',
          detail: 'Memory/VRAM counters not reported',
        };
      } else if (usableMemBytes >= targetBytes * 1.15) {
        memory = {
          status: 'ok',
          label: `${formatGiBCompact(usableMemBytes)} ${basisLabel}`,
          detail: 'Weights below available headroom (KV/runtime excluded)',
        };
      } else if (usableMemBytes >= targetBytes) {
        memory = {
          status: 'tight',
          label: `Tight (${formatGiBCompact(usableMemBytes)} ${basisLabel})`,
          detail: 'Little margin left for KV cache & runtime overhead',
        };
      } else {
        memory = {
          status: 'insufficient',
          label: `Short (${formatGiBCompact(usableMemBytes)} ${basisLabel})`,
          detail: `Below ${target.weightGiB.toFixed(1)} GiB weight size`,
        };
      }
    }

    // 3. Cached Status
    const inv = invById.get(node.nodeId);
    let cached: NodeFitEvaluation['cached'];
    if (inv?.status === 'unsupported' || node.storageState === 'unsupported') {
      cached = {
        status: 'unsupported',
        label: 'Unsupported',
        detail: 'HTTP-only node',
      };
    } else if (!inv || inv.status === 'disabled') {
      cached = {
        status: 'disabled',
        label: 'Scan disabled',
        detail: 'Opt in via Fleet Manage',
      };
    } else if (inv.status === 'offline' || inv.status === 'error') {
      cached = {
        status: 'unknown',
        label: inv.status === 'offline' ? 'Scan offline' : 'Scan error',
        detail: 'Cache state unknown',
      };
    } else if (inv.scannedAt === null) {
      cached = {
        status: 'unknown',
        label: 'Scan pending',
        detail: 'Initial cache scan has not completed yet',
      };
    } else if (target.modelId || target.displayName) {
      const match = matchTargetModelInNodeCache(inv, target);
      const isCompleteTrustworthyScan = inv.status === 'ok' && !inv.truncated;

      if (match.hasCompleteMatch && isCompleteTrustworthyScan) {
        cached = {
          status: 'cached',
          label: 'Already cached',
          detail: 'Complete artifact present in local cache',
        };
      } else if (match.hasIncompleteMatch) {
        cached = {
          status: 'unknown',
          label: 'Incomplete',
          detail: isCompleteTrustworthyScan
            ? 'Partial/incomplete artifact cached — download incomplete'
            : 'Incomplete artifact on partial/truncated scan — not ready to load',
        };
      } else if (match.hasCompleteMatch) {
        cached = {
          status: 'unknown',
          label: inv.truncated ? 'Unknown (truncated)' : 'Unknown (partial)',
          detail: inv.truncated
            ? 'Match seen on truncated scan — completeness unverified'
            : 'Match seen on partial scan — some roots were inaccessible',
        };
      } else if (inv.truncated) {
        cached = {
          status: 'unknown',
          label: 'Not seen (truncated)',
          detail: 'Scan hit entry limit; may still exist',
        };
      } else if (inv.status === 'partial') {
        cached = {
          status: 'unknown',
          label: 'Not seen (partial)',
          detail: 'Some cache roots were inaccessible; may still exist',
        };
      } else {
        cached = {
          status: 'not-cached',
          label: 'Not cached',
          detail: 'Would need download',
        };
      }
    } else {
      const count = inv.models?.length ?? 0;
      cached = {
        status: 'scanned',
        label: 'Scan enabled',
        detail: `${count} cached ${count === 1 ? 'entry' : 'entries'} (select a model to check match)`,
      };
    }

    return {
      nodeId: node.nodeId,
      nodeName: node.nodeName,
      platform: node.platform,
      disk,
      memory,
      cached,
    };
  });
}
