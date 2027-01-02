import {
  getNodeStaleThresholdMs,
  NODE_STALE_MS,
  type ClusterSnapshot,
  type DetectedNetworkShareNodeMount,
  type DetectedNetworkShareSummary,
  type NodeConfig,
  type NodeModelInventory,
  type NodeSnapshot,
  type NodeStorageHealthState,
  type NodeStorageOverview,
  type PlatformType,
  type StorageCapacityBytesSummary,
  type StorageFleetTotals,
  type StorageNetworkStatus,
  type StorageObservationMeta,
  type StorageOverviewResponse,
  type StorageTightestMountSummary,
  type StorageVendorFilter,
  type StorageVolume,
  type StorageVolumeScope,
} from "./types.ts";
import { detectNodeEnergyVendor } from "./energyAccounting.ts";
import { buildModelInventoryOverview } from "./modelInventory.ts";

/** Canonical freshness windows shared across collectors, placement, and /api/storage. */
export const STORAGE_LOCAL_MAX_AGE_MS = 60_000;
export const STORAGE_NETWORK_MAX_AGE_MS = 180_000;

const NETWORK_FS_TYPES = new Set([
  "nfs",
  "nfs3",
  "nfs4",
  "cifs",
  "smb",
  "smb2",
  "smb3",
  "smbfs",
  "afp",
  "afpfs",
  "sshfs",
  "fuse.sshfs",
  "webdav",
  "webdavfs",
  "davfs",
  "fuse.davfs",
  "glusterfs",
  "fuse.glusterfs",
  "ceph",
  "fuse.ceph",
  "fuse.rclone",
  "rclone",
  "ncpfs",
  "ocfs2",
  "gfs2",
  "lustre",
  "beegfs",
]);

const URL_SCHEME_RE = /^([a-zA-Z][a-zA-Z0-9+.-]*):\/\/(.*)$/;
const CREDENTIAL_PARAM_RE =
  /(?:^|[?,;&\s])(?:pass(?:word)?|pwd|secret|token|auth|api[_-]?key|user(?:name)?)=/i;
const CONTROL_CHARS_RE = /[\x00-\x1f\x7f]/g;
const SAFE_HOST_PORT_PATH_RE =
  /^(?:(?:\[[0-9A-Fa-f:]+\])|(?:[A-Za-z0-9_](?:[A-Za-z0-9._-]*[A-Za-z0-9_])?))(?::\d{1,5})?(?:\/[^\s?#]*)?$/;
const SAFE_SCP_HOST_PATH_RE =
  /^((?:\[[0-9A-Fa-f:]+\])|(?:[A-Za-z0-9_](?:[A-Za-z0-9._-]*[A-Za-z0-9_])?))(?::(\d{1,5}))?:(\/[^\s?#]*)?$/;
const PRIVATE_HOME_SEGMENT_RE = /(^|\/)(Users|home)\/([^/]+)/gi;

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

export function isNetworkFsType(fsType: string | null | undefined): boolean {
  if (!fsType || typeof fsType !== "string") return false;
  return NETWORK_FS_TYPES.has(fsType.trim().toLowerCase());
}

function redactHomeSegmentsInString(input: string): string {
  return input.replace(
    PRIVATE_HOME_SEGMENT_RE,
    (_m, prefix: string, dir: string, user: string) =>
      user === "<redacted>"
        ? `${prefix}${dir}/${user}`
        : `${prefix}${dir}/<redacted>`,
  );
}

/**
 * Returns true if the path contains a per-user home directory segment
 * (`/Users/<name>` or `/home/<name>`) anywhere inside the path (including nested
 * paths like `/System/Volumes/Data/Users/alice/Models` or `/mnt/home/bob/data`).
 */
export function isPrivateHomePath(mount: string): boolean {
  if (typeof mount !== "string") return false;
  PRIVATE_HOME_SEGMENT_RE.lastIndex = 0;
  return PRIVATE_HOME_SEGMENT_RE.test(mount.trim());
}

/**
 * Returns true if a mount string is already redacted (`<redacted>`) or contains
 * a private user home segment that would collapse under redaction.
 */
export function isRedactedOrPrivateMount(mount: string): boolean {
  if (typeof mount !== "string") return false;
  return mount.includes("<redacted>") || isPrivateHomePath(mount);
}

/**
 * Redacts private home-directory usernames (`/Users/<name>` or `/home/<name>`)
 * ANYWHERE inside a path (including `/System/Volumes/Data/Users/alice/Models`
 * and `/mnt/Users/bob/Models`) while preserving bare `/home`, `/Users`, `/`,
 * and normal mount paths like `/Volumes/Models`.
 * Also strips control chars and any embedded credentials if accidentally present.
 */
export function redactMountForDisplay(mount: string): string {
  if (typeof mount !== "string") return "";
  let cleaned = mount.replace(CONTROL_CHARS_RE, "").trim();
  if (!cleaned) return "";
  if (cleaned.length > 1 && cleaned.endsWith("/")) {
    cleaned = cleaned.replace(/\/+$/, "") || "/";
  }
  cleaned = redactHomeSegmentsInString(cleaned);
  // Defense-in-depth: strip any credential-like segment if someone mounted a weird path
  if (cleaned.includes("@") || CREDENTIAL_PARAM_RE.test(cleaned)) {
    cleaned = cleaned.replace(/\/\/[^/\s]+@/g, "//");
    cleaned = cleaned.replace(/[A-Za-z0-9._-]+:[^/\s@]+@/g, "");
    if (CREDENTIAL_PARAM_RE.test(cleaned)) {
      return "/mnt/<redacted>";
    }
  }
  return cleaned;
}

/**
 * Strips credentials from mount device strings BEFORE `NodeSnapshot` construction:
 * - `//user:pass@192.0.2.50/models` -> `//192.0.2.50/models`
 * - `//user:pass@nas-1._smb._tcp.local/Models` -> `//nas-1._smb._tcp.local/Models`
 * - `smb://user:pass@192.0.2.50/models?token=x` -> `smb://192.0.2.50/models`
 * - `https://user:pass@dav.example.com/path` -> `https://dav.example.com/path`
 * - `user@192.0.2.50:/export` or `user:pass@192.0.2.50:/export` -> `192.0.2.50:/export`
 * - Ambiguous or malformed credential-bearing sources -> `"network-share"`
 */
export function sanitizeMountDevice(device: string): string {
  if (typeof device !== "string") return "unknown";
  let cleaned = device.replace(CONTROL_CHARS_RE, "").trim();
  if (!cleaned) return "unknown";

  // Normalize Windows-style UNC backslashes (\\user:pass@host\share) to //
  if (cleaned.startsWith("\\\\")) {
    cleaned = `//${cleaned.slice(2).replace(/\\/g, "/")}`;
  }

  // 1. URL scheme form: smb://, cifs://, afp://, nfs://, http://, https://, dav://, davs://, sshfs://
  const schemeMatch = URL_SCHEME_RE.exec(cleaned);
  if (schemeMatch) {
    const scheme = schemeMatch[1].toLowerCase();
    let rest = schemeMatch[2];
    // Drop query string and fragment (may carry auth tokens/passwords)
    const qIdx = rest.search(/[?#]/);
    if (qIdx !== -1) rest = rest.slice(0, qIdx);
    if (CREDENTIAL_PARAM_RE.test(rest)) {
      return "network-share";
    }
    if (rest.includes("@")) {
      const lastAt = rest.lastIndexOf("@");
      rest = rest.slice(lastAt + 1);
    }
    rest = rest.replace(/^\/+/, "");
    if (!rest || rest.includes("@") || !SAFE_HOST_PORT_PATH_RE.test(rest)) {
      return "network-share";
    }
    return `${scheme}://${redactHomeSegmentsInString(rest)}`;
  }

  // 2. SMB/CIFS UNC form: //user:pass@host/share
  if (cleaned.startsWith("//")) {
    let rest = cleaned.slice(2);
    const qIdx = rest.search(/[?#]/);
    if (qIdx !== -1) rest = rest.slice(0, qIdx);
    if (CREDENTIAL_PARAM_RE.test(rest)) {
      return "network-share";
    }
    if (rest.includes("@")) {
      const lastAt = rest.lastIndexOf("@");
      rest = rest.slice(lastAt + 1);
    }
    rest = rest.replace(/^\/+/, "");
    if (!rest || rest.includes("@") || !SAFE_HOST_PORT_PATH_RE.test(rest)) {
      return "network-share";
    }
    return `//${redactHomeSegmentsInString(rest)}`;
  }

  // 3. SCP/SSHFS/NFS user@host:/path form
  if (cleaned.includes("@")) {
    const lastAt = cleaned.lastIndexOf("@");
    const afterAt = cleaned.slice(lastAt + 1);
    if (CREDENTIAL_PARAM_RE.test(afterAt)) {
      return "network-share";
    }
    const scpMatch = SAFE_SCP_HOST_PATH_RE.exec(afterAt);
    if (scpMatch) {
      const host = scpMatch[1];
      const port = scpMatch[2];
      const exportPath = redactHomeSegmentsInString(scpMatch[3] ?? "/");
      return port ? `${host}:${port}:${exportPath}` : `${host}:${exportPath}`;
    }
    return "network-share";
  }

  // 4. Reject embedded credential key=value parameters in any remaining device string
  if (CREDENTIAL_PARAM_RE.test(cleaned)) {
    return "network-share";
  }

  // 5. NFS host:/export (without @)
  const nfsMatch = SAFE_SCP_HOST_PATH_RE.exec(cleaned);
  if (nfsMatch && !cleaned.startsWith("/")) {
    const host = nfsMatch[1];
    const port = nfsMatch[2];
    const exportPath = redactHomeSegmentsInString(nfsMatch[3] ?? "/");
    return port ? `${host}:${port}:${exportPath}` : `${host}:${exportPath}`;
  }

  return redactHomeSegmentsInString(cleaned);
}

/**
 * Deterministic short opaque ID (`fs-<12-hex-chars>`) with zero Node-only imports
 * (safe in both server and browser bundles) and zero raw mount paths or credentials.
 */
export function makeOpaqueFsId(seed: string): string {
  let h1 = 0x811c9dc5 >>> 0;
  let h2 = 0x01000193 >>> 0;
  let h3 = 0x9e3779b9 >>> 0;
  for (let i = 0; i < seed.length; i++) {
    const c = seed.charCodeAt(i);
    h1 ^= c;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 ^= c + ((i * 31) & 0xff);
    h2 = Math.imul(h2, 0x85ebca6b) >>> 0;
    h3 = Math.imul(h3 ^ (c + 0x9e3779b9), 0xc2b2ae35) >>> 0;
  }
  // Final avalanche mix (always coerce to unsigned 32-bit before hex formatting!)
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
  return `fs-${hex.slice(0, 12)}`;
}

export interface MountClassification {
  scope: StorageVolumeScope;
  sanitizedDevice: string;
  poolLabel: string | null;
}

function looksLikeNetworkDevice(rawOrSanitized: string): boolean {
  const s = rawOrSanitized.trim();
  if (!s) return false;
  if (s === "network-share") return true;
  if (s.startsWith("//") || s.startsWith("\\\\")) return true;
  const schemeMatch = URL_SCHEME_RE.exec(s);
  if (schemeMatch) {
    const scheme = schemeMatch[1].toLowerCase();
    if (
      scheme === "smb" ||
      scheme === "cifs" ||
      scheme === "nfs" ||
      scheme === "afp" ||
      scheme === "http" ||
      scheme === "https" ||
      scheme === "dav" ||
      scheme === "davs" ||
      scheme === "sshfs"
    ) {
      return true;
    }
  }
  // `host:/export` or `user@host:/export` (must not start with `/`)
  if (!s.startsWith("/") && /^[^/\s]+:\/.*/.test(s)) {
    return true;
  }
  return false;
}

/**
 * Classifies a mount as `"local"` vs `"network"`, sanitizes the device source,
 * and constructs a safe `poolLabel` for network mounts (null for local mounts).
 */
export function classifyMount(
  device: string,
  fsType: string | null | undefined,
): MountClassification {
  const sanitizedDevice = sanitizeMountDevice(device);
  const normFs =
    typeof fsType === "string" && fsType.trim()
      ? fsType.trim().toLowerCase()
      : null;

  const isNetwork =
    isNetworkFsType(normFs) ||
    looksLikeNetworkDevice(device) ||
    looksLikeNetworkDevice(sanitizedDevice);

  if (!isNetwork) {
    return {
      scope: "local",
      sanitizedDevice,
      poolLabel: null,
    };
  }

  let proto = normFs ?? "network";
  if (
    proto === "smbfs" ||
    proto === "cifs" ||
    proto === "smb3" ||
    proto === "smb2"
  ) {
    proto = "smb";
  } else if (proto === "nfs4" || proto === "nfs3") {
    proto = "nfs";
  } else if (proto === "afpfs") {
    proto = "afp";
  } else if (proto === "fuse.sshfs") {
    proto = "sshfs";
  } else if (
    proto === "davfs" ||
    proto === "fuse.davfs" ||
    proto === "webdavfs"
  ) {
    proto = "webdav";
  } else if (proto === "fuse.glusterfs") {
    proto = "glusterfs";
  } else if (proto === "fuse.ceph") {
    proto = "ceph";
  } else if (proto === "fuse.rclone") {
    proto = "rclone";
  }

  let poolLabel: string;
  if (sanitizedDevice === "network-share" || sanitizedDevice === "unknown") {
    poolLabel = `${proto}:network-share`;
  } else if (URL_SCHEME_RE.test(sanitizedDevice)) {
    poolLabel = sanitizedDevice;
  } else if (sanitizedDevice.startsWith("//")) {
    poolLabel = `${proto}:${sanitizedDevice}`;
  } else {
    poolLabel = `${proto}:${sanitizedDevice}`;
  }

  return {
    scope: "network",
    sanitizedDevice,
    poolLabel,
  };
}

/**
 * Normalizes ONLY protocol and hostname to lowercase while preserving the exact
 * case of remote export paths (so `nfs:nas.local:/Models` !== `nfs:nas.local:/models`).
 */
export function canonicalizeNetworkShareGroupKey(label: string): string {
  const trimmed = label.trim();
  // Form 1: scheme://host[:port]/path... (e.g. smb://NAS-1._SMB._TCP.local/Models, https://DAV.local/Path)
  const urlMatch = /^([a-zA-Z][a-zA-Z0-9+.-]*):\/\/([^/]+)(\/.*)?$/.exec(
    trimmed,
  );
  if (urlMatch) {
    const scheme = urlMatch[1].toLowerCase();
    const hostPort = urlMatch[2].toLowerCase();
    const exportPath = urlMatch[3] ?? "";
    return `${scheme}://${hostPort}${exportPath}`;
  }
  // Form 2: proto:host[:port]:/path... (e.g. nfs:NAS.Local:/Models)
  const protoHostPath =
    /^([a-zA-Z][a-zA-Z0-9+.-]*):((?:\[[0-9A-Fa-f:]+\]|[^:/]+)(?::\d{1,5})?):(\/.*)?$/.exec(
      trimmed,
    );
  if (protoHostPath) {
    const proto = protoHostPath[1].toLowerCase();
    const hostPort = protoHostPath[2].toLowerCase();
    const exportPath = protoHostPath[3] ?? "";
    return `${proto}:${hostPort}:${exportPath}`;
  }
  // Form 3: host[:port]:/path... (bare NFS/SSHFS)
  const bareHostPath =
    /^((?:\[[0-9A-Fa-f:]+\]|[^:/]+)(?::\d{1,5})?):(\/.*)?$/.exec(trimmed);
  if (bareHostPath) {
    return `${bareHostPath[1].toLowerCase()}:${bareHostPath[2] ?? ""}`;
  }
  return trimmed;
}

/**
 * Checks whether a storage volume is network-backed.
 * - Explicit `scope === "network"` -> true
 * - Explicit `scope === "local"` -> false
 * - Unclassified (`scope === undefined`) -> checks fsType and (if present) device heuristically
 */
export function isNetworkStorageVolume(
  vol: Pick<StorageVolume, "scope"> & {
    fsType?: string | null;
    device?: string;
  },
): boolean {
  if (vol.scope === "network") return true;
  if (vol.scope === "local") return false;
  if (isNetworkFsType(vol.fsType)) return true;
  if (typeof vol.device === "string" && looksLikeNetworkDevice(vol.device)) {
    return true;
  }
  return false;
}

/**
 * Checks whether `StorageObservationMeta` authorizes trusting live capacity/placement
 * for the requested `scope` (`"local"` or `"network"`) at `nowMs`.
 * - Legacy snapshots without `storageObservation` (`obs === undefined`) return `true`.
 * - Modern snapshots require `status === "ok" | "partial"` (NEVER `"unavailable"`, `"none"`,
 *   or `"unsupported"`) AND a fresh non-null `observedAt` within the scope max age window.
 */
export function isStorageObservationUsable(
  obs: StorageObservationMeta | undefined,
  scope: StorageVolumeScope,
  nowMs: number,
): boolean {
  if (!obs) return true;
  if (scope === "local") {
    if (obs.localStatus !== "ok" && obs.localStatus !== "partial") {
      return false;
    }
    if (
      typeof obs.localObservedAt !== "number" ||
      !Number.isFinite(obs.localObservedAt) ||
      obs.localObservedAt <= 0
    ) {
      return false;
    }
    return nowMs - obs.localObservedAt <= STORAGE_LOCAL_MAX_AGE_MS;
  }
  if (obs.networkStatus !== "ok" && obs.networkStatus !== "partial") {
    return false;
  }
  if (
    typeof obs.networkObservedAt !== "number" ||
    !Number.isFinite(obs.networkObservedAt) ||
    obs.networkObservedAt <= 0
  ) {
    return false;
  }
  return nowMs - obs.networkObservedAt <= STORAGE_NETWORK_MAX_AGE_MS;
}

/**
 * Checks whether a specific `StorageVolume` is trustworthy for capacity accounting
 * or workload placement at `nowMs`:
 * - On modern snapshots (`obs !== undefined`), requires an explicit verified `vol.scope`
 *   (`"local"` or `"network"` — rejecting display-only `scope: undefined` fallbacks such as
 *   macOS `mactop.volumes`) AND `isStorageObservationUsable(obs, vol.scope, nowMs)`.
 * - On legacy snapshots (`obs === undefined`), accepts volumes whose scope/classification
 *   is valid (preserving backward compatibility with legacy test fixtures).
 */
export function isVolumeUsableForCapacity(
  vol: Pick<StorageVolume, "scope"> & {
    fsType?: string | null;
    device?: string;
  },
  obs: StorageObservationMeta | undefined,
  nowMs: number,
): boolean {
  if (obs) {
    if (vol.scope !== "local" && vol.scope !== "network") {
      return false;
    }
    return isStorageObservationUsable(obs, vol.scope, nowMs);
  }
  return true;
}

/**
 * Centralized primary LOCAL storage volume selector shared across `agentApi.ts`,
 * `HealthEvaluator`, `buildStorageOverview`, and UI cards:
 * - Strictly excludes `scope === "network"` (and unclassified network fsType/devices)
 *   so missing root + available NAS can NEVER satisfy default local placement.
 * - Prefers `/System/Volumes/Data` on Apple Silicon (or `/` on Linux).
 * - Preserves legacy fallback to the first local/unclassified volume when neither root path exists.
 */
export function selectPrimaryStorageVolume<
  T extends {
    mount: string;
    scope?: StorageVolumeScope;
    fsType?: string | null;
    device?: string;
  },
>(volumes: readonly T[], platform?: PlatformType | null): T | null {
  if (!Array.isArray(volumes) || volumes.length === 0) return null;
  const localCandidates = volumes.filter((v) => !isNetworkStorageVolume(v));
  if (localCandidates.length === 0) return null;

  if (platform === "apple-silicon") {
    const dataVol = localCandidates.find(
      (v) => v.mount === "/System/Volumes/Data",
    );
    if (dataVol) return dataVol;
  }

  const rootVol = localCandidates.find((v) => v.mount === "/");
  if (rootVol) return rootVol;

  const fallbackData = localCandidates.find(
    (v) => v.mount === "/System/Volumes/Data",
  );
  if (fallbackData) return fallbackData;

  return localCandidates[0] ?? null;
}

export interface NodeLocalCapacitySummary {
  totalBytes: number;
  usedBytes: number;
  availBytes: number;
  usedPct: number;
  /** Number of local volume entries inspected. */
  volumeCount: number;
  /** Number of distinct physical/container filesystems counted after conservative `fsId` dedup. */
  distinctFilesystemCount: number;
}

/**
 * Conservative local storage capacity deduplication:
 * - Excludes all network volumes (`scope === "network"`).
 * - Deduplicates ONLY when two mounts share the exact same non-empty `fsId`
 *   (e.g. Linux `mountinfo` `major:minor` bind mounts or macOS APFS container `diskX`).
 * - NEVER deduplicates by equal `totalBytes`, so two equal-size independent SSDs remain separate!
 * - When `fsId` is absent, preserves distinct volumes using `volumeId` (never collapsing
 *   two distinct redacted home mounts like `/home/<redacted>/models`).
 */
export function computeNodeLocalCapacity(
  volumes: readonly StorageVolume[],
  platform?: PlatformType | null,
): NodeLocalCapacitySummary | null {
  if (!Array.isArray(volumes) || volumes.length === 0) return null;

  const localVols = volumes.filter(
    (v) =>
      !isNetworkStorageVolume(v) &&
      Number.isFinite(v.totalBytes) &&
      v.totalBytes > 0 &&
      Number.isFinite(v.usedBytes) &&
      v.usedBytes >= 0 &&
      Number.isFinite(v.availBytes) &&
      v.availBytes >= 0,
  );
  if (localVols.length === 0) return null;

  const primary = selectPrimaryStorageVolume(localVols, platform);

  // Deduplicate strictly by explicit `fsId`, falling back to `volumeId` or unique index for redacted mounts.
  const byKey = new Map<string, StorageVolume>();
  for (let i = 0; i < localVols.length; i += 1) {
    const vol = localVols[i];
    const hasFsId = typeof vol.fsId === "string" && vol.fsId.trim().length > 0;
    const hasVolId =
      typeof vol.volumeId === "string" && vol.volumeId.trim().length > 0;
    const key = hasFsId
      ? `fs:${vol.fsId!.trim()}`
      : hasVolId
        ? `vol:${vol.volumeId!.trim()}`
        : isRedactedOrPrivateMount(vol.mount)
          ? `mount:${vol.mount}#${i}`
          : `mount:${vol.mount}`;
    const existing = byKey.get(key);
    if (!existing) {
      byKey.set(key, vol);
    } else if (primary && vol === primary) {
      byKey.set(key, vol);
    }
  }

  let totalBytes = 0;
  let usedBytes = 0;
  let availBytes = 0;
  for (const vol of byKey.values()) {
    totalBytes += vol.totalBytes;
    usedBytes += vol.usedBytes;
    availBytes += vol.availBytes;
  }

  if (totalBytes <= 0) return null;
  return {
    totalBytes,
    usedBytes,
    availBytes,
    usedPct: round1((usedBytes / totalBytes) * 100),
    volumeCount: localVols.length,
    distinctFilesystemCount: byKey.size,
  };
}

export function makeUnsupportedStorageObservation(): StorageObservationMeta {
  return {
    localObservedAt: null,
    localSeq: 0,
    localStatus: "unsupported",
    networkObservedAt: null,
    networkSeq: 0,
    networkStatus: "unsupported",
  };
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

function isNodeStale(
  node: NodeSnapshot,
  nowMs: number,
  pollIntervalMs: number,
): boolean {
  if (isNodeInitializing(node)) return false;
  if (node.stale === true) return true;
  const observedAt = getNodeObservedAt(node);
  if (observedAt === null) return false;
  const thresholdMs = Math.max(
    NODE_STALE_MS,
    getNodeStaleThresholdMs(pollIntervalMs),
  );
  return nowMs - observedAt > thresholdMs;
}

function isNodeFreshOnline(
  node: NodeSnapshot,
  nowMs: number,
  pollIntervalMs: number,
): boolean {
  return (
    node.status === "online" &&
    !isNodeInitializing(node) &&
    !isNodeStale(node, nowMs, pollIntervalMs)
  );
}

function resolveNodeStorageState(
  node: NodeSnapshot,
  nowMs: number,
  pollIntervalMs: number,
  hasUsableLocalVolumes: boolean,
): NodeStorageHealthState {
  if (
    isNodeInitializing(node) ||
    node.status === "offline" ||
    node.status === "sleeping"
  ) {
    return "offline";
  }
  if (isNodeStale(node, nowMs, pollIntervalMs)) {
    return "stale";
  }
  const obs = node.storageObservation;
  if (
    obs?.localStatus === "unsupported" ||
    node.collectorSource === "lucebox-http" ||
    node.collectorSource === "http-inference"
  ) {
    return "unsupported";
  }
  if (node.status !== "online") {
    return "unavailable";
  }
  if (obs) {
    if (
      (obs.localStatus === "ok" || obs.localStatus === "partial") &&
      !isStorageObservationUsable(obs, "local", nowMs)
    ) {
      return "unavailable";
    }
    return obs.localStatus;
  }
  return hasUsableLocalVolumes ? "ok" : "unavailable";
}

function resolveNetworkStatus(
  node: NodeSnapshot,
  nowMs: number,
  hasNetworkVolumes: boolean,
): StorageNetworkStatus {
  const obs = node.storageObservation;
  if (obs) {
    if (
      (obs.networkStatus === "ok" || obs.networkStatus === "partial") &&
      !isStorageObservationUsable(obs, "network", nowMs)
    ) {
      return "unavailable";
    }
    return obs.networkStatus;
  }
  if (
    node.collectorSource === "lucebox-http" ||
    node.collectorSource === "http-inference"
  ) {
    return "unsupported";
  }
  return hasNetworkVolumes ? "ok" : "none";
}

function sanitizeVolumeForOverview(
  vol: StorageVolume,
  hasStorageObs: boolean,
): StorageVolume {
  const classified = classifyMount(vol.device, vol.fsType);
  // Preserve `scope: undefined` for display-only fallback volumes (e.g. macOS mactop.volumes)
  // on modern snapshots so they are never promoted to authoritative `scope: "local"`.
  const scope =
    vol.scope !== undefined
      ? vol.scope
      : hasStorageObs
        ? undefined
        : classified.scope;
  const safeMount = redactMountForDisplay(vol.mount);
  return {
    ...vol,
    mount: safeMount,
    device: classified.sanitizedDevice,
    ...(scope !== undefined ? { scope } : {}),
    poolLabel: scope === "network" ? classified.poolLabel : null,
  };
}

function sumOptionalDiskIo(node: NodeSnapshot): {
  readBytesPerSec: number | null;
  writeBytesPerSec: number | null;
  readIops: number | null;
  writeIops: number | null;
} {
  const ioList = Array.isArray(node.diskIo) ? node.diskIo : [];
  let readBps: number | null = null;
  let writeBps: number | null = null;
  let readIops: number | null = null;
  let writeIops: number | null = null;

  for (const d of ioList) {
    if (
      typeof d.readBytesPerSec === "number" &&
      Number.isFinite(d.readBytesPerSec) &&
      d.readBytesPerSec >= 0
    ) {
      readBps = (readBps ?? 0) + d.readBytesPerSec;
    }
    if (
      typeof d.writeBytesPerSec === "number" &&
      Number.isFinite(d.writeBytesPerSec) &&
      d.writeBytesPerSec >= 0
    ) {
      writeBps = (writeBps ?? 0) + d.writeBytesPerSec;
    }
    if (
      typeof d.readIops === "number" &&
      Number.isFinite(d.readIops) &&
      d.readIops >= 0
    ) {
      readIops = (readIops ?? 0) + d.readIops;
    }
    if (
      typeof d.writeIops === "number" &&
      Number.isFinite(d.writeIops) &&
      d.writeIops >= 0
    ) {
      writeIops = (writeIops ?? 0) + d.writeIops;
    }
  }

  return {
    readBytesPerSec: readBps,
    writeBytesPerSec: writeBps,
    readIops,
    writeIops,
  };
}

export interface BuildStorageOverviewOptions {
  vendor?: StorageVendorFilter;
  nowMs?: number;
  modelInventories?: ReadonlyMap<string, NodeModelInventory>;
  nodeConfigs?: readonly NodeConfig[];
}

/**
 * Pure vendor-aware aggregation returning `StorageOverviewResponse` for `GET /api/storage`
 * and `/storage` UI.
 * - Uses request-time `now` by default (`options?.nowMs ?? Date.now()`) and aligns strictly
 *   with `isNodeFreshOnline()` semantics.
 * - Counts ONLY fresh-online covered nodes with usable local observations (`localStatus === "ok" | "partial"`
 *   within freshness window and verified `scope`).
 * - Preserves honest `"unsupported"` (HTTP-only), `"unavailable"`, `"offline"`, and `"stale"` states.
 * - Returns `networkShares: []` on local-only clusters; when network mounts are detected,
 *   keeps `aggregateBytes: null` whenever network observations are unavailable/stale,
 *   pool identity is opaque/ambiguous, or totals/headroom conflict across nodes.
 */
export function buildStorageOverview(
  snapshot: ClusterSnapshot,
  options?: BuildStorageOverviewOptions,
): StorageOverviewResponse {
  const vendor: StorageVendorFilter = options?.vendor ?? "all";
  const nowMs = options?.nowMs ?? Date.now();
  const pollIntervalMs = snapshot.pollIntervalMs || 2500;

  const matchedNodes = snapshot.nodes.filter((node) => {
    if (vendor === "all") return true;
    return detectNodeEnergyVendor(node) === vendor;
  });

  let coveredNodes = 0;
  let unsupportedNodes = 0;
  let unavailableNodes = 0;
  let offlineOrStaleNodes = 0;

  let fleetLocalTotal = 0;
  let fleetLocalUsed = 0;
  let fleetLocalAvail = 0;

  let totalReadBps: number | null = null;
  let totalWriteBps: number | null = null;
  let tightestMount: StorageTightestMountSummary | null = null;

  const nodeRows: NodeStorageOverview[] = [];

  interface ShareAccumulator {
    key: string;
    label: string;
    opaqueSource: boolean;
    hasUnavailableObs: boolean;
    fsType: string | null;
    mounts: DetectedNetworkShareNodeMount[];
  }
  const shareGroups = new Map<string, ShareAccumulator>();

  for (const node of matchedNodes) {
    const nodeVendor = detectNodeEnergyVendor(node);
    const hasStorageObs = node.storageObservation !== undefined;
    const sanitizedVolumes = (
      Array.isArray(node.storage) ? node.storage : []
    ).map((vol) => sanitizeVolumeForOverview(vol, hasStorageObs));
    const localVolumes = sanitizedVolumes.filter(
      (v) => !isNetworkStorageVolume(v),
    );
    const networkVolumes = sanitizedVolumes.filter((v) =>
      isNetworkStorageVolume(v),
    );

    const usableLocalVolumes = localVolumes.filter((v) =>
      isVolumeUsableForCapacity(v, node.storageObservation, nowMs),
    );
    const isFreshOnline = isNodeFreshOnline(node, nowMs, pollIntervalMs);
    const storageState = resolveNodeStorageState(
      node,
      nowMs,
      pollIntervalMs,
      usableLocalVolumes.length > 0,
    );
    const networkStatus = resolveNetworkStatus(
      node,
      nowMs,
      networkVolumes.length > 0,
    );
    const networkUsable = isStorageObservationUsable(
      node.storageObservation,
      "network",
      nowMs,
    );

    const localCap =
      isFreshOnline &&
      (storageState === "ok" || storageState === "partial") &&
      usableLocalVolumes.length > 0
        ? computeNodeLocalCapacity(usableLocalVolumes, node.platform)
        : null;

    if (storageState === "offline" || storageState === "stale") {
      offlineOrStaleNodes += 1;
    } else if (storageState === "unsupported") {
      unsupportedNodes += 1;
    } else if (localCap !== null) {
      coveredNodes += 1;
      fleetLocalTotal += localCap.totalBytes;
      fleetLocalUsed += localCap.usedBytes;
      fleetLocalAvail += localCap.availBytes;

      for (const vol of usableLocalVolumes) {
        if (
          !Number.isFinite(vol.usedPct) ||
          !Number.isFinite(vol.totalBytes) ||
          vol.totalBytes <= 0
        ) {
          continue;
        }
        if (
          !tightestMount ||
          vol.usedPct > tightestMount.usedPct ||
          (vol.usedPct === tightestMount.usedPct &&
            vol.availBytes < tightestMount.availBytes) ||
          (vol.usedPct === tightestMount.usedPct &&
            vol.availBytes === tightestMount.availBytes &&
            `${node.id}:${vol.mount}`.localeCompare(
              `${tightestMount.nodeId}:${tightestMount.mount}`,
            ) < 0)
        ) {
          tightestMount = {
            nodeId: node.id,
            nodeName: node.name,
            mount: vol.mount,
            fsType: vol.fsType,
            totalBytes: vol.totalBytes,
            usedBytes: vol.usedBytes,
            availBytes: vol.availBytes,
            usedPct: round1(vol.usedPct),
          };
        }
      }
    } else {
      unavailableNodes += 1;
    }

    const diskIo = isFreshOnline
      ? sumOptionalDiskIo(node)
      : {
          readBytesPerSec: null,
          writeBytesPerSec: null,
          readIops: null,
          writeIops: null,
        };

    if (isFreshOnline) {
      if (diskIo.readBytesPerSec !== null) {
        totalReadBps = (totalReadBps ?? 0) + diskIo.readBytesPerSec;
      }
      if (diskIo.writeBytesPerSec !== null) {
        totalWriteBps = (totalWriteBps ?? 0) + diskIo.writeBytesPerSec;
      }
    }

    // Collect detected network shares ONLY from fresh-online nodes.
    // Retain cached rows for visibility even when networkStatus is unavailable/stale,
    // but mark `hasUnavailableObs` so aggregateBytes stays strictly `null`.
    // Treat redacted sources (`<redacted>`) as opaque/ambiguous so distinct private
    // exports never merge across `<redacted>` labels or report a non-null aggregate.
    if (isFreshOnline && networkVolumes.length > 0) {
      for (let volIdx = 0; volIdx < networkVolumes.length; volIdx += 1) {
        const vol = networkVolumes[volIdx];
        const label = vol.poolLabel || vol.device || "network-share";
        const isRedactedSource =
          label.includes("<redacted>") || vol.device.includes("<redacted>");
        const isOpaqueSource =
          vol.device === "network-share" ||
          vol.device === "unknown" ||
          isRedactedSource;
        const groupKey = isOpaqueSource
          ? `opaque:${node.id}:${vol.volumeId ?? vol.fsId ?? `${vol.mount}#${volIdx}`}`
          : canonicalizeNetworkShareGroupKey(label);

        let group = shareGroups.get(groupKey);
        if (!group) {
          group = {
            key: groupKey,
            label,
            opaqueSource: isOpaqueSource,
            hasUnavailableObs: false,
            fsType: vol.fsType ?? null,
            mounts: [],
          };
          shareGroups.set(groupKey, group);
        }
        if (
          !networkUsable ||
          !isVolumeUsableForCapacity(vol, node.storageObservation, nowMs)
        ) {
          group.hasUnavailableObs = true;
        }
        group.mounts.push({
          nodeId: node.id,
          nodeName: node.name,
          mount: vol.mount,
          device: vol.device,
          fsType: vol.fsType ?? null,
          totalBytes: vol.totalBytes,
          usedBytes: vol.usedBytes,
          availBytes: vol.availBytes,
          usedPct: round1(vol.usedPct),
        });
      }
    }

    const primaryVol = selectPrimaryStorageVolume(
      usableLocalVolumes.length > 0 ? usableLocalVolumes : localVolumes,
      node.platform,
    );
    const diskAlerts = (Array.isArray(node.alerts) ? node.alerts : [])
      .filter((a) => a.category === "disk")
      .map((a) => ({
        id: a.id,
        severity: a.severity,
        title: a.title,
        detail: a.detail,
      }));

    const maxNvmeTempC =
      isFreshOnline &&
      typeof node.thermals?.maxNvmeTempC === "number" &&
      Number.isFinite(node.thermals.maxNvmeTempC)
        ? node.thermals.maxNvmeTempC
        : null;

    nodeRows.push({
      nodeId: node.id,
      nodeName: node.name,
      platform: node.platform,
      vendor: nodeVendor,
      status: node.status,
      stale: isNodeStale(node, nowMs, pollIntervalMs),
      storageState,
      localObservedAt:
        node.storageObservation?.localObservedAt ??
        (isFreshOnline && localVolumes.length > 0
          ? getNodeObservedAt(node)
          : null),
      localSeq: node.storageObservation?.localSeq ?? 0,
      networkObservedAt: node.storageObservation?.networkObservedAt ?? null,
      networkStatus,
      localTotalBytes: localCap?.totalBytes ?? null,
      localUsedBytes: localCap?.usedBytes ?? null,
      localAvailBytes: localCap?.availBytes ?? null,
      localUsedPct: localCap?.usedPct ?? null,
      primaryMount: primaryVol?.mount ?? null,
      localVolumes,
      networkVolumes,
      maxNvmeTempC,
      readBytesPerSec: diskIo.readBytesPerSec,
      writeBytesPerSec: diskIo.writeBytesPerSec,
      readIops: diskIo.readIops,
      writeIops: diskIo.writeIops,
      diskAlerts,
    });
  }

  // Finalize detected network shares conservatively
  const networkShares: DetectedNetworkShareSummary[] = [];
  for (const group of shareGroups.values()) {
    const distinctNodes = new Set(group.mounts.map((m) => m.nodeId));
    let aggregateBytes: StorageCapacityBytesSummary | null = null;
    let aggregateAmbiguousReason: string | null = null;

    if (group.hasUnavailableObs) {
      aggregateAmbiguousReason =
        "Network share capacity observation is stale or unavailable; cached rows shown for display only.";
    } else if (group.opaqueSource) {
      aggregateAmbiguousReason =
        "Share source was redacted or ambiguous; pooled capacity cannot be verified.";
    } else if (group.mounts.length === 1) {
      const m = group.mounts[0];
      aggregateBytes = {
        totalBytes: m.totalBytes,
        usedBytes: m.usedBytes,
        availBytes: m.availBytes,
        usedPct: m.usedPct,
      };
    } else {
      // Require BOTH consistent totalBytes AND consistent headroom/availBytes (within 2% of total)
      const totals = group.mounts.map((m) => m.totalBytes);
      const avails = group.mounts.map((m) => m.availBytes);
      const useds = group.mounts.map((m) => m.usedBytes);
      const minTotal = Math.min(...totals);
      const maxTotal = Math.max(...totals);
      const minAvail = Math.min(...avails);
      const maxAvail = Math.max(...avails);
      const minUsed = Math.min(...useds);
      const maxUsed = Math.max(...useds);

      const totalsMatch =
        minTotal > 0 && (maxTotal - minTotal) / maxTotal <= 0.02;
      const headroomMatches =
        maxTotal > 0 &&
        (maxAvail - minAvail) / maxTotal <= 0.02 &&
        (maxUsed - minUsed) / maxTotal <= 0.02;

      if (totalsMatch && headroomMatches) {
        const rep = group.mounts[0];
        aggregateBytes = {
          totalBytes: rep.totalBytes,
          usedBytes: rep.usedBytes,
          availBytes: rep.availBytes,
          usedPct: rep.usedPct,
        };
      } else if (!totalsMatch) {
        aggregateAmbiguousReason =
          "Mounting nodes reported different totals for this share; underlying pool capacity is ambiguous.";
      } else {
        aggregateAmbiguousReason =
          "Mounting nodes reported conflicting available headroom for this share; quota or subtree identity is ambiguous.";
      }
    }

    networkShares.push({
      id: makeOpaqueFsId(`net:${group.key}`),
      label: group.label,
      fsType: group.fsType,
      mounts: group.mounts,
      nodeCount: distinctNodes.size,
      aggregateBytes,
      aggregateAmbiguousReason,
    });
  }

  networkShares.sort(
    (a, b) => a.label.localeCompare(b.label) || a.id.localeCompare(b.id),
  );

  // Fleet-level network aggregate: ONLY unambiguous when exactly 1 verified fresh share exists
  const networkAggregateBytes: StorageCapacityBytesSummary | null =
    networkShares.length === 1 && networkShares[0].aggregateBytes !== null
      ? { ...networkShares[0].aggregateBytes }
      : null;

  const totals: StorageFleetTotals = {
    localTotalBytes: coveredNodes > 0 ? fleetLocalTotal : null,
    localUsedBytes: coveredNodes > 0 ? fleetLocalUsed : null,
    localAvailBytes: coveredNodes > 0 ? fleetLocalAvail : null,
    localUsedPct:
      coveredNodes > 0 && fleetLocalTotal > 0
        ? round1((fleetLocalUsed / fleetLocalTotal) * 100)
        : null,
    totalNodes: matchedNodes.length,
    coveredNodes,
    unsupportedNodes,
    unavailableNodes,
    offlineOrStaleNodes,
    totalReadBytesPerSec: totalReadBps,
    totalWriteBytesPerSec: totalWriteBps,
    tightestMount,
    detectedNetworkShareCount: networkShares.length,
  };

  const modelInventory =
    options?.modelInventories !== undefined || options?.nodeConfigs !== undefined
      ? buildModelInventoryOverview(
          snapshot,
          options?.modelInventories ?? new Map(),
          {
            vendor,
            nowMs,
            nodeConfigs: options?.nodeConfigs,
          },
        )
      : undefined;

  return {
    generatedAt: snapshot.generatedAt ?? nowMs,
    vendor,
    totals,
    nodes: nodeRows,
    networkShares,
    networkAggregateBytes,
    ...(modelInventory !== undefined ? { modelInventory } : {}),
  };
}
