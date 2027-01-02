import { StringDecoder } from "node:string_decoder";
import type {
  AneMetrics,
  ContainerInfo,
  CpuClusterMap,
  CpuMetrics,
  DiskIo,
  DockerStatus,
  EngineSnapshot,
  FanSensor,
  GpuMetrics,
  GpuProcess,
  ListeningPort,
  MemoryMetrics,
  MemoryPressureLevel,
  NetworkInterface,
  NodeConfig,
  NodeSnapshot,
  NodeStaticInfo,
  RdmaPort,
  StorageObservationMeta,
  StorageVolume,
  ThermalMetrics,
  ThermalSensor,
  ThermalSensorCategory,
  UnavailableMetric,
} from "../../shared/types.ts";
import {
  classifyMount,
  makeOpaqueFsId,
  redactMountForDisplay,
} from "../../shared/storage.ts";
import type { NodeCollector } from "./collectorInterface.ts";
import { EngineProbe } from "./engineProbe.ts";
import {
  HostBackoff,
  isAbortError,
  isHostUnreachable,
  localExec,
  spawnMactopStream,
  sshExec,
  type MactopStreamCallbacks,
  type MactopStreamExitInfo,
  type MactopStreamFactory,
  type MactopStreamHandle,
  type SshExecResult,
} from "./ssh.ts";

/**
 * Lightweight core macOS telemetry that never depends on mactop (~100-250ms).
 * Keeps GPU utilization/memory, unified memory (vm_stat), swap, pressure,
 * CPU/load, uptime, and top processes live even if mactop stalls under heavy load.
 */
const FAST_CORE_SCRIPT = `
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"
echo "===IOACCEL==="
ioreg -r -c IOAccelerator 2>/dev/null | grep -m 1 "\\"PerformanceStatistics\\"" || true
echo "===VMSTAT==="
vm_stat 2>/dev/null || true
echo "===SWAP==="
sysctl -n vm.swapusage 2>/dev/null || true
echo "===PRESSURE==="
sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null || true
echo "===MEMSIZE==="
sysctl -n hw.memsize 2>/dev/null || true
echo "===LOAD==="
sysctl -n vm.loadavg 2>/dev/null || true
echo "===BOOTTIME==="
sysctl -n kern.boottime 2>/dev/null || true
echo "===PS==="
ps -axo pid=,rss=,comm= -m 2>/dev/null | head -n 10 || true
echo "===PCPU==="
ps -axo pcpu= 2>/dev/null || true
echo "===TOPCPU==="
if ! command -v mactop >/dev/null 2>&1; then
  top -l 2 -n 0 -s 0 2>/dev/null | awk '/CPU usage:/ {line=$0} END {print line}' || true
fi
`;

const SLOW_POLL_SCRIPT = `
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"
echo "===STATIC==="
echo "HOSTNAME|$(hostname 2>/dev/null || true)"
echo "OS|$(sw_vers -productName 2>/dev/null || echo macOS) $(sw_vers -productVersion 2>/dev/null || true)"
echo "KERNEL|$(uname -r 2>/dev/null || true)"
echo "ARCH|$(uname -m 2>/dev/null || true)"
echo "CORES|$(sysctl -n hw.ncpu 2>/dev/null || true)"
echo "CPU_MODEL|$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
echo "HW_MODEL|$(sysctl -n hw.model 2>/dev/null || true)"
echo "MEMSIZE|$(sysctl -n hw.memsize 2>/dev/null || true)"
echo "GPU_CORES|$(ioreg -r -c IOAccelerator -d 1 2>/dev/null | awk -F'= ' '/gpu-core-count/{print $2; exit}' || true)"
echo "===PERFLEVELS==="
sysctl hw.perflevel0.name hw.perflevel0.physicalcpu hw.perflevel1.name hw.perflevel1.physicalcpu hw.perflevel2.name hw.perflevel2.physicalcpu hw.perflevel3.name hw.perflevel3.physicalcpu 2>/dev/null || true
echo "===IFCONFIG==="
ifconfig 2>/dev/null || true
echo "===ARP==="
arp -an 2>/dev/null || true
echo "===LSOF==="
lsof -nP +c 0 -iTCP -sTCP:LISTEN 2>/dev/null || true
echo "===NATIV_PIDS==="
ps -axww -o pid=,comm= 2>/dev/null | awk 'index($0, "/Nativ.app/Contents/") && index($0, "/mlx-vlm-server/python/bin/python") { print $1 }' || true
echo "===SPLASH_PIDS==="
ps -axww -o pid=,comm= 2>/dev/null | awk 'index($0, "/Splash.app/Contents/") || index($0, "/Cellar/splash/") || $2 ~ /(^|\/)splash(-server)?$/ { print $1 }' || true
echo "===MTPLX_PIDS==="
ps -axww -o pid=,args= 2>/dev/null | awk '$2 !~ /(^|\\/)?(awk|sh|zsh|bash)$/ && (index($0, "/MTPLX.app/Contents/") || index($0, "mtplx.server.openai") || $2 ~ /(^|\\/)mtplx$/ || ($2 ~ /(^|\\/)python[0-9.]*$/ && $0 ~ /(^|[[:space:]\\/])mtplx([[:space:]]|$)/)) { print $1 }' || true
echo "===STRATA_PIDS==="
ps -axww -o pid=,args= 2>/dev/null | awk '$2 !~ /(^|\\/)?(awk|sh|zsh|bash)$/ && (index($0, "/Strata.app/Contents/") || $2 ~ /(^|\\/)strata(-server)?$/ || ($2 ~ /(^|\\/)([Pp]ython[0-9.]*)$/ && $0 ~ /(^|[[:space:]])serve\\.server([[:space:]]|$)/ && (index($2, "/strata/") || $0 ~ /--engine([[:space:]]+|=)strata([[:space:]]|$)/))) { print $1 }' || true
echo "===DOCKER_STATUS==="
docker_bin=""
if command -v docker >/dev/null 2>&1; then
  docker_bin=$(command -v docker)
elif [ -x /usr/local/bin/docker ]; then
  docker_bin="/usr/local/bin/docker"
elif [ -x /opt/homebrew/bin/docker ]; then
  docker_bin="/opt/homebrew/bin/docker"
elif [ -x /Applications/Docker.app/Contents/Resources/bin/docker ]; then
  docker_bin="/Applications/Docker.app/Contents/Resources/bin/docker"
elif [ -x "$HOME/.orbstack/bin/docker" ]; then
  docker_bin="$HOME/.orbstack/bin/docker"
elif [ -x "$HOME/.rd/bin/docker" ]; then
  docker_bin="$HOME/.rd/bin/docker"
fi
docker_running=0
if [ -n "$docker_bin" ]; then
  if command -v timeout >/dev/null 2>&1; then
    dinfo=$(timeout 2 "$docker_bin" info --format '{{.ServerVersion}}|{{.ContainersRunning}}|{{.Containers}}' 2>/dev/null)
    drc=$?
  elif command -v gtimeout >/dev/null 2>&1; then
    dinfo=$(gtimeout 2 "$docker_bin" info --format '{{.ServerVersion}}|{{.ContainersRunning}}|{{.Containers}}' 2>/dev/null)
    drc=$?
  elif command -v perl >/dev/null 2>&1; then
    dinfo=$(perl -e 'alarm 2; exec @ARGV' "$docker_bin" info --format '{{.ServerVersion}}|{{.ContainersRunning}}|{{.Containers}}' 2>/dev/null)
    drc=$?
  else
    dinfo=$("$docker_bin" info --format '{{.ServerVersion}}|{{.ContainersRunning}}|{{.Containers}}' 2>/dev/null)
    drc=$?
  fi
  if [ "$drc" -eq 0 ] && [ -n "$dinfo" ]; then
    dline=$(printf "%s\\n" "$dinfo" | head -n 1)
    case "$dline" in
      \\|*) echo "stopped" ;;
      *)
        printf "running|%s\\n" "$dline"
        docker_running=1
        ;;
    esac
  else
    echo "stopped"
  fi
else
  echo "missing"
fi
echo "===DOCKER==="
if [ "$docker_running" -eq 1 ]; then
  if command -v timeout >/dev/null 2>&1; then
    timeout 2 "$docker_bin" ps -a --no-trunc --format "{{.ID}}\t{{.Names}}\t{{.Image}}\t{{.State}}\t{{.Status}}\t{{.Command}}\t{{.Ports}}" 2>/dev/null || true
  elif command -v gtimeout >/dev/null 2>&1; then
    gtimeout 2 "$docker_bin" ps -a --no-trunc --format "{{.ID}}\t{{.Names}}\t{{.Image}}\t{{.State}}\t{{.Status}}\t{{.Command}}\t{{.Ports}}" 2>/dev/null || true
  elif command -v perl >/dev/null 2>&1; then
    perl -e 'alarm 2; exec @ARGV' "$docker_bin" ps -a --no-trunc --format "{{.ID}}\t{{.Names}}\t{{.Image}}\t{{.State}}\t{{.Status}}\t{{.Command}}\t{{.Ports}}" 2>/dev/null || true
  else
    "$docker_bin" ps -a --no-trunc --format "{{.ID}}\t{{.Names}}\t{{.Image}}\t{{.State}}\t{{.Status}}\t{{.Command}}\t{{.Ports}}" 2>/dev/null || true
  fi
fi
`;

function wrapForRemoteSh(script: string): string {
  return `sh -c '${script.replace(/'/g, `'\\''`)}'`;
}

/**
 * Isolated local-only macOS storage capacity & mount-table probe.
 * Uses `mount` (in-memory kernel mount table) + `df -l` (strictly local filesystems)
 * so a hung SMB/NFS share can never stall slow discovery (Docker/ports) or local disks.
 */
const MAC_LOCAL_STORAGE_SCRIPT = `
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"
echo "===MOUNT==="
mount 2>/dev/null || true
if LC_ALL=C df -kPY / >/dev/null 2>&1; then
  df_flags="-kPY"
else
  df_flags="-kP"
fi
echo "===DF_LOCAL==="
LC_ALL=C df -l $df_flags 2>/dev/null
df_rc=$?
echo "===DF_LOCAL_RC==="
echo "$df_rc"
`;

/**
 * Isolated optional macOS network-filesystem capacity probe.
 * Invoked ONLY when `mount` reports mounted `smbfs`/`nfs`/`afpfs`/`webdav` filesystems.
 */
const MAC_NETWORK_STORAGE_SCRIPT = `
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"
if LC_ALL=C df -kPY / >/dev/null 2>&1; then
  df_flags="-kPY"
else
  df_flags="-kP"
fi
echo "===DF_NET==="
if command -v timeout >/dev/null 2>&1; then
  LC_ALL=C timeout 5 df $df_flags -T smbfs,nfs,afpfs,webdav 2>/dev/null
  df_rc=$?
elif command -v gtimeout >/dev/null 2>&1; then
  LC_ALL=C gtimeout 5 df $df_flags -T smbfs,nfs,afpfs,webdav 2>/dev/null
  df_rc=$?
elif command -v perl >/dev/null 2>&1; then
  LC_ALL=C perl -e 'alarm 5; exec @ARGV' df $df_flags -T smbfs,nfs,afpfs,webdav 2>/dev/null
  df_rc=$?
else
  LC_ALL=C df $df_flags -T smbfs,nfs,afpfs,webdav 2>/dev/null
  df_rc=$?
fi
echo "===DF_NET_RC==="
echo "$df_rc"
`;

const CORE_POLL_TIMEOUT_MS = 10_000;
const SLOW_POLL_TIMEOUT_MS = 10_000;
const SLOW_POLL_INTERVAL_MS = 10_000;
const SLOW_DISCOVERY_MAX_AGE_MS = 60_000;
const LOCAL_STORAGE_POLL_INTERVAL_MS = 15_000;
const LOCAL_STORAGE_TIMEOUT_MS = 10_000;
const LOCAL_STORAGE_MAX_AGE_MS = 60_000;
const NET_STORAGE_POLL_INTERVAL_MS = 60_000;
const NET_STORAGE_TIMEOUT_MS = 8_000;
const NET_STORAGE_MAX_BACKOFF_MS = 300_000;
const NET_STORAGE_MAX_AGE_MS = 180_000;
const PORTS_CACHE_MAX_AGE_MS = 60_000;
const MACTOP_LIVE_PREFER_AGE_MS = 10_000;

/** Sampling interval for the persistent `mactop --headless --count 0` stream */
export const MACTOP_STREAM_INTERVAL_MS = 2_000;
/** Hard minimum cooldown before respawning a persistent `mactop` stream */
export const MACTOP_STREAM_MIN_RESPAWN_MS = 5_000;
/** Cap on exponential respawn backoff for failing/short-lived `mactop` streams */
export const MACTOP_STREAM_MAX_BACKOFF_MS = 60_000;
/** Minimum uptime (with >=1 valid sample) or sample count (>=2) to mark a stream stable */
export const MACTOP_STREAM_STABLE_MS = 10_000;
export const MACTOP_STREAM_STABLE_SAMPLES = 2;
/** Watchdog silence limit before killing a wedged `mactop` stream (< MACTOP_STALE_MAX_AGE_MS) */
export const MACTOP_STREAM_STALL_MS = 20_000;
/** Backoff when `mactop` is absent on the host (exit code 127) */
export const MACTOP_MISSING_BACKOFF_MS = 300_000;
/** Maximum buffered bytes per line or multi-line JSON frame in `MactopStreamParser` */
export const MACTOP_STREAM_MAX_BUFFER_BYTES = 256 * 1024;

/** Number of consecutive mactop failures before switching from stale-while-revalidate to fallback */
export const MACTOP_PERSISTENT_FAIL_THRESHOLD = 3;
/** Max age of cached mactop telemetry during transient stale-while-revalidate window */
export const MACTOP_STALE_MAX_AGE_MS = 30_000;
/** Number of consecutive whole-poll failures before marking an online node offline */
export const MAC_OFFLINE_FAIL_THRESHOLD = 3;

export type MacExecKind =
  | "core"
  | "mactop"
  | "slow"
  | "storage-local"
  | "storage-network";

export type MacExecFn = (
  script: string,
  timeoutMs: number,
  kind: MacExecKind,
  signal?: AbortSignal,
) => Promise<SshExecResult>;

export interface MactopSample {
  soc_metrics?: {
    cpu_power?: number;
    gpu_power?: number;
    ane_power?: number;
    dram_power?: number;
    system_power?: number;
    chip_power?: number;
    total_power?: number;
    gpu_freq_mhz?: number;
    gpu_active?: number;
    e_cluster_active?: number;
    p_cluster_active?: number;
    s_cluster_active?: number;
    e_cluster_freq_mhz?: number;
    p_cluster_freq_mhz?: number;
    s_cluster_freq_mhz?: number;
    e_cluster_max_freq_mhz?: number;
    p_cluster_max_freq_mhz?: number;
    s_cluster_max_freq_mhz?: number;
    soc_temp?: number;
    cpu_temp?: number;
    gpu_temp?: number;
    dram_read_bw_gbs?: number;
    dram_write_bw_gbs?: number;
    dram_bw_combined_gbs?: number;
    ane_read_bw_gbs?: number;
    ane_write_bw_gbs?: number;
    ane_bw_combined_gbs?: number;
    ane_active?: number;
    ane_cluster_count?: number;
    ane_cluster_active?: number[];
  };
  memory?: {
    total?: number;
    used?: number;
    available?: number;
    swap_total?: number;
    swap_used?: number;
    compressed?: number;
    pressure_level?: number;
    pressure_state?: string;
  };
  net_disk?: {
    in_bytes_per_sec?: number;
    out_bytes_per_sec?: number;
    read_ops_per_sec?: number;
    write_ops_per_sec?: number;
    read_kbytes_per_sec?: number;
    write_kbytes_per_sec?: number;
  };
  cpu_usage?: number;
  gpu_usage?: number;
  gpu_metrics?: {
    freq_mhz?: number;
    active_percent?: number;
  };
  tflops_fp16?: number;
  system_info?: {
    name?: string;
    core_count?: number;
    e_core_count?: number;
    p_core_count?: number;
    s_core_count?: number;
    gpu_core_count?: number;
  };
  thermal_state?: string;
  processes?: {
    pid: number;
    command: string;
    cpu_percent?: number;
    gpu_ms_per_sec?: number;
    memory_percent?: number;
    rss_kb?: number;
  }[];
  ports?: {
    port: number;
    protocol: string;
    bind: string;
    pid: number;
    command: string;
  }[];
  network_links?: {
    ethernet?: {
      name: string;
      link_up: boolean;
      speed_mbps: number;
    }[];
    wifi?: {
      interface?: string;
      tx_rate_mbps?: number;
      connected?: boolean;
    };
  };
  volumes?: {
    name: string;
    total_gb: number;
    used_gb: number;
    used_percent: number;
  }[];
  thunderbolt_info?: {
    buses?: {
      name: string;
      status: string;
      speed?: string;
      network_stats?: {
        interface_name?: string;
        bytes_in_per_sec?: number;
        bytes_out_per_sec?: number;
      };
      rdma_device?: {
        name: string;
        transport?: string;
        port_state?: string;
        active_mtu?: number;
        link_layer?: string;
        interface?: string;
      };
    }[];
  };
  rdma_status?: {
    available?: boolean;
    status?: string;
    devices?: {
      name: string;
      transport?: string;
      port_state?: string;
      active_mtu?: number;
      link_layer?: string;
      interface?: string;
    }[];
  };
  fans?: {
    id?: number;
    name?: string;
    rpm?: number;
    min_rpm?: number;
    max_rpm?: number;
  }[];
  temperatures?: {
    group: string;
    avg_celsius: number;
    max_celsius?: number;
  }[];
  battery?: {
    present?: boolean;
    percent?: number;
    is_charging?: boolean;
  };
  power_supply?: {
    on_ac_power?: boolean;
    adapter_connected?: boolean;
    adapter_watts?: number;
    source?: string;
    adapter_description?: string;
  };
}

interface SlowCache {
  fetchedAt: number;
  staticInfo: Partial<NodeStaticInfo>;
  clusterCores: CpuClusterMap | null;
  ipByIface: Map<string, string>;
  subnetByIface: Map<string, string>;
  peerIpsByIface: Map<string, string[]>;
  mtuByIface: Map<string, number>;
  lsofPorts: ListeningPort[];
  containers: ContainerInfo[];
  rawContainers: ContainerInfo[];
  dockerStatus: DockerStatus | null;
}

function emptySlowCache(): SlowCache {
  return {
    fetchedAt: 0,
    staticInfo: {},
    clusterCores: null,
    ipByIface: new Map(),
    subnetByIface: new Map(),
    peerIpsByIface: new Map(),
    mtuByIface: new Map(),
    lsofPorts: [],
    containers: [],
    rawContainers: [],
    dockerStatus: null,
  };
}

interface MacMountMeta {
  fsType: string | null;
  isDiskImage: boolean;
  isReadOnly: boolean;
  rawDevice: string;
}

interface MacMountParsed {
  metaByMount: Map<string, MacMountMeta>;
  networkMounts: Array<{
    mount: string;
    fsType: string | null;
    source: string;
    identity: string;
  }>;
  parsedLines: number;
}

interface MacStorageCache {
  localVolumes: StorageVolume[];
  localObservedAt: number | null;
  localSeq: number;
  localStatus: StorageObservationMeta["localStatus"];
  localLastAttemptAt: number;
  localLastSuccessAt: number;
  consecutiveLocalFailures: number;
  hasDetectedNetworkMounts: boolean;
  detectedNetworkMountCount: number;
  /** Maps raw unredacted mount path -> full mount identity (fsType + rawDevice). */
  authorizedNetworkMounts: Map<string, string>;
  netInventoryGen: number;
  networkVolumesByRawMount: Map<string, StorageVolume>;
  networkVolumes: StorageVolume[];
  networkObservedAt: number | null;
  networkSeq: number;
  networkStatus: StorageObservationMeta["networkStatus"];
  netLastAttemptAt: number;
  netNextAttemptAt: number;
  netLastSuccessAt: number;
  consecutiveNetFailures: number;
}

function emptyMacStorageCache(): MacStorageCache {
  return {
    localVolumes: [],
    localObservedAt: null,
    localSeq: 0,
    localStatus: "unavailable",
    localLastAttemptAt: 0,
    localLastSuccessAt: 0,
    consecutiveLocalFailures: 0,
    hasDetectedNetworkMounts: false,
    detectedNetworkMountCount: 0,
    authorizedNetworkMounts: new Map(),
    netInventoryGen: 0,
    networkVolumesByRawMount: new Map(),
    networkVolumes: [],
    networkObservedAt: null,
    networkSeq: 0,
    networkStatus: "none",
    netLastAttemptAt: 0,
    netNextAttemptAt: 0,
    netLastSuccessAt: 0,
    consecutiveNetFailures: 0,
  };
}

function mapsEqual(
  a: ReadonlyMap<string, string>,
  b: ReadonlyMap<string, string>,
): boolean {
  if (a.size !== b.size) return false;
  for (const [k, v] of a.entries()) {
    if (b.get(k) !== v) return false;
  }
  return true;
}

const MAC_MOUNT_LINE_RE = /^(.+?)\s+on\s+(\/.*)\s+\(([^)]+)\)\s*$/;
const MAC_DF_WITH_TYPE_RE =
  /^(.*?)\s+(\S+)\s+(\d+)\s+(-?\d+)\s+(-?\d+)\s+(?:\d+%|-\s*)\s+(\/.*)$/;
const MAC_DF_PLAIN_RE =
  /^(.*?)\s+(\d+)\s+(-?\d+)\s+(-?\d+)\s+(?:\d+%|-\s*)\s+(\/.*)$/;
const MAC_VIRTUAL_FS_TYPES = new Set([
  "devfs",
  "autofs",
  "mtmfs",
  "nullfs",
  "fdesc",
]);

/**
 * Parse macOS `mount` output to extract filesystem types, disk-image flags,
 * and whether any network filesystems (`smbfs`/`nfs`/`afpfs`/`webdav`) are mounted.
 */
export function parseMacMountOutput(text: string): MacMountParsed {
  const metaByMount = new Map<string, MacMountMeta>();
  const networkMounts: MacMountParsed["networkMounts"] = [];
  let parsedLines = 0;

  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line) continue;
    const m = MAC_MOUNT_LINE_RE.exec(line);
    if (!m) continue;
    parsedLines += 1;
    const rawDevice = m[1].trim();
    const rawMount = m[2].trim();
    const opts = m[3]
      .split(",")
      .map((s) => s.trim().toLowerCase())
      .filter(Boolean);
    const fsType = opts[0] || null;
    const isReadOnly = opts.includes("read-only");
    const isDiskImage = opts.some((o) => o.includes("disk image"));

    metaByMount.set(rawMount, {
      fsType,
      isDiskImage,
      isReadOnly,
      rawDevice,
    });

    const classified = classifyMount(rawDevice, fsType);
    if (classified.scope === "network") {
      networkMounts.push({
        mount: rawMount,
        fsType,
        source: classified.sanitizedDevice,
        identity: `${fsType ?? ""}|${rawDevice}`,
      });
    }
  }

  return { metaByMount, networkMounts, parsedLines };
}

function isMacLocalMountAllowed(
  rawMount: string,
  rawDevice: string,
  fsType: string | null,
  meta?: MacMountMeta,
): boolean {
  if (fsType && MAC_VIRTUAL_FS_TYPES.has(fsType.toLowerCase())) {
    return false;
  }
  if (meta?.isDiskImage) {
    return false;
  }
  if (
    rawDevice.startsWith("com.apple.TimeMachine") ||
    rawMount.startsWith("/Volumes/com.apple.TimeMachine") ||
    rawMount.startsWith("/Volumes/.timemachine") ||
    rawMount.startsWith("/Library/Developer/CoreSimulator") ||
    rawMount === "/Volumes/Recovery"
  ) {
    return false;
  }
  if (rawMount === "/" || rawMount === "/System/Volumes/Data") {
    return true;
  }
  return rawMount.startsWith("/Volumes/");
}

function computeMacLocalFsId(
  sanitizedDevice: string,
  fsType: string | null,
  rawMount: string,
): string {
  const normFs = (fsType ?? "").toLowerCase();
  const apfsMatch = /^\/dev\/(disk\d+)s\d+/.exec(sanitizedDevice);
  if (
    apfsMatch &&
    (normFs === "apfs" ||
      (!normFs && (rawMount === "/" || rawMount === "/System/Volumes/Data")))
  ) {
    return makeOpaqueFsId(`apfs:${apfsMatch[1]}`);
  }
  return makeOpaqueFsId(`mac:${sanitizedDevice}:${rawMount}`);
}

/**
 * Parse macOS `df -l -kPY` / `df -l -kP` (local) or `df -kPY -T ...` (network)
 * output safely with spaces in device/mount paths, APFS container `fsId`
 * deduplication (NEVER equal-size heuristics), credential stripping, and
 * `/Users/<username>` redaction.
 */
export function parseMacDfOutput(
  text: string,
  expectedScope: "local" | "network",
  metaByMount?: ReadonlyMap<string, MacMountMeta>,
): {
  volumes: StorageVolume[];
  rawMounts: string[];
  sawHeader: boolean;
  unparsedLines: number;
} {
  const lines = text.split("\n");
  const header = lines.find((l) => /^Filesystem\b/i.test(l.trim())) ?? "";
  const sawHeader = header.length > 0;
  const hasFsTypeCol = /\bType\b/i.test(header);

  const parsedEntries: Array<{ rawMount: string; volume: StorageVolume }> = [];
  const seenRawMount = new Set<string>();
  let unparsedLines = 0;

  for (const raw of lines) {
    const line = raw.trim();
    if (!line) continue;
    if (/^Filesystem\b/i.test(line)) continue;

    let rawDevice: string;
    let fsType: string | null;
    let totalK: number;
    let availK: number;
    let rawMount: string;

    if (hasFsTypeCol) {
      const m = MAC_DF_WITH_TYPE_RE.exec(line);
      if (!m) {
        unparsedLines += 1;
        continue;
      }
      rawDevice = m[1].trim();
      fsType = m[2].trim() || null;
      totalK = Number(m[3]);
      availK = Number(m[5]);
      rawMount = m[6].trim();
    } else {
      const m = MAC_DF_PLAIN_RE.exec(line);
      if (!m) {
        unparsedLines += 1;
        continue;
      }
      rawDevice = m[1].trim();
      totalK = Number(m[2]);
      availK = Number(m[4]);
      rawMount = m[5].trim();
      fsType =
        metaByMount?.get(rawMount)?.fsType ??
        (rawDevice.startsWith("//")
          ? "smbfs"
          : rawMount === "/" || rawMount === "/System/Volumes/Data"
            ? "apfs"
            : null);
    }

    const meta = metaByMount?.get(rawMount);
    if (!fsType && meta?.fsType) {
      fsType = meta.fsType;
    }

    const classified = classifyMount(rawDevice, fsType);
    if (classified.scope !== expectedScope) {
      continue;
    }

    if (
      expectedScope === "local" &&
      !isMacLocalMountAllowed(rawMount, rawDevice, fsType, meta)
    ) {
      continue;
    }

    if (seenRawMount.has(rawMount)) {
      continue;
    }
    const safeMount = redactMountForDisplay(rawMount);
    if (
      !safeMount ||
      !Number.isFinite(totalK) ||
      totalK <= 0 ||
      !Number.isFinite(availK)
    ) {
      continue;
    }
    seenRawMount.add(rawMount);

    const totalBytes = totalK * 1024;
    const availBytes = Math.max(0, availK * 1024);
    const usedBytes = Math.max(0, totalBytes - availBytes);

    const fsId =
      expectedScope === "local"
        ? computeMacLocalFsId(classified.sanitizedDevice, fsType, rawMount)
        : makeOpaqueFsId(
            `net:${classified.poolLabel ?? classified.sanitizedDevice}:${rawMount}`,
          );
    const volumeId = makeOpaqueFsId(`vol:${expectedScope}:${fsId}:${rawMount}`);

    parsedEntries.push({
      rawMount,
      volume: {
        mount: safeMount,
        device: classified.sanitizedDevice,
        fsType,
        totalBytes,
        usedBytes,
        availBytes,
        usedPct: round1(Math.min(100, (usedBytes / totalBytes) * 100)),
        scope: expectedScope,
        fsId,
        volumeId,
        poolLabel: expectedScope === "network" ? classified.poolLabel : null,
      },
    });
  }

  if (expectedScope !== "local") {
    return {
      volumes: parsedEntries.map((e) => e.volume),
      rawMounts: parsedEntries.map((e) => e.rawMount),
      sawHeader,
      unparsedLines,
    };
  }

  // Keep `/System/Volumes/Data` primary over `/`, and deduplicate `/` ONLY when
  // it shares the exact APFS container `fsId` (NEVER equal-capacity heuristics).
  const dataEntry = parsedEntries.find(
    (e) => e.rawMount === "/System/Volumes/Data",
  );
  const rootEntry = parsedEntries.find((e) => e.rawMount === "/");
  const rootSharesDataContainer = Boolean(
    dataEntry &&
      rootEntry &&
      dataEntry.volume.fsId &&
      rootEntry.volume.fsId &&
      dataEntry.volume.fsId === rootEntry.volume.fsId,
  );

  const orderedEntries: Array<{ rawMount: string; volume: StorageVolume }> = [];
  if (dataEntry) orderedEntries.push(dataEntry);
  for (const entry of parsedEntries) {
    if (entry.rawMount === "/System/Volumes/Data") continue;
    if (entry.rawMount === "/" && rootSharesDataContainer) continue;
    orderedEntries.push(entry);
  }

  return {
    volumes: orderedEntries.map((e) => e.volume),
    rawMounts: orderedEntries.map((e) => e.rawMount),
    sawHeader,
    unparsedLines,
  };
}

function parseDockerStatus(raw: string): DockerStatus | null {
  const line = raw
    .split("\n")
    .map((l) => l.trim())
    .find((l) => l.length > 0);
  if (!line) return null;

  if (line === "missing") {
    return {
      installed: false,
      running: false,
      version: null,
      runningContainers: 0,
      totalContainers: 0,
    };
  }

  if (line === "stopped") {
    return {
      installed: true,
      running: false,
      version: null,
      runningContainers: 0,
      totalContainers: 0,
    };
  }

  if (line.startsWith("running|")) {
    const parts = line.split("|");
    const rawVersion = (parts[1] ?? "").trim();
    const version =
      rawVersion && rawVersion !== "<no value>" ? rawVersion : null;
    if (!version) {
      return {
        installed: true,
        running: false,
        version: null,
        runningContainers: 0,
        totalContainers: 0,
      };
    }
    const runningNum = Number((parts[2] ?? "").trim());
    const totalNum = Number((parts[3] ?? "").trim());
    const runningContainers =
      Number.isFinite(runningNum) && runningNum >= 0
        ? Math.floor(runningNum)
        : 0;
    const totalContainers =
      Number.isFinite(totalNum) && totalNum >= 0
        ? Math.max(runningContainers, Math.floor(totalNum))
        : runningContainers;
    return {
      installed: true,
      running: true,
      version,
      runningContainers,
      totalContainers,
    };
  }

  return null;
}

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

function finiteOrNull(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function finiteOrUndef(v: unknown): number | undefined {
  return typeof v === "number" && Number.isFinite(v) ? v : undefined;
}

function stringOrUndef(v: unknown): string | undefined {
  return typeof v === "string" ? v : undefined;
}

function boolOrUndef(v: unknown): boolean | undefined {
  return typeof v === "boolean" ? v : undefined;
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return Boolean(v) && typeof v === "object" && !Array.isArray(v);
}

/**
 * Strip CLI arguments, secrets, tokens, and directory paths down to a clean
 * executable basename for client-facing snapshots.
 */
function sanitizeExecutableName(raw: string | null | undefined): string {
  if (!raw || typeof raw !== "string") return "";
  const trimmed = raw.trim().replace(/^["']+|["']+$/g, "");
  if (!trimmed) return "";
  const firstToken = trimmed.split(/\s+/)[0]?.replace(/^["']+|["']+$/g, "") ?? "";
  if (!firstToken) return "";
  const base = firstToken.split("/").pop() || firstToken;
  return base.slice(0, 120);
}

function splitSections(stdout: string): Map<string, string> {
  const sections = new Map<string, string>();
  const lines = stdout.split("\n");
  let current: string | null = null;
  let buf: string[] = [];
  for (const line of lines) {
    const m = /^===([A-Z0-9_]+)===$/.exec(line.trim());
    if (m) {
      if (current !== null) sections.set(current, buf.join("\n"));
      current = m[1];
      buf = [];
    } else if (current !== null) {
      buf.push(line);
    }
  }
  if (current !== null) sections.set(current, buf.join("\n"));
  return sections;
}

function ipv4ToUint32(ip: string): number | null {
  const parts = ip.split(".");
  if (parts.length !== 4) return null;
  let acc = 0;
  for (const p of parts) {
    if (!/^\d{1,3}$/.test(p)) return null;
    const n = Number(p);
    if (!Number.isInteger(n) || n < 0 || n > 255) return null;
    acc = ((acc << 8) | n) >>> 0;
  }
  return acc;
}

function uint32ToIpv4(n: number): string {
  return `${(n >>> 24) & 255}.${(n >>> 16) & 255}.${(n >>> 8) & 255}.${n & 255}`;
}

function netmaskUint32ToPrefixLen(mask: number): number | null {
  const u = mask >>> 0;
  if (u === 0) return 0;
  let prefix = 0;
  let bit = 0x80000000;
  while (bit !== 0 && (u & bit) !== 0) {
    prefix += 1;
    bit >>>= 1;
  }
  const expected = prefix === 0 ? 0 : (0xffffffff << (32 - prefix)) >>> 0;
  return u === expected ? prefix : null;
}

function ipv4ToCidr(ip: string, prefixLen: number): string | null {
  if (!Number.isInteger(prefixLen) || prefixLen < 0 || prefixLen > 32) {
    return null;
  }
  const ipInt = ipv4ToUint32(ip);
  if (ipInt === null) return null;
  const maskInt =
    prefixLen === 0 ? 0 : (0xffffffff << (32 - prefixLen)) >>> 0;
  const netInt = (ipInt & maskInt) >>> 0;
  return `${uint32ToIpv4(netInt)}/${prefixLen}`;
}

/**
 * Parse a macOS `ifconfig` IPv4 `inet` line extracting the real IP, real prefix length /
 * CIDR subnet (from `/prefix`, `netmask 0x...`, or dotted-quad netmask), and any explicit
 * point-to-point peer address (`--> <peerIp>`). NEVER synthesizes a `/24` when netmask is absent.
 */
export function parseIfconfigIpv4Line(line: string): {
  ip: string;
  prefixLen: number | null;
  subnet: string | null;
  peerIp: string | null;
} | null {
  const inet =
    /^\s+inet\s+(\d+\.\d+\.\d+\.\d+)(?:\/(\d{1,2}))?(?:\s+-->\s+(\d+\.\d+\.\d+\.\d+))?/.exec(
      line,
    );
  if (!inet) return null;
  const ip = inet[1];
  if (ipv4ToUint32(ip) === null) return null;

  const rawPeer = inet[3] ?? null;
  const peerIp =
    rawPeer && ipv4ToUint32(rawPeer) !== null && rawPeer !== ip
      ? rawPeer
      : null;

  let prefixLen: number | null = null;
  if (inet[2] !== undefined) {
    const p = Number(inet[2]);
    if (Number.isInteger(p) && p >= 0 && p <= 32) {
      prefixLen = p;
    }
  } else {
    const hexMask = /\bnetmask\s+0x([0-9a-fA-F]{8})\b/.exec(line);
    if (hexMask) {
      const maskVal = Number.parseInt(hexMask[1], 16) >>> 0;
      prefixLen = netmaskUint32ToPrefixLen(maskVal);
    } else {
      const quadMask = /\bnetmask\s+(\d+\.\d+\.\d+\.\d+)\b/.exec(line);
      if (quadMask) {
        const maskVal = ipv4ToUint32(quadMask[1]);
        if (maskVal !== null) {
          prefixLen = netmaskUint32ToPrefixLen(maskVal);
        }
      }
    }
  }

  const subnet = prefixLen !== null ? ipv4ToCidr(ip, prefixLen) : null;
  return { ip, prefixLen, subnet, peerIp };
}

/**
 * Parse macOS `arp -an` output into active non-broadcast neighbor IPv4 addresses per interface.
 */
export function parseArpPeersByIface(raw: string): Map<string, string[]> {
  const byIface = new Map<string, Set<string>>();
  for (const line of raw.split("\n")) {
    const m =
      /\((\d+\.\d+\.\d+\.\d+)\)\s+at\s+([0-9a-fA-F:]+|\(incomplete\))\s+on\s+(\S+)/.exec(
        line,
      );
    if (!m) continue;
    const ip = m[1];
    const mac = m[2].toLowerCase();
    const iface = m[3];
    if (mac === "(incomplete)" || mac === "ff:ff:ff:ff:ff:ff") continue;
    const ipInt = ipv4ToUint32(ip);
    if (ipInt === null) continue;
    const firstOctet = (ipInt >>> 24) & 255;
    if (firstOctet === 0 || firstOctet === 127 || firstOctet >= 224) continue;
    if ((ipInt & 255) === 255) continue;
    let set = byIface.get(iface);
    if (!set) {
      set = new Set();
      byIface.set(iface, set);
    }
    set.add(ip);
  }
  const out = new Map<string, string[]>();
  for (const [iface, set] of byIface.entries()) {
    out.set(iface, Array.from(set));
  }
  return out;
}

function sanitizeRdmaDevice(
  raw: unknown,
): {
  name: string;
  transport?: string;
  port_state?: string;
  active_mtu?: number;
  link_layer?: string;
  interface?: string;
} | null {
  if (!isPlainObject(raw) || typeof raw.name !== "string" || !raw.name) {
    return null;
  }
  return {
    name: raw.name,
    transport: stringOrUndef(raw.transport),
    port_state: stringOrUndef(raw.port_state),
    active_mtu: finiteOrUndef(raw.active_mtu),
    link_layer: stringOrUndef(raw.link_layer),
    interface: stringOrUndef(raw.interface),
  };
}

/**
 * Strictly validate and sanitize an untrusted mactop JSON payload before caching
 * or consuming it so malformed optional fields can never throw or poison core telemetry.
 */
export function sanitizeMactopSample(val: unknown): MactopSample | null {
  if (!isPlainObject(val)) return null;

  const out: MactopSample = {};
  let validFields = 0;

  if (isPlainObject(val.soc_metrics)) {
    const src = val.soc_metrics;
    const soc: NonNullable<MactopSample["soc_metrics"]> = {};
    const numericKeys = [
      "cpu_power",
      "gpu_power",
      "ane_power",
      "dram_power",
      "system_power",
      "chip_power",
      "total_power",
      "gpu_freq_mhz",
      "gpu_active",
      "e_cluster_active",
      "p_cluster_active",
      "s_cluster_active",
      "e_cluster_freq_mhz",
      "p_cluster_freq_mhz",
      "s_cluster_freq_mhz",
      "e_cluster_max_freq_mhz",
      "p_cluster_max_freq_mhz",
      "s_cluster_max_freq_mhz",
      "soc_temp",
      "cpu_temp",
      "gpu_temp",
      "dram_read_bw_gbs",
      "dram_write_bw_gbs",
      "dram_bw_combined_gbs",
      "ane_read_bw_gbs",
      "ane_write_bw_gbs",
      "ane_bw_combined_gbs",
      "ane_active",
      "ane_cluster_count",
    ] as const;
    let socCount = 0;
    for (const k of numericKeys) {
      const n = finiteOrUndef(src[k]);
      if (n !== undefined) {
        soc[k] = n;
        socCount += 1;
      }
    }
    if (Array.isArray(src.ane_cluster_active)) {
      const arr = src.ane_cluster_active
        .map(finiteOrUndef)
        .filter((n): n is number => n !== undefined);
      if (arr.length > 0) {
        soc.ane_cluster_active = arr;
        socCount += 1;
      }
    }
    if (socCount > 0) {
      out.soc_metrics = soc;
      validFields += 1;
    }
  }

  if (isPlainObject(val.memory)) {
    const src = val.memory;
    const mem: NonNullable<MactopSample["memory"]> = {
      total: finiteOrUndef(src.total),
      used: finiteOrUndef(src.used),
      available: finiteOrUndef(src.available),
      swap_total: finiteOrUndef(src.swap_total),
      swap_used: finiteOrUndef(src.swap_used),
      compressed: finiteOrUndef(src.compressed),
      pressure_level: finiteOrUndef(src.pressure_level),
      pressure_state: stringOrUndef(src.pressure_state),
    };
    if (Object.values(mem).some((v) => v !== undefined)) {
      out.memory = mem;
      validFields += 1;
    }
  }

  if (isPlainObject(val.net_disk)) {
    const src = val.net_disk;
    const nd: NonNullable<MactopSample["net_disk"]> = {
      in_bytes_per_sec: finiteOrUndef(src.in_bytes_per_sec),
      out_bytes_per_sec: finiteOrUndef(src.out_bytes_per_sec),
      read_ops_per_sec: finiteOrUndef(src.read_ops_per_sec),
      write_ops_per_sec: finiteOrUndef(src.write_ops_per_sec),
      read_kbytes_per_sec: finiteOrUndef(src.read_kbytes_per_sec),
      write_kbytes_per_sec: finiteOrUndef(src.write_kbytes_per_sec),
    };
    if (Object.values(nd).some((v) => v !== undefined)) {
      out.net_disk = nd;
      validFields += 1;
    }
  }

  const cpuUsage = finiteOrUndef(val.cpu_usage);
  if (cpuUsage !== undefined) {
    out.cpu_usage = cpuUsage;
    validFields += 1;
  }

  const gpuUsage = finiteOrUndef(val.gpu_usage);
  if (gpuUsage !== undefined) {
    out.gpu_usage = gpuUsage;
    validFields += 1;
  }

  if (isPlainObject(val.gpu_metrics)) {
    const gm: NonNullable<MactopSample["gpu_metrics"]> = {
      freq_mhz: finiteOrUndef(val.gpu_metrics.freq_mhz),
      active_percent: finiteOrUndef(val.gpu_metrics.active_percent),
    };
    if (gm.freq_mhz !== undefined || gm.active_percent !== undefined) {
      out.gpu_metrics = gm;
      validFields += 1;
    }
  }

  const tflops = finiteOrUndef(val.tflops_fp16);
  if (tflops !== undefined) {
    out.tflops_fp16 = tflops;
    validFields += 1;
  }

  if (isPlainObject(val.system_info)) {
    const src = val.system_info;
    const si: NonNullable<MactopSample["system_info"]> = {
      name: stringOrUndef(src.name),
      core_count: finiteOrUndef(src.core_count),
      e_core_count: finiteOrUndef(src.e_core_count),
      p_core_count: finiteOrUndef(src.p_core_count),
      s_core_count: finiteOrUndef(src.s_core_count),
      gpu_core_count: finiteOrUndef(src.gpu_core_count),
    };
    if (Object.values(si).some((v) => v !== undefined)) {
      out.system_info = si;
      validFields += 1;
    }
  }

  if (typeof val.thermal_state === "string" && val.thermal_state.trim()) {
    out.thermal_state = val.thermal_state.trim();
    validFields += 1;
  }

  if (Array.isArray(val.fans)) {
    const fans: NonNullable<MactopSample["fans"]> = [];
    for (let i = 0; i < val.fans.length; i++) {
      const f = val.fans[i];
      if (typeof f === "number" && Number.isFinite(f) && f >= 0) {
        fans.push({ id: i, name: `Fan ${i + 1}`, rpm: f });
      } else if (isPlainObject(f)) {
        const rpm = finiteOrUndef(f.rpm);
        if (f.rpm !== undefined && rpm === undefined) continue;
        fans.push({
          id: finiteOrUndef(f.id),
          name: stringOrUndef(f.name),
          rpm,
          min_rpm: finiteOrUndef(f.min_rpm),
          max_rpm: finiteOrUndef(f.max_rpm),
        });
      }
    }
    if (fans.length > 0 || val.fans.length === 0) {
      out.fans = fans;
      if (fans.length > 0) validFields += 1;
    }
  }

  if (Array.isArray(val.temperatures)) {
    const temps: NonNullable<MactopSample["temperatures"]> = [];
    for (const t of val.temperatures) {
      if (!isPlainObject(t)) continue;
      const group = stringOrUndef(t.group);
      const avg = finiteOrUndef(t.avg_celsius);
      if (!group || avg === undefined) continue;
      temps.push({
        group,
        avg_celsius: avg,
        max_celsius: finiteOrUndef(t.max_celsius),
      });
    }
    if (temps.length > 0 || val.temperatures.length === 0) {
      out.temperatures = temps;
      if (temps.length > 0) validFields += 1;
    }
  }

  if (Array.isArray(val.processes)) {
    const procs: NonNullable<MactopSample["processes"]> = [];
    for (const p of val.processes) {
      if (!isPlainObject(p)) continue;
      const pid = finiteOrUndef(p.pid);
      const command = stringOrUndef(p.command);
      if (pid === undefined || !command) continue;
      procs.push({
        pid,
        command,
        cpu_percent: finiteOrUndef(p.cpu_percent),
        gpu_ms_per_sec: finiteOrUndef(p.gpu_ms_per_sec),
        memory_percent: finiteOrUndef(p.memory_percent),
        rss_kb: finiteOrUndef(p.rss_kb),
      });
    }
    if (procs.length > 0) {
      out.processes = procs;
      validFields += 1;
    }
  }

  if (Array.isArray(val.ports)) {
    const ports: NonNullable<MactopSample["ports"]> = [];
    for (const p of val.ports) {
      if (!isPlainObject(p)) continue;
      const port = finiteOrUndef(p.port);
      const protocol = stringOrUndef(p.protocol);
      const bind = stringOrUndef(p.bind);
      if (port === undefined || !protocol || !bind) continue;
      ports.push({
        port,
        protocol,
        bind,
        pid: finiteOrUndef(p.pid) ?? 0,
        command: stringOrUndef(p.command) ?? "",
      });
    }
    if (ports.length > 0) {
      out.ports = ports;
      validFields += 1;
    }
  }

  if (isPlainObject(val.network_links)) {
    const nl: NonNullable<MactopSample["network_links"]> = {};
    if (Array.isArray(val.network_links.ethernet)) {
      nl.ethernet = [];
      for (const e of val.network_links.ethernet) {
        if (!isPlainObject(e) || typeof e.name !== "string") continue;
        nl.ethernet.push({
          name: e.name,
          link_up: Boolean(e.link_up),
          speed_mbps: finiteOrUndef(e.speed_mbps) ?? 0,
        });
      }
    }
    if (isPlainObject(val.network_links.wifi)) {
      nl.wifi = {
        interface: stringOrUndef(val.network_links.wifi.interface),
        tx_rate_mbps: finiteOrUndef(val.network_links.wifi.tx_rate_mbps),
        connected: boolOrUndef(val.network_links.wifi.connected),
      };
    }
    if (nl.ethernet !== undefined || nl.wifi !== undefined) {
      out.network_links = nl;
      validFields += 1;
    }
  }

  if (Array.isArray(val.volumes)) {
    const vols: NonNullable<MactopSample["volumes"]> = [];
    for (const v of val.volumes) {
      if (!isPlainObject(v)) continue;
      const name = stringOrUndef(v.name);
      const totalGb = finiteOrUndef(v.total_gb);
      const usedGb = finiteOrUndef(v.used_gb);
      const usedPct = finiteOrUndef(v.used_percent);
      if (!name || totalGb === undefined || usedGb === undefined || usedPct === undefined) {
        continue;
      }
      vols.push({
        name,
        total_gb: totalGb,
        used_gb: usedGb,
        used_percent: usedPct,
      });
    }
    if (vols.length > 0) {
      out.volumes = vols;
      validFields += 1;
    }
  }

  if (isPlainObject(val.thunderbolt_info) && Array.isArray(val.thunderbolt_info.buses)) {
    const buses: NonNullable<NonNullable<MactopSample["thunderbolt_info"]>["buses"]> = [];
    for (const b of val.thunderbolt_info.buses) {
      if (!isPlainObject(b)) continue;
      const name = stringOrUndef(b.name);
      const status = stringOrUndef(b.status) ?? "";
      if (!name) continue;
      const netStats = isPlainObject(b.network_stats)
        ? {
            interface_name: stringOrUndef(b.network_stats.interface_name),
            bytes_in_per_sec: finiteOrUndef(b.network_stats.bytes_in_per_sec),
            bytes_out_per_sec: finiteOrUndef(b.network_stats.bytes_out_per_sec),
          }
        : undefined;
      const rdmaDev = sanitizeRdmaDevice(b.rdma_device) ?? undefined;
      buses.push({
        name,
        status,
        speed: stringOrUndef(b.speed),
        network_stats: netStats,
        rdma_device: rdmaDev,
      });
    }
    if (buses.length > 0) {
      out.thunderbolt_info = { buses };
      validFields += 1;
    }
  }

  if (isPlainObject(val.rdma_status)) {
    const devices = Array.isArray(val.rdma_status.devices)
      ? val.rdma_status.devices
          .map(sanitizeRdmaDevice)
          .filter((d): d is NonNullable<typeof d> => d !== null)
      : undefined;
    if (devices && devices.length > 0) {
      out.rdma_status = {
        available: boolOrUndef(val.rdma_status.available),
        status: stringOrUndef(val.rdma_status.status),
        devices,
      };
      validFields += 1;
    }
  }

  if (isPlainObject(val.battery)) {
    const bat: NonNullable<MactopSample["battery"]> = {
      present: boolOrUndef(val.battery.present),
      percent: finiteOrUndef(val.battery.percent),
      is_charging: boolOrUndef(val.battery.is_charging),
    };
    if (Object.values(bat).some((v) => v !== undefined)) {
      out.battery = bat;
      validFields += 1;
    }
  }

  if (isPlainObject(val.power_supply)) {
    const ps: NonNullable<MactopSample["power_supply"]> = {
      on_ac_power: boolOrUndef(val.power_supply.on_ac_power),
      adapter_connected: boolOrUndef(val.power_supply.adapter_connected),
      adapter_watts: finiteOrUndef(val.power_supply.adapter_watts),
      source: stringOrUndef(val.power_supply.source),
      adapter_description: stringOrUndef(val.power_supply.adapter_description),
    };
    if (Object.values(ps).some((v) => v !== undefined)) {
      out.power_supply = ps;
      validFields += 1;
    }
  }

  return validFields > 0 ? out : null;
}

function unwrapMactopParsed(parsed: unknown): MactopSample | null {
  if (Array.isArray(parsed)) {
    for (let i = parsed.length - 1; i >= 0; i--) {
      const sample = sanitizeMactopSample(parsed[i]);
      if (sample) return sample;
    }
    return null;
  }
  return sanitizeMactopSample(parsed);
}

/**
 * Cleanly extract and validate a MactopSample JSON object/array even if mactop
 * emits stray warnings, stderr bleed, ANSI codes, or trailing lines before/after JSON.
 */
export function extractMactopSample(raw: string): MactopSample | null {
  const cleaned = raw.replace(/\x1b\[[0-9;]*[a-zA-Z]/g, "").trim();
  if (!cleaned) return null;

  // Fast path: whole stdout is clean JSON
  try {
    const parsed = JSON.parse(cleaned);
    const sample = unwrapMactopParsed(parsed);
    if (sample) return sample;
  } catch {
    // Fall through to balanced JSON block scanning
  }

  // Scan balanced {...} or [...] blocks, ignoring brackets inside strings
  let best: MactopSample | null = null;
  const len = cleaned.length;
  let i = 0;

  while (i < len) {
    const ch = cleaned[i];
    if (ch !== "{" && ch !== "[") {
      i += 1;
      continue;
    }

    const openCh = ch;
    const closeCh = openCh === "{" ? "}" : "]";
    let depth = 0;
    let inString = false;
    let escaped = false;
    let endIdx = -1;

    for (let j = i; j < len; j++) {
      const c = cleaned[j];
      if (inString) {
        if (escaped) {
          escaped = false;
        } else if (c === "\\") {
          escaped = true;
        } else if (c === '"') {
          inString = false;
        }
        continue;
      }

      if (c === '"') {
        inString = true;
      } else if (c === openCh) {
        depth += 1;
      } else if (c === closeCh) {
        depth -= 1;
        if (depth === 0) {
          endIdx = j;
          break;
        }
      }
    }

    if (endIdx !== -1) {
      const candidate = cleaned.slice(i, endIdx + 1);
      try {
        const parsed = JSON.parse(candidate);
        const sample = unwrapMactopParsed(parsed);
        if (sample) {
          best = sample;
        }
      } catch {
        // Not valid JSON (e.g. "[WARN]" prefix) — keep scanning
      }
      i = endIdx + 1;
    } else {
      i += 1;
    }
  }

  return best;
}

function isLikelyJsonStart(line: string, openIdx: number): boolean {
  const openCh = line[openIdx];
  let nextIdx = openIdx + 1;
  while (nextIdx < line.length && /\s/.test(line[nextIdx])) {
    nextIdx += 1;
  }
  if (nextIdx >= line.length) {
    // Pretty-printed opening `{` or `[` at end of line
    return true;
  }
  const nextCh = line[nextIdx];
  if (openCh === "{") {
    return nextCh === '"' || nextCh === "}";
  }
  // `unwrapMactopParsed` only accepts JSON objects or arrays of JSON objects,
  // so `[` followed by digits/words (e.g. `[2027-01-02 ...`) is never a valid frame.
  return nextCh === "{";
}

/**
 * Bounded incremental NDJSON / JSON-frame parser for persistent
 * `mactop --headless --count 0` stdout streams.
 *
 * Handles:
 * - arbitrary UTF-8 chunk boundaries (`StringDecoder`)
 * - multiple NDJSON lines per chunk and `\r\n` endings
 * - single-line `{...}` and legacy array-wrapped `[{...}]` samples
 * - pretty-printed multi-line JSON objects/arrays from older `mactop` builds
 * - stray warnings, ANSI escapes, malformed lines, and oversized payloads
 *   (strictly bounded at `maxBufferBytes` with clean recovery on the next line)
 */
export class MactopStreamParser {
  private readonly maxBufferBytes: number;
  private decoder = new StringDecoder("utf8");
  private lineBuf = "";
  private lineBytes = 0;
  private discardUntilNewline = false;

  private frameBuf = "";
  private frameBytes = 0;
  private frameOpenCh: "{" | "[" | null = null;
  private frameDepth = 0;
  private frameInString = false;
  private frameEscaped = false;

  constructor(maxBufferBytes = MACTOP_STREAM_MAX_BUFFER_BYTES) {
    this.maxBufferBytes = Math.max(1024, Math.floor(maxBufferBytes));
  }

  push(chunk: string | Buffer): MactopSample[] {
    const text =
      typeof chunk === "string" ? chunk : this.decoder.write(chunk);
    if (!text) return [];
    const out: MactopSample[] = [];
    this.consumeText(text, out);
    return out;
  }

  flush(): MactopSample[] {
    const out: MactopSample[] = [];
    const tail = this.decoder.end();
    if (tail) {
      this.consumeText(tail, out);
    }
    if (!this.discardUntilNewline && this.lineBuf.length > 0) {
      const rem = this.lineBuf;
      this.lineBuf = "";
      this.lineBytes = 0;
      this.processLine(rem, out);
    }
    this.reset();
    return out;
  }

  reset(): void {
    this.decoder = new StringDecoder("utf8");
    this.lineBuf = "";
    this.lineBytes = 0;
    this.discardUntilNewline = false;
    this.resetFrame();
  }

  private resetFrame(): void {
    this.frameBuf = "";
    this.frameBytes = 0;
    this.frameOpenCh = null;
    this.frameDepth = 0;
    this.frameInString = false;
    this.frameEscaped = false;
  }

  private consumeText(text: string, out: MactopSample[]): void {
    let start = 0;
    while (start < text.length) {
      const nl = text.indexOf("\n", start);
      if (nl === -1) {
        const segment = text.slice(start);
        if (!this.discardUntilNewline && segment.length > 0) {
          const segBytes = Buffer.byteLength(segment, "utf8");
          if (this.lineBytes + segBytes > this.maxBufferBytes) {
            this.lineBuf = "";
            this.lineBytes = 0;
            this.discardUntilNewline = true;
            this.resetFrame();
          } else {
            this.lineBuf += segment;
            this.lineBytes += segBytes;
          }
        }
        return;
      }

      const segment = text.slice(start, nl);
      start = nl + 1;

      if (this.discardUntilNewline) {
        this.discardUntilNewline = false;
        this.lineBuf = "";
        this.lineBytes = 0;
        continue;
      }

      const segBytes = Buffer.byteLength(segment, "utf8");
      if (this.lineBytes + segBytes > this.maxBufferBytes) {
        this.lineBuf = "";
        this.lineBytes = 0;
        this.resetFrame();
        continue;
      }

      const fullLine = this.lineBuf + segment;
      this.lineBuf = "";
      this.lineBytes = 0;
      this.processLine(fullLine, out);
    }
  }

  private tryParseFrame(raw: string, out: MactopSample[]): boolean {
    try {
      const parsed = JSON.parse(raw);
      const sample = unwrapMactopParsed(parsed);
      if (sample) {
        out.push(sample);
        return true;
      }
    } catch {
      // Malformed JSON — never log raw payloads or parse errors
    }
    return false;
  }

  private processLine(rawLine: string, out: MactopSample[]): void {
    const noAnsi = rawLine.replace(/\x1b\[[0-9;]*[a-zA-Z]/g, "").replace(/\r$/, "");
    const line = noAnsi.trim();
    if (!line) return;

    // If inside an active multi-line JSON frame, feed into it first
    if (this.frameOpenCh !== null) {
      // Fast recovery if an earlier frame was truncated (including mid-string or
      // inside a `[` block) and a complete standalone NDJSON sample arrives.
      if (
        (line.startsWith("{") && line.endsWith("}")) ||
        (line.startsWith("[") && line.endsWith("]"))
      ) {
        if (this.tryParseFrame(line, out)) {
          this.resetFrame();
          return;
        }
      }

      // Pretty-printed multi-line recovery: if a truncated frame is open and a
      // new `{` or `[` begins where JSON grammar forbids it (or at column 0 of
      // an open object), resynchronize immediately on the new top-level frame.
      if (
        (line.startsWith("{") || line.startsWith("[")) &&
        isLikelyJsonStart(line, 0)
      ) {
        const trimmedFrame = this.frameBuf.trimEnd();
        const prevCh =
          trimmedFrame.length > 0 ? trimmedFrame[trimmedFrame.length - 1] : "";
        const invalidGrammarContinuation =
          prevCh !== ":" && prevCh !== "[" && prevCh !== ",";
        const col0NewTopLevel =
          this.frameOpenCh === "{" &&
          (noAnsi.startsWith("{") || noAnsi.startsWith("["));
        if (invalidGrammarContinuation || col0NewTopLevel) {
          this.resetFrame();
          this.scanFreshLine(line, out);
          return;
        }
      }

      const addedBytes = Buffer.byteLength(line, "utf8") + 1;
      if (this.frameBytes + addedBytes > this.maxBufferBytes) {
        this.resetFrame();
        // Fall through so if this line itself is a valid sample we still parse it
      } else {
        const closeCh = this.frameOpenCh === "{" ? "}" : "]";
        let endIdx = -1;
        for (let j = 0; j < line.length; j++) {
          const c = line[j];
          if (this.frameInString) {
            if (this.frameEscaped) {
              this.frameEscaped = false;
            } else if (c === "\\") {
              this.frameEscaped = true;
            } else if (c === '"') {
              this.frameInString = false;
            }
            continue;
          }
          if (c === '"') {
            this.frameInString = true;
          } else if (c === this.frameOpenCh) {
            this.frameDepth += 1;
          } else if (c === closeCh) {
            this.frameDepth -= 1;
            if (this.frameDepth === 0) {
              endIdx = j;
              break;
            }
          }
        }

        if (endIdx !== -1) {
          const completed = `${this.frameBuf}\n${line.slice(0, endIdx + 1)}`;
          this.resetFrame();
          this.tryParseFrame(completed, out);
          const rest = line.slice(endIdx + 1).trim();
          if (rest) {
            this.scanFreshLine(rest, out);
          }
          return;
        }

        if (this.frameInString) {
          // Valid JSON strings cannot contain raw unescaped newlines; reset
          // immediately so a mid-string truncation never wedges subsequent frames.
          this.resetFrame();
          return;
        }

        this.frameBuf = `${this.frameBuf}\n${line}`;
        this.frameBytes += addedBytes;
        return;
      }
    }

    this.scanFreshLine(line, out);
  }

  private scanFreshLine(line: string, out: MactopSample[]): void {
    // Fast path: compact single-line NDJSON object or single-element array
    if (
      (line.startsWith("{") && line.endsWith("}")) ||
      (line.startsWith("[") && line.endsWith("]"))
    ) {
      if (this.tryParseFrame(line, out)) {
        return;
      }
    }

    let i = 0;
    const len = line.length;
    while (i < len) {
      const ch = line[i];
      if (ch !== "{" && ch !== "[") {
        i += 1;
        continue;
      }
      if (!isLikelyJsonStart(line, i)) {
        i += 1;
        continue;
      }

      const openCh: "{" | "[" = ch;
      const closeCh = openCh === "{" ? "}" : "]";
      let depth = 0;
      let inString = false;
      let escaped = false;
      let endIdx = -1;

      for (let j = i; j < len; j++) {
        const c = line[j];
        if (inString) {
          if (escaped) {
            escaped = false;
          } else if (c === "\\") {
            escaped = true;
          } else if (c === '"') {
            inString = false;
          }
          continue;
        }
        if (c === '"') {
          inString = true;
        } else if (c === openCh) {
          depth += 1;
        } else if (c === closeCh) {
          depth -= 1;
          if (depth === 0) {
            endIdx = j;
            break;
          }
        }
      }

      if (endIdx !== -1) {
        this.tryParseFrame(line.slice(i, endIdx + 1), out);
        i = endIdx + 1;
      } else {
        // Valid JSON strings cannot contain raw unescaped newlines; do not enter
        // a multi-line frame on a mid-string truncated line.
        if (inString) {
          return;
        }
        const partial = line.slice(i);
        const partialBytes = Buffer.byteLength(partial, "utf8");
        if (partialBytes <= this.maxBufferBytes) {
          this.frameOpenCh = openCh;
          this.frameDepth = depth;
          this.frameInString = false;
          this.frameEscaped = false;
          this.frameBuf = partial;
          this.frameBytes = partialBytes;
        }
        return;
      }
    }
  }
}

export interface VmStatFallback {
  totalBytes: number | null;
  usedBytes: number | null;
  availableBytes: number | null;
  wiredBytes: number | null;
  compressedBytes: number | null;
  swapTotalBytes: number | null;
  swapUsedBytes: number | null;
  pressureLevel: MemoryPressureLevel;
}

export function parseSwapUsage(raw: string): {
  swapTotalBytes: number | null;
  swapUsedBytes: number | null;
} {
  const parseUnit = (val: string, unit: string): number | null => {
    const n = Number(val);
    if (!Number.isFinite(n)) return null;
    switch (unit.toUpperCase()) {
      case "G":
        return Math.round(n * 1024 ** 3);
      case "M":
        return Math.round(n * 1024 ** 2);
      case "K":
        return Math.round(n * 1024);
      default:
        return Math.round(n);
    }
  };
  const totalM = /total\s*=\s*([0-9.]+)\s*([KMG]?)/i.exec(raw);
  const usedM = /used\s*=\s*([0-9.]+)\s*([KMG]?)/i.exec(raw);
  return {
    swapTotalBytes: totalM ? parseUnit(totalM[1], totalM[2]) : null,
    swapUsedBytes: usedM ? parseUnit(usedM[1], usedM[2]) : null,
  };
}

export function parseMemoryPressureLevel(raw: string): MemoryPressureLevel {
  const val = Number(raw.trim());
  if (val === 1) return "normal";
  if (val === 2) return "warning";
  if (val >= 4) return "critical";
  return "unknown";
}

export function parseVmStatFallback(
  vmStatRaw: string,
  swapRaw: string,
  pressureRaw: string,
  memSizeRaw: string,
): VmStatFallback {
  const pageSizeMatch = /page size of (\d+) bytes/i.exec(vmStatRaw);
  const pageSize = pageSizeMatch ? Number(pageSizeMatch[1]) : 16384;

  const getPages = (label: string): number | null => {
    const re = new RegExp(`^${label}:\\s+(\\d+)\\.?$`, "im");
    const m = re.exec(vmStatRaw);
    if (!m) return null;
    const n = Number(m[1]);
    return Number.isFinite(n) ? n : null;
  };

  const memSizeNum = Number(memSizeRaw.trim());
  const totalBytes =
    Number.isFinite(memSizeNum) && memSizeNum > 0 ? memSizeNum : null;

  const freePages = getPages("Pages free");
  const activePages = getPages("Pages active");
  const inactivePages = getPages("Pages inactive");
  const speculativePages = getPages("Pages speculative") ?? 0;
  const wiredPages = getPages("Pages wired down");
  const compressorPages = getPages("Pages occupied by compressor");

  const wiredBytes =
    wiredPages !== null ? wiredPages * pageSize : null;
  const compressedBytes =
    compressorPages !== null ? compressorPages * pageSize : null;

  let availableBytes: number | null = null;
  let usedBytes: number | null = null;

  if (totalBytes !== null && freePages !== null && inactivePages !== null) {
    const rawAvail = (freePages + inactivePages + speculativePages) * pageSize;
    availableBytes = Math.max(0, Math.min(totalBytes, rawAvail));
    usedBytes = Math.max(0, totalBytes - availableBytes);
  } else if (
    activePages !== null &&
    wiredPages !== null &&
    compressorPages !== null
  ) {
    usedBytes = (activePages + wiredPages + compressorPages) * pageSize;
    if (totalBytes !== null) {
      usedBytes = Math.min(totalBytes, usedBytes);
      availableBytes = Math.max(0, totalBytes - usedBytes);
    }
  }

  const { swapTotalBytes, swapUsedBytes } = parseSwapUsage(swapRaw);
  const pressureLevel = parseMemoryPressureLevel(pressureRaw);

  return {
    totalBytes,
    usedBytes,
    availableBytes,
    wiredBytes,
    compressedBytes,
    swapTotalBytes,
    swapUsedBytes,
    pressureLevel,
  };
}

function parsePsCpuPct(raw: string, cpuCores: number | null): number | null {
  let sum = 0;
  let count = 0;
  for (const line of raw.split("\n")) {
    const t = line.trim();
    if (!t) continue;
    const n = Number(t);
    if (Number.isFinite(n) && n >= 0) {
      sum += n;
      count += 1;
    }
  }
  if (count === 0) return null;
  const cores = cpuCores && cpuCores > 0 ? cpuCores : 1;
  return round1(Math.max(0, Math.min(100, sum / cores)));
}

/**
 * Parse macOS `top -l 2 -n 0 -s 0` CPU usage line, e.g.:
 *   "CPU usage: 1.81% user, 9.9% sys, 89.9% idle"
 */
export function parseTopCpuPct(raw: string): number | null {
  const lines = raw
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => l.includes("CPU usage:"));
  const line = lines[lines.length - 1];
  if (!line) return null;
  const idleMatch = /([0-9]+(?:\.[0-9]+)?)%\s+idle/i.exec(line);
  if (idleMatch) {
    const idle = Number(idleMatch[1]);
    if (Number.isFinite(idle)) {
      return round1(Math.max(0, Math.min(100, 100 - idle)));
    }
  }
  const userMatch = /([0-9]+(?:\.[0-9]+)?)%\s+user/i.exec(line);
  const sysMatch = /([0-9]+(?:\.[0-9]+)?)%\s+sys/i.exec(line);
  if (userMatch || sysMatch) {
    const user = userMatch ? Number(userMatch[1]) : 0;
    const sys = sysMatch ? Number(sysMatch[1]) : 0;
    if (Number.isFinite(user) && Number.isFinite(sys)) {
      return round1(Math.max(0, Math.min(100, user + sys)));
    }
  }
  return null;
}

/**
 * Parse Apple Silicon `sysctl hw.perflevel*.name` / `hw.perflevel*.physicalcpu`
 * into `{ e, p, s }` core counts (handles M1-M4 E+P, M5 P+S, M6 S+P+E).
 */
export function parsePerfLevels(raw: string): CpuClusterMap | null {
  const levels = new Map<number, { name?: string; cores?: number }>();
  for (const line of raw.split("\n")) {
    const m = /^hw\.perflevel(\d+)\.(name|physicalcpu)\s*[:=]\s*(.+)$/.exec(
      line.trim(),
    );
    if (!m) continue;
    const idx = Number(m[1]);
    const field = m[2];
    const val = m[3].trim();
    const entry = levels.get(idx) ?? {};
    if (field === "name") {
      entry.name = val;
    } else if (field === "physicalcpu") {
      const n = Number(val);
      if (Number.isFinite(n) && n > 0) entry.cores = Math.round(n);
    }
    levels.set(idx, entry);
  }
  let e: number | null = null;
  let p: number | null = null;
  let s: number | null = null;
  let hasAny = false;
  for (const entry of levels.values()) {
    if (!entry.name || !entry.cores || entry.cores <= 0) continue;
    const lower = entry.name.toLowerCase();
    if (lower.includes("super")) {
      s = (s ?? 0) + entry.cores;
      hasAny = true;
    } else if (lower.includes("perf")) {
      p = (p ?? 0) + entry.cores;
      hasAny = true;
    } else if (lower.includes("eff")) {
      e = (e ?? 0) + entry.cores;
      hasAny = true;
    }
  }
  return hasAny ? { e, p, s } : null;
}

function mapTempCategory(group: string): ThermalSensorCategory {
  const g = group.toLowerCase();
  if (g.includes("gpu")) return "gpu";
  if (g.includes("cpu") || g.includes("soc") || g.includes("memory")) return "soc";
  if (g.includes("ssd") || g.includes("nvme") || g.includes("nand")) return "nvme";
  if (g.includes("thunderbolt") || g.includes("nic")) return "nic";
  if (g.includes("wireless") || g.includes("wifi")) return "wifi";
  if (g.includes("battery")) return "battery";
  return "other";
}

function mapPressure(raw: string | undefined): MemoryPressureLevel {
  if (!raw) return "unknown";
  const s = raw.toLowerCase();
  if (s.includes("crit")) return "critical";
  if (s.includes("warn")) return "warning";
  if (s.includes("norm")) return "normal";
  return "unknown";
}

function isTargetChanged(a: NodeConfig, b: NodeConfig): boolean {
  return (
    a.platform !== b.platform ||
    a.host !== b.host ||
    a.connection !== b.connection ||
    Boolean(a.isLocal) !== Boolean(b.isLocal) ||
    (a.sshUser ?? "") !== (b.sshUser ?? "") ||
    (a.sshPort ?? null) !== (b.sshPort ?? null)
  );
}

interface ActiveMactopStream {
  handle: MactopStreamHandle;
  parser: MactopStreamParser;
  startedAt: number;
  lastActivityTs: number;
  validSamples: number;
  stabilized: boolean;
}

export class MacCollector implements NodeCollector {
  private config: NodeConfig;
  private configGen = 0;
  private targetGen = 0;
  private engineProbe: EngineProbe;
  private customExec?: MacExecFn;
  private customMactopStream?: MactopStreamFactory;
  private backoff = new HostBackoff();
  private slowCache: SlowCache = emptySlowCache();
  private slowLastAttemptAt = 0;
  private slowLastSuccessAt = 0;
  private consecutiveSlowFailures = 0;
  private lastGoodMactop: { sample: MactopSample; ts: number } | null = null;
  private lastGoodPorts: ListeningPort[] = [];
  private lastGoodPortsTs = 0;
  private consecutiveMactopFailures = 0;
  private consecutivePollFailures = 0;
  private hasEverSucceeded = false;
  private sampleSeq = 0;
  private lastSnapshot: NodeSnapshot;
  private disposed = false;

  // Persistent streaming mactop state (at most 1 active stream per collector)
  private mactopStream: ActiveMactopStream | null = null;
  private mactopStreamFailures = 0;
  private mactopNextStartTs = 0;
  private mactopMissingUntilTs = 0;
  private lastStreamSpawnAt = 0;

  // Single-flight background refresh guards and cancellation controllers
  private storageCache: MacStorageCache = emptyMacStorageCache();
  private slowInFlight = false;
  private slowAbort: AbortController | null = null;
  private localStorageInFlight = false;
  private localStorageAbort: AbortController | null = null;
  private netStorageInFlight = false;
  private netStorageAbort: AbortController | null = null;
  private coreAbort: AbortController | null = null;

  constructor(
    config: NodeConfig,
    engineProbe: EngineProbe,
    customExec?: MacExecFn,
    customMactopStream?: MactopStreamFactory,
  ) {
    this.config = structuredClone(config);
    this.engineProbe = engineProbe;
    this.customExec = customExec;
    this.customMactopStream = customMactopStream;
    this.lastSnapshot = this.makeInitialSnapshot(this.config);
  }

  get nodeId(): string {
    return this.config.id;
  }

  private isLocalConfig(cfg: NodeConfig): boolean {
    return Boolean(cfg.isLocal || cfg.connection === "local");
  }

  private stopMactopStream(): void {
    const active = this.mactopStream;
    if (!active) return;
    // Clear active reference BEFORE stopping so any synchronous onExit is ignored
    this.mactopStream = null;
    try {
      active.handle.stop();
    } catch {
      // Ignore stream teardown errors
    }
  }

  private abortAllInFlight(): void {
    if (this.coreAbort) {
      this.coreAbort.abort();
      this.coreAbort = null;
    }
    this.stopMactopStream();
    if (this.slowAbort) {
      this.slowAbort.abort();
      this.slowAbort = null;
    }
    this.slowInFlight = false;
    if (this.localStorageAbort) {
      this.localStorageAbort.abort();
      this.localStorageAbort = null;
    }
    this.localStorageInFlight = false;
    if (this.netStorageAbort) {
      this.netStorageAbort.abort();
      this.netStorageAbort = null;
    }
    this.netStorageInFlight = false;
  }

  updateConfig(config: NodeConfig): void {
    const nextCfg = structuredClone(config);
    const { scanModelCaches: _ps, modelDirs: _pm, ...prevHw } = this.config;
    const { scanModelCaches: _ns, modelDirs: _nm, ...nextHw } = nextCfg;
    if (JSON.stringify(prevHw) === JSON.stringify(nextHw)) {
      this.config = nextCfg;
      return;
    }
    const targetChanged = isTargetChanged(this.config, nextCfg);
    this.config = nextCfg;
    this.configGen += 1;

    if (targetChanged) {
      this.targetGen += 1;
      this.abortAllInFlight();
      this.backoff = new HostBackoff();
      this.slowCache = emptySlowCache();
      this.slowLastAttemptAt = 0;
      this.slowLastSuccessAt = 0;
      this.consecutiveSlowFailures = 0;
      this.storageCache = emptyMacStorageCache();
      this.lastGoodMactop = null;
      this.lastGoodPorts = [];
      this.lastGoodPortsTs = 0;
      this.consecutiveMactopFailures = 0;
      this.mactopStreamFailures = 0;
      this.mactopNextStartTs = 0;
      this.mactopMissingUntilTs = 0;
      this.lastStreamSpawnAt = 0;
      this.consecutivePollFailures = 0;
      this.hasEverSucceeded = false;
      this.lastSnapshot = this.makeInitialSnapshot(nextCfg);
    } else {
      // Metadata-only update (name/tags/sleepTolerant/llmPorts/etc.): keep
      // the persistent mactop stream and storage jobs alive with zero extra spawns.
      this.lastSnapshot = {
        ...this.lastSnapshot,
        name: nextCfg.name,
        host: nextCfg.host,
        platform: nextCfg.platform,
      };
    }
  }

  getLastSnapshot(): NodeSnapshot {
    return this.lastSnapshot;
  }

  dispose(): void {
    this.disposed = true;
    this.configGen += 1;
    this.targetGen += 1;
    this.abortAllInFlight();
    this.slowCache = emptySlowCache();
    this.slowLastAttemptAt = 0;
    this.slowLastSuccessAt = 0;
    this.consecutiveSlowFailures = 0;
    this.storageCache = emptyMacStorageCache();
  }

  private execScript(
    cfg: NodeConfig,
    script: string,
    timeoutMs: number,
    kind: MacExecKind,
    signal?: AbortSignal,
  ): Promise<SshExecResult> {
    if (this.customExec) {
      return this.customExec(script, timeoutMs, kind, signal);
    }
    if (this.isLocalConfig(cfg)) {
      const label =
        kind === "slow"
          ? "Local slow poll"
          : kind === "storage-local"
            ? "Local storage poll"
            : kind === "storage-network"
              ? "Local network storage poll"
              : "Local poll";
      return localExec(script, timeoutMs, label, { signal });
    }
    return sshExec(cfg, wrapForRemoteSh(script), timeoutMs, {
      signal,
      channel: kind === "core" ? "default" : "optional",
    });
  }

  private createMactopStream(
    cfg: NodeConfig,
    callbacks: MactopStreamCallbacks,
  ): MactopStreamHandle | null {
    if (this.customMactopStream) {
      return this.customMactopStream(cfg, callbacks, {
        intervalMs: MACTOP_STREAM_INTERVAL_MS,
      });
    }
    // Never spawn real OS mactop/ssh when tests inject customExec without customMactopStream
    if (this.customExec) {
      return null;
    }
    return spawnMactopStream(cfg, callbacks, {
      intervalMs: MACTOP_STREAM_INTERVAL_MS,
    });
  }

  private makeInitialSnapshot(cfg: NodeConfig): NodeSnapshot {
    return {
      id: cfg.id,
      name: cfg.name,
      platform: "apple-silicon",
      host: cfg.host,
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
      metricsSource: "fallback",
      collectorSource: "unknown",
      metricsAgeMs: null,
      pollLatencyMs: null,
      error: "Initializing...",
      uptimeSec: null,
      staticInfo: {
        hostname: cfg.name,
        os: "macOS",
        kernel: null,
        arch: "arm64",
        chipLabel: "Apple Silicon",
        cpuModel: null,
        cpuCores: null,
        gpuModel: null,
        gpuCoreCount: null,
        tflopsFp16: null,
        driverVersion: null,
        cudaVersion: null,
        lanIp: cfg.lanIp ?? null,
        tailscaleIp: cfg.tailscaleIp ?? null,
        ringIp: null,
        totalMemoryBytes: null,
      },
      gpu: null,
      memory: null,
      cpu: null,
      ane: null,
      thermals: null,
      storage: [],
      storageObservation: {
        localObservedAt: null,
        localSeq: 0,
        localStatus: "unavailable",
        networkObservedAt: null,
        networkSeq: 0,
        networkStatus: "none",
      },
      diskIo: [],
      network: [],
      rdma: [],
      engines: [],
      containers: [],
      dockerStatus: null,
      listeningPorts: [],
      alerts: [],
      unavailable: [],
      recentHistory: [],
      thermalState: null,
      battery: null,
    };
  }

  private applyMactopSamples(
    active: ActiveMactopStream,
    samples: MactopSample[],
    now: number,
  ): void {
    if (samples.length === 0) return;
    const latest = samples[samples.length - 1];
    active.lastActivityTs = now;
    active.validSamples += samples.length;
    this.lastGoodMactop = { sample: latest, ts: now };
    this.consecutiveMactopFailures = 0;
    this.mactopMissingUntilTs = 0;

    if (
      !active.stabilized &&
      active.validSamples >= MACTOP_STREAM_STABLE_SAMPLES &&
      now - active.startedAt >= MACTOP_STREAM_STABLE_MS
    ) {
      active.stabilized = true;
      this.mactopStreamFailures = 0;
    }
  }

  private recordMactopStreamFailure(now: number, exitCode: number | null): void {
    if (exitCode === 127) {
      // Binary absent on host: immediately report macOS native fallback and
      // back off for 5 minutes so we never spam SSH or tight-loop.
      this.consecutiveMactopFailures = Math.max(
        this.consecutiveMactopFailures,
        MACTOP_PERSISTENT_FAIL_THRESHOLD,
      );
      this.mactopStreamFailures = Math.max(this.mactopStreamFailures + 1, 1);
      this.mactopMissingUntilTs = now + MACTOP_MISSING_BACKOFF_MS;
      this.mactopNextStartTs = Math.max(
        this.mactopNextStartTs,
        this.mactopMissingUntilTs,
      );
      return;
    }

    this.mactopStreamFailures += 1;
    this.consecutiveMactopFailures += 1;
    const delayMs = Math.min(
      MACTOP_STREAM_MAX_BACKOFF_MS,
      MACTOP_STREAM_MIN_RESPAWN_MS * Math.pow(2, this.mactopStreamFailures - 1),
    );
    this.mactopNextStartTs = now + delayMs;
  }

  /**
   * Ensure at most one persistent `mactop --headless --count 0` stream is
   * running for this target, enforcing stall detection, absent-binary backoff,
   * and anti-tight-loop exponential respawn backoff.
   */
  private ensureMactopStream(
    cfg: NodeConfig,
    tGen: number,
    now: number,
  ): void {
    if (this.disposed || this.targetGen !== tGen) return;

    if (this.mactopStream !== null) {
      if (now - this.mactopStream.lastActivityTs >= MACTOP_STREAM_STALL_MS) {
        this.stopMactopStream();
        this.recordMactopStreamFailure(now, null);
      }
      return;
    }

    if (
      now < this.mactopMissingUntilTs ||
      now < this.mactopNextStartTs ||
      (this.lastStreamSpawnAt > 0 &&
        now - this.lastStreamSpawnAt < MACTOP_STREAM_MIN_RESPAWN_MS)
    ) {
      return;
    }

    this.lastStreamSpawnAt = now;
    const active: ActiveMactopStream = {
      handle: { stop: () => {} },
      parser: new MactopStreamParser(),
      startedAt: now,
      lastActivityTs: now,
      validSamples: 0,
      stabilized: false,
    };
    this.mactopStream = active;

    const callbacks: MactopStreamCallbacks = {
      onStdout: (chunk: Buffer) => {
        if (
          this.disposed ||
          this.targetGen !== tGen ||
          this.mactopStream !== active
        ) {
          return;
        }
        const samples = active.parser.push(chunk);
        if (samples.length > 0) {
          this.applyMactopSamples(active, samples, Date.now());
        }
      },
      onExit: (info: MactopStreamExitInfo) => {
        if (
          this.disposed ||
          this.targetGen !== tGen ||
          this.mactopStream !== active
        ) {
          return;
        }
        const exitNow = Date.now();
        const flushed = active.parser.flush();
        if (flushed.length > 0) {
          this.applyMactopSamples(active, flushed, exitNow);
        }
        this.mactopStream = null;
        this.recordMactopStreamFailure(exitNow, info.code);
      },
    };

    let handle: MactopStreamHandle | null = null;
    try {
      handle = this.createMactopStream(cfg, callbacks);
    } catch {
      if (this.mactopStream === active) {
        this.mactopStream = null;
      }
      this.recordMactopStreamFailure(now, null);
      return;
    }
    if (!handle) {
      if (this.mactopStream === active) {
        this.mactopStream = null;
      }
      return;
    }

    if (this.mactopStream === active) {
      active.handle = handle;
    } else {
      // Stream already exited or was stopped synchronously during startup
      try {
        handle.stop();
      } catch {
        // Ignore
      }
    }
  }

  /**
   * Independent single-flight background refresh for slow discovery (static info,
   * ifconfig, lsof, df, docker) so it never blocks core telemetry or overlaps.
   */
  private triggerSlowRefresh(cfg: NodeConfig, gen: number): void {
    if (this.disposed || this.configGen !== gen || this.slowInFlight) return;

    this.slowInFlight = true;
    this.slowLastAttemptAt = Date.now();
    const ctrl = new AbortController();
    this.slowAbort = ctrl;

    void this.execScript(
      cfg,
      SLOW_POLL_SCRIPT,
      SLOW_POLL_TIMEOUT_MS,
      "slow",
      ctrl.signal,
    )
      .then((res) => {
        if (this.disposed || this.slowAbort !== ctrl) return;
        const okNow = Date.now();
        this.parseSlowPoll(res.stdout, okNow);
        this.slowLastSuccessAt = okNow;
        this.consecutiveSlowFailures = 0;
      })
      .catch((err) => {
        if (this.disposed || this.slowAbort !== ctrl || isAbortError(err)) {
          return;
        }
        // Optional slow discovery failure never fails core telemetry,
        // but track consecutive failures so stale readiness expires after 60s (P2-7).
        this.consecutiveSlowFailures += 1;
      })
      .finally(() => {
        if (this.slowAbort === ctrl) {
          this.slowAbort = null;
          this.slowInFlight = false;
        }
      });
  }

  private buildStorageObservation(): StorageObservationMeta {
    // When local `df` has zero accepted local volumes (e.g. falling back to display-only
    // `mactop.volumes`), report `localStatus: "unavailable"` honestly (never `"ok"`).
    const localStatus =
      this.storageCache.localVolumes.length === 0
        ? "unavailable"
        : this.storageCache.localStatus;
    return {
      localObservedAt: this.storageCache.localObservedAt,
      localSeq: this.storageCache.localSeq,
      localStatus,
      networkObservedAt: this.storageCache.networkObservedAt,
      networkSeq: this.storageCache.networkSeq,
      networkStatus: this.storageCache.networkStatus,
    };
  }

  private parseLocalStoragePoll(stdout: string, now: number): void {
    const sections = splitSections(stdout);
    const mountText = sections.get("MOUNT") ?? "";
    const dfLocalText = sections.get("DF_LOCAL") ?? "";
    const dfRcRaw = (sections.get("DF_LOCAL_RC") ?? "").trim();
    const dfRc = dfRcRaw ? Number(dfRcRaw) : 0;

    const mountParsed = parseMacMountOutput(mountText);
    if (mountParsed.parsedLines > 0) {
      const nextAuthorized = new Map<string, string>();
      for (const m of mountParsed.networkMounts) {
        nextAuthorized.set(m.mount, m.identity);
      }
      const prevAuthorized = this.storageCache.authorizedNetworkMounts;
      const membershipChanged = !mapsEqual(nextAuthorized, prevAuthorized);
      this.storageCache.hasDetectedNetworkMounts = nextAuthorized.size > 0;
      this.storageCache.detectedNetworkMountCount = nextAuthorized.size;

      if (membershipChanged) {
        this.storageCache.netInventoryGen += 1;
        this.storageCache.authorizedNetworkMounts = nextAuthorized;
        if (this.netStorageAbort) {
          this.netStorageAbort.abort();
          this.netStorageAbort = null;
        }
        this.netStorageInFlight = false;
        // Immediately prune any cached network volume that was unmounted OR replaced at the same path
        for (const rawMount of Array.from(
          this.storageCache.networkVolumesByRawMount.keys(),
        )) {
          if (
            !nextAuthorized.has(rawMount) ||
            nextAuthorized.get(rawMount) !== prevAuthorized.get(rawMount)
          ) {
            this.storageCache.networkVolumesByRawMount.delete(rawMount);
          }
        }
        this.storageCache.networkVolumes = Array.from(
          this.storageCache.networkVolumesByRawMount.values(),
        );
        if (nextAuthorized.size === 0) {
          this.storageCache.networkVolumesByRawMount.clear();
          this.storageCache.networkVolumes = [];
          this.storageCache.networkObservedAt = now;
          this.storageCache.networkStatus = "none";
          this.storageCache.consecutiveNetFailures = 0;
          this.storageCache.netNextAttemptAt = 0;
        } else {
          if (this.storageCache.networkVolumes.length === 0) {
            this.storageCache.networkStatus = "unavailable";
          } else if (
            this.storageCache.networkStatus === "ok" &&
            this.storageCache.networkVolumes.length < nextAuthorized.size
          ) {
            this.storageCache.networkStatus = "partial";
          }
          this.storageCache.consecutiveNetFailures = 0;
          this.storageCache.netNextAttemptAt = 0;
        }
      } else if (nextAuthorized.size === 0) {
        this.storageCache.networkVolumesByRawMount.clear();
        this.storageCache.networkVolumes = [];
        this.storageCache.networkObservedAt = now;
        this.storageCache.networkStatus = "none";
        this.storageCache.consecutiveNetFailures = 0;
        this.storageCache.netNextAttemptAt = 0;
      }
    }

    const parsed = parseMacDfOutput(
      dfLocalText,
      "local",
      mountParsed.metaByMount,
    );
    if (parsed.volumes.length > 0) {
      const isPartial =
        (Number.isFinite(dfRc) && dfRc !== 0) || parsed.unparsedLines > 0;
      this.storageCache.localVolumes = parsed.volumes;
      this.storageCache.localObservedAt = now;
      this.storageCache.localLastSuccessAt = now;
      this.storageCache.localSeq += 1;
      this.storageCache.localStatus = isPartial ? "partial" : "ok";
      this.storageCache.consecutiveLocalFailures = 0;
    } else {
      // Zero accepted local volumes (e.g. df error or filtered-only output):
      // report unavailable so mactop.volumes fallback is never marked `ok`.
      this.storageCache.consecutiveLocalFailures += 1;
      this.storageCache.localStatus = "unavailable";
    }
  }

  private parseNetStoragePoll(
    stdout: string,
    now: number,
    expectedInvGen: number,
  ): void {
    if (this.storageCache.netInventoryGen !== expectedInvGen) return;

    const sections = splitSections(stdout);
    const dfNetText = sections.get("DF_NET") ?? "";
    const dfRcRaw = (sections.get("DF_NET_RC") ?? "").trim();
    const dfRc = dfRcRaw ? Number(dfRcRaw) : 0;

    const parsed = parseMacDfOutput(dfNetText, "network");
    const authorized = this.storageCache.authorizedNetworkMounts;
    const filteredMap = new Map<string, StorageVolume>();
    for (let i = 0; i < parsed.volumes.length; i += 1) {
      const rawMount = parsed.rawMounts[i];
      if (authorized.size > 0 && !authorized.has(rawMount)) continue;
      filteredMap.set(rawMount, parsed.volumes[i]);
    }
    const filteredVolumes = Array.from(filteredMap.values());

    if (filteredVolumes.length > 0) {
      const isPartial =
        (Number.isFinite(dfRc) && dfRc !== 0) ||
        parsed.unparsedLines > 0 ||
        (authorized.size > 0 && filteredMap.size < authorized.size);
      this.storageCache.networkVolumesByRawMount = filteredMap;
      this.storageCache.networkVolumes = filteredVolumes;
      this.storageCache.networkObservedAt = now;
      this.storageCache.netLastSuccessAt = now;
      this.storageCache.networkSeq += 1;
      if (isPartial) {
        this.storageCache.networkStatus = "partial";
        this.advanceNetStorageBackoff(now);
      } else {
        this.storageCache.networkStatus = "ok";
        this.storageCache.consecutiveNetFailures = 0;
        this.storageCache.netNextAttemptAt = now + NET_STORAGE_POLL_INTERVAL_MS;
      }
    } else if (!this.storageCache.hasDetectedNetworkMounts) {
      this.storageCache.networkVolumesByRawMount.clear();
      this.storageCache.networkVolumes = [];
      this.storageCache.networkObservedAt = now;
      this.storageCache.networkStatus = "none";
      this.storageCache.consecutiveNetFailures = 0;
      this.storageCache.netNextAttemptAt = now + NET_STORAGE_POLL_INTERVAL_MS;
    } else {
      this.recordNetStorageFailure(now);
    }
  }

  private advanceNetStorageBackoff(now: number): void {
    this.storageCache.consecutiveNetFailures += 1;
    const backoffMs = Math.min(
      NET_STORAGE_MAX_BACKOFF_MS,
      NET_STORAGE_POLL_INTERVAL_MS *
        Math.pow(2, this.storageCache.consecutiveNetFailures - 1),
    );
    this.storageCache.netNextAttemptAt = now + backoffMs;
  }

  private recordNetStorageFailure(now: number): void {
    this.storageCache.networkStatus = "unavailable";
    this.advanceNetStorageBackoff(now);
  }

  /**
   * Isolated single-flight background local storage refresh (15s cadence, 60s expiry).
   * Strictly local (`df -l`) + `mount` metadata so hung SMB/NFS shares never stall Docker or local disks.
   */
  private triggerLocalStorageRefresh(cfg: NodeConfig, gen: number): void {
    if (
      this.disposed ||
      this.configGen !== gen ||
      this.localStorageInFlight
    ) {
      return;
    }

    this.localStorageInFlight = true;
    this.storageCache.localLastAttemptAt = Date.now();
    const ctrl = new AbortController();
    this.localStorageAbort = ctrl;

    void this.execScript(
      cfg,
      MAC_LOCAL_STORAGE_SCRIPT,
      LOCAL_STORAGE_TIMEOUT_MS,
      "storage-local",
      ctrl.signal,
    )
      .then((res) => {
        if (this.disposed || this.localStorageAbort !== ctrl) return;
        const okNow = Date.now();
        this.parseLocalStoragePoll(res.stdout, okNow);
        if (
          this.storageCache.hasDetectedNetworkMounts &&
          !this.backoff.isUnreachable() &&
          okNow >= this.storageCache.netNextAttemptAt
        ) {
          this.triggerNetStorageRefresh(this.config, this.configGen);
        }
      })
      .catch((err) => {
        if (
          this.disposed ||
          this.localStorageAbort !== ctrl ||
          isAbortError(err)
        ) {
          return;
        }
        this.storageCache.consecutiveLocalFailures += 1;
        this.storageCache.localStatus = "unavailable";
      })
      .finally(() => {
        if (this.localStorageAbort === ctrl) {
          this.localStorageAbort = null;
          this.localStorageInFlight = false;
        }
      });
  }

  /**
   * Isolated optional network storage refresh (60s cadence + exponential backoff).
   * Launched ONLY when `mount` reports mounted `smbfs`/`nfs`/`afpfs`/`webdav` mounts.
   */
  private triggerNetStorageRefresh(cfg: NodeConfig, gen: number): void {
    if (
      this.disposed ||
      this.configGen !== gen ||
      this.netStorageInFlight ||
      !this.storageCache.hasDetectedNetworkMounts
    ) {
      return;
    }

    const attemptNow = Date.now();
    if (attemptNow < this.storageCache.netNextAttemptAt) return;

    this.netStorageInFlight = true;
    this.storageCache.netLastAttemptAt = attemptNow;
    const invGen = this.storageCache.netInventoryGen;
    const ctrl = new AbortController();
    this.netStorageAbort = ctrl;

    void this.execScript(
      cfg,
      MAC_NETWORK_STORAGE_SCRIPT,
      NET_STORAGE_TIMEOUT_MS,
      "storage-network",
      ctrl.signal,
    )
      .then((res) => {
        if (
          this.disposed ||
          this.netStorageAbort !== ctrl ||
          this.storageCache.netInventoryGen !== invGen
        ) {
          return;
        }
        this.parseNetStoragePoll(res.stdout, Date.now(), invGen);
      })
      .catch((err) => {
        if (
          this.disposed ||
          this.netStorageAbort !== ctrl ||
          this.storageCache.netInventoryGen !== invGen ||
          isAbortError(err)
        ) {
          return;
        }
        this.recordNetStorageFailure(Date.now());
      })
      .finally(() => {
        if (this.netStorageAbort === ctrl) {
          this.netStorageAbort = null;
          this.netStorageInFlight = false;
        }
      });
  }

  async poll(): Promise<NodeSnapshot> {
    if (this.disposed) return this.lastSnapshot;

    // Snapshot immutable config + generation at poll start (H11)
    const cfg: NodeConfig = { ...this.config };
    const gen = this.configGen;
    const tGen = this.targetGen;
    const pollStartMs = Date.now();

    if (!this.backoff.canAttempt(pollStartMs)) {
      return this.lastSnapshot;
    }

    // Launch decoupled background refreshes (single-flight, never blocking core)
    const needSlow =
      this.slowLastAttemptAt === 0 ||
      pollStartMs - this.slowLastAttemptAt >= SLOW_POLL_INTERVAL_MS;
    const needLocalStorage =
      this.storageCache.localLastAttemptAt === 0 ||
      pollStartMs - this.storageCache.localLastAttemptAt >=
        LOCAL_STORAGE_POLL_INTERVAL_MS;
    const needNetStorage =
      this.storageCache.hasDetectedNetworkMounts &&
      pollStartMs >= this.storageCache.netNextAttemptAt;

    const triggerBackground = (atMs: number) => {
      this.ensureMactopStream(cfg, tGen, atMs);
      if (needSlow) {
        this.triggerSlowRefresh(cfg, gen);
      }
      if (needLocalStorage) {
        this.triggerLocalStorageRefresh(cfg, gen);
      }
      if (needNetStorage) {
        this.triggerNetStorageRefresh(cfg, gen);
      }
    };
    // After an attempt that never connected, try only the core poll until it gets through
    const unreachable = this.backoff.isUnreachable();
    if (!unreachable) triggerBackground(pollStartMs);

    const coreCtrl = new AbortController();
    this.coreAbort = coreCtrl;

    try {
      const coreRes = await this.execScript(
        cfg,
        FAST_CORE_SCRIPT,
        CORE_POLL_TIMEOUT_MS,
        "core",
        coreCtrl.signal,
      );

      if (this.coreAbort === coreCtrl) {
        this.coreAbort = null;
      }

      // Discard stale poll results if disposed or config changed mid-flight (H11)
      if (this.disposed || this.configGen !== gen) {
        return this.lastSnapshot;
      }

      if (unreachable) triggerBackground(Date.now());

      const sections = splitSections(coreRes.stdout);
      const unavailable: UnavailableMetric[] = [
        {
          metric: "gpu.vramTotalBytes",
          reason: "Apple Silicon unified memory architecture",
        },
        {
          metric: "gpu.processes[].gpuMemMiB",
          reason:
            "macOS does not expose per-process Metal VRAM (see RSS & total GPU In-Use)",
        },
      ];

      // Expire stale slow-discovery state (Docker readiness, containers, listening ports,
      // slow-collected storage mounts, and auto-detected network IPs/subnets/peers)
      // after 60s without a successful slow poll so stale slow data never drives placement (P1-11).
      const preProbeNow = Date.now();
      const slowExpired =
        this.slowLastSuccessAt > 0 &&
        preProbeNow - this.slowLastSuccessAt > SLOW_DISCOVERY_MAX_AGE_MS;
      if (slowExpired) {
        this.slowCache.dockerStatus = null;
        this.slowCache.containers = [];
        this.slowCache.rawContainers = [];
        this.slowCache.lsofPorts = [];
        this.slowCache.ipByIface = new Map();
        this.slowCache.subnetByIface = new Map();
        this.slowCache.peerIpsByIface = new Map();
        this.slowCache.mtuByIface = new Map();
      }

      const lanIp = slowExpired
        ? (cfg.lanIp ?? null)
        : (cfg.lanIp ?? this.findLanIp() ?? this.lastSnapshot.staticInfo.lanIp);
      const tailscaleIp = slowExpired
        ? (cfg.tailscaleIp ?? null)
        : (cfg.tailscaleIp ??
          this.findTailscaleIp() ??
          this.lastSnapshot.staticInfo.tailscaleIp);

      const preProbeMactopSnap = this.lastGoodMactop;
      const preProbeMactop =
        preProbeMactopSnap !== null &&
        this.consecutiveMactopFailures < MACTOP_PERSISTENT_FAIL_THRESHOLD &&
        Math.max(0, preProbeNow - preProbeMactopSnap.ts) <= MACTOP_STALE_MAX_AGE_MS
          ? preProbeMactopSnap.sample
          : null;
      const preProbeListeningPorts = this.safeOptional(
        () =>
          this.mergeListeningPorts(
            preProbeMactop,
            this.slowCache.lsofPorts,
            preProbeNow,
          ),
        [],
      );

      // Probe inference engines using internal raw containers for port/cmd detection
      const directHost = this.isLocalConfig(cfg)
        ? "127.0.0.1"
        : (lanIp ?? tailscaleIp ?? null);
      const reachableHost = lanIp ?? tailscaleIp ?? cfg.host;
      let engines: EngineSnapshot[] = [];
      try {
        engines = await this.engineProbe.probeNodeEngines(
          cfg,
          directHost,
          preProbeListeningPorts,
          this.slowCache.rawContainers,
          reachableHost,
        );
      } catch {
        // Optional engine discovery error must not fail core Mac telemetry
        engines = [];
      }

      // Final generation/disposal check before committing (H11)
      if (this.disposed || this.configGen !== gen) {
        return this.lastSnapshot;
      }

      // Capture ONE immutable `{ sample, ts }` snapshot and publication timestamp
      // AFTER awaiting engine discovery so hardware metrics, staleness cutoffs,
      // and `metricsAgeMs` are guaranteed to belong to the exact same sample.
      const publishedAt = Date.now();
      const mactopSnap = this.lastGoodMactop;
      let effectiveMactop: MactopSample | null = null;
      let usingStaleMactop = false;
      let finalMactopAgeMs: number | null = null;

      if (mactopSnap !== null) {
        const mactopAgeMs = Math.max(0, publishedAt - mactopSnap.ts);
        const withinMaxAge = mactopAgeMs <= MACTOP_STALE_MAX_AGE_MS;
        const persistentlyFailed =
          this.consecutiveMactopFailures >= MACTOP_PERSISTENT_FAIL_THRESHOLD;

        if (!persistentlyFailed && withinMaxAge) {
          effectiveMactop = mactopSnap.sample;
          finalMactopAgeMs = mactopAgeMs;
          usingStaleMactop =
            this.consecutiveMactopFailures > 0 ||
            mactopAgeMs > MACTOP_LIVE_PREFER_AGE_MS;
        } else {
          effectiveMactop = null;
          finalMactopAgeMs = null;
          if (persistentlyFailed) {
            unavailable.push({
              metric: "mactop",
              reason:
                "mactop telemetry temporarily unavailable; using macOS sysctl/vm_stat/ioreg fallback",
            });
          }
        }
      } else if (
        this.consecutiveMactopFailures >= MACTOP_PERSISTENT_FAIL_THRESHOLD
      ) {
        unavailable.push({
          metric: "mactop",
          reason:
            "mactop telemetry temporarily unavailable; using macOS sysctl/vm_stat/ioreg fallback",
        });
      }

      const ioaccel = this.parseIoAccel(sections.get("IOACCEL") ?? "");
      const vmStat = parseVmStatFallback(
        sections.get("VMSTAT") ?? "",
        sections.get("SWAP") ?? "",
        sections.get("PRESSURE") ?? "",
        sections.get("MEMSIZE") ?? "",
      );
      const loadAvg = this.parseLoadAvg(sections.get("LOAD") ?? "");
      const uptimeSec = this.parseBoottime(sections.get("BOOTTIME") ?? "");
      const psTopProcs = this.parsePsTop(sections.get("PS") ?? "");

      // Static info
      const sysInfo = effectiveMactop?.system_info;
      const chipFullName =
        sysInfo?.name ??
        this.slowCache.staticInfo.cpuModel ??
        this.lastSnapshot.staticInfo.cpuModel;
      const chipLabel = chipFullName
        ? chipFullName.replace(/^Apple\s+/i, "")
        : "Apple Silicon";
      const gpuCoreCount =
        finiteOrNull(sysInfo?.gpu_core_count) ??
        this.slowCache.staticInfo.gpuCoreCount ??
        this.lastSnapshot.staticInfo.gpuCoreCount ??
        null;
      const gpuModel = chipFullName
        ? gpuCoreCount
          ? `${chipFullName} (${gpuCoreCount}-core GPU)`
          : chipFullName
        : this.lastSnapshot.staticInfo.gpuModel;

      const staticInfo: NodeStaticInfo = {
        hostname: this.slowCache.staticInfo.hostname ?? cfg.name,
        os: this.slowCache.staticInfo.os ?? this.lastSnapshot.staticInfo.os,
        kernel:
          this.slowCache.staticInfo.kernel ?? this.lastSnapshot.staticInfo.kernel,
        arch: this.slowCache.staticInfo.arch ?? "arm64",
        chipLabel,
        cpuModel: chipFullName ?? null,
        cpuCores:
          finiteOrNull(sysInfo?.core_count) ??
          this.slowCache.staticInfo.cpuCores ??
          this.lastSnapshot.staticInfo.cpuCores ??
          null,
        gpuModel,
        gpuCoreCount,
        tflopsFp16:
          finiteOrNull(effectiveMactop?.tflops_fp16) ??
          this.lastSnapshot.staticInfo.tflopsFp16 ??
          null,
        driverVersion: "Metal",
        cudaVersion: null,
        lanIp,
        tailscaleIp,
        ringIp: null,
        totalMemoryBytes:
          finiteOrNull(effectiveMactop?.memory?.total) ??
          vmStat.totalBytes ??
          this.slowCache.staticInfo.totalMemoryBytes ??
          this.lastSnapshot.staticInfo.totalMemoryBytes ??
          null,
      };

      const psCpuPct = parsePsCpuPct(
        sections.get("PCPU") ?? "",
        staticInfo.cpuCores,
      );
      const topCpuPct = parseTopCpuPct(sections.get("TOPCPU") ?? "");
      const fallbackCpuPct = topCpuPct ?? psCpuPct;

      // Core metrics (prefer live ioreg/vm_stat/top/ps when mactop is stale — M1)
      const gpu = this.buildGpuMetrics(
        effectiveMactop,
        ioaccel,
        gpuModel,
        psTopProcs,
        usingStaleMactop,
      );

      const memory = this.buildMemoryMetrics(
        effectiveMactop,
        vmStat,
        ioaccel,
        staticInfo.totalMemoryBytes,
        usingStaleMactop,
      );

      const cpu = this.buildCpuMetrics(
        effectiveMactop,
        loadAvg,
        staticInfo,
        fallbackCpuPct,
        usingStaleMactop,
      );

      const ane = this.buildAneMetrics(effectiveMactop);
      if (ane.source === "unavailable") {
        unavailable.push({
          metric: "ane",
          reason:
            "Apple Neural Engine power/utilization requires mactop (IOReport) or sudo powermetrics; not exposed via unprivileged ioreg",
        });
      }

      // Isolate optional subsystems so a malformed optional metric never poisons core telemetry (H6)
      const thermals = this.safeOptional(
        () => this.buildThermalMetrics(effectiveMactop),
        null,
      );
      // Expire stale isolated storage caches independently of slow discovery
      if (
        this.storageCache.localLastSuccessAt > 0 &&
        publishedAt - this.storageCache.localLastSuccessAt >
          LOCAL_STORAGE_MAX_AGE_MS
      ) {
        this.storageCache.localVolumes = [];
        this.storageCache.localStatus = "unavailable";
      }
      if (
        this.storageCache.netLastSuccessAt > 0 &&
        publishedAt - this.storageCache.netLastSuccessAt >
          NET_STORAGE_MAX_AGE_MS
      ) {
        this.storageCache.networkVolumesByRawMount.clear();
        this.storageCache.networkVolumes = [];
        this.storageCache.networkStatus = this.storageCache
          .hasDetectedNetworkMounts
          ? "unavailable"
          : "none";
      }

      const storage = this.safeOptional(
        () => this.buildStorage(effectiveMactop),
        [
          ...this.storageCache.localVolumes,
          ...this.storageCache.networkVolumes,
        ],
      );
      const storageObservation = this.buildStorageObservation();
      const diskIo = this.safeOptional(
        () => this.buildDiskIo(effectiveMactop),
        [],
      );
      const rdma = this.safeOptional(
        () => this.buildRdmaPorts(effectiveMactop),
        [],
      );
      const network = this.safeOptional(
        () => this.buildNetworkInterfaces(cfg, effectiveMactop, rdma),
        [],
      );
      const listeningPorts = this.safeOptional(
        () =>
          this.mergeListeningPorts(
            effectiveMactop,
            this.slowCache.lsofPorts,
            publishedAt,
          ),
        [],
      );
      const battery = this.safeOptional(
        () => this.buildBattery(effectiveMactop),
        null,
      );
      const thermalState =
        typeof effectiveMactop?.thermal_state === "string"
          ? effectiveMactop.thermal_state
          : null;

      const pollLatencyMs = Math.max(1, publishedAt - pollStartMs);
      const nextSeq = this.sampleSeq + 1;

      const snapshot: NodeSnapshot = {
        id: cfg.id,
        name: cfg.name,
        platform: "apple-silicon",
        host: cfg.host,
        status: "online",
        role: "standalone",
        peerNodeId: null,
        clusterGroup: null,
        tpSize: null,
        lastSeenTs: publishedAt,
        sampleSeq: nextSeq,
        observedAt: publishedAt,
        stale: false,
        initializing: false,
        metricsSource: effectiveMactop ? "mactop" : "fallback",
        collectorSource: effectiveMactop ? "mactop" : "macos-fallback",
        metricsAgeMs: finalMactopAgeMs,
        pollLatencyMs,
        error: null,
        uptimeSec,
        staticInfo,
        gpu,
        memory,
        cpu,
        ane,
        thermals,
        storage,
        storageObservation,
        diskIo,
        network,
        rdma,
        engines,
        // Sanitized containers only — raw CLI args never leave the server (M10)
        containers: this.slowCache.containers,
        dockerStatus: this.slowCache.dockerStatus,
        listeningPorts,
        alerts: [],
        unavailable,
        recentHistory: this.lastSnapshot.recentHistory,
        thermalState,
        battery,
      };

      // Validate snapshot before committing success state (H2)
      if (!snapshot.id || !snapshot.host || !Number.isFinite(snapshot.lastSeenTs)) {
        throw new Error("Invalid Mac snapshot assembled");
      }

      // Commit success ONLY after complete snapshot construction & validation (H2)
      this.sampleSeq = nextSeq;
      this.backoff.recordSuccess();
      this.consecutivePollFailures = 0;
      this.hasEverSucceeded = true;
      this.lastSnapshot = snapshot;
      return snapshot;
    } catch (err) {
      if (this.coreAbort === coreCtrl) {
        this.coreAbort = null;
      }

      if (this.disposed || this.configGen !== gen || isAbortError(err)) {
        return this.lastSnapshot;
      }

      this.consecutivePollFailures += 1;
      const failedAt = Date.now(); // Backoff starts at failure completion, not poll start (M2)
      const message = err instanceof Error ? err.message : String(err);

      // Grace window for transient single/double SSH or local glitches on an online node:
      // Retain last good snapshot briefly (without incrementing sampleSeq) so Overview does not flap.
      if (
        this.hasEverSucceeded &&
        this.consecutivePollFailures < MAC_OFFLINE_FAIL_THRESHOLD
      ) {
        if (this.consecutivePollFailures >= 2) {
          this.backoff.recordFailure(failedAt);
        }
        this.lastSnapshot = {
          ...this.lastSnapshot,
          stale: true,
        };
        return this.lastSnapshot;
      }

      // Stop persistent mactop stream on offline transition without poisoning
      // crash/missing-binary backoff so recovery can resume cleanly.
      this.stopMactopStream();

      this.backoff.recordFailure(
        failedAt,
        isHostUnreachable(message) ? pollStartMs : undefined,
      );
      this.lastSnapshot = {
        ...this.lastSnapshot,
        status: "offline",
        initializing: false,
        stale: true,
        error: message,
        pollLatencyMs: null,
        engines: this.lastSnapshot.engines.map((eng) => ({
          ...eng,
          status: "offline",
          httpReachable: false,
          directHttpReachable: false,
          activeRequests: null,
          decodeTps: null,
          prefillTps: null,
          activeModels: [],
          currentlyActiveModels: [],
        })),
      };
      return this.lastSnapshot;
    }
  }

  private safeOptional<T>(fn: () => T, fallback: T): T {
    try {
      return fn();
    } catch {
      return fallback;
    }
  }

  private parseIoAccel(raw: string): {
    inUseSystemMemBytes: number | null;
    allocSystemMemBytes: number | null;
    deviceUtilPct: number | null;
  } {
    const inUseMatch = /"In use system memory"=(\d+)/.exec(raw);
    const allocMatch = /"Alloc system memory"=(\d+)/.exec(raw);
    const utilMatch = /"Device Utilization %"=(\d+)/.exec(raw);
    return {
      inUseSystemMemBytes: inUseMatch ? Number(inUseMatch[1]) : null,
      allocSystemMemBytes: allocMatch ? Number(allocMatch[1]) : null,
      deviceUtilPct: utilMatch ? Number(utilMatch[1]) : null,
    };
  }

  private parseLoadAvg(raw: string): [number, number, number] | null {
    // Format: "{ 2.14 2.30 2.11 }"
    const nums = raw
      .replace(/[{}]/g, " ")
      .trim()
      .split(/\s+/)
      .map(Number)
      .filter(Number.isFinite);
    if (nums.length >= 3) {
      return [round2(nums[0]), round2(nums[1]), round2(nums[2])];
    }
    return null;
  }

  private parseBoottime(raw: string): number | null {
    // Format: "{ sec = 1797500000, usec = 0 } ..."
    const m = /sec\s*=\s*(\d+)/.exec(raw);
    if (!m) return null;
    const bootSec = Number(m[1]);
    const nowSec = Math.floor(Date.now() / 1000);
    return bootSec > 0 && nowSec >= bootSec ? nowSec - bootSec : null;
  }

  private parsePsTop(raw: string): GpuProcess[] {
    const procs: GpuProcess[] = [];
    for (const line of raw.split("\n")) {
      const m = /^\s*(\d+)\s+(\d+)\s+(.+)$/.exec(line);
      if (!m) continue;
      const pid = Number(m[1]);
      const rssKb = Number(m[2]);
      const fullCmd = m[3].trim();
      if (!Number.isFinite(pid) || rssKb < 100 * 1024) continue; // >= 100 MiB RSS
      const name = sanitizeExecutableName(fullCmd) || "process";
      procs.push({
        pid,
        name,
        gpuMemMiB: null,
        rssMiB: Math.round(rssKb / 1024),
        // Never leak full binary paths or CLI arguments to clients (M10)
        command: null,
      });
    }
    return procs.slice(0, 8);
  }

  private parseSlowPoll(stdout: string, now: number): void {
    const sections = splitSections(stdout);
    const staticInfo: Partial<NodeStaticInfo> = {};

    for (const line of (sections.get("STATIC") ?? "").split("\n")) {
      const idx = line.indexOf("|");
      if (idx === -1) continue;
      const key = line.slice(0, idx).trim();
      const val = line.slice(idx + 1).trim();
      if (!val) continue;
      switch (key) {
        case "HOSTNAME":
          staticInfo.hostname = val;
          break;
        case "OS":
          staticInfo.os = val;
          break;
        case "KERNEL":
          staticInfo.kernel = val;
          break;
        case "ARCH":
          staticInfo.arch = val;
          break;
        case "CORES":
          staticInfo.cpuCores = Number(val) || null;
          break;
        case "CPU_MODEL":
          staticInfo.cpuModel = val;
          break;
        case "MEMSIZE":
          staticInfo.totalMemoryBytes = Number(val) || null;
          break;
        case "GPU_CORES":
          staticInfo.gpuCoreCount = Number(val) || null;
          break;
      }
    }

    // Parse ifconfig for interface IPv4, real netmask/CIDR subnet (never synthesized /24),
    // point-to-point peer IPs, and MTU; merge ARP neighbor evidence per interface (P1-5).
    const ipByIface = new Map<string, string>();
    const subnetByIface = new Map<string, string>();
    const peerIpsSetByIface = new Map<string, Set<string>>();
    const mtuByIface = new Map<string, number>();
    let curIface: string | null = null;
    for (const line of (sections.get("IFCONFIG") ?? "").split("\n")) {
      const hdr = /^([a-zA-Z0-9_]+):\s+flags=.*mtu\s+(\d+)/.exec(line);
      if (hdr) {
        curIface = hdr[1];
        mtuByIface.set(curIface, Number(hdr[2]));
        continue;
      }
      if (curIface && line.startsWith("\t")) {
        const parsedInet = parseIfconfigIpv4Line(line);
        if (parsedInet && !ipByIface.has(curIface)) {
          ipByIface.set(curIface, parsedInet.ip);
          if (parsedInet.subnet) {
            subnetByIface.set(curIface, parsedInet.subnet);
          }
          if (parsedInet.peerIp) {
            let set = peerIpsSetByIface.get(curIface);
            if (!set) {
              set = new Set();
              peerIpsSetByIface.set(curIface, set);
            }
            set.add(parsedInet.peerIp);
          }
        }
      }
    }

    const arpPeers = parseArpPeersByIface(sections.get("ARP") ?? "");
    for (const [iface, ips] of arpPeers.entries()) {
      const selfIp = ipByIface.get(iface);
      let set = peerIpsSetByIface.get(iface);
      for (const peerIp of ips) {
        if (peerIp === selfIp) continue;
        if (!set) {
          set = new Set();
          peerIpsSetByIface.set(iface, set);
        }
        set.add(peerIp);
      }
    }

    const peerIpsByIface = new Map<string, string[]>();
    for (const [iface, set] of peerIpsSetByIface.entries()) {
      if (set.size > 0) {
        peerIpsByIface.set(iface, Array.from(set));
      }
    }

    // Parse lsof listening TCP ports
    // The launcher execs Python. Only the matching PIDs leave the host.
    const nativPids = new Set((sections.get("NATIV_PIDS") ?? "").trim().split(/\s+/).map(Number));
    const splashPids = new Set(
      (sections.get("SPLASH_PIDS") ?? "")
        .trim()
        .split(/\s+/)
        .map(Number)
        .filter((n) => Number.isInteger(n) && n > 0),
    );
    const mtplxPids = new Set(
      (sections.get("MTPLX_PIDS") ?? "")
        .trim()
        .split(/\s+/)
        .map(Number)
        .filter((n) => Number.isInteger(n) && n > 0),
    );
    const strataPids = new Set(
      (sections.get("STRATA_PIDS") ?? "")
        .trim()
        .split(/\s+/)
        .map(Number)
        .filter((n) => Number.isInteger(n) && n > 0),
    );
    const lsofPorts: ListeningPort[] = [];
    const seen = new Set<string>();
    for (const line of (sections.get("LSOF") ?? "").split("\n")) {
      if (!line.trim() || line.startsWith("COMMAND")) continue;
      const cols = line.trim().split(/\s+/);
      if (cols.length < 9) continue;
      const proc = sanitizeExecutableName(cols[0]) || cols[0];
      const pid = Number(cols[1]) || null;
      const listenIdx = cols.findIndex((c) => c === "(LISTEN)");
      const addrCol = listenIdx > 0 ? cols[listenIdx - 1] : cols[cols.length - 2];
      if (!addrCol) continue;
      const lastColon = addrCol.lastIndexOf(":");
      if (lastColon === -1) continue;
      const bind = addrCol.slice(0, lastColon);
      const port = Number(addrCol.slice(lastColon + 1));
      if (!Number.isFinite(port) || port <= 0) continue;
      const key = `${bind}:${port}`;
      if (seen.has(key)) continue;
      seen.add(key);
      lsofPorts.push({
        port, bind, pid,
        process:
          pid && nativPids.has(pid)
            ? "nativ_server"
            : pid && splashPids.has(pid)
              ? "splash"
              : pid && mtplxPids.has(pid)
                ? "mtplx"
                : pid && strataPids.has(pid)
                  ? "strata"
                  : proc,
      });
    }

    // Parse Docker containers: keep raw command internally, sanitize for client snapshot (M10)
    const rawContainers: ContainerInfo[] = [];
    const containers: ContainerInfo[] = [];
    for (const line of (sections.get("DOCKER") ?? "").split("\n")) {
      if (!line.trim()) continue;
      const parts = line.split("\t");
      if (parts.length < 5) continue;
      const rawCmd = (parts[5] ?? "").replace(/^"|"$/g, "");
      const base = {
        id: parts[0].slice(0, 12),
        name: parts[1],
        image: parts[2],
        state: parts[3].toLowerCase(),
        status: parts[4],
        ports: parts[6] ?? "",
      };
      rawContainers.push({ ...base, command: rawCmd });
      containers.push({ ...base, command: sanitizeExecutableName(rawCmd) });
    }

    const dockerStatus = sections.has("DOCKER_STATUS")
      ? parseDockerStatus(sections.get("DOCKER_STATUS") ?? "")
      : this.slowCache.dockerStatus;

    const clusterCores = parsePerfLevels(sections.get("PERFLEVELS") ?? "");

    this.slowCache = {
      fetchedAt: now,
      staticInfo,
      clusterCores: clusterCores ?? this.slowCache.clusterCores,
      ipByIface,
      subnetByIface,
      peerIpsByIface,
      mtuByIface,
      lsofPorts,
      containers,
      rawContainers,
      dockerStatus,
    };
  }

  private findLanIp(): string | null {
    for (const [iface, ip] of this.slowCache.ipByIface.entries()) {
      if (
        ip.startsWith("192.168.") &&
        (iface.startsWith("en") || iface.startsWith("bridge"))
      ) {
        return ip;
      }
    }
    return null;
  }

  private findTailscaleIp(): string | null {
    for (const [iface, ip] of this.slowCache.ipByIface.entries()) {
      if (iface.startsWith("utun") && ip.startsWith("100.")) {
        return ip;
      }
    }
    return null;
  }

  private buildGpuMetrics(
    mactop: MactopSample | null,
    ioaccel: { deviceUtilPct: number | null },
    gpuModel: string | null,
    psTopProcs: GpuProcess[],
    preferLiveIoAccel = false,
  ): GpuMetrics | null {
    const soc = mactop?.soc_metrics;
    const utilPct = preferLiveIoAccel
      ? (ioaccel.deviceUtilPct ??
        finiteOrNull(soc?.gpu_active) ??
        finiteOrNull(mactop?.gpu_usage))
      : (finiteOrNull(soc?.gpu_active) ??
        finiteOrNull(mactop?.gpu_usage) ??
        ioaccel.deviceUtilPct);
    const tempC = finiteOrNull(soc?.gpu_temp);
    const powerW = finiteOrNull(soc?.gpu_power);
    const smClockMhz =
      finiteOrNull(soc?.gpu_freq_mhz) ??
      finiteOrNull(mactop?.gpu_metrics?.freq_mhz);

    // Prefer ps top-RSS processes (always includes mlx-serve, omlx, LocalCode), fallback to mactop
    const procs: GpuProcess[] =
      psTopProcs.length > 0
        ? psTopProcs
        : (Array.isArray(mactop?.processes) ? mactop.processes : [])
            .filter(
              (p) =>
                (p.gpu_ms_per_sec ?? 0) > 1 || (p.rss_kb ?? 0) >= 256 * 1024,
            )
            .sort(
              (a, b) =>
                (b.gpu_ms_per_sec ?? 0) - (a.gpu_ms_per_sec ?? 0) ||
                (b.rss_kb ?? 0) - (a.rss_kb ?? 0),
            )
            .slice(0, 8)
            .map((p) => ({
              pid: p.pid,
              name: sanitizeExecutableName(p.command) || "process",
              gpuMemMiB: null,
              rssMiB:
                typeof p.rss_kb === "number" ? Math.round(p.rss_kb / 1024) : null,
              command: null,
            }));

    if (
      utilPct === null &&
      tempC === null &&
      powerW === null &&
      smClockMhz === null &&
      procs.length === 0
    ) {
      return null;
    }

    const rawThermalState =
      typeof mactop?.thermal_state === "string"
        ? mactop.thermal_state.trim()
        : "";
    const thermalLow = rawThermalState.toLowerCase();
    const isThrottling =
      thermalLow === "serious" ||
      thermalLow === "critical" ||
      thermalLow === "trapping" ||
      thermalLow === "sleeping";
    const throttleReasons = isThrottling ? [`thermal_${thermalLow}`] : [];

    return {
      name: gpuModel,
      utilPct: utilPct !== null ? round1(utilPct) : null,
      memUtilPct: null,
      tempC: tempC !== null ? round1(tempC) : null,
      powerW: powerW !== null ? round2(powerW) : null,
      powerAvgW: powerW !== null ? round2(powerW) : null,
      powerLimitW: null,
      smClockMhz: smClockMhz !== null ? Math.round(smClockMhz) : null,
      maxSmClockMhz: null,
      graphicsClockMhz: smClockMhz !== null ? Math.round(smClockMhz) : null,
      pstate: null,
      throttleReasons,
      throttling: isThrottling,
      pcie: null,
      vramTotalBytes: null,
      vramUsedBytes: null,
      vramFreeBytes: null,
      dramBandwidthGBs:
        finiteOrNull(soc?.dram_bw_combined_gbs) !== null
          ? round1(soc!.dram_bw_combined_gbs!)
          : null,
      dramReadGBs:
        finiteOrNull(soc?.dram_read_bw_gbs) !== null
          ? round1(soc!.dram_read_bw_gbs!)
          : null,
      dramWriteGBs:
        finiteOrNull(soc?.dram_write_bw_gbs) !== null
          ? round1(soc!.dram_write_bw_gbs!)
          : null,
      dramPowerW:
        finiteOrNull(soc?.dram_power) !== null
          ? round2(soc!.dram_power!)
          : null,
      anePowerW:
        finiteOrNull(soc?.ane_power) !== null ? round2(soc!.ane_power!) : null,
      aneActivePct:
        finiteOrNull(soc?.ane_active) !== null
          ? round1(soc!.ane_active!)
          : null,
      systemPowerW:
        finiteOrNull(soc?.total_power ?? soc?.system_power) !== null
          ? round2((soc!.total_power ?? soc!.system_power)!)
          : null,
      processes: procs,
    };
  }

  private buildMemoryMetrics(
    mactop: MactopSample | null,
    vmStat: VmStatFallback,
    ioaccel: { inUseSystemMemBytes: number | null },
    fallbackTotal: number | null,
    preferLiveVmStat = false,
  ): MemoryMetrics | null {
    const m = mactop?.memory;
    const totalBytes =
      (preferLiveVmStat ? vmStat.totalBytes : null) ??
      finiteOrNull(m?.total) ??
      vmStat.totalBytes ??
      fallbackTotal;
    if (!totalBytes) return null;

    const mactopUsed = finiteOrNull(m?.used);
    const usedBytes = preferLiveVmStat
      ? (vmStat.usedBytes ?? mactopUsed)
      : (mactopUsed ?? vmStat.usedBytes);
    if (usedBytes === null) return null;

    const availableBytes = preferLiveVmStat
      ? (vmStat.availableBytes ??
        finiteOrNull(m?.available) ??
        Math.max(0, totalBytes - usedBytes))
      : (finiteOrNull(m?.available) ??
        vmStat.availableBytes ??
        Math.max(0, totalBytes - usedBytes));

    const gpuUsedBytes =
      ioaccel.inUseSystemMemBytes !== null
        ? Math.min(usedBytes, ioaccel.inUseSystemMemBytes)
        : null;
    const cpuUsedBytes =
      gpuUsedBytes !== null ? Math.max(0, usedBytes - gpuUsedBytes) : usedBytes;

    const mactopPressure = mapPressure(m?.pressure_state);
    const pressureLevel = preferLiveVmStat
      ? vmStat.pressureLevel !== "unknown"
        ? vmStat.pressureLevel
        : mactopPressure
      : mactopPressure !== "unknown"
        ? mactopPressure
        : vmStat.pressureLevel;

    return {
      unified: true,
      totalBytes,
      availableBytes,
      freeBytes: availableBytes,
      usedBytes,
      gpuUsedBytes,
      cpuUsedBytes,
      cachedBytes: null,
      buffersBytes: null,
      wiredBytes: vmStat.wiredBytes,
      compressedBytes: preferLiveVmStat
        ? (vmStat.compressedBytes ?? finiteOrNull(m?.compressed))
        : (finiteOrNull(m?.compressed) ?? vmStat.compressedBytes),
      swapUsedBytes: preferLiveVmStat
        ? (vmStat.swapUsedBytes ?? finiteOrNull(m?.swap_used))
        : (finiteOrNull(m?.swap_used) ?? vmStat.swapUsedBytes),
      swapTotalBytes: preferLiveVmStat
        ? (vmStat.swapTotalBytes ?? finiteOrNull(m?.swap_total))
        : (finiteOrNull(m?.swap_total) ?? vmStat.swapTotalBytes),
      pressureLevel,
    };
  }

  private buildCpuMetrics(
    mactop: MactopSample | null,
    loadAvg: [number, number, number] | null,
    staticInfo: NodeStaticInfo,
    fallbackCpuPct: number | null,
    preferLiveFallback = false,
  ): CpuMetrics | null {
    const soc = mactop?.soc_metrics;
    const sysInfo = mactop?.system_info;
    // Prefer live `top`/`ps` CPU% whenever mactop is stale or unavailable (M1)
    const utilPct = preferLiveFallback
      ? (fallbackCpuPct ?? finiteOrNull(mactop?.cpu_usage))
      : (finiteOrNull(mactop?.cpu_usage) ?? fallbackCpuPct);
    const cpuTemp = finiteOrNull(soc?.cpu_temp ?? soc?.soc_temp);
    const cpuPower = finiteOrNull(soc?.cpu_power);
    const anePower = finiteOrNull(soc?.ane_power);
    const dramPower = finiteOrNull(soc?.dram_power);
    const pkgPower = finiteOrNull(
      soc?.total_power ?? soc?.chip_power ?? soc?.system_power,
    );

    // Core topology: merge mactop system_info with sysctl hw.perflevel* per cluster
    // so partial mactop cluster counts never suppress valid sysctl fallback clusters (P2-10).
    const posIntOrNull = (val: unknown): number | null => {
      const n = finiteOrNull(val);
      return n !== null && n > 0 ? Math.round(n) : null;
    };
    const sysctlCores = this.slowCache.clusterCores;
    const mergedE =
      posIntOrNull(sysInfo?.e_core_count) ?? posIntOrNull(sysctlCores?.e);
    const mergedP =
      posIntOrNull(sysInfo?.p_core_count) ?? posIntOrNull(sysctlCores?.p);
    const mergedS =
      posIntOrNull(sysInfo?.s_core_count) ?? posIntOrNull(sysctlCores?.s);
    const rawClusterCores: CpuClusterMap | undefined =
      mergedE !== null || mergedP !== null || mergedS !== null
        ? { e: mergedE, p: mergedP, s: mergedS }
        : undefined;

    const hasCluster = (key: "e" | "p" | "s"): boolean => {
      if (!rawClusterCores) return true;
      const count = rawClusterCores[key];
      return typeof count === "number" && count > 0;
    };

    const parseUtil = (val: unknown, key: "e" | "p" | "s"): number | null => {
      if (!hasCluster(key)) return null;
      const n = finiteOrNull(val);
      return n !== null ? round1(Math.max(0, Math.min(100, n))) : null;
    };

    const parseFreq = (
      val: unknown,
      key: "e" | "p" | "s",
      requirePositive = false,
    ): number | null => {
      if (!hasCluster(key)) return null;
      const n = finiteOrNull(val);
      if (n === null) return null;
      if (requirePositive && n <= 0) return null;
      return n >= 0 ? Math.round(n) : null;
    };

    const clusterUtil: CpuClusterMap | undefined = soc
      ? {
          e: parseUtil(soc.e_cluster_active, "e"),
          p: parseUtil(soc.p_cluster_active, "p"),
          s: parseUtil(soc.s_cluster_active, "s"),
        }
      : undefined;

    const freqE = soc ? parseFreq(soc.e_cluster_freq_mhz, "e") : null;
    const freqP = soc ? parseFreq(soc.p_cluster_freq_mhz, "p") : null;
    const freqS = soc ? parseFreq(soc.s_cluster_freq_mhz, "s") : null;
    const clusterFreqMhz: CpuClusterMap | undefined =
      freqE !== null || freqP !== null || freqS !== null
        ? { e: freqE, p: freqP, s: freqS }
        : undefined;

    const maxFreqE = soc
      ? parseFreq(soc.e_cluster_max_freq_mhz, "e", true)
      : null;
    const maxFreqP = soc
      ? parseFreq(soc.p_cluster_max_freq_mhz, "p", true)
      : null;
    const maxFreqS = soc
      ? parseFreq(soc.s_cluster_max_freq_mhz, "s", true)
      : null;
    const clusterMaxFreqMhz: CpuClusterMap | undefined =
      maxFreqE !== null || maxFreqP !== null || maxFreqS !== null
        ? { e: maxFreqE, p: maxFreqP, s: maxFreqS }
        : undefined;

    const roundedCpuPower = cpuPower !== null ? round2(cpuPower) : null;

    return {
      utilPct: utilPct !== null ? round1(utilPct) : null,
      cores: staticInfo.cpuCores,
      model: staticInfo.cpuModel,
      loadAvg,
      tempC: cpuTemp !== null ? round1(cpuTemp) : null,
      powerW: roundedCpuPower,
      cpuPowerW: roundedCpuPower,
      anePowerW: anePower !== null ? round2(anePower) : null,
      dramPowerW: dramPower !== null ? round2(dramPower) : null,
      packagePowerW: pkgPower !== null ? round2(pkgPower) : null,
      clusterUtil,
      ...(rawClusterCores ? { clusterCores: rawClusterCores } : {}),
      ...(clusterFreqMhz ? { clusterFreqMhz } : {}),
      ...(clusterMaxFreqMhz ? { clusterMaxFreqMhz } : {}),
    };
  }

  private buildAneMetrics(mactop: MactopSample | null): AneMetrics {
    const soc = mactop?.soc_metrics;
    const rawPower = finiteOrNull(soc?.ane_power);
    const rawActive = finiteOrNull(soc?.ane_active);
    const rawBw = finiteOrNull(soc?.ane_bw_combined_gbs);
    const rawClusters = finiteOrNull(soc?.ane_cluster_count);

    if (soc && (rawPower !== null || rawActive !== null)) {
      return {
        utilPct:
          rawActive !== null
            ? round1(Math.max(0, Math.min(100, rawActive)))
            : null,
        powerW: rawPower !== null ? round2(Math.max(0, rawPower)) : null,
        maxPowerW: null,
        freqMhz: null,
        bandwidthGBs: rawBw !== null ? round2(Math.max(0, rawBw)) : null,
        clusterCount:
          rawClusters !== null && rawClusters > 0
            ? Math.round(rawClusters)
            : null,
        activeEngine: null,
        source: "mactop",
      };
    }

    return {
      utilPct: null,
      powerW: null,
      maxPowerW: null,
      freqMhz: null,
      bandwidthGBs: null,
      clusterCount: null,
      activeEngine: null,
      source: "unavailable",
    };
  }

  private buildThermalMetrics(mactop: MactopSample | null): ThermalMetrics | null {
    if (!mactop) return null;
    const rawFans = Array.isArray(mactop.fans) ? mactop.fans : [];
    const fans: FanSensor[] = rawFans.map((f, i) => {
      const rpm = finiteOrNull(f.rpm);
      const min = finiteOrNull(f.min_rpm) ?? 0;
      const max = finiteOrNull(f.max_rpm) ?? 0;
      const pct =
        rpm !== null && max > min
          ? round1(Math.max(0, Math.min(100, ((rpm - min) / (max - min)) * 100)))
          : undefined;
      return {
        name: `fan${f.id ?? i}`,
        label: f.name || `Fan ${i + 1}`,
        rpm: rpm !== null ? Math.round(rpm) : null,
        pct,
      };
    });

    const rawTemps = Array.isArray(mactop.temperatures)
      ? mactop.temperatures
      : [];
    const sensors: ThermalSensor[] = rawTemps
      .filter(
        (t) =>
          typeof t.group === "string" &&
          typeof t.avg_celsius === "number" &&
          Number.isFinite(t.avg_celsius) &&
          t.avg_celsius > 0 &&
          t.avg_celsius < 150,
      )
      .map((t) => ({
        name: t.group.toLowerCase().replace(/[^a-z0-9]+/g, "_"),
        label: t.group,
        category: mapTempCategory(t.group),
        tempC: round1(t.avg_celsius),
      }));

    const maxOf = (cat: ThermalSensorCategory): number | null => {
      const vals = sensors.filter((s) => s.category === cat).map((s) => s.tempC);
      return vals.length > 0 ? Math.max(...vals) : null;
    };

    return {
      fans,
      sensors,
      maxSocTempC:
        finiteOrNull(mactop.soc_metrics?.soc_temp) !== null
          ? round1(mactop.soc_metrics!.soc_temp!)
          : maxOf("soc"),
      maxNicTempC: maxOf("nic"),
      maxNvmeTempC: maxOf("nvme"),
      thermalPressure:
        typeof mactop.thermal_state === "string" ? mactop.thermal_state : null,
    };
  }

  private buildStorage(mactop: MactopSample | null): StorageVolume[] {
    // Prefer real isolated local/network `df` mounts whenever available (P2-8).
    // Never synthesize `/Volumes/<name>` or guess `smb` from volume names when `df` is present.
    if (
      this.storageCache.localVolumes.length > 0 ||
      this.storageCache.networkVolumes.length > 0
    ) {
      return [
        ...this.storageCache.localVolumes,
        ...this.storageCache.networkVolumes,
      ];
    }

    const vols = mactop?.volumes;
    if (Array.isArray(vols) && vols.length > 0) {
      const GB = 1e9;
      return vols
        .filter((v) => {
          if (!v.name || v.total_gb < 1) return false;
          if (/^[\uE000-\uF8FF\u0000-\u001F]+$/.test(v.name.trim())) return false;
          return true;
        })
        .map((v) => {
          const isRoot =
            v.name === "Mac HD" ||
            v.name === "Macintosh HD" ||
            v.name === "/" ||
            v.name === "/System/Volumes/Data";
          const totalBytes = Math.round(v.total_gb * GB);
          const usedBytes = Math.round(v.used_gb * GB);
          const availBytes = Math.max(0, totalBytes - usedBytes);
          const rawMount = isRoot
            ? v.name === "/System/Volumes/Data"
              ? "/System/Volumes/Data"
              : "/"
            : v.name.startsWith("/")
              ? v.name
              : `/Volumes/${v.name}`;
          const mount = redactMountForDisplay(rawMount);
          const classified = classifyMount(v.name, null);
          // Display-only fallback when isolated `df`/`mount` has not succeeded:
          // leave `scope` undefined (NEVER mark authoritative `scope: "local"`)
          // so unverified `mactop.volumes` entries (e.g. a NAS named "Models")
          // can never satisfy local-only placement or capacity aggregates.
          return {
            mount,
            device: classified.sanitizedDevice,
            fsType: null,
            totalBytes,
            usedBytes,
            availBytes,
            usedPct: round1(v.used_percent),
            fsId: null,
            volumeId: makeOpaqueFsId(`mactop:${rawMount}`),
            poolLabel: null,
          };
        });
    }
    return [];
  }

  private buildDiskIo(mactop: MactopSample | null): DiskIo[] {
    const nd = mactop?.net_disk;
    if (!nd) return [];
    return [
      {
        device: "apfs-ssd",
        readBytesPerSec:
          finiteOrNull(nd.read_kbytes_per_sec) !== null
            ? Math.round(nd.read_kbytes_per_sec! * 1024)
            : null,
        writeBytesPerSec:
          finiteOrNull(nd.write_kbytes_per_sec) !== null
            ? Math.round(nd.write_kbytes_per_sec! * 1024)
            : null,
        readIops:
          finiteOrNull(nd.read_ops_per_sec) !== null
            ? Math.round(nd.read_ops_per_sec!)
            : null,
        writeIops:
          finiteOrNull(nd.write_ops_per_sec) !== null
            ? Math.round(nd.write_ops_per_sec!)
            : null,
      },
    ];
  }

  private buildRdmaPorts(mactop: MactopSample | null): RdmaPort[] {
    const ports: RdmaPort[] = [];
    const buses = Array.isArray(mactop?.thunderbolt_info?.buses)
      ? mactop.thunderbolt_info.buses
      : [];

    for (const bus of buses) {
      const dev = bus.rdma_device;
      if (!dev || dev.port_state !== "PORT_ACTIVE") continue;
      const iface = dev.interface ?? bus.network_stats?.interface_name ?? null;
      const ip = iface ? (this.slowCache.ipByIface.get(iface) ?? null) : null;
      const subnet = iface
        ? (this.slowCache.subnetByIface.get(iface) ?? null)
        : null;
      const peerIps = iface ? this.slowCache.peerIpsByIface.get(iface) : undefined;
      const speedMatch = /(\d+)\s*Gb/i.exec(bus.speed ?? "");
      const rateGbps = speedMatch ? Number(speedMatch[1]) : 80;
      const rxBps = finiteOrNull(bus.network_stats?.bytes_in_per_sec);
      const txBps = finiteOrNull(bus.network_stats?.bytes_out_per_sec);

      ports.push({
        hca: dev.name,
        port: 1,
        netdev: iface,
        ip,
        state: "ACTIVE",
        physState: dev.port_state,
        rateGbps,
        linkLayer: dev.link_layer ?? "Thunderbolt",
        mtu: finiteOrNull(dev.active_mtu) ?? 4096,
        rxBytesPerSec: rxBps !== null ? Math.round(rxBps) : null,
        txBytesPerSec: txBps !== null ? Math.round(txBps) : null,
        rdmaRxBytesPerSec: rxBps !== null ? Math.round(rxBps) : null,
        rdmaTxBytesPerSec: txBps !== null ? Math.round(txBps) : null,
        errors: 0,
        errorDelta: 0,
        peerNodeId: null,
        subnet,
        ...(peerIps && peerIps.length > 0 ? { peerIps } : {}),
      });
    }

    // Fallback to rdma_status.devices if thunderbolt_info wasn't populated
    if (ports.length === 0 && Array.isArray(mactop?.rdma_status?.devices)) {
      for (const dev of mactop.rdma_status.devices) {
        if (dev.port_state !== "PORT_ACTIVE") continue;
        const iface = dev.interface ?? null;
        const ip = iface ? (this.slowCache.ipByIface.get(iface) ?? null) : null;
        const subnet = iface
          ? (this.slowCache.subnetByIface.get(iface) ?? null)
          : null;
        const peerIps = iface
          ? this.slowCache.peerIpsByIface.get(iface)
          : undefined;
        ports.push({
          hca: dev.name,
          port: 1,
          netdev: iface,
          ip,
          state: "ACTIVE",
          physState: dev.port_state,
          rateGbps: 80,
          linkLayer: dev.link_layer ?? "Thunderbolt",
          mtu: finiteOrNull(dev.active_mtu) ?? 4096,
          rxBytesPerSec: null,
          txBytesPerSec: null,
          rdmaRxBytesPerSec: null,
          rdmaTxBytesPerSec: null,
          errors: 0,
          errorDelta: 0,
          peerNodeId: null,
          subnet,
          ...(peerIps && peerIps.length > 0 ? { peerIps } : {}),
        });
      }
    }

    return ports;
  }

  private buildNetworkInterfaces(
    cfg: NodeConfig,
    mactop: MactopSample | null,
    rdma: RdmaPort[],
  ): NetworkInterface[] {
    const list: NetworkInterface[] = [];
    const seen = new Set<string>();
    const rdmaIfaces = new Set(
      rdma.map((r) => r.netdev).filter((n): n is string => Boolean(n)),
    );
    const totalInBps = finiteOrNull(mactop?.net_disk?.in_bytes_per_sec);
    const totalOutBps = finiteOrNull(mactop?.net_disk?.out_bytes_per_sec);

    // 1. Wi-Fi
    const wifi = mactop?.network_links?.wifi;
    if (wifi?.interface && wifi.connected) {
      seen.add(wifi.interface);
      list.push({
        name: wifi.interface,
        kind: "wifi",
        state: "up",
        ip: this.slowCache.ipByIface.get(wifi.interface) ?? cfg.lanIp ?? null,
        speedMbps: finiteOrNull(wifi.tx_rate_mbps),
        mtu: this.slowCache.mtuByIface.get(wifi.interface) ?? 1500,
        rxBytesPerSec: totalInBps !== null ? Math.round(totalInBps) : null,
        txBytesPerSec: totalOutBps !== null ? Math.round(totalOutBps) : null,
        rxErrors: 0,
        txErrors: 0,
      });
    }

    // 2. Active Ethernet / Thunderbolt interfaces
    for (const eth of mactop?.network_links?.ethernet ?? []) {
      if (!eth.link_up || seen.has(eth.name)) continue;
      const ip = this.slowCache.ipByIface.get(eth.name) ?? null;
      const isTb = rdmaIfaces.has(eth.name);
      if (!ip && !isTb && eth.speed_mbps <= 0) continue;
      seen.add(eth.name);
      list.push({
        name: eth.name,
        kind: isTb ? "thunderbolt" : "ethernet",
        state: "up",
        ip,
        speedMbps: eth.speed_mbps > 0 ? eth.speed_mbps : isTb ? 80000 : null,
        mtu: this.slowCache.mtuByIface.get(eth.name) ?? null,
        rxBytesPerSec: null,
        txBytesPerSec: null,
        rxErrors: 0,
        txErrors: 0,
      });
    }

    // 3. Fallback active IPv4 interfaces from ifconfig when mactop network_links is unavailable
    if (!mactop?.network_links) {
      for (const [iface, ip] of this.slowCache.ipByIface.entries()) {
        if (seen.has(iface)) continue;
        if (iface.startsWith("en") && !ip.startsWith("127.")) {
          seen.add(iface);
          list.push({
            name: iface,
            kind: iface === "en0" ? "wifi" : "ethernet",
            state: "up",
            ip,
            speedMbps: null,
            mtu: this.slowCache.mtuByIface.get(iface) ?? 1500,
            rxBytesPerSec: null,
            txBytesPerSec: null,
            rxErrors: 0,
            txErrors: 0,
          });
        }
      }
    }

    // 4. Tailscale utun
    for (const [iface, ip] of this.slowCache.ipByIface.entries()) {
      if (iface.startsWith("utun") && ip.startsWith("100.") && !seen.has(iface)) {
        seen.add(iface);
        list.push({
          name: iface,
          kind: "tailscale",
          state: "up",
          ip,
          speedMbps: null,
          mtu: this.slowCache.mtuByIface.get(iface) ?? 1280,
          rxBytesPerSec: null,
          txBytesPerSec: null,
          rxErrors: 0,
          txErrors: 0,
        });
      }
    }

    return list;
  }

  private mergeListeningPorts(
    mactop: MactopSample | null,
    lsofPorts: ListeningPort[],
    now: number,
  ): ListeningPort[] {
    const byKey = new Map<string, ListeningPort>();

    for (const lp of lsofPorts) {
      byKey.set(`${lp.bind}:${lp.port}`, lp);
    }

    for (const p of Array.isArray(mactop?.ports) ? mactop.ports : []) {
      if (p.protocol?.toUpperCase() !== "TCP") continue;
      const key = `${p.bind}:${p.port}`;
      if (!byKey.has(key)) {
        const procName =
          p.command && p.command !== "?"
            ? sanitizeExecutableName(p.command) || null
            : null;
        byKey.set(key, {
          port: p.port,
          bind: p.bind,
          process: procName,
          pid: p.pid || null,
        });
      }
    }

    if (byKey.size > 0) {
      const sorted = Array.from(byKey.values()).sort((a, b) => a.port - b.port);
      this.lastGoodPorts = sorted;
      this.lastGoodPortsTs = now;
      return sorted;
    }

    // Expire cached ports after 60s of empty discovery instead of retaining indefinitely (M7)
    if (
      this.lastGoodPorts.length > 0 &&
      now - this.lastGoodPortsTs <= PORTS_CACHE_MAX_AGE_MS
    ) {
      return this.lastGoodPorts;
    }

    this.lastGoodPorts = [];
    this.lastGoodPortsTs = 0;
    return [];
  }

  private buildBattery(mactop: MactopSample | null): NodeSnapshot["battery"] {
    const bat = mactop?.battery;
    const ps = mactop?.power_supply;
    if (!bat && !ps) return null;
    if (!bat?.present && !ps?.adapter_watts) return null;
    return {
      present: Boolean(bat?.present),
      percent: finiteOrNull(bat?.percent),
      onAcPower: Boolean(ps?.on_ac_power ?? true),
      adapterWatts:
        ps?.adapter_watts && ps.adapter_watts > 0 ? ps.adapter_watts : null,
      source: ps?.adapter_description ?? ps?.source ?? null,
    };
  }
}
