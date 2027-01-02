import type {
  ContainerInfo,
  CpuMetrics,
  DiskIo,
  DockerStatus,
  EngineSnapshot,
  FanSensor,
  GpuDeviceMetrics,
  GpuMetrics,
  GpuProcess,
  ListeningPort,
  MemoryMetrics,
  NetworkInterface,
  NodeCollectorSource,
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
import {
  applyKaiLlmGgufModelName,
  applyTundraGgufModelName,
  containerOwnsPort,
  EngineProbe,
  isKaiLlmProcess,
  resolveListeningEndpoint,
  resolveUniquePortContainer,
} from "./engineProbe.ts";
import { DEFAULT_LUCEBOX_WEBUI_PORT } from "./luceboxCollector.ts";
import {
  formatHostForUrl,
  HostBackoff,
  isAbortError,
  isHostUnreachable,
  localExec,
  sshExec,
  type SshExecResult,
} from "./ssh.ts";

/**
 * Fork-free sysfs/procfs reads for the poll scripts. Starting `cat`, `tr` and
 * `basename` for every sensor costs the watched machine far more than the read
 * itself, so values go through the shell's own `read`. Plain POSIX sh only
 * (dash, bash, busybox sh, zsh in sh mode). Each helper leaves its result in $v:
 *
 *   slurp F      contents of F ("" when unreadable)
 *   val F        $(cat F): trailing newlines dropped
 *   bare F       contents of F without spaces, tabs, CRs and newlines
 *   flat         $v with every "|", newline and CR turned into a space
 *   cmdlines P.. prints one line per pid: its argv, space separated, max 1024
 */
const SH_READ_HELPERS = `
nl="
"
slurp() {
  v=""
  l=""
  { while IFS= read -r l; do v="$v$l$nl"; done < "$1"; } 2>/dev/null
  v="$v$l"
}
val() {
  slurp "$1"
  while :; do
    case "$v" in
      *"$nl") v="\${v%"$nl"}" ;;
      *) break ;;
    esac
  done
}
bare() {
  slurp "$1"
  while :; do
    case "$v" in
      *[" \t\r$nl"]*) v="\${v%%[" \t\r$nl"]*}\${v#*[" \t\r$nl"]}" ;;
      *) break ;;
    esac
  done
}
flat() {
  while :; do
    case "$v" in
      *["|\r$nl"]*) v="\${v%%["|\r$nl"]*} \${v#*["|\r$nl"]}" ;;
      *) break ;;
    esac
  done
}
cmdlines() {
  for p in "$@"; do
    tr "\\000\\n\\r" "   " < "/proc/$p/cmdline"
    echo
  done 2>/dev/null | cut -c1-1024
}
`;

const FAST_POLL_SCRIPT = `${SH_READ_HELPERS}
echo "===GPU==="
nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.draw.average,power.limit,clocks.current.sm,clocks.max.sm,clocks.current.graphics,pstate,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,clocks_event_reasons.active,memory.total,memory.used,memory.free --format=csv,noheader,nounits 2>/dev/null || true
echo "===GPU_APPS==="
gpu_apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory,gpu_uuid --format=csv,noheader,nounits 2>/dev/null || true)
printf "%s\\n" "$gpu_apps"
echo "===GPU_PROC_ARGS==="
pids=""
rest="$gpu_apps$nl"
while [ -n "$rest" ]; do
  p="\${rest%%"$nl"*}"
  rest="\${rest#*"$nl"}"
  p="\${p%%,*}"
  while :; do
    case "$p" in
      *" "*) p="\${p%% *}\${p#* }" ;;
      *) break ;;
    esac
  done
  case "$p" in
    "" | *[!0-9]*) continue ;;
  esac
  case "$nl$pids" in
    *"$nl$p$nl"*) ;;
    *) pids="$pids$p$nl" ;;
  esac
done
case "$pids" in
  *"$nl"?*) pids=$(printf "%s" "$pids" | sort) ;;
esac
live=""
list=""
for p in $pids; do
  [ -r "/proc/$p/cmdline" ] && live="$live $p" && list="$list,$p"
done
if [ -n "$live" ]; then
  ages=","
  k=""
  for v in $(ps -o pid= -o etimes= -p "\${list#,}" 2>/dev/null); do
    if [ -z "$k" ]; then k="$v"; else ages="$ages$k:$v,"; k=""; fi
  done
  cmds="$(cmdlines $live)$nl"
  for p in $live; do
    et=""
    case "$ages" in
      *",$p:"*) et="\${ages#*",$p:"}"; et="\${et%%,*}" ;;
    esac
    echo "PROC|$p|$et|\${cmds%%"$nl"*}"
    cmds="\${cmds#*"$nl"}"
  done
fi
echo "===AMD_GPU==="
for card in /sys/class/drm/card[0-9]*; do
  cname="\${card##*/}"
  case "$cname" in
    card[0-9]|card[0-9][0-9]) ;;
    *) continue ;;
  esac
  [ -r "$card/device/vendor" ] || continue
  bare "$card/device/vendor"; vendor="$v"
  [ "$vendor" = "0x1002" ] || continue
  bare "$card/device/device"; devid="$v"
  slurp "$card/device/product_name"; flat; pname="$v"
  bare "$card/device/gpu_busy_percent"; busy="$v"
  bare "$card/device/mem_info_vram_used"; vused="$v"
  bare "$card/device/mem_info_vram_total"; vtot="$v"
  bare "$card/device/mem_info_gtt_used"; gused="$v"
  bare "$card/device/mem_info_gtt_total"; gtot="$v"
  sclk=""
  sclk_max=""
  l=""
  { while IFS= read -r l; do
    sclk_max="$l$nl"
    [ -n "$sclk" ] || case "$l" in *"*"*) sclk="$l$nl" ;; esac
  done < "$card/device/pp_dpm_sclk"; } 2>/dev/null
  if [ -n "$l" ]; then
    sclk_max="$l"
    [ -n "$sclk" ] || case "$l" in *"*"*) sclk="$l$nl" ;; esac
  fi
  v="$sclk"; flat; sclk="$v"
  v="$sclk_max"; flat; sclk_max="$v"
  bare "$card/device/power_dpm_force_performance_level"; perf_level="$v"
  t1=""
  t2=""
  pw=""
  pcap=""
  fan=""
  for hm in "$card"/device/hwmon/hwmon*; do
    [ -d "$hm" ] || continue
    [ -r "$hm/temp1_input" ] && { bare "$hm/temp1_input"; t1="$v"; }
    [ -r "$hm/temp2_input" ] && { bare "$hm/temp2_input"; t2="$v"; }
    if [ -r "$hm/power1_average" ]; then
      bare "$hm/power1_average"; pw="$v"
    elif [ -r "$hm/power1_input" ]; then
      bare "$hm/power1_input"; pw="$v"
    fi
    [ -r "$hm/power1_cap" ] && { bare "$hm/power1_cap"; pcap="$v"; }
    [ -r "$hm/fan1_input" ] && { bare "$hm/fan1_input"; fan="$v"; }
    break
  done
  echo "AMDGPU|$cname|$devid|$pname|$busy|$vused|$vtot|$gused|$gtot|$sclk|$t1|$t2|$pw|$fan|$sclk_max|$pcap|$perf_level"
done
echo "===MEMINFO==="
cat /proc/meminfo 2>/dev/null || true
echo "===STAT==="
l=""
if { IFS= read -r l < /proc/stat; } 2>/dev/null; then printf "%s\\n" "$l"; else printf "%s" "$l"; fi
echo "===LOAD==="
slurp /proc/loadavg; printf "%s" "$v"
echo "===UPTIME==="
slurp /proc/uptime; printf "%s" "$v"
echo "===DISKSTATS==="
cat /proc/diskstats 2>/dev/null || true
echo "===NETDEV==="
cat /proc/net/dev 2>/dev/null || true
echo "===HWMON==="
for d in /sys/class/hwmon/hwmon*; do
  [ -d "$d" ] || continue
  val "$d/name"
  [ -n "$v" ] || v=$(cat "$d/name" 2>/dev/null || echo unknown)
  echo "HWMON|\${d##*/}|$v"
  for f in "$d"/temp*_input "$d"/fan*_input; do
    [ -r "$f" ] || continue
    val "\${f%_input}_label"; lbl="$v"
    val "$f"
    echo "SENSOR|\${f##*/}|$lbl|$v"
  done
done
echo "===RDMA==="
for ib in /sys/class/infiniband/*; do
  [ -d "$ib" ] || continue
  hca="\${ib##*/}"
  p="$ib/ports/1"
  [ -d "$p" ] || continue
  val "$p/state"; st="$v"
  val "$p/phys_state"; pst="$v"
  val "$p/rate"; rt="$v"
  val "$p/link_layer"; ll="$v"
  set -- "$ib/device/net"/*
  nd=""
  if [ "$#" -gt 1 ]; then
    nd=$(ls "$ib/device/net" 2>/dev/null | head -n 1 || true)
  elif [ -e "$1" ] || [ -L "$1" ]; then
    nd="\${1##*/}"
  fi
  mtu=""
  [ -n "$nd" ] && { val "/sys/class/net/$nd/mtu"; mtu="$v"; }
  val "$p/counters/port_rcv_data"; rx_d="$v"
  val "$p/counters/port_xmit_data"; tx_d="$v"
  val "$p/counters/port_rcv_errors"; e1="$v"
  val "$p/counters/port_xmit_discards"; e2="$v"
  val "$p/counters/symbol_error"; e3="$v"
  val "$p/counters/link_downed"; e4="$v"
  val "$p/hw_counters/packet_seq_err"; e5="$v"
  val "$p/hw_counters/local_ack_timeout_err"; e6="$v"
  val "$p/hw_counters/roce_adp_retrans"; e7="$v"
  echo "RDMA|$hca|$nd|$st|$pst|$rt|$ll|$mtu|$rx_d|$tx_d|$e1|$e2|$e3|$e4|$e5|$e6|$e7"
done
`;

const SLOW_POLL_SCRIPT = `${SH_READ_HELPERS}
echo "===STATIC==="
echo "HOSTNAME|$(hostname 2>/dev/null || true)"
echo "KERNEL|$(uname -r 2>/dev/null || true)"
echo "ARCH|$(uname -m 2>/dev/null || true)"
echo "OS|$(grep "^PRETTY_NAME=" /etc/os-release 2>/dev/null | cut -d= -f2- | tr -d "\\\"" || true)"
echo "CORES|$(nproc 2>/dev/null || true)"
cpu_model=$(lscpu 2>/dev/null | sed -n "s/^Model name:[[:space:]]*//p" | paste -sd "|" - | sed "s/|/ + /g" || true)
printf "CPU_MODEL|%s\\n" "$cpu_model"
echo "NSMI_DRIVER|$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 || true)"
echo "CUDA_VER|$(nvidia-smi 2>/dev/null | sed -n "s/.*CUDA Version: \\([0-9.]*\\).*/\\1/p" | head -n 1 || true)"
echo "AMDGPU_VER|$(cat /sys/module/amdgpu/version 2>/dev/null || true)"
echo "ROCM_VER|$(cat /opt/rocm/.info/version 2>/dev/null | head -n 1 || true)"
echo "===IPADDR==="
ip -o -4 addr show 2>/dev/null || true
echo "===LINKS==="
for d in /sys/class/net/*; do
  [ -d "$d" ] || continue
  val "$d/operstate"
  [ -n "$v" ] || v=$(cat "$d/operstate" 2>/dev/null || echo unknown)
  st="$v"
  val "$d/speed"; sp="$v"
  val "$d/mtu"
  echo "LINK|\${d##*/}|$st|$sp|$v"
done
echo "===DOCKER_STATUS==="
docker_bin=""
if command -v docker >/dev/null 2>&1; then
  docker_bin=$(command -v docker)
elif [ -x /usr/bin/docker ]; then
  docker_bin="/usr/bin/docker"
elif [ -x /usr/local/bin/docker ]; then
  docker_bin="/usr/local/bin/docker"
fi
docker_running=0
if [ -n "$docker_bin" ]; then
  if command -v timeout >/dev/null 2>&1; then
    dinfo=$(timeout 2 "$docker_bin" info --format '{{.ServerVersion}}|{{.ContainersRunning}}|{{.Containers}}' 2>/dev/null)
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
  elif command -v perl >/dev/null 2>&1; then
    perl -e 'alarm 2; exec @ARGV' "$docker_bin" ps -a --no-trunc --format "{{.ID}}\t{{.Names}}\t{{.Image}}\t{{.State}}\t{{.Status}}\t{{.Command}}\t{{.Ports}}" 2>/dev/null || true
  else
    "$docker_bin" ps -a --no-trunc --format "{{.ID}}\t{{.Names}}\t{{.Image}}\t{{.State}}\t{{.Status}}\t{{.Command}}\t{{.Ports}}" 2>/dev/null || true
  fi
fi
echo "===PORTS==="
ports_out=$(ss -tlnp 2>/dev/null || true)
printf "%s\\n" "$ports_out"
echo "===PORT_PROC_ARGS==="
live=""
for p in $(printf "%s\\n" "$ports_out" | grep -oE "pid=[0-9]+" | cut -d= -f2 | sort -u); do
  [ -r "/proc/$p/cmdline" ] && live="$live $p"
done
if [ -n "$live" ]; then
  cmds="$(cmdlines $live)$nl"
  for p in $live; do
    echo "PPROC|$p|\${cmds%%"$nl"*}"
    cmds="\${cmds#*"$nl"}"
  done
fi
`;

function wrapForRemoteSh(script: string): string {
  return `sh -c '${script.replace(/'/g, `'\\''`)}'`;
}

/**
 * Isolated local-only storage capacity & mount-table probe.
 * Reads `/proc/self/mountinfo` (in-memory kernel table, never blocks on hung NAS)
 * and runs `df -l` (strictly local filesystems only) so a wedged network mount
 * can never stall fast telemetry, Docker readiness, or local capacity reporting.
 */
const LINUX_LOCAL_STORAGE_SCRIPT = `
echo "===MOUNTINFO==="
cat /proc/self/mountinfo 2>/dev/null || true
echo "===DF_LOCAL==="
LC_ALL=C df -l -kP -T -x tmpfs -x devtmpfs -x squashfs -x overlay -x efivarfs 2>/dev/null
df_rc=$?
echo "===DF_LOCAL_RC==="
echo "$df_rc"
`;

/**
 * Isolated optional network-filesystem capacity probe.
 * Invoked ONLY when `/proc/self/mountinfo` reports mounted network filesystems.
 * Bounded timeout + independent failure backoff ensure a hung NAS never affects
 * local storage, Docker, ports, or core GPU/CPU telemetry.
 */
const LINUX_NETWORK_STORAGE_SCRIPT = `
echo "===DF_NET==="
if command -v timeout >/dev/null 2>&1; then
  LC_ALL=C timeout 5 df -kP -T -t nfs -t nfs3 -t nfs4 -t cifs -t smb -t smb2 -t smb3 -t smbfs -t afpfs -t fuse.sshfs -t sshfs -t webdav -t davfs -t fuse.davfs -t glusterfs -t fuse.glusterfs -t ceph -t fuse.ceph -t fuse.rclone -t rclone 2>/dev/null
  df_rc=$?
else
  LC_ALL=C df -kP -T -t nfs -t nfs3 -t nfs4 -t cifs -t smb -t smb2 -t smb3 -t smbfs -t afpfs -t fuse.sshfs -t sshfs -t webdav -t davfs -t fuse.davfs -t glusterfs -t fuse.glusterfs -t ceph -t fuse.ceph -t fuse.rclone -t rclone 2>/dev/null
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

interface PrevCpuStat {
  total: number;
  idle: number;
}

interface PrevNetCounters {
  ts: number;
  byIface: Map<string, { rxBytes: number; txBytes: number }>;
}

interface PrevDiskCounters {
  ts: number;
  byDev: Map<
    string,
    { readSectors: number; writeSectors: number; reads: number; writes: number }
  >;
}

interface PrevRdmaCounters {
  ts: number;
  byHca: Map<
    string,
    { rxDwords: number | null; txDwords: number | null; errors: number | null }
  >;
}

interface SlowCache {
  fetchedAt: number;
  staticInfo: Partial<NodeStaticInfo>;
  ipByIface: Map<string, string>;
  linkMeta: Map<
    string,
    { state: string; speedMbps: number | null; mtu: number | null }
  >;
  containers: ContainerInfo[];
  rawContainers: ContainerInfo[];
  dockerStatus: DockerStatus | null;
  listeningPorts: ListeningPort[];
  portCmdlineByPid: Map<number, string>;
}

function emptySlowCache(): SlowCache {
  return {
    fetchedAt: 0,
    staticInfo: {},
    ipByIface: new Map(),
    linkMeta: new Map(),
    containers: [],
    rawContainers: [],
    dockerStatus: null,
    listeningPorts: [],
    portCmdlineByPid: new Map(),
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

/**
 * Strip CLI arguments, secrets, tokens, and directory paths down to a clean
 * executable basename for client-facing snapshots (M10).
 */
function sanitizeExecutableName(raw: string | null | undefined): string {
  if (!raw || typeof raw !== "string") return "";
  const trimmed = raw.trim().replace(/^["']+|["']+$/g, "");
  if (!trimmed) return "";
  const firstToken =
    trimmed.split(/\s+/)[0]?.replace(/^["']+|["']+$/g, "") ?? "";
  if (!firstToken) return "";
  const base = firstToken.split("/").pop() || firstToken;
  return base.slice(0, 120);
}

function normalizeSsBindAddress(raw: string): string {
  let b = raw.trim();
  while (b.startsWith("[") && b.endsWith("]")) {
    b = b.slice(1, -1).trim();
  }
  const pct = b.indexOf("%");
  if (pct !== -1) {
    b = b.slice(0, pct).trim();
  }
  while (b.startsWith("[") && b.endsWith("]")) {
    b = b.slice(1, -1).trim();
  }
  return b;
}

/**
 * Parse `ss -tlnp` output into normalized `ListeningPort` entries.
 * Strips Linux interface zone suffixes (e.g. `%tailscale0`) and surrounding
 * IPv6 brackets (e.g. `[fd7a:...]` -> `fd7a:...`) so downstream URL formatting
 * never double-brackets IPv6 endpoints.
 */
export function parseListeningPorts(text: string): ListeningPort[] {
  const listeningPorts: ListeningPort[] = [];
  const seenPorts = new Set<string>();
  for (const line of text.split("\n")) {
    if (!line.startsWith("LISTEN")) continue;
    const cols = line.trim().split(/\s+/);
    if (cols.length < 5) continue;
    const localAddr = cols[3];
    const lastColon = localAddr.lastIndexOf(":");
    if (lastColon === -1) continue;
    const bind = normalizeSsBindAddress(localAddr.slice(0, lastColon));
    if (!bind) continue;
    const port = Number(localAddr.slice(lastColon + 1));
    if (!Number.isFinite(port) || port <= 0) continue;

    const rest = cols.slice(5).join(" ");
    const procMatch = /users:\(\("([^"]+)",pid=(\d+)/.exec(rest);
    const processName = procMatch
      ? sanitizeExecutableName(procMatch[1]) || procMatch[1]
      : null;
    const pid = procMatch ? Number(procMatch[2]) : null;
    const dedupeKey = `${bind}:${port}`;
    if (seenPorts.has(dedupeKey)) continue;
    seenPorts.add(dedupeKey);
    listeningPorts.push({ port, bind, process: processName, pid });
  }
  return listeningPorts;
}

/**
 * Identify Tundra HTTP server command lines (native `tundra` / `tundra-server`
 * binaries or the Python `tundra/terminal/strata.py serve` / `-m serve.server --engine tundra`
 * launcher) without matching vision sidecars (`tundra-vision`), probes, incidental
 * `/tundra/` config/model paths, or shell wrappers.
 */
export function isTundraServerCmdline(cmdline: string): boolean {
  const trimmed = cmdline.trim();
  if (!trimmed) return false;
  const argv0 = trimmed.split(/\s+/, 1)[0] ?? "";
  if (/(?:^|\/)?(?:awk|sh|zsh|bash)$/.test(argv0)) return false;
  if (/(?:^|\/)tundra-vision$/.test(argv0)) return false;
  if (/(?:^|\/)tundra-[a-z0-9._-]*tp-probe$/.test(argv0)) return false;
  if (/(?:^|\/)tundra-server$/.test(argv0)) return true;
  if (/(?:^|\/)tundra$/.test(argv0)) {
    return /(?:^|\s)(?:--serve|serve)(?:\s|$)/.test(trimmed);
  }
  if (!/(?:^|\/)[Pp]ython[0-9.]*$/.test(argv0)) return false;
  if (/--engine(?:\s+|=)strata(?:\s|$)/.test(trimmed)) return false;
  if (
    /(?:^|\s)\S*\/tundra\/terminal\/(?:strata|tundra)\.py(?:\s|$)/.test(
      trimmed,
    ) &&
    /(?:^|\s)serve(?:\s|$)/.test(trimmed)
  ) {
    return true;
  }
  if (!/(?:^|\s)serve\.server(?:\s|$)/.test(trimmed)) return false;
  return (
    argv0.includes("/tundra/") ||
    /--engine(?:\s+|=)tundra(?:\s|$)/.test(trimmed)
  );
}

function isTundraGpuProcess(procName: string, cmdline: string): boolean {
  const trimmedName = procName.trim().toLowerCase();
  const trimmedCmd = cmdline.trim();
  const argv0 = trimmedCmd.split(/\s+/, 1)[0]?.toLowerCase() ?? "";
  if (
    /(?:^|\/)tundra-vision$/.test(trimmedName) ||
    /(?:^|\/)tundra-vision$/.test(argv0) ||
    /(?:^|\/)tundra-[a-z0-9._-]*tp-probe$/.test(trimmedName) ||
    /(?:^|\/)tundra-[a-z0-9._-]*tp-probe$/.test(argv0)
  ) {
    return false;
  }
  if (isTundraServerCmdline(trimmedCmd)) return true;
  const isTundraBin = (s: string): boolean =>
    /(?:^|\/)tundra(?:-server|-(?!vision\b)[a-z0-9._-]+)?$/.test(s);
  return isTundraBin(trimmedName) || isTundraBin(argv0);
}

function extractExplicitProcessPort(cmdline: string): number | null {
  const m = /(?:^|\s)--port[=\s]+(\d+)(?:\s|$)/.exec(cmdline);
  if (!m) return null;
  const p = Number(m[1]);
  return Number.isInteger(p) && p >= 1 && p <= 65535 ? p : null;
}

/**
 * Identify Strata HTTP server command lines (native `strata` / `strata-server`
 * binaries or the Python `-m serve.server --engine strata` launcher) without
 * matching helper watchers, control runtimes, benchmark scripts, or shell wrappers.
 */
export function isStrataServerCmdline(cmdline: string): boolean {
  const trimmed = cmdline.trim();
  if (!trimmed) return false;
  const argv0 = trimmed.split(/\s+/, 1)[0] ?? "";
  if (/(?:^|\/)?(?:awk|sh|zsh|bash)$/.test(argv0)) return false;
  if (trimmed.includes("/Strata.app/Contents/")) return true;
  if (/(?:^|\/)strata(?:-server)?$/.test(argv0)) return true;
  if (!/(?:^|\/)[Pp]ython[0-9.]*$/.test(argv0)) return false;
  if (!/(?:^|\s)serve\.server(?:\s|$)/.test(trimmed)) return false;
  return (
    argv0.includes("/strata/") ||
    /--engine(?:\s+|=)strata(?:\s|$)/.test(trimmed)
  );
}

function parseOptionalNumber(raw: string | undefined): number | null {
  if (!raw) return null;
  const s = raw.trim();
  if (
    !s ||
    s === "[N/A]" ||
    s === "N/A" ||
    s.toLowerCase().includes("not supported")
  ) {
    return null;
  }
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

function decodeThrottleMask(raw: string | undefined): string[] {
  if (!raw) return [];
  const s = raw.trim();
  if (!s || s === "[N/A]" || s === "N/A") return [];
  let mask: bigint;
  try {
    mask = BigInt(s);
  } catch {
    return [];
  }
  if (mask === 0n) return [];
  const flags: [bigint, string][] = [
    [0x1n, "gpu_idle"],
    [0x2n, "applications_clocks_setting"],
    [0x4n, "sw_power_cap"],
    [0x8n, "hw_slowdown"],
    [0x10n, "sync_boost"],
    [0x20n, "sw_thermal_slowdown"],
    [0x40n, "hw_thermal_slowdown"],
    [0x80n, "hw_power_brake_slowdown"],
    [0x100n, "display_clock_setting"],
  ];
  const reasons: string[] = [];
  for (const [bit, label] of flags) {
    if ((mask & bit) !== 0n) reasons.push(label);
  }
  return reasons;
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

function ipToSubnet24(ip: string | null): string | null {
  if (!ip) return null;
  const parts = ip.split(".");
  if (parts.length !== 4) return null;
  return `${parts[0]}.${parts[1]}.${parts[2]}.0/24`;
}

function classifyIface(
  name: string,
  rdmaNetdevs: Set<string>,
): NetworkInterface["kind"] {
  if (rdmaNetdevs.has(name)) return "roce";
  if (name === "lo" || name === "ring0") return "loopback";
  if (name.startsWith("tailscale")) return "tailscale";
  if (name.startsWith("wl")) return "wifi";
  if (
    name.startsWith("docker") ||
    name.startsWith("br-") ||
    name.startsWith("veth") ||
    name.startsWith("virbr")
  ) {
    return "virtual";
  }
  if (name.startsWith("en") || name.startsWith("eth")) return "ethernet";
  return "other";
}

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

const GiB = 1024 ** 3;
const AMD_APU_VRAM_THRESHOLD_BYTES = 2 * GiB;

const KNOWN_AMD_PCI_DEVICE_NAMES: Record<string, string> = {
  "0x7551": "AMD Radeon AI PRO R9700",
  "0x1586": "AMD Radeon 8060S",
};

function resolveAmdGpuName(
  rawDevId: string | undefined,
  rawProductName: string | undefined,
): string {
  const devId = (rawDevId ?? "").trim().toLowerCase();
  if (devId && KNOWN_AMD_PCI_DEVICE_NAMES[devId]) {
    return KNOWN_AMD_PCI_DEVICE_NAMES[devId];
  }
  const prod = (rawProductName ?? "").trim();
  if (prod) return prod;
  return devId ? `AMD Radeon GPU (${devId})` : "AMD Radeon GPU";
}

function shortAmdGpuLabel(name: string): string {
  const trimmed = name.trim();
  if (/^AMD\s+Radeon\s+AI\s+PRO\s+/i.test(trimmed)) {
    return trimmed.replace(/^AMD\s+Radeon\s+AI\s+PRO\s+/i, "");
  }
  return trimmed.replace(/^AMD\s+/i, "");
}

function parseAmdClockMhz(raw: string | undefined): number | null {
  if (!raw) return null;
  const s = raw.trim();
  if (!s) return null;
  const mhzMatch = /(\d+(?:\.\d+)?)\s*mhz/i.exec(s);
  if (mhzMatch) {
    const n = Number(mhzMatch[1]);
    return Number.isFinite(n) && n >= 0 ? Math.round(n) : null;
  }
  const bare = Number(s);
  return Number.isFinite(bare) && bare >= 0 ? Math.round(bare) : null;
}

function parseMilliTempC(raw: string | undefined): number | null {
  const n = parseOptionalNumber(raw);
  if (n === null) return null;
  const c = round1(n / 1000);
  return c >= -20 && c <= 150 ? c : null;
}

export interface AmdGpuParseResult {
  gpu: GpuMetrics;
  hasUnifiedApu: boolean;
  totalGpuMemUsedBytes: number;
  apuSharedMemUsedBytes: number;
  fans: FanSensor[];
}

/**
 * Parse zero-sudo AMD `amdgpu` DRM + per-card `hwmon` sysfs lines from the
 * `===AMD_GPU===` section into aggregated & per-device `GpuMetrics`.
 *
 * Line format:
 * `AMDGPU|<cardName>|<devId>|<productName>|<busyPct>|<vramUsed>|<vramTotal>|<gttUsed>|<gttTotal>|<sclkActive>|<temp1MilliC>|<temp2MilliC>|<powerMicroW>|<fanRpm>[|<sclkMax>|<powerCapMicroW>[|<perfLevel>]]`
 */
export function parseAmdGpuSection(
  text: string,
  processes: GpuProcess[] = [],
): AmdGpuParseResult | null {
  const lines = text
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => l.startsWith("AMDGPU|"));
  if (lines.length === 0) return null;

  const devices: GpuDeviceMetrics[] = [];
  const fans: FanSensor[] = [];
  let hasUnifiedApu = false;
  let totalGpuMemUsedBytes = 0;
  let apuSharedMemUsedBytes = 0;

  for (let i = 0; i < lines.length; i++) {
    const parts = lines[i].split("|");
    if (parts.length < 10) continue;

    const cardName = (parts[1] ?? "").trim() || `card${i}`;
    const devId = (parts[2] ?? "").trim();
    const productName = (parts[3] ?? "").trim();
    const name = resolveAmdGpuName(devId, productName);

    const rawBusy = parseOptionalNumber(parts[4]);
    const rawUtilPct =
      rawBusy !== null
        ? round1(Math.max(0, Math.min(100, rawBusy)))
        : null;

    const vramUsed = parseOptionalNumber(parts[5]);
    const vramTotal = parseOptionalNumber(parts[6]);
    const gttUsed = parseOptionalNumber(parts[7]);
    const gttTotal = parseOptionalNumber(parts[8]);

    const smClockMhz = parseAmdClockMhz(parts[9]);
    const t1 = parseMilliTempC(parts[10]);
    const t2 = parseMilliTempC(parts[11]);
    const tempC =
      t1 !== null && (t1 > 0 || t2 === null || t2 <= 0) ? t1 : t2;

    const rawPowerUw = parseOptionalNumber(parts[12]);
    const powerW =
      rawPowerUw !== null && rawPowerUw >= 0
        ? round1(rawPowerUw / 1_000_000)
        : null;

    const rawFanRpm = parseOptionalNumber(parts[13]);
    if (rawFanRpm !== null && rawFanRpm >= 0) {
      fans.push({
        name: `${cardName}:fan1`,
        label: `${shortAmdGpuLabel(name)} Fan`,
        rpm: Math.round(rawFanRpm),
      });
    }

    const maxSmClockMhz = parseAmdClockMhz(parts[14]);
    const rawPowerCapUw = parseOptionalNumber(parts[15]);
    const powerLimitW =
      rawPowerCapUw !== null && rawPowerCapUw > 0
        ? round1(rawPowerCapUw / 1_000_000)
        : null;
    const perfLevel = (parts[16] ?? "").trim().toLowerCase();

    const isApuShared =
      vramTotal !== null &&
      vramTotal <= AMD_APU_VRAM_THRESHOLD_BYTES &&
      gttTotal !== null &&
      gttTotal > AMD_APU_VRAM_THRESHOLD_BYTES;
    if (isApuShared) {
      hasUnifiedApu = true;
    }

    // On AMD integrated APUs (e.g., Strix Halo 0x1586), forcing DPM performance
    // level to "high" with resident KFD/ROCm contexts defeats power-gating and
    // permanently pegs sysfs gpu_busy_percent at 100% even while idle (matching
    // amd-smi reporting USAGE: N/A). Report that pegged reading as null so it
    // does not mask real utilization on discrete GPUs or mark idle nodes busy.
    const utilPct =
      isApuShared &&
      perfLevel === "high" &&
      rawUtilPct !== null &&
      rawUtilPct >= 99
        ? null
        : rawUtilPct;

    const cardTotalMemUsed =
      (vramUsed !== null && vramUsed >= 0 ? vramUsed : 0) +
      (gttUsed !== null && gttUsed >= 0 ? gttUsed : 0);
    totalGpuMemUsedBytes += cardTotalMemUsed;

    let devMemUsedBytes: number | null;
    let devMemTotalBytes: number | null;
    if (isApuShared) {
      devMemUsedBytes =
        vramUsed !== null || gttUsed !== null
          ? Math.max(0, (vramUsed ?? 0) + (gttUsed ?? 0))
          : null;
      devMemTotalBytes = gttTotal;
      if (devMemUsedBytes !== null) {
        apuSharedMemUsedBytes += devMemUsedBytes;
      }
    } else {
      devMemUsedBytes =
        vramUsed !== null && vramUsed >= 0 ? vramUsed : null;
      devMemTotalBytes =
        vramTotal !== null && vramTotal >= 0 ? vramTotal : null;
    }

    const devMemFreeBytes =
      devMemTotalBytes !== null && devMemUsedBytes !== null
        ? Math.max(0, devMemTotalBytes - devMemUsedBytes)
        : null;
    const memUtilPct =
      devMemTotalBytes !== null &&
      devMemTotalBytes > 0 &&
      devMemUsedBytes !== null
        ? round1(Math.min(100, (devMemUsedBytes / devMemTotalBytes) * 100))
        : null;

    devices.push({
      index: devices.length,
      uuid: cardName,
      name,
      unifiedMemory: isApuShared,
      utilPct,
      memUtilPct,
      tempC,
      powerW,
      powerLimitW,
      smClockMhz,
      maxSmClockMhz,
      graphicsClockMhz: smClockMhz,
      pstate: null,
      throttling: false,
      throttleReasons: [],
      vramTotalBytes: devMemTotalBytes,
      vramUsedBytes: devMemUsedBytes,
      vramFreeBytes: devMemFreeBytes,
      pcie: null,
    });
  }

  if (devices.length === 0) return null;

  const maxOf = (vals: Array<number | null>): number | null => {
    const nums = vals.filter((v): v is number => v !== null);
    return nums.length > 0 ? Math.max(...nums) : null;
  };
  const sumOf = (vals: Array<number | null>): number | null => {
    const nums = vals.filter((v): v is number => v !== null);
    return nums.length > 0 ? nums.reduce((a, b) => a + b, 0) : null;
  };

  const uniqueNames = Array.from(
    new Set(devices.map((d) => d.name).filter((n): n is string => Boolean(n))),
  );
  const aggName =
    devices.length === 1
      ? devices[0].name
      : uniqueNames.length === 1
        ? `${devices.length}x ${uniqueNames[0]}`
        : uniqueNames.length > 1
          ? uniqueNames.map(shortAmdGpuLabel).join(" + ")
          : null;

  const aggPowerW = sumOf(devices.map((d) => d.powerW));
  const aggPowerLimitW = sumOf(devices.map((d) => d.powerLimitW));
  const aggVramUsedBytes = sumOf(devices.map((d) => d.vramUsedBytes));
  const aggVramTotalBytes = sumOf(devices.map((d) => d.vramTotalBytes));
  const aggVramFreeBytes =
    aggVramTotalBytes !== null && aggVramUsedBytes !== null
      ? Math.max(0, aggVramTotalBytes - aggVramUsedBytes)
      : null;
  const aggMemUtilPct =
    aggVramTotalBytes !== null &&
    aggVramTotalBytes > 0 &&
    aggVramUsedBytes !== null
      ? round1(Math.min(100, (aggVramUsedBytes / aggVramTotalBytes) * 100))
      : null;

  const gpu: GpuMetrics = {
    name: aggName,
    utilPct: maxOf(devices.map((d) => d.utilPct)),
    memUtilPct: aggMemUtilPct,
    tempC: maxOf(devices.map((d) => d.tempC)),
    powerW: aggPowerW !== null ? round1(aggPowerW) : null,
    powerAvgW: aggPowerW !== null ? round1(aggPowerW) : null,
    powerLimitW: aggPowerLimitW !== null ? round1(aggPowerLimitW) : null,
    smClockMhz: maxOf(devices.map((d) => d.smClockMhz)),
    maxSmClockMhz: maxOf(devices.map((d) => d.maxSmClockMhz)),
    graphicsClockMhz: maxOf(devices.map((d) => d.graphicsClockMhz)),
    pstate: null,
    throttleReasons: [],
    throttling: false,
    pcie: null,
    vramTotalBytes: aggVramTotalBytes,
    vramUsedBytes: aggVramUsedBytes,
    vramFreeBytes: aggVramFreeBytes,
    devices,
    processes,
  };

  return {
    gpu,
    hasUnifiedApu,
    totalGpuMemUsedBytes: Math.round(totalGpuMemUsedBytes),
    apuSharedMemUsedBytes: Math.round(apuSharedMemUsedBytes),
    fans,
  };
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

const DGX_OFFLINE_FAIL_THRESHOLD = 3;

export type DgxExecKind =
  | "core"
  | "slow"
  | "storage-local"
  | "storage-network";

export type DgxExecFn = (
  script: string,
  timeoutMs: number,
  kind: DgxExecKind,
  signal?: AbortSignal,
) => Promise<SshExecResult>;

interface LinuxMountinfoParsed {
  majorMinorByMount: Map<string, string>;
  networkMounts: Array<{
    mount: string;
    fsType: string;
    source: string;
    identity: string;
    majorMinor: string;
  }>;
  parsedLines: number;
}

interface LinuxStorageCache {
  localVolumes: StorageVolume[];
  localObservedAt: number | null;
  localSeq: number;
  localStatus: StorageObservationMeta["localStatus"];
  localLastAttemptAt: number;
  localLastSuccessAt: number;
  consecutiveLocalFailures: number;
  hasDetectedNetworkMounts: boolean;
  detectedNetworkMountCount: number;
  /** Maps raw unredacted mount path -> full mount identity (mountId + major:minor + fsType + rawSource). */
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

function emptyLinuxStorageCache(): LinuxStorageCache {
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

function unescapeMountinfoField(raw: string): string {
  return raw.replace(/\\([0-7]{3})/g, (_m, oct: string) =>
    String.fromCharCode(Number.parseInt(oct, 8)),
  );
}

function isExcludedLinuxMount(mount: string): boolean {
  return (
    mount === "/boot" ||
    mount.startsWith("/boot/") ||
    mount === "/snap" ||
    mount.startsWith("/snap/") ||
    mount === "/run" ||
    mount.startsWith("/run/") ||
    mount === "/sys" ||
    mount.startsWith("/sys/") ||
    mount === "/proc" ||
    mount.startsWith("/proc/") ||
    mount === "/dev" ||
    mount.startsWith("/dev/") ||
    mount.startsWith("/var/lib/docker/") ||
    mount.startsWith("/var/lib/containerd/")
  );
}

/**
 * Parse `/proc/self/mountinfo` to map local mounts to their kernel `major:minor`
 * device identity and detect whether any network filesystems are mounted.
 */
export function parseLinuxMountinfo(text: string): LinuxMountinfoParsed {
  const majorMinorByMount = new Map<string, string>();
  const networkMounts: LinuxMountinfoParsed["networkMounts"] = [];
  let parsedLines = 0;

  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line) continue;
    const fields = line.split(" ");
    if (fields.length < 10) continue;
    const mountId = fields[0];
    const majorMinor = fields[2];
    const mountPoint = unescapeMountinfoField(fields[4]);
    const dashIdx = fields.indexOf("-", 6);
    if (dashIdx === -1 || dashIdx + 2 >= fields.length) continue;
    const fsType = fields[dashIdx + 1];
    const source = unescapeMountinfoField(fields[dashIdx + 2]);
    parsedLines += 1;

    if (!mountPoint.startsWith("/") || isExcludedLinuxMount(mountPoint)) {
      continue;
    }

    const classified = classifyMount(source, fsType);
    if (classified.scope === "network") {
      networkMounts.push({
        mount: mountPoint,
        fsType,
        source: classified.sanitizedDevice,
        identity: `${mountId}|${majorMinor}|${fsType}|${source}`,
        majorMinor,
      });
    } else if (/^\d+:\d+$/.test(majorMinor)) {
      majorMinorByMount.set(mountPoint, majorMinor);
    }
  }

  return { majorMinorByMount, networkMounts, parsedLines };
}

const DF_POSIX_WITH_TYPE_RE =
  /^(.*?)\s+(\S+)\s+(\d+)\s+(-?\d+)\s+(-?\d+)\s+(?:\d+%|-\s*)\s+(\/.*)$/;

/**
 * Parse POSIX `df -kP -T` output safely even when source or mount paths contain spaces,
 * or when GNU `df` reports negative signed available blocks due to reserved space.
 * Deduplicates strictly by ORIGINAL unredacted mount path before display redaction.
 */
export function parseLinuxDfOutput(
  text: string,
  expectedScope: "local" | "network",
  majorMinorByMount?: ReadonlyMap<string, string>,
): {
  volumes: StorageVolume[];
  rawMounts: string[];
  sawHeader: boolean;
  unparsedLines: number;
} {
  const volumes: StorageVolume[] = [];
  const rawMounts: string[] = [];
  const seenRawMount = new Set<string>();
  let sawHeader = false;
  let unparsedLines = 0;

  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line) continue;
    if (/^Filesystem\b/i.test(line)) {
      sawHeader = true;
      continue;
    }
    const match = DF_POSIX_WITH_TYPE_RE.exec(line);
    if (!match) {
      // Tolerate localized df header line (e.g. German "Dateisystem ...") as header if first line
      if (!sawHeader && volumes.length === 0 && !line.startsWith("/")) {
        sawHeader = true;
        continue;
      }
      unparsedLines += 1;
      continue;
    }
    const rawDevice = match[1].trim();
    const fsType = match[2].trim() || null;
    const totalK = Number(match[3]);
    const usedK = Number(match[4]);
    const availK = Number(match[5]);
    const rawMount = match[6].trim();

    if (!rawMount || isExcludedLinuxMount(rawMount)) {
      continue;
    }

    const classified = classifyMount(rawDevice, fsType);
    if (classified.scope !== expectedScope) {
      continue;
    }

    if (seenRawMount.has(rawMount)) {
      continue;
    }
    const safeMount = redactMountForDisplay(rawMount);
    if (!safeMount) {
      continue;
    }

    const totalBytes = totalK * 1024;
    const usedBytes = Math.max(0, usedK * 1024);
    const availBytes = Math.max(0, availK * 1024);
    if (!Number.isFinite(totalBytes) || totalBytes <= 0) {
      continue;
    }
    seenRawMount.add(rawMount);

    let fsId: string;
    if (expectedScope === "local") {
      const majorMinor = majorMinorByMount?.get(rawMount);
      fsId = majorMinor
        ? makeOpaqueFsId(`linux:${majorMinor}`)
        : makeOpaqueFsId(`linux-dev:${classified.sanitizedDevice}:${rawMount}`);
    } else {
      fsId = makeOpaqueFsId(
        `net:${classified.poolLabel ?? classified.sanitizedDevice}:${rawMount}`,
      );
    }
    const volumeId = makeOpaqueFsId(`vol:${expectedScope}:${fsId}:${rawMount}`);

    rawMounts.push(rawMount);
    volumes.push({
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
    });
  }

  return { volumes, rawMounts, sawHeader, unparsedLines };
}

export class DgxCollector implements NodeCollector {
  private config: NodeConfig;
  private configGen = 0;
  private engineProbe: EngineProbe;
  private customExec?: DgxExecFn;
  private backoff = new HostBackoff();
  private consecutivePollFailures = 0;
  private hasEverSucceeded = false;
  private sampleSeq = 0;
  private prevCpu: PrevCpuStat | null = null;
  private prevNet: PrevNetCounters | null = null;
  private prevDisk: PrevDiskCounters | null = null;
  private prevRdma: PrevRdmaCounters | null = null;
  private slowCache: SlowCache = emptySlowCache();
  private slowLastAttemptAt = 0;
  private slowLastSuccessAt = 0;
  private consecutiveSlowFailures = 0;
  private storageCache: LinuxStorageCache = emptyLinuxStorageCache();
  private lastSnapshot: NodeSnapshot;
  private disposed = false;

  // Single-flight background refreshes + cancellation controllers (M4)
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
    customExec?: DgxExecFn,
  ) {
    this.config = structuredClone(config);
    this.engineProbe = engineProbe;
    this.customExec = customExec;
    this.lastSnapshot = this.makeInitialSnapshot(this.config);
  }

  get nodeId(): string {
    return this.config.id;
  }

  private isLocalConfig(cfg: NodeConfig): boolean {
    return Boolean(cfg.isLocal || cfg.connection === "local");
  }

  private abortAllInFlight(): void {
    if (this.coreAbort) {
      this.coreAbort.abort();
      this.coreAbort = null;
    }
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
      this.abortAllInFlight();
      this.backoff = new HostBackoff();
      this.consecutivePollFailures = 0;
      this.hasEverSucceeded = false;
      this.prevCpu = null;
      this.prevNet = null;
      this.prevDisk = null;
      this.prevRdma = null;
      this.slowCache = emptySlowCache();
      this.slowLastAttemptAt = 0;
      this.slowLastSuccessAt = 0;
      this.consecutiveSlowFailures = 0;
      this.storageCache = emptyLinuxStorageCache();
      this.lastSnapshot = this.makeInitialSnapshot(nextCfg);
    } else {
      this.lastSnapshot = {
        ...this.lastSnapshot,
        name: nextCfg.name,
        host: nextCfg.host,
        platform: nextCfg.platform,
        ...(nextCfg.platform === "lucebox"
          ? { webUiUrl: this.resolveLuceboxWebUiUrl(nextCfg) }
          : { webUiUrl: null }),
      };
    }
  }

  getLastSnapshot(): NodeSnapshot {
    return this.lastSnapshot;
  }

  dispose(): void {
    this.disposed = true;
    this.configGen += 1;
    this.abortAllInFlight();
    this.slowCache = emptySlowCache();
    this.slowLastAttemptAt = 0;
    this.slowLastSuccessAt = 0;
    this.consecutiveSlowFailures = 0;
    this.storageCache = emptyLinuxStorageCache();
  }

  private execScript(
    cfg: NodeConfig,
    script: string,
    timeoutMs: number,
    kind: DgxExecKind,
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

  private resolveLuceboxWebUiUrl(
    cfg: NodeConfig,
    displayHost?: string | null,
  ): string | null {
    if (cfg.platform !== "lucebox") return null;
    const rawHost = (
      displayHost ??
      cfg.lanIp ??
      cfg.tailscaleIp ??
      cfg.host
    ).trim();
    if (!rawHost) return null;
    const port = cfg.webUiPort ?? DEFAULT_LUCEBOX_WEBUI_PORT;
    let hostPart: string;
    try {
      hostPart = formatHostForUrl(rawHost);
    } catch {
      hostPart =
        rawHost.includes(":") && !rawHost.startsWith("[")
          ? `[${rawHost}]`
          : rawHost;
    }
    return `http://${hostPart}:${port}`;
  }

  private makeInitialSnapshot(cfg: NodeConfig): NodeSnapshot {
    const webUiUrl = this.resolveLuceboxWebUiUrl(cfg);
    return {
      id: cfg.id,
      name: cfg.name,
      platform: cfg.platform,
      host: cfg.host,
      ...(webUiUrl !== null ? { webUiUrl } : {}),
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
      staticInfo: {
        hostname: cfg.name,
        os: null,
        kernel: null,
        arch: null,
        chipLabel:
          cfg.platform === "dgx-spark"
            ? "GB10"
            : cfg.platform === "lucebox"
              ? "LuceBox"
              : "NVIDIA GPU",
        cpuModel: null,
        cpuCores: null,
        gpuModel: null,
        driverVersion: null,
        cudaVersion: null,
        lanIp: cfg.lanIp ?? null,
        tailscaleIp: cfg.tailscaleIp ?? null,
        ringIp: cfg.ringIp ?? null,
        totalMemoryBytes: null,
      },
      gpu: null,
      memory: null,
      cpu: null,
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
    };
  }

  /**
   * Decoupled single-flight background refresh for slow discovery (static info,
   * IP addresses, links, Docker containers, listening ports) so failed core polls
   * never leave overlapping slow SSH tasks running (M4).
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
        // but track failures so stale readiness expires after 60s (P2-7).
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
    return {
      localObservedAt: this.storageCache.localObservedAt,
      localSeq: this.storageCache.localSeq,
      localStatus: this.storageCache.localStatus,
      networkObservedAt: this.storageCache.networkObservedAt,
      networkSeq: this.storageCache.networkSeq,
      networkStatus: this.storageCache.networkStatus,
    };
  }

  private parseLocalStoragePoll(stdout: string, now: number): void {
    const sections = splitSections(stdout);
    const mountinfoText = sections.get("MOUNTINFO") ?? "";
    const dfLocalText = sections.get("DF_LOCAL") ?? "";
    const dfRcRaw = (sections.get("DF_LOCAL_RC") ?? "").trim();
    const dfRc = dfRcRaw ? Number(dfRcRaw) : 0;

    const mountinfo = parseLinuxMountinfo(mountinfoText);
    if (mountinfo.parsedLines > 0) {
      const nextAuthorized = new Map<string, string>();
      for (const m of mountinfo.networkMounts) {
        nextAuthorized.set(m.mount, m.identity);
      }
      const prevAuthorized = this.storageCache.authorizedNetworkMounts;
      const membershipChanged = !mapsEqual(nextAuthorized, prevAuthorized);
      this.storageCache.hasDetectedNetworkMounts = nextAuthorized.size > 0;
      this.storageCache.detectedNetworkMountCount = nextAuthorized.size;

      if (membershipChanged) {
        this.storageCache.netInventoryGen += 1;
        this.storageCache.authorizedNetworkMounts = nextAuthorized;
        // Abort any in-flight network job authorized by the superseded mount inventory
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
          // Schedule immediate fresh network observation for changed/replaced mount set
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

    const parsed = parseLinuxDfOutput(
      dfLocalText,
      "local",
      mountinfo.majorMinorByMount,
    );

    if (parsed.volumes.length > 0 || (parsed.sawHeader && dfRc === 0)) {
      const isPartial =
        (Number.isFinite(dfRc) && dfRc !== 0) || parsed.unparsedLines > 0;
      this.storageCache.localVolumes = parsed.volumes;
      this.storageCache.localObservedAt = now;
      this.storageCache.localLastSuccessAt = now;
      this.storageCache.localSeq += 1;
      this.storageCache.localStatus = isPartial ? "partial" : "ok";
      this.storageCache.consecutiveLocalFailures = 0;
    } else {
      // Failed/empty df output: hold localSeq unchanged and mark unavailable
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

    const parsed = parseLinuxDfOutput(dfNetText, "network");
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
        // Keep usable partial rows, but advance backoff until a complete inventory succeeds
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
   * Strictly local (`df -l`) + `/proc/self/mountinfo` so hung NAS mounts can never stall it.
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
      LINUX_LOCAL_STORAGE_SCRIPT,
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
   * Launched ONLY when `/proc/self/mountinfo` reports mounted network filesystems.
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
      LINUX_NETWORK_STORAGE_SCRIPT,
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
    const pollStartMs = Date.now();

    if (!this.backoff.canAttempt(pollStartMs)) {
      return this.lastSnapshot;
    }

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

    // After an attempt that never connected, try only the core poll until it gets through
    const unreachable = this.backoff.isUnreachable();
    if (!unreachable) {
      if (needSlow) this.triggerSlowRefresh(cfg, gen);
      if (needLocalStorage) this.triggerLocalStorageRefresh(cfg, gen);
      if (needNetStorage) this.triggerNetStorageRefresh(cfg, gen);
    }

    const coreCtrl = new AbortController();
    this.coreAbort = coreCtrl;

    try {
      const fastRes = await this.execScript(
        cfg,
        FAST_POLL_SCRIPT,
        CORE_POLL_TIMEOUT_MS,
        "core",
        coreCtrl.signal,
      );

      if (this.coreAbort === coreCtrl) {
        this.coreAbort = null;
      }

      // Discard stale results if disposed or config changed mid-flight (H11)
      if (this.disposed || this.configGen !== gen) {
        return this.lastSnapshot;
      }

      if (unreachable) {
        if (needSlow) this.triggerSlowRefresh(cfg, gen);
        if (needLocalStorage) this.triggerLocalStorageRefresh(cfg, gen);
        if (needNetStorage) this.triggerNetStorageRefresh(cfg, gen);
      }

      const sampleTs = Date.now();
      const sections = splitSections(fastRes.stdout);
      const unavailable: UnavailableMetric[] = [];

      // 1. Parse GPU + Compute Apps (raw cmdline kept strictly internal — M10)
      const procMetaByPid = this.parseGpuProcArgs(
        sections.get("GPU_PROC_ARGS") ?? "",
      );
      const gpuProcesses = this.parseGpuApps(sections.get("GPU_APPS") ?? "");
      const nvidiaGpu = this.parseGpu(
        cfg,
        sections.get("GPU") ?? "",
        gpuProcesses,
        unavailable,
      );
      let gpu = nvidiaGpu;
      let amdGpuInfo: AmdGpuParseResult | null = null;
      if (!gpu) {
        amdGpuInfo = parseAmdGpuSection(
          sections.get("AMD_GPU") ?? "",
          gpuProcesses,
        );
        if (amdGpuInfo) {
          gpu = amdGpuInfo.gpu;
        }
      }
      // Strictly parser-evidenced source (never inferred from platform alone)
      const collectorSource: NodeCollectorSource = nvidiaGpu
        ? "nvidia-smi"
        : amdGpuInfo
          ? "amdgpu-sysfs"
          : "unknown";

      // 2. Parse Memory (unified on GB10 and Strix Halo / AMD APU)
      const memory = this.parseMemory(
        cfg,
        sections.get("MEMINFO") ?? "",
        gpuProcesses,
        amdGpuInfo,
      );

      // 3. Parse CPU + Load + Uptime
      const { cpu, nextCpuStat } = this.parseCpu(
        sections.get("STAT") ?? "",
        sections.get("LOAD") ?? "",
      );
      const uptimeSec = this.parseUptime(sections.get("UPTIME") ?? "");

      // 4. Parse Thermals & Fans (hwmon)
      const thermals = this.parseHwmon(sections.get("HWMON") ?? "");
      if (
        amdGpuInfo &&
        amdGpuInfo.fans.length > 0 &&
        !thermals.fans.some((f) => /gpu/i.test(f.label))
      ) {
        thermals.fans.push(...amdGpuInfo.fans);
      }
      if (cpu && thermals.maxSocTempC !== null) {
        cpu.tempC = thermals.maxSocTempC;
      }

      // 5. Storage (from isolated local/network jobs with independent expiry) & Disk IO
      if (
        this.storageCache.localLastSuccessAt > 0 &&
        sampleTs - this.storageCache.localLastSuccessAt >
          LOCAL_STORAGE_MAX_AGE_MS
      ) {
        this.storageCache.localVolumes = [];
        this.storageCache.localStatus = "unavailable";
      }
      if (
        this.storageCache.netLastSuccessAt > 0 &&
        sampleTs - this.storageCache.netLastSuccessAt > NET_STORAGE_MAX_AGE_MS
      ) {
        this.storageCache.networkVolumesByRawMount.clear();
        this.storageCache.networkVolumes = [];
        this.storageCache.networkStatus = this.storageCache
          .hasDetectedNetworkMounts
          ? "unavailable"
          : "none";
      }
      const storage: StorageVolume[] = [
        ...this.storageCache.localVolumes,
        ...this.storageCache.networkVolumes,
      ];
      const storageObservation = this.buildStorageObservation();
      const { diskIo, nextDisk } = this.parseDiskStats(
        sections.get("DISKSTATS") ?? "",
        sampleTs,
      );

      // 6. Parse Network & RDMA (preserving null counters on unreadable reads — L2)
      const { rates: netRates, nextNet } = this.parseNetDev(
        sections.get("NETDEV") ?? "",
        sampleTs,
      );
      const { ports: rdma, nextRdma } = this.parseRdma(
        sections.get("RDMA") ?? "",
        netRates,
        sampleTs,
      );
      const rdmaNetdevs = new Set(
        rdma.map((r) => r.netdev).filter((n): n is string => Boolean(n)),
      );
      const network = this.buildNetworkInterfaces(netRates, rdmaNetdevs);

      // Expire stale slow-discovery state (Docker readiness, containers, listening ports,
      // auto-detected IPs) after 60s without a successful slow poll.
      const slowExpired =
        this.slowLastSuccessAt > 0 &&
        sampleTs - this.slowLastSuccessAt > SLOW_DISCOVERY_MAX_AGE_MS;
      if (slowExpired) {
        this.slowCache.dockerStatus = null;
        this.slowCache.containers = [];
        this.slowCache.rawContainers = [];
        this.slowCache.listeningPorts = [];
        this.slowCache.portCmdlineByPid = new Map();
        this.slowCache.ipByIface = new Map();
      }

      // 7. Static info merge (prioritize explicitly configured IPs over auto-detected)
      const lanIp = slowExpired
        ? (cfg.lanIp ?? null)
        : (cfg.lanIp ?? this.findLanIp() ?? this.lastSnapshot.staticInfo.lanIp);
      const tailscaleIp = slowExpired
        ? (cfg.tailscaleIp ?? null)
        : (cfg.tailscaleIp ??
          this.slowCache.ipByIface.get("tailscale0") ??
          this.lastSnapshot.staticInfo.tailscaleIp);
      const ringIp = slowExpired
        ? (cfg.ringIp ?? null)
        : (cfg.ringIp ??
          this.slowCache.ipByIface.get("ring0") ??
          this.lastSnapshot.staticInfo.ringIp);

      const gpuModel = gpu?.name ?? this.lastSnapshot.staticInfo.gpuModel;
      const chipLabel =
        gpuModel && gpuModel.includes("GB10")
          ? "GB10"
          : gpuModel
            ? gpuModel.replace(/^NVIDIA\s+/i, "")
            : cfg.platform === "dgx-spark"
              ? "GB10"
              : cfg.platform === "lucebox"
                ? "LuceBox"
                : "Linux GPU";

      const staticInfo: NodeStaticInfo = {
        hostname: this.slowCache.staticInfo.hostname ?? cfg.name,
        os: this.slowCache.staticInfo.os ?? this.lastSnapshot.staticInfo.os,
        kernel:
          this.slowCache.staticInfo.kernel ?? this.lastSnapshot.staticInfo.kernel,
        arch: this.slowCache.staticInfo.arch ?? this.lastSnapshot.staticInfo.arch,
        chipLabel,
        cpuModel:
          this.slowCache.staticInfo.cpuModel ??
          this.lastSnapshot.staticInfo.cpuModel,
        cpuCores:
          this.slowCache.staticInfo.cpuCores ??
          this.lastSnapshot.staticInfo.cpuCores,
        gpuModel,
        driverVersion:
          this.slowCache.staticInfo.driverVersion ??
          this.lastSnapshot.staticInfo.driverVersion,
        cudaVersion:
          this.slowCache.staticInfo.cudaVersion ??
          this.lastSnapshot.staticInfo.cudaVersion,
        lanIp,
        tailscaleIp,
        ringIp,
        totalMemoryBytes:
          memory?.totalBytes ?? this.lastSnapshot.staticInfo.totalMemoryBytes,
      };

      if (cpu) {
        cpu.cores = staticInfo.cpuCores;
        cpu.model = staticInfo.cpuModel;
      }

      // 8. Probe HTTP inference engines + detect process/container followers & sidecars
      // Uses internal rawContainers + procMetaByPid without exposing raw cmdlines to UI
      const directHost = this.isLocalConfig(cfg)
        ? "127.0.0.1"
        : (lanIp ?? tailscaleIp ?? null);
      const reachableHost = lanIp ?? tailscaleIp ?? cfg.host;

      let httpEngines: EngineSnapshot[] = [];
      try {
        httpEngines = await this.engineProbe.probeNodeEngines(
          cfg,
          directHost,
          this.slowCache.listeningPorts,
          this.slowCache.rawContainers,
          reachableHost,
        );
      } catch {
        httpEngines = [];
      }

      // Re-check disposal / config generation after engine probing (H11)
      if (this.disposed || this.configGen !== gen) {
        return this.lastSnapshot;
      }

      const { engines, role, clusterGroup, tpSize } =
        this.detectFollowerAndSidecars(
          cfg,
          httpEngines,
          this.slowCache.rawContainers,
          gpuProcesses,
          procMetaByPid,
          reachableHost,
        );

      const publishedAt = Date.now();
      const pollLatencyMs = Math.max(1, publishedAt - pollStartMs);
      const nextSeq = this.sampleSeq + 1;
      const webUiUrl = this.resolveLuceboxWebUiUrl(cfg, reachableHost);

      const snapshot: NodeSnapshot = {
        id: cfg.id,
        name: cfg.name,
        platform: cfg.platform,
        host: cfg.host,
        ...(webUiUrl !== null ? { webUiUrl } : {}),
        status: "online",
        role,
        peerNodeId: null, // Linked cluster-wide by ClusterManager
        clusterGroup,
        tpSize,
        lastSeenTs: publishedAt,
        sampleSeq: nextSeq,
        observedAt: publishedAt,
        stale: false,
        initializing: false,
        collectorSource,
        pollLatencyMs,
        error: null,
        uptimeSec,
        staticInfo,
        gpu,
        memory,
        cpu,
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
        listeningPorts: this.slowCache.listeningPorts,
        alerts: [],
        unavailable,
        recentHistory: this.lastSnapshot.recentHistory,
      };

      // Validate snapshot before committing state or success counters (H2)
      if (!snapshot.id || !snapshot.host || !Number.isFinite(snapshot.lastSeenTs)) {
        throw new Error("Invalid DGX snapshot assembled");
      }

      // Commit baselines + success ONLY after full snapshot assembly & validation (H2)
      if (nextCpuStat) this.prevCpu = nextCpuStat;
      this.prevDisk = nextDisk;
      this.prevNet = nextNet;
      this.prevRdma = nextRdma;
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
      const failedAt = Date.now(); // Start backoff at failure completion, not poll start (M2)
      const message = err instanceof Error ? err.message : String(err);

      // Retain last good snapshot across 1-2 transient SSH hiccups under load
      // without incrementing sampleSeq or observedAt
      if (
        this.hasEverSucceeded &&
        this.consecutivePollFailures < DGX_OFFLINE_FAIL_THRESHOLD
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
        case "KERNEL":
          staticInfo.kernel = val;
          break;
        case "ARCH":
          staticInfo.arch = val;
          break;
        case "OS":
          staticInfo.os = val;
          break;
        case "CORES":
          staticInfo.cpuCores = Number(val) || null;
          break;
        case "CPU_MODEL":
          staticInfo.cpuModel = val;
          break;
        case "NSMI_DRIVER":
          staticInfo.driverVersion = val;
          break;
        case "CUDA_VER":
          staticInfo.cudaVersion = val;
          break;
        case "AMDGPU_VER":
          if (!staticInfo.driverVersion) {
            staticInfo.driverVersion = `amdgpu ${val}`;
          }
          break;
        case "ROCM_VER":
          if (!staticInfo.driverVersion) {
            staticInfo.driverVersion = `ROCm ${val}`;
          }
          break;
      }
    }

    const ipByIface = new Map<string, string>();
    for (const line of (sections.get("IPADDR") ?? "").split("\n")) {
      const m = /^\d+:\s+(\S+)\s+inet\s+(\d+\.\d+\.\d+\.\d+)\//.exec(line.trim());
      if (m && !ipByIface.has(m[1])) {
        ipByIface.set(m[1], m[2]);
      }
    }

    const linkMeta = new Map<
      string,
      { state: string; speedMbps: number | null; mtu: number | null }
    >();
    for (const line of (sections.get("LINKS") ?? "").split("\n")) {
      if (!line.startsWith("LINK|")) continue;
      const [, name, state, speedRaw, mtuRaw] = line.split("|");
      if (!name) continue;
      const speedNum = Number(speedRaw);
      const mtuNum = Number(mtuRaw);
      linkMeta.set(name, {
        state: state || "unknown",
        speedMbps:
          Number.isFinite(speedNum) && speedNum > 0 ? speedNum : null,
        mtu: Number.isFinite(mtuNum) && mtuNum > 0 ? mtuNum : null,
      });
    }

    // Keep raw container commands internally; expose sanitized executable names to UI (M10)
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

    const listeningPorts = parseListeningPorts(sections.get("PORTS") ?? "");

    const portCmdlineByPid = new Map<number, string>();
    for (const line of (sections.get("PORT_PROC_ARGS") ?? "").split("\n")) {
      if (!line.startsWith("PPROC|")) continue;
      const firstBar = line.indexOf("|");
      const secondBar = line.indexOf("|", firstBar + 1);
      if (secondBar === -1) continue;
      const pid = Number(line.slice(firstBar + 1, secondBar).trim());
      const cmdline = line.slice(secondBar + 1).trim();
      if (Number.isFinite(pid) && pid > 0 && cmdline) {
        portCmdlineByPid.set(pid, cmdline);
      }
    }

    for (const lp of listeningPorts) {
      if (lp.pid !== null) {
        const cmdline = portCmdlineByPid.get(lp.pid);
        if (cmdline && isTundraServerCmdline(cmdline)) {
          lp.process = "tundra";
        } else if (cmdline && isStrataServerCmdline(cmdline)) {
          lp.process = "strata";
        }
      }
    }

    const dockerStatus = sections.has("DOCKER_STATUS")
      ? parseDockerStatus(sections.get("DOCKER_STATUS") ?? "")
      : this.slowCache.dockerStatus;

    this.slowCache = {
      fetchedAt: now,
      staticInfo,
      ipByIface,
      linkMeta,
      containers,
      rawContainers,
      dockerStatus,
      listeningPorts,
      portCmdlineByPid,
    };
  }

  private findLanIp(): string | null {
    for (const [iface, ip] of this.slowCache.ipByIface.entries()) {
      if (
        (iface.startsWith("wl") || iface.startsWith("enP7")) &&
        !ip.startsWith("169.254.")
      ) {
        return ip;
      }
    }
    for (const [iface, ip] of this.slowCache.ipByIface.entries()) {
      if (
        ip.startsWith("192.168.") &&
        !iface.startsWith("docker") &&
        !iface.startsWith("br-")
      ) {
        return ip;
      }
    }
    return null;
  }

  private parseGpuProcArgs(
    text: string,
  ): Map<number, { etimesSec: number | null; cmdline: string }> {
    const map = new Map<number, { etimesSec: number | null; cmdline: string }>();
    for (const raw of text.split("\n")) {
      if (!raw.startsWith("PROC|")) continue;
      const first = raw.indexOf("|");
      const second = raw.indexOf("|", first + 1);
      const third = raw.indexOf("|", second + 1);
      if (first === -1 || second === -1 || third === -1) continue;
      const pid = Number(raw.slice(first + 1, second).trim());
      if (!Number.isFinite(pid)) continue;
      const etRaw = raw.slice(second + 1, third).trim();
      const etNum = Number(etRaw);
      const etimesSec =
        etRaw !== "" && Number.isFinite(etNum) && etNum >= 0
          ? Math.floor(etNum)
          : null;
      const cmdline = raw.slice(third + 1).trim();
      map.set(pid, { etimesSec, cmdline });
    }
    return map;
  }

  private parseGpuApps(text: string): GpuProcess[] {
    const apps: GpuProcess[] = [];
    for (const raw of text.split("\n")) {
      const line = raw.trim();
      if (!line) continue;
      const parts = line.split(",").map((p) => p.trim());
      if (parts.length < 3) continue;
      const pid = Number(parts[0]);
      if (!Number.isFinite(pid)) continue;
      const fullName = parts[1];
      const shortName = sanitizeExecutableName(fullName) || "process";
      const gpuMemMiB = parseOptionalNumber(parts[2]);
      const rawUuid = parts[3] && parts[3] !== "[N/A]" && parts[3] !== "N/A" ? parts[3] : null;
      apps.push({
        pid,
        name: shortName,
        gpuMemMiB,
        // Never expose raw /proc/$pid/cmdline or full paths to UI clients (M10)
        command: null,
        gpuUuid: rawUuid,
        gpuIndex: null,
      });
    }
    apps.sort((a, b) => (b.gpuMemMiB ?? 0) - (a.gpuMemMiB ?? 0));
    return apps;
  }

  private parseGpu(
    cfg: NodeConfig,
    text: string,
    processes: GpuProcess[],
    unavailable: UnavailableMetric[],
  ): GpuMetrics | null {
    const lines = text
      .split("\n")
      .map((l) => l.trim())
      .filter((l) => l.length > 0);
    if (lines.length === 0) return null;

    const MiB = 1024 * 1024;
    const devices: GpuDeviceMetrics[] = [];
    const powerAvgList: number[] = [];
    let anyGb10 = cfg.platform === "dgx-spark";

    for (let rowIdx = 0; rowIdx < lines.length; rowIdx++) {
      const p = lines[rowIdx].split(",").map((s) => s.trim());
      if (p.length < 10) continue;

      // Support both 21-col (index,uuid,...) and legacy 19-col (name,...) formats
      const hasIndexUuid = p.length >= 21;
      const offset = hasIndexUuid ? 2 : 0;
      const parsedIndex = hasIndexUuid ? parseOptionalNumber(p[0]) : null;
      const index = parsedIndex !== null ? Math.floor(parsedIndex) : rowIdx;
      const uuid =
        hasIndexUuid && p[1] && p[1] !== "[N/A]" && p[1] !== "N/A"
          ? p[1]
          : null;

      const name = p[offset] || null;
      const isGb10 =
        cfg.platform === "dgx-spark" ||
        (name !== null && name.includes("GB10"));
      if (isGb10) anyGb10 = true;

      const utilPct = parseOptionalNumber(p[offset + 1]);
      const rawMemUtil = parseOptionalNumber(p[offset + 2]);
      const tempC = parseOptionalNumber(p[offset + 3]);
      const powerW = parseOptionalNumber(p[offset + 4]);
      const powerAvgW = parseOptionalNumber(p[offset + 5]);
      const powerLimitW = parseOptionalNumber(p[offset + 6]);
      const smClockMhz = parseOptionalNumber(p[offset + 7]);
      const maxSmClockMhz = parseOptionalNumber(p[offset + 8]);
      const graphicsClockMhz = parseOptionalNumber(p[offset + 9]);
      const pstate =
        p[offset + 10] && p[offset + 10] !== "[N/A]" ? p[offset + 10] : null;
      const pcieGen = parseOptionalNumber(p[offset + 11]);
      const pcieMaxGen = parseOptionalNumber(p[offset + 12]);
      const pcieWidth = parseOptionalNumber(p[offset + 13]);
      const pcieMaxWidth = parseOptionalNumber(p[offset + 14]);
      const throttleReasons = decodeThrottleMask(p[offset + 15]);
      const vramTotalMiB = parseOptionalNumber(p[offset + 16]);
      const vramUsedMiB = parseOptionalNumber(p[offset + 17]);
      const vramFreeMiB = parseOptionalNumber(p[offset + 18]);

      const activeThrottle = throttleReasons.filter(
        (r) => r !== "gpu_idle" && r !== "applications_clocks_setting",
      );

      if (powerAvgW !== null) powerAvgList.push(powerAvgW);

      devices.push({
        index,
        uuid,
        name,
        unifiedMemory: isGb10,
        utilPct,
        memUtilPct: isGb10 ? null : rawMemUtil,
        tempC,
        powerW,
        powerLimitW,
        smClockMhz,
        maxSmClockMhz,
        graphicsClockMhz,
        pstate,
        throttling: activeThrottle.length > 0,
        throttleReasons,
        vramTotalBytes:
          !isGb10 && vramTotalMiB !== null ? vramTotalMiB * MiB : null,
        vramUsedBytes:
          !isGb10 && vramUsedMiB !== null ? vramUsedMiB * MiB : null,
        vramFreeBytes:
          !isGb10 && vramFreeMiB !== null ? vramFreeMiB * MiB : null,
        pcie:
          pcieGen !== null || pcieWidth !== null
            ? {
                gen: pcieGen,
                maxGen: pcieMaxGen,
                width: pcieWidth,
                maxWidth: pcieMaxWidth,
              }
            : null,
      });
    }

    if (devices.length === 0) return null;

    if (anyGb10) {
      unavailable.push(
        {
          metric: "gpu.vramTotalBytes",
          reason: "GB10 uses 128 GiB unified CPU/GPU memory",
        },
        {
          metric: "gpu.powerLimitW",
          reason: "Power limit not exposed by GB10 driver",
        },
      );
    }

    // Associate compute processes with their GPU device index via UUID (P1-12)
    const uuidToIndex = new Map<string, number>();
    for (const dev of devices) {
      if (dev.uuid) uuidToIndex.set(dev.uuid, dev.index);
    }
    const enrichedProcesses: GpuProcess[] = processes.map((proc) => {
      const gpuIndex =
        proc.gpuUuid && uuidToIndex.has(proc.gpuUuid)
          ? uuidToIndex.get(proc.gpuUuid)!
          : devices.length === 1
            ? devices[0].index
            : null;
      return { ...proc, gpuIndex };
    });

    const maxOf = (vals: Array<number | null>): number | null => {
      const nums = vals.filter((v): v is number => v !== null);
      return nums.length > 0 ? Math.max(...nums) : null;
    };
    const sumOf = (vals: Array<number | null>): number | null => {
      const nums = vals.filter((v): v is number => v !== null);
      return nums.length > 0 ? nums.reduce((a, b) => a + b, 0) : null;
    };

    // Aggregate across all GPUs (P1-12): util/temp/clocks = max, power/VRAM = sum
    const uniqueNames = Array.from(
      new Set(devices.map((d) => d.name).filter((n): n is string => Boolean(n))),
    );
    const aggName =
      devices.length === 1
        ? devices[0].name
        : uniqueNames.length === 1
          ? `${devices.length}x ${uniqueNames[0]}`
          : uniqueNames.length > 1
            ? uniqueNames.join(" + ")
            : null;

    const aggPowerW = sumOf(devices.map((d) => d.powerW));
    const aggPowerAvgW =
      powerAvgList.length > 0
        ? round1(powerAvgList.reduce((a, b) => a + b, 0))
        : null;
    const aggPowerLimitW = sumOf(devices.map((d) => d.powerLimitW));

    const allThrottleReasons = Array.from(
      new Set(devices.flatMap((d) => d.throttleReasons ?? [])),
    );
    const aggThrottling = devices.some((d) => d.throttling);

    // Pick highest-performance (lowest numeric) P-state across devices
    const pstates = devices
      .map((d) => d.pstate)
      .filter((s): s is string => Boolean(s));
    const aggPstate =
      pstates.length > 0
        ? pstates.sort((a, b) => {
            const na = Number(a.replace(/[^0-9]/g, ""));
            const nb = Number(b.replace(/[^0-9]/g, ""));
            if (Number.isFinite(na) && Number.isFinite(nb)) return na - nb;
            return a.localeCompare(b);
          })[0]
        : null;

    return {
      name: aggName,
      utilPct: maxOf(devices.map((d) => d.utilPct)),
      memUtilPct: anyGb10 ? null : maxOf(devices.map((d) => d.memUtilPct)),
      tempC: maxOf(devices.map((d) => d.tempC)),
      powerW: aggPowerW !== null ? round1(aggPowerW) : null,
      powerAvgW: aggPowerAvgW,
      powerLimitW: aggPowerLimitW !== null ? round1(aggPowerLimitW) : null,
      smClockMhz: maxOf(devices.map((d) => d.smClockMhz)),
      maxSmClockMhz: maxOf(devices.map((d) => d.maxSmClockMhz)),
      graphicsClockMhz: maxOf(devices.map((d) => d.graphicsClockMhz)),
      pstate: aggPstate,
      throttleReasons: allThrottleReasons,
      throttling: aggThrottling,
      pcie: devices.find((d) => d.pcie !== null)?.pcie ?? null,
      vramTotalBytes: anyGb10
        ? null
        : sumOf(devices.map((d) => d.vramTotalBytes)),
      vramUsedBytes: anyGb10
        ? null
        : sumOf(devices.map((d) => d.vramUsedBytes)),
      vramFreeBytes: anyGb10
        ? null
        : sumOf(devices.map((d) => d.vramFreeBytes)),
      devices,
      processes: enrichedProcesses,
    };
  }

  private parseMemory(
    cfg: NodeConfig,
    text: string,
    gpuProcesses: GpuProcess[],
    amdGpuInfo?: AmdGpuParseResult | null,
  ): MemoryMetrics | null {
    const kv = new Map<string, number>();
    for (const line of text.split("\n")) {
      const m = /^([A-Za-z0-9_()]+):\s+(\d+)\s*kB/.exec(line.trim());
      if (m) kv.set(m[1], Number(m[2]) * 1024);
    }
    const totalBytes = kv.get("MemTotal");
    if (!totalBytes) return null;

    const availableBytes = kv.get("MemAvailable") ?? null;
    const freeBytes = kv.get("MemFree") ?? null;
    const buffersBytes = kv.get("Buffers") ?? 0;
    const cachedBytes = (kv.get("Cached") ?? 0) + (kv.get("SReclaimable") ?? 0);
    const swapTotalBytes = kv.get("SwapTotal") ?? 0;
    const swapFreeBytes = kv.get("SwapFree") ?? 0;
    const swapUsedBytes = Math.max(0, swapTotalBytes - swapFreeBytes);

    const unified =
      cfg.platform === "dgx-spark" || Boolean(amdGpuInfo?.hasUnifiedApu);
    const usedBytes =
      availableBytes !== null
        ? Math.max(0, totalBytes - availableBytes)
        : Math.max(0, totalBytes - (freeBytes ?? 0) - buffersBytes - cachedBytes);

    let gpuUsedBytes: number | null;
    let cpuUsedBytes: number;
    if (amdGpuInfo) {
      if (unified) {
        gpuUsedBytes = Math.min(usedBytes, amdGpuInfo.apuSharedMemUsedBytes);
        cpuUsedBytes = Math.max(0, usedBytes - gpuUsedBytes);
      } else {
        gpuUsedBytes = null;
        cpuUsedBytes = usedBytes;
      }
    } else {
      const gpuUsedMiB = gpuProcesses.reduce(
        (sum, p) => sum + (p.gpuMemMiB ?? 0),
        0,
      );
      gpuUsedBytes = unified
        ? Math.min(usedBytes, gpuUsedMiB * 1024 * 1024)
        : null;
      cpuUsedBytes =
        unified && gpuUsedBytes !== null
          ? Math.max(0, usedBytes - gpuUsedBytes)
          : usedBytes;
    }

    let pressureLevel: MemoryMetrics["pressureLevel"] = "normal";
    if (availableBytes !== null) {
      const availGiB = availableBytes / 1024 ** 3;
      if (availGiB < 1.5) pressureLevel = "critical";
      else if (availGiB < 3.0) pressureLevel = "warning";
    }

    return {
      unified,
      totalBytes,
      availableBytes,
      freeBytes,
      usedBytes,
      gpuUsedBytes,
      cpuUsedBytes,
      cachedBytes,
      buffersBytes,
      wiredBytes: null,
      compressedBytes: null,
      swapUsedBytes,
      swapTotalBytes,
      pressureLevel,
    };
  }

  private parseCpu(
    statText: string,
    loadText: string,
  ): { cpu: CpuMetrics | null; nextCpuStat: PrevCpuStat | null } {
    let utilPct: number | null = null;
    let nextCpuStat: PrevCpuStat | null = null;
    const statLine = statText.trim().split("\n")[0] ?? "";
    if (statLine.startsWith("cpu ")) {
      const nums = statLine
        .slice(4)
        .trim()
        .split(/\s+/)
        .map(Number)
        .filter(Number.isFinite);
      if (nums.length >= 4) {
        const idle = nums[3] + (nums[4] ?? 0);
        const total = nums.reduce((a, b) => a + b, 0);
        if (this.prevCpu && total > this.prevCpu.total) {
          const dTotal = total - this.prevCpu.total;
          const dIdle = idle - this.prevCpu.idle;
          utilPct = round1(
            Math.max(0, Math.min(100, ((dTotal - dIdle) / dTotal) * 100)),
          );
        }
        nextCpuStat = { total, idle };
      }
    }

    let loadAvg: [number, number, number] | null = null;
    const lp = loadText.trim().split(/\s+/);
    if (lp.length >= 3) {
      const l1 = Number(lp[0]);
      const l5 = Number(lp[1]);
      const l15 = Number(lp[2]);
      if (Number.isFinite(l1) && Number.isFinite(l5) && Number.isFinite(l15)) {
        loadAvg = [l1, l5, l15];
      }
    }

    return {
      cpu: {
        utilPct,
        cores: this.slowCache.staticInfo.cpuCores ?? null,
        model: this.slowCache.staticInfo.cpuModel ?? null,
        loadAvg,
        tempC: null,
        powerW: null,
      },
      nextCpuStat,
    };
  }

  private parseUptime(text: string): number | null {
    const first = Number(text.trim().split(/\s+/)[0]);
    return Number.isFinite(first) ? Math.floor(first) : null;
  }

  private parseHwmon(text: string): ThermalMetrics {
    const fans: FanSensor[] = [];
    const sensors: ThermalSensor[] = [];

    let curHwmonIdx = "";
    let curChip = "";
    let nicCount = 0;

    for (const raw of text.split("\n")) {
      const line = raw.trim();
      if (!line) continue;
      if (line.startsWith("HWMON|")) {
        const [, idx, name] = line.split("|");
        curHwmonIdx = idx ?? "";
        curChip = name ?? "unknown";
        if (curChip.startsWith("mlx5")) nicCount += 1;
        continue;
      }
      if (!line.startsWith("SENSOR|")) continue;
      const [, base, rawLabel, rawVal] = line.split("|");
      const val = Number(rawVal);
      if (!Number.isFinite(val)) continue;

      if (base.startsWith("fan")) {
        if (val < 0) continue;
        const fanNum = /^fan(\d+)/.exec(base)?.[1] ?? String(fans.length + 1);
        const fanLabel =
          rawLabel ||
          (curChip === "amdgpu"
            ? "GPU Fan"
            : curChip.startsWith("cros_ec")
              ? `Chassis Fan ${fanNum}`
              : `Fan ${fans.length + 1}`);
        fans.push({
          name: `${curHwmonIdx}:${base}`,
          label: fanLabel,
          rpm: Math.round(val),
        });
      } else if (base.startsWith("temp")) {
        const tempC = round1(val / 1000);
        if (tempC < -20 || tempC > 150) continue;
        let category: ThermalSensorCategory = "other";
        let label = rawLabel || curChip;
        if (curChip.startsWith("acpitz")) {
          category = "soc";
          label = `SoC Zone ${curChip.replace("acpitz_", "")}`;
        } else if (
          curChip === "k10temp" ||
          curChip.startsWith("k10temp") ||
          curChip === "coretemp" ||
          curChip.startsWith("zenpower")
        ) {
          category = "soc";
          label = rawLabel ? `CPU (${rawLabel})` : `CPU (${curChip})`;
        } else if (curChip.startsWith("nvme")) {
          category = "nvme";
          label = rawLabel ? `NVMe ${rawLabel}` : `NVMe ${base}`;
        } else if (curChip.startsWith("mlx5")) {
          category = "nic";
          label = rawLabel
            ? `CX7 #${nicCount} (${rawLabel})`
            : `CX7 NIC #${nicCount}`;
        } else if (curChip.includes("mt7925") || curChip.includes("iwlwifi")) {
          category = "wifi";
          label = "Wi-Fi";
        } else if (curChip === "amdgpu") {
          category = "gpu";
          label = rawLabel ? `AMD GPU (${rawLabel})` : `AMD GPU (${base})`;
        } else if (curChip.includes("gpu")) {
          category = "gpu";
        }
        sensors.push({
          name: `${curHwmonIdx}:${base}`,
          label,
          category,
          tempC,
        });
      }
    }

    const maxOf = (cat: ThermalSensorCategory): number | null => {
      const vals = sensors.filter((s) => s.category === cat).map((s) => s.tempC);
      return vals.length > 0 ? Math.max(...vals) : null;
    };

    return {
      fans,
      sensors,
      maxSocTempC: maxOf("soc"),
      maxNicTempC: maxOf("nic"),
      maxNvmeTempC: maxOf("nvme"),
      thermalPressure: null,
    };
  }

  private parseDiskStats(
    text: string,
    now: number,
  ): { diskIo: DiskIo[]; nextDisk: PrevDiskCounters } {
    const cur = new Map<
      string,
      { readSectors: number; writeSectors: number; reads: number; writes: number }
    >();
    for (const raw of text.split("\n")) {
      const p = raw.trim().split(/\s+/);
      if (p.length < 10) continue;
      const dev = p[2];
      // Whole NVMe/SATA/virtio disks only (skip partitions like nvme0n1p1, loop*, ram*)
      if (!/^(nvme\d+n\d+|sd[a-z]+|vd[a-z]+)$/.test(dev)) continue;
      cur.set(dev, {
        reads: Number(p[3]) || 0,
        readSectors: Number(p[5]) || 0,
        writes: Number(p[7]) || 0,
        writeSectors: Number(p[9]) || 0,
      });
    }

    const result: DiskIo[] = [];
    const dtSec = this.prevDisk ? (now - this.prevDisk.ts) / 1000 : 0;

    for (const [dev, stats] of cur.entries()) {
      const prev = this.prevDisk?.byDev.get(dev);
      if (prev && dtSec > 0.25 && dtSec < 120) {
        result.push({
          device: dev,
          readBytesPerSec: Math.max(
            0,
            Math.round(((stats.readSectors - prev.readSectors) * 512) / dtSec),
          ),
          writeBytesPerSec: Math.max(
            0,
            Math.round(((stats.writeSectors - prev.writeSectors) * 512) / dtSec),
          ),
          readIops: Math.max(0, Math.round((stats.reads - prev.reads) / dtSec)),
          writeIops: Math.max(
            0,
            Math.round((stats.writes - prev.writes) / dtSec),
          ),
        });
      } else {
        result.push({
          device: dev,
          readBytesPerSec: null,
          writeBytesPerSec: null,
          readIops: null,
          writeIops: null,
        });
      }
    }

    return { diskIo: result, nextDisk: { ts: now, byDev: cur } };
  }

  private parseNetDev(
    text: string,
    now: number,
  ): {
    rates: Map<
      string,
      {
        rxBytesPerSec: number | null;
        txBytesPerSec: number | null;
        rxErrors: number;
        txErrors: number;
      }
    >;
    nextNet: PrevNetCounters;
  } {
    const curBytes = new Map<string, { rxBytes: number; txBytes: number }>();
    const out = new Map<
      string,
      {
        rxBytesPerSec: number | null;
        txBytesPerSec: number | null;
        rxErrors: number;
        txErrors: number;
      }
    >();
    const dtSec = this.prevNet ? (now - this.prevNet.ts) / 1000 : 0;

    for (const raw of text.split("\n")) {
      const colon = raw.indexOf(":");
      if (colon === -1) continue;
      const iface = raw.slice(0, colon).trim();
      const cols = raw
        .slice(colon + 1)
        .trim()
        .split(/\s+/)
        .map(Number);
      if (cols.length < 12) continue;
      const rxBytes = cols[0];
      const rxErrors = cols[2] + cols[3];
      const txBytes = cols[8];
      const txErrors = cols[10] + cols[11];
      curBytes.set(iface, { rxBytes, txBytes });

      const prev = this.prevNet?.byIface.get(iface);
      let rxBytesPerSec: number | null = null;
      let txBytesPerSec: number | null = null;
      if (prev && dtSec > 0.25 && dtSec < 120) {
        if (rxBytes >= prev.rxBytes) {
          rxBytesPerSec = Math.round((rxBytes - prev.rxBytes) / dtSec);
        }
        if (txBytes >= prev.txBytes) {
          txBytesPerSec = Math.round((txBytes - prev.txBytes) / dtSec);
        }
      }
      out.set(iface, { rxBytesPerSec, txBytesPerSec, rxErrors, txErrors });
    }

    return { rates: out, nextNet: { ts: now, byIface: curBytes } };
  }

  private parseRdma(
    text: string,
    netRates: Map<
      string,
      {
        rxBytesPerSec: number | null;
        txBytesPerSec: number | null;
        rxErrors: number;
        txErrors: number;
      }
    >,
    now: number,
  ): { ports: RdmaPort[]; nextRdma: PrevRdmaCounters } {
    const ports: RdmaPort[] = [];
    const curCounters = new Map<
      string,
      { rxDwords: number | null; txDwords: number | null; errors: number | null }
    >();
    const dtSec = this.prevRdma ? (now - this.prevRdma.ts) / 1000 : 0;

    for (const raw of text.split("\n")) {
      if (!raw.startsWith("RDMA|")) continue;
      const p = raw.split("|");
      const hca = p[1];
      if (!hca) continue;
      const netdev = p[2] || null;
      // state format: "4: ACTIVE"
      const state = (p[3] || "").includes(":")
        ? p[3].split(":")[1].trim()
        : (p[3] || "UNKNOWN").trim();
      const physState = (p[4] || "").includes(":")
        ? p[4].split(":")[1].trim()
        : (p[4] || null);
      // rate format: "200 Gb/sec (2X NDR)"
      const rateMatch = /(\d+(?:\.\d+)?)\s*Gb/i.exec(p[5] || "");
      const rateGbps = rateMatch ? Number(rateMatch[1]) : null;
      const linkLayer = (p[6] || "").trim() || null;
      const mtu = Number(p[7]) || null;

      // Preserve null for unreadable counters so delta baseline resets cleanly on recovery (L2)
      const rxDwords = parseOptionalNumber(p[8]);
      const txDwords = parseOptionalNumber(p[9]);
      const errorVals = p
        .slice(10, 17)
        .map((s) => parseOptionalNumber(s))
        .filter((v): v is number => v !== null);
      const errorsTotal: number | null =
        errorVals.length > 0 ? errorVals.reduce((sum, v) => sum + v, 0) : null;

      curCounters.set(hca, { rxDwords, txDwords, errors: errorsTotal });

      const prev = this.prevRdma?.byHca.get(hca);
      let rdmaRxBytesPerSec: number | null = null;
      let rdmaTxBytesPerSec: number | null = null;
      let errorDelta = 0;

      if (prev && dtSec > 0.25 && dtSec < 120) {
        if (
          rxDwords !== null &&
          prev.rxDwords !== null &&
          rxDwords >= prev.rxDwords
        ) {
          // IB/RoCE port_rcv_data is measured in 4-byte octets (dwords)
          rdmaRxBytesPerSec = Math.round(((rxDwords - prev.rxDwords) * 4) / dtSec);
        }
        if (
          txDwords !== null &&
          prev.txDwords !== null &&
          txDwords >= prev.txDwords
        ) {
          rdmaTxBytesPerSec = Math.round(((txDwords - prev.txDwords) * 4) / dtSec);
        }
        if (
          errorsTotal !== null &&
          prev.errors !== null &&
          errorsTotal >= prev.errors
        ) {
          errorDelta = Math.max(0, errorsTotal - prev.errors);
        }
      }

      const netInfo = netdev ? netRates.get(netdev) : undefined;
      const ip = netdev ? (this.slowCache.ipByIface.get(netdev) ?? null) : null;

      ports.push({
        hca,
        port: 1,
        netdev,
        ip,
        state,
        physState,
        rateGbps,
        linkLayer,
        mtu,
        rxBytesPerSec: netInfo?.rxBytesPerSec ?? null,
        txBytesPerSec: netInfo?.txBytesPerSec ?? null,
        rdmaRxBytesPerSec,
        rdmaTxBytesPerSec,
        errors: errorsTotal ?? 0,
        errorDelta,
        peerNodeId: null,
        subnet: ipToSubnet24(ip),
      });
    }

    return { ports, nextRdma: { ts: now, byHca: curCounters } };
  }

  private buildNetworkInterfaces(
    netRates: Map<
      string,
      {
        rxBytesPerSec: number | null;
        txBytesPerSec: number | null;
        rxErrors: number;
        txErrors: number;
      }
    >,
    rdmaNetdevs: Set<string>,
  ): NetworkInterface[] {
    const list: NetworkInterface[] = [];
    for (const [name, rates] of netRates.entries()) {
      const kind = classifyIface(name, rdmaNetdevs);
      if (kind === "virtual" || name === "lo") continue;
      const meta = this.slowCache.linkMeta.get(name);
      const rawState = (meta?.state ?? "unknown").toLowerCase();
      const state: NetworkInterface["state"] =
        rawState === "up"
          ? "up"
          : rawState === "down"
            ? "down"
            : this.slowCache.ipByIface.has(name)
              ? "up"
              : "unknown";
      list.push({
        name,
        kind,
        state,
        ip: this.slowCache.ipByIface.get(name) ?? null,
        speedMbps: meta?.speedMbps ?? null,
        mtu: meta?.mtu ?? null,
        rxBytesPerSec: rates.rxBytesPerSec,
        txBytesPerSec: rates.txBytesPerSec,
        rxErrors: rates.rxErrors,
        txErrors: rates.txErrors,
      });
    }
    return list;
  }

  /**
   * Normalize an explicit coordinator / peer address token extracted from CLI args
   * (`--master-addr`, `--head`, `--follow`, `--peers`), stripping scheme and port.
   */
  private normalizePeerAddrToken(raw: string | undefined): string | null {
    if (!raw) return null;
    let s = raw.trim().replace(/^["']+|["']+$/g, "");
    if (!s || s.startsWith("-")) return null;
    s = s.replace(/^(?:https?|tcp|rdma|grpc):\/\//i, "");
    const slash = s.indexOf("/");
    if (slash !== -1) s = s.slice(0, slash);
    if (s.startsWith("[")) {
      const close = s.indexOf("]");
      if (close > 1) s = s.slice(1, close);
    } else {
      // Strip single `:port` suffix without breaking bare IPv6
      const firstColon = s.indexOf(":");
      const lastColon = s.lastIndexOf(":");
      if (firstColon !== -1 && firstColon === lastColon) {
        const portPart = s.slice(firstColon + 1);
        if (/^\d+$/.test(portPart)) {
          s = s.slice(0, firstColon);
        }
      }
    }
    s = s.trim();
    if (!s || s.startsWith("-") || s.length > 128) return null;
    return s;
  }

  /**
   * Parse cluster group name & TP args from a native host engine or container cmdline
   * (e.g. `ds41-serve --rank 0 --world-size 4 --master-addr 10.10.0.11 --pack .../rank0.ds41`).
   */
  private parseHostProcessTpArgs(cmdline: string): {
    worldSize: number | null;
    rank: number | null;
    isWorker: boolean;
    hasVision: boolean;
    maxSlots: number | null;
    packDir: string | null;
    peers: string[];
    masterAddr: string | null;
    peerScopeKey: string | null;
    verbs: string | null;
  } {
    const wsMatch =
      /(?:^|\s)(?:--world-size|--tp(?:-size)?|--tensor-parallel(?:-size)?)[=\s]+(\d+)(?=\s|$)/i.exec(
        cmdline,
      );
    const worldSize = wsMatch ? Number(wsMatch[1]) : null;

    const rankMatch = /--rank[=\s]+(\d+)/i.exec(cmdline);
    const rank = rankMatch ? Number(rankMatch[1]) : null;

    const isWorker =
      /(?:^|\s)--worker(?:\s|$)/i.test(cmdline) ||
      /(?:^|\s)--follow(?:[=\s]|$)/i.test(cmdline) ||
      /(?:^|\s)follow(?:\s|$)/i.test(cmdline) ||
      (rank !== null && rank > 0);

    const hasVision = /(?:^|\s)--vision(?:\s|$)/i.test(cmdline);

    const slotsMatch = /--(?:max-slots|max-num-seqs)[=\s]+(\d+)/i.exec(cmdline);
    const maxSlots = slotsMatch ? Number(slotsMatch[1]) : null;

    let packDir: string | null = null;
    const packMatch = /--pack[=\s]+(\S+)/i.exec(cmdline);
    if (packMatch) {
      const parts = packMatch[1].replace(/\/+$/, "").split("/").filter(Boolean);
      if (parts.length >= 2) {
        packDir = parts[parts.length - 2];
      } else if (parts.length === 1) {
        packDir = parts[0];
      }
    }

    const peersMatch = /(?:^|\s)(?:--peers|--hosts)[=\s]+(\S+)/i.exec(cmdline);
    const peers = peersMatch
      ? peersMatch[1]
          .split(",")
          .map((s) => this.normalizePeerAddrToken(s))
          .filter((s): s is string => s !== null)
      : [];

    // Explicit master/head/follow/rendezvous coordinator address (P1-11)
    const masterMatch =
      /(?:^|\s)(?:--master-addr|--head-addr|--head|--coordinator|--follow|--rendezvous(?:-addr)?|--rdzv[-_]endpoint|--dist-init-addr)[=\s]+([^\s-]\S*)/i.exec(
        cmdline,
      ) ??
      /(?:^|\s)MASTER_ADDR=([^\s]+)/.exec(cmdline) ??
      /(?:^|\s)follow\s+([^\s-]\S*)/i.exec(cmdline);
    const masterAddr = masterMatch
      ? this.normalizePeerAddrToken(masterMatch[1])
      : null;

    const peerScopeKey =
      masterAddr ??
      (peers.length > 0 ? Array.from(new Set(peers)).sort().join(",") : null);

    const verbsMatch = /--verbs[=\s]+(\S+)/i.exec(cmdline);
    const verbs = verbsMatch ? verbsMatch[1] : null;

    return {
      worldSize: worldSize !== null && Number.isFinite(worldSize) ? worldSize : null,
      rank: rank !== null && Number.isFinite(rank) ? rank : null,
      isWorker,
      hasVision,
      maxSlots: maxSlots !== null && Number.isFinite(maxSlots) ? maxSlots : null,
      packDir,
      peers,
      masterAddr,
      peerScopeKey,
      verbs,
    };
  }

  /**
   * Verify that a host GPU process actually matches `backend` before promoting
   * an HTTP engine as a TP head from that process's CLI args (P1-10).
   */
  private processMatchesBackend(
    procName: string,
    cmdline: string,
    backend: EngineSnapshot["backend"],
  ): boolean {
    const haystack = `${procName} ${cmdline}`.toLowerCase();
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
        return /vllm/.test(haystack);
      case "sglang":
        return /sglang/.test(haystack);
      case "kaillm":
        return isKaiLlmProcess(procName) || isKaiLlmProcess(cmdline);
      case "strata":
        return /strata/.test(haystack);
      case "tundra":
        return isTundraGpuProcess(procName, cmdline);
      case "nemochonk":
        return /nemochonk/.test(haystack);
      case "lucebox":
        return /luce_server|lucebox/.test(haystack);
      case "llama.cpp":
        return /llama/.test(haystack);
      case "ollama":
        return /ollama/.test(haystack);
      default:
        return false;
    }
  }

  /**
   * Detects TP followers (both Docker containers like `tf-dsv41 follow` and native host processes
   * like `ds41-serve --worker --world-size 4`) and sidecars (e.g. `dsv41-vision`), and enriches
   * HTTP head engines with TP metadata, GPU memory, vision flags, and process uptime.
   * Requires explicit worker evidence (`--worker`, `follow`, `--rank > 0`) before classifying
   * any process or container as a TP follower (M17), and verifies container/process backend
   * ownership before promoting any engine as a TP head (P1-10).
   */
  private detectFollowerAndSidecars(
    cfg: NodeConfig,
    httpEngines: EngineSnapshot[],
    rawContainers: ContainerInfo[],
    gpuProcesses: GpuProcess[],
    procMetaByPid: Map<number, { etimesSec: number | null; cmdline: string }>,
    reachableHost: string | null,
  ): {
    engines: EngineSnapshot[];
    role: NodeSnapshot["role"];
    clusterGroup: string | null;
    tpSize: number | null;
  } {
    const engines = httpEngines.slice();
    let role: NodeSnapshot["role"] = "standalone";
    let clusterGroup: string | null = null;
    let tpSize: number | null = null;

    const runningContainers = rawContainers.filter((c) => c.state === "running");
    const totalGpuBytes =
      gpuProcesses.reduce((s, p) => s + (p.gpuMemMiB ?? 0), 0) * 1024 * 1024;
    const representedPids = new Set<number>();
    const assignedUnboundContainerIds = new Set<string>();
    const tundraEngineCount = engines.filter(
      (e) => e.backend === "tundra",
    ).length;
    const tundraGpuProcs = gpuProcesses.filter((p) =>
      isTundraGpuProcess(p.name, procMetaByPid.get(p.pid)?.cmdline ?? ""),
    );

    // 1. Check if any HTTP engine belongs to a TP head container OR native host GPU process
    for (const eng of engines) {
      // Require BOTH unique container port ownership AND backend compatibility
      // before attributing container TP head / slot metadata to `eng` (P1-10, P2-1).
      // Limit reuse blocking to unbound fallback matches so a single container
      // explicitly publishing multiple host ports (e.g. 8080 & 9080 -> 8080)
      // enriches every explicitly owned endpoint deterministically.
      const resolvedContainer = resolveUniquePortContainer(
        runningContainers,
        eng.port,
        eng.backend,
      );
      const containerHasExplicitPort =
        resolvedContainer !== null &&
        eng.port !== null &&
        containerOwnsPort(resolvedContainer, eng.port);
      const sameBackendEngineCount = engines.filter(
        (e) => e.backend === eng.backend,
      ).length;
      const matched =
        resolvedContainer !== null &&
        (containerHasExplicitPort ||
          (sameBackendEngineCount === 1 &&
            !assignedUnboundContainerIds.has(resolvedContainer.id)))
          ? resolvedContainer
          : null;
      if (matched) {
        if (!containerHasExplicitPort) {
          assignedUnboundContainerIds.add(matched.id);
        }
        if (eng.backend === "kaillm") {
          applyKaiLlmGgufModelName(eng, matched.command);
        } else if (eng.backend === "tundra") {
          applyTundraGgufModelName(eng, matched.command);
        }
        const containerTp = this.parseHostProcessTpArgs(matched.command);
        if (eng.backend === "kaillm" && containerTp.maxSlots !== null) {
          eng.parallelSlots = containerTp.maxSlots;
          eng.slots.total = containerTp.maxSlots;
        }
        const tpTagMatch = /\btp(\d+)\b/i.exec(
          `${matched.image} ${matched.command}`,
        );
        const containerTpSize =
          containerTp.worldSize ??
          (tpTagMatch ? Number(tpTagMatch[1]) : null) ??
          (containerTp.peers.length > 1 ? containerTp.peers.length : null);
        if (
          containerTpSize !== null &&
          containerTpSize > 1 &&
          !containerTp.isWorker
        ) {
          const n = containerTpSize;
          if (n > 1) {
            const scopedGroup = containerTp.peerScopeKey
              ? `${matched.name}@${containerTp.peerScopeKey}`
              : matched.name;
            eng.role = "head";
            eng.clusterGroup = scopedGroup;
            eng.tpSize = n;
            if (containerTp.masterAddr || containerTp.peers.length > 0) {
              eng.extra = {
                ...(eng.extra ?? {}),
                ...(containerTp.masterAddr
                  ? { masterAddr: containerTp.masterAddr }
                  : {}),
                ...(containerTp.peers.length > 0
                  ? { peers: containerTp.peers }
                  : {}),
              };
            }
            role = "head";
            clusterGroup = scopedGroup;
            tpSize = n;
          }
        }
      }

      // Match native host GPU process by listening port PID (or backend binary name)
      const listenPids =
        eng.port !== null
          ? Array.from(
              new Set(
                this.slowCache.listeningPorts
                  .filter((lp) => lp.port === eng.port && lp.pid !== null)
                  .map((lp) => lp.pid as number),
              ),
            )
          : [];
      const listenPid = listenPids.length === 1 ? listenPids[0] : null;
      if (eng.backend === "kaillm" && !matched && listenPid !== null) {
        const listenCmd =
          procMetaByPid.get(listenPid)?.cmdline ||
          this.slowCache.portCmdlineByPid.get(listenPid) ||
          null;
        applyKaiLlmGgufModelName(eng, listenCmd);
      }
      const matchedByListenPid =
        listenPid !== null
          ? gpuProcesses.find((p) => p.pid === listenPid)
          : undefined;
      // Never assign an arbitrary Python/vLLM worker or an unverified no-port
      // kaiLLM GPU process (especially when containers are ambiguous and no
      // listening PID is verified). Require an explicit `--port` flag matching
      // `eng.port`, and NEVER extract GGUF model names from this fallback.
      const hasAmbiguousPortContainers =
        !matched &&
        eng.port !== null &&
        runningContainers.filter((c) => containerOwnsPort(c, eng.port!)).length >
          1;
      const kaiProcesses =
        eng.backend === "kaillm" &&
        !matchedByListenPid &&
        !hasAmbiguousPortContainers
          ? gpuProcesses.filter((p) => {
              if (representedPids.has(p.pid)) return false;
              const cmd = procMetaByPid.get(p.pid)?.cmdline ?? "";
              const port = /(?:^|\s)--port[=\s]+(\d+)(?:\s|$)/.exec(cmd);
              return (
                port !== null &&
                Number(port[1]) === eng.port &&
                this.processMatchesBackend(p.name, cmd, "kaillm")
              );
            })
          : [];
      const tundraPortProcs =
        eng.backend === "tundra" &&
        !matchedByListenPid &&
        !hasAmbiguousPortContainers &&
        eng.port !== null
          ? tundraGpuProcs.filter((p) => {
              if (representedPids.has(p.pid)) return false;
              const cmd = procMetaByPid.get(p.pid)?.cmdline ?? "";
              return extractExplicitProcessPort(cmd) === eng.port;
            })
          : [];
      const uniqueTundraFallbackProc =
        eng.backend === "tundra" &&
        !matchedByListenPid &&
        !hasAmbiguousPortContainers &&
        tundraPortProcs.length === 0 &&
        tundraEngineCount === 1 &&
        tundraGpuProcs.length === 1 &&
        !representedPids.has(tundraGpuProcs[0].pid)
          ? (() => {
              const p = tundraGpuProcs[0];
              const cmd = procMetaByPid.get(p.pid)?.cmdline ?? "";
              const explicitPort = extractExplicitProcessPort(cmd);
              return explicitPort === null || explicitPort === eng.port
                ? p
                : undefined;
            })()
          : undefined;
      const matchedProc =
        matchedByListenPid ??
        (kaiProcesses.length === 1 ? kaiProcesses[0] : undefined) ??
        (eng.backend === "ds41-fast"
          ? gpuProcesses.find(
              (p) =>
                !representedPids.has(p.pid) &&
                p.name.toLowerCase().includes("ds41"),
            )
          : eng.backend === "hyperflare"
            ? gpuProcesses.find((p) => {
                if (representedPids.has(p.pid)) return false;
                const n = p.name.toLowerCase();
                return (
                  n.includes("hyperflare") ||
                  n === "flare" ||
                  n.startsWith("flare-") ||
                  n.endsWith("/flare") ||
                  n.includes("helios")
                );
              })
            : eng.backend === "strata"
              ? gpuProcesses.find(
                  (p) =>
                    !representedPids.has(p.pid) &&
                    p.name.toLowerCase().includes("strata"),
                )
              : eng.backend === "tundra"
                ? (tundraPortProcs.length === 1
                    ? tundraPortProcs[0]
                    : uniqueTundraFallbackProc)
              : eng.backend === "nemochonk"
                ? gpuProcesses.find((p) => {
                    if (representedPids.has(p.pid)) return false;
                    const n = p.name.toLowerCase();
                    const cmd = (
                      procMetaByPid.get(p.pid)?.cmdline ?? ""
                    ).toLowerCase();
                    return n.includes("nemochonk") || cmd.includes("nemochonk");
                  })
                : eng.backend === "lucebox"
                ? gpuProcesses.find(
                    (p) =>
                      !representedPids.has(p.pid) &&
                      p.name.toLowerCase().includes("luce_server"),
                  )
                : undefined);

      if (matchedProc) {
        const procMeta = procMetaByPid.get(matchedProc.pid);
        const cmdline = procMeta?.cmdline || "";
        const verifiedProcOwnership =
          Boolean(matchedByListenPid) ||
          this.processMatchesBackend(matchedProc.name, cmdline, eng.backend);

        if (verifiedProcOwnership) {
          representedPids.add(matchedProc.pid);

          if (eng.backend === "tundra" && !matched && !hasAmbiguousPortContainers) {
            applyTundraGgufModelName(eng, cmdline);
          }

          if (eng.deviceMemBytes === null && matchedProc.gpuMemMiB !== null) {
            eng.deviceMemBytes = Math.round(matchedProc.gpuMemMiB * 1024 * 1024);
          }
          if (eng.uptimeSec === null && procMeta?.etimesSec != null) {
            eng.uptimeSec = procMeta.etimesSec;
          }

          const tpInfo = this.parseHostProcessTpArgs(cmdline);
          if (tpInfo.hasVision) {
            eng.vision = true;
            if (!eng.modalities.includes("vision")) {
              eng.modalities = [...eng.modalities, "vision"];
            }
          }
          if (eng.parallelSlots === null && tpInfo.maxSlots !== null) {
            eng.parallelSlots = tpInfo.maxSlots;
            if (eng.slots.total === null) eng.slots.total = tpInfo.maxSlots;
          }

          const effectiveWorldSize =
            tpInfo.worldSize ??
            (tpInfo.peers.length > 1 ? tpInfo.peers.length : null);

          if (
            effectiveWorldSize !== null &&
            effectiveWorldSize > 1 &&
            !tpInfo.isWorker
          ) {
            const baseGroup = tpInfo.packDir
              ? `${eng.backend}:${tpInfo.packDir}`
              : `${eng.backend}:tp${effectiveWorldSize}`;
            const groupName = tpInfo.peerScopeKey
              ? `${baseGroup}@${tpInfo.peerScopeKey}`
              : baseGroup;
            eng.role = "head";
            eng.clusterGroup = groupName;
            eng.tpSize = effectiveWorldSize;
            role = "head";
            clusterGroup = groupName;
            tpSize = effectiveWorldSize;
          }

          if (
            eng.backend === "ds41-fast" ||
            effectiveWorldSize !== null ||
            tpInfo.masterAddr !== null
          ) {
            eng.extra = {
              ...(eng.extra ?? {}),
              binary: matchedProc.name,
              pid: matchedProc.pid,
              rank: tpInfo.rank ?? 0,
              worldSize: effectiveWorldSize,
              masterAddr: tpInfo.masterAddr ?? undefined,
              peers: tpInfo.peers.length > 0 ? tpInfo.peers : undefined,
              verbs: tpInfo.verbs,
            };
          }
        }
      }
    }

    // 2. Check running containers for TP followers & sidecars
    for (const c of runningContainers) {
      const alreadyRepresented = engines.some((e) => e.containerName === c.name);
      if (alreadyRepresented) continue;

      const cmdLower = c.command.toLowerCase();
      const imgLower = c.image.toLowerCase();
      const nameLower = c.name.toLowerCase();

      // Vision / auxiliary sidecar container (e.g. `dsv41-vision`) — check BEFORE follower!
      if (nameLower.includes("vision") || cmdLower.includes("vision_encoder")) {
        const portMatch = /--port[=\s]+(\d+)/.exec(c.command);
        const sidecarPort = portMatch ? Number(portMatch[1]) : null;
        const { bindAddress, endpoint } = resolveListeningEndpoint(
          sidecarPort,
          this.slowCache.listeningPorts,
          reachableHost,
        );
        engines.push({
          id: `${cfg.id}:sidecar:${c.name}`,
          nodeId: cfg.id,
          port: sidecarPort,
          endpoint,
          bindAddress,
          via: "process",
          backend: "tensorfold",
          version: null,
          role: "sidecar",
          peerNodeId: null,
          clusterGroup: clusterGroup ?? c.name,
          tpSize: null,
          status: "online",
          model: "Vision Encoder Sidecar",
          models: ["Vision Encoder Sidecar"],
          contextLength: null,
          modalities: ["vision"],
          vision: true,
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
          httpReachable: false,
          directHttpReachable: false,
          containerName: c.name,
          extra: {
            image: c.image,
            binary: sanitizeExecutableName(c.command),
          },
        });
        continue;
      }

      // TP Follower detection: require explicit worker/follower evidence — never infer
      // follower status solely because HTTP probing failed (M17)
      const containerTp = this.parseHostProcessTpArgs(c.command);
      const isExplicitWorkerContainer =
        containerTp.isWorker || /(?:^|\s)worker(?:\s|$)/i.test(c.command);

      if (
        isExplicitWorkerContainer &&
        (imgLower.includes("tensorfold") ||
          cmdLower.includes("tf-") ||
          cmdLower.includes("ds41") ||
          imgLower.includes("hyperflare") ||
          cmdLower.includes("hyperflare") ||
          /\bflare\b/.test(cmdLower))
      ) {
        const tpMatch = /\btp(\d+)\b/i.exec(`${c.image} ${c.command}`);
        const detectedTp =
          containerTp.worldSize ?? (tpMatch ? Number(tpMatch[1]) : 2);
        const scopedContainerGroup = containerTp.peerScopeKey
          ? `${c.name}@${containerTp.peerScopeKey}`
          : c.name;
        role = "follower";
        clusterGroup = scopedContainerGroup;
        tpSize = detectedTp;

        const containerBackend: EngineSnapshot["backend"] = cmdLower.includes("ds41")
          ? "ds41-fast"
          : imgLower.includes("hyperflare") ||
              cmdLower.includes("hyperflare") ||
              /\bflare\b/.test(cmdLower)
            ? "hyperflare"
            : "tensorfold";

        engines.push({
          id: `${cfg.id}:proc:${c.name}`,
          nodeId: cfg.id,
          port: null,
          endpoint: null,
          bindAddress: null,
          via: "process",
          backend: containerBackend,
          version: null,
          role: "follower",
          peerNodeId: containerTp.masterAddr, // Resolved to head node ID by ClusterManager (P1-11)
          clusterGroup: scopedContainerGroup,
          tpSize: detectedTp,
          status: "online",
          model: null, // Inherited from head by ClusterManager
          models: [],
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
          deviceMemBytes: totalGpuBytes > 0 ? totalGpuBytes : null,
          deviceMemPeakBytes: null,
          uptimeSec: null,
          httpReachable: false,
          directHttpReachable: false,
          containerName: c.name,
          extra: {
            image: c.image,
            binary: sanitizeExecutableName(c.command),
            masterAddr: containerTp.masterAddr ?? undefined,
            peers: containerTp.peers.length > 0 ? containerTp.peers : undefined,
          },
        });
      }
    }

    // 3. Check native host GPU processes for TP followers (e.g. `ds41-serve --worker --world-size 4 --rank N`)
    for (const proc of gpuProcesses) {
      if (representedPids.has(proc.pid)) continue;
      const procMeta = procMetaByPid.get(proc.pid);
      const cmdline = procMeta?.cmdline || "";
      const procLower = `${proc.name} ${cmdline}`.toLowerCase();

      const isDs41 =
        procLower.includes("ds41-serve") || procLower.includes("libds41_fast");
      const isTf =
        procLower.includes("tf-dsv41") || procLower.includes("tensorfold");
      const isHyperflare =
        procLower.includes("hyperflare") ||
        procLower.includes("flare-helios") ||
        /(?:^|\/|\s)flare(?:\s|$)/.test(procLower);
      if (!isDs41 && !isTf && !isHyperflare) continue;

      // ALWAYS require explicit worker evidence (`--worker`, `follow`, or `--rank > 0`) (M17)
      const tpInfo = this.parseHostProcessTpArgs(cmdline);
      if (!tpInfo.isWorker) continue;

      const backend: EngineSnapshot["backend"] = isDs41
        ? "ds41-fast"
        : isHyperflare
          ? "hyperflare"
          : "tensorfold";
      const minTpFromRank =
        tpInfo.rank !== null && tpInfo.rank >= 1 ? tpInfo.rank + 1 : 2;
      const detectedTp =
        tpInfo.worldSize ??
        (tpInfo.peers.length > 1 ? tpInfo.peers.length : minTpFromRank);
      const baseGroup = tpInfo.packDir
        ? `${backend}:${tpInfo.packDir}`
        : `${backend}:tp${detectedTp}`;
      const groupName = tpInfo.peerScopeKey
        ? `${baseGroup}@${tpInfo.peerScopeKey}`
        : baseGroup;

      role = "follower";
      clusterGroup = groupName;
      tpSize = detectedTp;

      const rankSuffix = tpInfo.rank !== null ? `:rank${tpInfo.rank}` : "";
      const gpuBytes =
        proc.gpuMemMiB !== null
          ? Math.round(proc.gpuMemMiB * 1024 * 1024)
          : totalGpuBytes > 0
            ? totalGpuBytes
            : null;

      engines.push({
        id: `${cfg.id}:proc:${proc.name}${rankSuffix}`,
        nodeId: cfg.id,
        port: null,
        endpoint: null,
        bindAddress: null,
        via: "process",
        backend,
        version: null,
        role: "follower",
        peerNodeId: tpInfo.masterAddr, // Resolved to head node ID by ClusterManager (P1-11)
        clusterGroup: groupName,
        tpSize: detectedTp,
        status: "online",
        model: null, // Inherited from head by ClusterManager
        models: [],
        contextLength: null,
        modalities: tpInfo.hasVision ? ["text", "vision"] : ["text"],
        vision: tpInfo.hasVision ? true : null,
        drafter: null,
        parallelSlots: tpInfo.maxSlots,
        slots: {
          total: tpInfo.maxSlots,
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
        deviceMemBytes: gpuBytes,
        deviceMemPeakBytes: null,
        uptimeSec: procMeta?.etimesSec ?? null,
        httpReachable: false,
        directHttpReachable: false,
        containerName: null,
        extra: {
          binary: proc.name,
          pid: proc.pid,
          rank: tpInfo.rank,
          worldSize: detectedTp,
          masterAddr: tpInfo.masterAddr ?? undefined,
          peers: tpInfo.peers.length > 0 ? tpInfo.peers : undefined,
          verbs: tpInfo.verbs,
        },
      });
    }

    return { engines, role, clusterGroup, tpSize };
  }
}
