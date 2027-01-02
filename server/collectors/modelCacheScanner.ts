import crypto from "node:crypto";
import type {
  ModelArtifactFormat,
  ModelCacheRootKind,
  ModelInventoryEntry,
  NodeConfig,
  NodeModelInventory,
} from "../../shared/types.ts";
import {
  extractGgufQuantization,
  groupGgufShards,
  type GgufShardFileInput,
} from "../../shared/gguf.ts";
import {
  makeOpaqueModelId,
  sanitizeModelDisplayName,
} from "../../shared/modelInventory.ts";
import {
  isAbortError,
  localExec,
  sshExec,
  type SshExecResult,
} from "./ssh.ts";

/** Default background scan cadence (5 minutes). */
export const DEFAULT_MODEL_SCAN_INTERVAL_MS = 5 * 60 * 1000;
/** Minimum allowed scan cadence (2 minutes). */
export const MIN_MODEL_SCAN_INTERVAL_MS = 2 * 60 * 1000;
/** Maximum allowed scan cadence (15 minutes). */
export const MAX_MODEL_SCAN_INTERVAL_MS = 15 * 60 * 1000;
/** Whole-node stdout budget strictly below ssh.ts's 4 MiB cap. */
export const MODEL_SCAN_MAX_OUTPUT_BYTES = 1_500_000;
/** Maximum file/manifest/blob entries emitted per node scan. */
export const MODEL_SCAN_MAX_ENTRIES = 2_500;
/** Maximum directories visited per node scan. */
export const MODEL_SCAN_MAX_DIRS = 1_500;
/** Outer per-node scan timeout (ms). */
export const MODEL_SCAN_OUTER_TIMEOUT_MS = 15_000;
/** Maximum simultaneous node scans across the cluster. */
export const MODEL_SCAN_MAX_CONCURRENT = 2;
/** Manual refresh cooldown (ms) for POST /api/storage/refresh. */
export const MODEL_REFRESH_COOLDOWN_MS = 10_000;

const SCRIPT_SOFT_WALL_LIMIT_SEC = 12;
const SCRIPT_MAX_CONFIG_BYTES = 4_096;
const SCRIPT_MAX_MANIFEST_BYTES = 65_536;
const STAGGER_BASE_DELAY_MS = 4_000;
const STAGGER_STEP_MS = 2_500;

export type ModelScanExecFn = (
  node: NodeConfig,
  script: string,
  timeoutMs: number,
  options: { signal: AbortSignal; channel: "optional" },
) => Promise<SshExecResult>;

export function parseModelScanIntervalMs(
  raw: string | undefined = process.env.POLYDASH_MODEL_SCAN_INTERVAL_MS,
): number {
  if (!raw || !raw.trim()) return DEFAULT_MODEL_SCAN_INTERVAL_MS;
  const parsed = Number(raw.trim());
  if (!Number.isFinite(parsed) || parsed <= 0) {
    return DEFAULT_MODEL_SCAN_INTERVAL_MS;
  }
  return Math.max(
    MIN_MODEL_SCAN_INTERVAL_MS,
    Math.min(MAX_MODEL_SCAN_INTERVAL_MS, Math.round(parsed)),
  );
}

function shellSingleQuote(value: string): string {
  return `'${value.replace(/'/g, `'\\''`)}'`;
}

/**
 * Build a portable POSIX `sh` script (zero Python, zero `jq`, zero GNU-only
 * `find`/`stat`/`timeout` assumptions) that:
 * - Verifies every candidate root (default caches + configured `modelDirs`) is
 *   local-backed after physical symlink resolution (`cd -P && pwd -P`), failing
 *   closed if `df` cannot prove a local filesystem and rejecting NFS/SMB/CIFS/
 *   AFP/SSHFS/WebDAV/FUSE network mounts cleanly (`ROOT_SKIP_UNSAFE`).
 * - Prevents double-counting across exact AND nested/overlapping physical roots.
 * - Uses bounded in-process POSIX traversal (zero eager `find` buffering, zero
 *   unquoted filename globbing, enforcing `MAX_DIRS`, `MAX_ENTRIES`, `MAX_OUT`,
 *   and `MAX_SEC` on every directory and file).
 * - Enforces same-device (`_root_dev`) and non-symlink directory checks on every
 *   descent step across HF, Ollama, LM Studio, MLX, and custom roots.
 * - Emits `OLLAMA_PARTIAL` whenever any Ollama dir/manifest/blob is symlinked,
 *   unreadable, oversized, cross-device, or depth-limited so orphan candidates
 *   are strictly `null` unless the scan is 100% complete.
 * - Never emits raw `$HOME`, `/Users/<name>`, `/home/<name>`, or configured
 *   `modelDirs` paths — only safe logical `rootLabel` identifiers and relative paths.
 */
export function buildModelScanScript(
  node: Pick<NodeConfig, "platform" | "modelDirs">,
): string {
  const isMac = node.platform === "apple-silicon";
  const customDirCalls = (node.modelDirs ?? [])
    .slice(0, 16)
    .map(
      (dir, i) =>
        `scan_dir_root ${shellSingleQuote(dir)} custom custom-${i + 1}`,
    )
    .join("\n");

  return [
    "export LC_ALL=C",
    "START_SEC=$(date +%s 2>/dev/null || echo 0)",
    `MAX_OUT=${MODEL_SCAN_MAX_OUTPUT_BYTES - 100_000}`,
    `MAX_ENTRIES=${MODEL_SCAN_MAX_ENTRIES}`,
    `MAX_DIRS=${MODEL_SCAN_MAX_DIRS}`,
    `MAX_SEC=${SCRIPT_SOFT_WALL_LIMIT_SEC}`,
    "OUT_BYTES=0",
    "ENTRIES=0",
    "DIRS=0",
    "TRUNC=0",
    'SEEN_PHYS=""',
    "",
    'STAT_MODE="none"',
    "if stat -c '%d:%i %s %b' / >/dev/null 2>&1; then",
    '  STAT_MODE="gnu"',
    "elif stat -f '%d:%i %z %b' / >/dev/null 2>&1; then",
    '  STAT_MODE="bsd"',
    "fi",
    "",
    "check_budget() {",
    '  [ "$TRUNC" -eq 1 ] && return 1',
    '  if [ "$ENTRIES" -ge "$MAX_ENTRIES" ]; then',
    '    TRUNC=1; printf "BUDGET_TRUNCATED\\tentries\\n"; return 1',
    "  fi",
    '  if [ "$DIRS" -ge "$MAX_DIRS" ]; then',
    '    TRUNC=1; printf "BUDGET_TRUNCATED\\tdirs\\n"; return 1',
    "  fi",
    '  if [ "$OUT_BYTES" -ge "$MAX_OUT" ]; then',
    '    TRUNC=1; printf "BUDGET_TRUNCATED\\toutput\\n"; return 1',
    "  fi",
    '  if [ "$START_SEC" -gt 0 ]; then',
    '    _now=$(date +%s 2>/dev/null || echo 0)',
    '    if [ "$_now" -gt 0 ] && [ $((_now - START_SEC)) -ge "$MAX_SEC" ]; then',
    '      TRUNC=1; printf "BUDGET_TRUNCATED\\ttime\\n"; return 1',
    "    fi",
    "  fi",
    "  return 0",
    "}",
    "",
    "emit_line() {",
    '  [ "$TRUNC" -eq 1 ] && return 1',
    '  _len=${#1}',
    '  OUT_BYTES=$((OUT_BYTES + _len + 1))',
    '  if [ "$OUT_BYTES" -ge "$MAX_OUT" ]; then',
    '    TRUNC=1; printf "BUDGET_TRUNCATED\\toutput\\n"; return 1',
    "  fi",
    '  printf "%s\\n" "$1"',
    "  return 0",
    "}",
    "",
    "stat_dev() {",
    '  if [ "$STAT_MODE" = "gnu" ]; then',
    '    stat -c "%d" -- "$1" 2>/dev/null || true',
    '  elif [ "$STAT_MODE" = "bsd" ]; then',
    '    stat -f "%d" -- "$1" 2>/dev/null || true',
    "  else",
    '    printf ""',
    "  fi",
    "}",
    "",
    "same_dev() {",
    '  [ "$STAT_MODE" = "none" ] && return 0',
    '  [ -n "$2" ] || return 1',
    '  _sd=$(stat_dev "$1")',
    '  [ -n "$_sd" ] && [ "$_sd" = "$2" ]',
    "}",
    "",
    "stat_file() {",
    '  _st_devino="0:0"; _st_size=0; _st_alloc=-1; _st_blk=""',
    '  if [ "$STAT_MODE" = "gnu" ]; then',
    '    _st_out=$(stat -c "%d:%i %s %b" -- "$1" 2>/dev/null) || return 1',
    '    _st_ifs="$IFS"; IFS=" "; set -- $_st_out; IFS="$_st_ifs"',
    '    _st_devino="${1:-0:0}"; _st_size="${2:-0}"; _st_blk="${3:-}"',
    '  elif [ "$STAT_MODE" = "bsd" ]; then',
    '    _st_out=$(stat -f "%d:%i %z %b" -- "$1" 2>/dev/null) || return 1',
    '    _st_ifs="$IFS"; IFS=" "; set -- $_st_out; IFS="$_st_ifs"',
    '    _st_devino="${1:-0:0}"; _st_size="${2:-0}"; _st_blk="${3:-}"',
    "  else",
    '    _st_size=$(wc -c < "$1" 2>/dev/null | tr -d " ") || return 1',
    '    [ -n "$_st_size" ] || _st_size=0',
    "  fi",
    '  case "$_st_blk" in',
    '    ""|*[!0-9]*) _st_alloc=-1 ;;',
    '    *) _st_alloc=$((_st_blk * 512)) ;;',
    "  esac",
    "  return 0",
    "}",
    "",
    "is_phys_exact_seen() {",
    '  _chk="$1"',
    '  [ -n "$SEEN_PHYS" ] || return 1',
    '  _pe_ifs="$IFS"; IFS="',
    '"',
    "  set -f",
    '  for _sp in $SEEN_PHYS; do',
    '    [ -n "$_sp" ] || continue',
    '    if [ "$_chk" = "$_sp" ]; then set +f; IFS="$_pe_ifs"; return 0; fi',
    "  done",
    "  set +f",
    '  IFS="$_pe_ifs"',
    "  return 1",
    "}",
    "",
    "is_phys_covered() {",
    '  _chk="$1"',
    '  [ -n "$SEEN_PHYS" ] || return 1',
    '  _pc_ifs="$IFS"; IFS="',
    '"',
    "  set -f",
    '  for _sp in $SEEN_PHYS; do',
    '    [ -n "$_sp" ] || continue',
    '    if [ "$_chk" = "$_sp" ]; then set +f; IFS="$_pc_ifs"; return 0; fi',
    '    case "$_chk" in',
    '      "$_sp"/*) set +f; IFS="$_pc_ifs"; return 0 ;;',
    "    esac",
    "  done",
    "  set +f",
    '  IFS="$_pc_ifs"',
    "  return 1",
    "}",
    "",
    "is_network_fs_or_dev() {",
    '  _fst=$(printf "%s" "$1" | tr "A-Z" "a-z")',
    '  _dev="$2"',
    '  case "$_fst" in',
    "    nfs|nfs3|nfs4|cifs|smb|smb2|smb3|smbfs|afp|afpfs|sshfs|fuse.sshfs|webdav|webdavfs|davfs|fuse.davfs|glusterfs|fuse.glusterfs|ceph|fuse.ceph|rclone|fuse.rclone|ncpfs|ocfs2|gfs2|lustre|beegfs|osxfuse|macfuse|fuse-t)",
    "      return 0 ;;",
    "  esac",
    '  case "$_dev" in',
    '    //*|*://*) return 0 ;;',
    '    /*) ;;',
    '    *:*/*) return 0 ;;',
    "  esac",
    "  return 1",
    "}",
    "",
    "# Returns: 0=ok local (_phys & _root_dev set), 1=unsafe network/unknown skipped, 2=missing, 3=inaccessible, 4=already covered",
    "verify_local_root() {",
    '  _cand="$1"; _rkind="$2"; _rlabel="$3"; _phys=""; _root_dev=""',
    '  [ -n "$_cand" ] || return 2',
    '  [ -e "$_cand" ] || [ -L "$_cand" ] || return 2',
    '  if [ ! -e "$_cand" ]; then return 2; fi',
    '  [ -d "$_cand" ] || return 2',
    '  if [ ! -r "$_cand" ] || [ ! -x "$_cand" ]; then',
    '    emit_line "ROOT_INACCESSIBLE	$_rkind	$_rlabel"',
    "    return 3",
    "  fi",
    '  _phys=$(cd -P -- "$_cand" 2>/dev/null && pwd -P)',
    '  if [ -z "$_phys" ]; then',
    '    emit_line "ROOT_INACCESSIBLE	$_rkind	$_rlabel"',
    "    return 3",
    "  fi",
    '  if is_phys_covered "$_phys"; then',
    "    return 4",
    "  fi",
    '  _df_dev=""; _df_fs=""; _df_mp=""',
    '  _df_line=$(df -T -P -- "$_phys" 2>/dev/null | awk \'NR==2 {print $1 "\\t" $2}\')',
    '  if [ -n "$_df_line" ]; then',
    '    _df_dev=$(printf "%s" "$_df_line" | cut -f1)',
    '    _df_fs=$(printf "%s" "$_df_line" | cut -f2)',
    "  else",
    '    _df_p=$(df -P -- "$_phys" 2>/dev/null | awk \'NR==2 {d=$1; $1=$2=$3=$4=$5=""; sub(/^[ \\t]+/, ""); print d "\\t" $0}\')',
    '    _df_dev=$(printf "%s" "$_df_p" | cut -f1)',
    '    _df_mp=$(printf "%s" "$_df_p" | cut -f2-)',
    '    if [ -n "$_df_mp" ]; then',
    '      _df_fs=$(mount 2>/dev/null | awk -v mp="$_df_mp" \'{ idx=index($0, " on " mp " ("); if (idx>0) { s=substr($0, idx+length(" on " mp " (")); sub(/[,)].*/, "", s); print s; exit } }\')',
    "    fi",
    "  fi",
    "  # Fail closed when filesystem cannot be verified as local",
    '  if [ -z "$_df_fs" ] && [ -z "$_df_dev" ]; then',
    '    emit_line "ROOT_SKIP_UNSAFE	$_rkind	$_rlabel	unknown-fs"',
    "    return 1",
    "  fi",
    '  if [ -z "$_df_fs" ]; then',
    '    case "$_df_dev" in',
    "      /dev/*) ;;",
    '      *) emit_line "ROOT_SKIP_UNSAFE	$_rkind	$_rlabel	unknown-fs"; return 1 ;;',
    "    esac",
    "  fi",
    '  if is_network_fs_or_dev "$_df_fs" "$_df_dev"; then',
    '    emit_line "ROOT_SKIP_UNSAFE	$_rkind	$_rlabel	network-fs"',
    "    return 1",
    "  fi",
    '  if [ "$STAT_MODE" != "none" ]; then',
    '    _root_dev=$(stat_dev "$_phys")',
    '    if [ -z "$_root_dev" ]; then',
    '      emit_line "ROOT_SKIP_UNSAFE	$_rkind	$_rlabel	unknown-dev"',
    "      return 1",
    "    fi",
    "  fi",
    '  SEEN_PHYS="${SEEN_PHYS}${SEEN_PHYS:+',
    '}${_phys}"',
    '  emit_line "ROOT_SCANNED	$_rkind	$_rlabel"',
    "  return 0",
    "}",
    "",
    "emit_hf_snap_entry() {",
    '  _hs_f="$1"; _hs_rel="$2"',
    '  check_budget || return 1',
    '  ENTRIES=$((ENTRIES + 1))',
    '  if [ -L "$_hs_f" ]; then',
    '    _ltgt=$(readlink "$_hs_f" 2>/dev/null || true)',
    '    emit_line "HF_SNAP_FILE	$_hf_label	$_rname	$_snap_rev	$_hs_rel	link	$_ltgt	0:0	0	-1" || return 1',
    '    if [ "$_hs_rel" = "config.json" ] && [ "$_cfg_emitted" -eq 0 ]; then',
    '      case "$_ltgt" in',
    '        ../../blobs/*|../../../blobs/*)',
    '          _cblob=${_ltgt##*/}',
    '          case "$_cblob" in',
    "            */*|*..*) ;;",
    "            *)",
    '              if [ -f "$_repo/blobs/$_cblob" ] && [ ! -L "$_repo/blobs/$_cblob" ] && same_dev "$_repo/blobs/$_cblob" "$_root_dev"; then',
    `                _cjson=$(head -c ${SCRIPT_MAX_CONFIG_BYTES} "$_repo/blobs/$_cblob" 2>/dev/null | tr '\\000-\\037' ' ')`,
    '                _cfg_emitted=1',
    '                emit_line "HF_CONFIG	$_hf_label	$_rname	$_cjson" || return 1',
    "              fi ;;",
    "          esac ;;",
    "      esac",
    "    fi",
    '  elif [ -f "$_hs_f" ] && same_dev "$_hs_f" "$_root_dev"; then',
    '    stat_file "$_hs_f" || return 0',
    '    emit_line "HF_SNAP_FILE	$_hf_label	$_rname	$_snap_rev	$_hs_rel	file		$_st_devino	$_st_size	$_st_alloc" || return 1',
    '    if [ "$_hs_rel" = "config.json" ] && [ "$_cfg_emitted" -eq 0 ]; then',
    `      _cjson=$(head -c ${SCRIPT_MAX_CONFIG_BYTES} "$_hs_f" 2>/dev/null | tr '\\000-\\037' ' ')`,
    '      _cfg_emitted=1',
    '      emit_line "HF_CONFIG	$_hf_label	$_rname	$_cjson" || return 1',
    "    fi",
    "  fi",
    "  return 0",
    "}",
    "",
    "scan_hf_root() {",
    '  check_budget || return 0',
    '  verify_local_root "$1" "hf-cache" "$2" || return 0',
    '  _hf_root="$_phys"; _hf_label="$2"',
    '  DIRS=$((DIRS + 1))',
    '  for _repo in "$_hf_root"/models--*; do',
    '    check_budget || return 0',
    '    [ -d "$_repo" ] || continue',
    '    [ -L "$_repo" ] && continue',
    '    same_dev "$_repo" "$_root_dev" || continue',
    '    if [ ! -r "$_repo" ] || [ ! -x "$_repo" ]; then emit_line "ROOT_INACCESSIBLE	hf-cache	$_hf_label"; continue; fi',
    '    DIRS=$((DIRS + 1))',
    '    _rname=${_repo##*/}',
    '    if [ -d "$_repo/blobs" ] && [ ! -L "$_repo/blobs" ] && same_dev "$_repo/blobs" "$_root_dev"; then',
    '      DIRS=$((DIRS + 1))',
    '      for _bf in "$_repo/blobs"/*; do',
    '        check_budget || return 0',
    '        [ -f "$_bf" ] || continue',
    '        [ -L "$_bf" ] && continue',
    '        same_dev "$_bf" "$_root_dev" || continue',
    '        _bname=${_bf##*/}',
    '        stat_file "$_bf" || continue',
    '        _is_inc=0',
    '        case "$_bname" in *.incomplete|*.part) _is_inc=1 ;; esac',
    '        ENTRIES=$((ENTRIES + 1))',
    '        emit_line "HF_BLOB	$_hf_label	$_rname	$_bname	$_st_devino	$_st_size	$_st_alloc	$_is_inc" || return 0',
    "      done",
    "    fi",
    '    _ref=""',
    '    if [ -f "$_repo/refs/main" ] && [ ! -L "$_repo/refs/main" ] && same_dev "$_repo/refs/main" "$_root_dev"; then',
    '      _ref=$(head -c 128 "$_repo/refs/main" 2>/dev/null | tr -d "\\r\\n\\t ")',
    '      [ -n "$_ref" ] && emit_line "HF_REF	$_hf_label	$_rname	$_ref"',
    "    fi",
    '    if [ -d "$_repo/snapshots" ] && [ ! -L "$_repo/snapshots" ] && same_dev "$_repo/snapshots" "$_root_dev"; then',
    '      _snap_dir=""; _snap_rev=""',
    '      if [ -n "$_ref" ] && [ -d "$_repo/snapshots/$_ref" ] && [ ! -L "$_repo/snapshots/$_ref" ] && same_dev "$_repo/snapshots/$_ref" "$_root_dev"; then',
    '        _snap_dir="$_repo/snapshots/$_ref"',
    '        _snap_rev="$_ref"',
    "      else",
    '        for _sd in "$_repo/snapshots"/*; do',
    '          [ -d "$_sd" ] && [ ! -L "$_sd" ] && same_dev "$_sd" "$_root_dev" && _snap_dir="$_sd" && _snap_rev=${_sd##*/} && break',
    "        done",
    "      fi",
    '      if [ -n "$_snap_dir" ]; then',
    '        DIRS=$((DIRS + 1))',
    '        _cfg_emitted=0',
    '        for _sf1 in "$_snap_dir"/*; do',
    '          check_budget || return 0',
    '          [ -e "$_sf1" ] || [ -L "$_sf1" ] || continue',
    '          _srel1=${_sf1#"$_snap_dir"/}',
    '          if [ -d "$_sf1" ] && [ ! -L "$_sf1" ]; then',
    '            same_dev "$_sf1" "$_root_dev" || continue',
    '            [ -r "$_sf1" ] && [ -x "$_sf1" ] || continue',
    '            DIRS=$((DIRS + 1))',
    '            for _sf2 in "$_sf1"/*; do',
    '              check_budget || return 0',
    '              [ -e "$_sf2" ] || [ -L "$_sf2" ] || continue',
    '              [ -d "$_sf2" ] && [ ! -L "$_sf2" ] && continue',
    '              _srel2=${_sf2#"$_snap_dir"/}',
    '              emit_hf_snap_entry "$_sf2" "$_srel2" || return 0',
    "            done",
    "          else",
    '            emit_hf_snap_entry "$_sf1" "$_srel1" || return 0',
    "          fi",
    "        done",
    "      fi",
    "    fi",
    "  done",
    "}",
    "",
    "emit_ollama_manifest() {",
    '  _om_f="$1"; _om_rel="$2"',
    '  check_budget || return 1',
    '  if [ -L "$_om_f" ] || [ ! -r "$_om_f" ]; then',
    '    emit_line "OLLAMA_PARTIAL	$_ol_label	manifest-unreadable" || return 1',
    "    return 0",
    "  fi",
    '  if ! same_dev "$_om_f" "$_root_dev"; then',
    '    emit_line "OLLAMA_PARTIAL	$_ol_label	manifest-cross-dev" || return 1',
    "    return 0",
    "  fi",
    '  if ! stat_file "$_om_f"; then',
    '    emit_line "OLLAMA_PARTIAL	$_ol_label	manifest-stat-failed" || return 1',
    "    return 0",
    "  fi",
    `  if [ "$_st_size" -gt ${SCRIPT_MAX_MANIFEST_BYTES} ]; then`,
    '    emit_line "OLLAMA_PARTIAL	$_ol_label	manifest-oversized" || return 1',
    "    return 0",
    "  fi",
    `  _mjson=$(head -c ${SCRIPT_MAX_MANIFEST_BYTES} "$_om_f" 2>/dev/null | tr '\\000-\\037' ' ')`,
    '  ENTRIES=$((ENTRIES + 1))',
    '  emit_line "OLLAMA_MANIFEST	$_ol_label	$_om_rel	$_mjson" || return 1',
    "  return 0",
    "}",
    "",
    "scan_ollama_root() {",
    '  check_budget || return 0',
    '  verify_local_root "$1" "ollama" "$2" || return 0',
    '  _ol_root="$_phys"; _ol_label="$2"',
    '  DIRS=$((DIRS + 1))',
    '  if [ -L "$_ol_root/blobs" ]; then',
    '    emit_line "OLLAMA_PARTIAL	$_ol_label	symlink-blobs" || return 0',
    '  elif [ -d "$_ol_root/blobs" ]; then',
    '    if [ ! -r "$_ol_root/blobs" ] || [ ! -x "$_ol_root/blobs" ] || ! same_dev "$_ol_root/blobs" "$_root_dev"; then',
    '      emit_line "OLLAMA_PARTIAL	$_ol_label	blobs-inaccessible" || return 0',
    "    else",
    '      DIRS=$((DIRS + 1))',
    '      for _bf in "$_ol_root/blobs"/sha256-*; do',
    '        check_budget || return 0',
    '        [ -e "$_bf" ] || [ -L "$_bf" ] || continue',
    '        if [ -L "$_bf" ] || [ ! -f "$_bf" ] || ! same_dev "$_bf" "$_root_dev"; then',
    '          emit_line "OLLAMA_PARTIAL	$_ol_label	blob-skipped" || return 0',
    "          continue",
    "        fi",
    '        _bname=${_bf##*/}',
    '        stat_file "$_bf" || { emit_line "OLLAMA_PARTIAL	$_ol_label	blob-stat-failed" || return 0; continue; }',
    '        ENTRIES=$((ENTRIES + 1))',
    '        emit_line "OLLAMA_BLOB	$_ol_label	$_bname	$_st_devino	$_st_size	$_st_alloc" || return 0',
    "      done",
    "    fi",
    "  fi",
    '  if [ -L "$_ol_root/manifests" ]; then',
    '    emit_line "OLLAMA_PARTIAL	$_ol_label	symlink-manifests" || return 0',
    '  elif [ -d "$_ol_root/manifests" ]; then',
    '    if [ ! -r "$_ol_root/manifests" ] || [ ! -x "$_ol_root/manifests" ] || ! same_dev "$_ol_root/manifests" "$_root_dev"; then',
    '      emit_line "OLLAMA_PARTIAL	$_ol_label	manifests-inaccessible" || return 0',
    "    else",
    '      _om_base="$_ol_root/manifests"',
    '      DIRS=$((DIRS + 1))',
    '      for _o1 in "$_om_base"/*; do',
    '        check_budget || return 0',
    '        [ -e "$_o1" ] || [ -L "$_o1" ] || continue',
    '        if [ -L "$_o1" ]; then emit_line "OLLAMA_PARTIAL	$_ol_label	symlink-entry" || return 0; continue; fi',
    '        if [ -f "$_o1" ]; then emit_ollama_manifest "$_o1" "${_o1#"$_om_base"/}" || return 0; continue; fi',
    '        [ -d "$_o1" ] || continue',
    '        if [ ! -r "$_o1" ] || [ ! -x "$_o1" ] || ! same_dev "$_o1" "$_root_dev"; then emit_line "OLLAMA_PARTIAL	$_ol_label	dir-skipped" || return 0; continue; fi',
    '        DIRS=$((DIRS + 1))',
    '        for _o2 in "$_o1"/*; do',
    '          check_budget || return 0',
    '          [ -e "$_o2" ] || [ -L "$_o2" ] || continue',
    '          if [ -L "$_o2" ]; then emit_line "OLLAMA_PARTIAL	$_ol_label	symlink-entry" || return 0; continue; fi',
    '          if [ -f "$_o2" ]; then emit_ollama_manifest "$_o2" "${_o2#"$_om_base"/}" || return 0; continue; fi',
    '          [ -d "$_o2" ] || continue',
    '          if [ ! -r "$_o2" ] || [ ! -x "$_o2" ] || ! same_dev "$_o2" "$_root_dev"; then emit_line "OLLAMA_PARTIAL	$_ol_label	dir-skipped" || return 0; continue; fi',
    '          DIRS=$((DIRS + 1))',
    '          for _o3 in "$_o2"/*; do',
    '            check_budget || return 0',
    '            [ -e "$_o3" ] || [ -L "$_o3" ] || continue',
    '            if [ -L "$_o3" ]; then emit_line "OLLAMA_PARTIAL	$_ol_label	symlink-entry" || return 0; continue; fi',
    '            if [ -f "$_o3" ]; then emit_ollama_manifest "$_o3" "${_o3#"$_om_base"/}" || return 0; continue; fi',
    '            [ -d "$_o3" ] || continue',
    '            if [ ! -r "$_o3" ] || [ ! -x "$_o3" ] || ! same_dev "$_o3" "$_root_dev"; then emit_line "OLLAMA_PARTIAL	$_ol_label	dir-skipped" || return 0; continue; fi',
    '            DIRS=$((DIRS + 1))',
    '            for _o4 in "$_o3"/*; do',
    '              check_budget || return 0',
    '              [ -e "$_o4" ] || [ -L "$_o4" ] || continue',
    '              if [ -L "$_o4" ]; then emit_line "OLLAMA_PARTIAL	$_ol_label	symlink-entry" || return 0; continue; fi',
    '              if [ -f "$_o4" ]; then emit_ollama_manifest "$_o4" "${_o4#"$_om_base"/}" || return 0; continue; fi',
    '              if [ -d "$_o4" ]; then emit_line "OLLAMA_PARTIAL	$_ol_label	depth-limit" || return 0; fi',
    "            done",
    "          done",
    "        done",
    "      done",
    "    fi",
    "  fi",
    "}",
    "",
    "emit_dir_file() {",
    '  _df_f="$1"',
    '  check_budget || return 1',
    '  [ -f "$_df_f" ] || return 0',
    '  [ -L "$_df_f" ] && return 0',
    '  same_dev "$_df_f" "$_root_dev" || return 0',
    '  _df_rel=${_df_f#"$_dr_root"/}',
    '  _df_base=${_df_rel##*/}',
    '  case "$_df_base" in',
    "    *.gguf|*.GGUF|*.safetensors|pytorch_model*.bin|consolidated*.pth|consolidated*.pt|weights*.npz|model*.npz|*.gguf.incomplete|*.gguf.part|*.safetensors.incomplete|*.safetensors.part|*.incomplete|*.part)",
    '      stat_file "$_df_f" || return 0',
    '      ENTRIES=$((ENTRIES + 1))',
    '      emit_line "DIR_FILE	$_dr_kind	$_dr_label	$_df_rel	$_st_devino	$_st_size	$_st_alloc" || return 1 ;;',
    "    config.json)",
    '      stat_file "$_df_f" || return 0',
    `      if [ "$_st_size" -le ${SCRIPT_MAX_CONFIG_BYTES} ]; then`,
    '        _df_rdir=$(dirname "$_df_rel")',
    `        _cjson=$(head -c ${SCRIPT_MAX_CONFIG_BYTES} "$_df_f" 2>/dev/null | tr '\\000-\\037' ' ')`,
    '        ENTRIES=$((ENTRIES + 1))',
    '        emit_line "DIR_CONFIG	$_dr_kind	$_dr_label	$_df_rdir	$_cjson" || return 1',
    "      fi ;;",
    "  esac",
    "  return 0",
    "}",
    "",
    "can_descend_subdir() {",
    '  _cd_d="$1"',
    '  [ -d "$_cd_d" ] || return 1',
    '  [ -L "$_cd_d" ] && return 1',
    '  same_dev "$_cd_d" "$_root_dev" || return 1',
    '  if [ ! -r "$_cd_d" ] || [ ! -x "$_cd_d" ]; then',
    '    emit_line "ROOT_INACCESSIBLE	$_dr_kind	$_dr_label" || true',
    "    return 1",
    "  fi",
    '  _cd_phys=$(cd -P -- "$_cd_d" 2>/dev/null && pwd -P)',
    '  if [ -n "$_cd_phys" ] && is_phys_exact_seen "$_cd_phys"; then',
    "    return 1",
    "  fi",
    "  return 0",
    "}",
    "",
    "scan_dir_root() {",
    '  check_budget || return 0',
    '  verify_local_root "$1" "$2" "$3" || return 0',
    '  _dr_root="$_phys"; _dr_kind="$2"; _dr_label="$3"',
    '  DIRS=$((DIRS + 1))',
    '  for _e1 in "$_dr_root"/*; do',
    '    check_budget || return 0',
    '    [ -e "$_e1" ] || continue',
    '    if [ -f "$_e1" ]; then emit_dir_file "$_e1" || return 0; continue; fi',
    '    can_descend_subdir "$_e1" || continue',
    '    DIRS=$((DIRS + 1))',
    '    for _e2 in "$_e1"/*; do',
    '      check_budget || return 0',
    '      [ -e "$_e2" ] || continue',
    '      if [ -f "$_e2" ]; then emit_dir_file "$_e2" || return 0; continue; fi',
    '      can_descend_subdir "$_e2" || continue',
    '      DIRS=$((DIRS + 1))',
    '      for _e3 in "$_e2"/*; do',
    '        check_budget || return 0',
    '        [ -e "$_e3" ] || continue',
    '        if [ -f "$_e3" ]; then emit_dir_file "$_e3" || return 0; continue; fi',
    '        can_descend_subdir "$_e3" || continue',
    '        DIRS=$((DIRS + 1))',
    '        for _e4 in "$_e3"/*; do',
    '          check_budget || return 0',
    '          [ -e "$_e4" ] || continue',
    '          if [ -f "$_e4" ]; then emit_dir_file "$_e4" || return 0; continue; fi',
    "        done",
    "      done",
    "    done",
    "  done",
    "}",
    "",
    "# 1. Hugging Face Hub cache",
    '[ -n "${HF_HUB_CACHE:-}" ] && scan_hf_root "$HF_HUB_CACHE" "hf-cache"',
    '[ -n "${HF_HOME:-}" ] && scan_hf_root "$HF_HOME/hub" "hf-cache"',
    '[ -n "${HOME:-}" ] && scan_hf_root "$HOME/.cache/huggingface/hub" "hf-cache"',
    "",
    "# 2. Ollama models (user + Linux system service path)",
    '[ -n "${OLLAMA_MODELS:-}" ] && scan_ollama_root "$OLLAMA_MODELS" "ollama"',
    '[ -n "${HOME:-}" ] && scan_ollama_root "$HOME/.ollama/models" "ollama"',
    ...(isMac
      ? []
      : ['scan_ollama_root "/usr/share/ollama/.ollama/models" "ollama-system"']),
    "",
    "# 3. LM Studio & MLX default caches",
    '[ -n "${HOME:-}" ] && scan_dir_root "$HOME/.lmstudio/models" "lmstudio" "lmstudio"',
    '[ -n "${HOME:-}" ] && scan_dir_root "$HOME/.cache/lm-studio/models" "lmstudio" "lmstudio"',
    '[ -n "${HOME:-}" ] && scan_dir_root "$HOME/.cache/mlx" "mlx-cache" "mlx-cache"',
    "",
    "# 4. User-configured custom modelDirs",
    ...(customDirCalls ? [customDirCalls] : []),
    "exit 0",
  ].join("\n");
}

function parseNonNegInt(raw: string | undefined): number | null {
  if (!raw) return null;
  const n = Number(raw.trim());
  if (!Number.isFinite(n) || n < 0) return null;
  return Math.floor(n);
}

function safeParseJsonObject(raw: string): Record<string, unknown> | null {
  if (!raw || raw.length > SCRIPT_MAX_MANIFEST_BYTES) return null;
  try {
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed === "object" && parsed !== null && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
    return null;
  } catch {
    return null;
  }
}

function hasExplicitMlxConfigEvidence(
  config: Record<string, unknown> | null,
): { isMlx: boolean; quantization: string | null } {
  if (!config) return { isMlx: false, quantization: null };
  const quant = config.quantization;
  if (
    typeof quant === "object" &&
    quant !== null &&
    !Array.isArray(quant)
  ) {
    const qObj = quant as Record<string, unknown>;
    if (typeof qObj.bits === "number" && Number.isFinite(qObj.bits)) {
      const hasMlxShape =
        typeof qObj.group_size === "number" ||
        typeof config.model_type === "string";
      if (hasMlxShape) {
        return {
          isMlx: true,
          quantization: `${Math.round(qObj.bits)}bit`,
        };
      }
    }
  }
  const qCfg = config.quantization_config;
  if (
    typeof qCfg === "object" &&
    qCfg !== null &&
    !Array.isArray(qCfg)
  ) {
    const qcObj = qCfg as Record<string, unknown>;
    if (
      typeof qcObj.quant_method === "string" &&
      qcObj.quant_method.trim().toLowerCase() === "mlx"
    ) {
      const bits =
        typeof qcObj.bits === "number" && Number.isFinite(qcObj.bits)
          ? `${Math.round(qcObj.bits)}bit`
          : null;
      return { isMlx: true, quantization: bits };
    }
    if (
      typeof qcObj.quant_method === "string" &&
      qcObj.quant_method.trim().length > 0
    ) {
      return {
        isMlx: false,
        quantization: qcObj.quant_method.trim().toUpperCase().slice(0, 32),
      };
    }
  }
  return { isMlx: false, quantization: null };
}

function parseHfRepoDirName(repoDirName: string): string {
  const stripped = repoDirName.replace(/^models--/, "");
  const parts = stripped.split("--").filter((p) => p.length > 0);
  if (parts.length >= 2) {
    return sanitizeModelDisplayName(`${parts[0]}/${parts.slice(1).join("--")}`);
  }
  return sanitizeModelDisplayName(stripped);
}

const SAFE_HF_BLOB_LINK_RE = /^(?:\.\.\/)+blobs\/([A-Za-z0-9._-]+)$/;
const SHA256_HEX_RE = /^[0-9a-f]{64}$/i;
const RECOGNIZED_NON_SAFETENSORS_WEIGHT_RE =
  /^(?:pytorch_model.*|consolidated.*|weights.*|model.*)\.(?:bin|pt|pth|npz)$/i;

function computeSetDigest(digests: readonly string[]): string | null {
  if (digests.length === 0) return null;
  if (digests.length === 1) return `sha256:${digests[0]!.toLowerCase()}`;
  const sorted = Array.from(new Set(digests.map((d) => d.toLowerCase()))).sort();
  const hash = crypto
    .createHash("sha256")
    .update(sorted.join(","))
    .digest("hex");
  return `sha256-set:${hash.slice(0, 32)}`;
}

function parseOllamaRelManifestName(relPath: string): string {
  const parts = relPath
    .split("/")
    .map((p) => p.trim())
    .filter((p) => p.length > 0 && p !== "." && p !== "..");
  if (parts.length >= 4) {
    const ns = parts[parts.length - 3]!;
    const name = parts[parts.length - 2]!;
    const tag = parts[parts.length - 1]!;
    const modelPart = ns === "library" ? name : `${ns}/${name}`;
    return sanitizeModelDisplayName(`${modelPart}:${tag}`);
  }
  if (parts.length >= 2) {
    return sanitizeModelDisplayName(
      `${parts[parts.length - 2]}:${parts[parts.length - 1]}`,
    );
  }
  return sanitizeModelDisplayName(relPath);
}

function isValidRootKind(raw: string): raw is ModelCacheRootKind {
  return (
    raw === "hf-cache" ||
    raw === "ollama" ||
    raw === "lmstudio" ||
    raw === "mlx-cache" ||
    raw === "custom"
  );
}

function sanitizeRootLabel(raw: string): string {
  const cleaned = raw.replace(/[^a-zA-Z0-9._-]/g, "").slice(0, 32);
  return cleaned || "custom";
}

function sanitizeBoundedRelDir(relDir: string): string {
  const parts = relDir
    .split("/")
    .map((p) => p.trim())
    .filter((p) => p.length > 0 && p !== "." && p !== "..");
  if (parts.length === 0) return "";
  return sanitizeModelDisplayName(parts.slice(-2).join("/"));
}

export interface ParseModelScanOptions {
  scannedAt?: number;
  byteTruncated?: boolean;
}

/**
 * Pure parser converting structured scanner stdout into a privacy-safe
 * `NodeModelInventory`. All JSON parsing (HF `config.json`, Ollama manifests)
 * happens centrally here in Node with strict bounds and error handling.
 */
export function parseModelScanOutput(
  stdout: string,
  node: Pick<NodeConfig, "id" | "name" | "platform">,
  options?: ParseModelScanOptions,
): NodeModelInventory {
  const scannedAt = options?.scannedAt ?? Date.now();
  let truncated = Boolean(options?.byteTruncated);
  let partial = false;
  let rootsScanned = 0;
  let rootsSkippedUnsafe = 0;

  interface HfBlobRec {
    blobName: string;
    devIno: string | null;
    logicalBytes: number;
    allocatedBytes: number | null;
    incomplete: boolean;
  }
  interface HfSnapFileRec {
    rev: string;
    relPath: string;
    kind: "link" | "file";
    blobName: string | null;
    devIno: string | null;
    logicalBytes: number;
    allocatedBytes: number | null;
  }
  interface HfRepoAcc {
    rootLabel: string;
    repoDirName: string;
    blobs: Map<string, HfBlobRec>;
    refMain: string | null;
    snapFiles: HfSnapFileRec[];
    configJson: Record<string, unknown> | null;
  }
  const hfRepos = new Map<string, HfRepoAcc>();

  interface OllamaBlobRec {
    digest: string;
    devIno: string | null;
    logicalBytes: number;
    allocatedBytes: number | null;
  }
  interface OllamaManifestRec {
    relPath: string;
    jsonRaw: string;
  }
  interface OllamaRootAcc {
    rootLabel: string;
    blobs: Map<string, OllamaBlobRec>;
    manifests: OllamaManifestRec[];
    incompleteScan: boolean;
  }
  const ollamaRoots = new Map<string, OllamaRootAcc>();

  interface DirFileRec {
    rootKind: ModelCacheRootKind;
    rootLabel: string;
    relPath: string;
    devIno: string | null;
    logicalBytes: number;
    allocatedBytes: number | null;
  }
  const dirFiles: DirFileRec[] = [];
  const dirConfigs = new Map<string, Record<string, unknown>>();

  const lines = stdout.split(/\r?\n/);
  for (const rawLine of lines) {
    if (!rawLine) continue;
    const cols = rawLine.split("\t");
    const tag = cols[0];

    if (tag === "BUDGET_TRUNCATED") {
      truncated = true;
      continue;
    }
    if (tag === "ROOT_SCANNED") {
      rootsScanned += 1;
      const rKind = cols[1] ?? "";
      const rLabel = sanitizeRootLabel(cols[2] ?? "root");
      if (rKind === "ollama" && !ollamaRoots.has(rLabel)) {
        ollamaRoots.set(rLabel, {
          rootLabel: rLabel,
          blobs: new Map(),
          manifests: [],
          incompleteScan: false,
        });
      }
      continue;
    }
    if (tag === "ROOT_SKIP_UNSAFE") {
      rootsSkippedUnsafe += 1;
      continue;
    }
    if (tag === "ROOT_INACCESSIBLE") {
      partial = true;
      const rKind = cols[1] ?? "";
      const rLabel = sanitizeRootLabel(cols[2] ?? "root");
      if (rKind === "ollama") {
        let acc = ollamaRoots.get(rLabel);
        if (!acc) {
          acc = {
            rootLabel: rLabel,
            blobs: new Map(),
            manifests: [],
            incompleteScan: true,
          };
          ollamaRoots.set(rLabel, acc);
        } else {
          acc.incompleteScan = true;
        }
      }
      continue;
    }
    if (tag === "OLLAMA_PARTIAL") {
      partial = true;
      const rLabel = sanitizeRootLabel(cols[1] ?? "ollama");
      let acc = ollamaRoots.get(rLabel);
      if (!acc) {
        acc = {
          rootLabel: rLabel,
          blobs: new Map(),
          manifests: [],
          incompleteScan: true,
        };
        ollamaRoots.set(rLabel, acc);
      } else {
        acc.incompleteScan = true;
      }
      continue;
    }

    if (tag === "HF_BLOB" && cols.length >= 8) {
      const rootLabel = sanitizeRootLabel(cols[1] ?? "hf-cache");
      const repoDirName = cols[2] ?? "";
      const blobName = cols[3] ?? "";
      const devIno = cols[4] && cols[4] !== "0:0" ? cols[4] : null;
      const logicalBytes = parseNonNegInt(cols[5]) ?? 0;
      const allocatedBytes = parseNonNegInt(cols[6]);
      const incomplete = cols[7] === "1" || /\.(?:incomplete|part)$/i.test(blobName);
      if (!repoDirName || !blobName) continue;
      const key = `${rootLabel}\0${repoDirName}`;
      let acc = hfRepos.get(key);
      if (!acc) {
        acc = {
          rootLabel,
          repoDirName,
          blobs: new Map(),
          refMain: null,
          snapFiles: [],
          configJson: null,
        };
        hfRepos.set(key, acc);
      }
      acc.blobs.set(blobName, {
        blobName,
        devIno,
        logicalBytes,
        allocatedBytes,
        incomplete,
      });
      continue;
    }

    if (tag === "HF_REF" && cols.length >= 4) {
      const rootLabel = sanitizeRootLabel(cols[1] ?? "hf-cache");
      const repoDirName = cols[2] ?? "";
      const rev = (cols[3] ?? "").trim();
      if (!repoDirName || !rev) continue;
      const key = `${rootLabel}\0${repoDirName}`;
      let acc = hfRepos.get(key);
      if (!acc) {
        acc = {
          rootLabel,
          repoDirName,
          blobs: new Map(),
          refMain: null,
          snapFiles: [],
          configJson: null,
        };
        hfRepos.set(key, acc);
      }
      if (/^[0-9a-f]{7,64}$/i.test(rev)) {
        acc.refMain = rev.toLowerCase();
      }
      continue;
    }

    if (tag === "HF_SNAP_FILE" && cols.length >= 10) {
      const rootLabel = sanitizeRootLabel(cols[1] ?? "hf-cache");
      const repoDirName = cols[2] ?? "";
      const rev = (cols[3] ?? "").trim();
      const relPath = (cols[4] ?? "").trim();
      const kind = cols[5] === "link" ? "link" : "file";
      const linkTarget = cols[6] ?? "";
      const devIno = cols[7] && cols[7] !== "0:0" ? cols[7] : null;
      const logicalBytes = parseNonNegInt(cols[8]) ?? 0;
      const allocatedBytes = parseNonNegInt(cols[9]);
      if (!repoDirName || !relPath) continue;

      let blobName: string | null = null;
      if (kind === "link") {
        // Strictly validate symlink stays inside ../blobs/<name> (reject arbitrary traversal!)
        const m = SAFE_HF_BLOB_LINK_RE.exec(linkTarget.trim());
        if (!m || !m[1] || m[1].includes("..")) {
          continue;
        }
        blobName = m[1];
      }

      const key = `${rootLabel}\0${repoDirName}`;
      let acc = hfRepos.get(key);
      if (!acc) {
        acc = {
          rootLabel,
          repoDirName,
          blobs: new Map(),
          refMain: null,
          snapFiles: [],
          configJson: null,
        };
        hfRepos.set(key, acc);
      }
      acc.snapFiles.push({
        rev,
        relPath,
        kind,
        blobName,
        devIno,
        logicalBytes,
        allocatedBytes,
      });
      continue;
    }

    if (tag === "HF_CONFIG" && cols.length >= 4) {
      const rootLabel = sanitizeRootLabel(cols[1] ?? "hf-cache");
      const repoDirName = cols[2] ?? "";
      const rawJson = cols.slice(3).join("\t");
      const parsed = safeParseJsonObject(rawJson);
      if (parsed && repoDirName) {
        const key = `${rootLabel}\0${repoDirName}`;
        let acc = hfRepos.get(key);
        if (!acc) {
          acc = {
            rootLabel,
            repoDirName,
            blobs: new Map(),
            refMain: null,
            snapFiles: [],
            configJson: null,
          };
          hfRepos.set(key, acc);
        }
        acc.configJson = parsed;
      }
      continue;
    }

    if (tag === "OLLAMA_BLOB" && cols.length >= 6) {
      const rootLabel = sanitizeRootLabel(cols[1] ?? "ollama");
      const blobFileName = (cols[2] ?? "").trim();
      const devIno = cols[3] && cols[3] !== "0:0" ? cols[3] : null;
      const logicalBytes = parseNonNegInt(cols[4]) ?? 0;
      const allocatedBytes = parseNonNegInt(cols[5]);
      if (!blobFileName.startsWith("sha256-")) continue;
      const digest = `sha256:${blobFileName.slice("sha256-".length).toLowerCase()}`;
      let acc = ollamaRoots.get(rootLabel);
      if (!acc) {
        acc = {
          rootLabel,
          blobs: new Map(),
          manifests: [],
          incompleteScan: false,
        };
        ollamaRoots.set(rootLabel, acc);
      }
      acc.blobs.set(digest, {
        digest,
        devIno,
        logicalBytes,
        allocatedBytes,
      });
      continue;
    }

    if (tag === "OLLAMA_MANIFEST" && cols.length >= 4) {
      const rootLabel = sanitizeRootLabel(cols[1] ?? "ollama");
      const relPath = (cols[2] ?? "").trim();
      const jsonRaw = cols.slice(3).join("\t");
      if (!relPath) continue;
      let acc = ollamaRoots.get(rootLabel);
      if (!acc) {
        acc = {
          rootLabel,
          blobs: new Map(),
          manifests: [],
          incompleteScan: false,
        };
        ollamaRoots.set(rootLabel, acc);
      }
      acc.manifests.push({ relPath, jsonRaw });
      continue;
    }

    if (tag === "DIR_FILE" && cols.length >= 7) {
      const rawKind = cols[1] ?? "custom";
      const rootKind: ModelCacheRootKind = isValidRootKind(rawKind)
        ? rawKind
        : "custom";
      const rootLabel = sanitizeRootLabel(cols[2] ?? rootKind);
      const relPath = (cols[3] ?? "").trim();
      const devIno = cols[4] && cols[4] !== "0:0" ? cols[4] : null;
      const logicalBytes = parseNonNegInt(cols[5]) ?? 0;
      const allocatedBytes = parseNonNegInt(cols[6]);
      if (!relPath) continue;
      dirFiles.push({
        rootKind,
        rootLabel,
        relPath,
        devIno,
        logicalBytes,
        allocatedBytes,
      });
      continue;
    }

    if (tag === "DIR_CONFIG" && cols.length >= 5) {
      const rootLabel = sanitizeRootLabel(cols[2] ?? "custom");
      const relDir = (cols[3] ?? ".").trim();
      const rawJson = cols.slice(4).join("\t");
      const parsed = safeParseJsonObject(rawJson);
      if (parsed) {
        dirConfigs.set(`${rootLabel}\0${relDir}`, parsed);
      }
      continue;
    }
  }

  const entries: ModelInventoryEntry[] = [];
  const globalSeenAllocDevIno = new Set<string>();
  let totalAllocatedSum = 0;
  let hasUnknownAllocated = false;
  let totalIncompleteBytes = 0;

  const accountAllocated = (
    devIno: string | null,
    allocatedBytes: number | null,
  ) => {
    if (allocatedBytes === null) {
      hasUnknownAllocated = true;
      return;
    }
    if (devIno !== null) {
      if (globalSeenAllocDevIno.has(devIno)) return;
      globalSeenAllocDevIno.add(devIno);
    }
    totalAllocatedSum += allocatedBytes;
  };

  // --- 1. Build Hugging Face Hub entries (strict blob dedup, zero symlink double-counting) ---
  for (const repo of hfRepos.values()) {
    const repoModelId = parseHfRepoDirName(repo.repoDirName);
    const seenRepoBlobDevIno = new Set<string>();
    let repoIncompleteBytes = 0;
    let totalCompleteBlobLogical = 0;
    let totalCompleteBlobAlloc = 0;
    let repoHasUnknownAlloc = false;
    const allCompleteSha256s: string[] = [];
    const repoCompleteBlobs: Array<{ devIno: string | null; allocatedBytes: number | null }> = [];

    for (const blob of repo.blobs.values()) {
      const isDup = blob.devIno !== null && seenRepoBlobDevIno.has(blob.devIno);
      if (blob.devIno !== null) seenRepoBlobDevIno.add(blob.devIno);
      if (isDup) continue;

      if (blob.incomplete) {
        repoIncompleteBytes += blob.logicalBytes;
        totalIncompleteBytes += blob.logicalBytes;
        continue;
      }

      totalCompleteBlobLogical += blob.logicalBytes;
      if (blob.allocatedBytes !== null) {
        totalCompleteBlobAlloc += blob.allocatedBytes;
      } else {
        repoHasUnknownAlloc = true;
      }
      repoCompleteBlobs.push({
        devIno: blob.devIno,
        allocatedBytes: blob.allocatedBytes,
      });
      if (SHA256_HEX_RE.test(blob.blobName)) {
        allCompleteSha256s.push(blob.blobName);
      }
    }

    // Check snapshot files for GGUFs vs safetensors/MLX/PyTorch (including HF_HUB_DISABLE_SYMLINKS=1 regular files)
    const ggufSnapInputs: GgufShardFileInput[] = [];
    const regularSnapAllocList: Array<{ devIno: string | null; allocatedBytes: number | null }> = [];
    let safetensorsCount = 0;
    let pytorchCount = 0;
    let npzCount = 0;
    let firstSnapRev: string | null = repo.refMain;
    const weightSha256s: string[] = [];

    for (const sf of repo.snapFiles) {
      if (!firstSnapRev && /^[0-9a-f]{7,64}$/i.test(sf.rev)) {
        firstSnapRev = sf.rev.toLowerCase();
      }
      const lower = sf.relPath.toLowerCase();
      const linkedBlob = sf.blobName ? repo.blobs.get(sf.blobName) : undefined;
      if (sf.kind === "link" && (!linkedBlob || linkedBlob.incomplete)) {
        continue;
      }
      const logical = sf.kind === "link" ? linkedBlob!.logicalBytes : sf.logicalBytes;
      const alloc = sf.kind === "link" ? linkedBlob!.allocatedBytes : sf.allocatedBytes;
      const devIno = sf.kind === "link" ? linkedBlob!.devIno : sf.devIno;
      const digest =
        sf.kind === "link" && sf.blobName && SHA256_HEX_RE.test(sf.blobName)
          ? `sha256:${sf.blobName.toLowerCase()}`
          : null;

      // Account non-symlink snapshot files (e.g., HF_HUB_DISABLE_SYMLINKS=1) into repo totals
      if (sf.kind === "file") {
        const isDupRegular = devIno !== null && seenRepoBlobDevIno.has(devIno);
        if (devIno !== null) seenRepoBlobDevIno.add(devIno);
        if (!isDupRegular) {
          if (lower.endsWith(".incomplete") || lower.endsWith(".part")) {
            repoIncompleteBytes += logical;
            totalIncompleteBytes += logical;
            continue;
          }
          totalCompleteBlobLogical += logical;
          if (alloc !== null) {
            totalCompleteBlobAlloc += alloc;
          } else {
            repoHasUnknownAlloc = true;
          }
          regularSnapAllocList.push({ devIno, allocatedBytes: alloc });
        }
      }

      if (lower.endsWith(".gguf")) {
        ggufSnapInputs.push({
          filename: sf.relPath,
          logicalBytes: logical,
          allocatedBytes: alloc,
          devIno,
          contentDigest: digest,
          groupPrefix: "",
        });
      } else if (lower.endsWith(".safetensors")) {
        safetensorsCount += 1;
        if (sf.blobName && SHA256_HEX_RE.test(sf.blobName)) {
          weightSha256s.push(sf.blobName);
        }
      } else if (lower.endsWith(".npz")) {
        npzCount += 1;
        if (sf.blobName && SHA256_HEX_RE.test(sf.blobName)) {
          weightSha256s.push(sf.blobName);
        }
      } else if (lower.endsWith(".bin") || lower.endsWith(".pt") || lower.endsWith(".pth")) {
        pytorchCount += 1;
        if (sf.blobName && SHA256_HEX_RE.test(sf.blobName)) {
          weightSha256s.push(sf.blobName);
        }
      }
    }

    if (ggufSnapInputs.length > 0) {
      // Account ONLY allocated bytes of emitted GGUF snapshot files/blobs (not unreferenced repo blobs)
      for (const inp of ggufSnapInputs) {
        accountAllocated(inp.devIno ?? null, inp.allocatedBytes ?? null);
      }
      const grouped = groupGgufShards(ggufSnapInputs);
      for (const g of grouped) {
        const displayName = sanitizeModelDisplayName(g.baseName);
        const selfContainedComplete =
          g.complete &&
          (grouped.length > 1 || repoIncompleteBytes === 0) &&
          (!truncated || g.shardCount === 1);
        entries.push({
          id: makeOpaqueModelId(
            "mdl",
            `${node.id}:hf:${repo.rootLabel}:${repo.repoDirName}:${g.baseName}`,
          ),
          modelId: sanitizeModelDisplayName(`${repoModelId}/${g.baseName}`),
          displayName,
          format: "gguf",
          quantization: g.quantization,
          rootKind: "hf-cache",
          rootLabel: repo.rootLabel,
          logicalBytes: g.logicalBytes,
          allocatedBytes: g.allocatedBytes,
          incompleteBytes: grouped.length === 1 ? repoIncompleteBytes : 0,
          complete: selfContainedComplete,
          auxiliary: g.auxiliary,
          contentDigest: g.contentDigest,
          revision: firstSnapRev,
          shardCount: g.shardCount,
          states: { cached: true, catalog: false, loaded: false, active: false },
        });
      }
      continue;
    }

    if (totalCompleteBlobLogical === 0 && repoIncompleteBytes === 0) {
      continue;
    }

    for (const item of [...repoCompleteBlobs, ...regularSnapAllocList]) {
      accountAllocated(item.devIno, item.allocatedBytes);
    }

    const cfgMlx = hasExplicitMlxConfigEvidence(repo.configJson);
    const isMlxRepoName = repoModelId.toLowerCase().startsWith("mlx-community/");
    let format: ModelArtifactFormat = "unknown";
    if (cfgMlx.isMlx || (isMlxRepoName && (safetensorsCount > 0 || npzCount > 0))) {
      format = "mlx";
    } else if (safetensorsCount > 0) {
      format = "safetensors";
    } else if (pytorchCount > 0) {
      format = "pytorch";
    }

    const quantization =
      cfgMlx.quantization ?? extractGgufQuantization(repoModelId);
    const shardCount =
      safetensorsCount > 0
        ? safetensorsCount
        : npzCount > 0
          ? npzCount
          : pytorchCount > 0
            ? pytorchCount
            : null;
    const digestCandidates =
      weightSha256s.length > 0 ? weightSha256s : allCompleteSha256s;

    entries.push({
      id: makeOpaqueModelId("mdl", `${node.id}:hf:${repo.rootLabel}:${repo.repoDirName}`),
      modelId: repoModelId,
      displayName: repoModelId,
      format,
      quantization,
      rootKind: "hf-cache",
      rootLabel: repo.rootLabel,
      logicalBytes: totalCompleteBlobLogical,
      allocatedBytes: repoHasUnknownAlloc ? null : totalCompleteBlobAlloc,
      incompleteBytes: repoIncompleteBytes,
      // On truncated scans, multi-file repos cannot be assumed complete
      complete: !truncated && totalCompleteBlobLogical > 0 && repoIncompleteBytes === 0,
      auxiliary: false,
      contentDigest: computeSetDigest(digestCandidates),
      revision: firstSnapRev,
      shardCount,
      states: { cached: true, catalog: false, loaded: false, active: false },
    });
  }

  // --- 2. Build Ollama entries & orphan blob candidates (strictly complete non-truncated scans only) ---
  let ollamaManifestParseErrors = 0;
  let ollamaOrphanTotal = 0;
  let hasCompleteOllamaRoot = false;
  let anyIncompleteOllamaRoot = false;

  for (const olRoot of ollamaRoots.values()) {
    const referencedDigests = new Set<string>();
    let rootManifestErrors = 0;
    if (olRoot.incompleteScan) {
      anyIncompleteOllamaRoot = true;
    }

    for (const mf of olRoot.manifests) {
      const parsed = safeParseJsonObject(mf.jsonRaw);
      if (!parsed) {
        ollamaManifestParseErrors += 1;
        rootManifestErrors += 1;
        partial = true;
        continue;
      }

      const modelName = parseOllamaRelManifestName(mf.relPath);
      const manifestDigests = new Set<string>();
      const configObj =
        typeof parsed.config === "object" && parsed.config !== null
          ? (parsed.config as Record<string, unknown>)
          : null;
      if (typeof configObj?.digest === "string" && configObj.digest.startsWith("sha256:")) {
        manifestDigests.add(configObj.digest.toLowerCase());
      }

      let primaryModelDigest: string | null = null;
      let largestLayerSize = -1;
      const layers = Array.isArray(parsed.layers) ? parsed.layers : [];
      for (const rawLayer of layers) {
        if (typeof rawLayer !== "object" || rawLayer === null) continue;
        const layer = rawLayer as Record<string, unknown>;
        if (typeof layer.digest !== "string" || !layer.digest.startsWith("sha256:")) {
          continue;
        }
        const d = layer.digest.toLowerCase();
        manifestDigests.add(d);
        const mediaType =
          typeof layer.mediaType === "string" ? layer.mediaType : "";
        const declaredSize =
          typeof layer.size === "number" && Number.isFinite(layer.size)
            ? layer.size
            : 0;
        if (mediaType === "application/vnd.ollama.image.model") {
          primaryModelDigest = d;
        } else if (primaryModelDigest === null && declaredSize > largestLayerSize) {
          largestLayerSize = declaredSize;
          primaryModelDigest = d;
        }
      }

      let logicalBytes = 0;
      let allocBytes = 0;
      let unknownAlloc = false;
      let allPresent = manifestDigests.size > 0;
      const seenMfDevIno = new Set<string>();

      for (const d of manifestDigests) {
        referencedDigests.add(d);
        const blob = olRoot.blobs.get(d);
        if (!blob) {
          allPresent = false;
          continue;
        }
        const isDup = blob.devIno !== null && seenMfDevIno.has(blob.devIno);
        if (blob.devIno !== null) seenMfDevIno.add(blob.devIno);
        if (isDup) continue;
        logicalBytes += blob.logicalBytes;
        if (blob.allocatedBytes !== null) {
          allocBytes += blob.allocatedBytes;
        } else {
          unknownAlloc = true;
        }
        accountAllocated(blob.devIno, blob.allocatedBytes);
      }

      entries.push({
        id: makeOpaqueModelId("mdl", `${node.id}:ollama:${olRoot.rootLabel}:${mf.relPath}`),
        modelId: modelName,
        displayName: modelName,
        format: "ollama",
        quantization: extractGgufQuantization(modelName),
        rootKind: "ollama",
        rootLabel: olRoot.rootLabel,
        logicalBytes,
        allocatedBytes: unknownAlloc ? null : allocBytes,
        incompleteBytes: 0,
        complete: !truncated && !olRoot.incompleteScan && allPresent,
        auxiliary: false,
        contentDigest: primaryModelDigest,
        revision: null,
        shardCount: null,
        states: { cached: true, catalog: false, loaded: false, active: false },
      });
    }

    if (rootManifestErrors === 0 && !olRoot.incompleteScan) {
      hasCompleteOllamaRoot = true;
      const seenOrphanDevIno = new Set<string>();
      for (const blob of olRoot.blobs.values()) {
        if (referencedDigests.has(blob.digest)) continue;
        const isDup = blob.devIno !== null && seenOrphanDevIno.has(blob.devIno);
        if (blob.devIno !== null) seenOrphanDevIno.add(blob.devIno);
        if (isDup) continue;
        ollamaOrphanTotal += blob.logicalBytes;
        accountAllocated(blob.devIno, blob.allocatedBytes);
      }
    }
  }

  // --- 3. Build directory-based roots (lmstudio, mlx-cache, custom) ---
  interface DirGroupAcc {
    rootKind: ModelCacheRootKind;
    rootLabel: string;
    relDir: string;
    ggufFiles: GgufShardFileInput[];
    weightFiles: DirFileRec[];
    incompleteBytes: number;
  }
  const dirGroups = new Map<string, DirGroupAcc>();

  for (const df of dirFiles) {
    const slashIdx = df.relPath.lastIndexOf("/");
    const relDir = slashIdx >= 0 ? df.relPath.slice(0, slashIdx) : ".";
    const baseName = slashIdx >= 0 ? df.relPath.slice(slashIdx + 1) : df.relPath;
    const key = `${df.rootKind}\0${df.rootLabel}\0${relDir}`;
    let grp = dirGroups.get(key);
    if (!grp) {
      grp = {
        rootKind: df.rootKind,
        rootLabel: df.rootLabel,
        relDir,
        ggufFiles: [],
        weightFiles: [],
        incompleteBytes: 0,
      };
      dirGroups.set(key, grp);
    }

    const lower = baseName.toLowerCase();
    if (lower.endsWith(".incomplete") || lower.endsWith(".part")) {
      grp.incompleteBytes += df.logicalBytes;
      totalIncompleteBytes += df.logicalBytes;
      continue;
    }

    if (lower.endsWith(".gguf")) {
      accountAllocated(df.devIno, df.allocatedBytes);
      grp.ggufFiles.push({
        filename: df.relPath,
        logicalBytes: df.logicalBytes,
        allocatedBytes: df.allocatedBytes,
        devIno: df.devIno,
        groupPrefix: relDir === "." ? "" : relDir,
      });
    } else if (
      lower.endsWith(".safetensors") ||
      RECOGNIZED_NON_SAFETENSORS_WEIGHT_RE.test(baseName)
    ) {
      grp.weightFiles.push(df);
    }
  }

  for (const grp of dirGroups.values()) {
    const boundedRelDir = grp.relDir !== "." ? sanitizeBoundedRelDir(grp.relDir) : "";

    // 3a. GGUF artifacts in this directory (shard-grouped, auxiliary separated)
    if (grp.ggufFiles.length > 0) {
      const grouped = groupGgufShards(grp.ggufFiles);
      for (const g of grouped) {
        const displayName = sanitizeModelDisplayName(g.baseName);
        const modelId = boundedRelDir
          ? sanitizeModelDisplayName(`${boundedRelDir}/${displayName}`)
          : displayName;
        const isComplete =
          g.complete &&
          (grouped.length > 1 ||
            grp.weightFiles.length > 0 ||
            grp.incompleteBytes === 0) &&
          (!truncated || g.shardCount === 1);
        entries.push({
          id: makeOpaqueModelId(
            "mdl",
            `${node.id}:dir:${grp.rootLabel}:${grp.relDir}:${g.baseName}`,
          ),
          modelId,
          displayName,
          format: "gguf",
          quantization: g.quantization,
          rootKind: grp.rootKind,
          rootLabel: grp.rootLabel,
          logicalBytes: g.logicalBytes,
          allocatedBytes: g.allocatedBytes,
          incompleteBytes:
            grouped.length === 1 && grp.weightFiles.length === 0
              ? grp.incompleteBytes
              : 0,
          complete: isComplete,
          auxiliary: g.auxiliary,
          contentDigest: g.contentDigest,
          revision: null,
          shardCount: g.shardCount,
          states: { cached: true, catalog: false, loaded: false, active: false },
        });
      }
    }

    // 3b. Non-GGUF weight files (safetensors / MLX / PyTorch)
    if (grp.weightFiles.length > 0) {
      const cfgObj = dirConfigs.get(`${grp.rootLabel}\0${grp.relDir}`) ?? null;
      const seenDirDevIno = new Set<string>();
      let logicalBytes = 0;
      let allocBytes = 0;
      let unknownAlloc = false;
      let hasSafetensors = false;
      let hasNpz = false;
      let hasPytorch = false;

      for (const wf of grp.weightFiles) {
        const isDup = wf.devIno !== null && seenDirDevIno.has(wf.devIno);
        if (wf.devIno !== null) seenDirDevIno.add(wf.devIno);
        if (isDup) continue;
        logicalBytes += wf.logicalBytes;
        if (wf.allocatedBytes !== null) {
          allocBytes += wf.allocatedBytes;
        } else {
          unknownAlloc = true;
        }
        accountAllocated(wf.devIno, wf.allocatedBytes);
        const lower = wf.relPath.toLowerCase();
        if (lower.endsWith(".safetensors")) hasSafetensors = true;
        else if (lower.endsWith(".npz")) hasNpz = true;
        else hasPytorch = true;
      }

      const cfgMlx = hasExplicitMlxConfigEvidence(cfgObj);
      const relDirLower = boundedRelDir.toLowerCase();
      const hasMlxNameEvidence =
        grp.rootKind === "mlx-cache" ||
        relDirLower.includes("mlx-community") ||
        /(?:^|\/)mlx[-_]/.test(relDirLower);

      // NEVER assume arbitrary *.safetensors is MLX without explicit MLX evidence!
      let format: ModelArtifactFormat = "unknown";
      if (cfgMlx.isMlx || hasMlxNameEvidence) {
        format = "mlx";
      } else if (hasSafetensors) {
        format = "safetensors";
      } else if (hasPytorch || hasNpz) {
        format = "pytorch";
      }

      // Never expose arbitrary root-level filenames outside a model subdirectory
      const safeId = boundedRelDir || `${grp.rootLabel}-weights`;
      const quantization =
        cfgMlx.quantization ?? extractGgufQuantization(safeId);

      entries.push({
        id: makeOpaqueModelId(
          "mdl",
          `${node.id}:dir:${grp.rootLabel}:${grp.relDir}:weights`,
        ),
        modelId: safeId,
        displayName: safeId,
        format,
        quantization,
        rootKind: grp.rootKind,
        rootLabel: grp.rootLabel,
        logicalBytes,
        allocatedBytes: unknownAlloc ? null : allocBytes,
        incompleteBytes: grp.ggufFiles.length === 0 ? grp.incompleteBytes : 0,
        complete: !truncated && (grp.ggufFiles.length > 0 || grp.incompleteBytes === 0),
        auxiliary: false,
        contentDigest: null,
        revision: null,
        shardCount: grp.weightFiles.length,
        states: { cached: true, catalog: false, loaded: false, active: false },
      });
    }
  }

  entries.sort(
    (a, b) =>
      b.logicalBytes - a.logicalBytes ||
      a.displayName.localeCompare(b.displayName) ||
      a.id.localeCompare(b.id),
  );

  const status: NodeModelInventory["status"] = truncated
    ? "truncated"
    : partial
      ? "partial"
      : "ok";

  const totalLogicalBytes = entries.reduce((sum, e) => sum + e.logicalBytes, 0);
  const totalAllocatedBytes = hasUnknownAllocated ? null : totalAllocatedSum;

  // Strictly null whenever truncated, partial, any Ollama root was incomplete, or any manifest parse failed
  const orphanBlobCandidateBytes =
    status === "ok" &&
    !truncated &&
    hasCompleteOllamaRoot &&
    !anyIncompleteOllamaRoot &&
    ollamaManifestParseErrors === 0
      ? ollamaOrphanTotal
      : null;

  return {
    nodeId: node.id,
    nodeName: node.name,
    platform: node.platform,
    status,
    scannedAt,
    truncated,
    rootsScanned,
    rootsSkippedUnsafe,
    totalLogicalBytes,
    totalAllocatedBytes,
    incompleteBytes: totalIncompleteBytes,
    orphanBlobCandidateBytes,
    models: entries,
  };
}

function makeStatusInventory(
  node: Pick<NodeConfig, "id" | "name" | "platform">,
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

function defaultModelScanExec(
  node: NodeConfig,
  script: string,
  timeoutMs: number,
  options: { signal: AbortSignal; channel: "optional" },
): Promise<SshExecResult> {
  if (node.connection === "local" || node.isLocal) {
    return localExec(script, timeoutMs, `Model cache scan (${node.id})`, {
      signal: options.signal,
    });
  }
  return sshExec(node, script, timeoutMs, {
    signal: options.signal,
    channel: options.channel,
  });
}

function modelScanConfigChanged(prev: NodeConfig, next: NodeConfig): boolean {
  if (Boolean(prev.scanModelCaches) !== Boolean(next.scanModelCaches)) return true;
  if (prev.platform !== next.platform) return true;
  if (prev.host !== next.host) return true;
  if ((prev.sshUser ?? "") !== (next.sshUser ?? "")) return true;
  if ((prev.sshPort ?? null) !== (next.sshPort ?? null)) return true;
  if (prev.connection !== next.connection) return true;
  if (Boolean(prev.isLocal) !== Boolean(next.isLocal)) return true;
  if (prev.enabled !== next.enabled) return true;

  const prevDirs = prev.modelDirs ?? [];
  const nextDirs = next.modelDirs ?? [];
  if (prevDirs.length !== nextDirs.length) return true;
  for (let i = 0; i < prevDirs.length; i += 1) {
    if (prevDirs[i] !== nextDirs[i]) return true;
  }
  return false;
}

function isHttpOnlyNodeConfig(node: NodeConfig): boolean {
  return node.connection === "http" || node.platform === "http-endpoint";
}

interface ScannerNodeEntry {
  nodeId: string;
  config: NodeConfig;
  /** Independent generation guard (separate from hardware collector `configGen`). */
  scanGen: number;
  inFlightAbort: AbortController | null;
  inFlightPromise: Promise<void> | null;
  inventory: NodeModelInventory | null;
  lastAttemptAt: number | null;
}

export interface ModelCacheScannerOptions {
  execFn?: ModelScanExecFn;
  scanIntervalMs?: number;
  outerTimeoutMs?: number;
  maxConcurrent?: number;
  refreshCooldownMs?: number;
  nowMs?: () => number;
}

export interface ModelRefreshResult {
  ok: boolean;
  rateLimited: boolean;
  retryAfterMs?: number;
  triggeredNodes: string[];
  skippedNodes: string[];
}

/**
 * Staggered, strictly opt-in background on-disk model cache scanner managed by
 * `ClusterManager` (never inside 2.5s fast or 10s slow polls).
 */
export class ModelCacheScanner {
  private entries = new Map<string, ScannerNodeEntry>();
  private execFn: ModelScanExecFn;
  private scanIntervalMs: number;
  private outerTimeoutMs: number;
  private maxConcurrent: number;
  private refreshCooldownMs: number;
  private nowMs: () => number;

  private running = false;
  private disposed = false;
  private activeScans = 0;
  private queue: string[] = [];
  private queuedSet = new Set<string>();
  private scheduleTimer: NodeJS.Timeout | null = null;
  private staggerTimers = new Set<NodeJS.Timeout>();
  /** Nullable online-node provider: null = no filter (standalone), non-null empty set = 0 online (skip all). */
  private getOnlineNodeIds: (() => ReadonlySet<string>) | null = null;
  private lastManualRefreshAt: number | null = null;

  constructor(options?: ModelCacheScannerOptions) {
    this.execFn = options?.execFn ?? defaultModelScanExec;
    this.scanIntervalMs =
      options?.scanIntervalMs !== undefined
        ? Math.max(1_000, Math.round(options.scanIntervalMs))
        : parseModelScanIntervalMs();
    this.outerTimeoutMs =
      options?.outerTimeoutMs ?? MODEL_SCAN_OUTER_TIMEOUT_MS;
    this.maxConcurrent = Math.max(
      1,
      options?.maxConcurrent ?? MODEL_SCAN_MAX_CONCURRENT,
    );
    this.refreshCooldownMs =
      options?.refreshCooldownMs ?? MODEL_REFRESH_COOLDOWN_MS;
    this.nowMs = options?.nowMs ?? (() => Date.now());
  }

  private abortAndInvalidate(entry: ScannerNodeEntry): void {
    entry.scanGen += 1;
    if (entry.inFlightAbort) {
      try {
        entry.inFlightAbort.abort();
      } catch {
        // Ignore abort error
      }
      entry.inFlightAbort = null;
    }
    entry.inFlightPromise = null;
    entry.inventory = null;
    entry.lastAttemptAt = null;
    this.removeFromQueue(entry.nodeId);
  }

  private removeFromQueue(nodeId: string): void {
    if (!this.queuedSet.has(nodeId)) return;
    this.queuedSet.delete(nodeId);
    this.queue = this.queue.filter((id) => id !== nodeId);
  }

  private isNodeCurrentlyOnline(
    nodeId: string,
    overrideOnlineSet?: ReadonlySet<string> | null,
  ): boolean {
    if (overrideOnlineSet !== undefined) {
      return overrideOnlineSet === null ? true : overrideOnlineSet.has(nodeId);
    }
    if (this.getOnlineNodeIds === null) return true;
    return this.getOnlineNodeIds().has(nodeId);
  }

  syncNodes(configs: readonly NodeConfig[]): void {
    if (this.disposed) return;
    const nextIds = new Set(configs.map((c) => c.id));

    for (const [id, entry] of Array.from(this.entries.entries())) {
      if (!nextIds.has(id)) {
        this.abortAndInvalidate(entry);
        this.entries.delete(id);
      }
    }

    for (const cfg of configs) {
      const existing = this.entries.get(cfg.id);
      if (!existing) {
        const created: ScannerNodeEntry = {
          nodeId: cfg.id,
          config: structuredClone(cfg),
          scanGen: 1,
          inFlightAbort: null,
          inFlightPromise: null,
          inventory: null,
          lastAttemptAt: null,
        };
        this.entries.set(cfg.id, created);
        if (
          this.running &&
          this.isEligibleForScan(created) &&
          this.isNodeCurrentlyOnline(created.nodeId)
        ) {
          this.enqueueScan(created.nodeId);
        }
        continue;
      }

      if (modelScanConfigChanged(existing.config, cfg)) {
        this.abortAndInvalidate(existing);
        existing.config = structuredClone(cfg);
        if (
          this.running &&
          this.isEligibleForScan(existing) &&
          this.isNodeCurrentlyOnline(existing.nodeId)
        ) {
          this.enqueueScan(existing.nodeId);
        }
      } else {
        existing.config = structuredClone(cfg);
        if (existing.inventory) {
          existing.inventory.nodeName = cfg.name;
        }
      }
    }
  }

  private isEligibleForScan(entry: ScannerNodeEntry): boolean {
    return (
      !this.disposed &&
      entry.config.enabled &&
      !isHttpOnlyNodeConfig(entry.config) &&
      entry.config.scanModelCaches === true
    );
  }

  start(getOnlineNodeIds?: () => ReadonlySet<string>): void {
    if (this.disposed || this.running) return;
    this.running = true;
    if (getOnlineNodeIds) {
      this.getOnlineNodeIds = getOnlineNodeIds;
    }

    let idx = 0;
    for (const entry of this.entries.values()) {
      if (!this.isEligibleForScan(entry)) continue;
      const delay = STAGGER_BASE_DELAY_MS + idx * STAGGER_STEP_MS;
      idx += 1;
      const nodeId = entry.nodeId;
      const t = setTimeout(() => {
        this.staggerTimers.delete(t);
        if (!this.running || this.disposed) return;
        const cur = this.entries.get(nodeId);
        if (!cur || !this.isEligibleForScan(cur)) return;
        if (!this.isNodeCurrentlyOnline(nodeId)) return;
        this.enqueueScan(nodeId);
      }, delay);
      t.unref?.();
      this.staggerTimers.add(t);
    }

    this.scheduleTimer = setInterval(() => {
      if (!this.running || this.disposed) return;
      const now = this.nowMs();
      const online = this.getOnlineNodeIds ? this.getOnlineNodeIds() : null;
      for (const entry of this.entries.values()) {
        if (!this.isEligibleForScan(entry)) continue;
        if (online !== null && !online.has(entry.nodeId)) continue;
        if (
          entry.lastAttemptAt === null ||
          now - entry.lastAttemptAt >= this.scanIntervalMs
        ) {
          this.enqueueScan(entry.nodeId);
        }
      }
    }, 30_000);
    this.scheduleTimer.unref?.();
  }

  stop(): void {
    this.running = false;
    if (this.scheduleTimer) {
      clearInterval(this.scheduleTimer);
      this.scheduleTimer = null;
    }
    for (const t of this.staggerTimers) {
      clearTimeout(t);
    }
    this.staggerTimers.clear();
  }

  dispose(): void {
    this.disposed = true;
    this.stop();
    this.queue = [];
    this.queuedSet.clear();
    for (const entry of this.entries.values()) {
      this.abortAndInvalidate(entry);
    }
    this.entries.clear();
  }

  /**
   * Trigger a rate-limited manual rescan of opted-in online nodes (used by
   * admin-only `POST /api/storage/refresh`).
   */
  triggerManualRefresh(opts?: {
    onlineNodeIds?: ReadonlySet<string> | null;
    nowMs?: number;
  }): ModelRefreshResult {
    const now = opts?.nowMs ?? this.nowMs();
    if (
      this.lastManualRefreshAt !== null &&
      now - this.lastManualRefreshAt < this.refreshCooldownMs
    ) {
      const retryAfterMs =
        this.refreshCooldownMs - (now - this.lastManualRefreshAt);
      return {
        ok: false,
        rateLimited: true,
        retryAfterMs,
        triggeredNodes: [],
        skippedNodes: [],
      };
    }

    this.lastManualRefreshAt = now;
    const onlineSet =
      opts?.onlineNodeIds !== undefined
        ? opts.onlineNodeIds
        : this.getOnlineNodeIds
          ? this.getOnlineNodeIds()
          : null;
    const triggeredNodes: string[] = [];
    const skippedNodes: string[] = [];

    for (const entry of this.entries.values()) {
      if (!this.isEligibleForScan(entry)) {
        skippedNodes.push(entry.nodeId);
        continue;
      }
      if (onlineSet !== null && !onlineSet.has(entry.nodeId)) {
        skippedNodes.push(entry.nodeId);
        continue;
      }
      triggeredNodes.push(entry.nodeId);
      this.enqueueScan(entry.nodeId);
    }

    return {
      ok: true,
      rateLimited: false,
      triggeredNodes,
      skippedNodes,
    };
  }

  /**
   * Directly scan a single opted-in node immediately (single-flight; returns
   * a Promise resolving when that node's scan finishes).
   */
  async scanNodeNow(nodeId: string): Promise<NodeModelInventory | null> {
    if (this.disposed) return null;
    const entry = this.entries.get(nodeId);
    if (!entry) return null;
    if (isHttpOnlyNodeConfig(entry.config)) {
      return makeStatusInventory(entry.config, "unsupported");
    }
    if (!entry.config.enabled || entry.config.scanModelCaches !== true) {
      return makeStatusInventory(entry.config, "disabled");
    }
    if (entry.inFlightPromise) {
      await entry.inFlightPromise;
      return this.getNodeInventory(nodeId);
    }
    this.enqueueScan(nodeId);
    await new Promise<void>((resolve) => {
      const check = () => {
        if (this.disposed) {
          resolve();
          return;
        }
        const cur = this.entries.get(nodeId);
        if (!cur) {
          resolve();
          return;
        }
        if (cur.inFlightPromise) {
          void cur.inFlightPromise.finally(resolve);
          return;
        }
        if (!this.queuedSet.has(nodeId)) {
          resolve();
          return;
        }
        setTimeout(check, 5);
      };
      check();
    });
    return this.getNodeInventory(nodeId);
  }

  private enqueueScan(nodeId: string): void {
    if (this.disposed) return;
    const entry = this.entries.get(nodeId);
    if (!entry || !this.isEligibleForScan(entry)) return;
    if (entry.inFlightAbort !== null || this.queuedSet.has(nodeId)) return;

    this.queuedSet.add(nodeId);
    this.queue.push(nodeId);
    this.drainQueue();
  }

  private drainQueue(): void {
    if (this.disposed) return;
    while (this.activeScans < this.maxConcurrent && this.queue.length > 0) {
      const nodeId = this.queue.shift()!;
      this.queuedSet.delete(nodeId);
      const entry = this.entries.get(nodeId);
      if (!entry || !this.isEligibleForScan(entry)) continue;
      if (entry.inFlightAbort !== null) continue;
      this.launchNodeScan(entry);
    }
  }

  private launchNodeScan(entry: ScannerNodeEntry): void {
    const gen = entry.scanGen;
    const ctrl = new AbortController();
    const cfgSnapshot = structuredClone(entry.config);
    entry.inFlightAbort = ctrl;
    entry.lastAttemptAt = this.nowMs();
    this.activeScans += 1;

    const task = (async () => {
      try {
        const script = buildModelScanScript(cfgSnapshot);
        const result = await this.execFn(
          cfgSnapshot,
          script,
          this.outerTimeoutMs,
          { signal: ctrl.signal, channel: "optional" },
        );

        if (
          this.disposed ||
          entry.scanGen !== gen ||
          entry.inFlightAbort !== ctrl ||
          ctrl.signal.aborted
        ) {
          return;
        }

        const rawStdout = result.stdout ?? "";
        const rawBytes = Buffer.byteLength(rawStdout, "utf8");
        let boundedStdout = rawStdout;
        let byteTruncated = false;
        if (rawBytes > MODEL_SCAN_MAX_OUTPUT_BYTES) {
          byteTruncated = true;
          const sliced = Buffer.from(rawStdout, "utf8")
            .subarray(0, MODEL_SCAN_MAX_OUTPUT_BYTES)
            .toString("utf8");
          const lastNl = sliced.lastIndexOf("\n");
          boundedStdout = lastNl > 0 ? sliced.slice(0, lastNl) : sliced;
        }

        const parsed = parseModelScanOutput(boundedStdout, cfgSnapshot, {
          scannedAt: this.nowMs(),
          byteTruncated,
        });

        if (
          this.disposed ||
          entry.scanGen !== gen ||
          entry.inFlightAbort !== ctrl ||
          ctrl.signal.aborted
        ) {
          return;
        }
        entry.inventory = parsed;
      } catch (err) {
        if (
          this.disposed ||
          entry.scanGen !== gen ||
          entry.inFlightAbort !== ctrl ||
          ctrl.signal.aborted ||
          isAbortError(err)
        ) {
          return;
        }
        entry.inventory = {
          nodeId: cfgSnapshot.id,
          nodeName: cfgSnapshot.name,
          platform: cfgSnapshot.platform,
          status: "error",
          scannedAt: this.nowMs(),
          truncated: false,
          rootsScanned: 0,
          rootsSkippedUnsafe: 0,
          totalLogicalBytes: null,
          totalAllocatedBytes: null,
          incompleteBytes: 0,
          orphanBlobCandidateBytes: null,
          models: null,
        };
      } finally {
        this.activeScans = Math.max(0, this.activeScans - 1);
        if (entry.inFlightAbort === ctrl) {
          entry.inFlightAbort = null;
          entry.inFlightPromise = null;
        }
        this.drainQueue();
      }
    })();

    entry.inFlightPromise = task;
  }

  getNodeInventory(nodeId: string): NodeModelInventory | null {
    const entry = this.entries.get(nodeId);
    if (!entry) return null;
    if (isHttpOnlyNodeConfig(entry.config)) {
      return makeStatusInventory(entry.config, "unsupported");
    }
    if (!entry.config.enabled || entry.config.scanModelCaches !== true) {
      return makeStatusInventory(entry.config, "disabled");
    }
    return entry.inventory ? structuredClone(entry.inventory) : null;
  }

  getAllInventories(): Map<string, NodeModelInventory> {
    const out = new Map<string, NodeModelInventory>();
    for (const entry of this.entries.values()) {
      const inv = this.getNodeInventory(entry.nodeId);
      if (inv) {
        out.set(entry.nodeId, inv);
      }
    }
    return out;
  }
}
