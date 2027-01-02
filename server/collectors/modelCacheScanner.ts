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
  validateGgufShardSet,
  type GgufShardFileInput,
} from "../../shared/gguf.ts";
import {
  makeOpaqueModelId,
  sanitizeAllowedQuantization,
  sanitizeModelDisplayName,
  sanitizePublicDigest,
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
/** Maximum visited/emitted directory entries per node scan. */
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
 * Wrap a POSIX `sh` script in explicit `sh -c '...'` so remote hosts whose
 * default login shell is `zsh` (e.g. macOS) never hit zsh word-splitting or
 * `NOMATCH` glob errors.
 */
export function wrapPosixShCommand(script: string): string {
  return `sh -c ${shellSingleQuote(script)}`;
}

/**
 * Build a portable POSIX `sh` script (zero Python, zero `jq`, zero GNU-only
 * `find`/`stat`/`timeout` assumptions) that:
 * - Verifies every candidate root (default caches + configured `modelDirs`) is
 *   on a positively allowlisted local filesystem after physical symlink resolution
 *   (`cd -P && pwd -P`), failing closed if `stat` or `df` cannot prove a local FS
 *   or if the physical root resolves to `/` (`ROOT_SKIP_UNSAFE`).
 * - Assigns each distinct physical root a unique scan-local `rootKey` (`r1`, `r2`, ...)
 *   alongside its display `rootLabel`, preventing internal collisions across distinct
 *   roots sharing a label while preventing double-counting across nested roots.
 * - Charges EVERY visited directory entry (`VISITED_ENTRIES`) against whole-node
 *   traversal budgets (`MAX_ENTRIES`, `MAX_DIRS`, `MAX_OUT`, `MAX_SEC`), throttling
 *   `date +%s` subprocess checks to every 32 ticks.
 * - Enforces fail-closed `same_dev` and non-symlink checks on every ancestor &
 *   descent step, validates HF `refs/main` and exact snapshot symlink depth, rejects
 *   tab/newline-bearing filenames before emission, and emits `OLLAMA_PARTIAL` /
 *   `OLLAMA_INCOMPLETE` so orphan blob bytes are strictly conservative.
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
    "TAB=$(printf '\\t')",
    "CR=$(printf '\\r')",
    "NL='",
    "'",
    "START_SEC=$(date +%s 2>/dev/null || echo 0)",
    `MAX_OUT=${MODEL_SCAN_MAX_OUTPUT_BYTES - 100_000}`,
    `MAX_ENTRIES=${MODEL_SCAN_MAX_ENTRIES}`,
    `MAX_DIRS=${MODEL_SCAN_MAX_DIRS}`,
    `MAX_SEC=${SCRIPT_SOFT_WALL_LIMIT_SEC}`,
    "OUT_BYTES=0",
    "ENTRIES=0",
    "VISITED_ENTRIES=0",
    "DIRS=0",
    "BUDGET_TICKS=0",
    "TRUNC=0",
    "ROOT_SEQ=0",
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
    '  if [ "$ENTRIES" -ge "$MAX_ENTRIES" ] || [ "$VISITED_ENTRIES" -ge "$MAX_ENTRIES" ]; then',
    '    TRUNC=1; printf "BUDGET_TRUNCATED\\tentries\\n"; return 1',
    "  fi",
    '  if [ "$DIRS" -ge "$MAX_DIRS" ]; then',
    '    TRUNC=1; printf "BUDGET_TRUNCATED\\tdirs\\n"; return 1',
    "  fi",
    '  if [ "$OUT_BYTES" -ge "$MAX_OUT" ]; then',
    '    TRUNC=1; printf "BUDGET_TRUNCATED\\toutput\\n"; return 1',
    "  fi",
    '  BUDGET_TICKS=$((BUDGET_TICKS + 1))',
    '  if [ "$START_SEC" -gt 0 ] && [ $((BUDGET_TICKS % 32)) -eq 0 ]; then',
    '    _now=$(date +%s 2>/dev/null || echo 0)',
    '    if [ "$_now" -gt 0 ] && [ $((_now - START_SEC)) -ge "$MAX_SEC" ]; then',
    '      TRUNC=1; printf "BUDGET_TRUNCATED\\ttime\\n"; return 1',
    "    fi",
    "  fi",
    "  return 0",
    "}",
    "",
    "charge_visit() {",
    '  VISITED_ENTRIES=$((VISITED_ENTRIES + 1))',
    "  check_budget",
    "}",
    "",
    "has_unsafe_field_chars() {",
    '  case "$1" in',
    '    *"$TAB"*|*"$NL"*|*"$CR"*) return 0 ;;',
    "  esac",
    "  return 1",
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
    "# Fail-closed same-device check (uses _sdev_val so caller loop vars like _sd are never clobbered)",
    "same_dev() {",
    '  [ "$STAT_MODE" != "none" ] || return 1',
    '  [ -n "$2" ] || return 1',
    '  _sdev_val=$(stat_dev "$1")',
    '  [ -n "$_sdev_val" ] && [ "$_sdev_val" = "$2" ]',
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
    "    return 1",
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
    "# Positive allowlist of verified local filesystems (rejects fuse.s3fs, unknown FUSE, network FS, empty/ambiguous df)",
    "is_allowed_local_fs() {",
    '  _fst=$(printf "%s" "$1" | tr "A-Z" "a-z")',
    '  _dev="$2"',
    '  [ -n "$_fst" ] || return 1',
    '  [ -n "$_dev" ] || return 1',
    '  case "$_dev" in',
    '    //*|*://*) return 1 ;;',
    '    /*) ;;',
    '    *:*/*) return 1 ;;',
    "  esac",
    '  case "$_fst" in',
    "    apfs|hfs|ext2|ext3|ext4|xfs|btrfs|zfs|f2fs|jfs|reiserfs|ufs|exfat|vfat|msdos|ntfs|ntfs3)",
    "      return 0 ;;",
    "  esac",
    "  return 1",
    "}",
    "",
    "# Returns: 0=ok local (_phys, _root_dev, _root_key set), 1=unsafe skipped, 2=missing, 3=inaccessible, 4=already covered",
    "verify_local_root() {",
    '  _cand="$1"; _rkind="$2"; _rlabel="$3"; _phys=""; _root_dev=""; _root_key=""',
    '  [ -n "$_cand" ] || return 2',
    '  case "$_cand" in',
    '    .|..|*/.|*/./*|*/..|*/../*)',
    '      emit_line "ROOT_SKIP_UNSAFE	$_rkind	$_rlabel	dot-segment"',
    "      return 1 ;;",
    "  esac",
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
    '  if [ "$_phys" = "/" ]; then',
    '    emit_line "ROOT_SKIP_UNSAFE	$_rkind	$_rlabel	root-dir"',
    "    return 1",
    "  fi",
    '  if is_phys_covered "$_phys"; then',
    "    return 4",
    "  fi",
    '  if [ "$STAT_MODE" = "none" ]; then',
    '    emit_line "ROOT_SKIP_UNSAFE	$_rkind	$_rlabel	no-stat"',
    "    return 1",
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
    '  if ! is_allowed_local_fs "$_df_fs" "$_df_dev"; then',
    '    emit_line "ROOT_SKIP_UNSAFE	$_rkind	$_rlabel	non-local-fs"',
    "    return 1",
    "  fi",
    '  _root_dev=$(stat_dev "$_phys")',
    '  if [ -z "$_root_dev" ]; then',
    '    emit_line "ROOT_SKIP_UNSAFE	$_rkind	$_rlabel	unknown-dev"',
    "    return 1",
    "  fi",
    '  ROOT_SEQ=$((ROOT_SEQ + 1))',
    '  _root_key="r${ROOT_SEQ}"',
    '  SEEN_PHYS="${SEEN_PHYS}${SEEN_PHYS:+',
    '}${_phys}"',
    '  emit_line "ROOT_SCANNED	$_root_key	$_rkind	$_rlabel"',
    "  return 0",
    "}",
    "",
    "emit_hf_snap_entry() {",
    '  _hs_f="$1"; _hs_rel="$2"; _hs_depth="$3"',
    '  charge_visit || return 1',
    '  has_unsafe_field_chars "$_hs_rel" && return 0',
    '  ENTRIES=$((ENTRIES + 1))',
    '  if [ -L "$_hs_f" ]; then',
    '    _ltgt=$(readlink "$_hs_f" 2>/dev/null || true)',
    '    has_unsafe_field_chars "$_ltgt" && return 0',
    '    emit_line "HF_SNAP_FILE	$_hf_key	$_hf_label	$_rname	$_snap_rev	$_hs_rel	link	$_ltgt	0:0	0	-1" || return 1',
    '    if [ "$_hs_rel" = "config.json" ] && [ "$_hs_depth" -eq 1 ] && [ "$_cfg_emitted" -eq 0 ]; then',
    '      case "$_ltgt" in',
    '        ../../blobs/*)',
    '          _cblob=${_ltgt#../../blobs/}',
    '          case "$_cblob" in',
    "            ''|*/*|*..*|*[!0-9A-Za-z._-]*) ;;",
    "            *)",
    '              if [ -d "$_repo/blobs" ] && [ ! -L "$_repo/blobs" ] && same_dev "$_repo/blobs" "$_root_dev" && [ -f "$_repo/blobs/$_cblob" ] && [ ! -L "$_repo/blobs/$_cblob" ] && same_dev "$_repo/blobs/$_cblob" "$_root_dev"; then',
    `                _cjson=$(head -c ${SCRIPT_MAX_CONFIG_BYTES} "$_repo/blobs/$_cblob" 2>/dev/null | tr '\\000-\\037' ' ')`,
    '                _cfg_emitted=1',
    '                emit_line "HF_CONFIG	$_hf_key	$_hf_label	$_rname	$_cjson" || return 1',
    "              fi ;;",
    "          esac ;;",
    "      esac",
    "    fi",
    '  elif [ -f "$_hs_f" ] && same_dev "$_hs_f" "$_root_dev"; then',
    '    stat_file "$_hs_f" || return 0',
    '    emit_line "HF_SNAP_FILE	$_hf_key	$_hf_label	$_rname	$_snap_rev	$_hs_rel	file		$_st_devino	$_st_size	$_st_alloc" || return 1',
    '    if [ "$_hs_rel" = "config.json" ] && [ "$_hs_depth" -eq 1 ] && [ "$_cfg_emitted" -eq 0 ]; then',
    `      _cjson=$(head -c ${SCRIPT_MAX_CONFIG_BYTES} "$_hs_f" 2>/dev/null | tr '\\000-\\037' ' ')`,
    '      _cfg_emitted=1',
    '      emit_line "HF_CONFIG	$_hf_key	$_hf_label	$_rname	$_cjson" || return 1',
    "    fi",
    "  fi",
    "  return 0",
    "}",
    "",
    "scan_hf_root() {",
    '  check_budget || return 0',
    '  verify_local_root "$1" "hf-cache" "$2" || return 0',
    '  _hf_root="$_phys"; _hf_label="$2"; _hf_key="$_root_key"',
    '  DIRS=$((DIRS + 1))',
    '  for _repo in "$_hf_root"/models--*; do',
    '    charge_visit || return 0',
    '    [ -d "$_repo" ] || continue',
    '    [ -L "$_repo" ] && continue',
    '    same_dev "$_repo" "$_root_dev" || continue',
    '    _rname=${_repo##*/}',
    '    has_unsafe_field_chars "$_rname" && continue',
    '    if [ ! -r "$_repo" ] || [ ! -x "$_repo" ]; then emit_line "ROOT_INACCESSIBLE	hf-cache	$_hf_label"; continue; fi',
    '    DIRS=$((DIRS + 1))',
    '    if [ -d "$_repo/blobs" ] && [ ! -L "$_repo/blobs" ] && same_dev "$_repo/blobs" "$_root_dev"; then',
    '      DIRS=$((DIRS + 1))',
    '      for _bf in "$_repo/blobs"/*; do',
    '        charge_visit || return 0',
    '        [ -f "$_bf" ] || continue',
    '        [ -L "$_bf" ] && continue',
    '        same_dev "$_bf" "$_root_dev" || continue',
    '        _bname=${_bf##*/}',
    '        has_unsafe_field_chars "$_bname" && continue',
    '        stat_file "$_bf" || continue',
    '        _is_inc=0',
    '        case "$_bname" in *.incomplete|*.part) _is_inc=1 ;; esac',
    '        ENTRIES=$((ENTRIES + 1))',
    '        emit_line "HF_BLOB	$_hf_key	$_hf_label	$_rname	$_bname	$_st_devino	$_st_size	$_st_alloc	$_is_inc" || return 0',
    "      done",
    "    fi",
    '    _ref=""',
    '    if [ -d "$_repo/refs" ] && [ ! -L "$_repo/refs" ] && same_dev "$_repo/refs" "$_root_dev" && [ -f "$_repo/refs/main" ] && [ ! -L "$_repo/refs/main" ] && same_dev "$_repo/refs/main" "$_root_dev"; then',
    '      _ref_raw=$(head -c 128 "$_repo/refs/main" 2>/dev/null | tr -d "\\r\\n\\t ")',
    '      case "$_ref_raw" in',
    '        ""|.|..|*/*|*..*|*[!0-9A-Za-z._-]*) _ref="" ;;',
    '        *) _ref="$_ref_raw" ;;',
    "      esac",
    '      [ -n "$_ref" ] && emit_line "HF_REF	$_hf_key	$_hf_label	$_rname	$_ref"',
    "    fi",
    '    if [ -d "$_repo/snapshots" ] && [ ! -L "$_repo/snapshots" ] && same_dev "$_repo/snapshots" "$_root_dev"; then',
    '      _snap_dir=""; _snap_rev=""',
    '      if [ -n "$_ref" ] && [ -d "$_repo/snapshots/$_ref" ] && [ ! -L "$_repo/snapshots/$_ref" ] && same_dev "$_repo/snapshots/$_ref" "$_root_dev"; then',
    '        _snap_dir="$_repo/snapshots/$_ref"',
    '        _snap_rev="$_ref"',
    "      else",
    '        for _sd in "$_repo/snapshots"/*; do',
    '          charge_visit || return 0',
    '          [ -d "$_sd" ] && [ ! -L "$_sd" ] && same_dev "$_sd" "$_root_dev" || continue',
    '          _sd_name=${_sd##*/}',
    '          case "$_sd_name" in ""|.|..|*/*|*..*|*[!0-9A-Za-z._-]*) continue ;; esac',
    '          _snap_dir="$_sd"; _snap_rev="$_sd_name"; break',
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
    '            charge_visit || return 0',
    '            same_dev "$_sf1" "$_root_dev" || continue',
    '            [ -r "$_sf1" ] && [ -x "$_sf1" ] || continue',
    '            DIRS=$((DIRS + 1))',
    '            for _sf2 in "$_sf1"/*; do',
    '              check_budget || return 0',
    '              [ -e "$_sf2" ] || [ -L "$_sf2" ] || continue',
    '              [ -d "$_sf2" ] && [ ! -L "$_sf2" ] && { charge_visit || return 0; continue; }',
    '              _srel2=${_sf2#"$_snap_dir"/}',
    '              emit_hf_snap_entry "$_sf2" "$_srel2" 2 || return 0',
    "            done",
    "          else",
    '            emit_hf_snap_entry "$_sf1" "$_srel1" 1 || return 0',
    "          fi",
    "        done",
    "      fi",
    "    fi",
    "  done",
    "}",
    "",
    "emit_ollama_manifest() {",
    '  _om_f="$1"; _om_rel="$2"',
    '  charge_visit || return 1',
    '  if has_unsafe_field_chars "$_om_rel"; then',
    '    emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	manifest-unsafe-name" || return 1',
    "    return 0",
    "  fi",
    '  if [ -L "$_om_f" ] || [ ! -r "$_om_f" ]; then',
    '    emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	manifest-unreadable" || return 1',
    "    return 0",
    "  fi",
    '  if ! same_dev "$_om_f" "$_root_dev"; then',
    '    emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	manifest-cross-dev" || return 1',
    "    return 0",
    "  fi",
    '  if ! stat_file "$_om_f"; then',
    '    emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	manifest-stat-failed" || return 1',
    "    return 0",
    "  fi",
    `  if [ "$_st_size" -gt ${SCRIPT_MAX_MANIFEST_BYTES} ]; then`,
    '    emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	manifest-oversized" || return 1',
    "    return 0",
    "  fi",
    `  _mjson=$(head -c ${SCRIPT_MAX_MANIFEST_BYTES} "$_om_f" 2>/dev/null | tr '\\000-\\037' ' ')`,
    '  ENTRIES=$((ENTRIES + 1))',
    '  emit_line "OLLAMA_MANIFEST	$_ol_key	$_ol_label	$_om_rel	$_mjson" || return 1',
    "  return 0",
    "}",
    "",
    "scan_ollama_root() {",
    '  check_budget || return 0',
    '  verify_local_root "$1" "ollama" "$2" || return 0',
    '  _ol_root="$_phys"; _ol_label="$2"; _ol_key="$_root_key"',
    '  DIRS=$((DIRS + 1))',
    '  if [ -L "$_ol_root/blobs" ]; then',
    '    emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	symlink-blobs" || return 0',
    '  elif [ -d "$_ol_root/blobs" ]; then',
    '    if [ ! -r "$_ol_root/blobs" ] || [ ! -x "$_ol_root/blobs" ] || ! same_dev "$_ol_root/blobs" "$_root_dev"; then',
    '      emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	blobs-inaccessible" || return 0',
    "    else",
    '      DIRS=$((DIRS + 1))',
    '      for _bf in "$_ol_root/blobs"/*; do',
    '        charge_visit || return 0',
    '        [ -e "$_bf" ] || [ -L "$_bf" ] || continue',
    '        _bname=${_bf##*/}',
    '        if [ -L "$_bf" ] || [ ! -f "$_bf" ] || ! same_dev "$_bf" "$_root_dev"; then',
    '          emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	blob-skipped" || return 0',
    "          continue",
    "        fi",
    '        case "$_bname" in',
    "          sha256-*-partial*|*.incomplete|*.part)",
    '            stat_file "$_bf" || { emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	blob-stat-failed" || return 0; continue; }',
    '            ENTRIES=$((ENTRIES + 1))',
    '            emit_line "OLLAMA_INCOMPLETE	$_ol_key	$_ol_label	$_st_devino	$_st_size	$_st_alloc" || return 0 ;;',
    "          sha256-*)",
    '            has_unsafe_field_chars "$_bname" && { emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	blob-unsafe-name" || return 0; continue; }',
    '            stat_file "$_bf" || { emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	blob-stat-failed" || return 0; continue; }',
    '            ENTRIES=$((ENTRIES + 1))',
    '            emit_line "OLLAMA_BLOB	$_ol_key	$_ol_label	$_bname	$_st_devino	$_st_size	$_st_alloc" || return 0 ;;',
    "        esac",
    "      done",
    "    fi",
    "  fi",
    '  if [ -L "$_ol_root/manifests" ]; then',
    '    emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	symlink-manifests" || return 0',
    '  elif [ -d "$_ol_root/manifests" ]; then',
    '    if [ ! -r "$_ol_root/manifests" ] || [ ! -x "$_ol_root/manifests" ] || ! same_dev "$_ol_root/manifests" "$_root_dev"; then',
    '      emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	manifests-inaccessible" || return 0',
    "    else",
    '      _om_base="$_ol_root/manifests"',
    '      DIRS=$((DIRS + 1))',
    '      for _o1 in "$_om_base"/*; do',
    '        check_budget || return 0',
    '        [ -e "$_o1" ] || [ -L "$_o1" ] || continue',
    '        if [ -L "$_o1" ]; then charge_visit || return 0; emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	symlink-entry" || return 0; continue; fi',
    '        if [ -f "$_o1" ]; then emit_ollama_manifest "$_o1" "${_o1#"$_om_base"/}" || return 0; continue; fi',
    '        charge_visit || return 0',
    '        [ -d "$_o1" ] || continue',
    '        if [ ! -r "$_o1" ] || [ ! -x "$_o1" ] || ! same_dev "$_o1" "$_root_dev"; then emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	dir-skipped" || return 0; continue; fi',
    '        DIRS=$((DIRS + 1))',
    '        for _o2 in "$_o1"/*; do',
    '          check_budget || return 0',
    '          [ -e "$_o2" ] || [ -L "$_o2" ] || continue',
    '          if [ -L "$_o2" ]; then charge_visit || return 0; emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	symlink-entry" || return 0; continue; fi',
    '          if [ -f "$_o2" ]; then emit_ollama_manifest "$_o2" "${_o2#"$_om_base"/}" || return 0; continue; fi',
    '          charge_visit || return 0',
    '          [ -d "$_o2" ] || continue',
    '          if [ ! -r "$_o2" ] || [ ! -x "$_o2" ] || ! same_dev "$_o2" "$_root_dev"; then emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	dir-skipped" || return 0; continue; fi',
    '          DIRS=$((DIRS + 1))',
    '          for _o3 in "$_o2"/*; do',
    '            check_budget || return 0',
    '            [ -e "$_o3" ] || [ -L "$_o3" ] || continue',
    '            if [ -L "$_o3" ]; then charge_visit || return 0; emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	symlink-entry" || return 0; continue; fi',
    '            if [ -f "$_o3" ]; then emit_ollama_manifest "$_o3" "${_o3#"$_om_base"/}" || return 0; continue; fi',
    '            charge_visit || return 0',
    '            [ -d "$_o3" ] || continue',
    '            if [ ! -r "$_o3" ] || [ ! -x "$_o3" ] || ! same_dev "$_o3" "$_root_dev"; then emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	dir-skipped" || return 0; continue; fi',
    '            DIRS=$((DIRS + 1))',
    '            for _o4 in "$_o3"/*; do',
    '              check_budget || return 0',
    '              [ -e "$_o4" ] || [ -L "$_o4" ] || continue',
    '              if [ -L "$_o4" ]; then charge_visit || return 0; emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	symlink-entry" || return 0; continue; fi',
    '              if [ -f "$_o4" ]; then emit_ollama_manifest "$_o4" "${_o4#"$_om_base"/}" || return 0; continue; fi',
    '              charge_visit || return 0',
    '              if [ -d "$_o4" ]; then emit_line "OLLAMA_PARTIAL	$_ol_key	$_ol_label	depth-limit" || return 0; fi',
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
    '  charge_visit || return 1',
    '  _df_base=${_df_f##*/}',
    '  case "$_df_base" in',
    "    *.gguf|*.GGUF|*.safetensors|pytorch_model*.bin|consolidated*.pth|consolidated*.pt|weights*.npz|model*.npz|*.gguf.incomplete|*.gguf.part|*.safetensors.incomplete|*.safetensors.part|*.incomplete|*.part)",
    '      [ -f "$_df_f" ] && [ ! -L "$_df_f" ] || return 0',
    '      _df_rel=${_df_f#"$_dr_root"/}',
    '      has_unsafe_field_chars "$_df_rel" && return 0',
    '      stat_file "$_df_f" || return 0',
    '      [ "${_st_devino%%:*}" = "$_root_dev" ] || return 0',
    '      ENTRIES=$((ENTRIES + 1))',
    '      emit_line "DIR_FILE	$_dr_key	$_dr_kind	$_dr_label	$_df_rel	$_st_devino	$_st_size	$_st_alloc" || return 1 ;;',
    "    config.json)",
    '      [ -f "$_df_f" ] && [ ! -L "$_df_f" ] || return 0',
    '      _df_rel=${_df_f#"$_dr_root"/}',
    '      has_unsafe_field_chars "$_df_rel" && return 0',
    '      stat_file "$_df_f" || return 0',
    '      [ "${_st_devino%%:*}" = "$_root_dev" ] || return 0',
    `      if [ "$_st_size" -le ${SCRIPT_MAX_CONFIG_BYTES} ]; then`,
    '        _df_rdir=$(dirname "$_df_rel")',
    `        _cjson=$(head -c ${SCRIPT_MAX_CONFIG_BYTES} "$_df_f" 2>/dev/null | tr '\\000-\\037' ' ')`,
    '        ENTRIES=$((ENTRIES + 1))',
    '        emit_line "DIR_CONFIG	$_dr_key	$_dr_kind	$_dr_label	$_df_rdir	$_cjson" || return 1',
    "      fi ;;",
    "  esac",
    "  return 0",
    "}",
    "",
    "can_descend_subdir() {",
    '  _cd_d="$1"',
    '  charge_visit || return 1',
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
    '  _dr_root="$_phys"; _dr_kind="$2"; _dr_label="$3"; _dr_key="$_root_key"',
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
    '          charge_visit || return 0',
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
  const trimmed = raw.trim();
  if (!/^\d+$/.test(trimmed)) return null;
  const n = Number(trimmed);
  if (!Number.isSafeInteger(n) || n < 0) return null;
  return n;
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
  if (typeof quant === "object" && quant !== null && !Array.isArray(quant)) {
    const qObj = quant as Record<string, unknown>;
    if (typeof qObj.bits === "number" && Number.isFinite(qObj.bits)) {
      const hasMlxShape =
        typeof qObj.group_size === "number" ||
        typeof config.model_type === "string";
      if (hasMlxShape) {
        return {
          isMlx: true,
          quantization: sanitizeAllowedQuantization(`${Math.round(qObj.bits)}bit`),
        };
      }
    }
  }
  const qCfg = config.quantization_config;
  if (typeof qCfg === "object" && qCfg !== null && !Array.isArray(qCfg)) {
    const qcObj = qCfg as Record<string, unknown>;
    if (
      typeof qcObj.quant_method === "string" &&
      qcObj.quant_method.trim().toLowerCase() === "mlx"
    ) {
      const bits =
        typeof qcObj.bits === "number" && Number.isFinite(qcObj.bits)
          ? sanitizeAllowedQuantization(`${Math.round(qcObj.bits)}bit`)
          : null;
      return { isMlx: true, quantization: bits };
    }
    if (typeof qcObj.quant_method === "string") {
      // Strictly allowlist quantization tokens — discard untrusted arbitrary strings!
      return {
        isMlx: false,
        quantization: sanitizeAllowedQuantization(qcObj.quant_method),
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

const SHA256_HEX_RE = /^[0-9a-f]{64}$/i;
const STRICT_OLLAMA_SHA256_RE = /^sha256:[0-9a-f]{64}$/;
const RECOGNIZED_NON_SAFETENSORS_WEIGHT_RE =
  /^(?:pytorch_model.*|consolidated.*|weights.*|model.*)\.(?:bin|pt|pth|npz)$/i;
const WEIGHT_SHARD_RE = /[-.](\d{3,6})-of-(\d{3,6})\.(?:safetensors|bin|pt|pth|npz)$/i;

/**
 * Strictly validate an HF snapshot symlink target against the snapshot file's
 * exact relative depth (`snapshots/<rev>/file` -> depth 1 -> `../../blobs/<blob>`,
 * `snapshots/<rev>/sub/file` -> depth 2 -> `../../../blobs/<blob>`).
 * Rejects arbitrary `../` chains and traversal characters.
 */
function validateHfBlobSymlinkTarget(
  relPath: string,
  linkTarget: string,
): string | null {
  const relSegments = relPath.split("/").filter((s) => s.length > 0);
  if (relSegments.length < 1 || relSegments.length > 2) return null;
  if (relSegments.some((s) => s === "." || s === "..")) return null;
  const expectedPrefix = `${"../".repeat(relSegments.length + 1)}blobs/`;
  const trimmed = linkTarget.trim();
  if (!trimmed.startsWith(expectedPrefix)) return null;
  const blobName = trimmed.slice(expectedPrefix.length);
  if (
    !blobName ||
    blobName.includes("/") ||
    blobName.includes("..") ||
    !/^[A-Za-z0-9._-]+$/.test(blobName)
  ) {
    return null;
  }
  return blobName;
}

function computeSetDigest(digests: readonly string[]): string | null {
  if (digests.length === 0) return null;
  for (const d of digests) {
    if (!SHA256_HEX_RE.test(d)) return null;
  }
  if (digests.length === 1) return `sha256:${digests[0]!.toLowerCase()}`;
  const sorted = Array.from(new Set(digests.map((d) => d.toLowerCase()))).sort();
  const hash = crypto
    .createHash("sha256")
    .update(sorted.join(","))
    .digest("hex");
  return `sha256-set:${hash.slice(0, 32)}`;
}

function computeBackingKey(devInos: readonly (string | null | undefined)[]): string | null {
  const valid = Array.from(
    new Set(
      devInos.filter(
        (d): d is string =>
          typeof d === "string" && d.length > 0 && d !== "0:0",
      ),
    ),
  ).sort();
  if (valid.length === 0) return null;
  return makeOpaqueModelId("bk", valid.join(","));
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

function makeOpaqueCustomModelId(
  kind: "custom-gguf" | "custom-model",
  seed: string,
): string {
  const id = makeOpaqueModelId(kind, seed);
  // Format as `custom-gguf:<12-hex>` / `custom-model:<12-hex>`
  return `${kind}:${id.slice(kind.length + 1)}`;
}

function validateWeightFilesShardCompleteness(filenames: readonly string[]): boolean {
  const shardGroups = new Map<string, { totals: Set<number>; indices: number[] }>();
  for (const name of filenames) {
    const m = WEIGHT_SHARD_RE.exec(name);
    if (!m) continue;
    const idx = Number.parseInt(m[1]!, 10);
    const total = Number.parseInt(m[2]!, 10);
    if (!Number.isInteger(idx) || !Number.isInteger(total) || idx < 1 || total < 1) {
      return false;
    }
    const stem = name.slice(0, m.index).toLowerCase();
    let grp = shardGroups.get(stem);
    if (!grp) {
      grp = { totals: new Set(), indices: [] };
      shardGroups.set(stem, grp);
    }
    grp.totals.add(total);
    grp.indices.push(idx);
  }
  for (const grp of shardGroups.values()) {
    if (grp.totals.size !== 1) return false;
    const total = Array.from(grp.totals)[0]!;
    if (!validateGgufShardSet(grp.indices, total).complete) {
      return false;
    }
  }
  return true;
}

export interface ParseModelScanOptions {
  scannedAt?: number;
  byteTruncated?: boolean;
}

/**
 * Pure parser converting structured scanner stdout into a privacy-safe
 * `NodeModelInventory`. All JSON parsing (HF `config.json`, Ollama manifests)
 * happens centrally here in Node with strict bounds and validation.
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
  let anyUnverifiableOllamaRoot = false;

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
    rootKey: string;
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
    rootKey: string;
    rootLabel: string;
    blobs: Map<string, OllamaBlobRec>;
    manifests: OllamaManifestRec[];
    incompleteScan: boolean;
  }
  const ollamaRoots = new Map<string, OllamaRootAcc>();

  interface DirFileRec {
    rootKey: string;
    rootKind: ModelCacheRootKind;
    rootLabel: string;
    relPath: string;
    devIno: string | null;
    logicalBytes: number;
    allocatedBytes: number | null;
  }
  const dirFiles: DirFileRec[] = [];
  const dirConfigs = new Map<string, Record<string, unknown>>();
  let totalIncompleteBytes = 0;
  const seenIncompleteDevIno = new Set<string>();

  const addIncompleteBytes = (devIno: string | null, bytes: number) => {
    if (bytes <= 0) return;
    if (devIno && devIno !== "0:0") {
      if (seenIncompleteDevIno.has(devIno)) return;
      seenIncompleteDevIno.add(devIno);
    }
    totalIncompleteBytes += bytes;
  };

  const lines = stdout.split(/\r?\n/);
  for (const rawLine of lines) {
    if (!rawLine) continue;
    const cols = rawLine.split("\t");
    const tag = cols[0];

    if (tag === "BUDGET_TRUNCATED") {
      truncated = true;
      continue;
    }
    if (tag === "ROOT_SCANNED" && cols.length === 4) {
      rootsScanned += 1;
      const rootKey = sanitizeRootLabel(cols[1] ?? `r${rootsScanned}`);
      const rKind = cols[2] ?? "";
      const rLabel = sanitizeRootLabel(cols[3] ?? "root");
      if (rKind === "ollama" && !ollamaRoots.has(rootKey)) {
        ollamaRoots.set(rootKey, {
          rootKey,
          rootLabel: rLabel,
          blobs: new Map(),
          manifests: [],
          incompleteScan: false,
        });
      }
      continue;
    }
    if (tag === "ROOT_SKIP_UNSAFE" && cols.length >= 4) {
      rootsSkippedUnsafe += 1;
      if (cols[1] === "ollama") {
        anyUnverifiableOllamaRoot = true;
      }
      continue;
    }
    if (tag === "ROOT_INACCESSIBLE" && cols.length >= 3) {
      partial = true;
      if (cols[1] === "ollama") {
        anyUnverifiableOllamaRoot = true;
      }
      continue;
    }
    if (tag === "OLLAMA_PARTIAL" && cols.length >= 4) {
      partial = true;
      anyUnverifiableOllamaRoot = true;
      const rootKey = sanitizeRootLabel(cols[1] ?? "r0");
      const rLabel = sanitizeRootLabel(cols[2] ?? "ollama");
      let acc = ollamaRoots.get(rootKey);
      if (!acc) {
        acc = {
          rootKey,
          rootLabel: rLabel,
          blobs: new Map(),
          manifests: [],
          incompleteScan: true,
        };
        ollamaRoots.set(rootKey, acc);
      } else {
        acc.incompleteScan = true;
      }
      continue;
    }

    if (tag === "OLLAMA_INCOMPLETE" && cols.length === 6) {
      const devIno = cols[3] && cols[3] !== "0:0" ? cols[3] : null;
      const logicalBytes = parseNonNegInt(cols[4]) ?? 0;
      addIncompleteBytes(devIno, logicalBytes);
      continue;
    }

    if (tag === "HF_BLOB" && cols.length === 9) {
      const rootKey = sanitizeRootLabel(cols[1] ?? "r0");
      const rootLabel = sanitizeRootLabel(cols[2] ?? "hf-cache");
      const repoDirName = cols[3] ?? "";
      const blobName = cols[4] ?? "";
      const devIno = cols[5] && cols[5] !== "0:0" ? cols[5] : null;
      const logicalBytes = parseNonNegInt(cols[6]) ?? 0;
      const allocatedBytes = parseNonNegInt(cols[7]);
      const incomplete =
        cols[8] === "1" || /\.(?:incomplete|part)$/i.test(blobName);
      if (!repoDirName || !blobName) continue;
      const key = `${rootKey}\0${repoDirName}`;
      let acc = hfRepos.get(key);
      if (!acc) {
        acc = {
          rootKey,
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

    if (tag === "HF_REF" && cols.length === 5) {
      const rootKey = sanitizeRootLabel(cols[1] ?? "r0");
      const rootLabel = sanitizeRootLabel(cols[2] ?? "hf-cache");
      const repoDirName = cols[3] ?? "";
      const rev = (cols[4] ?? "").trim();
      if (!repoDirName || !rev) continue;
      const key = `${rootKey}\0${repoDirName}`;
      let acc = hfRepos.get(key);
      if (!acc) {
        acc = {
          rootKey,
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

    if (tag === "HF_SNAP_FILE" && cols.length === 11) {
      const rootKey = sanitizeRootLabel(cols[1] ?? "r0");
      const rootLabel = sanitizeRootLabel(cols[2] ?? "hf-cache");
      const repoDirName = cols[3] ?? "";
      const rev = (cols[4] ?? "").trim();
      const relPath = (cols[5] ?? "").trim();
      const kind = cols[6] === "link" ? "link" : "file";
      const linkTarget = cols[7] ?? "";
      const devIno = cols[8] && cols[8] !== "0:0" ? cols[8] : null;
      const logicalBytes = parseNonNegInt(cols[9]) ?? 0;
      const allocatedBytes = parseNonNegInt(cols[10]);
      if (!repoDirName || !relPath) continue;

      let blobName: string | null = null;
      if (kind === "link") {
        // Strictly validate exact relative depth (`../../blobs/<name>` or `../../../blobs/<name>`)
        blobName = validateHfBlobSymlinkTarget(relPath, linkTarget);
        if (!blobName) continue;
      }

      const key = `${rootKey}\0${repoDirName}`;
      let acc = hfRepos.get(key);
      if (!acc) {
        acc = {
          rootKey,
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

    if (tag === "HF_CONFIG" && cols.length >= 5) {
      const rootKey = sanitizeRootLabel(cols[1] ?? "r0");
      const rootLabel = sanitizeRootLabel(cols[2] ?? "hf-cache");
      const repoDirName = cols[3] ?? "";
      const rawJson = cols.slice(4).join("\t");
      const parsed = safeParseJsonObject(rawJson);
      if (parsed && repoDirName) {
        const key = `${rootKey}\0${repoDirName}`;
        let acc = hfRepos.get(key);
        if (!acc) {
          acc = {
            rootKey,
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

    if (tag === "OLLAMA_BLOB" && cols.length === 7) {
      const rootKey = sanitizeRootLabel(cols[1] ?? "r0");
      const rootLabel = sanitizeRootLabel(cols[2] ?? "ollama");
      const blobFileName = (cols[3] ?? "").trim();
      const devIno = cols[4] && cols[4] !== "0:0" ? cols[4] : null;
      const logicalBytes = parseNonNegInt(cols[5]) ?? 0;
      const allocatedBytes = parseNonNegInt(cols[6]);
      if (!blobFileName.startsWith("sha256-")) continue;
      const hex = blobFileName.slice("sha256-".length).toLowerCase();
      if (!SHA256_HEX_RE.test(hex)) {
        anyUnverifiableOllamaRoot = true;
        partial = true;
        continue;
      }
      const digest = `sha256:${hex}`;
      let acc = ollamaRoots.get(rootKey);
      if (!acc) {
        acc = {
          rootKey,
          rootLabel,
          blobs: new Map(),
          manifests: [],
          incompleteScan: false,
        };
        ollamaRoots.set(rootKey, acc);
      }
      acc.blobs.set(digest, {
        digest,
        devIno,
        logicalBytes,
        allocatedBytes,
      });
      continue;
    }

    if (tag === "OLLAMA_MANIFEST" && cols.length >= 5) {
      const rootKey = sanitizeRootLabel(cols[1] ?? "r0");
      const rootLabel = sanitizeRootLabel(cols[2] ?? "ollama");
      const relPath = (cols[3] ?? "").trim();
      const jsonRaw = cols.slice(4).join("\t");
      if (!relPath) continue;
      let acc = ollamaRoots.get(rootKey);
      if (!acc) {
        acc = {
          rootKey,
          rootLabel,
          blobs: new Map(),
          manifests: [],
          incompleteScan: false,
        };
        ollamaRoots.set(rootKey, acc);
      }
      acc.manifests.push({ relPath, jsonRaw });
      continue;
    }

    if (tag === "DIR_FILE" && cols.length === 8) {
      const rootKey = sanitizeRootLabel(cols[1] ?? "r0");
      const rawKind = cols[2] ?? "custom";
      const rootKind: ModelCacheRootKind = isValidRootKind(rawKind)
        ? rawKind
        : "custom";
      const rootLabel = sanitizeRootLabel(cols[3] ?? rootKind);
      const relPath = (cols[4] ?? "").trim();
      const devIno = cols[5] && cols[5] !== "0:0" ? cols[5] : null;
      const logicalBytes = parseNonNegInt(cols[6]) ?? 0;
      const allocatedBytes = parseNonNegInt(cols[7]);
      if (!relPath) continue;
      dirFiles.push({
        rootKey,
        rootKind,
        rootLabel,
        relPath,
        devIno,
        logicalBytes,
        allocatedBytes,
      });
      continue;
    }

    if (tag === "DIR_CONFIG" && cols.length >= 6) {
      const rootKey = sanitizeRootLabel(cols[1] ?? "r0");
      const relDir = (cols[4] ?? ".").trim();
      const rawJson = cols.slice(5).join("\t");
      const parsed = safeParseJsonObject(rawJson);
      if (parsed) {
        dirConfigs.set(`${rootKey}\0${relDir}`, parsed);
      }
      continue;
    }
  }

  const entries: ModelInventoryEntry[] = [];
  const globalSeenAllocDevIno = new Set<string>();
  let totalAllocatedSum = 0;
  let hasUnknownAllocated = false;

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

  // --- 1. Build Hugging Face Hub entries (mixed-format safe, strict digest & shard checks) ---
  for (const repo of hfRepos.values()) {
    const repoModelId = parseHfRepoDirName(repo.repoDirName);
    let repoIncompleteBytes = 0;

    // Track incomplete blobs first (deduped by devIno)
    const seenRepoIncDevIno = new Set<string>();
    for (const blob of repo.blobs.values()) {
      if (!blob.incomplete) continue;
      const isDup = blob.devIno !== null && seenRepoIncDevIno.has(blob.devIno);
      if (blob.devIno !== null) seenRepoIncDevIno.add(blob.devIno);
      if (isDup) continue;
      repoIncompleteBytes += blob.logicalBytes;
      addIncompleteBytes(blob.devIno, blob.logicalBytes);
    }

    // Separate snapshot files into GGUF vs non-GGUF weights independently (handles mixed repos!)
    const ggufSnapInputs: GgufShardFileInput[] = [];
    const ggufBlobNames = new Set<string>();
    const ggufDevInos = new Set<string>();

    interface NonGgufWeightFile {
      relPath: string;
      logicalBytes: number;
      allocatedBytes: number | null;
      devIno: string | null;
      sha256: string | null;
      kind: "safetensors" | "npz" | "pytorch";
    }
    const nonGgufWeights: NonGgufWeightFile[] = [];
    let firstSnapRev: string | null = repo.refMain;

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
      const sha256 =
        sf.kind === "link" && sf.blobName && SHA256_HEX_RE.test(sf.blobName)
          ? sf.blobName.toLowerCase()
          : null;

      if (
        sf.kind === "file" &&
        (lower.endsWith(".incomplete") || lower.endsWith(".part"))
      ) {
        repoIncompleteBytes += logical;
        addIncompleteBytes(devIno, logical);
        continue;
      }

      if (lower.endsWith(".gguf")) {
        if (sf.blobName) ggufBlobNames.add(sf.blobName);
        if (devIno) ggufDevInos.add(devIno);
        ggufSnapInputs.push({
          filename: sf.relPath,
          logicalBytes: logical,
          allocatedBytes: alloc,
          devIno,
          contentDigest: sha256 ? `sha256:${sha256}` : null,
          groupPrefix: "",
        });
      } else if (lower.endsWith(".safetensors")) {
        nonGgufWeights.push({
          relPath: sf.relPath,
          logicalBytes: logical,
          allocatedBytes: alloc,
          devIno,
          sha256,
          kind: "safetensors",
        });
      } else if (lower.endsWith(".npz")) {
        nonGgufWeights.push({
          relPath: sf.relPath,
          logicalBytes: logical,
          allocatedBytes: alloc,
          devIno,
          sha256,
          kind: "npz",
        });
      } else if (
        lower.endsWith(".bin") ||
        lower.endsWith(".pt") ||
        lower.endsWith(".pth")
      ) {
        const base = sf.relPath.split("/").pop() ?? sf.relPath;
        if (RECOGNIZED_NON_SAFETENSORS_WEIGHT_RE.test(base)) {
          nonGgufWeights.push({
            relPath: sf.relPath,
            logicalBytes: logical,
            allocatedBytes: alloc,
            devIno,
            sha256,
            kind: "pytorch",
          });
        }
      }
    }

    // 1a. Emit GGUF artifacts (if any in this HF repo)
    if (ggufSnapInputs.length > 0) {
      for (const inp of ggufSnapInputs) {
        accountAllocated(inp.devIno ?? null, inp.allocatedBytes ?? null);
      }
      const grouped = groupGgufShards(ggufSnapInputs);
      for (const g of grouped) {
        const displayName = sanitizeModelDisplayName(g.baseName);
        const matchingInputs = ggufSnapInputs.filter(
          (inp) =>
            inp.filename.toLowerCase().includes(g.baseName.toLowerCase()),
        );
        const allShardsHaveSha =
          matchingInputs.length > 0 &&
          matchingInputs.every(
            (inp) =>
              typeof inp.contentDigest === "string" &&
              STRICT_OLLAMA_SHA256_RE.test(inp.contentDigest),
          );
        const shardHexes = allShardsHaveSha
          ? matchingInputs.map((inp) => inp.contentDigest!.slice("sha256:".length))
          : [];
        const selfContainedComplete =
          g.complete &&
          (grouped.length > 1 || nonGgufWeights.length > 0 || repoIncompleteBytes === 0) &&
          (!truncated || g.shardCount === 1);
        const entryDigest =
          selfContainedComplete && allShardsHaveSha
            ? g.shardCount === 1
              ? g.contentDigest
              : computeSetDigest(shardHexes)
            : null;
        const backingKey = computeBackingKey(
          matchingInputs.map((inp) => inp.devIno),
        );

        entries.push({
          id: makeOpaqueModelId(
            "mdl",
            `${node.id}:hf:${repo.rootKey}:${repo.repoDirName}:${g.baseName}`,
          ),
          modelId: sanitizeModelDisplayName(`${repoModelId}/${g.baseName}`),
          displayName,
          format: "gguf",
          quantization: sanitizeAllowedQuantization(g.quantization),
          rootKind: "hf-cache",
          rootLabel: repo.rootLabel,
          logicalBytes: g.logicalBytes,
          allocatedBytes: g.allocatedBytes,
          incompleteBytes:
            grouped.length === 1 && nonGgufWeights.length === 0
              ? repoIncompleteBytes
              : 0,
          complete: selfContainedComplete,
          auxiliary: g.auxiliary,
          contentDigest: sanitizePublicDigest(entryDigest),
          revision: firstSnapRev,
          shardCount: g.shardCount,
          ...(backingKey ? { backingKey } : {}),
          states: { cached: true, catalog: false, loaded: false, active: false },
        });
      }
    }

    // 1b. Emit non-GGUF weights independently (NEVER skip just because mmproj.gguf existed;
    //     NEVER emit config-only repos with 0 recognized weights as complete cached models!)
    if (nonGgufWeights.length > 0) {
      const seenWeightDevIno = new Set<string>();
      let weightLogical = 0;
      let weightAlloc = 0;
      let weightUnknownAlloc = false;
      let safetensorsCount = 0;
      let npzCount = 0;
      let pytorchCount = 0;
      const weightSha256s: string[] = [];
      let allWeightsHaveDigest = true;
      const weightBackingDevInos: Array<string | null> = [];

      for (const wf of nonGgufWeights) {
        const isDup = wf.devIno !== null && seenWeightDevIno.has(wf.devIno);
        if (wf.devIno !== null) seenWeightDevIno.add(wf.devIno);
        if (isDup) continue;

        weightLogical += wf.logicalBytes;
        if (wf.allocatedBytes !== null) {
          weightAlloc += wf.allocatedBytes;
        } else {
          weightUnknownAlloc = true;
        }
        accountAllocated(wf.devIno, wf.allocatedBytes);
        weightBackingDevInos.push(wf.devIno);

        if (wf.sha256) {
          weightSha256s.push(wf.sha256);
        } else {
          allWeightsHaveDigest = false;
        }

        if (wf.kind === "safetensors") safetensorsCount += 1;
        else if (wf.kind === "npz") npzCount += 1;
        else pytorchCount += 1;
      }

      const shardsComplete = validateWeightFilesShardCompleteness(
        nonGgufWeights.map((w) => w.relPath),
      );
      const isComplete =
        !truncated &&
        shardsComplete &&
        weightLogical > 0 &&
        repoIncompleteBytes === 0;

      const cfgMlx = hasExplicitMlxConfigEvidence(repo.configJson);
      const isMlxRepoName = repoModelId.toLowerCase().startsWith("mlx-community/");
      let format: ModelArtifactFormat = "unknown";
      if (cfgMlx.isMlx || (isMlxRepoName && (safetensorsCount > 0 || npzCount > 0))) {
        format = "mlx";
      } else if (safetensorsCount > 0) {
        format = "safetensors";
      } else if (pytorchCount > 0 || npzCount > 0) {
        format = "pytorch";
      }

      const quantization = sanitizeAllowedQuantization(
        cfgMlx.quantization ?? extractGgufQuantization(repoModelId),
      );
      const shardCount =
        safetensorsCount > 0
          ? safetensorsCount
          : npzCount > 0
            ? npzCount
            : pytorchCount;

      // Require 100% digest coverage across EVERY weight file AND completeness before setting contentDigest!
      const contentDigest =
        isComplete && allWeightsHaveDigest && weightSha256s.length > 0
          ? computeSetDigest(weightSha256s)
          : null;
      const backingKey = computeBackingKey(weightBackingDevInos);

      entries.push({
        id: makeOpaqueModelId(
          "mdl",
          `${node.id}:hf:${repo.rootKey}:${repo.repoDirName}:weights`,
        ),
        modelId: repoModelId,
        displayName: repoModelId,
        format,
        quantization,
        rootKind: "hf-cache",
        rootLabel: repo.rootLabel,
        logicalBytes: weightLogical,
        allocatedBytes: weightUnknownAlloc ? null : weightAlloc,
        incompleteBytes: repoIncompleteBytes,
        complete: isComplete,
        auxiliary: false,
        contentDigest: sanitizePublicDigest(contentDigest),
        revision: firstSnapRev,
        shardCount,
        ...(backingKey ? { backingKey } : {}),
        states: { cached: true, catalog: false, loaded: false, active: false },
      });
    }
  }

  // --- 2. Build Ollama entries & orphan blob candidates (strictly conservative) ---
  let ollamaManifestParseErrors = 0;
  let ollamaOrphanTotal = 0;
  let hasCompleteOllamaRoot = false;
  let anyIncompleteOllamaRoot = anyUnverifiableOllamaRoot;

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
        anyIncompleteOllamaRoot = true;
        partial = true;
        continue;
      }

      // Strictly validate manifest JSON structure: config object + non-empty layers array
      const configObj =
        typeof parsed.config === "object" &&
        parsed.config !== null &&
        !Array.isArray(parsed.config)
          ? (parsed.config as Record<string, unknown>)
          : null;
      const layers = Array.isArray(parsed.layers) ? parsed.layers : null;

      if (!layers || layers.length === 0) {
        ollamaManifestParseErrors += 1;
        rootManifestErrors += 1;
        anyIncompleteOllamaRoot = true;
        partial = true;
        continue;
      }

      const manifestRefs = new Map<string, number | null>();
      let manifestMalformed = false;

      if (configObj !== null) {
        if (typeof configObj.digest !== "string") {
          manifestMalformed = true;
        } else {
          const d = configObj.digest.trim().toLowerCase();
          if (!STRICT_OLLAMA_SHA256_RE.test(d)) {
            manifestMalformed = true;
          } else {
            const declaredSz =
              typeof configObj.size === "number" &&
              Number.isSafeInteger(configObj.size) &&
              configObj.size >= 0
                ? configObj.size
                : null;
            manifestRefs.set(d, declaredSz);
          }
        }
      }

      let primaryModelDigest: string | null = null;
      let largestLayerSize = -1;

      for (const rawLayer of layers) {
        if (
          typeof rawLayer !== "object" ||
          rawLayer === null ||
          Array.isArray(rawLayer)
        ) {
          manifestMalformed = true;
          break;
        }
        const layer = rawLayer as Record<string, unknown>;
        if (typeof layer.digest !== "string") {
          manifestMalformed = true;
          break;
        }
        const d = layer.digest.trim().toLowerCase();
        if (!STRICT_OLLAMA_SHA256_RE.test(d)) {
          manifestMalformed = true;
          break;
        }
        const declaredSize =
          typeof layer.size === "number" &&
          Number.isSafeInteger(layer.size) &&
          layer.size >= 0
            ? layer.size
            : null;
        if (layer.size !== undefined && declaredSize === null) {
          manifestMalformed = true;
          break;
        }
        manifestRefs.set(d, declaredSize);

        const mediaType =
          typeof layer.mediaType === "string" ? layer.mediaType : "";
        if (mediaType === "application/vnd.ollama.image.model") {
          primaryModelDigest = d;
        } else if (
          primaryModelDigest === null &&
          (declaredSize ?? 0) > largestLayerSize
        ) {
          largestLayerSize = declaredSize ?? 0;
          primaryModelDigest = d;
        }
      }

      if (manifestMalformed || manifestRefs.size === 0) {
        ollamaManifestParseErrors += 1;
        rootManifestErrors += 1;
        anyIncompleteOllamaRoot = true;
        partial = true;
        continue;
      }

      const modelName = parseOllamaRelManifestName(mf.relPath);
      let logicalBytes = 0;
      let allocBytes = 0;
      let unknownAlloc = false;
      let allPresentAndSized = true;
      const seenMfDevIno = new Set<string>();
      const mfDevInos: Array<string | null> = [];

      for (const [d, declaredSize] of manifestRefs.entries()) {
        referencedDigests.add(d);
        const blob = olRoot.blobs.get(d);
        if (!blob) {
          allPresentAndSized = false;
          continue;
        }
        // Validate declared vs. actual blob size!
        if (declaredSize !== null && blob.logicalBytes !== declaredSize) {
          allPresentAndSized = false;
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
        mfDevInos.push(blob.devIno);
        accountAllocated(blob.devIno, blob.allocatedBytes);
      }

      const isComplete = !truncated && !olRoot.incompleteScan && allPresentAndSized;
      const backingKey = computeBackingKey(mfDevInos);

      entries.push({
        id: makeOpaqueModelId(
          "mdl",
          `${node.id}:ollama:${olRoot.rootKey}:${mf.relPath}`,
        ),
        modelId: modelName,
        displayName: modelName,
        format: "ollama",
        quantization: sanitizeAllowedQuantization(extractGgufQuantization(modelName)),
        rootKind: "ollama",
        rootLabel: olRoot.rootLabel,
        logicalBytes,
        allocatedBytes: unknownAlloc ? null : allocBytes,
        incompleteBytes: 0,
        complete: isComplete,
        auxiliary: false,
        contentDigest: isComplete ? sanitizePublicDigest(primaryModelDigest) : null,
        revision: null,
        shardCount: null,
        ...(backingKey ? { backingKey } : {}),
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
    rootKey: string;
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
    const key = `${df.rootKey}\0${df.rootKind}\0${df.rootLabel}\0${relDir}`;
    let grp = dirGroups.get(key);
    if (!grp) {
      grp = {
        rootKey: df.rootKey,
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
      addIncompleteBytes(df.devIno, df.logicalBytes);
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
    const isCustomRoot = grp.rootKind === "custom";
    const boundedRelDir = grp.relDir !== "." ? sanitizeBoundedRelDir(grp.relDir) : "";

    // 3a. GGUF artifacts in this directory (shard-grouped, auxiliary separated)
    if (grp.ggufFiles.length > 0) {
      const grouped = groupGgufShards(grp.ggufFiles);
      for (const g of grouped) {
        // P0 #3: Custom directories NEVER leak private folder/file names to public APIs!
        const opaqueId = makeOpaqueCustomModelId(
          "custom-gguf",
          `${node.id}:${grp.rootKey}:${grp.relDir}:${g.baseName}`,
        );
        const displayName = isCustomRoot
          ? opaqueId
          : sanitizeModelDisplayName(g.baseName);
        const modelId = isCustomRoot
          ? opaqueId
          : boundedRelDir
            ? sanitizeModelDisplayName(`${boundedRelDir}/${displayName}`)
            : displayName;

        const matchingInputs = grp.ggufFiles.filter((f) =>
          f.filename.toLowerCase().includes(g.baseName.toLowerCase()),
        );
        const backingKey = computeBackingKey(
          matchingInputs.map((f) => f.devIno),
        );
        const isComplete =
          g.complete &&
          (grouped.length > 1 ||
            grp.weightFiles.length > 0 ||
            grp.incompleteBytes === 0) &&
          (!truncated || g.shardCount === 1);

        entries.push({
          id: makeOpaqueModelId(
            "mdl",
            `${node.id}:dir:${grp.rootKey}:${grp.relDir}:${g.baseName}`,
          ),
          modelId,
          displayName,
          format: "gguf",
          quantization: sanitizeAllowedQuantization(g.quantization),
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
          contentDigest: sanitizePublicDigest(g.contentDigest),
          revision: null,
          shardCount: g.shardCount,
          ...(backingKey ? { backingKey } : {}),
          states: { cached: true, catalog: false, loaded: false, active: false },
        });
      }
    }

    // 3b. Non-GGUF weight files (safetensors / MLX / PyTorch)
    if (grp.weightFiles.length > 0) {
      const cfgObj = dirConfigs.get(`${grp.rootKey}\0${grp.relDir}`) ?? null;
      const seenDirDevIno = new Set<string>();
      let logicalBytes = 0;
      let allocBytes = 0;
      let unknownAlloc = false;
      let hasSafetensors = false;
      let hasNpz = false;
      let hasPytorch = false;
      const weightDevInos: Array<string | null> = [];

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
        weightDevInos.push(wf.devIno);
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

      let format: ModelArtifactFormat = "unknown";
      if (cfgMlx.isMlx || hasMlxNameEvidence) {
        format = "mlx";
      } else if (hasSafetensors) {
        format = "safetensors";
      } else if (hasPytorch || hasNpz) {
        format = "pytorch";
      }

      // P0 #3: Custom directories emit opaque IDs (`custom-model:<hash>`)!
      const safeId = isCustomRoot
        ? makeOpaqueCustomModelId(
            "custom-model",
            `${node.id}:${grp.rootKey}:${grp.relDir}:weights`,
          )
        : boundedRelDir || `${grp.rootLabel}-weights`;

      const quantization = sanitizeAllowedQuantization(
        cfgMlx.quantization ?? extractGgufQuantization(boundedRelDir),
      );
      const shardsComplete = validateWeightFilesShardCompleteness(
        grp.weightFiles.map((w) => w.relPath),
      );
      const backingKey = computeBackingKey(weightDevInos);

      entries.push({
        id: makeOpaqueModelId(
          "mdl",
          `${node.id}:dir:${grp.rootKey}:${grp.relDir}:weights`,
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
        complete:
          !truncated &&
          shardsComplete &&
          (grp.ggufFiles.length > 0 || grp.incompleteBytes === 0),
        auxiliary: false,
        contentDigest: null,
        revision: null,
        shardCount: grp.weightFiles.length,
        ...(backingKey ? { backingKey } : {}),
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

  // Strictly null whenever truncated, partial, ANY Ollama root was unverifiable/skipped/incomplete, or any manifest parse failed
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
  // P0 #1: Wrap remote SSH command in explicit POSIX `sh -c '...'` so zsh login shells (macOS) never break
  return sshExec(node, wrapPosixShCommand(script), timeoutMs, {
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
   * admin-only `POST /api/storage/refresh`). Nodes already queued or in-flight
   * are accurately reported in `skippedNodes` (P2 #13).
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
      if (this.enqueueScan(entry.nodeId, onlineSet)) {
        triggeredNodes.push(entry.nodeId);
      } else {
        skippedNodes.push(entry.nodeId);
      }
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
    this.enqueueScan(nodeId, null);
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

  private enqueueScan(
    nodeId: string,
    overrideOnlineSet?: ReadonlySet<string> | null,
  ): boolean {
    if (this.disposed) return false;
    const entry = this.entries.get(nodeId);
    if (!entry || !this.isEligibleForScan(entry)) return false;
    if (entry.inFlightAbort !== null || this.queuedSet.has(nodeId)) {
      return false;
    }
    if (!this.isNodeCurrentlyOnline(nodeId, overrideOnlineSet)) {
      return false;
    }

    this.queuedSet.add(nodeId);
    this.queue.push(nodeId);
    this.drainQueue(overrideOnlineSet);
    return true;
  }

  private drainQueue(overrideOnlineSet?: ReadonlySet<string> | null): void {
    if (this.disposed) return;
    while (this.activeScans < this.maxConcurrent && this.queue.length > 0) {
      const nodeId = this.queue.shift()!;
      this.queuedSet.delete(nodeId);
      const entry = this.entries.get(nodeId);
      if (!entry || !this.isEligibleForScan(entry)) continue;
      if (entry.inFlightAbort !== null) continue;
      // P1 #11: Revalidate fresh online status immediately BEFORE launching!
      if (!this.isNodeCurrentlyOnline(nodeId, overrideOnlineSet)) continue;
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
