import {
  spawn,
  type ChildProcess,
  type ExecFileException,
} from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import { isIP } from "node:net";
import os from "node:os";
import path from "node:path";
import type { NodeConfig } from "../../shared/types.ts";

export interface SshExecResult {
  stdout: string;
  stderr: string;
  durationMs: number;
}

export type SshMuxChannel = "default" | "optional";

export interface SshExecOptions {
  signal?: AbortSignal;
  channel?: SshMuxChannel;
}

export interface LocalExecOptions {
  signal?: AbortSignal;
}

export interface MactopStreamExitInfo {
  code: number | null;
  signal: NodeJS.Signals | null;
  stderr: string;
  errorMessage?: string;
}

export interface MactopStreamCallbacks {
  onStdout: (chunk: Buffer) => void;
  onExit: (info: MactopStreamExitInfo) => void;
}

export interface MactopStreamOptions {
  intervalMs?: number;
}

export interface MactopStreamHandle {
  stop: () => void;
}

export type MactopStreamFactory = (
  node: Pick<NodeConfig, "host" | "sshUser" | "sshPort" | "connection" | "isLocal">,
  callbacks: MactopStreamCallbacks,
  options?: MactopStreamOptions,
) => MactopStreamHandle;

const MAX_OUTPUT_BYTES = 4 * 1024 * 1024;
const KILL_GRACE_MS = 1_000;
const FINAL_SETTLE_GRACE_MS = 500;
const MIN_RETRY_BUDGET_MS = 1_500;
const MAX_UNIX_SOCKET_PATH = 94;
const DEFAULT_MACTOP_STREAM_INTERVAL_MS = 2_000;
const MIN_MACTOP_STREAM_INTERVAL_MS = 500;
const MAX_MACTOP_STREAM_INTERVAL_MS = 10_000;
const STREAM_STDERR_MAX_BYTES = 4_096;

const MUX_ERROR_RE =
  /ControlSocket|mux_client|muxserver|Broken pipe|Connection reset|Connection closed|cannot listen|already exists|kex_exchange_identification|shared connection/i;

const MUX_HARD_BROKEN_RE =
  /ControlSocket|mux_client|muxserver|Broken pipe|Connection reset|Connection closed|shared connection/i;

const NON_MUX_FATAL_RE =
  /Connection refused|No route to host|Could not resolve hostname|Permission denied|Host key verification failed|Operation timed out|Network is unreachable/i;

const VALID_SSH_HOSTNAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,252}$/;
const VALID_IPV6_ZONE_RE = /^[A-Za-z0-9._-]{1,32}$/;
const VALID_SSH_USER_RE = /^[A-Za-z0-9._][A-Za-z0-9._-]{0,63}$/;
const UNSAFE_HOST_CHARS_RE = /[\s\x00-\x1f\x7f'\"`$;|&<>\\/@]/;

interface MuxState {
  generation: number;
  recovering: Promise<void> | null;
}

const muxStates = new Map<string, MuxState>();
let cachedControlDir: string | null = null;

function getMuxState(controlPath: string): MuxState {
  let st = muxStates.get(controlPath);
  if (!st) {
    st = { generation: 0, recovering: null };
    muxStates.set(controlPath, st);
  }
  return st;
}

function makeAbortError(contextLabel: string): Error {
  const err = new Error(`${contextLabel} cancelled`);
  err.name = "AbortError";
  return err;
}

export function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === "AbortError";
}

/**
 * Strip optional outer IPv6 brackets (`[::1]` -> `::1`).
 */
export function stripIpv6Brackets(host: string): string {
  const trimmed = host.trim();
  if (trimmed.startsWith("[") && trimmed.endsWith("]")) {
    return trimmed.slice(1, -1);
  }
  return trimmed;
}

/**
 * Check whether a string (bare or bracketed, with optional safe `%zone`) is a
 * valid IPv6 literal.
 */
export function isValidIpv6Host(host: string): boolean {
  if (typeof host !== "string") return false;
  const trimmed = host.trim();
  if (!trimmed || UNSAFE_HOST_CHARS_RE.test(trimmed)) return false;
  const hasOpen = trimmed.startsWith("[");
  const hasClose = trimmed.endsWith("]");
  if (hasOpen !== hasClose) return false;
  const bare = hasOpen ? trimmed.slice(1, -1) : trimmed;
  if (!bare || bare.includes("[") || bare.includes("]") || bare.length > 80) {
    return false;
  }
  const pct = bare.indexOf("%");
  if (pct !== -1) {
    const addr = bare.slice(0, pct);
    const zone = bare.slice(pct + 1);
    return isIP(addr) === 6 && VALID_IPV6_ZONE_RE.test(zone);
  }
  return isIP(bare) === 6;
}

/**
 * Normalize and strictly validate an SSH host (hostname, IPv4, bare IPv6, or
 * bracketed IPv6). Always strips outer brackets for OpenSSH compatibility
 * (`[::1]` -> `::1`) and never rewrites IPv6 addresses to IPv4.
 */
export function normalizeHostForSsh(host: string): string {
  if (typeof host !== "string") {
    throw new Error("Invalid SSH host");
  }
  const trimmed = host.trim();
  if (
    !trimmed ||
    trimmed.startsWith("-") ||
    trimmed.includes("..") ||
    UNSAFE_HOST_CHARS_RE.test(trimmed)
  ) {
    throw new Error("Invalid SSH host");
  }
  if (isValidIpv6Host(trimmed)) {
    return stripIpv6Brackets(trimmed);
  }
  if (
    trimmed.includes("[") ||
    trimmed.includes("]") ||
    trimmed.includes(":") ||
    trimmed.includes("%") ||
    !VALID_SSH_HOSTNAME_RE.test(trimmed)
  ) {
    throw new Error("Invalid SSH host");
  }
  return trimmed;
}

/**
 * Format a host (hostname, IPv4, bare IPv6, or bracketed IPv6) safely for an
 * HTTP URL authority (`::1` -> `[::1]`, `[fd00::1]` -> `[fd00::1]`, `127.0.0.1` -> `127.0.0.1`).
 * Never rewrites IPv6 loopback (`::1`) to IPv4 (`127.0.0.1`).
 */
export function formatHostForUrl(host: string): string {
  const normalized = normalizeHostForSsh(host);
  if (normalized.includes(":")) {
    const encoded = normalized.includes("%")
      ? normalized.replace(/%(?!25)/g, "%25")
      : normalized;
    return `[${encoded}]`;
  }
  return normalized;
}

/**
 * Strictly validate an SSH host so it can never be interpreted as an SSH flag,
 * option, or shell/control injection.
 */
export function validateSshHost(host: string): string {
  return normalizeHostForSsh(host);
}

/**
 * Strictly validate an optional SSH username.
 */
export function validateSshUser(user: string | undefined): string | undefined {
  if (user === undefined || user === "") return undefined;
  if (typeof user !== "string") {
    throw new Error("Invalid SSH user");
  }
  const trimmed = user.trim();
  if (!trimmed) return undefined;
  if (
    trimmed.startsWith("-") ||
    /[\s\x00-\x1f\x7f'\"`$;|&<>\\/@]/.test(trimmed) ||
    !VALID_SSH_USER_RE.test(trimmed)
  ) {
    throw new Error("Invalid SSH user");
  }
  return trimmed;
}

/**
 * Strictly validate an optional SSH port (1..65535).
 */
export function validateSshPort(port: number | undefined): number | undefined {
  if (port === undefined) return undefined;
  if (
    typeof port !== "number" ||
    !Number.isInteger(port) ||
    port < 1 ||
    port > 65535
  ) {
    throw new Error("Invalid SSH port");
  }
  return port;
}

/**
 * Validate and format an SSH destination string (`user@host` or `host`).
 */
export function validateSshTarget(
  node: Pick<NodeConfig, "host" | "sshUser" | "sshPort">,
): { host: string; sshUser?: string; sshPort?: number; target: string } {
  const host = validateSshHost(node.host);
  const sshUser = validateSshUser(node.sshUser);
  const sshPort = validateSshPort(node.sshPort);
  const target = sshUser ? `${sshUser}@${host}` : host;
  return { host, sshUser, sshPort, target };
}

function verifyOwnerOnlyDir(dir: string): boolean {
  try {
    const stat = fs.lstatSync(dir);
    if (!stat.isDirectory() || stat.isSymbolicLink()) return false;
    if (typeof process.getuid === "function" && stat.uid !== process.getuid()) {
      return false;
    }
    if ((stat.mode & 0o077) !== 0) {
      fs.chmodSync(dir, 0o700);
      const reStat = fs.lstatSync(dir);
      if (
        !reStat.isDirectory() ||
        reStat.isSymbolicLink() ||
        (reStat.mode & 0o077) !== 0
      ) {
        return false;
      }
      if (
        typeof process.getuid === "function" &&
        reStat.uid !== process.getuid()
      ) {
        return false;
      }
    }
    return true;
  } catch {
    return false;
  }
}

/**
 * Ensure an owner-only (`0700`) runtime directory exists for OpenSSH ControlMaster
 * sockets while keeping full socket paths well below macOS's 104-byte `sun_path` limit.
 */
function ensureControlSocketDir(): string {
  if (cachedControlDir && verifyOwnerOnlyDir(cachedControlDir)) {
    return cachedControlDir;
  }

  const uid =
    typeof process.getuid === "function" ? String(process.getuid()) : "u";
  const dirName = `pd-ssh-${uid}`;
  const sampleLeaf = "s-0123456789abcdef";

  const candidates = [
    path.join(os.tmpdir(), dirName),
    path.join("/tmp", dirName),
  ];

  for (const candidate of candidates) {
    if (path.join(candidate, sampleLeaf).length > MAX_UNIX_SOCKET_PATH) {
      continue;
    }
    try {
      fs.mkdirSync(candidate, { recursive: true, mode: 0o700 });
      if (verifyOwnerOnlyDir(candidate)) {
        cachedControlDir = candidate;
        return candidate;
      }
    } catch {
      // Try next candidate
    }
  }

  // Last-resort private process directory if shared candidate had wrong owner/symlink
  const fallbackBase =
    path.join(os.tmpdir(), `pd-XXXXXX/${sampleLeaf}`).length <=
    MAX_UNIX_SOCKET_PATH
      ? os.tmpdir()
      : "/tmp";
  const privateDir = fs.mkdtempSync(path.join(fallbackBase, "pd-"));
  fs.chmodSync(privateDir, 0o700);
  if (!verifyOwnerOnlyDir(privateDir)) {
    throw new Error("Failed to secure SSH ControlMaster socket directory");
  }
  cachedControlDir = privateDir;
  return privateDir;
}

/**
 * Compute a deterministic, short (<95 char) ControlMaster socket path inside an
 * owner-only (`0700`) runtime directory.
 */
export function getControlSocketPath(
  node: Pick<NodeConfig, "host" | "sshUser" | "sshPort">,
  channel: SshMuxChannel = "default",
): string {
  const { target, sshPort } = validateSshTarget(node);
  const dir = ensureControlSocketDir();
  const key = `${target}:${sshPort ?? "inherited"}:${channel}`;
  const hash = createHash("sha1").update(key).digest("hex").slice(0, 14);
  const prefix = channel === "optional" ? "o" : "s";
  const sockPath = path.join(dir, `${prefix}-${hash}`);
  if (sockPath.length > MAX_UNIX_SOCKET_PATH) {
    throw new Error("SSH ControlMaster socket path exceeds platform limit");
  }
  return sockPath;
}

function safeUnlinkOwnedSocket(controlPath: string): void {
  try {
    const stat = fs.lstatSync(controlPath);
    if (stat.isSymbolicLink() || !stat.isSocket()) return;
    if (typeof process.getuid === "function" && stat.uid !== process.getuid()) {
      return;
    }
    fs.unlinkSync(controlPath);
  } catch {
    // Already removed or inaccessible
  }
}

/**
 * Format child_process failures into concise, single-line human-readable
 * messages without ever leaking raw multi-line shell commands into UI/alerts.
 */
export function formatExecError(
  error: ExecFileException | Error,
  stderr: string | undefined,
  contextLabel: string,
  timeoutMs: number,
): string {
  if (isAbortError(error)) {
    return `${contextLabel} cancelled`;
  }

  const ex = error as ExecFileException & {
    killed?: boolean;
    timedOut?: boolean;
  };
  if (
    ex.timedOut ||
    ex.killed ||
    ex.signal === "SIGTERM" ||
    ex.signal === "SIGKILL" ||
    ex.code === 124 ||
    ex.code === 142
  ) {
    const secs = Math.max(1, Math.round(timeoutMs / 1000));
    return `${contextLabel} timed out after ${secs}s`;
  }

  const cleanStderr = (stderr ?? "")
    // Strip ANSI escape sequences
    .replace(/\x1b\[[0-9;]*[a-zA-Z]/g, "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith("Warning: Permanently added"))
    .join(" · ");

  if (cleanStderr) {
    return cleanStderr.length > 160
      ? `${cleanStderr.slice(0, 157)}...`
      : cleanStderr;
  }

  if (typeof ex.code === "number") {
    if (ex.code === 255) {
      return `${contextLabel} connection closed (SSH exit 255)`;
    }
    return `${contextLabel} failed (exit ${ex.code})`;
  }

  if (typeof ex.code === "string" && ex.code) {
    return `${contextLabel} failed (${ex.code})`;
  }

  const msg = (error.message || "").trim();
  if (!msg || msg.startsWith("Command failed:") || msg.includes("\n")) {
    return `${contextLabel} failed`;
  }
  return msg.length > 160 ? `${msg.slice(0, 157)}...` : msg;
}

interface SpawnRunFailure {
  ok: false;
  error: ExecFileException & { timedOut?: boolean };
  stderr: string;
  durationMs: number;
  timedOut: boolean;
  aborted: boolean;
}

type SpawnRunResult =
  | { ok: true; result: SshExecResult }
  | SpawnRunFailure;

/**
 * Spawn a child process with a strict timeout, bounded output buffers, and
 * AbortSignal cancellation (`SIGTERM` followed by `SIGKILL` after grace).
 * When `useProcessGroup` is true on POSIX, runs the child in its own process
 * group (`detached: true`) and signals `-child.pid` so descendant processes
 * (`mactop`, `ioreg`, `top`, etc.) never outlive cancellation or hold pipes open.
 */
function runProcessCancellable(
  file: string,
  args: string[],
  timeoutMs: number,
  signal?: AbortSignal,
  useProcessGroup = false,
): Promise<SpawnRunResult> {
  const start = Date.now();

  if (signal?.aborted) {
    const abortErr = makeAbortError(file) as ExecFileException & {
      timedOut?: boolean;
    };
    return Promise.resolve({
      ok: false,
      error: abortErr,
      stderr: "",
      durationMs: 0,
      timedOut: false,
      aborted: true,
    });
  }

  return new Promise((resolve) => {
    const isolateGroup = useProcessGroup && process.platform !== "win32";
    const child = spawn(file, args, {
      stdio: ["ignore", "pipe", "pipe"],
      detached: isolateGroup,
    });

    let settled = false;
    let timedOut = false;
    let aborted = false;
    let overflowed = false;
    let terminationRequested = false;
    let groupKillSent = false;
    let stdoutBytes = 0;
    let stderrBytes = 0;
    const stdoutChunks: Buffer[] = [];
    const stderrChunks: Buffer[] = [];
    let killTimer: NodeJS.Timeout | null = null;
    let finalSettleTimer: NodeJS.Timeout | null = null;
    let timeoutTimer: NodeJS.Timeout | null = null;

    const signalProcessGroup = (sig: NodeJS.Signals): boolean => {
      if (!isolateGroup || typeof child.pid !== "number" || child.pid <= 0) {
        return false;
      }
      try {
        process.kill(-child.pid, sig);
        return true;
      } catch {
        return false;
      }
    };

    const hasLivingProcessGroup = (): boolean => {
      if (!isolateGroup || typeof child.pid !== "number" || child.pid <= 0) {
        return false;
      }
      try {
        process.kill(-child.pid, 0);
        return true;
      } catch (err) {
        return (err as NodeJS.ErrnoException)?.code !== "ESRCH";
      }
    };

    const signalChild = (sig: NodeJS.Signals) => {
      if (signalProcessGroup(sig)) {
        return;
      }
      try {
        child.kill(sig);
      } catch {
        // Process already exited
      }
    };

    const effectiveTimeout = Math.max(50, Math.floor(timeoutMs));

    const forceSettleAfterKill = () => {
      if (settled) return;
      try {
        child.stdout?.destroy();
      } catch {
        // Ignore
      }
      try {
        child.stderr?.destroy();
      } catch {
        // Ignore
      }
      const durationMs = Date.now() - start;
      const stderr = Buffer.concat(stderrChunks).toString("utf8");
      if (aborted) {
        const abortErr = makeAbortError(file) as ExecFileException & {
          timedOut?: boolean;
        };
        finish({
          ok: false,
          error: abortErr,
          stderr,
          durationMs,
          timedOut: false,
          aborted: true,
        });
        return;
      }
      if (overflowed) {
        const err = new Error(
          `${file} stdout exceeded ${MAX_OUTPUT_BYTES} bytes`,
        ) as ExecFileException & { timedOut?: boolean };
        err.code = "ERR_CHILD_PROCESS_STDIO_MAXBUFFER";
        err.killed = true;
        finish({
          ok: false,
          error: err,
          stderr,
          durationMs,
          timedOut: false,
          aborted: false,
        });
        return;
      }
      const err = new Error(
        `${file} timed out after ${effectiveTimeout}ms`,
      ) as ExecFileException & { timedOut?: boolean };
      err.killed = true;
      err.signal = "SIGKILL";
      err.timedOut = true;
      finish({
        ok: false,
        error: err,
        stderr,
        durationMs,
        timedOut: true,
        aborted: false,
      });
    };

    const terminateChild = () => {
      terminationRequested = true;
      signalChild("SIGTERM");
      if (!killTimer) {
        killTimer = setTimeout(() => {
          killTimer = null;
          groupKillSent = true;
          if (settled) {
            // Leader already closed; guarantee lingering process-group descendants get SIGKILL.
            signalProcessGroup("SIGKILL");
            return;
          }
          signalChild("SIGKILL");
          if (!finalSettleTimer) {
            finalSettleTimer = setTimeout(() => {
              forceSettleAfterKill();
            }, FINAL_SETTLE_GRACE_MS);
            finalSettleTimer.unref?.();
          }
        }, KILL_GRACE_MS);
        killTimer.unref?.();
      }
    };

    const cleanup = () => {
      if (timeoutTimer) {
        clearTimeout(timeoutTimer);
        timeoutTimer = null;
      }
      // On timeout/abort/overflow in an isolated process group, NEVER cancel the
      // forced `-pid` SIGKILL timer just because the leader closed early if any
      // descendants remain alive in the process group.
      const preserveGroupKill =
        isolateGroup &&
        terminationRequested &&
        !groupKillSent &&
        (timedOut || aborted || overflowed) &&
        hasLivingProcessGroup();
      if (killTimer && !preserveGroupKill) {
        clearTimeout(killTimer);
        killTimer = null;
      }
      if (finalSettleTimer) {
        clearTimeout(finalSettleTimer);
        finalSettleTimer = null;
      }
      if (signal) {
        signal.removeEventListener("abort", onAbort);
      }
    };

    const finish = (outcome: SpawnRunResult) => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve(outcome);
    };

    const onAbort = () => {
      aborted = true;
      terminateChild();
    };

    if (signal) {
      signal.addEventListener("abort", onAbort, { once: true });
    }

    timeoutTimer = setTimeout(() => {
      timedOut = true;
      terminateChild();
    }, effectiveTimeout);
    timeoutTimer.unref?.();

    child.stdout?.on("data", (chunk: Buffer) => {
      stdoutBytes += chunk.length;
      if (stdoutBytes > MAX_OUTPUT_BYTES) {
        overflowed = true;
        terminateChild();
        return;
      }
      stdoutChunks.push(chunk);
    });

    child.stderr?.on("data", (chunk: Buffer) => {
      stderrBytes += chunk.length;
      if (stderrBytes <= MAX_OUTPUT_BYTES) {
        stderrChunks.push(chunk);
      }
    });

    child.on("error", (err: NodeJS.ErrnoException) => {
      const durationMs = Date.now() - start;
      const stderr = Buffer.concat(stderrChunks).toString("utf8");
      const ex = err as ExecFileException & { timedOut?: boolean };
      ex.timedOut = timedOut;
      finish({
        ok: false,
        error: ex,
        stderr,
        durationMs,
        timedOut,
        aborted,
      });
    });

    child.on("close", (code, exitSignal) => {
      const durationMs = Date.now() - start;
      const stdout = Buffer.concat(stdoutChunks).toString("utf8");
      const stderr = Buffer.concat(stderrChunks).toString("utf8");

      if (aborted) {
        const abortErr = makeAbortError(file) as ExecFileException & {
          timedOut?: boolean;
        };
        finish({
          ok: false,
          error: abortErr,
          stderr,
          durationMs,
          timedOut: false,
          aborted: true,
        });
        return;
      }

      if (overflowed) {
        const err = new Error(
          `${file} stdout exceeded ${MAX_OUTPUT_BYTES} bytes`,
        ) as ExecFileException & { timedOut?: boolean };
        err.code = "ERR_CHILD_PROCESS_STDIO_MAXBUFFER";
        err.killed = true;
        finish({
          ok: false,
          error: err,
          stderr,
          durationMs,
          timedOut: false,
          aborted: false,
        });
        return;
      }

      if (timedOut) {
        const err = new Error(
          `${file} timed out after ${effectiveTimeout}ms`,
        ) as ExecFileException & { timedOut?: boolean };
        err.killed = true;
        err.signal = exitSignal ?? "SIGTERM";
        err.timedOut = true;
        finish({
          ok: false,
          error: err,
          stderr,
          durationMs,
          timedOut: true,
          aborted: false,
        });
        return;
      }

      if (code === 0 && !exitSignal) {
        finish({
          ok: true,
          result: { stdout, stderr, durationMs },
        });
        return;
      }

      const err = new Error(
        exitSignal
          ? `${file} killed by ${exitSignal}`
          : `${file} exited with code ${code ?? "unknown"}`,
      ) as ExecFileException & { timedOut?: boolean };
      if (typeof code === "number") {
        err.code = code;
      }
      if (exitSignal) {
        err.signal = exitSignal;
        err.killed = true;
      }
      finish({
        ok: false,
        error: err,
        stderr,
        durationMs,
        timedOut: false,
        aborted: false,
      });
    });
  });
}

/**
 * Execute a local shell script in its own POSIX process group with bounded
 * timeout and AbortSignal cancellation (`SIGTERM` -> `SIGKILL` after grace).
 */
export async function localExec(
  script: string,
  timeoutMs = 10_000,
  label = "Local poll",
  options?: LocalExecOptions,
): Promise<SshExecResult> {
  const res = await runProcessCancellable(
    "/bin/sh",
    ["-c", script],
    timeoutMs,
    options?.signal,
    true,
  );
  if (res.ok) {
    return res.result;
  }
  if (res.aborted) {
    throw makeAbortError(label);
  }
  throw new Error(formatExecError(res.error, res.stderr, label, timeoutMs));
}

function validateTargetString(target: string): string {
  const at = target.indexOf("@");
  if (at !== -1) {
    const user = validateSshUser(target.slice(0, at));
    const host = validateSshHost(target.slice(at + 1));
    return user ? `${user}@${host}` : host;
  }
  return validateSshHost(target);
}

/**
 * Verify whether an OpenSSH ControlMaster socket is healthy and responsive.
 */
export async function checkControlMaster(
  controlPath: string,
  target: string,
  sshPort?: number,
): Promise<boolean> {
  if (!fs.existsSync(controlPath)) return false;
  let safeTarget: string;
  let safePort: number | undefined;
  try {
    safeTarget = validateTargetString(target);
    safePort = validateSshPort(sshPort);
  } catch {
    return false;
  }

  const args = [
    "-O",
    "check",
    "-o",
    `ControlPath=${controlPath}`,
    "-o",
    "LogLevel=ERROR",
  ];
  if (safePort) args.push("-p", String(safePort));
  args.push("--", safeTarget);

  const res = await runProcessCancellable("ssh", args, 800);
  return res.ok;
}

/**
 * Coordinated best-effort cleanup of a stale or dead OpenSSH ControlMaster socket.
 * Serialized per destination and tied to socket generation so concurrent commands
 * are not killed and replacement sockets are never unlinked.
 */
async function recoverControlMaster(
  controlPath: string,
  target: string,
  sshPort: number | undefined,
  expectedGen: number,
  allowExitWhenHealthyMuxBroken: boolean,
): Promise<void> {
  const state = getMuxState(controlPath);

  if (state.recovering) {
    await state.recovering;
    return;
  }

  if (state.generation !== expectedGen) {
    return;
  }

  const task = (async () => {
    if (state.generation !== expectedGen) return;

    const healthy = await checkControlMaster(controlPath, target, sshPort);
    if (healthy && !allowExitWhenHealthyMuxBroken) {
      // Master is healthy — never kill shared master because of one slow command
      return;
    }

    let safeTarget: string;
    let safePort: number | undefined;
    try {
      safeTarget = validateTargetString(target);
      safePort = validateSshPort(sshPort);
    } catch {
      return;
    }

    const args = [
      "-O",
      "exit",
      "-o",
      `ControlPath=${controlPath}`,
      "-o",
      "LogLevel=ERROR",
    ];
    if (safePort) args.push("-p", String(safePort));
    args.push("--", safeTarget);

    await runProcessCancellable("ssh", args, 800);

    // Re-check generation before unlinking and verify socket ownership
    if (state.generation === expectedGen) {
      safeUnlinkOwnedSocket(controlPath);
      state.generation += 1;
    }
  })();

  state.recovering = task;
  try {
    await task;
  } finally {
    if (state.recovering === task) {
      state.recovering = null;
    }
  }
}

/**
 * Public best-effort cleanup of a stale/dead OpenSSH ControlMaster socket.
 */
export async function cleanupControlSocket(
  controlPath: string,
  target: string,
  sshPort?: number,
): Promise<void> {
  const state = getMuxState(controlPath);
  await recoverControlMaster(
    controlPath,
    target,
    sshPort,
    state.generation,
    true,
  );
}

async function awaitRecoveryWithBudget(
  recovery: Promise<void>,
  deadlineMs: number,
  signal?: AbortSignal,
): Promise<boolean> {
  const remaining = deadlineMs - Date.now();
  if (remaining <= 0 || signal?.aborted) return false;

  return new Promise((resolve) => {
    let done = false;
    const finish = (ok: boolean) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      if (signal) signal.removeEventListener("abort", onAbort);
      resolve(ok);
    };
    const onAbort = () => finish(false);
    const timer = setTimeout(() => finish(false), remaining);
    timer.unref?.();
    if (signal) signal.addEventListener("abort", onAbort, { once: true });

    recovery.then(
      () => finish(!signal?.aborted),
      () => finish(!signal?.aborted),
    );
  });
}

function runSshOnce(
  target: string,
  sshPort: number | undefined,
  controlPath: string,
  command: string,
  timeoutMs: number,
  signal?: AbortSignal,
): Promise<SpawnRunResult> {
  const connectTimeoutSec = Math.max(
    1,
    Math.min(5, Math.ceil(timeoutMs / 1000)),
  );
  const args: string[] = [
    "-o",
    "BatchMode=yes",
    "-o",
    `ConnectTimeout=${connectTimeoutSec}`,
    "-o",
    "ServerAliveInterval=10",
    "-o",
    "ServerAliveCountMax=2",
    "-o",
    "ControlMaster=auto",
    "-o",
    "ControlPersist=60s",
    "-o",
    `ControlPath=${controlPath}`,
    "-o",
    "LogLevel=ERROR",
  ];

  if (sshPort) {
    args.push("-p", String(sshPort));
  }

  // Always separate SSH options from destination and remote command
  args.push("--", target, command);

  return runProcessCancellable("ssh", args, timeoutMs, signal);
}

/**
 * Execute a remote command over OpenSSH with ControlMaster multiplexing.
 * Enforces a single absolute deadline across retries, distinguishes remote
 * command timeouts from SSH transport failures, and coordinates ControlMaster
 * recovery per destination without killing healthy shared masters.
 */
export async function sshExec(
  node: Pick<NodeConfig, "host" | "sshUser" | "sshPort">,
  command: string,
  timeoutMs = 10_000,
  options?: SshExecOptions,
): Promise<SshExecResult> {
  const { host, sshPort, target } = validateSshTarget(node);
  const channel: SshMuxChannel = options?.channel ?? "default";
  const signal = options?.signal;
  const contextLabel = `SSH poll (${host})`;

  if (signal?.aborted) {
    throw makeAbortError(contextLabel);
  }

  const deadlineMs = Date.now() + Math.max(100, timeoutMs);
  const controlPath = getControlSocketPath(node, channel);
  const muxState = getMuxState(controlPath);

  if (muxState.recovering) {
    const ready = await awaitRecoveryWithBudget(
      muxState.recovering,
      deadlineMs,
      signal,
    );
    if (signal?.aborted) {
      throw makeAbortError(contextLabel);
    }
    if (!ready) {
      const err = new Error("Timed out waiting for SSH recovery") as ExecFileException & {
        timedOut?: boolean;
      };
      err.timedOut = true;
      throw new Error(formatExecError(err, "", contextLabel, timeoutMs));
    }
  }

  const rem1 = deadlineMs - Date.now();
  if (rem1 <= 0) {
    const err = new Error("SSH timeout budget exhausted") as ExecFileException & {
      timedOut?: boolean;
    };
    err.timedOut = true;
    throw new Error(formatExecError(err, "", contextLabel, timeoutMs));
  }

  const hadSocketBefore = fs.existsSync(controlPath);
  const gen1 = muxState.generation;

  const attempt1 = await runSshOnce(
    target,
    sshPort,
    controlPath,
    command,
    rem1,
    signal,
  );
  if (attempt1.ok) {
    return attempt1.result;
  }

  if (attempt1.aborted || signal?.aborted) {
    throw makeAbortError(contextLabel);
  }

  const { error, stderr, timedOut } = attempt1;
  // Remote `timeout` (124) or `perl alarm` (142) means remote command timed out,
  // NOT an SSH transport failure — never tear down the ControlMaster.
  const isRemoteCmdTimeout = error.code === 124 || error.code === 142;
  const isLocalTimeout =
    timedOut ||
    Boolean(error.killed || error.signal === "SIGTERM" || error.signal === "SIGKILL");
  const isExit255 = error.code === 255;
  const isMuxError = MUX_ERROR_RE.test(stderr);
  const isHardMuxBroken = MUX_HARD_BROKEN_RE.test(stderr);
  const isNonMuxFatal = NON_MUX_FATAL_RE.test(stderr);

  if (isRemoteCmdTimeout) {
    throw new Error(formatExecError(error, stderr, contextLabel, timeoutMs));
  }

  if (isLocalTimeout) {
    // Only clean up ControlMaster if `ssh -O check` proves the master itself is dead.
    // Never kill a healthy shared ControlMaster just because one command timed out.
    if (hadSocketBefore || fs.existsSync(controlPath)) {
      await recoverControlMaster(controlPath, target, sshPort, gen1, false);
    }
    throw new Error(formatExecError(error, stderr, contextLabel, timeoutMs));
  }

  const shouldRetryMux =
    (isMuxError ||
      (isExit255 && (hadSocketBefore || fs.existsSync(controlPath)))) &&
    !isNonMuxFatal;

  if (shouldRetryMux) {
    await recoverControlMaster(
      controlPath,
      target,
      sshPort,
      gen1,
      isHardMuxBroken,
    );

    if (signal?.aborted) {
      throw makeAbortError(contextLabel);
    }

    const rem2 = deadlineMs - Date.now();
    // Enforce single absolute deadline across retries; skip retry if < 1500ms remains
    if (rem2 < MIN_RETRY_BUDGET_MS) {
      throw new Error(formatExecError(error, stderr, contextLabel, timeoutMs));
    }

    const gen2 = muxState.generation;
    const attempt2 = await runSshOnce(
      target,
      sshPort,
      controlPath,
      command,
      rem2,
      signal,
    );
    if (attempt2.ok) {
      return attempt2.result;
    }
    if (attempt2.aborted || signal?.aborted) {
      throw makeAbortError(contextLabel);
    }
    if (attempt2.timedOut && fs.existsSync(controlPath)) {
      await recoverControlMaster(controlPath, target, sshPort, gen2, false);
    }
    throw new Error(
      formatExecError(attempt2.error, attempt2.stderr, contextLabel, timeoutMs),
    );
  }

  throw new Error(formatExecError(error, stderr, contextLabel, timeoutMs));
}

export interface HttpProbeResponse {
  status: number;
  contentType: string;
  body: string;
  server?: string;
}

const MAX_DIRECT_HTTP_BODY_BYTES = 2 * 1024 * 1024;
const MAX_DIRECT_HTTP_TIMEOUT_MS = 6_000;
const SAFE_HTTP_PATH_RE = /^\/[a-zA-Z0-9._~:/?#[\]@!$&()*+,;=%-]{0,256}$/;

function isNonTextHttpContentType(contentType: string): boolean {
  return (
    contentType.includes("grpc") ||
    contentType.includes("octet-stream") ||
    contentType.includes("event-stream") ||
    contentType.startsWith("image/") ||
    contentType.startsWith("video/") ||
    contentType.startsWith("audio/")
  );
}

async function cancelFetchBody(res: Response): Promise<void> {
  try {
    await res.body?.cancel();
  } catch {
    // Ignore cancel errors
  }
}

async function readBoundedFetchText(
  res: Response,
  maxBytes = MAX_DIRECT_HTTP_BODY_BYTES,
  onRefused?: () => void,
): Promise<string | null> {
  const contentLengthHeader = res.headers.get("content-length");
  if (contentLengthHeader) {
    const declaredLen = Number(contentLengthHeader);
    if (Number.isFinite(declaredLen) && declaredLen > maxBytes) {
      await cancelFetchBody(res);
      return null;
    }
  }

  if (!res.body) {
    const text = await res.text();
    return Buffer.byteLength(text, "utf8") <= maxBytes ? text : null;
  }

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let totalBytes = 0;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value) continue;
      totalBytes += value.byteLength;
      if (totalBytes > maxBytes) {
        await reader.cancel().catch(() => undefined);
        return null;
      }
      chunks.push(value);
    }
  } catch (err) {
    if (isConnectionRefused(err)) onRefused?.();
    await reader.cancel().catch(() => undefined);
    return null;
  }

  const decoder = new TextDecoder("utf-8", { fatal: false });
  let out = "";
  for (const chunk of chunks) {
    out += decoder.decode(chunk, { stream: true });
  }
  out += decoder.decode();
  return out;
}

const REFUSED_ERROR_CODES = new Set([
  "ECONNREFUSED",
  "ECONNRESET",
  "UND_ERR_SOCKET",
]);

/**
 * Inspect `fetch` and body-read errors for connection refusals, resets, or
 * abrupt socket closes (`UND_ERR_SOCKET`), including Node `AggregateError`
 * wrappers from dual-stack connects.
 */
function isConnectionRefused(err: unknown): boolean {
  const seen = new Set<unknown>();
  const check = (value: unknown, depth: number): boolean => {
    if (!value || typeof value !== "object" || depth > 4 || seen.has(value)) {
      return false;
    }
    seen.add(value);
    const code = "code" in value ? (value as { code?: unknown }).code : null;
    if (typeof code === "string" && REFUSED_ERROR_CODES.has(code)) {
      return true;
    }
    if (
      "errors" in value &&
      Array.isArray((value as { errors?: unknown }).errors) &&
      (value as { errors: unknown[] }).errors.some((sub) => check(sub, depth + 1))
    ) {
      return true;
    }
    if ("cause" in value) {
      return check((value as { cause?: unknown }).cause, depth + 1);
    }
    return false;
  };
  return check(err, 0);
}

/**
 * Direct HTTP GET probe with bounded timeout, bounded response size, optional
 * request headers (e.g. Bearer auth; never logged), and `Server` response
 * header capture. Strictly uses `GET` (never `HEAD` or `OPTIONS`).
 * Failures resolve to `null`; `onRefused` runs first when the port refused,
 * reset or closed the connection instead of answering.
 */
export async function directHttpGet(
  host: string,
  port: number,
  urlPath: string,
  timeoutMs = 1800,
  headers?: Record<string, string>,
  signal?: AbortSignal,
  onRefused?: () => void,
): Promise<HttpProbeResponse | null> {
  if (
    !Number.isInteger(port) ||
    port < 1 ||
    port > 65535 ||
    typeof urlPath !== "string" ||
    !SAFE_HTTP_PATH_RE.test(urlPath) ||
    urlPath.includes("'") ||
    urlPath.includes("..")
  ) {
    return null;
  }
  let hostPart: string;
  try {
    hostPart = formatHostForUrl(host);
  } catch {
    return null;
  }
  const boundedTimeout = Math.max(
    250,
    Math.min(
      Number.isFinite(timeoutMs) ? timeoutMs : 1800,
      MAX_DIRECT_HTTP_TIMEOUT_MS,
    ),
  );
  const url = `http://${hostPart}:${port}${urlPath}`;
  const accept =
    urlPath === "/metrics" || urlPath.startsWith("/metrics?")
      ? "text/plain; version=0.0.4, text/plain, */*"
      : "application/json, */*";
  const reqHeaders: Record<string, string> = { Accept: accept };
  if (headers) {
    for (const [k, v] of Object.entries(headers)) {
      if (
        typeof k === "string" &&
        typeof v === "string" &&
        k.length > 0 &&
        !/[\r\n\x00]/.test(k) &&
        !/[\r\n\x00]/.test(v)
      ) {
        reqHeaders[k] = v;
      }
    }
  }
  const timeoutSignal = AbortSignal.timeout(boundedTimeout);
  const combinedSignal = signal
    ? AbortSignal.any([timeoutSignal, signal])
    : timeoutSignal;
  try {
    const res = await fetch(url, {
      method: "GET",
      redirect: "error",
      signal: combinedSignal,
      headers: reqHeaders,
    });
    const contentType = (res.headers.get("content-type") ?? "").toLowerCase();
    const serverHeader = res.headers.get("server")?.trim() || undefined;
    if (isNonTextHttpContentType(contentType)) {
      await cancelFetchBody(res);
      return {
        status: res.status,
        contentType,
        body: "",
        ...(serverHeader ? { server: serverHeader } : {}),
      };
    }
    const body = await readBoundedFetchText(
      res,
      MAX_DIRECT_HTTP_BODY_BYTES,
      onRefused,
    );
    if (body === null) {
      return null;
    }
    return {
      status: res.status,
      contentType,
      body,
      ...(serverHeader ? { server: serverHeader } : {}),
    };
  } catch (err) {
    if (isConnectionRefused(err)) onRefused?.();
    return null;
  }
}

function shellSingleQuote(value: string): string {
  return `'${value.replace(/'/g, `'\\''`)}'`;
}

/**
 * Fallback HTTP GET executed on the remote host via curl over the multiplexed SSH socket.
 * Used when a service binds only loopback (127.0.0.1 / ::1) or direct HTTP fails.
 */
export async function sshHttpGet(
  node: Pick<NodeConfig, "host" | "sshUser" | "sshPort">,
  port: number,
  urlPath: string,
  timeoutSec = 2,
  options?: SshExecOptions & { probeHost?: string | null },
): Promise<HttpProbeResponse | null> {
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    return null;
  }
  if (
    typeof urlPath !== "string" ||
    /[\s\x00-\x1f\x7f]/.test(urlPath)
  ) {
    return null;
  }

  let formattedProbeHost = "127.0.0.1";
  if (options?.probeHost) {
    try {
      formattedProbeHost = formatHostForUrl(options.probeHost);
    } catch {
      return null;
    }
  }

  const safePath = urlPath.startsWith("/") ? urlPath : `/${urlPath}`;
  const clampedTimeoutSec = Math.max(
    1,
    Math.min(30, Number.isFinite(timeoutSec) ? Math.ceil(timeoutSec) : 2),
  );
  const url = `http://${formattedProbeHost}:${port}${safePath}`;
  // Output status + content-type header marker followed by body, separating args from URL via `--`
  // Use `-g` (--globoff) so bracketed IPv6 URLs like `http://[::1]:port/...` are never globbed.
  const cmd = `curl -sS -g --max-time ${clampedTimeoutSec} -w '\\n__POLYDASH_META__:%{http_code}|%{content_type}' -- ${shellSingleQuote(url)} 2>/dev/null`;
  try {
    const { stdout } = await sshExec(
      node,
      cmd,
      (clampedTimeoutSec + 2) * 1000,
      options,
    );
    const marker = "\n__POLYDASH_META__:";
    const idx = stdout.lastIndexOf(marker);
    if (idx === -1) return null;
    const body = stdout.slice(0, idx);
    const meta = stdout.slice(idx + marker.length).trim();
    const [statusStr, contentType = ""] = meta.split("|");
    const status = Number(statusStr);
    if (!Number.isFinite(status) || status === 0) return null;
    return {
      status,
      contentType: contentType.toLowerCase(),
      body,
    };
  } catch {
    return null;
  }
}

export { sshHttpGet as sshCurl };

// OpenSSH prints this line (sshconnect.c, ssh_connect_direct) only when connect(2) failed for
// every address, so no login was attempted. Anything else, including "Connection timed out
// during banner exchange", reached the host or is unknown and keeps the full backoff.
const HOST_UNREACHABLE_RE =
  /(?:^| · )ssh: connect to host \S+ port \d+: (?:Connection refused|Connection timed out|Operation timed out|No route to host|Host is down|Network is unreachable)$/;

/** True when a `formatExecError` message says ssh never opened a connection to the host. */
export function isHostUnreachable(message: string): boolean {
  return HOST_UNREACHABLE_RE.test(message);
}

// Firewall rate limits (`ufw limit`: 6 connections in 30s) also count refused attempts, so
// retrying faster than this could keep a host that is back locked out.
const QUICK_RETRY_INTERVAL_MS = 7_000;
const QUICK_RETRY_WINDOW_MS = 15 * 60_000;

/**
 * Tracks per-host failure backoff so unreachable or sleeping nodes don't spam SSH.
 * Uses completion-time timestamps with 10-20% jitter so timeouts never consume backoff.
 * A host ssh could not connect to is retried every 7s for 15 minutes, then backs off as usual.
 */
export class HostBackoff {
  private failures = 0;
  private nextAllowedTs = 0;
  private unreachable = false;
  private quickRetryUntilTs: number | null = null;

  canAttempt(now = Date.now()): boolean {
    return now >= this.nextAllowedTs;
  }

  /** True when the last recorded attempt never connected: open one connection, not several. */
  isUnreachable(): boolean {
    return this.unreachable;
  }

  recordSuccess(): void {
    this.failures = 0;
    this.nextAllowedTs = 0;
    this.unreachable = false;
    this.quickRetryUntilTs = null;
  }

  /** Pass `unreachableSinceTs` (the attempt's start) only when `isHostUnreachable` matched. */
  recordFailure(now = Date.now(), unreachableSinceTs?: number): number {
    this.failures += 1;
    // 3s, 6s, 12s, 24s, capped at 30s, plus 10-20% random jitter
    const baseDelayMs = Math.min(30_000, 3000 * Math.pow(2, this.failures - 1));
    const jitterFactor = 1.1 + Math.random() * 0.1;
    let delayMs = Math.round(baseDelayMs * jitterFactor);
    this.unreachable = unreachableSinceTs !== undefined;
    if (unreachableSinceTs !== undefined) {
      this.quickRetryUntilTs ??= now + QUICK_RETRY_WINDOW_MS;
      if (now < this.quickRetryUntilTs) {
        const quickDelayMs = unreachableSinceTs + QUICK_RETRY_INTERVAL_MS - now;
        delayMs = Math.min(delayMs, Math.max(0, quickDelayMs));
      }
    }
    this.nextAllowedTs = now + delayMs;
    return delayMs;
  }

  getFailures(): number {
    return this.failures;
  }
}

export { HostBackoff as SshBackoff };

const MACTOP_STREAM_PATH_PREFIX =
  'export PATH="${PATH:+$PATH:}/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/bin:/usr/bin:/bin:/usr/sbin:/sbin"';

function normalizeMactopIntervalMs(intervalMs?: number): number {
  if (typeof intervalMs !== "number" || !Number.isFinite(intervalMs)) {
    return DEFAULT_MACTOP_STREAM_INTERVAL_MS;
  }
  return Math.max(
    MIN_MACTOP_STREAM_INTERVAL_MS,
    Math.min(MAX_MACTOP_STREAM_INTERVAL_MS, Math.round(intervalMs)),
  );
}

/**
 * Build the local POSIX shell script that locates `mactop` and `exec`s it in
 * continuous headless NDJSON mode (`--count 0`) so `mactop` itself owns the
 * isolated process group PID (or exits 127 when absent).
 */
export function buildLocalMactopStreamScript(
  intervalMs = DEFAULT_MACTOP_STREAM_INTERVAL_MS,
): string {
  const interval = normalizeMactopIntervalMs(intervalMs);
  return [
    MACTOP_STREAM_PATH_PREFIX,
    'mactop_bin="$(command -v mactop 2>/dev/null || true)"',
    '[ -n "$mactop_bin" ] || exit 127',
    `exec "$mactop_bin" --headless --count 0 -i ${interval}`,
  ].join("\n");
}

/**
 * Build the remote POSIX shell script for persistent SSH streaming `mactop`
 * with a zero-dependency stdin-EOF watchdog (`read` shell builtin) + signal
 * traps so remote `mactop` always exits cleanly with zero orphans when SSH
 * disconnects, stdin closes, or the server disposes.
 *
 * Duplicates stdin to fd 3 before backgrounding so POSIX 2.9.3.1 (which binds
 * stdin of background lists in non-interactive shells to `/dev/null`) never
 * triggers premature EOF in the watchdog.
 */
export function buildRemoteMactopStreamScript(
  intervalMs = DEFAULT_MACTOP_STREAM_INTERVAL_MS,
): string {
  const interval = normalizeMactopIntervalMs(intervalMs);
  return [
    MACTOP_STREAM_PATH_PREFIX,
    'mactop_bin="$(command -v mactop 2>/dev/null || true)"',
    '[ -n "$mactop_bin" ] || exit 127',
    "exec 3<&0 </dev/null",
    `"$mactop_bin" --headless --count 0 -i ${interval} </dev/null 3<&- 2>/dev/null &`,
    "mpid=$!",
    '( while IFS= read -r _; do :; done; kill -TERM "$mpid" 2>/dev/null || true; sleep 1; kill -KILL "$mpid" 2>/dev/null || true ) <&3 3<&- >/dev/null 2>&1 &',
    "wpid=$!",
    "exec 3<&-",
    'trap \'kill -TERM "$mpid" 2>/dev/null || true; kill "$wpid" 2>/dev/null || true; sleep 1; kill -KILL "$mpid" 2>/dev/null || true; exit 0\' TERM INT HUP',
    'wait "$mpid"',
    "rc=$?",
    'kill "$wpid" 2>/dev/null || true',
    'wait "$wpid" 2>/dev/null || true',
    'exit "$rc"',
  ].join("\n");
}

/**
 * Build validated OpenSSH CLI arguments for a dedicated non-multiplexed,
 * non-PTY persistent `mactop` stream (`ControlMaster=no`, `ControlPath=none`,
 * `RequestTTY=no`, `ServerAliveInterval=10`, `ServerAliveCountMax=2`).
 */
export function buildSshMactopStreamArgs(
  node: Pick<NodeConfig, "host" | "sshUser" | "sshPort">,
  intervalMs = DEFAULT_MACTOP_STREAM_INTERVAL_MS,
): string[] {
  const { target, sshPort } = validateSshTarget(node);
  const remoteScript = buildRemoteMactopStreamScript(intervalMs);
  const remoteCmd = `sh -c ${shellSingleQuote(remoteScript)}`;
  const args: string[] = [
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=5",
    "-o",
    "ServerAliveInterval=10",
    "-o",
    "ServerAliveCountMax=2",
    "-o",
    "ControlMaster=no",
    "-o",
    "ControlPath=none",
    "-o",
    "ClearAllForwardings=yes",
    "-o",
    "RequestTTY=no",
    "-o",
    "StdinNull=no",
    "-o",
    "ForkAfterAuthentication=no",
    "-o",
    "LogLevel=ERROR",
  ];
  if (sshPort) {
    args.push("-p", String(sshPort));
  }
  args.push("--", target, remoteCmd);
  return args;
}

let nextStreamToken = 1;
const activeStreamKillers = new Map<number, () => void>();
let processExitHookAttached = false;

function onProcessExitCleanupStreams(): void {
  for (const killFn of activeStreamKillers.values()) {
    try {
      killFn();
    } catch {
      // Ignore cleanup errors during process exit
    }
  }
  activeStreamKillers.clear();
}

function registerActiveStream(killFn: () => void): number {
  const token = nextStreamToken++;
  activeStreamKillers.set(token, killFn);
  if (!processExitHookAttached) {
    processExitHookAttached = true;
    process.on("exit", onProcessExitCleanupStreams);
  }
  return token;
}

function unregisterActiveStream(token: number): void {
  activeStreamKillers.delete(token);
  if (processExitHookAttached && activeStreamKillers.size === 0) {
    processExitHookAttached = false;
    process.removeListener("exit", onProcessExitCleanupStreams);
  }
}

function spawnManagedStreamProcess(
  file: string,
  args: string[],
  callbacks: MactopStreamCallbacks,
  opts: { useProcessGroup: boolean; keepStdinOpen: boolean },
): MactopStreamHandle {
  const isolateGroup = opts.useProcessGroup && process.platform !== "win32";
  const child: ChildProcess = spawn(file, args, {
    stdio: [opts.keepStdinOpen ? "pipe" : "ignore", "pipe", "pipe"],
    detached: isolateGroup,
  });

  let stopped = false;
  let exited = false;
  let groupKillSent = false;
  let killTimer: NodeJS.Timeout | null = null;
  let stderrBytes = 0;
  const stderrChunks: Buffer[] = [];

  const signalProcessGroup = (sig: NodeJS.Signals): boolean => {
    if (!isolateGroup || typeof child.pid !== "number" || child.pid <= 0) {
      return false;
    }
    try {
      process.kill(-child.pid, sig);
      return true;
    } catch {
      return false;
    }
  };

  const hasLivingProcessGroup = (): boolean => {
    if (!isolateGroup || typeof child.pid !== "number" || child.pid <= 0) {
      return false;
    }
    try {
      process.kill(-child.pid, 0);
      return true;
    } catch (err) {
      return (err as NodeJS.ErrnoException)?.code !== "ESRCH";
    }
  };

  const signalChild = (sig: NodeJS.Signals): void => {
    if (signalProcessGroup(sig)) {
      return;
    }
    try {
      child.kill(sig);
    } catch {
      // Already exited
    }
  };

  const streamToken = registerActiveStream(() => {
    signalChild("SIGKILL");
  });

  const cleanupTimers = (preserveGroupKill: boolean) => {
    if (killTimer && !preserveGroupKill) {
      clearTimeout(killTimer);
      killTimer = null;
    }
    if (!preserveGroupKill) {
      unregisterActiveStream(streamToken);
    }
  };

  const finishExit = (
    code: number | null,
    signal: NodeJS.Signals | null,
    errorMessage?: string,
  ) => {
    if (exited) return;
    exited = true;
    const preserveGroupKill =
      isolateGroup && stopped && !groupKillSent && hasLivingProcessGroup();
    cleanupTimers(preserveGroupKill);
    if (stopped) return;
    const stderr = Buffer.concat(stderrChunks).toString("utf8");
    callbacks.onExit({
      code,
      signal,
      stderr,
      ...(errorMessage ? { errorMessage } : {}),
    });
  };

  // Prevent uncaught EPIPE if remote SSH exits while stdin is being closed
  child.stdin?.on("error", () => {
    // Ignore pipe close errors
  });

  child.stdout?.on("data", (chunk: Buffer) => {
    if (stopped || exited) return;
    callbacks.onStdout(chunk);
  });

  // Always drain stderr so the child can never deadlock on a full pipe,
  // while keeping buffered bytes strictly bounded.
  child.stderr?.on("data", (chunk: Buffer) => {
    if (stderrBytes >= STREAM_STDERR_MAX_BYTES) return;
    const remaining = STREAM_STDERR_MAX_BYTES - stderrBytes;
    const slice = chunk.length > remaining ? chunk.subarray(0, remaining) : chunk;
    stderrChunks.push(slice);
    stderrBytes += slice.length;
  });

  child.on("error", (err: NodeJS.ErrnoException) => {
    finishExit(
      typeof err.code === "number" ? err.code : 1,
      null,
      err.message || "stream spawn failed",
    );
  });

  child.on("close", (code, signal) => {
    finishExit(code, signal);
  });

  return {
    stop() {
      if (stopped) return;
      stopped = true;
      try {
        child.stdin?.end();
      } catch {
        // Ignore
      }
      try {
        child.stdout?.destroy();
      } catch {
        // Ignore
      }
      try {
        child.stderr?.destroy();
      } catch {
        // Ignore
      }
      if (exited) {
        if (!hasLivingProcessGroup()) {
          cleanupTimers(false);
        }
        return;
      }
      signalChild("SIGTERM");
      if (!killTimer) {
        killTimer = setTimeout(() => {
          killTimer = null;
          groupKillSent = true;
          signalChild("SIGKILL");
          unregisterActiveStream(streamToken);
        }, KILL_GRACE_MS);
        killTimer.unref?.();
      }
    },
  };
}

/**
 * Spawn a persistent local `mactop --headless --count 0` process in its own
 * POSIX process group (`exec "$mactop_bin"`).
 */
export function spawnLocalMactopStream(
  callbacks: MactopStreamCallbacks,
  options?: MactopStreamOptions,
): MactopStreamHandle {
  const script = buildLocalMactopStreamScript(options?.intervalMs);
  return spawnManagedStreamProcess("/bin/sh", ["-c", script], callbacks, {
    useProcessGroup: true,
    keepStdinOpen: false,
  });
}

/**
 * Spawn a persistent remote `mactop --headless --count 0` stream over a
 * dedicated non-multiplexed SSH session (`ssh` via PATH, honoring container
 * wrappers) with a remote stdin-EOF watchdog for zero-orphan cleanup.
 */
export function spawnSshMactopStream(
  node: Pick<NodeConfig, "host" | "sshUser" | "sshPort">,
  callbacks: MactopStreamCallbacks,
  options?: MactopStreamOptions,
): MactopStreamHandle {
  let args: string[];
  try {
    args = buildSshMactopStreamArgs(node, options?.intervalMs);
  } catch (err) {
    let stopped = false;
    const msg = err instanceof Error ? err.message : "Invalid SSH target";
    queueMicrotask(() => {
      if (stopped) return;
      callbacks.onExit({ code: 1, signal: null, stderr: "", errorMessage: msg });
    });
    return {
      stop() {
        stopped = true;
      },
    };
  }
  return spawnManagedStreamProcess("ssh", args, callbacks, {
    useProcessGroup: false,
    keepStdinOpen: true,
  });
}

/**
 * Unified persistent `mactop` stream launcher (local process group vs SSH).
 */
export function spawnMactopStream(
  node: Pick<NodeConfig, "host" | "sshUser" | "sshPort" | "connection" | "isLocal">,
  callbacks: MactopStreamCallbacks,
  options?: MactopStreamOptions,
): MactopStreamHandle {
  if (node.isLocal || node.connection === "local") {
    return spawnLocalMactopStream(callbacks, options);
  }
  return spawnSshMactopStream(node, callbacks, options);
}
