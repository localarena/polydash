/**
 * Honest numeric & telemetry formatting helpers.
 * Missing / null / undefined / NaN values always render as "—" (never fabricated 0).
 */

export const DASH = '—';

export function isNum(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

export function fmtNum(v: number | null | undefined, digits = 0): string {
  if (!isNum(v)) return DASH;
  return v.toLocaleString('en-US', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function fmtPct(v: number | null | undefined, digits = 0): string {
  if (!isNum(v)) return DASH;
  return `${v.toFixed(digits)}%`;
}

export function fmtTemp(v: number | null | undefined, digits = 0): string {
  if (!isNum(v)) return DASH;
  return `${v.toFixed(digits)}°C`;
}

export function fmtWatts(v: number | null | undefined, digits = 1): string {
  if (!isNum(v)) return DASH;
  return `${v >= 100 ? v.toFixed(0) : v.toFixed(digits)}W`;
}

export function fmtTps(v: number | null | undefined): string {
  if (!isNum(v)) return DASH;
  if (v === 0) return '0.0';
  if (v >= 1000) return `${(v / 1000).toFixed(2)}k`;
  if (v >= 100) return v.toFixed(0);
  return v.toFixed(1);
}

export function fmtGiB(bytes: number | null | undefined, digits = 1): string {
  if (!isNum(bytes)) return DASH;
  const gib = bytes / 1024 ** 3;
  if (gib >= 1024) return `${(gib / 1024).toFixed(2)} TiB`;
  if (gib >= 100) return `${gib.toFixed(digits === 1 ? 1 : digits)} GiB`;
  if (gib < 1 && bytes > 0) return `${(bytes / 1024 ** 2).toFixed(0)} MiB`;
  return `${gib.toFixed(digits)} GiB`;
}

export function fmtGiBShort(bytes: number | null | undefined): string {
  if (!isNum(bytes)) return DASH;
  const gib = bytes / 1024 ** 3;
  if (gib >= 1024) return `${(gib / 1024).toFixed(1)}T`;
  if (gib >= 10) return `${gib.toFixed(1)}`;
  return `${gib.toFixed(1)}`;
}

export function fmtMiB(mib: number | null | undefined): string {
  if (!isNum(mib)) return DASH;
  if (mib >= 1024) return `${(mib / 1024).toFixed(1)} GiB`;
  return `${Math.round(mib).toLocaleString('en-US')} MiB`;
}

export function fmtStorage(bytes: number | null | undefined): string {
  if (!isNum(bytes)) return DASH;
  const tib = bytes / 1024 ** 4;
  if (tib >= 1) return `${tib.toFixed(1)} TiB`;
  const gib = bytes / 1024 ** 3;
  if (gib >= 1) return `${gib.toFixed(0)} GiB`;
  return `${(bytes / 1024 ** 2).toFixed(0)} MiB`;
}

export function fmtRateBytes(bps: number | null | undefined): string {
  if (!isNum(bps)) return DASH;
  if (bps < 1024) return `${Math.round(bps)} B/s`;
  if (bps < 1024 ** 2) return `${(bps / 1024).toFixed(1)} KB/s`;
  if (bps < 1024 ** 3) return `${(bps / 1024 ** 2).toFixed(1)} MB/s`;
  return `${(bps / 1024 ** 3).toFixed(2)} GB/s`;
}

export function fmtCompactTokens(count: number | null | undefined): string {
  if (!isNum(count)) return DASH;
  if (count >= 1e9) return `${(count / 1e9).toFixed(2)}B`;
  if (count >= 1e6) return `${(count / 1e6).toFixed(2)}M`;
  if (count >= 1e3) return `${(count / 1e3).toFixed(1)}K`;
  return Math.round(count).toLocaleString('en-US');
}

export function fmtContextLen(ctx: number | null | undefined): string {
  if (!isNum(ctx) || ctx <= 0) return '';
  if (ctx >= 1_000_000) {
    const m = ctx / 1_048_576;
    return `${m % 1 < 0.05 ? Math.round(m) : m.toFixed(1)}M ctx`;
  }
  if (ctx >= 1024) {
    return `${Math.round(ctx / 1024)}K ctx`;
  }
  return `${ctx} ctx`;
}

export function fmtUptime(sec: number | null | undefined): string {
  if (!isNum(sec) || sec < 0) return DASH;
  const d = Math.floor(sec / 86400);
  const h = Math.floor((sec % 86400) / 3600);
  const m = Math.floor((sec % 3600) / 60);
  if (d > 0) return `${d}d ${h}h`;
  if (h > 0) return `${h}h ${m}m`;
  return `${m}m`;
}

export function fmtLatencySec(sec: number | null | undefined): string {
  if (!isNum(sec)) return DASH;
  if (sec < 0.001) return `${(sec * 1e6).toFixed(0)}µs`;
  if (sec < 1) return `${(sec * 1000).toFixed(0)}ms`;
  return `${sec.toFixed(2)}s`;
}

export function fmtClock(mhz: number | null | undefined): string {
  if (!isNum(mhz)) return DASH;
  if (mhz >= 1000) return `${(mhz / 1000).toFixed(2)} GHz`;
  return `${Math.round(mhz)} MHz`;
}

export function fmtRelativeTime(ts: number | string | null | undefined): string {
  if (ts == null) return DASH;
  const ms = typeof ts === 'string' ? Date.parse(ts) : ts;
  if (!Number.isFinite(ms)) return DASH;
  const diffSec = Math.max(0, Math.round((Date.now() - ms) / 1000));
  if (diffSec < 5) return 'just now';
  if (diffSec < 60) return `${diffSec}s ago`;
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`;
  return `${Math.floor(diffSec / 86400)}d ago`;
}

export function fmtClockTime(ts: number): string {
  const d = new Date(ts);
  return d.toLocaleTimeString('en-US', {
    hour12: false,
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

export function fmtShortModelName(model: string | null | undefined): string {
  if (!model) return DASH;
  // Strip HF paths or org prefixes nicely while preserving recognizable names
  const cleaned = model.replace(/^\/.*?\/models--/, '').replace(/--/g, '/');
  const parts = cleaned.split('/');
  return parts[parts.length - 1] || model;
}

export function platformShortLabel(platform: string, gpuModel?: string | null): string {
  if (platform === 'dgx-spark') return 'GB10';
  if (platform === 'lucebox') return 'LuceBox';
  if (platform === 'http-endpoint') return 'HTTP API';
  if (platform === 'apple-silicon') {
    if (gpuModel) {
      const m = gpuModel.match(/M\d+\s*(Ultra|Max|Pro)?/i);
      if (m) return m[0].trim();
    }
    return 'Apple Silicon';
  }
  if (gpuModel) {
    return gpuModel.replace(/^NVIDIA\s+/i, '').slice(0, 14);
  }
  return 'Linux GPU';
}

export function fmtConciseError(raw: string | null | undefined, maxLen = 96): string | null {
  if (!raw) return null;
  const cleaned = raw.replace(/\x1b\[[0-9;]*[a-zA-Z]/g, '').trim();
  if (!cleaned) return null;

  if (cleaned.startsWith('Command failed:')) {
    if (/\btimed out\b|\bETIMEDOUT\b/i.test(cleaned)) return 'Poll command timed out';
    if (/\bpermission denied\b|\bpublickey\b/i.test(cleaned)) return 'SSH authentication failed';
    if (/\bconnection refused\b/i.test(cleaned)) return 'Connection refused';
    if (/\bhost key verification failed\b/i.test(cleaned)) return 'SSH host key verification failed';
    if (/\bcould not resolve hostname\b|\bno route to host\b|\bnetwork is unreachable\b/i.test(cleaned)) {
      return 'Host unreachable';
    }
    if (/\bconnection closed\b|\bbroken pipe\b|\bconnection reset\b/i.test(cleaned)) {
      return 'SSH connection closed';
    }

    const lines = cleaned
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l.length > 0);
    // Prefer a concrete stderr reason line over the raw "Command failed: ssh ..." header
    const reasonLine = lines.slice(1).find((l) => !/^command failed:/i.test(l));
    if (reasonLine) {
      return reasonLine.length > maxLen
        ? `${reasonLine.slice(0, maxLen - 3)}...`
        : reasonLine;
    }
    if (/\bssh\b/i.test(cleaned)) return 'SSH poll command failed';
    return 'Collector command failed';
  }

  const firstLine = cleaned
    .split(/\r?\n/)
    .map((l) => l.trim())
    .find((l) => l.length > 0);
  if (!firstLine) return null;

  return firstLine.length > maxLen
    ? `${firstLine.slice(0, maxLen - 3)}...`
    : firstLine;
}

export function engineLabel(backend: string): string {
  switch (backend) {
    case 'tensorfold':
      return 'TensorFold';
    case 'ds41-fast':
      return 'DS41-Fast';
    case 'hyperflare':
    case 'flare':
      return 'Hyperflare';
    case 'nemochonk':
      return 'NemoChonk';
    case 'strata':
      return 'Strata';
    case 'tundra':
      return 'Tundra';
    case 'splash':
      return 'Splash';
    case 'mtplx':
      return 'MTPLX';
    case 'kaillm':
      return 'kaiLLM';
    case 'nativ':
      return 'Nativ';
    case 'lucebox':
      return 'LuceBox';
    case 'vllm':
      return 'vLLM';
    case 'sglang':
      return 'SGLang';
    case 'llama.cpp':
      return 'llama.cpp';
    case 'ollama':
      return 'Ollama';
    case 'mlx-serve':
      return 'MLX-Serve';
    case 'omlx':
      return 'oMLX';
    case 'sushi':
      return 'Sushi';
    case 'anemll-forge':
      return 'ANEMLL-Forge';
    case 'localcode':
      return 'LocalCode';
    case 'litellm':
      return 'LiteLLM';
    case 'comfyui':
      return 'ComfyUI';
    case 'openai-compat':
      return 'OpenAI';
    default:
      return backend || 'Engine';
  }
}
