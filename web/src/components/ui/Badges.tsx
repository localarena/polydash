import React from 'react';
import type {
  AlertSeverity,
  EngineBackend,
  NodeRole,
  NodeStatus,
  PlatformType,
} from '@shared/types';
import { engineLabel, platformShortLabel } from '@/lib/format';

export function StatusDot({
  status,
  pulse = false,
  size = 'sm',
}: {
  status: NodeStatus | 'online' | 'warming' | 'degraded' | 'offline' | 'initializing';
  pulse?: boolean;
  size?: 'xs' | 'sm' | 'md';
}) {
  const color =
    status === 'online'
      ? 'var(--status-success)'
      : status === 'warming' || status === 'degraded'
        ? 'var(--status-warning)'
        : status === 'sleeping' || status === 'initializing'
          ? 'var(--status-info)'
          : 'var(--status-danger)';

  const dim = size === 'xs' ? 'h-1.5 w-1.5' : size === 'md' ? 'h-2.5 w-2.5' : 'h-2 w-2';

  return (
    <span className="relative inline-flex shrink-0 items-center justify-center">
      {pulse && (status === 'online' || status === 'initializing') && (
        <span
          className={`animate-pulse-live absolute inline-flex rounded-full ${dim}`}
          style={{ backgroundColor: color, opacity: 0.45 }}
        />
      )}
      <span
        className={`relative inline-block rounded-full ${dim}`}
        style={{ backgroundColor: color }}
      />
    </span>
  );
}

export function PlatformBadge({
  platform,
  chipLabel,
  gpuModel,
  compact = false,
}: {
  platform: PlatformType;
  chipLabel?: string | null;
  gpuModel?: string | null;
  compact?: boolean;
}) {
  const label = chipLabel || platformShortLabel(platform, gpuModel);
  const isApple = platform === 'apple-silicon';
  const isLucebox = platform === 'lucebox';
  const isHttpEndpoint = platform === 'http-endpoint';
  const color = isLucebox
    ? 'var(--accent)'
    : isHttpEndpoint
      ? 'var(--status-cyan)'
      : isApple
        ? 'var(--status-violet)'
        : 'var(--text-secondary)';
  const bg = isLucebox
    ? 'var(--accent-soft)'
    : isHttpEndpoint
      ? 'var(--status-cyan-soft)'
      : isApple
        ? 'var(--status-violet-soft)'
        : 'var(--bg-elevated)';
  const border = isLucebox ? '1px solid var(--accent-border)' : '1px solid var(--border-subtle)';

  return (
    <span
      className={`mono-num inline-flex shrink-0 items-center whitespace-nowrap rounded font-medium leading-none tracking-tight ${
        compact ? 'px-1 py-[2px] text-[9px]' : 'px-1.5 py-0.5 text-[10px]'
      }`}
      style={{
        backgroundColor: bg,
        color,
        border,
      }}
    >
      {label}
    </span>
  );
}

export function RoleBadge({
  role,
  tpSize,
  compact = false,
}: {
  role: NodeRole | 'sidecar';
  tpSize?: number | null;
  compact?: boolean;
}) {
  const sizeClass = compact
    ? 'px-1 py-[2px] text-[9px] tracking-wide'
    : 'px-1.5 py-0.5 text-[10px] tracking-wider';

  if (role === 'standalone') {
    return (
      <span
        className={`inline-flex shrink-0 items-center whitespace-nowrap rounded font-medium uppercase leading-none ${sizeClass}`}
        style={{
          backgroundColor: 'var(--bg-elevated)',
          color: 'var(--text-muted)',
          border: '1px solid var(--border-subtle)',
        }}
      >
        Standalone
      </span>
    );
  }

  const tpPrefix = tpSize && tpSize > 1 ? `TP=${tpSize} ` : '';
  if (role === 'head') {
    return (
      <span
        className={`inline-flex shrink-0 items-center whitespace-nowrap rounded font-semibold uppercase leading-none ${sizeClass}`}
        style={{
          backgroundColor: 'var(--accent-soft)',
          color: 'var(--accent)',
          border: '1px solid var(--accent-border)',
        }}
      >
        {tpPrefix}Head
      </span>
    );
  }

  if (role === 'follower') {
    return (
      <span
        className={`inline-flex shrink-0 items-center whitespace-nowrap rounded font-semibold uppercase leading-none ${sizeClass}`}
        style={{
          backgroundColor: 'var(--status-info-soft)',
          color: 'var(--status-info)',
          border: '1px solid rgba(56, 189, 248, 0.25)',
        }}
      >
        {tpPrefix}Follower
      </span>
    );
  }

  return (
    <span
      className={`inline-flex items-center rounded font-medium uppercase leading-none ${sizeClass}`}
      style={{
        backgroundColor: 'var(--status-violet-soft)',
        color: 'var(--status-violet)',
      }}
    >
      Sidecar
    </span>
  );
}

export function EngineBadge({
  backend,
  version,
  compact = false,
  title,
}: {
  backend: EngineBackend;
  version?: string | null;
  compact?: boolean;
  title?: string;
}) {
  const palette: Record<string, { bg: string; color: string }> = {
    tensorfold: { bg: 'var(--accent-soft)', color: 'var(--accent)' },
    'ds41-fast': { bg: 'var(--accent-soft)', color: 'var(--accent)' },
    hyperflare: { bg: 'var(--status-warning-soft)', color: 'var(--status-warning)' },
    flare: { bg: 'var(--status-warning-soft)', color: 'var(--status-warning)' },
    nemochonk: { bg: 'var(--status-cyan-soft)', color: 'var(--status-cyan)' },
    strata: { bg: 'var(--status-cyan-soft)', color: 'var(--status-cyan)' },
    tundra: { bg: 'var(--status-cyan-soft)', color: 'var(--status-cyan)' },
    splash: { bg: 'var(--status-info-soft)', color: 'var(--status-info)' },
    mtplx: { bg: 'var(--status-violet-soft)', color: 'var(--status-violet)' },
    kaillm: { bg: 'var(--status-success-soft)', color: 'var(--status-success)' },
    nativ: { bg: 'var(--status-violet-soft)', color: 'var(--status-violet)' },
    lucebox: { bg: 'var(--accent-soft)', color: 'var(--accent)' },
    'mlx-serve': { bg: 'var(--status-violet-soft)', color: 'var(--status-violet)' },
    omlx: { bg: 'var(--status-violet-soft)', color: 'var(--status-violet)' },
    sushi: { bg: 'var(--status-warning-soft)', color: 'var(--status-warning)' },
    'anemll-forge': { bg: 'var(--status-cyan-soft)', color: 'var(--status-cyan)' },
    localcode: { bg: 'var(--status-violet-soft)', color: 'var(--status-violet)' },
    vllm: { bg: 'var(--status-info-soft)', color: 'var(--status-info)' },
    sglang: { bg: 'var(--status-info-soft)', color: 'var(--status-info)' },
    'llama.cpp': { bg: 'var(--status-success-soft)', color: 'var(--status-success)' },
    ollama: { bg: 'var(--bg-elevated)', color: 'var(--text-primary)' },
    comfyui: { bg: 'var(--status-success-soft)', color: 'var(--status-success)' },
    litellm: { bg: 'var(--status-info-soft)', color: 'var(--status-info)' },
  };
  const style = palette[backend] ?? { bg: 'var(--bg-elevated)', color: 'var(--text-secondary)' };
  const isLucebox = backend === 'lucebox';

  return (
    <span
      title={title}
      className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded font-semibold leading-none tracking-tight ${
        compact ? 'px-1.5 py-[2px] text-[9.5px]' : 'px-1.5 py-0.5 text-[10px]'
      }`}
      style={{
        backgroundColor: style.bg,
        color: style.color,
        border: isLucebox ? '1px solid var(--accent-border)' : undefined,
      }}
    >
      <span>{engineLabel(backend)}</span>
      {version && (
        <span className="mono-num opacity-75">
          {version.startsWith('v') ? version : `v${version}`}
        </span>
      )}
    </span>
  );
}

export function AlertChip({
  severity,
  label,
  title,
}: {
  severity: AlertSeverity;
  label: string;
  title?: string;
}) {
  const bg =
    severity === 'critical'
      ? 'var(--status-danger-soft)'
      : severity === 'warning'
        ? 'var(--status-warning-soft)'
        : 'var(--status-info-soft)';
  const color =
    severity === 'critical'
      ? 'var(--status-danger)'
      : severity === 'warning'
        ? 'var(--status-warning)'
        : 'var(--status-info)';

  return (
    <span
      title={title}
      className="inline-flex max-w-full items-center gap-1 truncate rounded px-1.5 py-0.5 text-[10px] font-medium leading-none"
      style={{ backgroundColor: bg, color }}
    >
      <span
        className="h-1.5 w-1.5 shrink-0 rounded-full"
        style={{ backgroundColor: color }}
      />
      <span className="truncate">{label}</span>
    </span>
  );
}

export function Pill({
  children,
  tone = 'neutral',
}: {
  children: React.ReactNode;
  tone?: 'neutral' | 'accent' | 'info' | 'violet' | 'cyan' | 'success' | 'warning' | 'danger';
}) {
  const map = {
    neutral: { bg: 'var(--bg-elevated)', color: 'var(--text-secondary)' },
    accent: { bg: 'var(--accent-soft)', color: 'var(--accent)' },
    info: { bg: 'var(--status-info-soft)', color: 'var(--status-info)' },
    violet: { bg: 'var(--status-violet-soft)', color: 'var(--status-violet)' },
    cyan: { bg: 'var(--status-cyan-soft)', color: 'var(--status-cyan)' },
    success: { bg: 'var(--status-success-soft)', color: 'var(--status-success)' },
    warning: { bg: 'var(--status-warning-soft)', color: 'var(--status-warning)' },
    danger: { bg: 'var(--status-danger-soft)', color: 'var(--status-danger)' },
  };
  const s = map[tone];
  return (
    <span
      className="mono-num inline-flex items-center rounded px-1.5 py-0.5 text-[10px] font-medium leading-none"
      style={{
        backgroundColor: s.bg,
        color: s.color,
        border: '1px solid var(--border-subtle)',
      }}
    >
      {children}
    </span>
  );
}

export function PanelHeader({
  title,
  subtitle,
  right,
  icon,
  compact = false,
}: {
  title: string;
  subtitle?: string;
  right?: React.ReactNode;
  icon?: React.ReactNode;
  compact?: boolean;
}) {
  return (
    <div className={`${compact ? 'mb-2' : 'mb-3'} flex items-center justify-between gap-2`}>
      <div className="flex min-w-0 items-center gap-1.5">
        {icon && (
          <span className="shrink-0" style={{ color: 'var(--text-muted)' }}>
            {icon}
          </span>
        )}
        <h2
          className={`truncate font-semibold uppercase tracking-wider ${
            compact ? 'text-[11px]' : 'text-xs'
          }`}
          style={{ color: 'var(--text-secondary)' }}
        >
          {title}
        </h2>
        {subtitle && (
          <span className="truncate text-[11px]" style={{ color: 'var(--text-muted)' }}>
            {subtitle}
          </span>
        )}
      </div>
      {right && <div className="shrink-0">{right}</div>}
    </div>
  );
}
