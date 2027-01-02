import { ArrowUpRight, BatteryCharging, ExternalLink, Globe, HardDrive, Link2, Network } from 'lucide-react';
import { selectPrimaryStorageVolume } from '@shared/storage';
import type { EngineSnapshot, NodeSnapshot } from '@shared/types';
import {
  DASH,
  fmtClock,
  fmtConciseError,
  fmtContextLen,
  fmtGiB,
  fmtPct,
  fmtRateBytes,
  fmtRelativeTime,
  fmtShortModelName,
  fmtStorage,
  fmtTemp,
  fmtTps,
  fmtUptime,
  fmtWatts,
  isNum,
} from '@/lib/format';
import { getGpuLoadState } from '@/lib/gpuState';
import { Link } from '@/lib/router';
import {
  getNodeObservedAt,
  isNodeInitializing,
  useClusterData,
} from '@/lib/useClusterData';
import { MicroBar } from './charts/MicroBar';
import {
  DiscreteVramBar,
  getDiscreteVramSummary,
  SegmentedMemoryBar,
} from './charts/SegmentedMemoryBar';
import { Sparkline } from './charts/Sparkline';
import {
  AlertChip,
  EngineBadge,
  Pill,
  PlatformBadge,
  RoleBadge,
  StatusDot,
} from './ui/Badges';
import { EndpointBadge, EndpointRow } from './ui/EndpointChip';

export interface NodeCardProps {
  node: NodeSnapshot;
  kiosk?: boolean;
}

function safeWebUiUrl(raw: string | null | undefined): string | null {
  if (!raw) return null;
  try {
    const parsed = new URL(raw);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;
    return parsed.toString();
  } catch {
    return null;
  }
}

function webUiPortSuffix(href: string): string {
  try {
    const parsed = new URL(href);
    return parsed.port ? `:${parsed.port}` : '';
  } catch {
    return '';
  }
}

function getLuceboxAuthCode(engine: EngineSnapshot | null | undefined): 401 | 403 | null {
  if (!engine || engine.extra?.authRequired !== true) return null;
  const code = engine.extra?.authStatusCode ?? engine.extra?.httpStatus;
  if (code === 401 || code === 403) return code;
  if (engine.extra?.authStatus === 'forbidden') return 403;
  if (engine.extra?.authStatus === 'unauthorized') return 401;
  return null;
}

function selectHttpAuthEngine(
  mainEngines: EngineSnapshot[],
  platform: NodeSnapshot['platform'],
): EngineSnapshot | null {
  if (platform === 'lucebox') {
    return (
      mainEngines.find(
        (e) =>
          e.backend === 'lucebox' &&
          e.status === 'degraded' &&
          getLuceboxAuthCode(e) !== null,
      ) ??
      mainEngines.find(
        (e) => e.status === 'degraded' && getLuceboxAuthCode(e) !== null,
      ) ??
      null
    );
  }
  if (platform === 'http-endpoint') {
    return (
      mainEngines.find(
        (e) =>
          e.port === 8080 &&
          e.status === 'degraded' &&
          getLuceboxAuthCode(e) !== null,
      ) ??
      mainEngines.find(
        (e) => e.status === 'degraded' && getLuceboxAuthCode(e) !== null,
      ) ??
      null
    );
  }
  return null;
}

function selectPrimaryHttpEngine(
  mainEngines: EngineSnapshot[],
  platform: NodeSnapshot['platform'],
  authEngine: EngineSnapshot | null,
): EngineSnapshot | null {
  if (platform === 'lucebox') {
    return (
      mainEngines.find((e) => e.backend === 'lucebox') ??
      authEngine ??
      mainEngines[0] ??
      null
    );
  }
  if (platform === 'http-endpoint') {
    return (
      authEngine ??
      mainEngines.find((e) => e.port === 8080) ??
      mainEngines.find((e) => e.status === 'online' && Boolean(e.model)) ??
      mainEngines[0] ??
      null
    );
  }
  return null;
}

function getExtraNum(engine: EngineSnapshot | null | undefined, key: string): number | null {
  const val = engine?.extra?.[key];
  return typeof val === 'number' && Number.isFinite(val) ? val : null;
}

function getExtraStr(engine: EngineSnapshot | null | undefined, key: string): string | null {
  const val = engine?.extra?.[key];
  return typeof val === 'string' && val.trim().length > 0 ? val.trim() : null;
}

function shortGpuDeviceName(raw: string | null | undefined, index: number): string {
  const name = (raw ?? '').trim();
  if (!name) return `GPU ${index}`;
  return name
    .replace(/^AMD\s+Radeon\s+AI\s+PRO\s+/i, '')
    .replace(/^AMD\s+Radeon\s+/i, 'Radeon ')
    .replace(/^NVIDIA\s+GeForce\s+/i, '')
    .replace(/^NVIDIA\s+/i, '');
}

function fmtCompactGiBPair(usedBytes: number | null | undefined, totalBytes: number | null | undefined): string | null {
  if (!isNum(usedBytes) || !isNum(totalBytes) || totalBytes <= 0) return null;
  const usedG = usedBytes / 1024 ** 3;
  const totalG = totalBytes / 1024 ** 3;
  return `${usedG.toFixed(usedG >= 100 ? 0 : 1)}/${totalG.toFixed(totalG >= 100 ? 0 : 1)}G`;
}

export function NodeCard({ node, kiosk = false }: NodeCardProps) {
  const { isNodeStale } = useClusterData();
  const initializing = isNodeInitializing(node);
  const offline = !initializing && node.status === 'offline';
  const stale = !initializing && !offline && isNodeStale(node);
  const telemetryStale = offline || stale;
  const observedAt = getNodeObservedAt(node);

  const ip = node.staticInfo.lanIp || node.staticInfo.tailscaleIp || node.host;
  const primaryVol = selectPrimaryStorageVolume(node.storage, node.platform);

  const upRdma = node.rdma.filter(
    (r) => r.state.toUpperCase().includes('ACTIVE') || r.state.toUpperCase() === 'UP',
  );
  const roceThroughputBps = node.rdma.reduce(
    (acc, r) =>
      acc +
      Math.max(r.rxBytesPerSec ?? 0, r.rdmaRxBytesPerSec ?? 0) +
      Math.max(r.txBytesPerSec ?? 0, r.rdmaTxBytesPerSec ?? 0),
    0,
  );
  const maxRdmaRate = node.rdma.reduce((m, r) => Math.max(m, r.rateGbps ?? 0), 0);

  const avgFanRpm = (() => {
    const fans = node.thermals?.fans.filter((f) => isNum(f.rpm)) ?? [];
    if (fans.length === 0) return null;
    return Math.round(fans.reduce((s, f) => s + (f.rpm ?? 0), 0) / fans.length);
  })();

  const isApple = node.platform === 'apple-silicon';
  const isLucebox = node.platform === 'lucebox';
  const isSleepTolerant = node.sleepTolerant === true;
  const isHttpEndpoint = node.platform === 'http-endpoint';
  const isHttpAppliance = (isLucebox || isHttpEndpoint) && !isNum(node.gpu?.utilPct);
  const discreteVram = getDiscreteVramSummary(node);
  const webUiHref = safeWebUiUrl(node.webUiUrl);
  const webUiPortLabel = webUiHref ? webUiPortSuffix(webUiHref) : '';
  const showDramBw = isApple && isNum(node.gpu?.dramBandwidthGBs);
  const powerValue = isApple
    ? (node.gpu?.systemPowerW ?? node.cpu?.packagePowerW ?? node.gpu?.powerW)
    : (node.gpu?.powerW ?? node.cpu?.packagePowerW ?? node.gpu?.systemPowerW);
  const appleTempC = node.gpu?.tempC ?? node.cpu?.tempC ?? node.thermals?.maxSocTempC ?? null;
  const anePowerW =
    node.ane?.powerW ?? node.gpu?.anePowerW ?? node.cpu?.anePowerW ?? null;
  const aneUtilPct = node.ane?.utilPct ?? node.gpu?.aneActivePct ?? null;
  const aneActiveEngine = node.ane?.activeEngine ?? null;
  const aneCapableEngine = node.ane?.capableEngine ?? null;
  const appleCpuTooltip = (() => {
    if (!isApple) return undefined;
    const parts: string[] = [];
    if (isNum(node.cpu?.utilPct)) parts.push(`CPU ${Math.round(node.cpu!.utilPct!)}%`);
    const cc = node.cpu?.clusterCores;
    const cu = node.cpu?.clusterUtil;
    const clusters = (
      [
        ['S', cc?.s, cu?.s],
        ['P', cc?.p, cu?.p],
        ['E', cc?.e, cu?.e],
      ] as const
    )
      .filter(([, cores, util]) => (isNum(cores) && cores > 0) || isNum(util))
      .map(([k, cores, util]) =>
        isNum(util)
          ? `${isNum(cores) ? `${cores}` : ''}${k} ${Math.round(util)}%`
          : `${cores}${k}`,
      );
    if (clusters.length > 0) parts.push(clusters.join(' · '));
    if (isNum(node.cpu?.cpuPowerW)) parts.push(`CPU ${fmtWatts(node.cpu!.cpuPowerW!, 1)}`);
    if (isNum(node.cpu?.tempC)) parts.push(`${Math.round(node.cpu!.tempC!)}°C`);
    return parts.length > 0 ? parts.join(' · ') : undefined;
  })();
  const appleTempTooltip = (() => {
    if (!isApple) return undefined;
    const parts: string[] = [];
    if (isNum(node.gpu?.tempC)) parts.push(`GPU ${Math.round(node.gpu!.tempC!)}°C`);
    if (isNum(node.cpu?.tempC)) parts.push(`CPU ${Math.round(node.cpu!.tempC!)}°C`);
    if (avgFanRpm !== null) parts.push(`Fan ${avgFanRpm} rpm`);
    return parts.length > 0 ? parts.join(' · ') : undefined;
  })();
  const applePowerTooltip = (() => {
    if (!isApple) return undefined;
    const parts: string[] = [];
    const totalW = node.gpu?.systemPowerW ?? node.cpu?.packagePowerW;
    if (isNum(totalW)) parts.push(`Total ${fmtWatts(totalW, 1)}`);
    if (
      isNum(node.cpu?.packagePowerW) &&
      (!isNum(totalW) || Math.abs(node.cpu!.packagePowerW! - totalW) >= 0.05)
    ) {
      parts.push(`Pkg ${fmtWatts(node.cpu!.packagePowerW!, 1)}`);
    }
    if (isNum(node.gpu?.powerW)) parts.push(`GPU ${fmtWatts(node.gpu!.powerW!, 1)}`);
    if (isNum(node.cpu?.cpuPowerW)) parts.push(`CPU ${fmtWatts(node.cpu!.cpuPowerW!, 1)}`);
    if (isNum(node.gpu?.dramPowerW ?? node.cpu?.dramPowerW)) {
      parts.push(`DRAM ${fmtWatts(node.gpu?.dramPowerW ?? node.cpu?.dramPowerW, 1)}`);
    }
    if (isNum(anePowerW)) parts.push(`ANE ${fmtWatts(anePowerW, 1)}`);
    return parts.length > 0 ? parts.join(' · ') : undefined;
  })();
  const rdmaLinkLabel = node.rdma.some((r) =>
    (r.linkLayer ?? '').toLowerCase().includes('thunderbolt') || r.hca.startsWith('rdma_en'),
  )
    ? 'TB5'
    : 'G';
  const mainEngines = node.engines.filter((e) => e.role !== 'sidecar');
  const sidecars = node.engines.filter((e) => e.role === 'sidecar');
  const luceboxAuthEngine = selectHttpAuthEngine(mainEngines, node.platform);
  const primaryLuceboxEngine = selectPrimaryHttpEngine(
    mainEngines,
    node.platform,
    luceboxAuthEngine,
  );
  const luceboxAuthCode = getLuceboxAuthCode(luceboxAuthEngine);
  const luceboxAuthDegraded = Boolean(
    (isLucebox || isHttpEndpoint) &&
      luceboxAuthEngine !== null &&
      luceboxAuthCode !== null &&
      (node.status === 'degraded' || luceboxAuthEngine.status === 'degraded'),
  );
  const luceboxHttpStatus =
    isLucebox || isHttpEndpoint
      ? getExtraNum(luceboxAuthEngine ?? primaryLuceboxEngine, 'httpStatus')
      : null;
  const luceboxEmaDecodeTps = isLucebox ? getExtraNum(primaryLuceboxEngine, 'emaDecodeTps') : null;
  const luceboxEmaPrefillTps = isLucebox ? getExtraNum(primaryLuceboxEngine, 'emaPrefillTps') : null;
  const luceboxPhase = isLucebox ? getExtraStr(primaryLuceboxEngine, 'phase') : null;
  const luceboxActiveReqs =
    isLucebox && isNum(primaryLuceboxEngine?.activeRequests)
      ? primaryLuceboxEngine!.activeRequests!
      : null;
  const luceboxQueuedReqs =
    isLucebox && isNum(primaryLuceboxEngine?.queuedRequests)
      ? primaryLuceboxEngine!.queuedRequests!
      : isLucebox && isNum(primaryLuceboxEngine?.slots.waiting)
        ? primaryLuceboxEngine!.slots.waiting!
        : null;
  const luceboxVramGiB =
    isLucebox && isNum(primaryLuceboxEngine?.vramUsedGiB)
      ? primaryLuceboxEngine!.vramUsedGiB!
      : isLucebox && isNum(primaryLuceboxEngine?.deviceMemBytes)
        ? primaryLuceboxEngine!.deviceMemBytes! / 1024 ** 3
        : null;
  const luceboxResidentGpus = isLucebox ? getExtraStr(primaryLuceboxEngine, 'residentGpus') : null;
  const hasLuceboxThermalOrResidency =
    luceboxEmaDecodeTps !== null ||
    luceboxEmaPrefillTps !== null ||
    luceboxPhase !== null ||
    luceboxActiveReqs !== null ||
    luceboxQueuedReqs !== null ||
    luceboxVramGiB !== null ||
    luceboxResidentGpus !== null;

  const isFollowerNode =
    node.role === 'follower' &&
    mainEngines.every((e) => e.role === 'follower');
  const followerEngine = mainEngines.find((e) => e.role === 'follower') ?? null;

  const decodeHistory = node.recentHistory.map((p) => p.decodeTps);
  const gpuUtilHistory = node.recentHistory.map((p) => p.gpuUtilPct);
  const isFreshOnline = node.status === 'online' && !telemetryStale && !initializing;
  const gpuState = getGpuLoadState(node.gpu?.utilPct, isFreshOnline);

  const borderOverride =
    offline
      ? isSleepTolerant
        ? 'rgba(56, 189, 248, 0.28)'
        : 'rgba(239, 68, 68, 0.35)'
      : stale
        ? 'rgba(245, 158, 11, 0.38)'
        : !initializing && node.alerts.some((a) => a.severity === 'critical')
          ? 'rgba(239, 68, 68, 0.4)'
          : gpuState.cardBorderColor ?? undefined;

  const dotStatus = initializing
    ? 'initializing'
    : stale
      ? 'degraded'
      : node.status;

  return (
    <article
      className={`panel-interactive relative flex flex-col justify-between overflow-hidden rounded-xl ${
        kiosk ? 'p-3.5' : 'px-2.5 py-1.5'
      }`}
      style={borderOverride ? { borderColor: borderOverride } : undefined}
    >
      {/* Subtle Top Accent Bar for Actively Busy GPUs */}
      {gpuState.cardAccentColor && isFreshOnline && (
        <span
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-0 top-0 h-[2px]"
          style={{ backgroundColor: gpuState.cardAccentColor }}
        />
      )}
      {/* Top Section: Identity + Hardware Telemetry + Engines */}
      <div className={kiosk ? 'space-y-3' : 'space-y-1.5'}>
        {/* Header */}
        <div className={kiosk ? 'flex items-start justify-between gap-2' : 'space-y-0.5'}>
          {kiosk ? (
            <>
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <StatusDot
                    status={dotStatus}
                    pulse={isFreshOnline || initializing}
                  />
                  <Link
                    to={`/node/${encodeURIComponent(node.id)}`}
                    className="group inline-flex min-w-0 items-center gap-1 text-sm font-semibold tracking-tight hover:underline"
                    style={{ color: 'var(--text-primary)' }}
                    title={node.name}
                  >
                    <span className="truncate">{node.name}</span>
                    <ArrowUpRight
                      className="h-3.5 w-3.5 shrink-0 opacity-0 transition-opacity group-hover:opacity-100"
                      style={{ color: 'var(--accent)' }}
                    />
                  </Link>
                  <PlatformBadge
                    platform={node.platform}
                    chipLabel={node.staticInfo.chipLabel}
                    gpuModel={node.staticInfo.gpuModel}
                  />
                </div>
                <div
                  className="mono-num mt-0.5 flex flex-wrap items-center gap-1.5 text-[10.5px]"
                  style={{ color: 'var(--text-muted)' }}
                >
                  <span className="truncate">{ip}</span>
                  {telemetryStale && observedAt !== null ? (
                    <>
                      <span>·</span>
                      <span
                        style={{
                          color: offline
                            ? isSleepTolerant
                              ? 'var(--status-info)'
                              : 'var(--status-danger)'
                            : 'var(--status-warning)',
                        }}
                      >
                        last seen {fmtRelativeTime(observedAt)}
                      </span>
                    </>
                  ) : initializing ? (
                    <>
                      <span>·</span>
                      <span style={{ color: 'var(--status-info)' }}>connecting…</span>
                    </>
                  ) : (
                    <>
                      <span>·</span>
                      <span>
                        {isHttpAppliance && node.uptimeSec === null
                          ? 'HTTP API'
                          : `up ${fmtUptime(node.uptimeSec)}`}
                      </span>
                      {isNum(node.pollLatencyMs) && (
                        <>
                          <span>·</span>
                          <span>{Math.round(node.pollLatencyMs)}ms</span>
                        </>
                      )}
                    </>
                  )}
                </div>
              </div>

              <div className="flex shrink-0 flex-col items-end gap-1">
                <div className="flex items-center gap-1">
                  {stale && <Pill tone="warning">STALE</Pill>}
                  {initializing && <Pill tone="info">INIT</Pill>}
                  {isSleepTolerant && (
                    <Pill tone={offline ? 'info' : 'neutral'}>SLEEP-OK</Pill>
                  )}
                  <RoleBadge role={node.role} tpSize={node.tpSize} />
                </div>
                {node.battery?.present && (
                  <span
                    className="mono-num inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[9.5px] font-medium"
                    style={{
                      backgroundColor: node.battery.onAcPower
                        ? 'var(--status-success-soft)'
                        : 'var(--bg-elevated)',
                      color: node.battery.onAcPower
                        ? 'var(--status-success)'
                        : 'var(--text-secondary)',
                    }}
                    title={node.battery.source ?? undefined}
                  >
                    <BatteryCharging className="h-2.5 w-2.5" />
                    {isNum(node.battery.percent) ? `${Math.round(node.battery.percent)}%` : 'AC'}
                    {node.battery.onAcPower && isNum(node.battery.adapterWatts)
                      ? ` ${node.battery.adapterWatts}W`
                      : ''}
                  </span>
                )}
              </div>
            </>
          ) : (
            <>
              <div className="flex items-center justify-between gap-1">
                <div className="flex min-w-0 flex-1 items-center gap-1.5">
                  <StatusDot
                    status={dotStatus}
                    pulse={isFreshOnline || initializing}
                    size="xs"
                  />
                  <Link
                    to={`/node/${encodeURIComponent(node.id)}`}
                    className="group inline-flex min-w-0 items-center gap-0.5 text-[12.5px] font-semibold leading-tight tracking-tight hover:underline"
                    style={{ color: 'var(--text-primary)' }}
                    title={node.name}
                  >
                    <span className="truncate">{node.name.replace(/\.local$/i, '')}</span>
                    <ArrowUpRight
                      className="hidden h-3 w-3 shrink-0 group-hover:inline-block"
                      style={{ color: 'var(--accent)' }}
                    />
                  </Link>
                  <PlatformBadge
                    platform={node.platform}
                    chipLabel={node.staticInfo.chipLabel}
                    gpuModel={node.staticInfo.gpuModel}
                    compact
                  />
                </div>
                <div className="flex shrink-0 items-center gap-1">
                  {stale && <Pill tone="warning">STALE</Pill>}
                  {initializing && <Pill tone="info">INIT</Pill>}
                  {isSleepTolerant && offline && <Pill tone="info">SLEEP-OK</Pill>}
                  <RoleBadge role={node.role} tpSize={node.tpSize} compact />
                </div>
              </div>

              <div className="flex items-center justify-between gap-1.5">
                <div
                  className="mono-num flex min-w-0 items-center gap-1 truncate text-[10px] leading-tight"
                  style={{ color: 'var(--text-muted)' }}
                  title={
                    isNum(node.pollLatencyMs)
                      ? `${ip} · up ${fmtUptime(node.uptimeSec)} · ${Math.round(node.pollLatencyMs)}ms poll`
                      : undefined
                  }
                >
                  <span className="truncate">{ip}</span>
                  {telemetryStale && observedAt !== null ? (
                    <>
                      <span>·</span>
                      <span
                        className="shrink-0"
                        style={{
                          color: offline
                            ? isSleepTolerant
                              ? 'var(--status-info)'
                              : 'var(--status-danger)'
                            : 'var(--status-warning)',
                        }}
                      >
                        last seen {fmtRelativeTime(observedAt)}
                      </span>
                    </>
                  ) : initializing ? (
                    <>
                      <span>·</span>
                      <span className="shrink-0" style={{ color: 'var(--status-info)' }}>
                        connecting…
                      </span>
                    </>
                  ) : (
                    <>
                      <span>·</span>
                      <span className="shrink-0">
                        {isHttpAppliance && node.uptimeSec === null
                          ? 'HTTP API'
                          : `up ${fmtUptime(node.uptimeSec)}`}
                      </span>
                      {!node.battery?.present && isNum(node.pollLatencyMs) && (
                        <>
                          <span>·</span>
                          <span className="shrink-0">{Math.round(node.pollLatencyMs)}ms</span>
                        </>
                      )}
                    </>
                  )}
                </div>

                {node.battery?.present && (
                  <span
                    className="mono-num inline-flex shrink-0 items-center gap-0.5 rounded px-1 py-px text-[9px] font-medium leading-none"
                    style={{
                      backgroundColor: node.battery.onAcPower
                        ? 'var(--status-success-soft)'
                        : 'var(--bg-elevated)',
                      color: node.battery.onAcPower
                        ? 'var(--status-success)'
                        : 'var(--text-secondary)',
                    }}
                    title={node.battery.source ?? undefined}
                  >
                    <BatteryCharging className="h-2.5 w-2.5" />
                    {isNum(node.battery.percent) ? `${Math.round(node.battery.percent)}%` : 'AC'}
                    {node.battery.onAcPower && isNum(node.battery.adapterWatts)
                      ? ` ${node.battery.adapterWatts}W`
                      : ''}
                  </span>
                )}
              </div>
            </>
          )}
        </div>

        {/* Concise Status Banner (initializing / offline / stale / degraded) */}
        {initializing && (
          <div
            className="truncate rounded-md px-2.5 py-1.5 text-[11px]"
            style={{
              backgroundColor: 'var(--status-info-soft)',
              color: 'var(--status-info)',
            }}
          >
            Initializing — awaiting first telemetry sample…
          </div>
        )}
        {offline && (() => {
          const conciseErr = fmtConciseError(node.error, 88);
          const seenSuffix =
            observedAt !== null
              ? ` · Last seen ${fmtRelativeTime(observedAt)}`
              : '';
          if (isSleepTolerant) {
            return (
              <div
                className="truncate rounded-md px-2.5 py-1.5 text-[11px]"
                style={{
                  backgroundColor: 'var(--status-info-soft)',
                  color: 'var(--status-info)',
                }}
                title={`Sleep-tolerant node offline — critical unreachable alerts suppressed${conciseErr ? ` (${conciseErr})` : ''}${seenSuffix}`}
              >
                Offline (sleep-tolerant){seenSuffix}
                {conciseErr ? ` — ${conciseErr}` : ''}
              </div>
            );
          }
          return (
            <div
              className="truncate rounded-md px-2.5 py-1.5 text-[11px]"
              style={{
                backgroundColor: 'var(--status-danger-soft)',
                color: 'var(--status-danger)',
              }}
              title={`Node unreachable${conciseErr ? `: ${conciseErr}` : ''}${seenSuffix}`}
            >
              Offline{seenSuffix}
              {conciseErr ? ` — ${conciseErr}` : ''}
            </div>
          );
        })()}
        {stale && (
          <div
            className="truncate rounded-md px-2.5 py-1.5 text-[11px]"
            style={{
              backgroundColor: 'var(--status-warning-soft)',
              color: 'var(--status-warning)',
            }}
            title={
              observedAt !== null
                ? `Collector telemetry is stale. Last sample received ${fmtRelativeTime(observedAt)}.`
                : 'Collector telemetry is stale.'
            }
          >
            Stale telemetry
            {observedAt !== null ? ` — last seen ${fmtRelativeTime(observedAt)}` : ''}
          </div>
        )}
        {!initializing && !offline && !stale && (node.status === 'degraded' || luceboxAuthDegraded) && (
          <div
            className="truncate rounded-md px-2 py-1 text-[10.5px]"
            style={{
              backgroundColor: 'var(--status-warning-soft)',
              color: 'var(--status-warning)',
            }}
            title={
              luceboxAuthDegraded && luceboxAuthCode !== null
                ? isLucebox
                  ? `Inference API returned ${luceboxAuthCode} ${luceboxAuthCode === 403 ? 'Forbidden' : 'Unauthorized'} — configure a valid API key for this LuceBox node.`
                  : `Inference endpoint returned ${luceboxAuthCode} ${luceboxAuthCode === 403 ? 'Forbidden' : 'Unauthorized'} — configure a valid API key for this HTTP endpoint node.`
                : (isLucebox || isHttpEndpoint) && node.error
                  ? node.error
                  : undefined
            }
          >
            {luceboxAuthDegraded && luceboxAuthCode !== null
              ? `API key ${luceboxAuthCode === 403 ? 'forbidden' : 'required or invalid'} — :${luceboxAuthEngine?.port ?? primaryLuceboxEngine?.port ?? (isHttpEndpoint ? 8080 : 8081)} returned ${luceboxAuthCode}`
              : isLucebox || isHttpEndpoint
                ? fmtConciseError(node.error, 72) ||
                  (luceboxHttpStatus !== null
                    ? `Inference API returned HTTP ${luceboxHttpStatus}`
                    : 'Inference API degraded')
                : 'Telemetry degraded — fallback counters active'}
          </div>
        )}

        {/* Telemetry Body (dimmed & desaturated when offline or stale) */}
        <div
          className={`${kiosk ? 'space-y-3' : 'space-y-1.5'} transition-opacity ${
            offline
              ? 'opacity-55 saturate-50'
              : stale
                ? 'opacity-70 saturate-50'
                : ''
          }`}
        >

        {/* Hero GPU Load Block (or HTTP Appliance Summary for LuceBox without GPU telemetry) */}
        {isHttpAppliance ? (
          <div
            className={`rounded-lg ${kiosk ? 'px-3 py-2.5' : 'px-2 py-1.5'}`}
            style={{
              backgroundColor: 'var(--bg-inset)',
              border: `1px solid ${
                luceboxAuthDegraded || node.status === 'degraded'
                  ? 'color-mix(in srgb, var(--status-warning) 35%, var(--border-subtle))'
                  : isFreshOnline
                    ? 'var(--accent-border)'
                    : 'var(--border-subtle)'
              }`,
            }}
          >
            <div className="flex items-center justify-between gap-1.5">
              <div className="flex min-w-0 items-center gap-1.5">
                <Globe
                  className="h-3.5 w-3.5 shrink-0"
                  style={{
                    color: luceboxAuthDegraded || node.status === 'degraded'
                      ? 'var(--status-warning)'
                      : isFreshOnline
                        ? 'var(--accent)'
                        : 'var(--text-muted)',
                  }}
                />
                <span
                  className="truncate text-[10px] font-semibold uppercase tracking-wider"
                  style={{ color: 'var(--text-secondary)' }}
                >
                  {isHttpEndpoint ? 'HTTP Endpoint' : 'HTTP Appliance'}
                </span>
              </div>
              <div className="flex shrink-0 items-center gap-1">
                {primaryLuceboxEngine?.contextLength ? (
                  <Pill>{fmtContextLen(primaryLuceboxEngine.contextLength)}</Pill>
                ) : null}
                <span
                  className="mono-num inline-flex items-center rounded px-1.5 py-[2px] text-[8.5px] font-semibold uppercase leading-none"
                  style={{
                    backgroundColor: luceboxAuthDegraded || node.status === 'degraded'
                      ? 'var(--status-warning-soft)'
                      : isFreshOnline
                        ? 'var(--status-success-soft)'
                        : 'var(--bg-elevated)',
                    color: luceboxAuthDegraded || node.status === 'degraded'
                      ? 'var(--status-warning)'
                      : isFreshOnline
                        ? 'var(--status-success)'
                        : 'var(--text-muted)',
                  }}
                >
                  {luceboxAuthDegraded && luceboxAuthCode !== null
                    ? `AUTH ${luceboxAuthCode}`
                    : isFreshOnline
                      ? 'API OK'
                      : luceboxHttpStatus !== null && luceboxHttpStatus >= 400
                        ? `HTTP ${luceboxHttpStatus}`
                        : node.status.toUpperCase()}
                </span>
              </div>
            </div>

            <div className="mt-1.5 flex items-baseline justify-between gap-1.5">
              <span
                className={`truncate font-semibold tracking-tight ${kiosk ? 'text-sm' : 'text-[11.5px]'}`}
                style={{
                  color: primaryLuceboxEngine?.model
                    ? 'var(--text-primary)'
                    : 'var(--text-muted)',
                }}
                title={primaryLuceboxEngine?.model ?? undefined}
              >
                {primaryLuceboxEngine?.model
                  ? fmtShortModelName(primaryLuceboxEngine.model)
                  : luceboxAuthDegraded
                    ? 'Configure API key to query model'
                    : node.status === 'degraded'
                      ? 'Inference API unavailable'
                      : 'No model reported'}
              </span>
              {webUiHref && (
                <a
                  href={webUiHref}
                  target="_blank"
                  rel="noopener noreferrer"
                  onClick={(e) => e.stopPropagation()}
                  className="mono-num inline-flex shrink-0 items-center gap-0.5 rounded px-1.5 py-0.5 text-[9px] font-medium transition-colors hover:underline"
                  style={{
                    backgroundColor: 'var(--accent-soft)',
                    color: 'var(--accent)',
                    border: '1px solid var(--accent-border)',
                  }}
                  title={
                    isLucebox
                      ? `Open LuceBox Management UI (${webUiHref})`
                      : `Open Web UI (${webUiHref})`
                  }
                >
                  <span>Manage{webUiPortLabel ? ` ${webUiPortLabel}` : ''}</span>
                  <ExternalLink className="h-2.5 w-2.5" />
                </a>
              )}
            </div>

            {hasLuceboxThermalOrResidency ? (
              <div
                className="mono-num mt-1.5 space-y-1 border-t pt-1 text-[9.5px]"
                style={{ borderColor: 'var(--border-subtle)' }}
              >
                {(luceboxPhase !== null || luceboxActiveReqs !== null || luceboxQueuedReqs !== null || luceboxEmaDecodeTps !== null || luceboxEmaPrefillTps !== null) && (
                  <div className="flex flex-wrap items-center justify-between gap-x-1.5 gap-y-0.5">
                    <div className="flex min-w-0 items-center gap-1">
                      {luceboxPhase && (
                        <span
                          className="rounded px-1 py-px text-[8.5px] font-semibold uppercase leading-none"
                          style={{
                            backgroundColor:
                              luceboxPhase !== 'idle'
                                ? 'var(--accent-soft)'
                                : 'var(--bg-elevated)',
                            color:
                              luceboxPhase !== 'idle'
                                ? 'var(--accent)'
                                : 'var(--text-muted)',
                          }}
                        >
                          {luceboxPhase}
                        </span>
                      )}
                      {(luceboxActiveReqs !== null || luceboxQueuedReqs !== null) && (
                        <span style={{ color: 'var(--text-secondary)' }}>
                          {luceboxActiveReqs ?? 0} act
                          {luceboxQueuedReqs !== null ? ` · ${luceboxQueuedReqs} q` : ''}
                        </span>
                      )}
                    </div>
                    {(luceboxEmaDecodeTps !== null || luceboxEmaPrefillTps !== null) && (
                      <span
                        className="truncate text-[9px]"
                        style={{ color: 'var(--text-muted)' }}
                        title={[
                          luceboxEmaDecodeTps !== null ? `EMA Decode: ${fmtTps(luceboxEmaDecodeTps)} tok/s` : null,
                          luceboxEmaPrefillTps !== null ? `EMA Prefill: ${fmtTps(luceboxEmaPrefillTps)} tok/s` : null,
                        ].filter(Boolean).join(' · ')}
                      >
                        EMA{' '}
                        {luceboxEmaDecodeTps !== null && (
                          <strong style={{ color: 'var(--accent)' }}>
                            {fmtTps(luceboxEmaDecodeTps)}
                          </strong>
                        )}
                        {luceboxEmaDecodeTps !== null && luceboxEmaPrefillTps !== null ? '/' : ''}
                        {luceboxEmaPrefillTps !== null && (
                          <strong style={{ color: 'var(--status-info)' }}>
                            {fmtTps(luceboxEmaPrefillTps)}
                          </strong>
                        )}
                        {' '}t/s
                      </span>
                    )}
                  </div>
                )}
                {(luceboxVramGiB !== null || luceboxResidentGpus !== null) && (
                  <div
                    className="flex min-w-0 items-center justify-between gap-1.5 text-[9px]"
                    title={luceboxResidentGpus ?? undefined}
                  >
                    {luceboxVramGiB !== null && (
                      <span className="shrink-0 font-semibold" style={{ color: 'var(--mem-gpu)' }}>
                        VRAM {luceboxVramGiB.toFixed(1)} GiB
                      </span>
                    )}
                    {luceboxResidentGpus && (
                      <span className="min-w-0 truncate" style={{ color: 'var(--text-muted)' }}>
                        {luceboxResidentGpus}
                      </span>
                    )}
                  </div>
                )}
              </div>
            ) : (
              <div
                className="mt-1 truncate text-[9.5px]"
                style={{ color: 'var(--text-muted)' }}
              >
                Hardware counters unavailable over HTTP API
              </div>
            )}
          </div>
        ) : (
        <>
        <div
          className={`rounded-lg ${kiosk ? 'px-3 py-2.5' : 'px-2 py-1.5'}`}
          style={{
            backgroundColor: gpuState.stripBg,
            border: `1px solid ${gpuState.borderColor}`,
          }}
        >
          <div className="flex items-center justify-between gap-1.5">
            {/* Left: Big GPU % + Label + Status Pill */}
            <div className={`flex min-w-0 items-center ${kiosk ? 'gap-2.5' : 'gap-1.5'}`}>
              <div
                className={`mono-num shrink-0 font-bold leading-none tracking-tight ${
                  kiosk ? 'text-[30px]' : 'text-[20px]'
                }`}
                style={{ color: gpuState.valueColor }}
              >
                {gpuState.pct !== null ? (
                  <>
                    {Math.round(gpuState.pct)}
                    <span className={`ml-0.5 font-semibold opacity-75 ${kiosk ? 'text-xs' : 'text-[10px]'}`}>
                      %
                    </span>
                  </>
                ) : (
                  DASH
                )}
              </div>

              <div className={`flex min-w-0 flex-col items-start ${kiosk ? 'gap-1' : 'gap-0.5'}`}>
                <span
                  className={`font-semibold uppercase leading-none tracking-wider ${
                    kiosk ? 'text-[9.5px]' : 'text-[8px]'
                  }`}
                  style={{ color: 'var(--text-muted)' }}
                >
                  {kiosk ? 'GPU Load' : 'GPU'}
                </span>
                <span
                  className={`mono-num inline-flex items-center gap-1 rounded font-semibold leading-none tracking-wider ${
                    kiosk ? 'px-1.5 py-0.5 text-[9.5px]' : 'px-1 py-[2px] text-[8.5px]'
                  }`}
                  style={{
                    backgroundColor: gpuState.softBg,
                    color: gpuState.color,
                    border: `1px solid ${gpuState.borderColor}`,
                  }}
                >
                  {gpuState.isActive && (
                    <span
                      className="h-1.5 w-1.5 shrink-0 rounded-full"
                      style={{ backgroundColor: gpuState.color }}
                    />
                  )}
                  {gpuState.label}
                </span>
              </div>
            </div>

            {/* Right: Inline GPU Utilization Sparkline */}
            <div className={`${kiosk ? 'w-28' : 'w-[68px]'} shrink-0`} title="Recent GPU utilization">
              <Sparkline
                values={gpuUtilHistory}
                width={kiosk ? 112 : 68}
                height={kiosk ? 32 : 20}
                color={gpuState.sparkColor}
                strokeWidth={gpuState.isActive ? 1.8 : 1.3}
                showArea={gpuState.isActive}
                showDot={gpuState.isActive}
                min={0}
                max={100}
                className="w-full"
              />
            </div>
          </div>

          {/* Full-width High-Contrast GPU Load Bar */}
          <div
            className={`w-full overflow-hidden rounded-full ${kiosk ? 'mt-2 h-2.5' : 'mt-1.5 h-2'}`}
            style={{ backgroundColor: 'var(--bg-track)' }}
            role="meter"
            aria-label="GPU utilization"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={gpuState.pct !== null ? Math.round(gpuState.pct) : undefined}
          >
            {gpuState.pct !== null && gpuState.pct > 0 && (
              <div
                className="h-full rounded-full transition-all duration-300"
                style={{
                  width: `${gpuState.pct}%`,
                  minWidth: '3px',
                  backgroundColor: gpuState.barColor,
                  boxShadow: gpuState.isBusy
                    ? `0 0 10px color-mix(in srgb, ${gpuState.barColor} 45%, transparent)`
                    : undefined,
                }}
              />
            )}
          </div>

          {/* Per-GPU Breakdown for Dual/Multi-GPU Nodes (e.g. LuceBox R9700 + Radeon 8060S) */}
          {node.gpu?.devices && node.gpu.devices.length > 1 && (
            <div
              className={`mono-num border-t ${kiosk ? 'mt-2 space-y-1 pt-2 text-[10px]' : 'mt-1.5 space-y-0.5 pt-1 text-[9px]'}`}
              style={{ borderColor: 'var(--border-subtle)' }}
            >
              {node.gpu.devices.map((dev) => {
                const memPair = fmtCompactGiBPair(dev.vramUsedBytes, dev.vramTotalBytes);
                const devActive = isNum(dev.utilPct) && dev.utilPct >= 5;
                return (
                  <div
                    key={`${dev.index}-${dev.uuid ?? dev.name ?? 'gpu'}`}
                    className="flex min-w-0 items-center justify-between gap-1.5"
                    title={[
                      dev.name ?? `GPU ${dev.index}`,
                      isNum(dev.utilPct) ? `${Math.round(dev.utilPct)}% util` : null,
                      memPair ? `${dev.unifiedMemory ? 'Unified GTT' : 'VRAM'} ${memPair}` : null,
                      isNum(dev.tempC) ? `${Math.round(dev.tempC)}°C` : null,
                      isNum(dev.powerW) ? `${Math.round(dev.powerW)}W` : null,
                    ]
                      .filter(Boolean)
                      .join(' · ')}
                  >
                    <span
                      className="min-w-0 truncate font-medium"
                      style={{ color: 'var(--text-secondary)' }}
                    >
                      {shortGpuDeviceName(dev.name, dev.index)}
                    </span>
                    <div className="flex shrink-0 items-center gap-1.5 whitespace-nowrap">
                      <span
                        className="font-semibold"
                        style={{ color: devActive ? 'var(--accent)' : 'var(--text-primary)' }}
                      >
                        {isNum(dev.utilPct) ? `${Math.round(dev.utilPct)}%` : DASH}
                      </span>
                      {memPair && (
                        <span style={{ color: 'var(--mem-gpu)' }}>{memPair}</span>
                      )}
                      {isNum(dev.tempC) && (
                        <span style={{ color: 'var(--text-muted)' }}>
                          {Math.round(dev.tempC)}°
                        </span>
                      )}
                      {isNum(dev.powerW) && (
                        <span style={{ color: 'var(--status-info)' }}>
                          {Math.round(dev.powerW)}W
                        </span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Secondary Hardware Telemetry Micro-Bars (Temp, Power, Clock/BW, Fan/CPU, + ANE on Apple Silicon) */}
        {isApple ? (
          <div
            className={
              showDramBw || avgFanRpm !== null
                ? kiosk
                  ? 'grid grid-cols-5 gap-1.5'
                  : 'grid grid-cols-5 gap-1 py-0.5'
                : kiosk
                  ? 'grid grid-cols-4 gap-2'
                  : 'grid grid-cols-4 gap-1.5 py-0.5'
            }
          >
            <TelemetryCell
              label="Temp"
              value={fmtTemp(appleTempC)}
              barValue={appleTempC}
              max={100}
              color="var(--status-success)"
              warnAt={78}
              dangerAt={86}
              compact={!kiosk}
              title={appleTempTooltip}
            />
            <TelemetryCell
              label="Power"
              value={fmtWatts(powerValue, 0)}
              barValue={powerValue}
              max={node.gpu?.powerLimitW ?? 160}
              color="var(--status-info)"
              compact={!kiosk}
              title={applePowerTooltip}
            />
            {showDramBw ? (
              <TelemetryCell
                label={kiosk ? 'DRAM BW' : 'DRAM'}
                value={`${Math.round(node.gpu!.dramBandwidthGBs!)}`}
                subUnit={kiosk ? 'GB/s' : 'G/s'}
                barValue={node.gpu?.dramBandwidthGBs}
                max={800}
                color="var(--status-violet)"
                compact={!kiosk}
                title={
                  isNum(node.gpu?.dramReadGBs) && isNum(node.gpu?.dramWriteGBs)
                    ? `DRAM BW ${Math.round(node.gpu!.dramBandwidthGBs!)} GB/s · Read ${node.gpu!.dramReadGBs!.toFixed(0)} / Write ${node.gpu!.dramWriteGBs!.toFixed(0)} GB/s`
                    : `DRAM Bandwidth: ${Math.round(node.gpu!.dramBandwidthGBs!)} GB/s`
                }
              />
            ) : avgFanRpm !== null ? (
              <TelemetryCell
                label="Fan"
                value={`${avgFanRpm}`}
                subUnit="rpm"
                barValue={avgFanRpm}
                max={6000}
                color="var(--text-secondary)"
                compact={!kiosk}
              />
            ) : null}
            <TelemetryCell
              label="CPU"
              value={fmtPct(node.cpu?.utilPct)}
              barValue={node.cpu?.utilPct}
              max={100}
              color="var(--mem-cpu)"
              compact={!kiosk}
              title={appleCpuTooltip}
            />
            <AneTelemetryCell
              powerW={anePowerW}
              maxPowerW={node.ane?.maxPowerW ?? 15}
              utilPct={aneUtilPct}
              activeEngine={aneActiveEngine}
              capableEngine={aneCapableEngine}
              source={node.ane?.source}
              compact={!kiosk}
            />
          </div>
        ) : (
          <div
            className={
              avgFanRpm !== null && isNum(node.cpu?.utilPct)
                ? kiosk
                  ? 'grid grid-cols-5 gap-1.5'
                  : 'grid grid-cols-5 gap-1 py-0.5'
                : kiosk
                  ? 'grid grid-cols-4 gap-2'
                  : 'grid grid-cols-4 gap-1.5 py-0.5'
            }
          >
            <TelemetryCell
              label="Temp"
              value={fmtTemp(node.gpu?.tempC)}
              barValue={node.gpu?.tempC}
              max={100}
              color="var(--status-success)"
              warnAt={78}
              dangerAt={86}
              compact={!kiosk}
            />
            <TelemetryCell
              label="Power"
              value={fmtWatts(powerValue, 0)}
              barValue={powerValue}
              max={node.gpu?.powerLimitW ?? 100}
              color="var(--status-info)"
              compact={!kiosk}
            />
            <TelemetryCell
              label={avgFanRpm !== null && isNum(node.cpu?.utilPct) && !kiosk ? 'Clk' : 'SM Clk'}
              value={
                isNum(node.gpu?.smClockMhz)
                  ? `${Math.round(node.gpu!.smClockMhz!)}`
                  : DASH
              }
              subUnit={isNum(node.gpu?.smClockMhz) ? 'MHz' : undefined}
              barValue={node.gpu?.smClockMhz}
              max={node.gpu?.maxSmClockMhz ?? 3003}
              color="var(--status-violet)"
              compact={!kiosk}
              title={
                isNum(node.gpu?.smClockMhz)
                  ? `${fmtClock(node.gpu?.smClockMhz)} / ${fmtClock(node.gpu?.maxSmClockMhz)}`
                  : undefined
              }
            />
            {avgFanRpm !== null && isNum(node.cpu?.utilPct) ? (
              <>
                <TelemetryCell
                  label="CPU"
                  value={fmtPct(node.cpu?.utilPct)}
                  barValue={node.cpu?.utilPct}
                  max={100}
                  color="var(--mem-cpu)"
                  compact={!kiosk}
                />
                <TelemetryCell
                  label="Fan"
                  value={`${avgFanRpm}`}
                  subUnit="rpm"
                  barValue={avgFanRpm}
                  max={6000}
                  color="var(--text-secondary)"
                  compact={!kiosk}
                />
              </>
            ) : avgFanRpm !== null ? (
              <TelemetryCell
                label="Fan"
                value={`${avgFanRpm}`}
                subUnit="rpm"
                barValue={avgFanRpm}
                max={6000}
                color="var(--text-secondary)"
                compact={!kiosk}
              />
            ) : (
              <TelemetryCell
                label="CPU"
                value={fmtPct(node.cpu?.utilPct)}
                barValue={node.cpu?.utilPct}
                max={100}
                color="var(--mem-cpu)"
                compact={!kiosk}
              />
            )}
          </div>
        )}

        {/* Discrete VRAM + Segmented Unified/System Memory Bar */}
        {discreteVram ? (
          <div className={kiosk ? 'space-y-2' : 'space-y-1'}>
            <DiscreteVramBar vram={discreteVram} compact />
            <SegmentedMemoryBar memory={node.memory} compact />
          </div>
        ) : (
          <SegmentedMemoryBar memory={node.memory} compact />
        )}
        </>
        )}

        {/* Live Engines Block */}
        <div className={kiosk ? 'space-y-2' : 'space-y-1'}>
          {isFollowerNode ? (
            (() => {
              const followerContent = (
                <>
                  <div className="flex items-center justify-between gap-2">
                    <div
                      className={`flex min-w-0 items-center gap-1.5 font-semibold ${
                        kiosk ? 'text-[11px]' : 'text-[10.5px]'
                      }`}
                      style={{ color: 'var(--status-info)' }}
                    >
                      <Link2 className="h-3 w-3 shrink-0" />
                      <span className="truncate">
                        {node.peerNodeId
                          ? `TP=${node.tpSize ?? 2} Follower of ${node.peerNodeId}`
                          : `TP=${node.tpSize ?? 2} Follower (head unresolved)`}
                      </span>
                    </div>
                    {node.peerNodeId && (
                      <ArrowUpRight
                        className="h-3 w-3 shrink-0 transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5"
                        style={{ color: 'var(--status-info)' }}
                      />
                    )}
                  </div>
                  <div
                    className={`${kiosk ? 'mt-1.5' : 'mt-1'} flex items-baseline justify-between gap-2`}
                  >
                    <span
                      className={`truncate font-medium ${kiosk ? 'text-xs' : 'text-[11px]'}`}
                      style={{ color: 'var(--text-primary)' }}
                    >
                      {fmtShortModelName(followerEngine?.model ?? node.clusterGroup)}
                    </span>
                    <span
                      className={`mono-num shrink-0 ${kiosk ? 'text-[11px]' : 'text-[10px]'}`}
                      style={{ color: 'var(--mem-gpu)' }}
                    >
                      {isNum(followerEngine?.deviceMemBytes)
                        ? `${fmtGiB(followerEngine!.deviceMemBytes)} GPU`
                        : isNum(node.memory?.gpuUsedBytes)
                          ? `${fmtGiB(node.memory!.gpuUsedBytes)} GPU`
                          : 'Paired'}
                    </span>
                  </div>
                </>
              );

              return node.peerNodeId ? (
                <Link
                  to={`/node/${encodeURIComponent(node.peerNodeId)}`}
                  className={`group block transition-colors ${
                    kiosk ? 'rounded-lg p-2.5' : 'rounded-md px-2 py-1.5'
                  }`}
                  style={{
                    backgroundColor: 'var(--bg-inset)',
                    border: '1px solid rgba(56, 189, 248, 0.24)',
                  }}
                >
                  {followerContent}
                </Link>
              ) : (
                <div
                  className={`block ${kiosk ? 'rounded-lg p-2.5' : 'rounded-md px-2 py-1.5'}`}
                  style={{
                    backgroundColor: 'var(--bg-inset)',
                    border: '1px solid rgba(56, 189, 248, 0.24)',
                  }}
                >
                  {followerContent}
                </div>
              );
            })()
          ) : mainEngines.length > 0 ? (
            (() => {
              const activeGenId =
                mainEngines
                  .filter(
                    (e) =>
                      e.backend !== 'litellm' &&
                      e.backend !== 'comfyui' &&
                      isNum(e.decodeTps) &&
                      e.decodeTps > 0.1,
                  )
                  .sort((a, b) => (b.decodeTps ?? 0) - (a.decodeTps ?? 0))[0]?.id ?? null;
              return mainEngines.map((eng) => (
                <EngineCompactBlock
                  key={eng.id}
                  engine={eng}
                  compact={!kiosk}
                  decodeSpark={
                    kiosk &&
                    eng.backend !== 'litellm' &&
                    eng.backend !== 'comfyui' &&
                    isNum(eng.decodeTps) &&
                    (activeGenId === null || activeGenId === eng.id)
                      ? decodeHistory
                      : undefined
                  }
                />
              ));
            })()
          ) : (
            <div
              className={`flex items-center justify-between text-[11px] ${
                kiosk ? 'rounded-lg px-2.5 py-2' : 'rounded-md px-2 py-1.5'
              }`}
              style={{
                backgroundColor: 'var(--bg-inset)',
                border: '1px dashed var(--border-subtle)',
                color: 'var(--text-muted)',
              }}
            >
              <span>No active inference engine</span>
              <span className="mono-num text-[10px]">IDLE</span>
            </div>
          )}

          {/* Sidecar Rows (e.g., dsv41-vision) */}
          {sidecars.length > 0 && (
            <div className={kiosk ? 'space-y-1.5' : 'space-y-1'}>
              {sidecars.map((sc) => (
                <div
                  key={sc.id}
                  className={`flex min-w-0 items-center justify-between gap-1.5 rounded-md ${
                    kiosk ? 'flex-wrap px-2 py-1' : 'px-2 py-0.5'
                  }`}
                  style={{
                    backgroundColor: 'var(--status-violet-soft)',
                    border: '1px solid rgba(167, 139, 250, 0.22)',
                  }}
                >
                  <span
                    className="mono-num truncate text-[10px] font-medium"
                    style={{ color: 'var(--status-violet)' }}
                    title={sc.containerName || sc.model || sc.id}
                  >
                    sidecar · {sc.containerName || sc.model || sc.id}
                  </span>
                  {sc.endpoint ? (
                    <EndpointBadge
                      endpoint={sc.endpoint}
                      bindAddress={sc.bindAddress}
                      compact
                      dense={!kiosk}
                      stripProtocol={!kiosk}
                    />
                  ) : sc.port ? (
                    <span
                      className="mono-num shrink-0 text-[10px]"
                      style={{ color: 'var(--status-violet)' }}
                    >
                      :{sc.port}
                    </span>
                  ) : null}
                </div>
              ))}
            </div>
          )}
        </div>
        </div>
      </div>

      {/* Footer Strip: RoCE + Storage + Active Alerts */}
      <div
        className={`${
          kiosk ? 'mt-3 space-y-2 border-t pt-2.5' : 'mt-2 space-y-1 border-t pt-1.5'
        } ${offline ? 'opacity-65' : stale ? 'opacity-80' : ''}`}
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        <div
          className={`flex items-center justify-between gap-2 ${
            kiosk ? 'text-[10.5px]' : 'text-[10px]'
          }`}
        >
          {isHttpAppliance ? (
            <>
              <div className="flex min-w-0 items-center gap-1">
                <Globe className="h-3 w-3 shrink-0" style={{ color: 'var(--accent)' }} />
                {webUiHref ? (
                  <a
                    href={webUiHref}
                    target="_blank"
                    rel="noopener noreferrer"
                    onClick={(e) => e.stopPropagation()}
                    className="mono-num inline-flex items-center gap-1 truncate font-medium hover:underline"
                    style={{ color: 'var(--text-secondary)' }}
                    title={
                      isLucebox
                        ? `Open LuceBox Manage UI (${webUiHref})`
                        : `Open Web UI (${webUiHref})`
                    }
                  >
                    <span>Manage {webUiPortLabel || 'UI'}</span>
                    <ExternalLink className="h-2.5 w-2.5 shrink-0" />
                  </a>
                ) : (
                  <span className="mono-num truncate" style={{ color: 'var(--text-muted)' }}>
                    HTTP API
                  </span>
                )}
              </div>
              <div className="mono-num shrink-0" style={{ color: 'var(--text-muted)' }}>
                {primaryLuceboxEngine?.port
                  ? `API :${primaryLuceboxEngine.port}${mainEngines.length > 1 ? ` (+${mainEngines.length - 1})` : ''}`
                  : 'HTTP-only'}
              </div>
            </>
          ) : (
          <>
          {/* RoCEv2, LuceBox Manage UI, or Primary Network */}
          <div className="flex min-w-0 items-center gap-1.5">
            {isLucebox && webUiHref ? (
              <a
                href={webUiHref}
                target="_blank"
                rel="noopener noreferrer"
                onClick={(e) => e.stopPropagation()}
                className="mono-num inline-flex shrink-0 items-center gap-0.5 rounded px-1.5 py-0.5 text-[9px] font-medium transition-colors hover:underline"
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  color: 'var(--accent)',
                  border: '1px solid var(--accent-border)',
                }}
                title={`Open LuceBox Management UI (${webUiHref})`}
              >
                <span>Manage{webUiPortLabel ? ` ${webUiPortLabel}` : ''}</span>
                <ExternalLink className="h-2.5 w-2.5 shrink-0" />
              </a>
            ) : (
              <>
                <Network
                  className="h-3 w-3 shrink-0"
                  style={{
                    color:
                      node.rdma.length > 0 && upRdma.length === node.rdma.length && !telemetryStale
                        ? 'var(--status-info)'
                        : node.rdma.length > 0 && upRdma.length === 0
                          ? 'var(--status-danger)'
                          : 'var(--text-muted)',
                  }}
                />
                {node.rdma.length > 0 ? (
                  upRdma.length === 0 ? (
                    <span className="mono-num truncate" style={{ color: 'var(--text-muted)' }}>
                      <strong style={{ color: 'var(--status-danger)' }}>
                        0/{node.rdma.length}
                      </strong>{' '}
                      DOWN
                    </span>
                  ) : (
                    <span className="mono-num truncate" style={{ color: 'var(--text-secondary)' }}>
                      <strong style={{ color: 'var(--text-primary)' }}>
                        {upRdma.length < node.rdma.length
                          ? `${upRdma.length}/${node.rdma.length}`
                          : `${upRdma.length}×${maxRdmaRate || (rdmaLinkLabel === 'TB5' ? 80 : 200)}G`}
                        {rdmaLinkLabel === 'TB5' ? ' TB5' : ''}
                      </strong>{' '}
                      {roceThroughputBps > 10_000 ? fmtRateBytes(roceThroughputBps) : 'UP'}
                    </span>
                  )
                ) : (
                  <span className="mono-num truncate" style={{ color: 'var(--text-muted)' }}>
                    {node.network.find((n) => n.state === 'up' && n.kind !== 'loopback')?.name ??
                      'No RDMA'}
                  </span>
                )}
              </>
            )}
          </div>

          {/* Primary NVMe Storage */}
          <div className="flex shrink-0 items-center justify-end gap-1">
            <HardDrive className="h-3 w-3 shrink-0" style={{ color: 'var(--text-muted)' }} />
            {primaryVol ? (
              <div className="flex items-center gap-1 whitespace-nowrap">
                <span className="mono-num" style={{ color: 'var(--text-secondary)' }}>
                  {fmtStorage(primaryVol.usedBytes)}/{fmtStorage(primaryVol.totalBytes)}
                </span>
                <span
                  className="mono-num text-[9.5px]"
                  style={{
                    color:
                      primaryVol.usedPct > 90
                        ? 'var(--status-danger)'
                        : primaryVol.usedPct > 80
                          ? 'var(--status-warning)'
                          : 'var(--text-muted)',
                  }}
                >
                  {Math.round(primaryVol.usedPct)}%
                </span>
              </div>
            ) : (
              <span className="mono-num" style={{ color: 'var(--text-muted)' }}>
                —
              </span>
            )}
          </div>
          </>
          )}
        </div>

        {/* Active Health Alert Chips */}
        {node.alerts.length > 0 && (
          <div className="flex flex-wrap gap-1">
            {node.alerts.slice(0, 3).map((alert) => (
              <AlertChip
                key={alert.id}
                severity={alert.severity}
                label={alert.title}
                title={alert.detail}
              />
            ))}
            {node.alerts.length > 3 && (
              <Pill tone="warning">+{node.alerts.length - 3} more</Pill>
            )}
          </div>
        )}
      </div>
    </article>
  );
}

function TelemetryCell({
  label,
  value,
  subUnit,
  barValue,
  max,
  color,
  warnAt,
  dangerAt,
  title,
  compact = false,
}: {
  label: string;
  value: string;
  subUnit?: string;
  barValue: number | null | undefined;
  max: number;
  color: string;
  warnAt?: number;
  dangerAt?: number;
  title?: string;
  compact?: boolean;
}) {
  return (
    <div title={title} className={`min-w-0 ${compact ? 'space-y-0.5' : 'space-y-1'}`}>
      <div className="flex items-baseline justify-between gap-0.5">
        <span
          className={`truncate uppercase leading-none tracking-wider ${
            compact ? 'text-[8px]' : 'text-[9.5px]'
          }`}
          style={{ color: 'var(--text-muted)' }}
        >
          {label}
        </span>
      </div>
      <div
        className={`mono-num truncate font-semibold leading-tight ${
          compact ? 'text-[10.5px]' : 'text-[11.5px] leading-none'
        }`}
        style={{ color: 'var(--text-primary)' }}
      >
        {value}
        {subUnit && (
          <span
            className={`ml-0.5 font-normal ${compact ? 'text-[8px]' : 'text-[9px]'}`}
            style={{ color: 'var(--text-muted)' }}
          >
            {subUnit}
          </span>
        )}
      </div>
      <MicroBar
        value={barValue}
        max={max}
        color={color}
        warnAt={warnAt}
        dangerAt={dangerAt}
        height={3}
      />
    </div>
  );
}

function shortAneEngineName(engine: string): string {
  const lower = engine.toLowerCase();
  if (lower.includes('anemll') || lower.includes('forge')) return 'Forge';
  if (lower.includes('omlx')) return 'oMLX';
  return engine.slice(0, 7);
}

function AneTelemetryCell({
  powerW,
  maxPowerW,
  utilPct,
  activeEngine,
  capableEngine,
  source,
  compact = false,
}: {
  powerW: number | null;
  maxPowerW: number;
  utilPct: number | null;
  activeEngine: string | null;
  capableEngine?: string | null;
  source?: string | null;
  compact?: boolean;
}) {
  const hasPower = isNum(powerW);
  const hasUtil = isNum(utilPct);
  const isDrawing = (hasPower && powerW >= 0.15) || (hasUtil && utilPct >= 1);
  const hasEngine = Boolean(activeEngine);

  let valueText = DASH;
  let valueColor = 'var(--text-muted)';
  let barVal: number | null = null;
  let barMax = 100;

  if (hasUtil && (utilPct >= 1 || !hasPower)) {
    valueText = `${Math.round(utilPct)}%`;
    valueColor = utilPct >= 1 ? 'var(--status-cyan)' : 'var(--text-secondary)';
    barVal = utilPct;
    barMax = 100;
  } else if (hasPower) {
    valueText = powerW >= 10 ? `${powerW.toFixed(0)}W` : `${powerW.toFixed(1)}W`;
    valueColor = isDrawing ? 'var(--status-cyan)' : 'var(--text-secondary)';
    barVal = powerW;
    barMax = maxPowerW > 0 ? maxPowerW : 15;
  } else if (hasEngine && activeEngine) {
    valueText = shortAneEngineName(activeEngine);
    valueColor = 'var(--status-cyan)';
    barVal = null;
  }

  const tooltipParts: string[] = [];
  if (hasPower) tooltipParts.push(`ANE Power: ${fmtWatts(powerW, 2)}`);
  if (hasUtil) tooltipParts.push(`ANE Util: ${Math.round(utilPct)}%`);
  if (activeEngine) {
    tooltipParts.push(`Active engine: ${activeEngine}`);
  } else if (capableEngine) {
    tooltipParts.push(`Installed (idle): ${capableEngine}`);
  }
  if (!hasPower && !hasUtil) {
    tooltipParts.push(
      source === 'engine'
        ? 'Live ANE watts/util require mactop on host'
        : 'ANE telemetry unavailable (install mactop on host)',
    );
  }

  return (
    <div
      title={tooltipParts.join(' · ')}
      className={`min-w-0 ${compact ? 'space-y-0.5' : 'space-y-1'}`}
    >
      <div className="flex items-center justify-between gap-0.5">
        <span
          className={`inline-flex items-center gap-1 truncate uppercase leading-none tracking-wider ${
            compact ? 'text-[8px]' : 'text-[9.5px]'
          }`}
          style={{ color: isDrawing || hasEngine ? 'var(--status-cyan)' : 'var(--text-muted)' }}
        >
          <span>ANE</span>
          {(isDrawing || hasEngine) && (
            <span
              className="h-1 w-1 shrink-0 rounded-full"
              style={{ backgroundColor: 'var(--status-cyan)' }}
            />
          )}
        </span>
      </div>
      <div
        className={`mono-num truncate font-semibold leading-tight ${
          compact ? 'text-[10.5px]' : 'text-[11.5px] leading-none'
        }`}
        style={{ color: valueColor }}
      >
        {valueText}
      </div>
      {barVal !== null ? (
        <MicroBar
          value={barVal}
          max={barMax}
          color="var(--status-cyan)"
          height={3}
        />
      ) : hasEngine ? (
        <div
          className="h-[3px] w-full overflow-hidden rounded-full"
          style={{
            backgroundColor: 'var(--status-cyan-soft)',
            border: '0.5px solid color-mix(in srgb, var(--status-cyan) 35%, transparent)',
          }}
        />
      ) : (
        <MicroBar value={null} max={100} color="var(--status-cyan)" height={3} />
      )}
    </div>
  );
}

function EngineCompactBlock({
  engine,
  decodeSpark,
  compact = false,
}: {
  engine: EngineSnapshot;
  decodeSpark?: Array<number | null>;
  compact?: boolean;
}) {
  const ctxStr = fmtContextLen(engine.contextLength);
  const runningRaw = isNum(engine.slots.running)
    ? engine.slots.running
    : isNum(engine.activeRequests)
      ? engine.activeRequests
      : null;
  const waitingRaw = isNum(engine.slots.waiting) ? engine.slots.waiting : null;
  const running = runningRaw ?? 0;
  const waiting = waitingRaw ?? 0;
  const hasExplicitCurrentlyActive = Array.isArray(engine.currentlyActiveModels);
  const activeModels = (
    hasExplicitCurrentlyActive
      ? engine.currentlyActiveModels!
      : (engine.activeModels ?? [])
  ).filter(Boolean);
  const hasExplicitResident = Array.isArray(engine.residentModels);
  const residentModels = (
    hasExplicitResident ? engine.residentModels! : engine.models
  ).filter(Boolean);
  const hasActiveModels = activeModels.length > 0;
  const isUnloaded =
    hasExplicitResident && residentModels.length === 0 && !hasActiveModels;
  const primaryModel = hasActiveModels
    ? activeModels[0]
    : isUnloaded
      ? null
      : (residentModels[0] ?? engine.model);
  const extraActiveCount = activeModels.length > 1 ? activeModels.length - 1 : 0;
  const idleLoadedCount =
    !hasActiveModels && residentModels.length > 1 ? residentModels.length : 0;
  const isBusy =
    hasActiveModels ||
    running > 0 ||
    (engine.decodeTps ?? 0) > 0.1 ||
    (engine.prefillTps ?? 0) > 1;

  const capList = [
    engine.version ? (engine.version.startsWith('v') ? engine.version : `v${engine.version}`) : null,
    ctxStr,
    engine.vision ? 'Vision' : null,
    engine.drafter ? 'Drafter' : null,
  ].filter(Boolean);

  const modelTooltip = [
    hasActiveModels
      ? residentModels.length > activeModels.length
        ? `Active: ${activeModels.join(', ')}\nResident in memory: ${residentModels.join(', ')}`
        : `Active: ${activeModels.join(', ')}`
      : isUnloaded
        ? 'No model loaded in memory'
        : residentModels.length > 1
          ? `${primaryModel ?? ''}\nLoaded in memory (${residentModels.length}): ${residentModels.join(', ')}`
          : (primaryModel ?? ''),
    capList.length > 0 ? capList.join(' · ') : '',
  ]
    .filter(Boolean)
    .join('\n') || undefined;

  if (compact) {
    const isProxyOrMedia = engine.backend === 'litellm' || engine.backend === 'comfyui';
    const isLuceboxEngine = engine.backend === 'lucebox';
    const authCode = getLuceboxAuthCode(engine);
    const isAuthDegraded = engine.status === 'degraded' && authCode !== null;
    const emaDecodeTps = getExtraNum(engine, 'emaDecodeTps');
    const emaPrefillTps = getExtraNum(engine, 'emaPrefillTps');
    const vramUsedGiB = isNum(engine.vramUsedGiB) ? engine.vramUsedGiB : null;
    const hasDecode = isNum(engine.decodeTps);
    const hasPrefillActive = isNum(engine.prefillTps) && engine.prefillTps > 0.1;
    const hasKv = isNum(engine.kvCachePct);
    const hasMtp = isNum(engine.mtpAcceptPct);
    const hasCache = isNum(engine.prefixCacheHitPct);
    const showCacheInline = hasCache && !(hasKv && hasMtp);

    const statsTooltip = [
      hasDecode ? `Decode: ${fmtTps(engine.decodeTps)} tok/s` : null,
      emaDecodeTps !== null ? `EMA Decode: ${fmtTps(emaDecodeTps)} tok/s` : null,
      isNum(engine.prefillTps) ? `Prefill: ${fmtTps(engine.prefillTps)} tok/s` : null,
      emaPrefillTps !== null ? `EMA Prefill: ${fmtTps(emaPrefillTps)} tok/s` : null,
      runningRaw !== null
        ? `Slots: ${runningRaw}${isNum(engine.slots.total) ? `/${engine.slots.total}` : ''} running${waiting > 0 ? `, ${waiting} queued` : ''}`
        : null,
      hasKv ? `KV Cache: ${engine.kvCachePct!.toFixed(1)}%` : null,
      hasMtp ? `MTP Accept: ${engine.mtpAcceptPct!.toFixed(0)}%` : null,
      hasCache ? `Prefix Cache Hit: ${engine.prefixCacheHitPct!.toFixed(0)}%` : null,
      vramUsedGiB !== null ? `Resident VRAM: ${vramUsedGiB.toFixed(1)} GiB` : null,
    ]
      .filter(Boolean)
      .join(' · ') || undefined;

    return (
      <div
        className="space-y-1 rounded-md px-1.5 py-1"
        style={{
          backgroundColor: 'var(--bg-inset)',
          border: `1px solid ${isBusy ? 'var(--accent-border)' : 'var(--border-subtle)'}`,
        }}
      >
        {/* Row 1: [Badge] [Active Model] [Live Decode tok/s] */}
        <div className="flex min-w-0 items-center justify-between gap-1.5">
          <div className="flex min-w-0 flex-1 items-center gap-1.5">
            <EngineBadge
              backend={engine.backend}
              compact
              title={capList.length > 0 ? capList.join(' · ') : undefined}
            />
            <span
              className="min-w-0 flex-1 truncate text-[11px] font-semibold leading-tight tracking-tight"
              style={{ color: isUnloaded ? 'var(--text-muted)' : 'var(--text-primary)' }}
              title={modelTooltip}
            >
              {isUnloaded ? 'No model loaded' : fmtShortModelName(primaryModel)}
            </span>
            {extraActiveCount > 0 ? (
              <span
                className="mono-num shrink-0 rounded px-1 py-px text-[8.5px] font-semibold leading-none"
                style={{
                  backgroundColor: 'var(--status-success-soft)',
                  color: 'var(--status-success)',
                }}
                title={`Active models:\n${activeModels.join('\n')}`}
              >
                +{extraActiveCount}
              </span>
            ) : idleLoadedCount > 0 ? (
              <span
                className="mono-num shrink-0 rounded px-1 py-px text-[8.5px] font-medium leading-none"
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  color: 'var(--text-muted)',
                }}
                title={`Loaded in memory:\n${residentModels.join('\n')}`}
              >
                {idleLoadedCount}m
              </span>
            ) : null}
          </div>

          {isAuthDegraded && authCode !== null && !hasDecode ? (
            <span
              className="mono-num shrink-0 whitespace-nowrap rounded px-1 py-px text-[9px] font-semibold leading-none"
              style={{
                backgroundColor: 'var(--status-warning-soft)',
                color: 'var(--status-warning)',
              }}
            >
              Auth {authCode}
            </span>
          ) : isLuceboxEngine && !hasDecode ? (
            ctxStr ? (
              <span
                className="mono-num shrink-0 whitespace-nowrap text-[9.5px] font-medium leading-none"
                style={{ color: 'var(--text-muted)' }}
              >
                {ctxStr}
              </span>
            ) : null
          ) : (!isProxyOrMedia || hasDecode) && (
            <span
              className="mono-num shrink-0 whitespace-nowrap text-[11px] font-bold leading-none"
              style={{
                color:
                  hasDecode && engine.decodeTps! > 0.1
                    ? 'var(--accent)'
                    : 'var(--text-muted)',
              }}
              title={statsTooltip}
            >
              {hasDecode ? (
                <>
                  {fmtTps(engine.decodeTps)}
                  <span
                    className="ml-0.5 text-[9px] font-normal"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    t/s
                  </span>
                </>
              ) : (
                DASH
              )}
            </span>
          )}
        </div>

        {/* Row 2: [EndpointChip] [compact stats: prefill / slots / KV / MTP / cache] */}
        <div className="flex min-w-0 items-center justify-between gap-1">
          <div className="flex min-w-0 items-center">
            {engine.endpoint ? (
              <EndpointBadge
                endpoint={engine.endpoint}
                bindAddress={engine.bindAddress}
                compact
                dense
                stripProtocol
              />
            ) : engine.port ? (
              <span
                className="mono-num text-[9.5px]"
                style={{ color: 'var(--text-muted)' }}
              >
                :{engine.port}
              </span>
            ) : (
              <span className="text-[9.5px]" style={{ color: 'var(--text-muted)' }}>
                {DASH}
              </span>
            )}
          </div>

          <div
            className="mono-num flex shrink-0 items-center gap-1 whitespace-nowrap text-[9px] leading-none"
            style={{ color: 'var(--text-muted)' }}
            title={statsTooltip}
          >
            {hasPrefillActive && (
              <span title={`Prefill ${fmtTps(engine.prefillTps)} tok/s`}>
                P{' '}
                <strong style={{ color: 'var(--status-info)' }}>
                  {fmtTps(engine.prefillTps)}
                </strong>
              </span>
            )}

            {hasKv && (
              <span>
                KV{' '}
                <strong
                  style={{
                    color:
                      engine.kvCachePct! > 85
                        ? 'var(--status-warning)'
                        : 'var(--text-secondary)',
                  }}
                >
                  {`${Math.round(engine.kvCachePct!)}%`}
                </strong>
              </span>
            )}

            {hasMtp && (
              <span>
                MTP{' '}
                <strong style={{ color: 'var(--status-success)' }}>
                  {engine.mtpAcceptPct!.toFixed(0)}%
                </strong>
              </span>
            )}

            {showCacheInline && (
              <span>
                Hit{' '}
                <strong style={{ color: 'var(--status-info)' }}>
                  {engine.prefixCacheHitPct!.toFixed(0)}%
                </strong>
              </span>
            )}

            {(runningRaw !== null || waiting > 0) && (
              <span
                className="inline-flex items-center rounded px-1 py-[2px] text-[8.5px] font-semibold leading-none"
                style={{
                  backgroundColor:
                    waiting > 0
                      ? 'var(--status-warning-soft)'
                      : running > 0
                        ? 'var(--status-success-soft)'
                        : 'var(--bg-elevated)',
                  color:
                    waiting > 0
                      ? 'var(--status-warning)'
                      : running > 0
                        ? 'var(--status-success)'
                        : 'var(--text-muted)',
                }}
              >
                {runningRaw === null ? (
                  `${waiting}q`
                ) : isNum(engine.slots.total) ? (
                  <>
                    {runningRaw}/{engine.slots.total}
                    {waiting > 0 ? ` · ${waiting}q` : ''}
                  </>
                ) : (
                  <>
                    {runningRaw} run{waiting > 0 ? ` · ${waiting}q` : ''}
                  </>
                )}
              </span>
            )}
          </div>
        </div>
      </div>
    );
  }

  const kioskAuthCode = getLuceboxAuthCode(engine);
  const kioskAuthDegraded = engine.status === 'degraded' && kioskAuthCode !== null;

  return (
    <div
      className="rounded-lg p-2.5"
      style={{
        backgroundColor: 'var(--bg-inset)',
        border: `1px solid ${isBusy ? 'var(--accent-border)' : 'var(--border-subtle)'}`,
      }}
    >
      {/* Row 1: Engine badge + Capabilities (+ fallback Port if no endpoint) */}
      <div className="flex flex-wrap items-center justify-between gap-1.5">
        <div className="flex flex-wrap items-center gap-1">
          <EngineBadge backend={engine.backend} version={engine.version} />
          {kioskAuthDegraded && kioskAuthCode !== null && (
            <Pill tone="warning">Auth {kioskAuthCode}</Pill>
          )}
          {ctxStr && <Pill>{ctxStr}</Pill>}
          {engine.vision && <Pill tone="info">Vision</Pill>}
          {engine.drafter && <Pill tone="violet">Drafter</Pill>}
        </div>
        {!engine.endpoint && engine.port && (
          <span className="mono-num text-[10px]" style={{ color: 'var(--text-muted)' }}>
            :{engine.port}
          </span>
        )}
      </div>

      {/* Row 2: Served / Active Model Name */}
      <div className="mt-1.5 flex min-w-0 items-center justify-between gap-1.5">
        <div
          className="min-w-0 truncate text-xs font-semibold tracking-tight"
          style={{ color: isUnloaded ? 'var(--text-muted)' : 'var(--text-primary)' }}
          title={modelTooltip}
        >
          {isUnloaded ? 'No model loaded' : fmtShortModelName(primaryModel)}
        </div>
        {extraActiveCount > 0 ? (
          <span
            className="mono-num shrink-0 rounded px-1.5 py-0.5 text-[9.5px] font-semibold leading-none"
            style={{
              backgroundColor: 'var(--status-success-soft)',
              color: 'var(--status-success)',
            }}
            title={`Active models:\n${activeModels.join('\n')}`}
          >
            +{extraActiveCount} active
          </span>
        ) : idleLoadedCount > 0 ? (
          <span
            className="mono-num shrink-0 rounded px-1.5 py-0.5 text-[9.5px] font-medium leading-none"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              color: 'var(--text-muted)',
            }}
            title={`Loaded in memory:\n${residentModels.join('\n')}`}
          >
            {idleLoadedCount} loaded
          </span>
        ) : null}
      </div>

      {/* Row 2.5: Listening Endpoint + 1-click Copy */}
      {engine.endpoint && (
        <div className="mt-1.5">
          <EndpointRow
            endpoint={engine.endpoint}
            bindAddress={engine.bindAddress}
          />
        </div>
      )}

      {/* Row 3: Live Decode / Prefill tok/s + Slots */}
      <div className="mt-2 flex items-end justify-between gap-2">
        <div className="flex items-baseline gap-3">
          <div>
            <div className="text-[9px] font-medium uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
              Decode
            </div>
            <div
              className="mono-num text-sm font-bold leading-tight"
              style={{
                color:
                  isNum(engine.decodeTps) && engine.decodeTps > 0.1
                    ? 'var(--accent)'
                    : 'var(--text-primary)',
              }}
            >
              {fmtTps(engine.decodeTps)}
              <span className="ml-0.5 text-[10px] font-normal" style={{ color: 'var(--text-muted)' }}>
                t/s
              </span>
            </div>
          </div>

          <div>
            <div className="text-[9px] font-medium uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
              Prefill
            </div>
            <div
              className="mono-num text-sm font-semibold leading-tight"
              style={{ color: 'var(--text-primary)' }}
            >
              {fmtTps(engine.prefillTps)}
              <span className="ml-0.5 text-[10px] font-normal" style={{ color: 'var(--text-muted)' }}>
                t/s
              </span>
            </div>
          </div>
        </div>

        {/* Active / Waiting Slots Pill */}
        <div className="flex flex-col items-end gap-1">
          <span
            className="mono-num inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium"
            style={{
              backgroundColor:
                waiting > 0
                  ? 'var(--status-warning-soft)'
                  : running > 0
                    ? 'var(--status-success-soft)'
                    : 'var(--bg-elevated)',
              color:
                waiting > 0
                  ? 'var(--status-warning)'
                  : running > 0
                    ? 'var(--status-success)'
                    : 'var(--text-muted)',
            }}
          >
            {runningRaw === null ? (
              <>
                {DASH}
                {waiting > 0 ? ` · ${waiting} q` : ''}
              </>
            ) : (
              <>
                {runningRaw}
                {isNum(engine.slots.total) ? `/${engine.slots.total}` : ''} run
                {waiting > 0 ? ` · ${waiting} q` : ''}
              </>
            )}
          </span>
        </div>
      </div>

      {/* Row 4: KV Cache + MTP Accept / Prefix Hit */}
      {(isNum(engine.kvCachePct) || isNum(engine.mtpAcceptPct) || isNum(engine.prefixCacheHitPct)) && (
        <div
          className="mono-num mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 border-t pt-1.5 text-[10px]"
          style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}
        >
          {isNum(engine.kvCachePct) && (
            <span>
              KV{' '}
              <strong
                style={{
                  color:
                    engine.kvCachePct > 85
                      ? 'var(--status-warning)'
                      : 'var(--text-secondary)',
                }}
              >
                {engine.kvCachePct.toFixed(1)}%
              </strong>
            </span>
          )}
          {isNum(engine.mtpAcceptPct) && (
            <span>
              MTP{' '}
              <strong style={{ color: 'var(--status-success)' }}>
                {engine.mtpAcceptPct.toFixed(0)}%
              </strong>
            </span>
          )}
          {isNum(engine.prefixCacheHitPct) && (
            <span>
              Cache{' '}
              <strong style={{ color: 'var(--status-info)' }}>
                {engine.prefixCacheHitPct.toFixed(0)}%
              </strong>
            </span>
          )}
        </div>
      )}

      {decodeSpark && decodeSpark.length > 2 && (
        <div className="mt-2">
          <Sparkline
            values={decodeSpark}
            width={240}
            height={24}
            color="var(--accent)"
            className="w-full"
          />
        </div>
      )}
    </div>
  );
}
