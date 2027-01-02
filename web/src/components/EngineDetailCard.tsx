import type { EngineSnapshot, HistoryPoint, NodeStatus } from '@shared/types';
import {
  DASH,
  fmtCompactTokens,
  fmtContextLen,
  fmtGiB,
  fmtLatencySec,
  fmtPct,
  fmtRelativeTime,
  fmtShortModelName,
  fmtTps,
  fmtUptime,
  isNum,
} from '@/lib/format';
import { Link } from '@/lib/router';
import { MicroBar } from './charts/MicroBar';
import { Sparkline } from './charts/Sparkline';
import { EngineBadge, Pill, RoleBadge, StatusDot } from './ui/Badges';
import { EndpointBadge } from './ui/EndpointChip';

export interface EngineDetailCardProps {
  engine: EngineSnapshot;
  nodeName?: string;
  history?: HistoryPoint[];
  showNodeLink?: boolean;
  allowHistorySparkline?: boolean;
  isNodeAggregateHistory?: boolean;
  nodeStatus?: NodeStatus;
  nodeStale?: boolean;
  nodeObservedAt?: number | null;
}

export function EngineDetailCard({
  engine,
  nodeName,
  history,
  showNodeLink = false,
  allowHistorySparkline = true,
  isNodeAggregateHistory = false,
  nodeStatus,
  nodeStale = false,
  nodeObservedAt = null,
}: EngineDetailCardProps) {
  const isNodeOffline = nodeStatus === 'offline';
  const isMuted = isNodeOffline || nodeStale;
  const ctxStr = fmtContextLen(engine.contextLength);
  const canShowDecodeSpark =
    allowHistorySparkline &&
    !isNodeOffline &&
    engine.role !== 'sidecar' &&
    engine.backend !== 'litellm' &&
    engine.backend !== 'comfyui' &&
    isNum(engine.decodeTps);
  const canShowPrefillSpark =
    allowHistorySparkline &&
    !isNodeOffline &&
    engine.role !== 'sidecar' &&
    engine.backend !== 'litellm' &&
    engine.backend !== 'comfyui' &&
    isNum(engine.prefillTps);
  const decodeSpark = canShowDecodeSpark ? (history?.map((p) => p.decodeTps) ?? []) : [];
  const prefillSpark = canShowPrefillSpark ? (history?.map((p) => p.prefillTps) ?? []) : [];

  const kvUsedPages =
    isNum(engine.kvPagesTotal) && isNum(engine.kvPagesFree)
      ? Math.max(0, engine.kvPagesTotal - engine.kvPagesFree)
      : null;
  const kvUsedTokens = isNum(engine.extra?.kvUsedTokens)
    ? (engine.extra!.kvUsedTokens as number)
    : null;
  const kvPoolTokens = isNum(engine.extra?.kvPoolTokens)
    ? (engine.extra!.kvPoolTokens as number)
    : null;
  const kvCacheDtype =
    typeof engine.extra?.kvCacheDtype === 'string' && engine.extra.kvCacheDtype
      ? engine.extra.kvCacheDtype
      : null;
  const aneCompileMode = isNum(engine.extra?.aneBondedCompileMode)
    ? (engine.extra!.aneBondedCompileMode as number)
    : null;
  const backendSummary =
    typeof engine.extra?.backendSummary === 'string' && engine.extra.backendSummary
      ? engine.extra.backendSummary
      : null;
  const lastDecodeTps = isNum(engine.extra?.lastDecodeTps)
    ? (engine.extra!.lastDecodeTps as number)
    : null;
  const lastPrefillTps = isNum(engine.extra?.lastPrefillTps)
    ? (engine.extra!.lastPrefillTps as number)
    : null;
  const lastDecodeTokPerCall = isNum(engine.extra?.lastDecodeTokPerCall)
    ? (engine.extra!.lastDecodeTokPerCall as number)
    : null;
  const lastDecodeCycles = isNum(engine.extra?.lastDecodeCycles)
    ? (engine.extra!.lastDecodeCycles as number)
    : null;
  const lastDecodeSlruHitPct = isNum(engine.extra?.lastDecodeSlruHitPct)
    ? (engine.extra!.lastDecodeSlruHitPct as number)
    : null;
  const copyDraftAcceptedTotal = isNum(engine.extra?.copyDraftAcceptedTotal)
    ? (engine.extra!.copyDraftAcceptedTotal as number)
    : null;
  const emaDecodeTps = isNum(engine.extra?.emaDecodeTps)
    ? (engine.extra!.emaDecodeTps as number)
    : null;
  const emaPrefillTps = isNum(engine.extra?.emaPrefillTps)
    ? (engine.extra!.emaPrefillTps as number)
    : null;
  const avgDecodeTps = isNum(engine.extra?.avgDecodeTps)
    ? (engine.extra!.avgDecodeTps as number)
    : null;
  const avgPrefillTps = isNum(engine.extra?.avgPrefillTps)
    ? (engine.extra!.avgPrefillTps as number)
    : null;
  const speculativeMode =
    typeof engine.extra?.speculativeMode === 'string' && engine.extra.speculativeMode
      ? engine.extra.speculativeMode
      : null;
  const mtpDepth =
    isNum(engine.extra?.mtpDepth) && (engine.extra!.mtpDepth as number) > 0
      ? Math.round(engine.extra!.mtpDepth as number)
      : null;
  const mtplxLossless =
    engine.backend === 'mtplx' && typeof engine.extra?.lossless === 'boolean'
      ? (engine.extra!.lossless as boolean)
      : null;
  const weightsReleased = engine.extra?.weightsReleased === true;
  const aneFfnState =
    typeof engine.extra?.aneFfnState === 'string' && engine.extra.aneFfnState
      ? engine.extra.aneFfnState
      : null;
  const ssdCacheUsedBytes = isNum(engine.extra?.ssdCacheUsedBytes)
    ? (engine.extra!.ssdCacheUsedBytes as number)
    : null;
  const ssdCacheLimitBytes = isNum(engine.extra?.ssdCacheLimitBytes)
    ? (engine.extra!.ssdCacheLimitBytes as number)
    : null;
  const thermalPhase =
    typeof engine.extra?.phase === 'string' && engine.extra.phase
      ? engine.extra.phase
      : null;
  const thermalState =
    isNum(engine.extra?.thermalState) &&
    (engine.extra!.thermalState as number) >= 0 &&
    (engine.extra!.thermalState as number) <= 6
      ? Math.round(engine.extra!.thermalState as number)
      : null;
  const thermalStateLabel =
    typeof engine.extra?.thermalStateLabel === 'string' && engine.extra.thermalStateLabel
      ? engine.extra.thermalStateLabel
      : null;
  const memoryAvailableBytes =
    isNum(engine.extra?.memoryAvailableBytes) &&
    (engine.extra!.memoryAvailableBytes as number) >= 0
      ? (engine.extra!.memoryAvailableBytes as number)
      : null;
  const residentGpus =
    typeof engine.extra?.residentGpus === 'string' && engine.extra.residentGpus
      ? engine.extra.residentGpus
      : null;
  const deviceMemLine = isNum(engine.vramUsedGiB)
    ? `${engine.vramUsedGiB.toFixed(1)} GiB resident${residentGpus ? ` · ${residentGpus}` : ''}`
    : isNum(engine.deviceMemBytes)
      ? `${fmtGiB(engine.deviceMemBytes)} active${
          isNum(engine.deviceMemPeakBytes)
            ? ` · ${fmtGiB(engine.deviceMemPeakBytes)} peak`
            : ''
        }${
          memoryAvailableBytes !== null
            ? ` · ${fmtGiB(memoryAvailableBytes)} avail`
            : ''
        }`
      : memoryAvailableBytes !== null
        ? `${fmtGiB(memoryAvailableBytes)} avail`
        : 'Device mem —';
  const authStatusCode: 401 | 403 | null =
    engine.extra?.authRequired === true
      ? (engine.extra?.authStatusCode ?? engine.extra?.httpStatus) === 403 ||
        engine.extra?.authStatus === 'forbidden'
        ? 403
        : (engine.extra?.authStatusCode ?? engine.extra?.httpStatus) === 401 ||
            engine.extra?.authStatus === 'unauthorized'
          ? 401
          : null
      : null;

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
  const displayedModels = hasActiveModels
    ? activeModels
    : primaryModel
      ? [primaryModel]
      : [];
  const displayedSet = new Set(displayedModels);
  const idleResidentModels = residentModels.filter((m) => !displayedSet.has(m));

  return (
    <div
      className={`panel rounded-xl p-4 transition-opacity ${
        isNodeOffline ? 'opacity-65 saturate-50' : nodeStale ? 'opacity-80 saturate-75' : ''
      }`}
    >
      {/* Header Row 1: Badges + Endpoint / Meta */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <StatusDot
            status={isNodeOffline ? 'offline' : nodeStale ? 'degraded' : engine.status}
            pulse={!isMuted && engine.status === 'online'}
          />
          <EngineBadge backend={engine.backend} version={engine.version} />
          <RoleBadge role={engine.role} tpSize={engine.tpSize} />
          {isNodeOffline && (
            <Pill tone="danger">
              Node offline
              {nodeObservedAt !== null ? ` · ${fmtRelativeTime(nodeObservedAt)}` : ''}
            </Pill>
          )}
          {!isNodeOffline && nodeStale && (
            <Pill tone="warning">
              Stale
              {nodeObservedAt !== null ? ` · ${fmtRelativeTime(nodeObservedAt)}` : ''}
            </Pill>
          )}
          {!isNodeOffline && engine.status === 'degraded' && authStatusCode !== null && (
            <Pill tone="warning">
              {authStatusCode === 403 ? 'Auth forbidden (403)' : 'Auth required (401)'}
            </Pill>
          )}
          {!isNodeOffline && engine.httpReachable === false && (
            <Pill tone="warning">HTTP unreachable</Pill>
          )}
          {ctxStr && <Pill>{ctxStr}</Pill>}
          {thermalState !== null && (
            <Pill tone={thermalState >= 3 ? 'danger' : thermalState >= 1 ? 'warning' : undefined}>
              Thermal: {thermalStateLabel ?? thermalState}
            </Pill>
          )}
          {kvCacheDtype && <Pill>{kvCacheDtype.toUpperCase()}</Pill>}
          {aneCompileMode !== null && <Pill tone="info">ANE Mode-{aneCompileMode}</Pill>}
          {aneFfnState === 'active' && <Pill tone="info">ANE FFN</Pill>}
          {weightsReleased && <Pill>Weights released</Pill>}
          {engine.vision && <Pill tone="info">Vision</Pill>}
          {engine.drafter && (
            <Pill tone="violet">
              {speculativeMode === 'dflash2'
                ? 'DFlash2'
                : mtpDepth !== null
                  ? `MTP D${mtpDepth}`
                  : 'Drafter'}
            </Pill>
          )}
          {mtplxLossless === true && <Pill tone="success">Lossless</Pill>}
          {mtplxLossless === false && <Pill tone="warning">S-Mode</Pill>}
          {engine.modalities
            .filter((m) => {
              const low = m.toLowerCase();
              return (
                low !== 'text' &&
                low !== 'image' &&
                !(engine.vision && low === 'vision')
              );
            })
            .slice(0, 2)
            .map((m) => (
              <Pill key={m}>{m}</Pill>
            ))}
        </div>

        <div className="mono-num flex max-w-full flex-wrap items-center gap-1.5 text-[11px]" style={{ color: 'var(--text-muted)' }}>
          {engine.endpoint ? (
            <EndpointBadge
              endpoint={engine.endpoint}
              bindAddress={engine.bindAddress}
            />
          ) : engine.port ? (
            <span
              className="rounded px-1.5 py-0.5"
              style={{ backgroundColor: 'var(--bg-elevated)', color: 'var(--text-secondary)' }}
            >
              :{engine.port}
            </span>
          ) : null}
          <span
            className="rounded px-1.5 py-0.5"
            style={{ backgroundColor: 'var(--bg-elevated)' }}
          >
            via {engine.via}
          </span>
          {isNum(engine.uptimeSec) && <span>up {fmtUptime(engine.uptimeSec)}</span>}
        </div>
      </div>

      {/* Header Row 2: Full-width Active / Primary Model + Idle Resident Models */}
      <div className="mt-2 space-y-1">
        <div className="flex flex-wrap items-center gap-2">
          <h3
            className="truncate text-base font-semibold tracking-tight"
            style={{ color: isUnloaded ? 'var(--text-muted)' : 'var(--text-primary)' }}
            title={isUnloaded ? 'No model loaded in memory' : (primaryModel ?? undefined)}
          >
            {isUnloaded ? 'No model loaded' : fmtShortModelName(primaryModel)}
          </h3>
          {hasActiveModels && (
            <span
              className="mono-num inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold leading-none"
              style={{
                backgroundColor: 'var(--status-success-soft)',
                color: 'var(--status-success)',
              }}
              title={`Active: ${activeModels.join(', ')}`}
            >
              <span
                className="h-1.5 w-1.5 shrink-0 rounded-full"
                style={{ backgroundColor: 'var(--status-success)' }}
              />
              {activeModels.length > 1 ? `${activeModels.length} Active` : 'Active'}
            </span>
          )}
          {activeModels.slice(1).map((m) => (
            <span
              key={m}
              className="mono-num max-w-[220px] truncate rounded px-1.5 py-0.5 text-[10.5px] font-medium"
              style={{
                backgroundColor: 'var(--accent-soft)',
                color: 'var(--accent)',
                border: '1px solid var(--accent-border)',
              }}
              title={m}
            >
              {fmtShortModelName(m)}
            </span>
          ))}
          {showNodeLink && nodeName && (
            <Link
              to={`/node/${encodeURIComponent(engine.nodeId)}`}
              className="mono-num text-xs hover:underline"
              style={{ color: 'var(--accent)' }}
            >
              @ {nodeName}
            </Link>
          )}
        </div>

        {idleResidentModels.length > 0 && (
          <div
            className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 text-[11px]"
            style={{ color: 'var(--text-muted)' }}
            title={`Resident in memory (idle): ${idleResidentModels.join(', ')}`}
          >
            <span className="shrink-0 text-[10px] font-medium uppercase tracking-wider opacity-80">
              Resident in memory (idle):
            </span>
            {idleResidentModels.map((m, idx) => (
              <span
                key={m}
                className="mono-num max-w-[260px] truncate"
                style={{ color: 'var(--text-secondary)' }}
                title={m}
              >
                {fmtShortModelName(m)}
                {idx < idleResidentModels.length - 1 ? ' ·' : ''}
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Follower Link Callout */}
      {engine.role === 'follower' && engine.peerNodeId && (
        <div
          className="mt-3 flex items-center justify-between rounded-lg px-3 py-2 text-xs"
          style={{
            backgroundColor: 'var(--status-info-soft)',
            color: 'var(--status-info)',
          }}
        >
          <span>
            Tensor-Parallel rank paired with head node{' '}
            <strong className="font-semibold">{engine.peerNodeId}</strong>
          </span>
          <Link
            to={`/node/${encodeURIComponent(engine.peerNodeId)}`}
            className="font-semibold underline"
          >
            Inspect {engine.peerNodeId} →
          </Link>
        </div>
      )}

      {/* Primary Throughput Band */}
      <div className="mt-3.5 grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div
          className="flex items-center justify-between gap-3 rounded-lg p-3"
          style={{ backgroundColor: 'var(--bg-inset)', border: '1px solid var(--border-subtle)' }}
        >
          <div>
            <div className="text-[10px] font-medium uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
              Decode Throughput
            </div>
            <div className="mono-num mt-0.5 text-2xl font-bold leading-none" style={{ color: 'var(--accent)' }}>
              {fmtTps(engine.decodeTps)}
              <span className="ml-1 text-xs font-normal" style={{ color: 'var(--text-muted)' }}>
                tok/s
              </span>
            </div>
            {(!isNum(engine.decodeTps) || engine.decodeTps <= 0.1) &&
              lastDecodeTps !== null &&
              lastDecodeTps > 0 && (
                <div className="mono-num mt-1 text-[10px]" style={{ color: 'var(--text-muted)' }}>
                  last turn {fmtTps(lastDecodeTps)} tok/s
                </div>
              )}
            {emaDecodeTps !== null && emaDecodeTps > 0 && (
              <div className="mono-num mt-1 text-[10px]" style={{ color: 'var(--text-muted)' }}>
                EMA {fmtTps(emaDecodeTps)} tok/s
              </div>
            )}
            {(!isNum(engine.decodeTps) || engine.decodeTps <= 0.1) &&
              lastDecodeTps === null &&
              emaDecodeTps === null &&
              avgDecodeTps !== null &&
              avgDecodeTps > 0 && (
                <div className="mono-num mt-1 text-[10px]" style={{ color: 'var(--text-muted)' }}>
                  avg {fmtTps(avgDecodeTps)} tok/s
                </div>
              )}
          </div>
          <div className="flex shrink-0 flex-col items-end gap-0.5">
            {isNodeAggregateHistory && decodeSpark.length > 2 && (
              <span
                className="mono-num text-[9px] uppercase tracking-wider"
                style={{ color: 'var(--text-muted)' }}
                title="Sparkline reflects node-wide aggregate decode throughput across all engines on this host"
              >
                Node agg
              </span>
            )}
            <Sparkline
              values={decodeSpark.length > 2 ? decodeSpark : []}
              width={112}
              height={32}
              color="var(--accent)"
            />
          </div>
        </div>

        <div
          className="flex items-center justify-between gap-3 rounded-lg p-3"
          style={{ backgroundColor: 'var(--bg-inset)', border: '1px solid var(--border-subtle)' }}
        >
          <div>
            <div className="text-[10px] font-medium uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
              Prefill Throughput
            </div>
            <div className="mono-num mt-0.5 text-2xl font-bold leading-none" style={{ color: 'var(--status-info)' }}>
              {fmtTps(engine.prefillTps)}
              <span className="ml-1 text-xs font-normal" style={{ color: 'var(--text-muted)' }}>
                tok/s
              </span>
            </div>
            {(!isNum(engine.prefillTps) || engine.prefillTps <= 0.1) &&
              lastPrefillTps !== null &&
              lastPrefillTps > 0 && (
                <div className="mono-num mt-1 text-[10px]" style={{ color: 'var(--text-muted)' }}>
                  last turn {fmtTps(lastPrefillTps)} tok/s
                </div>
              )}
            {emaPrefillTps !== null && emaPrefillTps > 0 && (
              <div className="mono-num mt-1 text-[10px]" style={{ color: 'var(--text-muted)' }}>
                EMA {fmtTps(emaPrefillTps)} tok/s
              </div>
            )}
            {(!isNum(engine.prefillTps) || engine.prefillTps <= 0.1) &&
              lastPrefillTps === null &&
              emaPrefillTps === null &&
              avgPrefillTps !== null &&
              avgPrefillTps > 0 && (
                <div className="mono-num mt-1 text-[10px]" style={{ color: 'var(--text-muted)' }}>
                  avg {fmtTps(avgPrefillTps)} tok/s
                </div>
              )}
          </div>
          <div className="flex shrink-0 flex-col items-end gap-0.5">
            {isNodeAggregateHistory && prefillSpark.length > 2 && (
              <span
                className="mono-num text-[9px] uppercase tracking-wider"
                style={{ color: 'var(--text-muted)' }}
                title="Sparkline reflects node-wide aggregate prefill throughput across all engines on this host"
              >
                Node agg
              </span>
            )}
            <Sparkline
              values={prefillSpark.length > 2 ? prefillSpark : []}
              width={112}
              height={32}
              color="var(--status-info)"
            />
          </div>
        </div>
      </div>

      {/* Slots + KV Cache + Spec Decode + Latency */}
      <div className="mt-3.5 grid grid-cols-2 gap-2.5 lg:grid-cols-4">
        {/* Request Slots */}
        <div
          className="rounded-lg p-2.5"
          style={{ backgroundColor: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)' }}
        >
          <div className="text-[10px] font-medium uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
            Slots / Queue
          </div>
          <div className="mono-num mt-1 text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
            {engine.slots.running ?? engine.activeRequests ?? DASH}
            {isNum(engine.slots.total) ? ` / ${engine.slots.total}` : ''}{' '}
            <span className="text-[11px] font-normal" style={{ color: 'var(--text-muted)' }}>
              active
            </span>
          </div>
          <div className="mono-num mt-1 flex flex-wrap gap-x-2 text-[10px]" style={{ color: 'var(--text-muted)' }}>
            {(isNum(engine.slots.waiting) || isNum(engine.queuedRequests)) && (
              <span>wait {engine.slots.waiting ?? engine.queuedRequests}</span>
            )}
            {isNum(engine.slots.prefilling) && <span>pref {engine.slots.prefilling}</span>}
            {isNum(engine.slots.decoding) && <span>dec {engine.slots.decoding}</span>}
            {isNum(engine.slots.idle) && <span>idle {engine.slots.idle}</span>}
            {thermalPhase && <span>phase {thermalPhase}</span>}
          </div>
        </div>

        {/* KV Cache */}
        <div
          className="rounded-lg p-2.5"
          style={{ backgroundColor: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)' }}
        >
          <div className="flex items-center justify-between text-[10px] font-medium uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
            <span>KV Cache</span>
            {isNum(engine.prefixCacheHitPct) && (
              <span className="mono-num" style={{ color: 'var(--status-info)' }}>
                hit {engine.prefixCacheHitPct.toFixed(0)}%
              </span>
            )}
          </div>
          <div className="mono-num mt-1 text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
            {fmtPct(engine.kvCachePct, 1)}
          </div>
          <MicroBar
            value={engine.kvCachePct}
            max={100}
            color="var(--mem-gpu)"
            warnAt={80}
            dangerAt={94}
            height={4}
            className="mt-1.5"
          />
          {(kvUsedPages !== null ||
            isNum(engine.kvCacheUsedBytes) ||
            (kvUsedTokens !== null && kvPoolTokens !== null)) && (
            <div
              className="mono-num mt-1 text-[10px]"
              style={{ color: 'var(--text-muted)' }}
              title={
                kvUsedPages !== null && kvUsedTokens !== null && kvPoolTokens !== null
                  ? `${fmtCompactTokens(kvUsedTokens)} / ${fmtCompactTokens(kvPoolTokens)} tokens`
                  : undefined
              }
            >
              {kvUsedPages !== null
                ? `${kvUsedPages.toLocaleString()} / ${engine.kvPagesTotal?.toLocaleString()} pages`
                : isNum(engine.kvCacheUsedBytes)
                  ? `${fmtGiB(engine.kvCacheUsedBytes)} used`
                  : `${fmtCompactTokens(kvUsedTokens)} / ${fmtCompactTokens(kvPoolTokens)} tok`}
            </div>
          )}
          {ssdCacheUsedBytes !== null && ssdCacheUsedBytes > 0 && (
            <div className="mono-num mt-0.5 text-[10px]" style={{ color: 'var(--text-muted)' }}>
              SSD {fmtGiB(ssdCacheUsedBytes)}
              {ssdCacheLimitBytes !== null && ssdCacheLimitBytes > 0
                ? ` / ${fmtGiB(ssdCacheLimitBytes)}`
                : ''}
            </div>
          )}
        </div>

        {/* Speculative / MTP Acceptance */}
        <div
          className="rounded-lg p-2.5"
          style={{ backgroundColor: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)' }}
        >
          <div className="text-[10px] font-medium uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
            MTP / Spec-Decode
          </div>
          <div
            className="mono-num mt-1 text-sm font-semibold"
            style={{
              color:
                isNum(engine.mtpAcceptPct) || lastDecodeTokPerCall !== null
                  ? 'var(--status-success)'
                  : 'var(--text-muted)',
            }}
          >
            {isNum(engine.mtpAcceptPct)
              ? fmtPct(engine.mtpAcceptPct, 1)
              : lastDecodeTokPerCall !== null
                ? `${lastDecodeTokPerCall.toFixed(2)} tok/cyc`
                : DASH}
          </div>
          <div className="mono-num mt-1 text-[10px]" style={{ color: 'var(--text-muted)' }}>
            {isNum(engine.mtpAcceptedTotal) && isNum(engine.mtpDraftedTotal)
              ? `${fmtCompactTokens(engine.mtpAcceptedTotal)} / ${fmtCompactTokens(engine.mtpDraftedTotal)}`
              : lastDecodeTokPerCall !== null
                ? [
                    lastDecodeCycles !== null ? `${Math.round(lastDecodeCycles)} cyc` : null,
                    lastDecodeSlruHitPct !== null
                      ? `SLRU ${lastDecodeSlruHitPct.toFixed(0)}%`
                      : null,
                  ]
                    .filter(Boolean)
                    .join(' · ') || 'MTP draft'
                : copyDraftAcceptedTotal !== null && copyDraftAcceptedTotal > 0
                  ? `copy-draft ${fmtCompactTokens(copyDraftAcceptedTotal)}`
                  : 'No spec counters'}
            {isNum(engine.mtpAcceptedTotal) &&
              isNum(engine.mtpDraftedTotal) &&
              copyDraftAcceptedTotal !== null &&
              copyDraftAcceptedTotal > 0 && (
                <div style={{ color: 'var(--status-cyan)' }}>
                  +{fmtCompactTokens(copyDraftAcceptedTotal)} copy-draft
                </div>
              )}
          </div>
        </div>

        {/* Latency & Device Memory */}
        <div
          className="min-w-0 rounded-lg p-2.5"
          style={{ backgroundColor: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)' }}
        >
          <div className="text-[10px] font-medium uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
            Latency &amp; VRAM
          </div>
          <div className="mono-num mt-1 flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5 text-[11.5px]">
            <span className="whitespace-nowrap">
              <span style={{ color: 'var(--text-muted)' }}>TTFT </span>
              <strong style={{ color: 'var(--text-primary)' }}>
                {fmtLatencySec(engine.ttftMedianSec)}
              </strong>
            </span>
            {isNum(engine.tpotMedianSec) && (
              <span className="whitespace-nowrap">
                <span style={{ color: 'var(--text-muted)' }}>TPOT </span>
                <strong style={{ color: 'var(--text-primary)' }}>
                  {fmtLatencySec(engine.tpotMedianSec)}
                </strong>
              </span>
            )}
          </div>
          <div
            className="mono-num mt-1 truncate text-[10px]"
            style={{ color: 'var(--mem-gpu)' }}
            title={
              residentGpus ??
              (deviceMemLine !== 'Device mem —' ? deviceMemLine : undefined)
            }
          >
            {deviceMemLine}
          </div>
        </div>
      </div>

      {/* Footer Counters Row */}
      <div
        className="mono-num mt-3 flex flex-wrap items-center justify-between gap-2 border-t pt-2.5 text-[11px]"
        style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}
      >
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span>
            Prompt{' '}
            <strong style={{ color: 'var(--text-secondary)' }}>
              {fmtCompactTokens(engine.promptTokensTotal)}
            </strong>
          </span>
          <span>
            Cached{' '}
            <strong style={{ color: 'var(--status-info)' }}>
              {fmtCompactTokens(engine.cachedTokensTotal)}
            </strong>
          </span>
          <span>
            Output{' '}
            <strong style={{ color: 'var(--text-primary)' }}>
              {fmtCompactTokens(engine.outputTokensTotal)}
            </strong>
          </span>
        </div>
        {engine.containerName && (
          <span className="truncate text-[10px]" title={engine.containerName}>
            container: {engine.containerName}
          </span>
        )}
        {!engine.containerName && backendSummary && (
          <span className="truncate text-[10px]" title={backendSummary}>
            {backendSummary}
          </span>
        )}
      </div>
    </div>
  );
}
