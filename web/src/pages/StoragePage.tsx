import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  Gauge,
  HardDrive,
  Info,
  Network,
  RefreshCw,
  Search,
  Thermometer,
  X,
} from 'lucide-react';
import type {
  DetectedNetworkShareSummary,
  NodeStorageHealthState,
  NodeStorageOverview,
  StorageOverviewResponse,
  StorageVolume,
} from '@shared/types';
import { MicroBar } from '@/components/charts/MicroBar';
import {
  AlertChip,
  PanelHeader,
  Pill,
  PlatformBadge,
  StatusDot,
} from '@/components/ui/Badges';
import {
  DASH,
  fmtRateBytes,
  fmtRelativeTime,
  fmtStorage,
  fmtTemp,
  isNum,
} from '@/lib/format';
import { Link } from '@/lib/router';
import { useClusterData } from '@/lib/useClusterData';
import { getGpuVendorLabel, type GpuVendorFilter } from '@/lib/vendorFilter';

const STORAGE_REFRESH_INTERVAL_MS = 10_000;

type StorageStatusFilter =
  | 'all'
  | 'covered'
  | 'attention'
  | 'offline'
  | 'unsupported';

type StorageSortKey =
  | 'usedPct'
  | 'leastFree'
  | 'mostFree'
  | 'name'
  | 'diskIo';

function buildStorageApiUrl(vendor: GpuVendorFilter): string {
  if (vendor === 'all') return '/api/storage';
  return `/api/storage?vendor=${encodeURIComponent(vendor)}`;
}

function isAbortError(err: unknown): boolean {
  return (
    (err instanceof DOMException && err.name === 'AbortError') ||
    (err instanceof Error && err.name === 'AbortError')
  );
}

function getNodeMaxLocalUsedPct(node: NodeStorageOverview): number | null {
  let maxPct: number | null = null;
  for (const vol of node.localVolumes) {
    if (isNum(vol.usedPct)) {
      maxPct = maxPct === null ? vol.usedPct : Math.max(maxPct, vol.usedPct);
    }
  }
  if (maxPct !== null) return maxPct;
  return isNum(node.localUsedPct) ? node.localUsedPct : null;
}

function getNodeTotalDiskIoBps(node: NodeStorageOverview): number | null {
  const hasRead = isNum(node.readBytesPerSec);
  const hasWrite = isNum(node.writeBytesPerSec);
  if (!hasRead && !hasWrite) return null;
  return (hasRead ? node.readBytesPerSec! : 0) + (hasWrite ? node.writeBytesPerSec! : 0);
}

function isNodeAttention(node: NodeStorageOverview): boolean {
  if (node.diskAlerts.length > 0) return true;
  if (node.storageState !== 'ok' && node.storageState !== 'partial') return false;
  const maxPct = getNodeMaxLocalUsedPct(node);
  return maxPct !== null && maxPct >= 82;
}

function matchesStatusFilter(
  node: NodeStorageOverview,
  filter: StorageStatusFilter,
): boolean {
  switch (filter) {
    case 'all':
      return true;
    case 'covered':
      return (
        (node.storageState === 'ok' || node.storageState === 'partial') &&
        node.localTotalBytes !== null
      );
    case 'attention':
      return isNodeAttention(node);
    case 'offline':
      return node.storageState === 'offline' || node.storageState === 'stale';
    case 'unsupported':
      return (
        node.storageState === 'unsupported' ||
        node.storageState === 'unavailable'
      );
  }
}

function matchesSearchQuery(node: NodeStorageOverview, terms: string[]): boolean {
  if (terms.length === 0) return true;
  const mountHay = node.localVolumes
    .map((v) => `${v.mount} ${v.fsType ?? ''} ${v.device}`)
    .join(' ');
  const hay = `${node.nodeName} ${node.nodeId} ${node.platform} ${node.storageState} ${mountHay}`.toLowerCase();
  return terms.every((t) => hay.includes(t));
}

function compareNodes(
  a: NodeStorageOverview,
  b: NodeStorageOverview,
  sortBy: StorageSortKey,
): number {
  const nameCmp = a.nodeName.localeCompare(b.nodeName, undefined, {
    numeric: true,
    sensitivity: 'base',
  });

  if (sortBy === 'name') return nameCmp;

  const aCovered = a.storageState === 'ok' || a.storageState === 'partial';
  const bCovered = b.storageState === 'ok' || b.storageState === 'partial';

  if (sortBy === 'usedPct') {
    const aPct = aCovered ? getNodeMaxLocalUsedPct(a) : null;
    const bPct = bCovered ? getNodeMaxLocalUsedPct(b) : null;
    if (aPct !== null && bPct !== null) {
      if (bPct !== aPct) return bPct - aPct;
      const aAvail = a.localAvailBytes ?? Infinity;
      const bAvail = b.localAvailBytes ?? Infinity;
      if (aAvail !== bAvail) return aAvail - bAvail;
      return nameCmp;
    }
    if (aPct !== null) return -1;
    if (bPct !== null) return 1;
    return nameCmp;
  }

  if (sortBy === 'leastFree') {
    const aAvail = aCovered && isNum(a.localAvailBytes) ? a.localAvailBytes : null;
    const bAvail = bCovered && isNum(b.localAvailBytes) ? b.localAvailBytes : null;
    if (aAvail !== null && bAvail !== null) {
      if (aAvail !== bAvail) return aAvail - bAvail;
      return nameCmp;
    }
    if (aAvail !== null) return -1;
    if (bAvail !== null) return 1;
    return nameCmp;
  }

  if (sortBy === 'mostFree') {
    const aAvail = aCovered && isNum(a.localAvailBytes) ? a.localAvailBytes : null;
    const bAvail = bCovered && isNum(b.localAvailBytes) ? b.localAvailBytes : null;
    if (aAvail !== null && bAvail !== null) {
      if (bAvail !== aAvail) return bAvail - aAvail;
      return nameCmp;
    }
    if (aAvail !== null) return -1;
    if (bAvail !== null) return 1;
    return nameCmp;
  }

  // diskIo
  const aIo = aCovered ? getNodeTotalDiskIoBps(a) : null;
  const bIo = bCovered ? getNodeTotalDiskIoBps(b) : null;
  if (aIo !== null && bIo !== null) {
    if (bIo !== aIo) return bIo - aIo;
    return nameCmp;
  }
  if (aIo !== null) return -1;
  if (bIo !== null) return 1;
  return nameCmp;
}

function usageColor(usedPct: number | null): string {
  if (!isNum(usedPct)) return 'var(--text-muted)';
  if (usedPct >= 92) return 'var(--status-danger)';
  if (usedPct >= 82) return 'var(--status-warning)';
  return 'var(--text-primary)';
}

function storageStateBadge(
  state: NodeStorageHealthState,
): { label: string; tone: 'neutral' | 'info' | 'warning' | 'danger' } | null {
  switch (state) {
    case 'ok':
      return null;
    case 'partial':
      return { label: 'Partial', tone: 'info' };
    case 'unsupported':
      return { label: 'Unsupported (HTTP-only)', tone: 'neutral' };
    case 'stale':
      return { label: 'Stale', tone: 'warning' };
    case 'offline':
      return { label: 'Offline', tone: 'danger' };
    case 'unavailable':
      return { label: 'Unavailable', tone: 'warning' };
  }
}

function statusDotForNode(
  node: NodeStorageOverview,
): 'online' | 'degraded' | 'offline' | 'sleeping' {
  if (node.storageState === 'offline') {
    return node.status === 'sleeping' ? 'sleeping' : 'offline';
  }
  if (node.storageState === 'stale' || node.storageState === 'unavailable') {
    return 'degraded';
  }
  return node.status;
}

export interface StoragePageProps {
  /** Optional pre-populated overview for deterministic SSR/unit tests. */
  initialOverview?: StorageOverviewResponse | null;
}

export function StoragePage({ initialOverview = null }: StoragePageProps) {
  const {
    snapshot,
    vendorFilter,
    setVendorFilter,
    authRequired,
    authGeneration,
    handleUnauthorized,
  } = useClusterData();

  const requestUrl = useMemo(
    () => buildStorageApiUrl(vendorFilter),
    [vendorFilter],
  );

  const initialOverviewUrl = useMemo(
    () => (initialOverview ? buildStorageApiUrl(initialOverview.vendor) : null),
    [initialOverview],
  );

  const [fetchState, setFetchState] = useState<{
    url: string | null;
    data: StorageOverviewResponse | null;
    loading: boolean;
    refreshing: boolean;
    error: string | null;
  }>(() => ({
    url: initialOverviewUrl,
    data: initialOverview,
    loading: initialOverview === null,
    refreshing: false,
    error: null,
  }));

  const [searchQuery, setSearchQuery] = useState<string>('');
  const [statusFilter, setStatusFilter] = useState<StorageStatusFilter>('all');
  const [sortBy, setSortBy] = useState<StorageSortKey>('usedPct');
  const [manualRefreshSeq, setManualRefreshSeq] = useState<number>(0);

  const abortRef = useRef<AbortController | null>(null);

  // Track coarse fleet membership transitions (e.g. cold boot or node added/removed/online)
  // so `/storage` refreshes smoothly without firing on every 2.5s WebSocket tick.
  const fleetTopologyKey = snapshot
    ? `${snapshot.summary.nodesOnline}:${snapshot.summary.nodesTotal}`
    : '';

  // StrictMode-safe, abort-safe periodic fetch of GET /api/storage
  useEffect(() => {
    if (authRequired) return;
    if (
      initialOverview &&
      manualRefreshSeq === 0 &&
      initialOverviewUrl === requestUrl
    ) {
      return;
    }

    let active = true;
    const url = requestUrl;

    const load = async (background: boolean) => {
      if (abortRef.current) {
        abortRef.current.abort();
      }
      const controller = new AbortController();
      abortRef.current = controller;

      setFetchState((prev) => {
        const sameUrl = prev.url === url;
        return {
          url: sameUrl ? prev.url : null,
          data: sameUrl ? prev.data : null,
          loading: !sameUrl || prev.data === null,
          refreshing: sameUrl && prev.data !== null,
          error: background && sameUrl ? prev.error : null,
        };
      });

      try {
        const res = await fetch(url, {
          cache: 'no-store',
          credentials: 'same-origin',
          signal: controller.signal,
        });
        if (res.status === 401) {
          if (active) handleUnauthorized();
          return;
        }
        if (!res.ok) {
          const errBody = (await res.json().catch(() => ({}))) as {
            error?: string;
          };
          throw new Error(errBody.error || `HTTP ${res.status}`);
        }
        const json = (await res.json()) as StorageOverviewResponse;
        if (!active || controller.signal.aborted) return;
        setFetchState({
          url,
          data: json,
          loading: false,
          refreshing: false,
          error: null,
        });
      } catch (err) {
        if (!active || controller.signal.aborted || isAbortError(err)) return;
        const msg =
          err instanceof Error ? err.message : 'Failed to load storage overview';
        setFetchState((prev) => ({
          ...prev,
          loading: false,
          refreshing: false,
          error: msg,
        }));
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null;
        }
      }
    };

    void load(false);
    const interval = window.setInterval(() => {
      void load(true);
    }, STORAGE_REFRESH_INTERVAL_MS);

    return () => {
      active = false;
      window.clearInterval(interval);
      if (abortRef.current) {
        abortRef.current.abort();
        abortRef.current = null;
      }
    };
  }, [
    requestUrl,
    authRequired,
    authGeneration,
    manualRefreshSeq,
    fleetTopologyKey,
    handleUnauthorized,
    initialOverview,
    initialOverviewUrl,
  ]);

  const activeData = fetchState.url === requestUrl ? fetchState.data : null;

  const statusCounts = useMemo(() => {
    const nodes = activeData?.nodes ?? [];
    let covered = 0;
    let attention = 0;
    let offline = 0;
    let unsupported = 0;
    for (const n of nodes) {
      if (
        (n.storageState === 'ok' || n.storageState === 'partial') &&
        n.localTotalBytes !== null
      ) {
        covered += 1;
      }
      if (isNodeAttention(n)) {
        attention += 1;
      }
      if (n.storageState === 'offline' || n.storageState === 'stale') {
        offline += 1;
      }
      if (
        n.storageState === 'unsupported' ||
        n.storageState === 'unavailable'
      ) {
        unsupported += 1;
      }
    }
    return {
      all: nodes.length,
      covered,
      attention,
      offline,
      unsupported,
    };
  }, [activeData]);

  const filteredNodes = useMemo(() => {
    if (!activeData) return [];
    const terms = searchQuery
      .trim()
      .toLowerCase()
      .split(/\s+/)
      .filter(Boolean);
    return activeData.nodes
      .filter(
        (n) =>
          matchesStatusFilter(n, statusFilter) && matchesSearchQuery(n, terms),
      )
      .sort((a, b) => compareNodes(a, b, sortBy));
  }, [activeData, searchQuery, statusFilter, sortBy]);

  const hasNetworkShares = (activeData?.networkShares.length ?? 0) > 0;

  const nodeStaticMetaById = useMemo(() => {
    const map = new Map<
      string,
      { chipLabel?: string | null; gpuModel?: string | null }
    >();
    for (const n of snapshot?.nodes ?? []) {
      map.set(n.id, {
        chipLabel: n.staticInfo.chipLabel,
        gpuModel: n.staticInfo.gpuModel,
      });
    }
    return map;
  }, [snapshot]);

  const networkMountingNodeCount = useMemo(() => {
    if (!activeData || activeData.networkShares.length === 0) return 0;
    const ids = new Set<string>();
    for (const share of activeData.networkShares) {
      for (const m of share.mounts) {
        ids.add(m.nodeId);
      }
    }
    return ids.size;
  }, [activeData]);

  const coverageSubtext = useMemo(() => {
    if (!activeData) return '';
    const t = activeData.totals;
    const parts: string[] = [
      `${t.coveredNodes}/${t.totalNodes} ${t.totalNodes === 1 ? 'node' : 'nodes'} covered`,
    ];
    if (isNum(t.localUsedPct)) {
      parts.push(`${Math.round(t.localUsedPct)}% used`);
    }
    if (t.unsupportedNodes > 0) {
      parts.push(`${t.unsupportedNodes} unsupported`);
    }
    if (t.offlineOrStaleNodes > 0) {
      parts.push(`${t.offlineOrStaleNodes} offline/stale`);
    }
    if (t.unavailableNodes > 0) {
      parts.push(`${t.unavailableNodes} unavailable`);
    }
    return parts.join(' · ');
  }, [activeData]);

  const aggregateIoSummary = useMemo(() => {
    if (!activeData) return { headline: DASH, sub: '' };
    const r = activeData.totals.totalReadBytesPerSec;
    const w = activeData.totals.totalWriteBytesPerSec;
    if (!isNum(r) && !isNum(w)) {
      return {
        headline: DASH,
        sub: 'Live disk I/O counters unavailable',
      };
    }
    const combined = (isNum(r) ? r : 0) + (isNum(w) ? w : 0);
    return {
      headline: fmtRateBytes(combined),
      sub: `Read ${fmtRateBytes(r)} · Write ${fmtRateBytes(w)}`,
    };
  }, [activeData]);

  const statusFilterOptions: Array<{
    key: StorageStatusFilter;
    label: string;
    count: number;
  }> = [
    { key: 'all', label: 'All', count: statusCounts.all },
    { key: 'covered', label: 'Covered', count: statusCounts.covered },
    { key: 'attention', label: 'High Usage', count: statusCounts.attention },
    { key: 'offline', label: 'Offline / Stale', count: statusCounts.offline },
    {
      key: 'unsupported',
      label: 'Unsupported / N/A',
      count: statusCounts.unsupported,
    },
  ];

  return (
    <div className="space-y-3">
      {/* Page Header */}
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <h1
            className="inline-flex items-center gap-1.5 text-[15px] font-bold leading-tight tracking-tight"
            style={{ color: 'var(--text-primary)' }}
          >
            <HardDrive className="h-4 w-4" style={{ color: 'var(--accent)' }} />
            <span>Storage</span>
          </h1>
          {vendorFilter !== 'all' && (
            <Pill tone="accent">{getGpuVendorLabel(vendorFilter)}</Pill>
          )}
          {activeData && (
            <span
              className="mono-num text-[11px]"
              style={{ color: 'var(--text-muted)' }}
            >
              Updated {fmtRelativeTime(activeData.generatedAt)}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setManualRefreshSeq((s) => s + 1)}
            disabled={fetchState.loading || fetchState.refreshing}
            className="inline-flex cursor-pointer items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium transition-colors hover:bg-[var(--bg-hover)] disabled:opacity-50"
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            <RefreshCw
              className={`h-3 w-3 ${
                fetchState.loading || fetchState.refreshing
                  ? 'animate-spin'
                  : ''
              }`}
            />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {/* Loading / Error / Main Body */}
      {fetchState.loading && !activeData ? (
        <div className="panel flex min-h-[30vh] flex-col items-center justify-center gap-2 rounded-xl py-12">
          <div
            className="h-5 w-5 animate-spin rounded-full border-2 border-t-transparent"
            style={{
              borderColor: 'var(--accent)',
              borderTopColor: 'transparent',
            }}
          />
          <span className="text-xs" style={{ color: 'var(--text-muted)' }}>
            Loading cluster storage overview…
          </span>
        </div>
      ) : fetchState.error && !activeData ? (
        <div className="panel flex flex-col items-center justify-center gap-2 rounded-xl py-10 text-center">
          <AlertTriangle
            className="h-5 w-5"
            style={{ color: 'var(--status-danger)' }}
          />
          <div
            className="text-xs font-semibold"
            style={{ color: 'var(--text-primary)' }}
          >
            Could not load storage overview
          </div>
          <div
            className="mono-num text-[11px]"
            style={{ color: 'var(--text-muted)' }}
          >
            {fetchState.error}
          </div>
          <button
            type="button"
            onClick={() => setManualRefreshSeq((s) => s + 1)}
            className="mt-1 cursor-pointer rounded-md px-3 py-1 text-xs font-semibold"
            style={{
              backgroundColor: 'var(--accent)',
              color: 'var(--text-inverse)',
            }}
          >
            Retry
          </button>
        </div>
      ) : activeData ? (
        <>
          {/* Non-blocking background refresh error banner */}
          {fetchState.error && (
            <div
              role="status"
              className="flex flex-wrap items-center justify-between gap-2 rounded-xl px-3 py-2 text-[11px]"
              style={{
                backgroundColor: 'var(--status-warning-soft)',
                border:
                  '1px solid color-mix(in srgb, var(--status-warning) 35%, transparent)',
                color: 'var(--status-warning)',
              }}
            >
              <span className="inline-flex items-center gap-1.5">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                <span>
                  Background refresh failed ({fetchState.error}) — showing last
                  received snapshot.
                </span>
              </span>
              <button
                type="button"
                onClick={() => setManualRefreshSeq((s) => s + 1)}
                className="cursor-pointer font-semibold underline"
              >
                Retry
              </button>
            </div>
          )}

          {/* Adaptive Top KPI Strip (3 tiles on local-only clusters; 4th tile ONLY when network shares exist) */}
          <section
            className={`grid grid-cols-1 gap-2 ${
              hasNetworkShares
                ? 'sm:grid-cols-2 lg:grid-cols-4'
                : 'sm:grid-cols-3'
            }`}
            aria-label="Fleet Storage KPIs"
          >
            {/* KPI 1: Fleet Local Free / Total */}
            <div className="panel flex min-w-0 flex-col justify-between overflow-hidden rounded-xl px-3 py-2.5">
              <div className="flex items-center justify-between gap-1.5">
                <span
                  className="text-[10px] font-semibold uppercase leading-tight tracking-wider"
                  style={{ color: 'var(--text-muted)' }}
                >
                  Fleet Local Free / Total
                </span>
                <HardDrive
                  className="h-3.5 w-3.5 shrink-0"
                  style={{ color: 'var(--accent)', opacity: 0.9 }}
                />
              </div>
              <div
                className="mono-num mt-1.5 text-[18px] font-bold leading-none tracking-tight 2xl:text-[20px]"
                style={{ color: 'var(--text-primary)' }}
              >
                {activeData.totals.localAvailBytes !== null &&
                activeData.totals.localTotalBytes !== null ? (
                  <>
                    {fmtStorage(activeData.totals.localAvailBytes)}
                    <span
                      className="text-[12px] font-medium"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      {' '}
                      / {fmtStorage(activeData.totals.localTotalBytes)}
                    </span>
                  </>
                ) : (
                  DASH
                )}
              </div>
              <div className="mt-1.5 space-y-1">
                {isNum(activeData.totals.localUsedPct) && (
                  <MicroBar
                    value={activeData.totals.localUsedPct}
                    max={100}
                    color="var(--status-info)"
                    warnAt={82}
                    dangerAt={92}
                    height={4}
                  />
                )}
                <div
                  className="mono-num break-words text-[10px] leading-snug"
                  style={{ color: 'var(--text-muted)' }}
                >
                  {coverageSubtext}
                </div>
              </div>
            </div>

            {/* KPI 2: Tightest Local Mount Headroom */}
            <div className="panel flex min-w-0 flex-col justify-between overflow-hidden rounded-xl px-3 py-2.5">
              <div className="flex items-center justify-between gap-1.5">
                <span
                  className="text-[10px] font-semibold uppercase leading-tight tracking-wider"
                  style={{ color: 'var(--text-muted)' }}
                >
                  Tightest Local Mount
                </span>
                <Gauge
                  className="h-3.5 w-3.5 shrink-0"
                  style={{
                    color: activeData.totals.tightestMount
                      ? activeData.totals.tightestMount.usedPct >= 92
                        ? 'var(--status-danger)'
                        : activeData.totals.tightestMount.usedPct >= 82
                          ? 'var(--status-warning)'
                          : 'var(--status-info)'
                      : 'var(--text-muted)',
                    opacity: 0.9,
                  }}
                />
              </div>
              {activeData.totals.tightestMount ? (
                (() => {
                  const tm = activeData.totals.tightestMount;
                  const freePct = Math.max(0, 100 - tm.usedPct);
                  return (
                    <>
                      <div className="mono-num mt-1.5 flex items-baseline gap-1.5">
                        <span
                          className="text-[18px] font-bold leading-none tracking-tight 2xl:text-[20px]"
                          style={{ color: usageColor(tm.usedPct) }}
                        >
                          {fmtStorage(tm.availBytes)} free
                        </span>
                        <span
                          className="text-[11px] font-medium"
                          style={{ color: 'var(--text-muted)' }}
                        >
                          ({Math.round(freePct)}% left)
                        </span>
                      </div>
                      <div className="mt-1.5 space-y-1">
                        <MicroBar
                          value={tm.usedPct}
                          max={100}
                          color="var(--status-info)"
                          warnAt={82}
                          dangerAt={92}
                          height={4}
                        />
                        <div className="mono-num flex items-center justify-between gap-1.5 text-[10px] leading-snug">
                          <Link
                            to={`/node/${encodeURIComponent(tm.nodeId)}`}
                            className="group inline-flex min-w-0 items-center gap-0.5 font-medium hover:underline"
                            style={{ color: 'var(--accent)' }}
                            title={`${tm.nodeName} · ${tm.mount}${tm.fsType ? ` (${tm.fsType})` : ''}`}
                          >
                            <span className="truncate">
                              {tm.nodeName} · {tm.mount}
                            </span>
                            <ArrowUpRight className="h-2.5 w-2.5 shrink-0 opacity-75 group-hover:opacity-100" />
                          </Link>
                          <span
                            className="shrink-0 font-semibold"
                            style={{ color: usageColor(tm.usedPct) }}
                          >
                            {Math.round(tm.usedPct)}%
                          </span>
                        </div>
                      </div>
                    </>
                  );
                })()
              ) : (
                <>
                  <div
                    className="mono-num mt-1.5 text-[18px] font-bold leading-none tracking-tight 2xl:text-[20px]"
                    style={{ color: 'var(--text-primary)' }}
                  >
                    {DASH}
                  </div>
                  <div
                    className="mono-num mt-1.5 text-[10px] leading-snug"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    No local mounts reported
                  </div>
                </>
              )}
            </div>

            {/* KPI 3: Aggregate Live Disk I/O */}
            <div className="panel flex min-w-0 flex-col justify-between overflow-hidden rounded-xl px-3 py-2.5">
              <div className="flex items-center justify-between gap-1.5">
                <span
                  className="text-[10px] font-semibold uppercase leading-tight tracking-wider"
                  style={{ color: 'var(--text-muted)' }}
                >
                  Aggregate Disk I/O
                </span>
                <Activity
                  className="h-3.5 w-3.5 shrink-0"
                  style={{ color: 'var(--status-cyan)', opacity: 0.9 }}
                />
              </div>
              <div
                className="mono-num mt-1.5 text-[18px] font-bold leading-none tracking-tight 2xl:text-[20px]"
                style={{ color: 'var(--text-primary)' }}
              >
                {aggregateIoSummary.headline}
              </div>
              <div
                className="mono-num mt-1.5 break-words text-[10px] leading-snug"
                style={{ color: 'var(--text-muted)' }}
              >
                {aggregateIoSummary.sub}
              </div>
            </div>

            {/* KPI 4: Detected Network Shares — ONLY rendered when networkShares.length > 0 */}
            {hasNetworkShares && (
              <div className="panel flex min-w-0 flex-col justify-between overflow-hidden rounded-xl px-3 py-2.5">
                <div className="flex items-center justify-between gap-1.5">
                  <span
                    className="text-[10px] font-semibold uppercase leading-tight tracking-wider"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    Detected Network Shares
                  </span>
                  <Network
                    className="h-3.5 w-3.5 shrink-0"
                    style={{ color: 'var(--status-violet)', opacity: 0.9 }}
                  />
                </div>
                <div
                  className="mono-num mt-1.5 text-[18px] font-bold leading-none tracking-tight 2xl:text-[20px]"
                  style={{ color: 'var(--text-primary)' }}
                >
                  {activeData.networkShares.length}{' '}
                  <span
                    className="text-[12px] font-medium"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    {activeData.networkShares.length === 1 ? 'share' : 'shares'}
                  </span>
                </div>
                <div
                  className="mono-num mt-1.5 break-words text-[10px] leading-snug"
                  style={{ color: 'var(--text-muted)' }}
                >
                  {activeData.networkAggregateBytes !== null
                    ? `${fmtStorage(activeData.networkAggregateBytes.availBytes)} free / ${fmtStorage(activeData.networkAggregateBytes.totalBytes)} (${Math.round(activeData.networkAggregateBytes.usedPct)}% used)`
                    : `Mounted across ${networkMountingNodeCount} ${networkMountingNodeCount === 1 ? 'node' : 'nodes'} · separate from local totals`}
                </div>
              </div>
            )}
          </section>

          {/* Primary Section: Per-Server Local Storage */}
          <section
            className="space-y-2.5"
            aria-label="Per-Server Local Storage"
          >
            {/* Filter / Search / Sort Controls */}
            <div className="panel flex flex-wrap items-center justify-between gap-2 rounded-xl px-3 py-2">
              <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
                {/* Search input */}
                <div
                  className="flex min-w-[180px] flex-1 items-center gap-1.5 rounded-lg px-2 py-1 sm:max-w-[260px]"
                  style={{
                    backgroundColor: 'var(--bg-inset)',
                    border: '1px solid var(--border-subtle)',
                  }}
                >
                  <Search
                    className="h-3.5 w-3.5 shrink-0"
                    style={{ color: 'var(--text-muted)' }}
                  />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Filter server, mount, fs…"
                    aria-label="Filter servers and local mounts"
                    className="w-full bg-transparent text-[11.5px] outline-none placeholder:text-[var(--text-muted)]"
                    style={{ color: 'var(--text-primary)' }}
                  />
                  {searchQuery && (
                    <button
                      type="button"
                      onClick={() => setSearchQuery('')}
                      aria-label="Clear storage search"
                      className="cursor-pointer rounded p-0.5 hover:bg-[var(--bg-hover)]"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      <X className="h-3 w-3" />
                    </button>
                  )}
                </div>

                {/* Status filter pills */}
                <div
                  className="inline-flex flex-wrap items-center gap-0.5 rounded-lg p-0.5"
                  style={{
                    backgroundColor: 'var(--bg-inset)',
                    border: '1px solid var(--border-subtle)',
                  }}
                  role="group"
                  aria-label="Filter servers by storage status"
                >
                  {statusFilterOptions.map((opt) => {
                    const active = statusFilter === opt.key;
                    return (
                      <button
                        key={opt.key}
                        type="button"
                        onClick={() => setStatusFilter(opt.key)}
                        aria-pressed={active}
                        className="inline-flex cursor-pointer items-center gap-1 rounded-md px-2 py-0.5 text-[10.5px] font-medium transition-colors"
                        style={
                          active
                            ? {
                                backgroundColor: 'var(--accent-soft)',
                                color: 'var(--accent)',
                                boxShadow:
                                  'inset 0 0 0 1px var(--accent-border)',
                              }
                            : { color: 'var(--text-secondary)' }
                        }
                      >
                        <span>{opt.label}</span>
                        <span className="mono-num text-[9.5px] opacity-75">
                          {opt.count}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Sort dropdown */}
              <label className="inline-flex shrink-0 items-center gap-1.5 text-[11px]">
                <span style={{ color: 'var(--text-muted)' }}>Sort:</span>
                <select
                  value={sortBy}
                  onChange={(e) => setSortBy(e.target.value as StorageSortKey)}
                  aria-label="Sort servers by"
                  className="cursor-pointer rounded-lg px-2 py-1 text-[11px] font-medium outline-none"
                  style={{
                    backgroundColor: 'var(--bg-inset)',
                    color: 'var(--text-primary)',
                    border: '1px solid var(--border-subtle)',
                  }}
                >
                  <option value="usedPct">Highest % used</option>
                  <option value="leastFree">Least free space</option>
                  <option value="mostFree">Most free space</option>
                  <option value="name">Node name</option>
                  <option value="diskIo">Disk I/O</option>
                </select>
              </label>
            </div>

            {/* Per-Server Local Storage Grid */}
            {activeData.nodes.length === 0 ? (
              <div className="panel rounded-xl px-4 py-10 text-center">
                {vendorFilter !== 'all' ? (
                  <>
                    <div
                      className="text-xs font-semibold"
                      style={{ color: 'var(--text-primary)' }}
                    >
                      No {getGpuVendorLabel(vendorFilter)} nodes in fleet
                    </div>
                    <button
                      type="button"
                      onClick={() => setVendorFilter('all')}
                      className="mt-2 inline-flex cursor-pointer items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-semibold"
                      style={{
                        backgroundColor: 'var(--accent-soft)',
                        color: 'var(--accent)',
                        border: '1px solid var(--accent-border)',
                      }}
                    >
                      Show all vendors
                    </button>
                  </>
                ) : (
                  <>
                    <div
                      className="text-xs font-semibold"
                      style={{ color: 'var(--text-primary)' }}
                    >
                      No nodes configured
                    </div>
                    <p
                      className="mt-1 text-[11px]"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      Add cluster nodes in{' '}
                      <Link
                        to="/fleet/manage"
                        className="underline"
                        style={{ color: 'var(--accent)' }}
                      >
                        Fleet Management
                      </Link>{' '}
                      to inspect local storage.
                    </p>
                  </>
                )}
              </div>
            ) : filteredNodes.length === 0 ? (
              <div className="panel rounded-xl px-4 py-8 text-center">
                <div
                  className="text-xs font-medium"
                  style={{ color: 'var(--text-secondary)' }}
                >
                  No servers match the active filter.
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setSearchQuery('');
                    setStatusFilter('all');
                  }}
                  className="mt-2 cursor-pointer rounded-md px-2.5 py-1 text-[11px] font-medium"
                  style={{
                    backgroundColor: 'var(--bg-elevated)',
                    color: 'var(--text-primary)',
                    border: '1px solid var(--border-subtle)',
                  }}
                >
                  Reset filters
                </button>
              </div>
            ) : (
              <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
                {filteredNodes.map((node) => {
                  const staticMeta = nodeStaticMetaById.get(node.nodeId);
                  return (
                    <ServerLocalStorageCard
                      key={node.nodeId}
                      node={node}
                      chipLabel={staticMeta?.chipLabel}
                      gpuModel={staticMeta?.gpuModel}
                    />
                  );
                })}
              </div>
            )}
          </section>

          {/* Optional Detected Network / NAS Shares Section — HIDDEN COMPLETELY when networkShares.length === 0 */}
          {hasNetworkShares && (
            <section
              id="network-shares"
              className="panel space-y-3 rounded-xl p-3.5"
              aria-label="Detected Network Shares"
            >
              <PanelHeader
                title="Detected Network Shares"
                subtitle="Auto-detected remote mounts — kept separate from local storage totals"
                icon={<Network className="h-3.5 w-3.5" />}
                right={
                  <Pill tone="violet">
                    {activeData.networkShares.length}{' '}
                    {activeData.networkShares.length === 1 ? 'share' : 'shares'}
                  </Pill>
                }
              />

              {activeData.networkShares.length > 1 &&
                activeData.networkAggregateBytes === null && (
                  <div
                    className="flex items-start gap-1.5 rounded-lg px-2.5 py-2 text-[11px]"
                    style={{
                      backgroundColor: 'var(--bg-inset)',
                      border: '1px solid var(--border-subtle)',
                      color: 'var(--text-muted)',
                    }}
                  >
                    <Info
                      className="mt-0.5 h-3.5 w-3.5 shrink-0"
                      style={{ color: 'var(--status-violet)' }}
                    />
                    <span>
                      Multiple network shares detected. Pooled fleet capacity is
                      not summed across distinct shares because separate exports
                      may share the same underlying storage pool.
                    </span>
                  </div>
                )}

              <div className="grid grid-cols-1 gap-2.5 lg:grid-cols-2">
                {activeData.networkShares.map((share) => (
                  <NetworkShareCard key={share.id} share={share} />
                ))}
              </div>
            </section>
          )}
        </>
      ) : null}
    </div>
  );
}

/* ============================================================================
   SUB-COMPONENTS
   ============================================================================ */

function ServerLocalStorageCard({
  node,
  chipLabel,
  gpuModel,
}: {
  node: NodeStorageOverview;
  chipLabel?: string | null;
  gpuModel?: string | null;
}) {
  const badge = storageStateBadge(node.storageState);
  const isOfflineOrStale =
    node.storageState === 'offline' || node.storageState === 'stale';
  const hasIo = isNum(node.readBytesPerSec) || isNum(node.writeBytesPerSec);
  const hasIops = isNum(node.readIops) || isNum(node.writeIops);
  const iopsTitle = hasIops
    ? `IOPS: R ${isNum(node.readIops) ? Math.round(node.readIops) : DASH} · W ${isNum(node.writeIops) ? Math.round(node.writeIops) : DASH}`
    : undefined;

  return (
    <article
      className="panel flex flex-col justify-between gap-2.5 rounded-xl p-3"
      style={
        node.diskAlerts.some((a) => a.severity === 'critical')
          ? { borderColor: 'rgba(239, 68, 68, 0.4)' }
          : undefined
      }
    >
      {/* Card Header */}
      <div className="space-y-1.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-1.5">
            <StatusDot
              status={statusDotForNode(node)}
              pulse={node.storageState === 'ok' || node.storageState === 'partial'}
              size="xs"
            />
            <Link
              to={`/node/${encodeURIComponent(node.nodeId)}`}
              className="group inline-flex min-w-0 items-center gap-0.5 text-[13px] font-semibold tracking-tight hover:underline"
              style={{ color: 'var(--text-primary)' }}
              title={node.nodeName}
            >
              <span className="truncate">{node.nodeName}</span>
              <ArrowUpRight
                className="h-3 w-3 shrink-0 opacity-0 transition-opacity group-hover:opacity-100"
                style={{ color: 'var(--accent)' }}
              />
            </Link>
            <PlatformBadge
              platform={node.platform}
              chipLabel={chipLabel}
              gpuModel={gpuModel}
              compact
            />
            {badge && <Pill tone={badge.tone}>{badge.label}</Pill>}
          </div>

          {node.localAvailBytes !== null &&
          node.localTotalBytes !== null &&
          isNum(node.localUsedPct) ? (
            <div className="mono-num flex shrink-0 items-baseline gap-1.5 text-[11px]">
              <span style={{ color: 'var(--text-secondary)' }}>
                <strong style={{ color: 'var(--text-primary)' }}>
                  {fmtStorage(node.localAvailBytes)}
                </strong>{' '}
                free / {fmtStorage(node.localTotalBytes)}
              </span>
              <span
                className="font-semibold"
                style={{ color: usageColor(node.localUsedPct) }}
              >
                {Math.round(node.localUsedPct)}%
              </span>
            </div>
          ) : (
            <span
              className="mono-num text-[11px]"
              style={{ color: 'var(--text-muted)' }}
            >
              {DASH}
            </span>
          )}
        </div>

        {/* Meta Strip: Disk I/O + NVMe Max Temp + Observed Age */}
        <div
          className="mono-num flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-[10.5px]"
          style={{ color: 'var(--text-muted)' }}
        >
          <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5">
            <span
              className="inline-flex items-center gap-1"
              title={iopsTitle}
            >
              <Activity className="h-3 w-3 shrink-0" />
              {hasIo ? (
                <span>
                  R{' '}
                  <strong style={{ color: 'var(--text-secondary)' }}>
                    {fmtRateBytes(node.readBytesPerSec)}
                  </strong>{' '}
                  · W{' '}
                  <strong style={{ color: 'var(--text-secondary)' }}>
                    {fmtRateBytes(node.writeBytesPerSec)}
                  </strong>
                </span>
              ) : (
                <span>I/O {DASH}</span>
              )}
            </span>

            {isNum(node.maxNvmeTempC) && (
              <span
                className="inline-flex items-center gap-0.5 font-medium"
                style={{
                  color:
                    node.maxNvmeTempC >= 80
                      ? 'var(--status-danger)'
                      : node.maxNvmeTempC >= 70
                        ? 'var(--status-warning)'
                        : 'var(--text-secondary)',
                }}
              >
                <Thermometer className="h-3 w-3 shrink-0" />
                <span>NVMe {fmtTemp(node.maxNvmeTempC)}</span>
              </span>
            )}
          </div>

          {node.localObservedAt !== null && (
            <span>observed {fmtRelativeTime(node.localObservedAt)}</span>
          )}
        </div>

        {/* Disk Alerts */}
        {node.diskAlerts.length > 0 && (
          <div className="flex flex-wrap gap-1 pt-0.5">
            {node.diskAlerts.map((alert) => (
              <AlertChip
                key={alert.id}
                severity={alert.severity}
                label={alert.title}
                title={alert.detail}
              />
            ))}
          </div>
        )}
      </div>

      {/* Local Mounts List or Honest Empty/Unsupported/Offline State */}
      {node.localVolumes.length > 0 ? (
        <div
          className={`space-y-2 ${
            isOfflineOrStale ? 'opacity-60 saturate-50' : ''
          }`}
        >
          {isOfflineOrStale && (
            <div
              className="rounded-md px-2 py-1 text-[10.5px]"
              style={{
                backgroundColor:
                  node.storageState === 'offline'
                    ? 'var(--status-danger-soft)'
                    : 'var(--status-warning-soft)',
                color:
                  node.storageState === 'offline'
                    ? 'var(--status-danger)'
                    : 'var(--status-warning)',
              }}
            >
              {node.storageState === 'offline'
                ? 'Offline — displaying last cached local mounts (excluded from fleet totals).'
                : 'Stale telemetry — displaying last cached local mounts (excluded from fleet totals).'}
            </div>
          )}

          {node.localVolumes.map((vol) => (
            <LocalMountRow
              key={`${vol.mount}:${vol.fsId ?? vol.device}`}
              vol={vol}
              isPrimary={
                node.localVolumes.length > 1 && node.primaryMount === vol.mount
              }
            />
          ))}
        </div>
      ) : (
        <div
          className="rounded-lg px-2.5 py-2 text-[11px]"
          style={{
            backgroundColor: 'var(--bg-inset)',
            border: '1px dashed var(--border-subtle)',
            color: 'var(--text-muted)',
          }}
        >
          {node.storageState === 'unsupported'
            ? 'Unsupported (HTTP-only) — host storage metrics are not available over HTTP API polling.'
            : node.storageState === 'offline'
              ? 'Offline — node is currently unreachable.'
              : node.storageState === 'stale'
                ? 'Stale — awaiting fresh local storage telemetry.'
                : 'Unavailable — no local storage volumes reported.'}
        </div>
      )}
    </article>
  );
}

function LocalMountRow({
  vol,
  isPrimary,
}: {
  vol: StorageVolume;
  isPrimary: boolean;
}) {
  return (
    <div
      className="rounded-lg px-2.5 py-2"
      style={{
        backgroundColor: 'var(--bg-inset)',
        border: '1px solid var(--border-subtle)',
      }}
    >
      <div className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-0.5 text-[11px]">
        <div className="flex min-w-0 flex-wrap items-center gap-1.5">
          <span
            className="mono-num truncate font-semibold"
            style={{ color: 'var(--text-primary)' }}
            title={`${vol.mount} (${vol.device})`}
          >
            {vol.mount}
          </span>
          {vol.fsType && <Pill>{vol.fsType}</Pill>}
          {isPrimary && <Pill tone="accent">primary</Pill>}
          <span
            className="mono-num truncate text-[10px]"
            style={{ color: 'var(--text-muted)' }}
            title={vol.device}
          >
            {vol.device}
          </span>
        </div>

        <div
          className="mono-num shrink-0 text-[10.5px]"
          style={{ color: 'var(--text-secondary)' }}
        >
          <span style={{ color: 'var(--text-primary)' }}>
            {fmtStorage(vol.availBytes)} free
          </span>{' '}
          · {fmtStorage(vol.usedBytes)} / {fmtStorage(vol.totalBytes)}{' '}
          <strong style={{ color: usageColor(vol.usedPct) }}>
            ({Math.round(vol.usedPct)}%)
          </strong>
        </div>
      </div>

      <MicroBar
        value={vol.usedPct}
        max={100}
        color="var(--status-info)"
        warnAt={82}
        dangerAt={92}
        height={5}
        className="mt-1.5"
      />
    </div>
  );
}

function NetworkShareCard({ share }: { share: DetectedNetworkShareSummary }) {
  return (
    <div
      className="space-y-2 rounded-lg p-3"
      style={{
        backgroundColor: 'var(--bg-inset)',
        border: '1px solid var(--border-subtle)',
      }}
    >
      <div className="flex flex-wrap items-center justify-between gap-1.5">
        <div className="flex min-w-0 items-center gap-1.5">
          <span
            className="mono-num truncate text-xs font-semibold"
            style={{ color: 'var(--text-primary)' }}
            title={share.label}
          >
            {share.label}
          </span>
          {share.fsType && <Pill tone="violet">{share.fsType}</Pill>}
        </div>
        <Pill>
          {share.nodeCount} {share.nodeCount === 1 ? 'node' : 'nodes'}
        </Pill>
      </div>

      {share.aggregateBytes !== null ? (
        <div className="space-y-1">
          <div
            className="mono-num flex flex-wrap items-baseline justify-between gap-1.5 text-[10.5px]"
            style={{ color: 'var(--text-secondary)' }}
          >
            <span>
              <strong style={{ color: 'var(--text-primary)' }}>
                {fmtStorage(share.aggregateBytes.availBytes)} free
              </strong>{' '}
              · {fmtStorage(share.aggregateBytes.usedBytes)} /{' '}
              {fmtStorage(share.aggregateBytes.totalBytes)}
            </span>
            <strong style={{ color: usageColor(share.aggregateBytes.usedPct) }}>
              {Math.round(share.aggregateBytes.usedPct)}%
            </strong>
          </div>
          <MicroBar
            value={share.aggregateBytes.usedPct}
            max={100}
            color="var(--status-violet)"
            warnAt={82}
            dangerAt={92}
            height={5}
          />
        </div>
      ) : (
        <div
          className="flex items-start gap-1.5 rounded-md px-2 py-1.5 text-[10.5px]"
          style={{
            backgroundColor: 'var(--bg-surface)',
            border: '1px solid var(--border-subtle)',
            color: 'var(--text-muted)',
          }}
        >
          <Info
            className="mt-0.5 h-3 w-3 shrink-0"
            style={{ color: 'var(--status-warning)' }}
          />
          <span>
            {share.aggregateAmbiguousReason ||
              'Shared pool capacity is unavailable or ambiguous across mounting nodes.'}
          </span>
        </div>
      )}

      {/* Mounting Nodes */}
      <div
        className="space-y-1 border-t pt-2"
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        <div
          className="text-[9.5px] font-semibold uppercase tracking-wider"
          style={{ color: 'var(--text-muted)' }}
        >
          Mounting Nodes
        </div>
        <div className="space-y-1">
          {share.mounts.map((m) => (
            <div
              key={`${m.nodeId}:${m.mount}`}
              className="mono-num flex flex-wrap items-center justify-between gap-2 text-[10.5px]"
            >
              <div className="flex min-w-0 items-center gap-1.5">
                <Link
                  to={`/node/${encodeURIComponent(m.nodeId)}`}
                  className="shrink-0 font-semibold hover:underline"
                  style={{ color: 'var(--accent)' }}
                >
                  {m.nodeName}
                </Link>
                <span
                  className="truncate"
                  style={{ color: 'var(--text-muted)' }}
                  title={m.mount}
                >
                  {m.mount}
                </span>
              </div>
              <span
                className="shrink-0"
                style={{ color: 'var(--text-secondary)' }}
              >
                {fmtStorage(m.usedBytes)} / {fmtStorage(m.totalBytes)} (
                {Math.round(m.usedPct)}%)
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
