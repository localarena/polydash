import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  BatteryCharging,
  Cpu,
  Flame,
  HardDrive,
  LayoutGrid,
  LogOut,
  Menu,
  Monitor,
  Network,
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
  Scale,
  Search,
  Server,
  ShieldCheck,
  SlidersHorizontal,
  Trophy,
  X,
  Zap,
} from 'lucide-react';
import type { NodeSnapshot, PlatformType } from '@shared/types';
import { APP_VERSION } from '@shared/version';
import { fmtCompactTokens, fmtRelativeTime, fmtTps, isNum, platformShortLabel } from '@/lib/format';
import { getGpuLoadState } from '@/lib/gpuState';
import { Link, matchNodeRoute, useLocation } from '@/lib/router';
import { THEMES, useTheme } from '@/lib/theme';
import { isNodeInitializing, useClusterData } from '@/lib/useClusterData';
import { getGpuVendorLabel, type GpuVendorFilter } from '@/lib/vendorFilter';
import { AddNodeModal } from './AddNodeModal';
import { CommandPalette } from './CommandPalette';
import { StatusDot } from './ui/Badges';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutGrid },
  { to: '/engines', label: 'Engines', icon: Cpu },
  { to: '/tokens', label: 'Tokens', icon: Flame },
  { to: '/efficiency', label: 'Efficiency', icon: Zap },
  { to: '/energy', label: 'Energy', icon: BatteryCharging },
  { to: '/storage', label: 'Storage', icon: HardDrive },
  { to: '/compare', label: 'Compare', icon: Scale },
  { to: '/missions', label: 'Missions', icon: Trophy },
  { to: '/topology', label: 'Topology', icon: Network },
  { to: '/activity', label: 'Activity', icon: Activity },
  { to: '/kiosk', label: 'Kiosk', icon: Monitor },
];

const PLATFORM_GROUPS: { platform: PlatformType; title: string }[] = [
  { platform: 'dgx-spark', title: 'DGX Sparks' },
  { platform: 'apple-silicon', title: 'Apple Silicon' },
  { platform: 'linux-gpu', title: 'Linux GPU' },
  { platform: 'lucebox', title: 'LuceBox' },
  { platform: 'http-endpoint', title: 'HTTP Endpoints' },
];

function nodeSidebarSublabel(
  node: NodeSnapshot,
  stale: boolean,
): { text: string; color: string } {
  if (isNodeInitializing(node)) {
    return { text: 'INITIALIZING', color: 'var(--status-info)' };
  }
  if (node.status === 'offline') {
    return { text: 'OFFLINE', color: 'var(--status-danger)' };
  }
  if (stale) {
    return { text: 'STALE', color: 'var(--status-warning)' };
  }
  if (node.status === 'sleeping') {
    return { text: 'SLEEPING', color: 'var(--status-info)' };
  }
  if (node.role === 'follower') {
    return { text: `TP=${node.tpSize ?? 2} FOLLOWER`, color: 'var(--status-info)' };
  }
  const activeDecode = node.engines.reduce((sum, e) => sum + (e.decodeTps ?? 0), 0);
  if (activeDecode > 0.1) {
    return { text: `${fmtTps(activeDecode)} tok/s`, color: 'var(--accent)' };
  }
  const primary = node.engines.find((e) => e.role !== 'sidecar');
  if (node.status === 'degraded' && primary?.extra?.authRequired === true) {
    const code = primary.extra?.authStatusCode ?? primary.extra?.httpStatus;
    if (code === 403 || primary.extra?.authStatus === 'forbidden') {
      return { text: 'AUTH 403', color: 'var(--status-warning)' };
    }
    if (code === 401 || primary.extra?.authStatus === 'unauthorized') {
      return { text: 'AUTH 401', color: 'var(--status-warning)' };
    }
  }
  if (primary?.model) {
    return {
      text: primary.slots.running && primary.slots.running > 0 ? `${primary.slots.running} active` : 'READY',
      color: 'var(--status-success)',
    };
  }
  if (node.platform === 'lucebox' || node.platform === 'http-endpoint') {
    return node.status === 'degraded'
      ? { text: 'DEGRADED', color: 'var(--status-warning)' }
      : { text: 'HTTP API', color: node.platform === 'http-endpoint' ? 'var(--status-cyan)' : 'var(--accent)' };
  }
  return { text: 'IDLE', color: 'var(--text-muted)' };
}

export const OPEN_ADD_NODE_EVENT = 'polydash:open-add-node';

export function requestOpenAddNodeModal(): void {
  window.dispatchEvent(new CustomEvent(OPEN_ADD_NODE_EVENT));
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = useLocation();
  const {
    snapshot,
    rawSnapshot,
    vendorFilter,
    setVendorFilter,
    availableVendors,
    connection,
    lastReceivedAt,
    isStale,
    isNodeStale,
    isNodeFreshOnline,
    authStatus,
    signOut,
  } = useClusterData();
  const { theme, setTheme } = useTheme();
  const [signingOut, setSigningOut] = useState(false);

  const isSessionAuthenticated = authStatus?.authenticated === true;
  const sessionRoleLabel =
    authStatus?.role === 'admin'
      ? 'Admin'
      : authStatus?.role === 'read'
        ? 'Read-only'
        : null;

  const handleSignOut = async () => {
    if (signingOut) return;
    setSigningOut(true);
    try {
      await signOut();
    } finally {
      setSigningOut(false);
    }
  };

  const [collapsed, setCollapsed] = useState<boolean>(() => {
    try {
      const saved = localStorage.getItem('polydash-sidebar-collapsed');
      return saved === '1';
    } catch {
      return false;
    }
  });
  const [mobileOpen, setMobileOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [addNodeOpen, setAddNodeOpen] = useState(false);

  const isKiosk = pathname === '/kiosk';
  const isFleetManage = pathname === '/fleet/manage' || pathname === '/nodes';
  const activeNodeId = matchNodeRoute(pathname);

  useEffect(() => {
    try {
      localStorage.setItem('polydash-sidebar-collapsed', collapsed ? '1' : '0');
    } catch {
      // ignore
    }
  }, [collapsed]);

  // Global keyboard shortcuts: ⌘K / Ctrl+K (palette), ⌘B / Ctrl+B (sidebar)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (document.querySelector('dialog[open], [aria-modal="true"]')) {
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((prev) => !prev);
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'b') {
        e.preventDefault();
        setCollapsed((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // Close mobile drawer on route change
  useEffect(() => {
    setMobileOpen(false);
  }, [pathname]);

  // Listen for empty-state / page CTA requests to open AddNodeModal
  useEffect(() => {
    const onOpenAdd = () => setAddNodeOpen(true);
    window.addEventListener(OPEN_ADD_NODE_EVENT, onOpenAdd);
    return () => window.removeEventListener(OPEN_ADD_NODE_EVENT, onOpenAdd);
  }, []);

  const groupedNodes = useMemo(() => {
    const nodes = snapshot?.nodes ?? [];
    return PLATFORM_GROUPS.map((g) => ({
      ...g,
      nodes: nodes.filter((n) => n.platform === g.platform),
    })).filter((g) => g.nodes.length > 0);
  }, [snapshot]);

  const showVendorFilter = availableVendors.length >= 2 || vendorFilter !== 'all';

  const vendorFilterOptions = useMemo<
    Array<{
      value: GpuVendorFilter;
      label: string;
      shortLabel: string;
      count: number;
      onlineCount: number;
    }>
  >(() => {
    const allCount = rawSnapshot?.nodes.length ?? 0;
    const allOnline = rawSnapshot?.summary.nodesOnline ?? 0;
    const list: Array<{
      value: GpuVendorFilter;
      label: string;
      shortLabel: string;
      count: number;
      onlineCount: number;
    }> = [
      {
        value: 'all',
        label: 'All',
        shortLabel: 'ALL',
        count: allCount,
        onlineCount: allOnline,
      },
    ];
    const shortMap: Record<Exclude<GpuVendorFilter, 'all'>, string> = {
      nvidia: 'NV',
      apple: 'APL',
      amd: 'AMD',
    };
    const seen = new Set<string>();
    for (const v of availableVendors) {
      seen.add(v.vendor);
      list.push({
        value: v.vendor,
        label: v.label,
        shortLabel: shortMap[v.vendor],
        count: v.count,
        onlineCount: v.onlineCount,
      });
    }
    if (vendorFilter !== 'all' && !seen.has(vendorFilter)) {
      list.push({
        value: vendorFilter,
        label: getGpuVendorLabel(vendorFilter),
        shortLabel: shortMap[vendorFilter],
        count: 0,
        onlineCount: 0,
      });
    }
    return list;
  }, [availableVendors, rawSnapshot, vendorFilter]);

  const cycleVendorFilter = () => {
    const values = vendorFilterOptions.map((o) => o.value);
    if (values.length <= 1) return;
    const idx = values.indexOf(vendorFilter);
    setVendorFilter(values[(idx + 1) % values.length]);
  };

  const activeVendorOption =
    vendorFilterOptions.find((o) => o.value === vendorFilter) ?? vendorFilterOptions[0];

  const alertTotal =
    (snapshot?.summary.alertCounts.critical ?? 0) +
    (snapshot?.summary.alertCounts.warning ?? 0);

  const serverVersion = snapshot?.version?.trim() || null;
  const displayVersion = serverVersion || APP_VERSION;
  const versionDiverged = serverVersion !== null && serverVersion !== APP_VERSION;
  const versionTooltip = versionDiverged
    ? `Server v${serverVersion} · UI v${APP_VERSION} (reload recommended)`
    : `polydash v${displayVersion}`;

  if (isKiosk) {
    return (
      <div className="min-h-screen" style={{ backgroundColor: 'var(--bg-base)' }}>
        {children}
        <CommandPalette
          open={paletteOpen}
          onClose={() => setPaletteOpen(false)}
          onToggleSidebar={() => setCollapsed((c) => !c)}
        />
      </div>
    );
  }

  const sidebarContent = (isCompact: boolean) => (
    <div className="flex h-full flex-col justify-between overflow-hidden">
      {/* Top: Brand + Nav + Fleet List */}
      <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
        {/* Brand Header */}
        <div
          className="flex h-13 shrink-0 items-center justify-between border-b px-3"
          style={{ borderColor: 'var(--border-subtle)' }}
        >
          <Link
            to="/"
            className="flex min-w-0 items-center gap-2.5"
            title={isCompact ? versionTooltip : undefined}
          >
            <div
              className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md"
              style={{
                backgroundColor: 'var(--accent-soft)',
                border: '1px solid var(--accent-border)',
              }}
            >
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <rect x="3" y="10" width="4" height="11" rx="1" fill="var(--accent)" />
                <rect x="10" y="6" width="4" height="15" rx="1" fill="var(--accent)" opacity="0.85" />
                <rect x="17" y="3" width="4" height="18" rx="1" fill="var(--accent)" />
              </svg>
            </div>
            {!isCompact && (
              <div className="min-w-0">
                <div className="flex items-center gap-1.5">
                  <span
                    className="truncate text-sm font-bold tracking-tight"
                    style={{ color: 'var(--text-primary)' }}
                  >
                    polydash
                  </span>
                  <span
                    className="mono-num shrink-0 rounded px-1 py-px text-[9.5px] font-medium"
                    style={{
                      backgroundColor: versionDiverged
                        ? 'var(--status-warning-soft)'
                        : 'var(--bg-inset)',
                      color: versionDiverged
                        ? 'var(--status-warning)'
                        : 'var(--text-muted)',
                      border: versionDiverged
                        ? '1px solid var(--status-warning)'
                        : '1px solid var(--border-subtle)',
                    }}
                    title={versionTooltip}
                  >
                    v{displayVersion}
                  </span>
                  {snapshot && (
                    <span
                      className="mono-num shrink-0 rounded px-1 py-px text-[9.5px] font-semibold"
                      style={{
                        backgroundColor:
                          vendorFilter !== 'all'
                            ? 'var(--accent-soft)'
                            : 'var(--bg-elevated)',
                        color:
                          vendorFilter !== 'all'
                            ? 'var(--accent)'
                            : 'var(--text-secondary)',
                      }}
                      title={
                        vendorFilter !== 'all'
                          ? `${getGpuVendorLabel(vendorFilter)} filter active (${snapshot.summary.nodesOnline}/${snapshot.summary.nodesTotal} online · ${rawSnapshot?.nodes.length ?? 0} total in fleet)`
                          : `${snapshot.summary.nodesOnline}/${snapshot.summary.nodesTotal} nodes online`
                      }
                    >
                      {snapshot.summary.nodesOnline}/{snapshot.summary.nodesTotal}
                    </span>
                  )}
                </div>
                <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
                  AI Cluster Telemetry
                </div>
              </div>
            )}
          </Link>

          <button
            type="button"
            onClick={() => setCollapsed((c) => !c)}
            title={isCompact ? 'Expand sidebar (⌘B)' : 'Collapse sidebar (⌘B)'}
            className="hidden h-7 w-7 items-center justify-center rounded-md transition-colors hover:bg-[var(--bg-hover)] lg:inline-flex"
            style={{ color: 'var(--text-muted)' }}
          >
            {isCompact ? (
              <PanelLeftOpen className="h-4 w-4" />
            ) : (
              <PanelLeftClose className="h-4 w-4" />
            )}
          </button>

          <button
            type="button"
            onClick={() => setMobileOpen(false)}
            className="inline-flex h-7 w-7 items-center justify-center rounded-md lg:hidden"
            style={{ color: 'var(--text-muted)' }}
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Quick Search Trigger (⌘K) */}
        {!isCompact ? (
          <div className="px-2.5 pt-2.5">
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              className="flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 text-xs transition-colors hover:bg-[var(--bg-hover)]"
              style={{
                backgroundColor: 'var(--bg-inset)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--text-muted)',
              }}
            >
              <span className="flex items-center gap-2">
                <Search className="h-3.5 w-3.5" />
                <span>Jump to node…</span>
              </span>
              <kbd
                className="mono-num rounded px-1 py-px text-[10px]"
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  color: 'var(--text-secondary)',
                }}
              >
                ⌘K
              </kbd>
            </button>
          </div>
        ) : (
          <div className="flex justify-center pt-2.5">
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              title="Command Palette (⌘K)"
              className="flex h-8 w-8 items-center justify-center rounded-lg transition-colors hover:bg-[var(--bg-hover)]"
              style={{
                backgroundColor: 'var(--bg-inset)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--text-muted)',
              }}
            >
              <Search className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {/* Primary Navigation */}
        <nav className="mt-2.5 space-y-0.5 px-2" aria-label="Primary">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active =
              item.to === '/'
                ? pathname === '/' || (pathname.startsWith('/fleet') && !isFleetManage)
                : pathname.startsWith(item.to);
            return (
              <Link
                key={item.to}
                to={item.to}
                title={isCompact ? item.label : undefined}
                className={`flex items-center rounded-lg px-2.5 py-1.5 text-xs font-medium transition-colors ${
                  isCompact ? 'justify-center' : 'justify-between gap-2'
                }`}
                style={{
                  backgroundColor: active ? 'var(--accent-soft)' : 'transparent',
                  color: active ? 'var(--accent)' : 'var(--text-secondary)',
                }}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className="h-4 w-4 shrink-0" />
                  {!isCompact && <span>{item.label}</span>}
                </span>
                {!isCompact && item.to === '/activity' && alertTotal > 0 && (
                  <span
                    className="mono-num rounded-full px-1.5 py-px text-[10px] font-semibold"
                    style={{
                      backgroundColor:
                        (snapshot?.summary.alertCounts.critical ?? 0) > 0
                          ? 'var(--status-danger-soft)'
                          : 'var(--status-warning-soft)',
                      color:
                        (snapshot?.summary.alertCounts.critical ?? 0) > 0
                          ? 'var(--status-danger)'
                          : 'var(--status-warning)',
                    }}
                  >
                    {alertTotal}
                  </span>
                )}
                {!isCompact && item.to === '/engines' && snapshot && (
                  <span
                    className="mono-num text-[10px]"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    {snapshot.summary.enginesOnline}
                  </span>
                )}
                {!isCompact && item.to === '/tokens' && snapshot && (
                  <span
                    className="mono-num text-[10px]"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    {fmtCompactTokens(
                      snapshot.summary.totalOutputTokens + snapshot.summary.totalPromptTokens,
                    )}
                  </span>
                )}
                {!isCompact && item.to === '/efficiency' && snapshot && isNum(snapshot.summary.totalPowerW) && (
                  <span
                    className="mono-num text-[10px]"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    {Math.round(snapshot.summary.totalPowerW)}W
                  </span>
                )}
                {!isCompact && item.to === '/missions' && (rawSnapshot?.achievementsSummary ?? snapshot?.achievementsSummary) && (() => {
                  const ach = rawSnapshot?.achievementsSummary ?? snapshot?.achievementsSummary;
                  if (!ach) return null;
                  return (
                    <span
                      className="mono-num text-[10px]"
                      style={{ color: 'var(--text-muted)' }}
                      title={`${ach.rank} · ${ach.xp} XP`}
                    >
                      {ach.unlockedCount}/{ach.totalCount}
                    </span>
                  );
                })()}
              </Link>
            );
          })}
        </nav>

        {/* GPU Vendor Filter (shown on heterogeneous clusters or when a vendor filter is active) */}
        {showVendorFilter && (
          !isCompact ? (
            <div className="mt-2.5 px-2">
              <div
                className="flex items-center gap-0.5 rounded-lg p-0.5"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  border: '1px solid var(--border-subtle)',
                }}
                role="radiogroup"
                aria-label="GPU vendor filter"
              >
                {vendorFilterOptions.map((opt) => {
                  const active = vendorFilter === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      onClick={() => setVendorFilter(opt.value)}
                      title={
                        opt.value === 'all'
                          ? `All GPU vendors (${opt.onlineCount}/${opt.count} online)`
                          : `${opt.label} GPUs (${opt.onlineCount}/${opt.count} online)`
                      }
                      className="inline-flex min-w-0 flex-1 cursor-pointer items-center justify-center gap-0.5 whitespace-nowrap rounded-md px-1 py-1 text-[10px] font-medium transition-colors"
                      style={
                        active
                          ? {
                              backgroundColor: 'var(--accent-soft)',
                              color: 'var(--accent)',
                              boxShadow: 'inset 0 0 0 1px var(--accent-border)',
                            }
                          : {
                              color: 'var(--text-muted)',
                            }
                      }
                    >
                      <span>{opt.label}</span>
                      <span className="mono-num text-[9px] opacity-75">{opt.count}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          ) : (
            <div className="mt-2 flex justify-center">
              <button
                type="button"
                onClick={cycleVendorFilter}
                title={`GPU filter: ${activeVendorOption?.label ?? 'All'} (${activeVendorOption?.count ?? 0}) · click to cycle`}
                aria-label={`GPU vendor filter: ${activeVendorOption?.label ?? 'All'}`}
                className="mono-num flex h-7 w-9 cursor-pointer items-center justify-center rounded-md text-[9.5px] font-bold tracking-tight transition-colors hover:bg-[var(--bg-hover)]"
                style={
                  vendorFilter !== 'all'
                    ? {
                        backgroundColor: 'var(--accent-soft)',
                        color: 'var(--accent)',
                        border: '1px solid var(--accent-border)',
                      }
                    : {
                        backgroundColor: 'var(--bg-inset)',
                        color: 'var(--text-muted)',
                        border: '1px solid var(--border-subtle)',
                      }
                }
              >
                {activeVendorOption?.shortLabel ?? 'ALL'}
              </button>
            </div>
          )
        )}

        {/* Scrollable Live Fleet Node List */}
        <div className="mt-3 min-h-0 flex-1 overflow-y-auto px-2 pb-3">
          {!isCompact && (
            <div className="mb-2 flex items-center justify-between px-2">
              <span
                className="text-[10px] font-semibold uppercase tracking-wider"
                style={{ color: 'var(--text-muted)' }}
              >
                Fleet Nodes
              </span>
              <div className="flex items-center gap-1">
                <Link
                  to="/fleet/manage"
                  title="Manage fleet nodes"
                  className="inline-flex items-center gap-0.5 rounded px-1 py-0.5 text-[10px] font-medium transition-colors hover:bg-[var(--bg-hover)]"
                  style={{
                    backgroundColor: isFleetManage ? 'var(--accent-soft)' : 'transparent',
                    color: isFleetManage ? 'var(--accent)' : 'var(--text-muted)',
                  }}
                >
                  <SlidersHorizontal className="h-2.5 w-2.5" />
                  Manage
                </Link>
                <button
                  type="button"
                  onClick={() => setAddNodeOpen(true)}
                  title="Add node"
                  className="inline-flex cursor-pointer items-center gap-0.5 rounded px-1 py-0.5 text-[10px] font-medium transition-colors hover:bg-[var(--bg-hover)]"
                  style={{ color: 'var(--text-muted)' }}
                >
                  <Plus className="h-3 w-3" />
                  Add
                </button>
              </div>
            </div>
          )}
          {!isCompact && snapshot && snapshot.nodes.length === 0 && (
            <div
              className="mx-1.5 rounded-lg border border-dashed px-2.5 py-2.5 text-center"
              style={{
                borderColor: 'var(--border-default)',
                backgroundColor: 'var(--bg-inset)',
              }}
            >
              {vendorFilter !== 'all' && (rawSnapshot?.nodes.length ?? 0) > 0 ? (
                <>
                  <div className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                    No {getGpuVendorLabel(vendorFilter)} nodes
                  </div>
                  <button
                    type="button"
                    onClick={() => setVendorFilter('all')}
                    className="mt-1.5 inline-flex cursor-pointer items-center gap-1 rounded-md px-2 py-1 text-[10.5px] font-semibold transition-opacity hover:opacity-90"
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
                  <div className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                    {(snapshot.summary.nodesConfigured ?? 0) > 0
                      ? `All ${snapshot.summary.nodesConfigured} nodes disabled`
                      : 'No nodes configured'}
                  </div>
                  <button
                    type="button"
                    onClick={() => setAddNodeOpen(true)}
                    className="mt-1.5 inline-flex items-center gap-1 rounded-md px-2 py-1 text-[10.5px] font-semibold transition-opacity hover:opacity-90"
                    style={{
                      backgroundColor: 'var(--accent)',
                      color: 'var(--text-inverse)',
                    }}
                  >
                    <Plus className="h-3 w-3" />
                    Add Node
                  </button>
                </>
              )}
            </div>
          )}
          {groupedNodes.map((group) => (
            <div key={group.platform} className="mb-3">
              {!isCompact && (
                <div className="mb-1 flex items-center justify-between px-2 text-[10px] font-semibold uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
                  <span>{group.title}</span>
                  <span className="mono-num">{group.nodes.length}</span>
                </div>
              )}

              <div className="space-y-0.5">
                {group.nodes.map((node) => {
                  const isActive = activeNodeId === node.id;
                  const init = isNodeInitializing(node);
                  const stale = !init && node.status !== 'offline' && isNodeStale(node);
                  const isFreshOnline = isNodeFreshOnline(node);
                  const sub = nodeSidebarSublabel(node, stale);
                  const chip =
                    node.staticInfo.chipLabel ||
                    platformShortLabel(node.platform, node.staticInfo.gpuModel);
                  const gpuState = getGpuLoadState(
                    node.gpu?.utilPct,
                    isFreshOnline,
                  );

                  return (
                    <Link
                      key={node.id}
                      to={`/node/${encodeURIComponent(node.id)}`}
                      title={
                        isCompact
                          ? `${node.name} (${chip}) · ${
                              gpuState.pct !== null
                                ? `GPU ${Math.round(gpuState.pct)}%`
                                : 'GPU —'
                            } · ${sub.text}`
                          : undefined
                      }
                      className={`group flex items-center rounded-lg py-1.5 transition-colors ${
                        isCompact ? 'justify-center px-2' : 'justify-between gap-1.5 px-1.5'
                      }`}
                      style={{
                        backgroundColor: isActive ? 'var(--bg-elevated)' : 'transparent',
                        border: isActive
                          ? '1px solid var(--border-default)'
                          : '1px solid transparent',
                      }}
                    >
                      <div className="flex min-w-0 items-center gap-1.5">
                        <StatusDot
                          status={init ? 'initializing' : stale ? 'degraded' : node.status}
                          pulse={isFreshOnline || init}
                          size="xs"
                        />
                        {!isCompact && (
                          <div className="min-w-0">
                            <div className="flex items-center gap-1">
                              <span
                                className="truncate text-[11.5px] font-medium"
                                style={{
                                  color: isActive
                                    ? 'var(--text-primary)'
                                    : 'var(--text-secondary)',
                                }}
                                title={node.name}
                              >
                                {node.name.replace(/\.local$/i, '')}
                              </span>
                              <span
                                className="mono-num shrink-0 whitespace-nowrap rounded px-1 py-px text-[8.5px]"
                                style={{
                                  backgroundColor: 'var(--bg-inset)',
                                  color: 'var(--text-muted)',
                                }}
                              >
                                {chip}
                              </span>
                            </div>
                            <div
                              className="mono-num truncate text-[10px]"
                              style={{ color: sub.color }}
                            >
                              {sub.text}
                            </div>
                          </div>
                        )}
                      </div>

                      {!isCompact && isFreshOnline && isNum(node.gpu?.utilPct) && (
                        <span
                          className={`mono-num shrink-0 rounded px-1.5 py-0.5 text-[10px] leading-none ${
                            gpuState.isActive ? 'font-semibold' : 'font-medium'
                          }`}
                          style={{
                            backgroundColor: gpuState.isActive
                              ? gpuState.softBg
                              : 'var(--bg-inset)',
                            color: gpuState.color,
                            border: `1px solid ${gpuState.borderColor}`,
                          }}
                          title={`GPU ${Math.round(gpuState.pct!)}% (${gpuState.label})`}
                        >
                          {Math.round(gpuState.pct!)}%
                        </span>
                      )}
                    </Link>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Footer: Theme Switcher + WS Freshness Pill */}
      <div
        className="shrink-0 space-y-2 border-t p-2.5"
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        {/* 4-Theme Switcher */}
        {!isCompact ? (
          <div
            className="grid grid-cols-4 gap-1 rounded-lg p-0.5"
            style={{
              backgroundColor: 'var(--bg-inset)',
              border: '1px solid var(--border-subtle)',
            }}
            role="radiogroup"
            aria-label="Color theme"
          >
            {THEMES.map((t) => {
              const active = theme === t.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setTheme(t.id)}
                  className="rounded-md py-1 text-[10px] font-medium transition-colors"
                  style={{
                    backgroundColor: active ? 'var(--bg-elevated)' : 'transparent',
                    color: active ? 'var(--text-primary)' : 'var(--text-muted)',
                    boxShadow: active ? '0 1px 2px rgba(0,0,0,0.18)' : undefined,
                  }}
                >
                  {t.label}
                </button>
              );
            })}
          </div>
        ) : (
          <button
            type="button"
            onClick={() => {
              const idx = THEMES.findIndex((t) => t.id === theme);
              setTheme(THEMES[(idx + 1) % THEMES.length].id);
            }}
            title={`Theme: ${theme} (click to cycle)`}
            className="mx-auto flex h-7 w-7 items-center justify-center rounded-md border"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              borderColor: 'var(--border-default)',
            }}
          >
            <span
              className="h-3 w-3 rounded-full border"
              style={{
                backgroundColor: THEMES.find((t) => t.id === theme)?.swatch,
                borderColor: 'var(--border-strong)',
              }}
            />
          </button>
        )}

        {/* WebSocket Freshness Pill */}
        <div
          className={`flex items-center rounded-lg px-2 py-1.5 text-[10.5px] ${
            isCompact ? 'justify-center' : 'justify-between gap-2'
          }`}
          style={{
            backgroundColor: isStale
              ? 'var(--status-warning-soft)'
              : connection === 'live'
                ? 'var(--bg-inset)'
                : 'var(--status-danger-soft)',
            border: '1px solid var(--border-subtle)',
          }}
          title={
            lastReceivedAt
              ? `WebSocket: ${connection} · Last update ${fmtRelativeTime(lastReceivedAt)}`
              : `WebSocket: ${connection}`
          }
        >
          <div className="flex items-center gap-1.5">
            <StatusDot
              status={
                isStale
                  ? 'degraded'
                  : connection === 'live'
                    ? 'online'
                    : connection === 'connecting' || connection === 'reconnecting'
                      ? 'warming'
                      : 'offline'
              }
              pulse={connection === 'live' && !isStale}
              size="xs"
            />
            {!isCompact && (
              <span
                className="font-medium"
                style={{
                  color: isStale
                    ? 'var(--status-warning)'
                    : connection === 'live'
                      ? 'var(--text-secondary)'
                      : 'var(--status-danger)',
                }}
              >
                {isStale
                  ? 'Stale feed'
                  : connection === 'live'
                    ? 'Live WS'
                    : connection === 'reconnecting'
                      ? 'Reconnecting'
                      : connection === 'connecting'
                        ? 'Connecting'
                        : 'Offline'}
              </span>
            )}
          </div>
          {!isCompact && lastReceivedAt && (
            <span className="mono-num text-[10px]" style={{ color: 'var(--text-muted)' }}>
              {fmtRelativeTime(lastReceivedAt)}
            </span>
          )}
        </div>

        {/* Subtle Session Sign Out Control (when authenticated via session cookie) */}
        {isSessionAuthenticated && (
          !isCompact ? (
            <div
              className="flex items-center justify-between gap-2 rounded-lg px-2 py-1 text-[10.5px]"
              style={{
                backgroundColor: 'var(--bg-inset)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <span
                className="inline-flex min-w-0 items-center gap-1.5 truncate"
                style={{ color: 'var(--text-secondary)' }}
                title={`Signed in (${sessionRoleLabel ?? 'Session'})`}
              >
                <ShieldCheck
                  className="h-3 w-3 shrink-0"
                  style={{ color: 'var(--status-success)' }}
                />
                <span className="truncate font-medium">
                  {sessionRoleLabel ?? 'Session'}
                </span>
              </span>
              <button
                type="button"
                onClick={() => void handleSignOut()}
                disabled={signingOut}
                title="Sign out of browser session"
                className="inline-flex shrink-0 cursor-pointer items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium transition-colors hover:bg-[var(--bg-hover)] disabled:opacity-50"
                style={{ color: 'var(--text-muted)' }}
              >
                <LogOut className="h-3 w-3" />
                <span>{signingOut ? '…' : 'Sign out'}</span>
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => void handleSignOut()}
              disabled={signingOut}
              title={`Sign out (${sessionRoleLabel ?? 'Session'})`}
              aria-label="Sign out"
              className="mx-auto flex h-7 w-7 cursor-pointer items-center justify-center rounded-md border transition-colors hover:bg-[var(--bg-hover)] disabled:opacity-50"
              style={{
                backgroundColor: 'var(--bg-inset)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-muted)',
              }}
            >
              <LogOut className="h-3.5 w-3.5" />
            </button>
          )
        )}
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen" style={{ backgroundColor: 'var(--bg-base)' }}>
      {/* Desktop Left Sidebar */}
      <aside
        className={`sticky top-0 hidden h-screen shrink-0 border-r transition-[width] duration-150 lg:block ${
          collapsed ? 'w-14' : 'w-60'
        }`}
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderColor: 'var(--border-subtle)',
        }}
      >
        {sidebarContent(collapsed)}
      </aside>

      {/* Mobile Drawer Overlay */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/55 backdrop-blur-xs"
            onClick={() => setMobileOpen(false)}
          />
          <aside
            className="relative z-10 h-full w-68 border-r"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
            }}
          >
            {sidebarContent(false)}
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Mobile Top Bar */}
        <header
          className="sticky top-0 z-30 flex h-12 items-center justify-between border-b px-3 backdrop-blur-md lg:hidden"
          style={{
            backgroundColor: 'color-mix(in srgb, var(--bg-surface) 90%, transparent)',
            borderColor: 'var(--border-subtle)',
          }}
        >
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="flex h-8 w-8 items-center justify-center rounded-md"
              style={{ color: 'var(--text-primary)' }}
              aria-label="Open navigation"
            >
              <Menu className="h-4.5 w-4.5" />
            </button>
            <Link to="/" className="flex items-center gap-1.5" title={versionTooltip}>
              <span
                className="text-sm font-bold tracking-tight"
                style={{ color: 'var(--text-primary)' }}
              >
                polydash
              </span>
              <span
                className="mono-num rounded px-1 py-px text-[9.5px] font-medium"
                style={{
                  backgroundColor: versionDiverged
                    ? 'var(--status-warning-soft)'
                    : 'var(--bg-inset)',
                  color: versionDiverged
                    ? 'var(--status-warning)'
                    : 'var(--text-muted)',
                  border: versionDiverged
                    ? '1px solid var(--status-warning)'
                    : '1px solid var(--border-subtle)',
                }}
              >
                v{displayVersion}
              </span>
            </Link>
          </div>

          <div className="flex items-center gap-2">
            {showVendorFilter && vendorFilter !== 'all' && (
              <button
                type="button"
                onClick={() => setVendorFilter('all')}
                title="Clear GPU vendor filter"
                className="mono-num inline-flex cursor-pointer items-center gap-1 rounded-md px-1.5 py-0.5 text-[10px] font-semibold"
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  color: 'var(--accent)',
                  border: '1px solid var(--accent-border)',
                }}
              >
                <span>{getGpuVendorLabel(vendorFilter)}</span>
                <X className="h-2.5 w-2.5" />
              </button>
            )}
            <StatusDot
              status={isStale ? 'degraded' : connection === 'live' ? 'online' : 'offline'}
              pulse={connection === 'live' && !isStale}
              size="xs"
            />
            {isSessionAuthenticated && (
              <button
                type="button"
                onClick={() => void handleSignOut()}
                disabled={signingOut}
                className="flex h-8 w-8 items-center justify-center rounded-md"
                style={{ color: 'var(--text-secondary)' }}
                aria-label="Sign out"
                title={`Sign out (${sessionRoleLabel ?? 'Session'})`}
              >
                <LogOut className="h-4 w-4" />
              </button>
            )}
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              className="flex h-8 w-8 items-center justify-center rounded-md"
              style={{ color: 'var(--text-secondary)' }}
              aria-label="Command palette"
            >
              <Search className="h-4 w-4" />
            </button>
          </div>
        </header>

        {/* Page Body */}
        <main className="w-full flex-1 px-3 py-3 pb-20 sm:px-4 lg:px-5 lg:py-3 lg:pb-4 2xl:px-6">
          {children}
        </main>

        {/* Mobile Docked Bottom Tab Bar */}
        <nav
          className="fixed inset-x-0 bottom-0 z-30 grid grid-cols-6 border-t backdrop-blur-md lg:hidden"
          style={{
            backgroundColor: 'color-mix(in srgb, var(--bg-surface) 94%, transparent)',
            borderColor: 'var(--border-subtle)',
          }}
          aria-label="Mobile Navigation"
        >
          {[
            { to: '/', label: 'Overview', icon: LayoutGrid },
            { to: '/engines', label: 'Engines', icon: Cpu },
            { to: '/tokens', label: 'Tokens', icon: Flame },
            { to: '/topology', label: 'Topology', icon: Network },
            { to: '/activity', label: 'Activity', icon: Activity },
          ].map((item) => {
            const Icon = item.icon;
            const active =
              item.to === '/' ? pathname === '/' : pathname.startsWith(item.to);
            return (
              <Link
                key={item.to}
                to={item.to}
                className="flex flex-col items-center justify-center gap-0.5 py-2 text-[9.5px] font-medium"
                style={{ color: active ? 'var(--accent)' : 'var(--text-muted)' }}
              >
                <Icon className="h-4 w-4" />
                <span>{item.label}</span>
              </Link>
            );
          })}
          <button
            type="button"
            onClick={() => setMobileOpen(true)}
            className="flex flex-col items-center justify-center gap-0.5 py-2 text-[9.5px] font-medium"
            style={{ color: activeNodeId ? 'var(--accent)' : 'var(--text-muted)' }}
          >
            <Server className="h-4 w-4" />
            <span>Nodes</span>
          </button>
        </nav>
      </div>

      {/* Global ⌘K Command Palette */}
      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        onToggleSidebar={() => setCollapsed((c) => !c)}
        onOpenAddNode={() => setAddNodeOpen(true)}
      />

      <AddNodeModal open={addNodeOpen} onClose={() => setAddNodeOpen(false)} />
    </div>
  );
}
