import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  BatteryCharging,
  Cpu,
  Flame,
  Gauge,
  HardDrive,
  Layers,
  LayoutGrid,
  Monitor,
  Network,
  Palette,
  PanelLeft,
  Plus,
  RefreshCw,
  Scale,
  Search,
  Server,
  SlidersHorizontal,
  Sparkles,
  Trophy,
  Zap,
} from 'lucide-react';
import { fmtShortModelName, fmtTps, isNum } from '@/lib/format';
import { useNavigate } from '@/lib/router';
import { THEMES, useTheme } from '@/lib/theme';
import { useClusterData } from '@/lib/useClusterData';

interface CommandItem {
  id: string;
  group: string;
  label: string;
  hint?: string;
  keywords: string;
  icon: React.ReactNode;
  run: () => void;
}

export function CommandPalette({
  open,
  onClose,
  onToggleSidebar,
  onOpenAddNode,
}: {
  open: boolean;
  onClose: () => void;
  onToggleSidebar: () => void;
  onOpenAddNode?: () => void;
}) {
  const navigate = useNavigate();
  const { snapshot, refreshNow } = useClusterData();
  const { theme, setTheme } = useTheme();

  const [query, setQuery] = useState('');
  const [selectedIdx, setSelectedIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (open) {
      setQuery('');
      setSelectedIdx(0);
      window.setTimeout(() => inputRef.current?.focus(), 10);
    }
  }, [open]);

  const items = useMemo<CommandItem[]>(() => {
    const list: CommandItem[] = [];

    // Nodes
    for (const node of snapshot?.nodes ?? []) {
      const primary = node.engines.find((e) => e.role !== 'sidecar');
      const hintParts: string[] = [node.staticInfo.chipLabel];
      if (node.role === 'follower') {
        hintParts.push(`TP=${node.tpSize ?? 2} Follower`);
      } else if (primary?.model) {
        hintParts.push(fmtShortModelName(primary.model));
      }
      if (primary && isNum(primary.decodeTps) && primary.decodeTps > 0.1) {
        hintParts.push(`${fmtTps(primary.decodeTps)} t/s`);
      }

      list.push({
        id: `node-${node.id}`,
        group: 'Fleet Nodes',
        label: node.name,
        hint: hintParts.join(' · '),
        keywords: `${node.id} ${node.name} ${node.platform} ${node.host} ${node.staticInfo.chipLabel} ${primary?.model ?? ''} ${primary?.backend ?? ''}`,
        icon: <Server className="h-3.5 w-3.5" />,
        run: () => navigate(`/node/${encodeURIComponent(node.id)}`),
      });
    }

    // Fleet Metrics (KPI Drill-Downs)
    const fleetViews = [
      {
        to: '/fleet/decode',
        label: 'Fleet Decode',
        hint: 'Live decode tok/s, peak rates & engine breakdown',
        keywords: 'fleet decode tps tok/s generation speed mtp slots',
        icon: <Sparkles className="h-3.5 w-3.5" />,
      },
      {
        to: '/fleet/prefill',
        label: 'Fleet Prefill',
        hint: 'Prefill tok/s, prefix cache hit % & TTFT',
        keywords: 'fleet prefill prompt tps tok/s cache ttft context',
        icon: <Gauge className="h-3.5 w-3.5" />,
      },
      {
        to: '/fleet/power',
        label: 'Fleet Power',
        hint: 'Cluster wattage, thermals, fans & daily kWh',
        keywords: 'fleet power watts kwh energy thermals temp fan battery',
        icon: <Zap className="h-3.5 w-3.5" />,
      },
      {
        to: '/fleet/memory',
        label: 'Unified Memory',
        hint: 'Fleet RAM/VRAM pool, swap & pressure',
        keywords: 'fleet memory unified ram vram gpu swap pressure available',
        icon: <Layers className="h-3.5 w-3.5" />,
      },
      {
        to: '/fleet/requests',
        label: 'Active / Queued Requests',
        hint: 'Live concurrency, slot capacity & GPU busy grid',
        keywords: 'fleet requests active queued waiting slots concurrency kv busy idle gpu',
        icon: <Cpu className="h-3.5 w-3.5" />,
      },
    ];
    for (const v of fleetViews) {
      list.push({
        id: `fleet-${v.to}`,
        group: 'Fleet Metrics',
        label: v.label,
        hint: v.hint,
        keywords: `${v.label} ${v.hint} ${v.keywords} ${v.to}`,
        icon: v.icon,
        run: () => navigate(v.to),
      });
    }

    // Views
    const views = [
      { to: '/', label: 'Overview Dashboard', hint: 'Fleet KPIs & Node Cards', icon: <LayoutGrid className="h-3.5 w-3.5" /> },
      { to: '/fleet/manage', label: 'Manage Fleet Nodes', hint: 'Add, edit, enable/disable, reorder & delete', icon: <SlidersHorizontal className="h-3.5 w-3.5" /> },
      { to: '/engines', label: 'Inference Engines', hint: 'All live LLM servers & metrics', icon: <Cpu className="h-3.5 w-3.5" /> },
      { to: '/tokens', label: 'Tokens Tracked', hint: 'Token volume, cache hits & model breakdown', icon: <Flame className="h-3.5 w-3.5" /> },
      { to: '/efficiency', label: 'Power & Efficiency', hint: 'tok/s per Watt, J/tok, wall meters & $/1M tokens', icon: <Zap className="h-3.5 w-3.5" /> },
      { to: '/energy', label: 'Energy History', hint: 'Persisted kWh, coverage, tariff cost & AI economics', icon: <BatteryCharging className="h-3.5 w-3.5" /> },
      { to: '/storage', label: 'Storage', hint: 'Local disk capacity, mount headroom, NVMe thermals & disk I/O', icon: <HardDrive className="h-3.5 w-3.5" /> },
      { to: '/compare', label: 'Passive Comparisons', hint: 'Compare models, engines, versions, hardware & efficiency', icon: <Scale className="h-3.5 w-3.5" /> },
      { to: '/missions', label: 'Missions & Badges', hint: `${snapshot?.achievementsSummary?.totalCount ?? 80} cluster milestones, XP rank & progress`, icon: <Trophy className="h-3.5 w-3.5" /> },
      { to: '/topology', label: 'Topology', hint: '200G dual-rail ring & TP groups', icon: <Network className="h-3.5 w-3.5" /> },
      { to: '/activity', label: 'Activity & Alerts', hint: 'Health alerts & event stream', icon: <Activity className="h-3.5 w-3.5" /> },
      { to: '/kiosk', label: 'Kiosk Wall Display', hint: 'Full-screen cluster view', icon: <Monitor className="h-3.5 w-3.5" /> },
    ];
    for (const v of views) {
      list.push({
        id: `view-${v.to}`,
        group: 'Views',
        label: v.label,
        hint: v.hint,
        keywords: `${v.label} ${v.hint} ${v.to}`,
        icon: v.icon,
        run: () => navigate(v.to),
      });
    }

    // Themes
    for (const t of THEMES) {
      list.push({
        id: `theme-${t.id}`,
        group: 'Theme',
        label: `Switch theme to ${t.label}`,
        hint: theme === t.id ? 'Active' : undefined,
        keywords: `theme color ${t.id} ${t.label}`,
        icon: <Palette className="h-3.5 w-3.5" />,
        run: () => setTheme(t.id),
      });
    }

    // Quick actions
    if (onOpenAddNode) {
      list.push({
        id: 'action-add-node',
        group: 'Actions',
        label: 'Add Cluster Node',
        hint: 'DGX Spark / Apple Silicon Mac',
        keywords: 'add new node mac studio macbook dgx host',
        icon: <Plus className="h-3.5 w-3.5" />,
        run: onOpenAddNode,
      });
    }
    list.push({
      id: 'action-sidebar',
      group: 'Actions',
      label: 'Toggle Fleet Sidebar',
      hint: '⌘B',
      keywords: 'sidebar rail collapse expand',
      icon: <PanelLeft className="h-3.5 w-3.5" />,
      run: onToggleSidebar,
    });
    list.push({
      id: 'action-refresh',
      group: 'Actions',
      label: 'Force Snapshot Refresh',
      hint: 'GET /api/snapshot',
      keywords: 'refresh reload poll sync',
      icon: <RefreshCw className="h-3.5 w-3.5" />,
      run: () => {
        void refreshNow();
      },
    });

    return list;
  }, [snapshot, navigate, theme, setTheme, onToggleSidebar, onOpenAddNode, refreshNow]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items;
    const terms = q.split(/\s+/);
    return items.filter((item) => {
      const hay = `${item.label} ${item.hint ?? ''} ${item.keywords} ${item.group}`.toLowerCase();
      return terms.every((t) => hay.includes(t));
    });
  }, [items, query]);

  useEffect(() => {
    setSelectedIdx(0);
  }, [query]);

  if (!open) return null;

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      onClose();
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      setSelectedIdx((i) => (filtered.length > 0 ? (i + 1) % filtered.length : 0));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setSelectedIdx((i) =>
        filtered.length > 0 ? (i - 1 + filtered.length) % filtered.length : 0,
      );
    } else if (e.key === 'Enter' && filtered[selectedIdx]) {
      e.preventDefault();
      filtered[selectedIdx].run();
      onClose();
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/60 px-4 pt-[14vh] backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        className="w-full max-w-lg overflow-hidden rounded-xl border"
        style={{
          backgroundColor: 'var(--bg-popover)',
          borderColor: 'var(--border-default)',
          boxShadow: 'var(--shadow-popover)',
        }}
        onClick={(e) => e.stopPropagation()}
        onKeyDown={handleKeyDown}
      >
        {/* Search Input */}
        <div
          className="flex items-center gap-2.5 border-b px-3.5 py-2.5"
          style={{ borderColor: 'var(--border-subtle)' }}
        >
          <Search className="h-4 w-4 shrink-0" style={{ color: 'var(--text-muted)' }} />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Jump to node, view, engine, or theme…"
            className="w-full bg-transparent text-sm outline-none placeholder:text-[var(--text-muted)]"
            style={{ color: 'var(--text-primary)' }}
          />
          <kbd
            className="mono-num rounded px-1.5 py-0.5 text-[10px]"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              color: 'var(--text-muted)',
            }}
          >
            ESC
          </kbd>
        </div>

        {/* Results */}
        <div className="max-h-80 overflow-y-auto p-1.5">
          {filtered.length === 0 ? (
            <div className="py-8 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
              No matching commands or nodes
            </div>
          ) : (
            filtered.map((item, idx) => {
              const showHeader = idx === 0 || filtered[idx - 1].group !== item.group;
              const active = idx === selectedIdx;
              return (
                <React.Fragment key={item.id}>
                  {showHeader && (
                    <div
                      className="px-2.5 pb-1 pt-2 text-[10px] font-semibold uppercase tracking-wider"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      {item.group}
                    </div>
                  )}
                  <button
                    type="button"
                    onMouseEnter={() => setSelectedIdx(idx)}
                    onClick={() => {
                      item.run();
                      onClose();
                    }}
                    className="flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left text-xs transition-colors"
                    style={{
                      backgroundColor: active ? 'var(--accent-soft)' : 'transparent',
                      color: active ? 'var(--accent)' : 'var(--text-primary)',
                    }}
                  >
                    <span className="flex min-w-0 items-center gap-2">
                      <span className="shrink-0 opacity-80">{item.icon}</span>
                      <span className="truncate font-medium">{item.label}</span>
                    </span>
                    {item.hint && (
                      <span
                        className="mono-num max-w-[52%] truncate text-[11px]"
                        style={{ color: active ? 'var(--accent)' : 'var(--text-muted)' }}
                      >
                        {item.hint}
                      </span>
                    )}
                  </button>
                </React.Fragment>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
