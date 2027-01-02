import { useCallback, useMemo, useState } from 'react';
import {
  ArrowLeft,
  BatteryCharging,
  Box,
  Cpu,
  ExternalLink,
  Fan,
  Globe,
  HardDrive,
  Info,
  Layers,
  Network,
  Pencil,
  Sparkles,
  Thermometer,
  Wifi,
  Zap,
} from 'lucide-react';
import type {
  ConfigResponse,
  EngineSnapshot,
  GpuDeviceMetrics,
  NodeConfig,
  NodeSnapshot,
  ThermalSensorCategory,
} from '@shared/types';
import {
  closeEditModalSession,
  createInitialEditModalSessionState,
  type EditModalSessionState,
  openEditModalSession,
} from '@/lib/nodeSaveSession';
import {
  DASH,
  fmtClock,
  fmtConciseError,
  fmtGiB,
  fmtMiB,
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
import { Link, useNavigate } from '@/lib/router';
import {
  getNodeObservedAt,
  isNodeInitializing,
  useClusterData,
  useNodeHistory,
} from '@/lib/useClusterData';
import { getGpuVendorLabel } from '@/lib/vendorFilter';
import {
  type ChartSeries,
  InteractiveAreaChart,
} from '@/components/charts/InteractiveAreaChart';
import { MicroBar } from '@/components/charts/MicroBar';
import {
  DiscreteVramBar,
  getDiscreteVramSummary,
  SegmentedMemoryBar,
} from '@/components/charts/SegmentedMemoryBar';
import { AddNodeModal } from '@/components/AddNodeModal';
import { EngineDetailCard } from '@/components/EngineDetailCard';
import {
  AlertChip,
  EngineBadge,
  PanelHeader,
  Pill,
  PlatformBadge,
  RoleBadge,
  StatusDot,
} from '@/components/ui/Badges';

type ChartMetricTab = 'gpuUtil' | 'temp' | 'power' | 'ane' | 'tps' | 'roce';

const BASE_METRIC_TABS: { id: ChartMetricTab; label: string; appleOnly?: boolean }[] = [
  { id: 'gpuUtil', label: 'GPU & CPU %' },
  { id: 'temp', label: 'Temp °C' },
  { id: 'power', label: 'Power W' },
  { id: 'ane', label: 'ANE', appleOnly: true },
  { id: 'tps', label: 'Decode / Prefill' },
  { id: 'roce', label: 'RoCE MB/s' },
];

const THERMAL_GROUPS: { key: ThermalSensorCategory[]; title: string }[] = [
  { key: ['soc', 'gpu'], title: 'SoC & GPU' },
  { key: ['nvme'], title: 'NVMe Storage' },
  { key: ['nic'], title: 'ConnectX-7 NICs' },
  { key: ['wifi', 'battery', 'other'], title: 'Wi-Fi & Chassis' },
];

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

function getExtraNum(engine: EngineSnapshot | null | undefined, key: string): number | null {
  const val = engine?.extra?.[key];
  return typeof val === 'number' && Number.isFinite(val) ? val : null;
}

function getExtraStr(engine: EngineSnapshot | null | undefined, key: string): string | null {
  const val = engine?.extra?.[key];
  return typeof val === 'string' && val.trim().length > 0 ? val.trim() : null;
}

export function NodeDetailPage({ nodeId }: { nodeId: string }) {
  const navigate = useNavigate();
  const { snapshot, rawSnapshot, vendorFilter, setVendorFilter, isNodeStale } =
    useClusterData();
  const nodeInFiltered = snapshot?.nodes.find((n) => n.id === nodeId);
  const node = nodeInFiltered ?? rawSnapshot?.nodes.find((n) => n.id === nodeId);
  const hiddenByVendorFilter = Boolean(node && !nodeInFiltered && vendorFilter !== 'all');

  const [chartTab, setChartTab] = useState<ChartMetricTab>('gpuUtil');
  const [range, setRange] = useState<'2h' | '24h'>('2h');
  const [editModalState, setEditModalState] = useState<EditModalSessionState<NodeConfig>>(
    createInitialEditModalSessionState,
  );
  const [loadingEdit, setLoadingEdit] = useState(false);

  const closeEditSession = useCallback((sessionKey: number) => {
    setEditModalState((prev) => closeEditModalSession(prev, sessionKey));
  }, []);

  const {
    points: historyPoints,
    loading: historyLoading,
    error: historyError,
  } = useNodeHistory(
    nodeId,
    range,
    node?.id === nodeId ? node.recentHistory : undefined,
  );

  const isApple = node?.platform === 'apple-silicon';
  const metricTabs = useMemo(
    () => BASE_METRIC_TABS.filter((t) => !t.appleOnly || isApple),
    [isApple],
  );
  const effectiveChartTab: ChartMetricTab =
    chartTab === 'ane' && !isApple ? 'gpuUtil' : chartTab;

  const chartConfig = useMemo<{
    timestamps: number[];
    series: ChartSeries[];
    min?: number;
    max?: number;
    yAxisFormat?: (v: number) => string;
  }>(() => {
    const timestamps = historyPoints.map((p) => p.ts);
    switch (effectiveChartTab) {
      case 'gpuUtil': {
        const hasAneUtilHistory =
          isApple && historyPoints.some((p) => isNum(p.aneUtilPct));
        const series: ChartSeries[] = [
          {
            id: 'gpu',
            label: 'GPU Util',
            color: 'var(--accent)',
            unit: '%',
            values: historyPoints.map((p) => p.gpuUtilPct),
          },
          {
            id: 'cpu',
            label: 'CPU Util',
            color: 'var(--mem-cpu)',
            unit: '%',
            values: historyPoints.map((p) => p.cpuUtilPct),
            fillArea: false,
          },
        ];
        if (hasAneUtilHistory) {
          series.push({
            id: 'ane-util',
            label: 'ANE Util',
            color: 'var(--status-cyan)',
            unit: '%',
            values: historyPoints.map((p) => p.aneUtilPct ?? null),
            fillArea: false,
          });
        }
        return {
          timestamps,
          min: 0,
          max: 100,
          yAxisFormat: (v) => `${Math.round(v)}%`,
          series,
        };
      }
      case 'temp':
        return {
          timestamps,
          yAxisFormat: (v) => `${Math.round(v)}°`,
          series: [
            {
              id: 'temp',
              label: 'GPU Temp',
              color: 'var(--status-warning)',
              unit: '°C',
              values: historyPoints.map((p) => p.gpuTempC),
            },
          ],
        };
      case 'power': {
        const hasCpuPowerHistory =
          isApple || historyPoints.some((p) => isNum(p.cpuPowerW));
        const hasAnePowerHistory =
          isApple || historyPoints.some((p) => isNum(p.anePowerW));
        const series: ChartSeries[] = isApple
          ? [
              {
                id: 'total-power',
                label: 'Total Power',
                color: 'var(--status-warning)',
                unit: 'W',
                values: historyPoints.map((p) => p.systemPowerW ?? p.gpuPowerW),
              },
              {
                id: 'gpu-power',
                label: 'GPU Power',
                color: 'var(--status-info)',
                unit: 'W',
                values: historyPoints.map((p) => p.gpuPowerW),
                fillArea: false,
              },
            ]
          : [
              {
                id: 'gpu-power',
                label: 'GPU Power',
                color: 'var(--status-info)',
                unit: 'W',
                values: historyPoints.map((p) => p.gpuPowerW),
              },
            ];
        if (hasCpuPowerHistory) {
          series.push({
            id: 'cpu-power',
            label: 'CPU Power',
            color: 'var(--mem-cpu)',
            unit: 'W',
            values: historyPoints.map((p) => p.cpuPowerW ?? null),
            fillArea: false,
          });
        }
        if (hasAnePowerHistory) {
          series.push({
            id: 'ane-power',
            label: 'ANE Power',
            color: 'var(--status-cyan)',
            unit: 'W',
            values: historyPoints.map((p) => p.anePowerW ?? null),
            fillArea: false,
          });
        }
        return {
          timestamps,
          min: 0,
          yAxisFormat: (v) => `${Math.round(v)}W`,
          series,
        };
      }
      case 'ane': {
        const hasAnePower = historyPoints.some((p) => isNum(p.anePowerW));
        const hasAneUtil = historyPoints.some((p) => isNum(p.aneUtilPct));
        if (!hasAnePower && hasAneUtil) {
          return {
            timestamps,
            min: 0,
            max: 100,
            yAxisFormat: (v) => `${Math.round(v)}%`,
            series: [
              {
                id: 'ane-util',
                label: 'ANE Util',
                color: 'var(--status-cyan)',
                unit: '%',
                values: historyPoints.map((p) => p.aneUtilPct ?? null),
              },
            ],
          };
        }
        return {
          timestamps,
          min: 0,
          yAxisFormat: (v) => (v < 10 ? `${v.toFixed(1)}W` : `${Math.round(v)}W`),
          series: [
            {
              id: 'ane-power',
              label: 'ANE Power',
              color: 'var(--status-cyan)',
              unit: 'W',
              values: historyPoints.map((p) => p.anePowerW ?? null),
              format: (v) => fmtWatts(v, v > 0 && v < 1 ? 2 : 1),
            },
          ],
        };
      }
      case 'tps':
        return {
          timestamps,
          min: 0,
          series: [
            {
              id: 'decode',
              label: 'Decode',
              color: 'var(--accent)',
              unit: ' t/s',
              values: historyPoints.map((p) => p.decodeTps),
            },
            {
              id: 'prefill',
              label: 'Prefill',
              color: 'var(--status-info)',
              unit: ' t/s',
              values: historyPoints.map((p) => p.prefillTps),
              fillArea: false,
            },
          ],
        };
      case 'roce':
        return {
          timestamps,
          min: 0,
          yAxisFormat: (v) => `${v.toFixed(0)}M`,
          series: [
            {
              id: 'rx',
              label: 'RoCE RX',
              color: 'var(--status-info)',
              unit: ' MB/s',
              values: historyPoints.map((p) => p.roceRxMBps),
            },
            {
              id: 'tx',
              label: 'RoCE TX',
              color: 'var(--status-violet)',
              unit: ' MB/s',
              values: historyPoints.map((p) => p.roceTxMBps),
              fillArea: false,
            },
          ],
        };
    }
  }, [historyPoints, effectiveChartTab, isApple]);

  if (!rawSnapshot && !snapshot) {
    return (
      <div className="py-20 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
        Loading cluster snapshot…
      </div>
    );
  }

  if (!node) {
    return (
      <div className="panel mx-auto max-w-md rounded-xl p-6 text-center">
        <div className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
          Node “{nodeId}” not found
        </div>
        <p className="mt-1 text-xs" style={{ color: 'var(--text-muted)' }}>
          It may have been removed or renamed in config.
        </p>
        <Link
          to="/"
          className="mt-4 inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium"
          style={{ backgroundColor: 'var(--accent-soft)', color: 'var(--accent)' }}
        >
          <ArrowLeft className="h-3.5 w-3.5" /> Back to Overview
        </Link>
      </div>
    );
  }

  const s = node.staticInfo;
  const isLucebox = node.platform === 'lucebox';
  const isHttpEndpoint = node.platform === 'http-endpoint';
  const discreteVram = getDiscreteVramSummary(node);
  const hasStrixHaloApu = Boolean(
    isLucebox ||
      node.gpu?.devices?.some(
        (d) => d.unifiedMemory === true && /8060S|Strix\s+Halo/i.test(d.name ?? ''),
      ),
  );
  const hostMemBarLabel =
    node.memory?.unified && discreteVram
      ? hasStrixHaloApu
        ? 'Unified Mem (Strix Halo)'
        : 'Unified Mem'
      : undefined;
  const hasRealGpuTelemetry = isNum(node.gpu?.utilPct);
  const isHttpOnlyAppliance =
    (isLucebox || isHttpEndpoint) &&
    !hasRealGpuTelemetry &&
    !node.memory &&
    !node.cpu &&
    node.storage.length === 0 &&
    node.rdma.length === 0;
  const webUiHref = safeWebUiUrl(node.webUiUrl);
  const webUiPortLabel = webUiHref ? webUiPortSuffix(webUiHref) : '';
  const primaryLuceboxEngine = isLucebox
    ? (node.engines.find((e) => e.backend === 'lucebox') ?? node.engines[0] ?? null)
    : isHttpEndpoint
      ? (node.engines[0] ?? null)
      : null;
  const luceboxAuthEngine =
    isLucebox || isHttpEndpoint
      ? (node.engines.find((e) => e.status === 'degraded' && getLuceboxAuthCode(e) !== null) ??
        null)
      : null;
  const luceboxAuthCode: 401 | 403 | null = getLuceboxAuthCode(luceboxAuthEngine);
  const luceboxWebUiReachable =
    isLucebox && (luceboxAuthEngine ?? primaryLuceboxEngine)?.extra?.webUiReachable === true;
  const luceboxAuthDegraded = Boolean(
    (isLucebox || isHttpEndpoint) && node.status === 'degraded' && luceboxAuthCode !== null,
  );
  const luceboxNonAuthDegraded = Boolean(
    (isLucebox || isHttpEndpoint) && node.status === 'degraded' && luceboxAuthCode === null,
  );
  const luceboxEmaDecodeTps = isLucebox ? getExtraNum(primaryLuceboxEngine, 'emaDecodeTps') : null;
  const luceboxEmaPrefillTps = isLucebox ? getExtraNum(primaryLuceboxEngine, 'emaPrefillTps') : null;
  const luceboxPhase = isLucebox ? getExtraStr(primaryLuceboxEngine, 'phase') : null;
  const luceboxDuty60s = isLucebox ? getExtraNum(primaryLuceboxEngine, 'duty60s') : null;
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
  const luceboxResidentState = isLucebox ? getExtraStr(primaryLuceboxEngine, 'residentState') : null;
  const luceboxResidentGpuCount = isLucebox
    ? getExtraNum(primaryLuceboxEngine, 'residentGpuCount')
    : null;
  const luceboxResidentGpus = isLucebox ? getExtraStr(primaryLuceboxEngine, 'residentGpus') : null;
  const hasLuceboxLiveHttpStats =
    luceboxEmaDecodeTps !== null ||
    luceboxEmaPrefillTps !== null ||
    luceboxPhase !== null ||
    luceboxActiveReqs !== null ||
    luceboxQueuedReqs !== null ||
    luceboxVramGiB !== null ||
    luceboxResidentGpus !== null;
  const standardNics = node.network.filter(
    (n) => n.kind !== 'loopback' && n.kind !== 'roce',
  );

  const handleOpenEdit = async () => {
    if (loadingEdit) return;
    setLoadingEdit(true);
    const openEditModal = (next: {
      editingNode: NodeConfig | null;
      editNodeId: string | null;
      editNodeName: string | null;
      configLoadRequired: boolean;
      configLoadError: string | null;
    }) => {
      setEditModalState((prev) => openEditModalSession(prev, next));
    };
    try {
      const res = await fetch('/api/config', {
        cache: 'no-store',
        credentials: 'same-origin',
      });
      if (res.ok) {
        const cfg = (await res.json()) as ConfigResponse;
        const found = cfg.nodes?.find((n) => n.id === node.id);
        if (found) {
          openEditModal({
            editingNode: found,
            editNodeId: node.id,
            editNodeName: node.name,
            configLoadRequired: false,
            configLoadError: null,
          });
          return;
        }
        openEditModal({
          editingNode: null,
          editNodeId: node.id,
          editNodeName: node.name,
          configLoadRequired: true,
          configLoadError: `Node "${node.id}" was not found in /api/config. Re-authenticate or retry to load the latest saved configuration.`,
        });
        return;
      }

      const body = (await res.json().catch(() => ({}))) as { error?: string };
      const reason =
        res.status === 401
          ? body.error || 'Admin POLYDASH_TOKEN is required to load saved node configuration.'
          : res.status === 403
            ? body.error ||
              'Current session cannot read /api/config. Enter the admin POLYDASH_TOKEN to load saved node configuration.'
            : body.error || `Failed to load saved node configuration (HTTP ${res.status}).`;
      openEditModal({
        editingNode: null,
        editNodeId: node.id,
        editNodeName: node.name,
        configLoadRequired: true,
        configLoadError: reason,
      });
    } catch {
      openEditModal({
        editingNode: null,
        editNodeId: node.id,
        editNodeName: node.name,
        configLoadRequired: true,
        configLoadError:
          'Unable to reach /api/config. Enter the admin POLYDASH_TOKEN (if required) and retry loading the saved configuration.',
      });
    } finally {
      setLoadingEdit(false);
    }
  };
  const editOpen = editModalState.open && editModalState.editNodeId === node.id;
  const initializing = isNodeInitializing(node);
  const offline = !initializing && node.status === 'offline';
  const isSleepTolerant = node.sleepTolerant === true;
  const stale = !initializing && !offline && isNodeStale(node);
  const observedAt = getNodeObservedAt(node);
  const dotStatus = initializing ? 'initializing' : stale ? 'degraded' : node.status;
  const isFreshOnline = node.status === 'online' && !offline && !stale && !initializing;
  const activeTabLabel =
    metricTabs.find((t) => t.id === effectiveChartTab)?.label ?? 'Telemetry';
  const nodeAnePowerW =
    node.ane?.powerW ?? node.gpu?.anePowerW ?? node.cpu?.anePowerW ?? null;
  const nodeAneUtilPct = node.ane?.utilPct ?? node.gpu?.aneActivePct ?? null;

  const pressureLevel = node.memory?.pressureLevel ?? null;
  const pressureKnown =
    pressureLevel === 'normal' ||
    pressureLevel === 'warning' ||
    pressureLevel === 'critical';
  const pressureTone =
    pressureLevel === 'critical'
      ? 'danger'
      : pressureLevel === 'warning'
        ? 'warning'
        : pressureLevel === 'normal'
          ? 'success'
          : 'neutral';

  return (
    <div className="space-y-4">
      {/* Hero Header */}
      <header className="panel rounded-xl p-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0 space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <Link
                to="/"
                className="inline-flex h-6 w-6 items-center justify-center rounded-md border transition-colors hover:bg-[var(--bg-hover)]"
                style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }}
                title="Back to Overview"
              >
                <ArrowLeft className="h-3.5 w-3.5" />
              </Link>
              <StatusDot status={dotStatus} pulse={isFreshOnline || initializing} size="md" />
              <h1
                className="text-lg font-bold tracking-tight"
                style={{ color: 'var(--text-primary)' }}
              >
                {node.name}
              </h1>
              <PlatformBadge
                platform={node.platform}
                chipLabel={s.chipLabel}
                gpuModel={s.gpuModel}
              />
              <RoleBadge role={node.role} tpSize={node.tpSize} />
              {initializing && <Pill tone="info">Initializing…</Pill>}
              {offline && (
                <Pill tone={isSleepTolerant ? 'info' : 'danger'}>
                  {isSleepTolerant ? 'Offline (sleep-tolerant)' : 'Offline'}
                  {observedAt !== null ? ` · Last seen ${fmtRelativeTime(observedAt)}` : ''}
                </Pill>
              )}
              {!offline && isSleepTolerant && <Pill tone="neutral">Sleep-tolerant</Pill>}
              {stale && (
                <Pill tone="warning">
                  Stale{observedAt !== null ? ` · Last seen ${fmtRelativeTime(observedAt)}` : ''}
                </Pill>
              )}
              {node.role === 'follower' && node.peerNodeId && (
                <Link
                  to={`/node/${encodeURIComponent(node.peerNodeId)}`}
                  className="mono-num text-xs hover:underline"
                  style={{ color: 'var(--status-info)' }}
                >
                  → head: {node.peerNodeId}
                </Link>
              )}
              {hiddenByVendorFilter && (
                <button
                  type="button"
                  onClick={() => setVendorFilter('all')}
                  title="This node is outside the active GPU vendor filter — click to show all vendors"
                  className="mono-num inline-flex cursor-pointer items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium transition-opacity hover:opacity-90"
                  style={{
                    backgroundColor: 'var(--bg-inset)',
                    color: 'var(--text-secondary)',
                    border: '1px solid var(--border-subtle)',
                  }}
                >
                  Outside {getGpuVendorLabel(vendorFilter)} filter · Show all
                </button>
              )}
            </div>

            <div
              className="mono-num flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px]"
              style={{ color: 'var(--text-secondary)' }}
            >
              {s.os && <span>{s.os}</span>}
              {s.kernel && <span>kernel {s.kernel}</span>}
              {s.cpuModel && (
                <span>
                  {s.cpuModel}
                  {s.cpuCores ? ` (${s.cpuCores}c)` : ''}
                </span>
              )}
              {s.gpuModel && (
                <span>
                  {s.gpuModel}
                  {isNum(s.gpuCoreCount) && !/\b\d+-core\b/i.test(s.gpuModel)
                    ? ` (${s.gpuCoreCount}c)`
                    : ''}
                  {isNum(s.tflopsFp16) ? ` · ${s.tflopsFp16.toFixed(0)} TF FP16` : ''}
                </span>
              )}
              {s.driverVersion && <span>Driver {s.driverVersion}</span>}
              {s.cudaVersion && <span>CUDA {s.cudaVersion}</span>}
            </div>
          </div>

          {/* IPs, Thermal State, Battery & Uptime */}
          <div className="mono-num flex flex-wrap items-center gap-1.5 text-[11px]">
            {node.battery?.present && (
              <Pill tone={node.battery.onAcPower ? 'success' : 'neutral'}>
                <span className="inline-flex items-center gap-1">
                  <BatteryCharging className="h-3 w-3" />
                  {isNum(node.battery.percent) ? `${Math.round(node.battery.percent)}%` : 'AC'}
                  {node.battery.onAcPower && isNum(node.battery.adapterWatts)
                    ? ` · ${node.battery.adapterWatts}W`
                    : ''}
                </span>
              </Pill>
            )}
            {node.thermalState && node.thermalState.toLowerCase() !== 'nominal' && (
              <Pill tone="warning">Thermal: {node.thermalState}</Pill>
            )}
            {s.lanIp && <Pill>LAN {s.lanIp}</Pill>}
            {s.tailscaleIp && <Pill tone="info">TS {s.tailscaleIp}</Pill>}
            {s.ringIp && <Pill tone="violet">ring0 {s.ringIp}</Pill>}
            {isHttpOnlyAppliance && node.uptimeSec === null ? (
              <Pill tone="accent">HTTP API</Pill>
            ) : (
              <Pill>up {fmtUptime(node.uptimeSec)}</Pill>
            )}
            {isNum(node.pollLatencyMs) && <Pill>{Math.round(node.pollLatencyMs)}ms</Pill>}
            {webUiHref && (
              <a
                href={webUiHref}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 rounded px-2 py-1 text-[10.5px] font-semibold transition-opacity hover:opacity-90"
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  color: 'var(--accent)',
                  border: '1px solid var(--accent-border)',
                }}
                title={
                  isLucebox
                    ? `Open LuceBox Management Web UI (${webUiHref})`
                    : `Open Web UI (${webUiHref})`
                }
              >
                <span>Manage{webUiPortLabel ? ` ${webUiPortLabel}` : ''}</span>
                <ExternalLink className="h-3 w-3" />
              </a>
            )}
            <button
              type="button"
              onClick={() => void handleOpenEdit()}
              disabled={loadingEdit}
              className="inline-flex cursor-pointer items-center gap-1 rounded px-2 py-1 text-[10.5px] font-medium transition-colors hover:bg-[var(--bg-hover)] disabled:opacity-50"
              style={{
                backgroundColor: 'var(--bg-elevated)',
                color: 'var(--text-secondary)',
                border: '1px solid var(--border-subtle)',
              }}
              title={
                isLucebox
                  ? 'Edit LuceBox host, ports, or API key'
                  : isHttpEndpoint
                    ? 'Edit HTTP endpoint host, ports, or API key'
                    : 'Edit or delete node configuration'
              }
            >
              <Pencil className="h-3 w-3" />
              <span>{loadingEdit ? '…' : 'Configure'}</span>
            </button>
          </div>
        </div>

        {/* Initializing / Offline / Stale Banner */}
        {initializing && (
          <div
            className="mt-3 rounded-lg px-3 py-2 text-xs"
            style={{
              backgroundColor: 'var(--status-info-soft)',
              color: 'var(--status-info)',
            }}
          >
            Initializing collector — awaiting first telemetry sample from {node.name}…
          </div>
        )}
        {offline && (() => {
          const conciseErr = fmtConciseError(node.error, 140);
          if (isSleepTolerant) {
            return (
              <div
                className="mt-3 rounded-lg px-3 py-2 text-xs"
                style={{
                  backgroundColor: 'var(--status-info-soft)',
                  color: 'var(--status-info)',
                }}
              >
                Node is offline (sleep-tolerant)
                {observedAt !== null ? ` — last seen ${fmtRelativeTime(observedAt)}` : ''}
                {conciseErr ? ` (${conciseErr})` : ''}. Critical unreachable alerts are suppressed; displayed counters reflect the last cached sample.
              </div>
            );
          }
          return (
            <div
              className="mt-3 rounded-lg px-3 py-2 text-xs"
              style={{
                backgroundColor: 'var(--status-danger-soft)',
                color: 'var(--status-danger)',
              }}
            >
              Node is offline
              {observedAt !== null ? ` — last seen ${fmtRelativeTime(observedAt)}` : ''}
              {conciseErr ? ` (${conciseErr})` : ''}. Displayed counters reflect the last cached sample.
            </div>
          );
        })()}
        {stale && (
          <div
            className="mt-3 rounded-lg px-3 py-2 text-xs"
            style={{
              backgroundColor: 'var(--status-warning-soft)',
              color: 'var(--status-warning)',
            }}
          >
            Telemetry is stale
            {observedAt !== null ? ` — last fresh sample ${fmtRelativeTime(observedAt)}` : ''}. Collector updates may be delayed.
          </div>
        )}
        {!initializing && !offline && !stale && luceboxAuthDegraded && luceboxAuthCode !== null && (
          <div
            className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg px-3 py-2 text-xs"
            style={{
              backgroundColor: 'var(--status-warning-soft)',
              color: 'var(--status-warning)',
            }}
          >
            <span>
              {isHttpEndpoint ? (
                <>
                  HTTP inference endpoint returned{' '}
                  <strong>
                    {luceboxAuthCode === 403 ? '403 Forbidden' : '401 Unauthorized'}
                  </strong>{' '}
                  — configure or update the Bearer API key to query{' '}
                  <code className="mono-num">/health</code>,{' '}
                  <code className="mono-num">/v1/models</code>, and{' '}
                  <code className="mono-num">/metrics</code>.
                </>
              ) : luceboxWebUiReachable ? (
                <>
                  Inference API returned{' '}
                  <strong>
                    {luceboxAuthCode === 403 ? '403 Forbidden' : '401 Unauthorized'}
                  </strong>{' '}
                  — LuceBox management UI is reachable, but a valid API key is required to query{' '}
                  <code className="mono-num">/health</code> and <code className="mono-num">/v1/models</code>.
                </>
              ) : (
                <>
                  LuceBox API returned{' '}
                  <strong>
                    {luceboxAuthCode === 403 ? '403 Forbidden' : '401 Unauthorized'}
                  </strong>{' '}
                  — check or update the configured API key to query{' '}
                  <code className="mono-num">/health</code> and <code className="mono-num">/v1/models</code>.
                </>
              )}
            </span>
            <button
              type="button"
              onClick={() => void handleOpenEdit()}
              className="inline-flex shrink-0 cursor-pointer items-center gap-1 rounded px-2 py-0.5 text-[11px] font-semibold underline"
              style={{ color: 'var(--status-warning)' }}
            >
              Set API Key
            </button>
          </div>
        )}
        {!initializing && !offline && !stale && luceboxNonAuthDegraded && (
          <div
            className="mt-3 rounded-lg px-3 py-2 text-xs"
            style={{
              backgroundColor: 'var(--status-warning-soft)',
              color: 'var(--status-warning)',
            }}
          >
            {isHttpEndpoint
              ? 'HTTP inference endpoint is degraded'
              : 'LuceBox inference API is degraded'}
            {node.error ? ` — ${fmtConciseError(node.error, 140)}` : ''}.
          </div>
        )}

        {/* Active Health Alert Chips */}
        {node.alerts.length > 0 && (
          <div
            className="mt-3 flex flex-wrap gap-1.5 border-t pt-3"
            style={{ borderColor: 'var(--border-subtle)' }}
          >
            {node.alerts.map((a) => (
              <AlertChip
                key={a.id}
                severity={a.severity}
                label={`${a.title} — ${a.detail}`}
              />
            ))}
          </div>
        )}
      </header>

      {/* HTTP-Only Appliance / Endpoint Notice (LuceBox HTTP API or generic HTTP Endpoint) */}
      {isHttpOnlyAppliance && (
        <section
          className="panel flex flex-wrap items-start justify-between gap-3 rounded-xl p-4"
          style={{ borderColor: 'var(--accent-border)' }}
        >
          <div className="flex min-w-0 items-start gap-2.5">
            <div
              className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg"
              style={{
                backgroundColor: 'var(--accent-soft)',
                color: 'var(--accent)',
                border: '1px solid var(--accent-border)',
              }}
            >
              <Globe className="h-4 w-4" />
            </div>
            <div className="min-w-0 space-y-1">
              <div className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                {isHttpEndpoint
                  ? 'HTTP-Only Inference Endpoint Telemetry'
                  : 'HTTP-Only Inference Appliance Telemetry'}
              </div>
              {isHttpEndpoint ? (
                <p
                  className="max-w-2xl text-[11.5px] leading-relaxed"
                  style={{ color: 'var(--text-secondary)' }}
                >
                  This node is monitored via direct read-only HTTP inference endpoints (
                  <code className="mono-num">/health</code>,{' '}
                  <code className="mono-num">/v1/models</code>, and{' '}
                  <code className="mono-num">/metrics</code>) with no SSH access required. Host GPU
                  utilization, CPU load, memory, thermals, fans, storage, and RDMA counters are not
                  exposed over HTTP and are honestly omitted.
                </p>
              ) : (
                <p
                  className="max-w-2xl text-[11.5px] leading-relaxed"
                  style={{ color: 'var(--text-secondary)' }}
                >
                  This LuceBox node is monitored via its read-only HTTP inference API
                  (<code className="mono-num">/health</code>, <code className="mono-num">/v1/models</code>,
                  and optional <code className="mono-num">/v1/lucebox/thermal</code> &amp;{' '}
                  <code className="mono-num">/v1/residency</code>) plus its management health endpoint
                  (no SSH access required). Host GPU utilization, CPU load, unified memory, thermals,
                  fans, storage, and RDMA counters are not exposed over HTTP and are honestly omitted.
                </p>
              )}
            </div>
          </div>
          {webUiHref && (
            <a
              href={webUiHref}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex shrink-0 items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90"
              style={{
                backgroundColor: 'var(--accent)',
                color: 'var(--text-inverse)',
              }}
            >
              <span>
                {isLucebox
                  ? `Open LuceBox Manage${webUiPortLabel ? ` (${webUiPortLabel})` : ''}`
                  : `Open Web UI${webUiPortLabel ? ` (${webUiPortLabel})` : ''}`}
              </span>
              <ExternalLink className="h-3.5 w-3.5" />
            </a>
          )}
        </section>
      )}

      {/* LuceBox Live /v1/lucebox/thermal & /v1/residency HTTP Telemetry */}
      {isHttpOnlyAppliance && hasLuceboxLiveHttpStats && (
        <section className="panel rounded-xl p-4" aria-label="LuceBox Live HTTP Telemetry">
          <PanelHeader
            title="LuceBox Live HTTP Telemetry"
            icon={<Sparkles className="h-3.5 w-3.5" />}
            right={
              <div className="flex flex-wrap items-center gap-1.5">
                {luceboxPhase && (
                  <Pill tone={luceboxPhase !== 'idle' ? 'accent' : 'neutral'}>
                    phase: {luceboxPhase}
                  </Pill>
                )}
                {luceboxResidentState && (
                  <Pill tone="info">residency: {luceboxResidentState}</Pill>
                )}
              </div>
            }
          />
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">
            <SpecBox
              label="EMA Decode"
              value={luceboxEmaDecodeTps !== null ? `${fmtTps(luceboxEmaDecodeTps)} t/s` : DASH}
              sub={
                isNum(primaryLuceboxEngine?.decodeTps)
                  ? `live ${fmtTps(primaryLuceboxEngine!.decodeTps)} t/s`
                  : undefined
              }
              accent={luceboxEmaDecodeTps !== null && luceboxEmaDecodeTps > 0}
            />
            <SpecBox
              label="EMA Prefill"
              value={luceboxEmaPrefillTps !== null ? `${fmtTps(luceboxEmaPrefillTps)} t/s` : DASH}
              sub={
                isNum(primaryLuceboxEngine?.prefillTps)
                  ? `live ${fmtTps(primaryLuceboxEngine!.prefillTps)} t/s`
                  : undefined
              }
            />
            <SpecBox
              label="Active / Queued"
              value={`${luceboxActiveReqs ?? 0} / ${luceboxQueuedReqs ?? 0}`}
              sub={luceboxPhase ? `phase ${luceboxPhase}` : undefined}
            />
            <SpecBox
              label="Duty (60s)"
              value={luceboxDuty60s !== null ? fmtPct(luceboxDuty60s * (luceboxDuty60s <= 1 ? 100 : 1), 0) : DASH}
              sub="thermal duty"
            />
            <SpecBox
              label="Resident VRAM/GTT"
              value={luceboxVramGiB !== null ? `${luceboxVramGiB.toFixed(1)} GiB` : DASH}
              valueColor={luceboxVramGiB !== null ? 'var(--mem-gpu)' : undefined}
              sub={
                luceboxResidentGpuCount !== null
                  ? `${luceboxResidentGpuCount} ${luceboxResidentGpuCount === 1 ? 'GPU' : 'GPUs'}`
                  : luceboxResidentState ?? undefined
              }
            />
          </div>
          {luceboxResidentGpus && (
            <div
              className="mono-num mt-2.5 flex items-center justify-between gap-2 rounded-lg px-3 py-1.5 text-[11px]"
              style={{
                backgroundColor: 'var(--bg-inset)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
            >
              <span className="text-[10px] font-semibold uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
                Per-GPU Residency
              </span>
              <span className="truncate font-medium" style={{ color: 'var(--mem-gpu)' }} title={luceboxResidentGpus}>
                {luceboxResidentGpus}
              </span>
            </div>
          )}
        </section>
      )}

      {/* Row 1: GPU & Telemetry Interactive History + GPU Specs & Compute Processes */}
      {!isHttpOnlyAppliance && (
      <section className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="panel rounded-xl p-4 xl:col-span-8">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1">
              {metricTabs.map((tab) => {
                const active = effectiveChartTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setChartTab(tab.id)}
                    className="rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors"
                    style={{
                      backgroundColor: active
                        ? tab.id === 'ane'
                          ? 'var(--status-cyan-soft)'
                          : 'var(--accent-soft)'
                        : 'transparent',
                      color: active
                        ? tab.id === 'ane'
                          ? 'var(--status-cyan)'
                          : 'var(--accent)'
                        : 'var(--text-secondary)',
                      border: active
                        ? tab.id === 'ane'
                          ? '1px solid color-mix(in srgb, var(--status-cyan) 40%, transparent)'
                          : '1px solid var(--accent-border)'
                        : '1px solid transparent',
                    }}
                  >
                    {tab.label}
                  </button>
                );
              })}
            </div>

            <div className="flex items-center gap-2">
              {historyLoading && (
                <span className="mono-num text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                  Loading {range}…
                </span>
              )}
              <div
                className="flex items-center rounded-md p-0.5 text-[10.5px]"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                {(['2h', '24h'] as const).map((r) => (
                  <button
                    key={r}
                    type="button"
                    onClick={() => setRange(r)}
                    className="mono-num rounded px-2 py-0.5 font-medium"
                    style={{
                      backgroundColor: range === r ? 'var(--bg-elevated)' : 'transparent',
                      color: range === r ? 'var(--text-primary)' : 'var(--text-muted)',
                    }}
                  >
                    {r}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {historyError && (
            <div
              className="mb-2.5 rounded-md px-2.5 py-1.5 text-[11px]"
              style={{
                backgroundColor: 'var(--status-warning-soft)',
                color: 'var(--status-warning)',
              }}
            >
              Unable to load persisted {range} history ({historyError}) — showing live buffer only.
            </div>
          )}

          <InteractiveAreaChart
            timestamps={chartConfig.timestamps}
            series={chartConfig.series}
            min={chartConfig.min}
            max={chartConfig.max}
            yAxisFormat={chartConfig.yAxisFormat}
            height={210}
            minGapMs={range === '24h' ? 180_000 : 30_000}
            emptyLabel={
              historyLoading
                ? `Loading ${range} telemetry history…`
                : effectiveChartTab === 'ane' && !isNum(nodeAnePowerW) && !isNum(nodeAneUtilPct)
                  ? 'ANE telemetry unavailable — install mactop on host for live ANE power & utilization history'
                  : 'Collecting telemetry samples…'
            }
            ariaLabel={`${node.name} ${activeTabLabel} (${range})`}
          />
        </div>

        {/* GPU Specs & Compute Processes */}
        <div className="panel flex flex-col justify-between rounded-xl p-4 xl:col-span-4">
          <div>
            <PanelHeader
              title="GPU Telemetry & Processes"
              icon={<Cpu className="h-3.5 w-3.5" />}
              right={
                <div className="flex items-center gap-1.5">
                  {node.gpu?.devices && node.gpu.devices.length > 1 && (
                    <Pill tone="info">{node.gpu.devices.length} GPUs</Pill>
                  )}
                  {node.gpu?.pstate ? (
                    <Pill tone={node.gpu.throttling ? 'warning' : 'neutral'}>
                      {node.gpu.pstate}
                      {node.gpu.throttling ? ' · THROTTLED' : ''}
                    </Pill>
                  ) : null}
                </div>
              }
            />

            <div className="grid grid-cols-3 gap-2 text-xs">
              <SpecBox label="GPU Util" value={fmtPct(node.gpu?.utilPct)} accent />
              <SpecBox label="Temp" value={fmtTemp(node.gpu?.tempC)} />
              <SpecBox
                label={isApple ? 'Total Power' : 'Power'}
                value={
                  isApple
                    ? fmtWatts(
                        node.gpu?.systemPowerW ??
                          node.cpu?.packagePowerW ??
                          node.gpu?.powerW,
                      )
                    : fmtWatts(node.gpu?.powerW ?? node.cpu?.packagePowerW)
                }
                sub={
                  isApple
                    ? isNum(node.gpu?.powerW)
                      ? isNum(nodeAnePowerW) && nodeAnePowerW > 0
                        ? `GPU ${fmtWatts(node.gpu!.powerW!)} · ANE ${fmtWatts(nodeAnePowerW, nodeAnePowerW < 1 ? 2 : 1)}`
                        : `GPU ${fmtWatts(node.gpu!.powerW!)}`
                      : isNum(nodeAnePowerW)
                        ? `ANE ${fmtWatts(nodeAnePowerW, nodeAnePowerW > 0 && nodeAnePowerW < 1 ? 2 : 1)}`
                        : undefined
                    : isNum(node.gpu?.powerAvgW)
                      ? `avg ${fmtWatts(node.gpu?.powerAvgW)}`
                      : undefined
                }
              />
              <SpecBox
                label={isNum(node.gpu?.dramBandwidthGBs) ? 'DRAM BW' : 'SM Clock'}
                value={
                  isNum(node.gpu?.dramBandwidthGBs)
                    ? `${Math.round(node.gpu!.dramBandwidthGBs!)} GB/s`
                    : fmtClock(node.gpu?.smClockMhz)
                }
                sub={
                  isNum(node.gpu?.dramReadGBs) && isNum(node.gpu?.dramWriteGBs)
                    ? `R ${Math.round(node.gpu!.dramReadGBs!)} / W ${Math.round(node.gpu!.dramWriteGBs!)}`
                    : isNum(node.gpu?.maxSmClockMhz)
                      ? `max ${fmtClock(node.gpu?.maxSmClockMhz)}`
                      : undefined
                }
              />
              <SpecBox
                label="CPU Load"
                value={fmtPct(node.cpu?.utilPct)}
                sub={
                  node.cpu?.clusterUtil &&
                  (isNum(node.cpu.clusterUtil.s) ||
                    isNum(node.cpu.clusterUtil.p) ||
                    isNum(node.cpu.clusterUtil.e))
                    ? [
                        isNum(node.cpu.clusterUtil.s)
                          ? `S ${Math.round(node.cpu.clusterUtil.s)}%`
                          : null,
                        isNum(node.cpu.clusterUtil.p)
                          ? `P ${Math.round(node.cpu.clusterUtil.p)}%`
                          : null,
                        isNum(node.cpu.clusterUtil.e)
                          ? `E ${Math.round(node.cpu.clusterUtil.e)}%`
                          : null,
                      ]
                        .filter(Boolean)
                        .join(' · ')
                    : node.cpu?.loadAvg
                      ? node.cpu.loadAvg.map((x) => x.toFixed(1)).join(' ')
                      : undefined
                }
              />
              {isApple ? (
                (() => {
                  const appleDramPowerW =
                    node.gpu?.dramPowerW ?? node.cpu?.dramPowerW ?? null;
                  const appleCpuPowerW =
                    node.cpu?.cpuPowerW ?? node.cpu?.powerW ?? null;
                  if (isNum(appleDramPowerW)) {
                    return (
                      <SpecBox
                        label={isNum(appleCpuPowerW) ? 'DRAM / CPU' : 'DRAM Power'}
                        value={fmtWatts(appleDramPowerW)}
                        sub={
                          isNum(appleCpuPowerW)
                            ? `CPU ${fmtWatts(appleCpuPowerW)}`
                            : isNum(nodeAnePowerW)
                              ? `ANE ${fmtWatts(nodeAnePowerW, nodeAnePowerW > 0 && nodeAnePowerW < 1 ? 2 : 1)}`
                              : undefined
                        }
                      />
                    );
                  }
                  if (isNum(appleCpuPowerW)) {
                    return (
                      <SpecBox
                        label={isNum(nodeAnePowerW) ? 'CPU / ANE' : 'CPU Power'}
                        value={fmtWatts(appleCpuPowerW)}
                        sub={
                          isNum(nodeAnePowerW)
                            ? `ANE ${fmtWatts(nodeAnePowerW, nodeAnePowerW > 0 && nodeAnePowerW < 1 ? 2 : 1)}`
                            : undefined
                        }
                      />
                    );
                  }
                  return <SpecBox label="DRAM / CPU" value={DASH} />;
                })()
              ) : (
                <SpecBox
                  label={
                    isNum(node.gpu?.systemPowerW) || isNum(node.gpu?.dramPowerW)
                      ? 'Sys / DRAM'
                      : 'PCIe'
                  }
                  value={
                    isNum(node.gpu?.systemPowerW)
                      ? fmtWatts(node.gpu?.systemPowerW)
                      : node.gpu?.pcie?.gen && node.gpu?.pcie?.width
                        ? `Gen${node.gpu.pcie.gen} ×${node.gpu.pcie.width}`
                        : DASH
                  }
                  sub={
                    isNum(node.gpu?.dramPowerW)
                      ? `DRAM ${fmtWatts(node.gpu?.dramPowerW)}`
                      : undefined
                  }
                />
              )}
            </div>

            {node.gpu && node.gpu.throttleReasons.length > 0 && (
              <div className="mt-2.5 flex flex-wrap gap-1">
                {node.gpu.throttleReasons.map((r) => (
                  <AlertChip key={r} severity="warning" label={`Throttle: ${r}`} />
                ))}
              </div>
            )}
          </div>

          {/* Compute Processes Table */}
          <div className="mt-3.5 border-t pt-3" style={{ borderColor: 'var(--border-subtle)' }}>
            <div
              className="mb-1.5 flex items-center justify-between text-[10.5px] font-semibold uppercase tracking-wider"
              style={{ color: 'var(--text-muted)' }}
            >
              <span>
                {node.platform === 'apple-silicon'
                  ? 'Top Processes (RSS)'
                  : 'GPU Compute Processes'}
              </span>
              <span className="mono-num">{node.gpu?.processes.length ?? 0}</span>
            </div>
            {node.gpu && node.gpu.processes.length > 0 ? (
              <div className="max-h-36 overflow-y-auto">
                <table className="w-full text-left text-[11px]">
                  <thead>
                    <tr style={{ color: 'var(--text-muted)' }}>
                      <th className="pb-1 font-medium">PID</th>
                      <th className="pb-1 font-medium">Process</th>
                      <th className="pb-1 text-right font-medium">
                        {node.platform === 'apple-silicon' ? 'Mem / RSS' : 'GPU Mem'}
                      </th>
                    </tr>
                  </thead>
                  <tbody className="mono-num divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
                    {node.gpu.processes.map((proc) => (
                      <tr key={proc.pid}>
                        <td className="py-1 pr-2" style={{ color: 'var(--text-muted)' }}>
                          {proc.pid}
                        </td>
                        <td
                          className="max-w-[170px] truncate py-1 pr-2 font-sans font-medium"
                          style={{ color: 'var(--text-primary)' }}
                          title={proc.command || proc.name}
                        >
                          {proc.name}
                        </td>
                        <td className="py-1 text-right font-semibold" style={{ color: 'var(--mem-gpu)' }}>
                          {fmtMiB(proc.gpuMemMiB ?? proc.rssMiB)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="py-3 text-center text-[11px]" style={{ color: 'var(--text-muted)' }}>
                No active GPU compute processes
              </div>
            )}
          </div>
        </div>
      </section>
      )}

      {/* Row 1.25: Multi-GPU Per-Device Breakdown (e.g. Dual-GPU LuceBox R9700 + Radeon 8060S or Multi-GPU Linux) */}
      {!isHttpOnlyAppliance && node.gpu?.devices && node.gpu.devices.length > 1 && (
        <MultiGpuDevicesSection
          devices={node.gpu.devices}
          dimClass={offline ? 'opacity-65 saturate-50' : stale ? 'opacity-80 saturate-75' : ''}
        />
      )}

      {/* Row 1.5 (Apple Silicon): CPU Clusters & Apple Neural Engine (ANE) */}
      {isApple && (
        <AppleSiliconComputeSection
          node={node}
          dimClass={offline ? 'opacity-65 saturate-50' : stale ? 'opacity-80 saturate-75' : ''}
        />
      )}

      {/* Row 2: Discrete VRAM & Unified/System Memory Breakdown */}
      {!isHttpOnlyAppliance && (
      <section className={`panel rounded-xl p-4 ${offline ? 'opacity-65 saturate-50' : stale ? 'opacity-80 saturate-75' : ''}`}>
        <PanelHeader
          title={
            discreteVram
              ? node.memory?.unified
                ? 'Discrete VRAM & Unified Memory'
                : 'Discrete VRAM & System Memory'
              : node.memory?.unified
                ? 'Unified Memory Pool'
                : 'System Memory'
          }
          icon={<Layers className="h-3.5 w-3.5" />}
          right={
            node.memory && (
              <Pill tone={pressureTone}>
                pressure: {pressureKnown ? pressureLevel : DASH}
              </Pill>
            )
          }
        />

        <div className="space-y-4">
          {discreteVram && (
            <div
              className="rounded-lg p-3"
              style={{
                backgroundColor: 'var(--bg-inset)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <DiscreteVramBar vram={discreteVram} showLegend />
            </div>
          )}

          <SegmentedMemoryBar
            memory={node.memory}
            label={hostMemBarLabel}
            showLegend
          />
        </div>

        {node.memory && (
          <div className="mt-3.5 grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-6">
            <SpecBox label="Total" value={fmtGiB(node.memory.totalBytes)} />
            <SpecBox label="Active Used" value={fmtGiB(node.memory.usedBytes)} />
            <SpecBox
              label="Available"
              value={fmtGiB(node.memory.availableBytes)}
              accent={(node.memory.availableBytes ?? 1e12) < 3 * 1024 ** 3}
            />
            {discreteVram && !node.memory.unified ? (
              <SpecBox
                label="Discrete VRAM"
                value={fmtGiB(discreteVram.usedBytes)}
                valueColor="var(--mem-gpu)"
                sub={`of ${fmtGiB(discreteVram.totalBytes)}`}
              />
            ) : (
              <SpecBox
                label={discreteVram && node.memory.unified ? 'GPU Shared (APU)' : 'GPU Compute'}
                value={fmtGiB(node.memory.gpuUsedBytes)}
              />
            )}
            <SpecBox label="Page Cache" value={fmtGiB(node.memory.cachedBytes)} />
            <SpecBox
              label="Swap"
              value={
                isNum(node.memory.swapTotalBytes) && node.memory.swapTotalBytes > 0
                  ? `${fmtGiB(node.memory.swapUsedBytes ?? 0)} / ${fmtGiB(node.memory.swapTotalBytes)}`
                  : 'None'
              }
            />
          </div>
        )}
      </section>
      )}

      {/* Row 3: Inference Engines Section */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2
            className="text-xs font-semibold uppercase tracking-wider"
            style={{ color: 'var(--text-secondary)' }}
          >
            Inference Engines ({node.engines.length})
          </h2>
          {node.engines.length > 0 && (
            <span className="mono-num text-[11px]" style={{ color: 'var(--text-muted)' }}>
              Total decode:{' '}
              {fmtTps(node.engines.reduce((sum, e) => sum + (e.decodeTps ?? 0), 0))} tok/s
            </span>
          )}
        </div>

        {node.engines.length > 0 ? (
          <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
            {(() => {
              const nonSidecarCount = node.engines.filter((e) => e.role !== 'sidecar').length;
              const generatingCount = node.engines.filter(
                (e) => isNum(e.decodeTps) && e.decodeTps > 0.1,
              ).length;
              return node.engines.map((eng) => {
                const allowSpark =
                  !offline &&
                  isNum(eng.decodeTps) &&
                  (eng.decodeTps > 0.1 || generatingCount === 0);
                return (
                  <EngineDetailCard
                    key={eng.id}
                    engine={eng}
                    nodeName={node.name}
                    history={node.recentHistory}
                    allowHistorySparkline={allowSpark}
                    isNodeAggregateHistory={nonSidecarCount > 1}
                    nodeStatus={node.status}
                    nodeStale={stale}
                    nodeObservedAt={observedAt}
                  />
                );
              });
            })()}
          </div>
        ) : (
          <div
            className="panel rounded-xl p-6 text-center text-xs"
            style={{ color: 'var(--text-muted)' }}
          >
            No active inference servers discovered on {node.name}.
          </div>
        )}
      </section>

      {/* Row 4: ConnectX-7 RoCEv2 & Network + Thermals & Fans */}
      {!isHttpOnlyAppliance && (
      <>
      <section className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        {/* ConnectX-7 RoCEv2 & Network */}
        <div className="panel rounded-xl p-4 xl:col-span-7">
          <PanelHeader
            title={
              node.platform === 'apple-silicon'
                ? 'Thunderbolt RDMA & Network'
                : node.platform === 'lucebox' && node.rdma.length === 0
                  ? 'Network Interfaces'
                  : 'ConnectX-7 RoCEv2 & Network'
            }
            icon={<Network className="h-3.5 w-3.5" />}
            right={
              node.rdma.length > 0 ? (
                <Pill tone={node.platform === 'apple-silicon' ? 'violet' : 'info'}>
                  {node.rdma.length}× RDMA {node.platform === 'apple-silicon' ? 'Ports' : 'HCAs'}
                </Pill>
              ) : undefined
            }
          />

          {node.rdma.length > 0 && (
            <div className="mb-4 overflow-x-auto">
              <table className="w-full border-collapse text-left text-[11.5px]">
                <thead>
                  <tr
                    className="border-b text-[10px] uppercase tracking-wider"
                    style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}
                  >
                    <th className="pb-1.5 pr-2 font-medium">HCA / Netdev</th>
                    <th className="pb-1.5 px-2 font-medium">Link</th>
                    <th className="pb-1.5 px-2 font-medium">Peer</th>
                    <th className="pb-1.5 px-2 text-right font-medium">Net RX/TX</th>
                    <th className="pb-1.5 px-2 text-right font-medium">RDMA RX/TX</th>
                    <th className="pb-1.5 pl-2 text-right font-medium">Err</th>
                  </tr>
                </thead>
                <tbody className="mono-num divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
                  {node.rdma.map((r) => {
                    const isUp =
                      r.state.toUpperCase().includes('ACTIVE') ||
                      r.state.toUpperCase() === 'UP';
                    return (
                      <tr key={`${r.hca}:${r.port}`}>
                        <td className="py-2 pr-2">
                          <div className="font-semibold" style={{ color: 'var(--text-primary)' }}>
                            {r.hca}
                          </div>
                          <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
                            {r.netdev ?? DASH}
                            {r.ip ? ` · ${r.ip}` : ''}
                          </div>
                        </td>
                        <td className="px-2 py-2">
                          <span
                            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-semibold"
                            style={{
                              backgroundColor: isUp
                                ? 'var(--status-success-soft)'
                                : 'var(--status-danger-soft)',
                              color: isUp
                                ? 'var(--status-success)'
                                : 'var(--status-danger)',
                            }}
                          >
                            {isUp ? `${r.rateGbps ?? 200}G UP` : r.state}
                          </span>
                        </td>
                        <td className="px-2 py-2">
                          {r.peerNodeId ? (
                            <Link
                              to={`/node/${encodeURIComponent(r.peerNodeId)}`}
                              className="font-semibold hover:underline"
                              style={{ color: 'var(--accent)' }}
                            >
                              ↔ {r.peerNodeId}
                            </Link>
                          ) : (
                            <span style={{ color: 'var(--text-muted)' }}>{r.subnet ?? DASH}</span>
                          )}
                        </td>
                        <td className="px-2 py-2 text-right" style={{ color: 'var(--text-secondary)' }}>
                          {fmtRateBytes(r.rxBytesPerSec)} / {fmtRateBytes(r.txBytesPerSec)}
                        </td>
                        <td className="px-2 py-2 text-right" style={{ color: 'var(--status-info)' }}>
                          {fmtRateBytes(r.rdmaRxBytesPerSec)} / {fmtRateBytes(r.rdmaTxBytesPerSec)}
                        </td>
                        <td
                          className="py-2 pl-2 text-right"
                          style={{
                            color:
                              r.errorDelta > 0
                                ? 'var(--status-danger)'
                                : r.errors > 0
                                  ? 'var(--status-warning)'
                                  : 'var(--text-muted)',
                          }}
                        >
                          {r.errors}
                          {r.errorDelta > 0 ? ` (+${r.errorDelta})` : ''}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* Standard Interfaces (Wi-Fi / Ethernet / Tailscale / Thunderbolt) */}
          {standardNics.length > 0 && (
            <div>
              <div
                className="mb-1.5 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider"
                style={{ color: 'var(--text-muted)' }}
              >
                <Wifi className="h-3 w-3" />
                <span>Host Interfaces</span>
              </div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                {standardNics.map((nic) => (
                  <div
                    key={nic.name}
                    className="flex items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-[11px]"
                    style={{
                      backgroundColor: 'var(--bg-inset)',
                      border: '1px solid var(--border-subtle)',
                    }}
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <StatusDot
                          status={nic.state === 'up' ? 'online' : 'offline'}
                          size="xs"
                        />
                        <span className="mono-num font-semibold" style={{ color: 'var(--text-primary)' }}>
                          {nic.name}
                        </span>
                        <span className="text-[10px] uppercase" style={{ color: 'var(--text-muted)' }}>
                          {nic.kind}
                        </span>
                      </div>
                      <div className="mono-num mt-0.5 truncate text-[10px]" style={{ color: 'var(--text-muted)' }}>
                        {nic.ip ?? 'No IP'}
                        {isNum(nic.speedMbps) ? ` · ${nic.speedMbps} Mbps` : ''}
                      </div>
                    </div>
                    <div className="mono-num shrink-0 text-right text-[10px]" style={{ color: 'var(--text-secondary)' }}>
                      <div>↓ {fmtRateBytes(nic.rxBytesPerSec)}</div>
                      <div>↑ {fmtRateBytes(nic.txBytesPerSec)}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Thermals & Fans */}
        <div className="panel rounded-xl p-4 xl:col-span-5">
          <PanelHeader
            title="Thermals & Fans"
            icon={<Thermometer className="h-3.5 w-3.5" />}
            right={
              node.thermals?.thermalPressure ? (
                <Pill tone="info">{node.thermals.thermalPressure}</Pill>
              ) : undefined
            }
          />

          {/* Fan RPM Gauges */}
          {node.thermals && node.thermals.fans.length > 0 && (
            <div className="mb-3.5 grid grid-cols-2 gap-2">
              {node.thermals.fans.map((fan) => (
                <div
                  key={fan.name}
                  className="rounded-lg p-2.5"
                  style={{
                    backgroundColor: 'var(--bg-inset)',
                    border: '1px solid var(--border-subtle)',
                  }}
                >
                  <div className="flex items-center justify-between text-[10.5px]">
                    <span className="flex items-center gap-1" style={{ color: 'var(--text-secondary)' }}>
                      <Fan className="h-3 w-3" style={{ color: 'var(--text-muted)' }} />
                      {fan.label}
                    </span>
                    <span className="mono-num font-semibold" style={{ color: 'var(--text-primary)' }}>
                      {isNum(fan.rpm) ? `${Math.round(fan.rpm)} RPM` : DASH}
                    </span>
                  </div>
                  <MicroBar
                    value={fan.rpm}
                    max={6000}
                    color="var(--status-info)"
                    warnAt={4800}
                    dangerAt={5600}
                    height={4}
                    className="mt-2"
                  />
                </div>
              ))}
            </div>
          )}

          {/* Grouped hwmon Sensors */}
          {node.thermals && node.thermals.sensors.length > 0 ? (
            <div className="space-y-3">
              {THERMAL_GROUPS.map((grp) => {
                const sensors = node.thermals!.sensors.filter((sn) =>
                  grp.key.includes(sn.category),
                );
                if (sensors.length === 0) return null;
                const grpTitle =
                  grp.key.includes('nic') && node.platform === 'apple-silicon'
                    ? 'Thunderbolt / Interconnect'
                    : grp.title;
                return (
                  <div key={grp.title}>
                    <div
                      className="mb-1 text-[10px] font-semibold uppercase tracking-wider"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      {grpTitle}
                    </div>
                    <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3">
                      {sensors.map((sn) => {
                        const hot = sn.tempC >= 82;
                        const warm = sn.tempC >= 72;
                        return (
                          <div
                            key={`${sn.name}-${sn.label}`}
                            className="flex items-center justify-between gap-1.5 rounded-md px-2 py-1 text-[11px]"
                            style={{ backgroundColor: 'var(--bg-inset)' }}
                          >
                            <span
                              className="truncate text-[10.5px]"
                              style={{ color: 'var(--text-secondary)' }}
                              title={sn.name}
                            >
                              {sn.label}
                            </span>
                            <span
                              className="mono-num shrink-0 font-semibold"
                              style={{
                                color: hot
                                  ? 'var(--status-danger)'
                                  : warm
                                    ? 'var(--status-warning)'
                                    : 'var(--text-primary)',
                              }}
                            >
                              {sn.tempC.toFixed(0)}°C
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="py-6 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
              No thermal sensors exposed
            </div>
          )}
        </div>
      </section>

      {/* Row 5: Storage + Containers & Services */}
      <section className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        {/* Storage Volumes & Disk I/O */}
        <div className="panel rounded-xl p-4 xl:col-span-5">
          <PanelHeader
            title="Storage & Disk I/O"
            icon={<HardDrive className="h-3.5 w-3.5" />}
            right={
              <Link
                to="/storage"
                className="text-[11px] font-medium transition-colors hover:underline"
                style={{ color: 'var(--accent)' }}
              >
                All Storage →
              </Link>
            }
          />

          <div className="space-y-2.5">
            {node.storage.length > 0 ? (
              node.storage.map((vol, idx) => (
                <div
                  key={vol.volumeId ?? `${vol.mount}:${vol.fsId ?? vol.device}:${idx}`}
                  className="rounded-lg p-2.5"
                  style={{
                    backgroundColor: 'var(--bg-inset)',
                    border: '1px solid var(--border-subtle)',
                  }}
                >
                  <div className="flex items-baseline justify-between gap-2 text-[11.5px]">
                    <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                      <span className="mono-num font-semibold" style={{ color: 'var(--text-primary)' }}>
                        {vol.mount}
                      </span>
                      {vol.scope === 'network' && <Pill tone="violet">NAS</Pill>}
                      <span className="mono-num text-[10px]" style={{ color: 'var(--text-muted)' }}>
                        {vol.device} {vol.fsType ? `(${vol.fsType})` : ''}
                      </span>
                    </div>
                    <div className="mono-num shrink-0 text-[11px]" style={{ color: 'var(--text-secondary)' }}>
                      {fmtStorage(vol.usedBytes)} / {fmtStorage(vol.totalBytes)}{' '}
                      <strong style={{ color: 'var(--text-primary)' }}>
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
              ))
            ) : (
              <div className="py-4 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
                No volumes reported
              </div>
            )}
          </div>

          {node.diskIo.length > 0 && (
            <div className="mt-3 border-t pt-2.5" style={{ borderColor: 'var(--border-subtle)' }}>
              <div
                className="mb-1 text-[10px] font-semibold uppercase tracking-wider"
                style={{ color: 'var(--text-muted)' }}
              >
                Block I/O
              </div>
              <div className="space-y-1">
                {node.diskIo.slice(0, 4).map((d) => (
                  <div
                    key={d.device}
                    className="mono-num flex items-center justify-between text-[11px]"
                    style={{ color: 'var(--text-secondary)' }}
                  >
                    <span>{d.device}</span>
                    <span>
                      R {fmtRateBytes(d.readBytesPerSec)} · W {fmtRateBytes(d.writeBytesPerSec)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Containers & Listening Services */}
        <div className="panel rounded-xl p-4 xl:col-span-7">
          <PanelHeader
            title="Containers & Services"
            icon={<Box className="h-3.5 w-3.5" />}
            right={
              <span className="mono-num text-[11px]" style={{ color: 'var(--text-muted)' }}>
                {node.containers.length} containers · {node.listeningPorts.length} ports
              </span>
            }
          />

          {node.containers.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-[11.5px]">
                <thead>
                  <tr
                    className="border-b text-[10px] uppercase tracking-wider"
                    style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}
                  >
                    <th className="pb-1.5 pr-2 font-medium">Container</th>
                    <th className="pb-1.5 px-2 font-medium">Image</th>
                    <th className="pb-1.5 pl-2 text-right font-medium">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
                  {node.containers.map((c) => {
                    const running = c.state.toLowerCase() === 'running';
                    return (
                      <tr key={c.id}>
                        <td className="py-1.5 pr-2">
                          <div className="flex items-center gap-1.5">
                            <StatusDot
                              status={running ? 'online' : 'offline'}
                              size="xs"
                            />
                            <span className="mono-num font-semibold" style={{ color: 'var(--text-primary)' }}>
                              {c.name}
                            </span>
                          </div>
                        </td>
                        <td
                          className="mono-num max-w-[220px] truncate px-2 py-1.5 text-[10.5px]"
                          style={{ color: 'var(--text-muted)' }}
                          title={c.image}
                        >
                          {c.image}
                        </td>
                        <td
                          className="mono-num py-1.5 pl-2 text-right text-[10.5px]"
                          style={{
                            color: running
                              ? 'var(--status-success)'
                              : 'var(--text-muted)',
                          }}
                        >
                          {c.status}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="py-4 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
              No Docker containers running
            </div>
          )}

          {node.listeningPorts.length > 0 && (
            <div className="mt-3 border-t pt-2.5" style={{ borderColor: 'var(--border-subtle)' }}>
              <div
                className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider"
                style={{ color: 'var(--text-muted)' }}
              >
                Listening TCP Ports
              </div>
              <div className="flex flex-wrap gap-1.5">
                {node.listeningPorts.slice(0, 14).map((lp) => (
                  <Pill key={`${lp.bind}:${lp.port}`}>
                    :{lp.port}
                    {lp.process ? ` ${lp.process}` : ''}
                  </Pill>
                ))}
              </div>
            </div>
          )}
        </div>
      </section>
      </>
      )}

      {/* Honest Availability Notice */}
      {node.unavailable.length > 0 && (
        <section
          className="flex flex-wrap items-center gap-2 rounded-xl border px-3.5 py-2.5 text-[11px]"
          style={{
            backgroundColor: 'var(--bg-inset)',
            borderColor: 'var(--border-subtle)',
            color: 'var(--text-muted)',
          }}
        >
          <Info className="h-3.5 w-3.5 shrink-0" />
          <span className="font-medium" style={{ color: 'var(--text-secondary)' }}>
            Unavailable hardware counters:
          </span>
          {node.unavailable.map((u) => (
            <span key={u.metric} className="mono-num" title={u.reason}>
              {u.metric} ({u.reason})
            </span>
          ))}
        </section>
      )}

      {editOpen && (
        <AddNodeModal
          key={editModalState.sessionKey}
          open={editOpen}
          onClose={() => closeEditSession(editModalState.sessionKey)}
          onDeleted={() => navigate('/')}
          editingNode={editModalState.editingNode}
          editNodeId={editModalState.editNodeId}
          editNodeName={editModalState.editNodeName}
          configLoadRequired={editModalState.configLoadRequired}
          configLoadError={editModalState.configLoadError}
        />
      )}
    </div>
  );
}

function MultiGpuDevicesSection({
  devices,
  dimClass,
}: {
  devices: GpuDeviceMetrics[];
  dimClass: string;
}) {
  return (
    <section
      className={`panel rounded-xl p-4 ${dimClass}`}
      aria-label="Per-GPU Breakdown"
    >
      <PanelHeader
        title={`GPU Devices (${devices.length})`}
        icon={<Cpu className="h-3.5 w-3.5" />}
        right={
          <Pill tone="info">
            Total{' '}
            {fmtWatts(
              devices.reduce((acc, d) => acc + (isNum(d.powerW) ? d.powerW : 0), 0),
              0,
            )}
          </Pill>
        }
      />

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        {devices.map((dev) => {
          const memPct =
            isNum(dev.vramUsedBytes) && isNum(dev.vramTotalBytes) && dev.vramTotalBytes > 0
              ? Math.min(100, (dev.vramUsedBytes / dev.vramTotalBytes) * 100)
              : null;
          const utilActive = isNum(dev.utilPct) && dev.utilPct >= 5;
          return (
            <div
              key={`${dev.index}-${dev.uuid ?? dev.name ?? 'gpu'}`}
              className="rounded-lg p-3"
              style={{
                backgroundColor: 'var(--bg-inset)',
                border: `1px solid ${
                  utilActive ? 'var(--accent-border)' : 'var(--border-subtle)'
                }`,
              }}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-2">
                  <span
                    className="mono-num shrink-0 rounded px-1.5 py-0.5 text-[10px] font-bold"
                    style={{
                      backgroundColor: utilActive ? 'var(--accent-soft)' : 'var(--bg-elevated)',
                      color: utilActive ? 'var(--accent)' : 'var(--text-secondary)',
                    }}
                  >
                    GPU {dev.index}
                  </span>
                  <span
                    className="truncate text-xs font-semibold"
                    style={{ color: 'var(--text-primary)' }}
                    title={dev.name ?? undefined}
                  >
                    {dev.name ?? `GPU ${dev.index}`}
                  </span>
                </div>
                <div className="flex shrink-0 items-center gap-1.5">
                  {dev.throttling && <Pill tone="warning">THROTTLED</Pill>}
                  <span
                    className="mono-num text-sm font-bold"
                    style={{ color: utilActive ? 'var(--accent)' : 'var(--text-primary)' }}
                  >
                    {fmtPct(dev.utilPct, 0)}
                  </span>
                </div>
              </div>

              <MicroBar
                value={dev.utilPct}
                max={100}
                color={utilActive ? 'var(--accent)' : 'var(--status-info)'}
                height={5}
                className="mt-2"
              />

              {isNum(dev.vramTotalBytes) && dev.vramTotalBytes > 0 && (
                <div className="mt-2.5 space-y-1">
                  <div className="mono-num flex items-center justify-between text-[10.5px]">
                    <span style={{ color: 'var(--text-muted)' }}>
                      {dev.unifiedMemory ? 'Unified GTT' : 'VRAM'}
                    </span>
                    <span style={{ color: 'var(--text-secondary)' }}>
                      <strong style={{ color: 'var(--mem-gpu)' }}>
                        {fmtGiB(dev.vramUsedBytes)}
                      </strong>{' '}
                      / {fmtGiB(dev.vramTotalBytes)}
                      {memPct !== null ? ` (${Math.round(memPct)}%)` : ''}
                    </span>
                  </div>
                  <MicroBar
                    value={memPct}
                    max={100}
                    color="var(--mem-gpu)"
                    warnAt={85}
                    dangerAt={95}
                    height={4}
                  />
                </div>
              )}

              <div className="mt-2.5 grid grid-cols-3 gap-2">
                <SpecBox label="Temp" value={fmtTemp(dev.tempC)} />
                <SpecBox
                  label="Power"
                  value={fmtWatts(dev.powerW)}
                  sub={
                    isNum(dev.powerLimitW) ? `cap ${fmtWatts(dev.powerLimitW, 0)}` : undefined
                  }
                />
                <SpecBox
                  label="Clock"
                  value={fmtClock(dev.smClockMhz ?? dev.graphicsClockMhz)}
                  sub={
                    dev.pcie?.gen && dev.pcie?.width
                      ? `Gen${dev.pcie.gen} ×${dev.pcie.width}`
                      : undefined
                  }
                />
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function SpecBox({
  label,
  value,
  sub,
  accent = false,
  valueColor,
}: {
  label: string;
  value: string;
  sub?: string;
  accent?: boolean;
  valueColor?: string;
}) {
  return (
    <div
      className="rounded-lg px-2.5 py-2"
      style={{
        backgroundColor: 'var(--bg-inset)',
        border: '1px solid var(--border-subtle)',
      }}
    >
      <div className="text-[9.5px] uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
        {label}
      </div>
      <div
        className="mono-num mt-0.5 truncate text-xs font-semibold"
        style={{ color: valueColor ?? (accent ? 'var(--accent)' : 'var(--text-primary)') }}
      >
        {value}
      </div>
      {sub && (
        <div className="mono-num mt-0.5 truncate text-[9.5px]" style={{ color: 'var(--text-muted)' }}>
          {sub}
        </div>
      )}
    </div>
  );
}

interface CpuClusterSpec {
  key: 's' | 'p' | 'e';
  code: string;
  label: string;
  color: string;
  softBg: string;
  cores: number | null;
  utilPct: number | null;
  freqMhz: number | null;
  maxFreqMhz: number | null;
}

interface AneEngineDisplayInfo {
  badgeLabel: string;
  detail: string | null;
  engine: EngineSnapshot | null;
  isLiveActive: boolean;
}

function describeAneEngine(
  engineLabelStr: string | null | undefined,
  node: NodeSnapshot,
): AneEngineDisplayInfo | null {
  const trimmed = (engineLabelStr ?? '').trim();
  if (!trimmed) return null;

  const lower = trimmed.toLowerCase();
  const forgeEngine =
    node.engines.find((e) => e.backend === 'anemll-forge' && e.status !== 'offline') ?? null;
  const omlxEngine =
    node.engines.find((e) => e.backend === 'omlx' && e.status !== 'offline') ?? null;

  if (lower.includes('anemll') || lower.includes('forge')) {
    const extra = forgeEngine?.extra ?? {};
    const backendSummary =
      typeof extra.backendSummary === 'string' ? extra.backendSummary : null;
    const modeMatch = backendSummary?.match(/Mode-\d+\s+ANE/i);
    const aneModeRaw =
      typeof extra.aneBondedCompileMode === 'string' || typeof extra.aneBondedCompileMode === 'number'
        ? String(extra.aneBondedCompileMode)
        : typeof extra.aneMode === 'string'
          ? extra.aneMode
          : null;
    const modeSuffix = modeMatch
      ? modeMatch[0]
      : aneModeRaw
        ? `Mode-${aneModeRaw} ANE`
        : 'ANE';
    const isLiveActive = Boolean(
      forgeEngine &&
        ((isNum(forgeEngine.decodeTps) && forgeEngine.decodeTps > 0.1) ||
          (isNum(forgeEngine.prefillTps) && forgeEngine.prefillTps > 0.1) ||
          (isNum(forgeEngine.activeRequests) && forgeEngine.activeRequests > 0) ||
          (isNum(forgeEngine.slots.running) && forgeEngine.slots.running > 0)),
    );
    return {
      badgeLabel: `ANEMLL-Forge · ${modeSuffix}`,
      detail: backendSummary,
      engine: forgeEngine,
      isLiveActive,
    };
  }

  if (lower.includes('omlx')) {
    const isLiveActive = Boolean(
      omlxEngine &&
        ((isNum(omlxEngine.prefillTps) && omlxEngine.prefillTps > 0.1) ||
          (isNum(omlxEngine.decodeTps) && omlxEngine.decodeTps > 0.1) ||
          (isNum(omlxEngine.activeRequests) && omlxEngine.activeRequests > 0)),
    );
    return {
      badgeLabel: lower.includes('ane_prefill') ? 'oMLX ANE Prefill' : 'oMLX ANE',
      detail: omlxEngine?.model ? `Serving ${fmtShortModelName(omlxEngine.model)}` : null,
      engine: omlxEngine,
      isLiveActive,
    };
  }

  return {
    badgeLabel: trimmed,
    detail: null,
    engine: null,
    isLiveActive: false,
  };
}

function AppleSiliconComputeSection({
  node,
  dimClass,
}: {
  node: NodeSnapshot;
  dimClass: string;
}) {
  const cpu = node.cpu;
  const ane = node.ane;

  const clusters: CpuClusterSpec[] = (
    [
      {
        key: 's' as const,
        code: 'S',
        label: 'Super',
        color: 'var(--accent)',
        softBg: 'var(--accent-soft)',
      },
      {
        key: 'p' as const,
        code: 'P',
        label: 'Performance',
        color: 'var(--mem-cpu)',
        softBg: 'var(--status-violet-soft)',
      },
      {
        key: 'e' as const,
        code: 'E',
        label: 'Efficiency',
        color: 'var(--status-info)',
        softBg: 'var(--status-info-soft)',
      },
    ] as const
  )
    .map((cfg) => ({
      ...cfg,
      cores: isNum(cpu?.clusterCores?.[cfg.key]) ? cpu!.clusterCores![cfg.key]! : null,
      utilPct: isNum(cpu?.clusterUtil?.[cfg.key]) ? cpu!.clusterUtil![cfg.key]! : null,
      freqMhz: isNum(cpu?.clusterFreqMhz?.[cfg.key]) ? cpu!.clusterFreqMhz![cfg.key]! : null,
      maxFreqMhz: isNum(cpu?.clusterMaxFreqMhz?.[cfg.key])
        ? cpu!.clusterMaxFreqMhz![cfg.key]!
        : null,
    }))
    .filter(
      (c) => (c.cores !== null && c.cores > 0) || c.utilPct !== null || c.freqMhz !== null,
    );

  const topologyLabel =
    clusters.some((c) => c.cores !== null && c.cores > 0)
      ? clusters
          .filter((c) => c.cores !== null && c.cores > 0)
          .map((c) => `${c.cores}${c.code}`)
          .join(' · ')
      : isNum(cpu?.cores ?? node.staticInfo.cpuCores)
        ? `${cpu?.cores ?? node.staticInfo.cpuCores} cores`
        : null;

  const hasAnyClusterLive = clusters.some((c) => c.utilPct !== null || c.freqMhz !== null);
  const cpuOnlyPowerW = isNum(cpu?.cpuPowerW) ? cpu!.cpuPowerW! : null;
  const totalSystemPowerW = isNum(node.gpu?.systemPowerW)
    ? node.gpu!.systemPowerW!
    : isNum(cpu?.packagePowerW)
      ? cpu!.packagePowerW!
      : null;
  const cpuTempC = isNum(cpu?.tempC) ? cpu!.tempC! : null;
  const loadAvgStr = cpu?.loadAvg
    ? cpu.loadAvg.map((x) => x.toFixed(2)).join(' / ')
    : DASH;

  const anePowerW = ane?.powerW ?? node.gpu?.anePowerW ?? cpu?.anePowerW ?? null;
  const aneUtilPct = ane?.utilPct ?? node.gpu?.aneActivePct ?? null;
  const aneSource = ane?.source ?? (isNum(anePowerW) || isNum(aneUtilPct) ? 'mactop' : 'unavailable');
  const aneIsLiveNumeric = isNum(anePowerW) || isNum(aneUtilPct);
  const aneIsDrawing =
    (isNum(anePowerW) && anePowerW >= 0.15) || (isNum(aneUtilPct) && aneUtilPct >= 1);
  // Strictly attribute ANE activity ONLY to `ane.activeEngine`; never attribute
  // unrelated ANE power/util to an idle `capableEngine`.
  const activeAneWorkload = describeAneEngine(ane?.activeEngine ?? null, node);
  const idleCapableAneEngine =
    !activeAneWorkload ? describeAneEngine(ane?.capableEngine ?? null, node) : null;
  const showInstallMactopHint = aneSource === 'unavailable' || !aneIsLiveNumeric;

  return (
    <section
      className={`grid grid-cols-1 gap-4 xl:grid-cols-12 ${dimClass}`}
      aria-label="Apple Silicon CPU Clusters and Neural Engine"
    >
      {/* Left: CPU & Core Clusters */}
      <div className="panel rounded-xl p-4 xl:col-span-7">
        <PanelHeader
          title="Apple Silicon CPU & Core Clusters"
          icon={<Cpu className="h-3.5 w-3.5" />}
          right={
            <div className="flex flex-wrap items-center gap-1.5">
              {topologyLabel && <Pill tone="violet">{topologyLabel}</Pill>}
              {isNum(cpu?.utilPct) && (
                <Pill tone={cpu!.utilPct! >= 75 ? 'warning' : 'neutral'}>
                  {Math.round(cpu!.utilPct!)}% total
                </Pill>
              )}
            </div>
          }
        />

        {/* Top CPU KPI Summary Strip */}
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          <SpecBox
            label="Total CPU"
            value={fmtPct(cpu?.utilPct)}
            valueColor={
              isNum(cpu?.utilPct) && cpu!.utilPct! >= 5
                ? 'var(--mem-cpu)'
                : 'var(--text-primary)'
            }
            sub={
              isNum(cpu?.cores ?? node.staticInfo.cpuCores)
                ? `${cpu?.cores ?? node.staticInfo.cpuCores} cores`
                : undefined
            }
          />
          <SpecBox
            label="CPU Power"
            value={fmtWatts(cpuOnlyPowerW, 1)}
            valueColor={isNum(cpuOnlyPowerW) ? 'var(--status-info)' : 'var(--text-muted)'}
            sub={totalSystemPowerW !== null ? `Total ${fmtWatts(totalSystemPowerW, 1)}` : 'Die draw'}
          />
          <SpecBox
            label="CPU Temp"
            value={fmtTemp(cpuTempC)}
            valueColor={
              cpuTempC !== null && cpuTempC >= 85
                ? 'var(--status-danger)'
                : cpuTempC !== null && cpuTempC >= 75
                  ? 'var(--status-warning)'
                  : cpuTempC !== null
                    ? 'var(--text-primary)'
                    : 'var(--text-muted)'
            }
            sub={
              isNum(node.thermals?.maxSocTempC)
                ? `Max SoC ${fmtTemp(node.thermals!.maxSocTempC)}`
                : node.thermals?.thermalPressure ?? undefined
            }
          />
          <SpecBox label="Load Avg" value={loadAvgStr} sub="1m / 5m / 15m" />
        </div>

        {/* Per-Cluster Breakdown Bars (Super / Performance / Efficiency) */}
        <div className="mt-3.5 space-y-2">
          {clusters.length > 0 ? (
            clusters.map((cluster) => (
              <div
                key={cluster.key}
                className="rounded-lg px-3 py-2"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11.5px]">
                  <div className="flex items-center gap-2">
                    <span
                      className="mono-num inline-flex h-4 min-w-[18px] items-center justify-center rounded px-1 text-[10px] font-bold leading-none"
                      style={{
                        backgroundColor: cluster.softBg,
                        color: cluster.color,
                      }}
                    >
                      {cluster.code}
                    </span>
                    <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>
                      {cluster.label}
                    </span>
                    {cluster.cores !== null && (
                      <span
                        className="mono-num text-[10.5px]"
                        style={{ color: 'var(--text-muted)' }}
                      >
                        {cluster.cores} {cluster.cores === 1 ? 'core' : 'cores'}
                      </span>
                    )}
                  </div>

                  <div className="mono-num flex items-baseline gap-2.5 text-[11px]">
                    {cluster.freqMhz !== null && (
                      <span style={{ color: 'var(--text-secondary)' }}>
                        {fmtClock(cluster.freqMhz)}
                        {cluster.maxFreqMhz !== null && (
                          <span style={{ color: 'var(--text-muted)' }}>
                            {' '}
                            / {fmtClock(cluster.maxFreqMhz)}
                          </span>
                        )}
                      </span>
                    )}
                    <span
                      className="min-w-[36px] text-right font-semibold"
                      style={{
                        color:
                          cluster.utilPct !== null
                            ? cluster.utilPct >= 1
                              ? cluster.color
                              : 'var(--text-primary)'
                            : 'var(--text-muted)',
                      }}
                    >
                      {cluster.utilPct !== null ? `${Math.round(cluster.utilPct)}%` : DASH}
                    </span>
                  </div>
                </div>

                <MicroBar
                  value={cluster.utilPct}
                  max={100}
                  color={cluster.color}
                  height={6}
                  className="mt-1.5"
                />
              </div>
            ))
          ) : (
            <div
              className="rounded-lg px-3 py-3 text-center text-[11px]"
              style={{
                backgroundColor: 'var(--bg-inset)',
                color: 'var(--text-muted)',
              }}
            >
              No per-cluster CPU breakdown reported
            </div>
          )}

          {clusters.length > 0 && !hasAnyClusterLive && (
            <div
              className="flex items-center gap-1.5 px-1 text-[10.5px]"
              style={{ color: 'var(--text-muted)' }}
            >
              <Info className="h-3 w-3 shrink-0" />
              <span>
                Cluster core topology discovered via sysctl — install{' '}
                <code className="mono-num" style={{ color: 'var(--text-secondary)' }}>
                  mactop
                </code>{' '}
                for live per-cluster utilization &amp; frequency.
              </span>
            </div>
          )}
        </div>
      </div>

      {/* Right: Apple Neural Engine (ANE) */}
      <div className="panel flex flex-col justify-between rounded-xl p-4 xl:col-span-5">
        <div>
          <PanelHeader
            title="Apple Neural Engine (ANE)"
            icon={<Sparkles className="h-3.5 w-3.5" style={{ color: 'var(--status-cyan)' }} />}
            right={
              <div className="flex items-center gap-1.5">
                {isNum(ane?.clusterCount) && ane!.clusterCount! > 0 && (
                  <Pill tone="neutral">
                    {ane!.clusterCount} {ane!.clusterCount === 1 ? 'cluster' : 'clusters'}
                  </Pill>
                )}
                {aneIsLiveNumeric ? (
                  <Pill tone={aneIsDrawing ? 'cyan' : 'info'}>{aneSource}</Pill>
                ) : activeAneWorkload ? (
                  <Pill tone="cyan">Engine Active</Pill>
                ) : idleCapableAneEngine ? (
                  <Pill tone="neutral">Capable · Idle</Pill>
                ) : (
                  <Pill tone="neutral">Unavailable</Pill>
                )}
              </div>
            }
          />

          {/* ANE Live Power & Utilization Cards */}
          <div className="grid grid-cols-2 gap-2.5">
            <div
              className="rounded-lg p-3"
              style={{
                backgroundColor: 'var(--bg-inset)',
                border: `1px solid ${
                  isNum(anePowerW) && anePowerW >= 0.15
                    ? 'color-mix(in srgb, var(--status-cyan) 38%, transparent)'
                    : 'var(--border-subtle)'
                }`,
              }}
            >
              <div className="flex items-center justify-between text-[9.5px] uppercase tracking-wider">
                <span style={{ color: 'var(--text-muted)' }}>ANE Power</span>
                <Zap
                  className="h-3 w-3"
                  style={{
                    color:
                      isNum(anePowerW) && anePowerW >= 0.15
                        ? 'var(--status-cyan)'
                        : 'var(--text-muted)',
                  }}
                />
              </div>
              <div
                className="mono-num mt-1 text-lg font-bold leading-tight tracking-tight"
                style={{
                  color: isNum(anePowerW)
                    ? anePowerW >= 0.15
                      ? 'var(--status-cyan)'
                      : 'var(--text-primary)'
                    : 'var(--text-muted)',
                }}
              >
                {isNum(anePowerW)
                  ? fmtWatts(anePowerW, anePowerW > 0 && anePowerW < 1 ? 2 : 1)
                  : DASH}
              </div>
              <div
                className="mono-num mt-0.5 truncate text-[10px]"
                style={{ color: 'var(--text-muted)' }}
              >
                {isNum(ane?.maxPowerW)
                  ? `max ${fmtWatts(ane!.maxPowerW!, 1)}`
                  : 'Neural Engine rail'}
              </div>
              <MicroBar
                value={anePowerW}
                max={ane?.maxPowerW ?? 15}
                color="var(--status-cyan)"
                height={4}
                className="mt-2"
              />
            </div>

            <div
              className="rounded-lg p-3"
              style={{
                backgroundColor: 'var(--bg-inset)',
                border: `1px solid ${
                  isNum(aneUtilPct) && aneUtilPct >= 1
                    ? 'color-mix(in srgb, var(--status-cyan) 38%, transparent)'
                    : 'var(--border-subtle)'
                }`,
              }}
            >
              <div className="flex items-center justify-between text-[9.5px] uppercase tracking-wider">
                <span style={{ color: 'var(--text-muted)' }}>ANE Util</span>
                <Sparkles
                  className="h-3 w-3"
                  style={{
                    color:
                      isNum(aneUtilPct) && aneUtilPct >= 1
                        ? 'var(--status-cyan)'
                        : 'var(--text-muted)',
                  }}
                />
              </div>
              <div
                className="mono-num mt-1 text-lg font-bold leading-tight tracking-tight"
                style={{
                  color: isNum(aneUtilPct)
                    ? aneUtilPct >= 1
                      ? 'var(--status-cyan)'
                      : 'var(--text-primary)'
                    : 'var(--text-muted)',
                }}
              >
                {fmtPct(aneUtilPct, 0)}
              </div>
              <div
                className="mono-num mt-0.5 truncate text-[10px]"
                style={{ color: 'var(--text-muted)' }}
              >
                {isNum(ane?.freqMhz)
                  ? fmtClock(ane!.freqMhz!)
                  : isNum(ane?.bandwidthGBs)
                    ? `${ane!.bandwidthGBs!.toFixed(1)} GB/s`
                    : aneIsLiveNumeric
                      ? aneIsDrawing
                        ? 'Active compute'
                        : 'Idle'
                      : 'No live counter'}
              </div>
              <MicroBar
                value={aneUtilPct}
                max={100}
                color="var(--status-cyan)"
                height={4}
                className="mt-2"
              />
            </div>
          </div>

          {/* Active ANE Workload Card (strictly from ane.activeEngine) */}
          {activeAneWorkload && (
            <div
              className="mt-3 rounded-lg p-2.5"
              style={{
                backgroundColor: 'var(--status-cyan-soft)',
                border: '1px solid color-mix(in srgb, var(--status-cyan) 32%, transparent)',
              }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-1.5">
                  <span
                    className={`h-2 w-2 shrink-0 rounded-full ${
                      activeAneWorkload.isLiveActive || aneIsDrawing ? 'animate-pulse-live' : ''
                    }`}
                    style={{ backgroundColor: 'var(--status-cyan)' }}
                  />
                  <span
                    className="truncate text-[11.5px] font-semibold"
                    style={{ color: 'var(--status-cyan)' }}
                  >
                    {activeAneWorkload.badgeLabel}
                  </span>
                </div>
                {activeAneWorkload.engine && (
                  <EngineBadge
                    backend={activeAneWorkload.engine.backend}
                    version={activeAneWorkload.engine.version}
                    compact
                  />
                )}
              </div>
              {activeAneWorkload.engine?.model && (
                <div
                  className="mono-num mt-1 truncate text-[11px] font-medium"
                  style={{ color: 'var(--text-primary)' }}
                  title={activeAneWorkload.engine.model}
                >
                  {fmtShortModelName(activeAneWorkload.engine.model)} · active on ANE
                </div>
              )}
              {activeAneWorkload.detail && (
                <div
                  className="mono-num mt-0.5 truncate text-[10px]"
                  style={{ color: 'var(--text-secondary)' }}
                  title={activeAneWorkload.detail}
                >
                  {activeAneWorkload.detail}
                </div>
              )}
            </div>
          )}

          {/* Honest active-consumer row when ane.activeEngine is null */}
          {!activeAneWorkload && aneIsLiveNumeric && (
            <div
              className="mt-3 flex items-center justify-between rounded-lg px-3 py-2 text-[11px]"
              style={{
                backgroundColor: 'var(--bg-inset)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--text-muted)',
              }}
            >
              <span>Active ANE Consumer</span>
              <span className="mono-num font-medium" style={{ color: 'var(--text-secondary)' }}>
                {aneIsDrawing ? 'System / CoreML (unattributed)' : 'None (Idle)'}
              </span>
            </div>
          )}

          {/* Installed ANE-capable engine shown clearly as idle / NOT the active consumer */}
          {idleCapableAneEngine && (
            <div
              className="mt-2.5 rounded-lg p-2.5"
              style={{
                backgroundColor: 'var(--bg-inset)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-1.5">
                  <span
                    className="h-2 w-2 shrink-0 rounded-full"
                    style={{ backgroundColor: 'var(--text-muted)' }}
                  />
                  <span
                    className="truncate text-[11.5px] font-semibold"
                    style={{ color: 'var(--text-secondary)' }}
                  >
                    {idleCapableAneEngine.badgeLabel}
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  <Pill tone="neutral">Installed · Idle</Pill>
                  {idleCapableAneEngine.engine && (
                    <EngineBadge
                      backend={idleCapableAneEngine.engine.backend}
                      version={idleCapableAneEngine.engine.version}
                      compact
                    />
                  )}
                </div>
              </div>
              <div
                className="mono-num mt-1 truncate text-[10.5px]"
                style={{ color: 'var(--text-muted)' }}
                title={idleCapableAneEngine.engine?.model ?? undefined}
              >
                {idleCapableAneEngine.engine?.model
                  ? `${fmtShortModelName(idleCapableAneEngine.engine.model)} · `
                  : ''}
                {aneIsDrawing
                  ? 'Idle (not the active ANE consumer)'
                  : 'Installed & idle on standby'}
              </div>
              {idleCapableAneEngine.detail && (
                <div
                  className="mono-num mt-0.5 truncate text-[10px]"
                  style={{ color: 'var(--text-muted)' }}
                  title={idleCapableAneEngine.detail}
                >
                  {idleCapableAneEngine.detail}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Honest Hint when mactop / hardware ANE telemetry is unavailable */}
        {showInstallMactopHint && (
          <div
            className="mt-3 flex items-start gap-2 rounded-lg px-3 py-2 text-[11px]"
            style={{
              backgroundColor: 'var(--bg-inset)',
              border: '1px dashed var(--border-default)',
              color: 'var(--text-secondary)',
            }}
          >
            <Info
              className="mt-0.5 h-3.5 w-3.5 shrink-0"
              style={{ color: 'var(--status-info)' }}
            />
            <div className="min-w-0 leading-snug">
              <div>
                Install{' '}
                <code className="mono-num font-semibold" style={{ color: 'var(--text-primary)' }}>
                  mactop
                </code>{' '}
                on host for live ANE &amp; power telemetry
              </div>
              <div className="mono-num mt-0.5 text-[10px]" style={{ color: 'var(--text-muted)' }}>
                brew install mactop · live ANE W / % &amp; per-cluster CPU clocks
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
