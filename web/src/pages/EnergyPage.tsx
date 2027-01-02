import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowUpRight,
  BarChart3,
  BatteryCharging,
  Calendar,
  ChevronDown,
  ChevronRight,
  Clock,
  DollarSign,
  Flame,
  Gauge,
  Grid3X3,
  Info,
  Layers,
  Plus,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Trash2,
  TrendingUp,
  Zap,
} from 'lucide-react';
import type {
  EnergyPeriodBucket,
  EnergyPeriodPreset,
  EnergyReportResponse,
} from '@shared/types';
import {
  sanitizeTariffRate,
  toUtcDateKey,
  type TariffConfig,
} from '@shared/energyAccounting';
import { summarizePowerCoverage } from '@/lib/efficiency';
import {
  buildEnergyApiUrl,
  buildEnergyNodeHref,
  buildEnergyViewModel,
  ENERGY_PERIOD_OPTIONS,
  fmtCoveragePct,
  fmtEnergyDuration,
  fmtEnergyRate,
  fmtEnergyUsd,
  fmtEnergyWatts,
  fmtKwh,
  fmtSourceQualityLabel,
  fmtVendorTagLabel,
  loadStoredTariffConfig,
  removeTariffScheduleEntry,
  resolveHeatmapCellByKey,
  resolveLiveDisplayRate,
  saveStoredTariffConfig,
  TARIFF_PRESETS,
  upsertTariffScheduleEntry,
  validateCustomEnergyRange,
  type EnergyDailyViewRow,
  type EnergyEntityTrendPoint,
  type EnergyHeatmapRow,
  type EnergyViewModel,
} from '@/lib/energyView';
import { DASH, fmtCompactTokens, fmtWatts, isNum } from '@/lib/format';
import { Link } from '@/lib/router';
import { useClusterData } from '@/lib/useClusterData';
import { getGpuVendorLabel } from '@/lib/vendorFilter';
import { Pill } from '@/components/ui/Badges';

const ENERGY_REFRESH_INTERVAL_MS = 30_000;

type DrilldownTab = 'meters' | 'nodes' | 'vendors';

function isAbortError(err: unknown): boolean {
  return (
    (err instanceof DOMException && err.name === 'AbortError') ||
    (err instanceof Error && err.name === 'AbortError')
  );
}

function fmtShortUtcDate(dateKey: string): string {
  return dateKey.length === 10 ? dateKey.slice(5) : dateKey;
}

function fmtActivityBucketLabel(bucket: EnergyPeriodBucket): string {
  if (typeof bucket.hour === 'number') {
    return `${fmtShortUtcDate(bucket.date)} ${String(bucket.hour).padStart(2, '0')}Z`;
  }
  return fmtShortUtcDate(bucket.date);
}

export interface EnergyPageProps {
  /** Optional pre-populated report for deterministic SSR/unit tests. */
  initialReport?: EnergyReportResponse | null;
}

export function EnergyPage({ initialReport = null }: EnergyPageProps) {
  const {
    snapshot,
    vendorFilter,
    authRequired,
    authGeneration,
    handleUnauthorized,
  } = useClusterData();

  const todayUtc = useMemo(
    () => toUtcDateKey(snapshot?.generatedAt ?? initialReport?.generatedAt ?? Date.now()),
    [snapshot?.generatedAt, initialReport?.generatedAt],
  );
  const weekAgoUtc = useMemo(() => {
    const baseMs = snapshot?.generatedAt ?? initialReport?.generatedAt ?? Date.now();
    return toUtcDateKey(baseMs - 6 * 86_400_000);
  }, [snapshot?.generatedAt, initialReport?.generatedAt]);

  const [period, setPeriod] = useState<EnergyPeriodPreset>(
    initialReport?.period ?? '7d',
  );
  const [customFromDraft, setCustomFromDraft] = useState<string>(
    initialReport?.fromDate ?? weekAgoUtc,
  );
  const [customToDraft, setCustomToDraft] = useState<string>(
    initialReport?.toDate ?? todayUtc,
  );
  const [appliedCustomRange, setAppliedCustomRange] = useState<{
    fromDate: string;
    toDate: string;
  }>(() => ({
    fromDate: initialReport?.fromDate ?? weekAgoUtc,
    toDate: initialReport?.toDate ?? todayUtc,
  }));
  const [customRangeError, setCustomRangeError] = useState<string | null>(null);

  const [tariff, setTariff] = useState<TariffConfig>(() =>
    loadStoredTariffConfig(),
  );
  const [flatRateDraft, setFlatRateDraft] = useState<string>(() =>
    loadStoredTariffConfig().flatRatePerKwh.toFixed(2),
  );
  const [fallbackRateDraft, setFallbackRateDraft] = useState<string>(() =>
    loadStoredTariffConfig().fallbackRatePerKwh.toFixed(2),
  );
  const [scheduleOpen, setScheduleOpen] = useState<boolean>(false);
  const [newSchedDate, setNewSchedDate] = useState<string>(todayUtc);
  const [newSchedRate, setNewSchedRate] = useState<string>(() =>
    loadStoredTariffConfig().flatRatePerKwh.toFixed(2),
  );
  const [scheduleError, setScheduleError] = useState<string | null>(null);

  const [drilldownTab, setDrilldownTab] = useState<DrilldownTab>('meters');

  const requestUrl = useMemo(
    () =>
      buildEnergyApiUrl({
        period,
        vendor: vendorFilter,
        fromDate: appliedCustomRange.fromDate,
        toDate: appliedCustomRange.toDate,
      }),
    [period, vendorFilter, appliedCustomRange],
  );

  const initialReportUrl = useMemo(
    () =>
      initialReport
        ? buildEnergyApiUrl({
            period: initialReport.period,
            vendor: initialReport.vendor,
            fromDate: initialReport.fromDate,
            toDate: initialReport.toDate,
          })
        : null,
    [initialReport],
  );

  const [fetchState, setFetchState] = useState<{
    url: string | null;
    report: EnergyReportResponse | null;
    loading: boolean;
    refreshing: boolean;
    error: string | null;
  }>(() => ({
    url: initialReportUrl,
    report: initialReport,
    loading: initialReport === null,
    refreshing: false,
    error: null,
  }));

  const abortRef = useRef<AbortController | null>(null);
  const [manualRefreshSeq, setManualRefreshSeq] = useState<number>(0);

  const commitTariff = useCallback((next: TariffConfig) => {
    setTariff(next);
    saveStoredTariffConfig(next);
  }, []);

  const handleSelectFlatPreset = (preset: number) => {
    setFlatRateDraft(preset.toFixed(2));
    commitTariff({
      ...tariff,
      mode: 'flat',
      flatRatePerKwh: preset,
    });
  };

  const handleFlatRateChange = (raw: string) => {
    setFlatRateDraft(raw);
    const parsed = Number.parseFloat(raw);
    if (Number.isFinite(parsed) && parsed >= 0 && parsed <= 10) {
      commitTariff({
        ...tariff,
        flatRatePerKwh: sanitizeTariffRate(parsed),
      });
    }
  };

  const handleFlatRateBlur = () => {
    const parsed = Number.parseFloat(flatRateDraft);
    if (Number.isFinite(parsed) && parsed >= 0 && parsed <= 10) {
      const safe = sanitizeTariffRate(parsed);
      setFlatRateDraft(safe.toFixed(2));
      commitTariff({ ...tariff, flatRatePerKwh: safe });
    } else {
      setFlatRateDraft(tariff.flatRatePerKwh.toFixed(2));
    }
  };

  const handleFallbackRateBlur = () => {
    const parsed = Number.parseFloat(fallbackRateDraft);
    if (Number.isFinite(parsed) && parsed >= 0 && parsed <= 10) {
      const safe = sanitizeTariffRate(parsed);
      setFallbackRateDraft(safe.toFixed(2));
      commitTariff({ ...tariff, fallbackRatePerKwh: safe });
    } else {
      setFallbackRateDraft(tariff.fallbackRatePerKwh.toFixed(2));
    }
  };

  const handleAddScheduleEntry = (e: React.FormEvent) => {
    e.preventDefault();
    const parsedRate = Number.parseFloat(newSchedRate);
    const updated = upsertTariffScheduleEntry(tariff, newSchedDate, parsedRate);
    if (!updated) {
      setScheduleError('Enter a valid UTC date (YYYY-MM-DD) and rate ($0.00–$10.00/kWh).');
      return;
    }
    setScheduleError(null);
    commitTariff({ ...updated, mode: 'schedule' });
  };

  const handleRemoveScheduleEntry = (dateKey: string) => {
    commitTariff(removeTariffScheduleEntry(tariff, dateKey));
  };

  const handleApplyCustomRange = (e: React.FormEvent) => {
    e.preventDefault();
    const res = validateCustomEnergyRange(customFromDraft, customToDraft);
    if (!res.ok) {
      setCustomRangeError(res.error);
      return;
    }
    setCustomRangeError(null);
    setAppliedCustomRange({ fromDate: res.fromDate, toDate: res.toDate });
    setPeriod('custom');
  };

  // StrictMode-safe quiet periodic fetch of GET /api/energy (never refetches on WS snapshot ticks)
  useEffect(() => {
    if (authRequired) return;
    if (
      initialReport &&
      manualRefreshSeq === 0 &&
      initialReportUrl === requestUrl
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
          report: sameUrl ? prev.report : null,
          loading: !sameUrl || prev.report === null,
          refreshing: background && sameUrl && prev.report !== null,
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
          const errBody = (await res.json().catch(() => ({}))) as { error?: string };
          throw new Error(errBody.error || `HTTP ${res.status}`);
        }
        const json = (await res.json()) as EnergyReportResponse;
        if (!active || controller.signal.aborted) return;
        setFetchState({
          url,
          report: json,
          loading: false,
          refreshing: false,
          error: null,
        });
      } catch (err) {
        if (!active || controller.signal.aborted || isAbortError(err)) return;
        const msg =
          err instanceof Error ? err.message : 'Failed to load energy history';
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
    }, ENERGY_REFRESH_INTERVAL_MS);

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
    handleUnauthorized,
    initialReport,
    initialReportUrl,
  ]);

  const activeReport =
    fetchState.url === requestUrl ? fetchState.report : null;
  const viewModel = useMemo<EnergyViewModel | null>(
    () => (activeReport ? buildEnergyViewModel(activeReport, tariff) : null),
    [activeReport, tariff],
  );

  // Strictly separate LIVE projection from current draw (shared power coverage helper)
  const liveDisplayRate = useMemo(
    () => resolveLiveDisplayRate(tariff, todayUtc),
    [tariff, todayUtc],
  );
  const liveProjection = useMemo(
    () =>
      snapshot
        ? summarizePowerCoverage(snapshot, {
            mode: 'effective',
            electricityRatePerKwh: liveDisplayRate,
            livePowerWOverride: snapshot.summary.totalPowerW,
          })
        : null,
    [snapshot, liveDisplayRate],
  );

  return (
    <div className="space-y-3">
      {/* Page Header */}
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <h1
            className="inline-flex items-center gap-1.5 text-[15px] font-bold leading-tight tracking-tight"
            style={{ color: 'var(--text-primary)' }}
          >
            <BatteryCharging className="h-4 w-4" style={{ color: 'var(--accent)' }} />
            <span>Energy History</span>
          </h1>
          {vendorFilter !== 'all' && (
            <Pill tone="accent">{getGpuVendorLabel(vendorFilter)}</Pill>
          )}
          {activeReport && (
            <span
              className="mono-num text-[11px]"
              style={{ color: 'var(--text-muted)' }}
            >
              UTC {activeReport.fromDate}
              {activeReport.toDate !== activeReport.fromDate
                ? ` -> ${activeReport.toDate}`
                : ''}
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
                fetchState.loading || fetchState.refreshing ? 'animate-spin' : ''
              }`}
            />
            <span>Refresh</span>
          </button>

          <Link
            to="/efficiency"
            className="inline-flex items-center gap-0.5 rounded-lg px-2 py-1 text-[11px] font-medium transition-colors hover:bg-[var(--bg-hover)]"
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            Live Efficiency
            <ArrowUpRight className="h-3 w-3" />
          </Link>
        </div>
      </div>

      {/* Clearly Separated Live Projection Strip (Current Draw — NOT Persisted History) */}
      <section
        className="panel rounded-xl px-3 py-2.5"
        aria-label="Live Projection from Current Draw"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <Pill tone="accent">Live Projection</Pill>
            <span className="font-medium" style={{ color: 'var(--text-primary)' }}>
              Current draw (not persisted history):
            </span>
            {liveProjection &&
            liveProjection.projectedDailyCostUsd !== null &&
            liveProjection.dailyPowerKwh !== null ? (
              <span className="mono-num" style={{ color: 'var(--text-secondary)' }}>
                <strong style={{ color: 'var(--text-primary)' }}>
                  {fmtWatts(liveProjection.livePowerW, 0)}
                </strong>{' '}
                · {liveProjection.dailyPowerKwh.toFixed(1)} kWh/day projected ·{' '}
                <strong style={{ color: 'var(--text-primary)' }}>
                  {fmtEnergyUsd(liveProjection.projectedDailyCostUsd)}/day
                </strong>{' '}
                at {fmtEnergyRate(liveDisplayRate)}
              </span>
            ) : (
              <span className="mono-num" style={{ color: 'var(--text-muted)' }}>
                {DASH} (live power unavailable)
              </span>
            )}
          </div>

          {liveProjection && (
            <div className="flex flex-wrap items-center gap-1.5 text-[10.5px]">
              <Pill
                tone={
                  liveProjection.coverage === 'wall'
                    ? 'success'
                    : liveProjection.coverage === 'mixed'
                      ? 'accent'
                      : 'neutral'
                }
              >
                {liveProjection.coverageSummary}
              </Pill>
            </div>
          )}
        </div>

        {liveProjection &&
          liveProjection.bannerKind !== 'none' &&
          liveProjection.statusGroups.length > 0 && (
            <div
              role={liveProjection.bannerKind === 'outage' ? 'alert' : 'status'}
              className="mt-2 flex flex-wrap items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-[10.5px]"
              style={
                liveProjection.bannerKind === 'outage'
                  ? {
                      backgroundColor: 'var(--status-warning-soft)',
                      border:
                        '1px solid color-mix(in srgb, var(--status-warning) 35%, transparent)',
                      color: 'var(--text-secondary)',
                    }
                  : liveProjection.bannerKind === 'recovering'
                    ? {
                        backgroundColor: 'var(--accent-soft)',
                        border: '1px solid var(--accent-border)',
                        color: 'var(--text-secondary)',
                      }
                    : {
                        backgroundColor: 'var(--bg-inset)',
                        border: '1px solid var(--border-subtle)',
                        color: 'var(--text-muted)',
                      }
              }
            >
              <div className="space-y-0.5">
                {liveProjection.statusGroups.map((g) => (
                  <div key={g.kind} className="flex items-center gap-1.5">
                    {g.kind === 'outage' ? (
                      <AlertTriangle
                        className="h-3 w-3 shrink-0"
                        style={{ color: 'var(--status-warning)' }}
                      />
                    ) : (
                      <Info
                        className="h-3 w-3 shrink-0"
                        style={{
                          color:
                            g.kind === 'recovering'
                              ? 'var(--accent)'
                              : 'var(--text-muted)',
                        }}
                      />
                    )}
                    <span>
                      <strong
                        style={{
                          color:
                            g.kind === 'outage'
                              ? 'var(--status-warning)'
                              : g.kind === 'recovering'
                                ? 'var(--accent)'
                                : 'var(--text-primary)',
                        }}
                      >
                        {g.message}
                      </strong>{' '}
                      — {g.detail}
                    </span>
                  </div>
                ))}
              </div>
              <Link
                to="/activity"
                className="shrink-0 font-medium hover:underline"
                style={{
                  color:
                    liveProjection.bannerKind === 'outage'
                      ? 'var(--status-warning)'
                      : 'var(--accent)',
                }}
              >
                Activity
              </Link>
            </div>
          )}
      </section>

      {/* Measured Period Controls: UTC Period Selector + Tariff Controls */}
      <section
        className="panel space-y-2.5 rounded-xl p-3"
        aria-label="Measured Period and Tariff Controls"
      >
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          {/* UTC Period Presets */}
          <div
            className="inline-flex flex-wrap items-center gap-1 rounded-lg p-0.5"
            style={{
              backgroundColor: 'var(--bg-inset)',
              border: '1px solid var(--border-subtle)',
            }}
            role="group"
            aria-label="UTC time period"
          >
            {ENERGY_PERIOD_OPTIONS.map((opt) => {
              const active = period === opt.key;
              return (
                <button
                  key={opt.key}
                  type="button"
                  onClick={() => {
                    setCustomRangeError(null);
                    setPeriod(opt.key);
                  }}
                  aria-pressed={active}
                  className="cursor-pointer rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors"
                  style={
                    active
                      ? {
                          backgroundColor: 'var(--accent-soft)',
                          color: 'var(--accent)',
                          boxShadow: 'inset 0 0 0 1px var(--accent-border)',
                        }
                      : { color: 'var(--text-secondary)' }
                  }
                >
                  {opt.label}
                </button>
              );
            })}
          </div>

          {/* Tariff Mode + Flat Rate Presets + Schedule Toggle */}
          <div className="flex flex-wrap items-center gap-2">
            <div
              className="inline-flex items-center gap-0.5 rounded-lg p-0.5 text-[11px]"
              style={{
                backgroundColor: 'var(--bg-inset)',
                border: '1px solid var(--border-subtle)',
              }}
              role="radiogroup"
              aria-label="Electricity tariff mode"
            >
              <button
                type="button"
                role="radio"
                aria-checked={tariff.mode === 'flat'}
                onClick={() => commitTariff({ ...tariff, mode: 'flat' })}
                className="cursor-pointer rounded-md px-2 py-0.5 text-[10.5px] font-medium"
                style={
                  tariff.mode === 'flat'
                    ? {
                        backgroundColor: 'var(--accent-soft)',
                        color: 'var(--accent)',
                      }
                    : { color: 'var(--text-secondary)' }
                }
              >
                Flat What-If
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={tariff.mode === 'schedule'}
                onClick={() => {
                  commitTariff({ ...tariff, mode: 'schedule' });
                  setScheduleOpen(true);
                }}
                className="cursor-pointer rounded-md px-2 py-0.5 text-[10.5px] font-medium"
                style={
                  tariff.mode === 'schedule'
                    ? {
                        backgroundColor: 'var(--accent-soft)',
                        color: 'var(--accent)',
                      }
                    : { color: 'var(--text-secondary)' }
                }
              >
                Date Schedule ({tariff.schedule.length})
              </button>
            </div>

            {tariff.mode === 'flat' ? (
              <div
                className="inline-flex items-center gap-1 rounded-lg px-2 py-0.5 text-[11px]"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <DollarSign
                  className="h-3 w-3 shrink-0"
                  style={{ color: 'var(--text-muted)' }}
                />
                {TARIFF_PRESETS.map((preset) => {
                  const active = Math.abs(tariff.flatRatePerKwh - preset) < 0.001;
                  return (
                    <button
                      key={preset}
                      type="button"
                      onClick={() => handleSelectFlatPreset(preset)}
                      className="mono-num cursor-pointer rounded px-1.5 py-0.5 text-[10.5px] font-medium hover:bg-[var(--bg-hover)]"
                      style={
                        active
                          ? {
                              backgroundColor: 'var(--accent-soft)',
                              color: 'var(--accent)',
                            }
                          : { color: 'var(--text-muted)' }
                      }
                    >
                      ${preset.toFixed(2)}
                    </button>
                  );
                })}
                <label className="inline-flex items-center gap-0.5">
                  <span className="sr-only">Flat electricity rate ($/kWh)</span>
                  <input
                    type="number"
                    min={0}
                    max={10}
                    step={0.01}
                    value={flatRateDraft}
                    onChange={(e) => handleFlatRateChange(e.target.value)}
                    onBlur={handleFlatRateBlur}
                    className="mono-num w-12 rounded px-1 py-0.5 text-right text-[10.5px] font-semibold outline-none focus:ring-1 focus:ring-[var(--accent)]"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      color: 'var(--text-primary)',
                      border: '1px solid var(--border-subtle)',
                    }}
                  />
                  <span
                    className="mono-num text-[10px]"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    /kWh
                  </span>
                </label>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setScheduleOpen((o) => !o)}
                className="inline-flex cursor-pointer items-center gap-1 rounded-lg px-2 py-1 text-[10.5px] font-medium hover:bg-[var(--bg-hover)]"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--text-secondary)',
                }}
              >
                <Calendar className="h-3 w-3" />
                <span>{scheduleOpen ? 'Hide Schedule' : 'Edit Schedule'}</span>
              </button>
            )}
          </div>
        </div>

        {/* Custom UTC Date Picker Row */}
        {period === 'custom' && (
          <form
            onSubmit={handleApplyCustomRange}
            className="flex flex-wrap items-center gap-2 border-t pt-2 text-[11px]"
            style={{ borderColor: 'var(--border-subtle)' }}
          >
            <span className="font-medium" style={{ color: 'var(--text-secondary)' }}>
              Custom UTC Range:
            </span>
            <label className="inline-flex items-center gap-1">
              <span style={{ color: 'var(--text-muted)' }}>From</span>
              <input
                type="date"
                value={customFromDraft}
                onChange={(e) => setCustomFromDraft(e.target.value)}
                aria-label="Custom start UTC date"
                className="mono-num rounded px-2 py-0.5 text-[11px]"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  color: 'var(--text-primary)',
                  border: '1px solid var(--border-subtle)',
                }}
              />
            </label>
            <label className="inline-flex items-center gap-1">
              <span style={{ color: 'var(--text-muted)' }}>To</span>
              <input
                type="date"
                value={customToDraft}
                onChange={(e) => setCustomToDraft(e.target.value)}
                aria-label="Custom end UTC date"
                className="mono-num rounded px-2 py-0.5 text-[11px]"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  color: 'var(--text-primary)',
                  border: '1px solid var(--border-subtle)',
                }}
              />
            </label>
            <button
              type="submit"
              className="cursor-pointer rounded-md px-2.5 py-0.5 text-[11px] font-semibold"
              style={{
                backgroundColor: 'var(--accent)',
                color: 'var(--text-inverse)',
              }}
            >
              Apply UTC Range
            </button>
            {customRangeError && (
              <span style={{ color: 'var(--status-danger)' }}>{customRangeError}</span>
            )}
          </form>
        )}

        {/* Browser-Local Effective-UTC-Date Tariff Schedule Editor */}
        {tariff.mode === 'schedule' && scheduleOpen && (
          <div
            className="space-y-2 rounded-lg p-2.5 text-[11px]"
            style={{
              backgroundColor: 'var(--bg-inset)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>
                Effective-UTC-Date Rate Schedule (Browser-Local)
              </span>
              <label className="mono-num inline-flex items-center gap-1.5 text-[10.5px]">
                <span style={{ color: 'var(--text-muted)' }}>
                  Fallback rate for earlier dates:
                </span>
                <input
                  type="number"
                  min={0}
                  max={10}
                  step={0.01}
                  value={fallbackRateDraft}
                  onChange={(e) => setFallbackRateDraft(e.target.value)}
                  onBlur={handleFallbackRateBlur}
                  aria-label="Fallback rate for earlier UTC dates"
                  className="mono-num w-14 rounded px-1.5 py-0.5 text-right text-[10.5px]"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    color: 'var(--text-primary)',
                    border: '1px solid var(--border-subtle)',
                  }}
                />
                <span style={{ color: 'var(--text-muted)' }}>$/kWh</span>
              </label>
            </div>

            <form
              onSubmit={handleAddScheduleEntry}
              className="flex flex-wrap items-center gap-2"
            >
              <label className="inline-flex items-center gap-1">
                <span style={{ color: 'var(--text-muted)' }}>Effective UTC Date</span>
                <input
                  type="date"
                  value={newSchedDate}
                  onChange={(e) => setNewSchedDate(e.target.value)}
                  aria-label="New effective UTC date"
                  className="mono-num rounded px-2 py-0.5 text-[10.5px]"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    color: 'var(--text-primary)',
                    border: '1px solid var(--border-subtle)',
                  }}
                />
              </label>
              <label className="inline-flex items-center gap-1">
                <span style={{ color: 'var(--text-muted)' }}>Rate ($/kWh)</span>
                <input
                  type="number"
                  min={0}
                  max={10}
                  step={0.01}
                  value={newSchedRate}
                  onChange={(e) => setNewSchedRate(e.target.value)}
                  aria-label="New schedule rate ($/kWh)"
                  className="mono-num w-16 rounded px-1.5 py-0.5 text-right text-[10.5px]"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    color: 'var(--text-primary)',
                    border: '1px solid var(--border-subtle)',
                  }}
                />
              </label>
              <button
                type="submit"
                className="inline-flex cursor-pointer items-center gap-1 rounded-md px-2 py-0.5 text-[10.5px] font-semibold"
                style={{
                  backgroundColor: 'var(--accent)',
                  color: 'var(--text-inverse)',
                }}
              >
                <Plus className="h-3 w-3" />
                Save Rate
              </button>
              {scheduleError && (
                <span style={{ color: 'var(--status-danger)' }}>{scheduleError}</span>
              )}
            </form>

            {tariff.schedule.length > 0 ? (
              <div className="flex flex-wrap gap-1.5">
                {tariff.schedule.map((entry) => (
                  <span
                    key={entry.effectiveDate}
                    className="mono-num inline-flex items-center gap-1.5 rounded-md px-2 py-0.5 text-[10.5px]"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      border: '1px solid var(--border-subtle)',
                      color: 'var(--text-primary)',
                    }}
                  >
                    <span>{entry.effectiveDate} UTC</span>
                    <span style={{ color: 'var(--accent)' }}>
                      ${entry.ratePerKwh.toFixed(2)}/kWh
                    </span>
                    <button
                      type="button"
                      onClick={() => handleRemoveScheduleEntry(entry.effectiveDate)}
                      aria-label={`Remove rate effective ${entry.effectiveDate}`}
                      className="cursor-pointer opacity-70 hover:opacity-100"
                      style={{ color: 'var(--status-danger)' }}
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </span>
                ))}
              </div>
            ) : (
              <p className="text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                No effective-date entries saved yet. Adding a rate for today or a future UTC
                date never silently reprices earlier days (earlier dates use the fallback rate).
              </p>
            )}
          </div>
        )}

        {/* Explicit Tariff Semantics & Computational Estimate Disclaimer */}
        <div
          className="flex items-center gap-1.5 text-[10.5px]"
          style={{ color: 'var(--text-muted)' }}
        >
          <Info className="h-3 w-3 shrink-0" style={{ color: 'var(--accent)' }} />
          <span>
            {viewModel?.tariffSemanticsLabel ??
              'Computational estimate (not a utility bill).'}
          </span>
        </div>
      </section>

      {/* Loading / Error / Measured History Body */}
      {fetchState.loading && !activeReport ? (
        <div className="panel flex min-h-[30vh] flex-col items-center justify-center gap-2 rounded-xl py-12">
          <div
            className="h-5 w-5 animate-spin rounded-full border-2 border-t-transparent"
            style={{ borderColor: 'var(--accent)', borderTopColor: 'transparent' }}
          />
          <span className="text-xs" style={{ color: 'var(--text-muted)' }}>
            Loading persisted energy history…
          </span>
        </div>
      ) : fetchState.error && !activeReport ? (
        <div className="panel flex flex-col items-center justify-center gap-2 rounded-xl py-10 text-center">
          <AlertTriangle
            className="h-5 w-5"
            style={{ color: 'var(--status-danger)' }}
          />
          <div className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
            Could not load energy history
          </div>
          <div className="mono-num text-[11px]" style={{ color: 'var(--text-muted)' }}>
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
      ) : activeReport && viewModel ? (
        <>
          {/* 4 Measured Period History KPI Cards */}
          <section
            className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4"
            aria-label="Measured Period Energy KPIs"
          >
            <EnergyKpiCard
              label="Measured Energy"
              value={fmtKwh(viewModel.totalMeasuredKwh)}
              accentColor="var(--accent)"
              icon={<Zap className="h-3.5 w-3.5" />}
              sub={
                viewModel.hasMeasuredData
                  ? `Wall ${fmtKwh(
                      activeReport.summary.sources.wallCounterKwh +
                        activeReport.summary.sources.wallIntegratedKwh,
                    )} · Sensors ${fmtKwh(
                      activeReport.summary.sources.componentUnmeteredKwh,
                    )}`
                  : 'No measured observations in selected UTC period'
              }
            />
            <EnergyKpiCard
              label="Est. Electricity Cost"
              value={fmtEnergyUsd(viewModel.totalCostUsd)}
              accentColor="var(--status-success)"
              icon={<DollarSign className="h-3.5 w-3.5" />}
              sub={
                viewModel.effectiveRatePerKwh !== null
                  ? `${tariff.mode === 'schedule' ? 'Blended' : 'Flat'} ${fmtEnergyRate(
                      viewModel.effectiveRatePerKwh,
                    )} · computational estimate`
                  : 'Computational estimate (not a utility bill)'
              }
            />
            <EnergyKpiCard
              label="Avg / Coincident Peak"
              value={fmtEnergyWatts(activeReport.summary.avgPowerW)}
              accentColor="var(--status-warning)"
              icon={<Gauge className="h-3.5 w-3.5" />}
              sub={
                activeReport.summary.coincidentPeakPowerW !== null
                  ? `Coincident peak ${fmtEnergyWatts(
                      activeReport.summary.coincidentPeakPowerW,
                    )} · covered time only`
                  : 'Covered intervals only (never gap-diluted)'
              }
            />
            <EnergyKpiCard
              label="Coverage & Quality"
              value={fmtCoveragePct(activeReport.summary.coveragePct)}
              accentColor="var(--status-info)"
              icon={<Clock className="h-3.5 w-3.5" />}
              sub={`${fmtSourceQualityLabel(activeReport.summary.sourceQuality)} · ${
                activeReport.summary.gapCount
              } ${activeReport.summary.gapCount === 1 ? 'gap' : 'gaps'} · ${fmtEnergyDuration(
                activeReport.summary.coveredDurationMs,
              )} covered`}
            />
          </section>

          {/* Unknowns / Coverage Gaps Notice */}
          {activeReport.summary.hasUnknowns &&
            activeReport.summary.unknownReasons.length > 0 && (
              <div
                className="flex flex-wrap items-start gap-2 rounded-xl px-3 py-2 text-[11px]"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--text-secondary)',
                }}
              >
                <ShieldAlert
                  className="mt-0.5 h-3.5 w-3.5 shrink-0"
                  style={{ color: 'var(--status-warning)' }}
                />
                <div className="space-y-0.5">
                  <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>
                    Coverage &amp; measurement caveats:
                  </span>{' '}
                  <span>{activeReport.summary.unknownReasons.join(' · ')}</span>
                </div>
              </div>
            )}

          {/* Charts Row 1: Stacked Daily Usage + Cumulative Cost */}
          <section className="grid grid-cols-1 gap-2.5 lg:grid-cols-12">
            <div className="panel min-w-0 rounded-xl p-3 lg:col-span-7">
              <EnergyCardHeader
                title="Daily Energy by Measurement Source"
                subtitle="UTC daily buckets — wall counter, integrated wall, and unmetered component sensors"
                icon={<BarChart3 className="h-3.5 w-3.5" />}
                meta={
                  <div
                    className="flex flex-wrap items-center gap-2 text-[10px]"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    <LegendDot color="var(--status-success)" label="Wall Counter" />
                    <LegendDot color="var(--status-cyan)" label="Wall Integrated" />
                    <LegendDot color="var(--status-violet)" label="Component" />
                  </div>
                }
              />
              <StackedDailyUsageChart
                rows={viewModel.dailyRows}
                maxKwh={viewModel.maxDailyKwh}
              />
            </div>

            <div className="panel min-w-0 rounded-xl p-3 lg:col-span-5">
              <EnergyCardHeader
                title="Cumulative Cost Curve"
                subtitle="Running UTC period estimate (gaps shown broken — never billed)"
                icon={<TrendingUp className="h-3.5 w-3.5" />}
              />
              <CumulativeCostChart
                rows={viewModel.dailyRows}
                maxCostUsd={viewModel.maxCumulativeCostUsd}
              />
            </div>
          </section>

          {/* Charts Row 2: 7-Day UTC Hourly Heatmap + Power vs. Output Activity */}
          <section className="grid grid-cols-1 gap-2.5 lg:grid-cols-12">
            <div className="panel min-w-0 rounded-xl p-3 lg:col-span-7">
              <EnergyCardHeader
                title="Hourly Energy Heatmap (UTC)"
                subtitle="Date-based UTC hourly grid (00–23Z) — future hours and gaps distinct from 0 kWh"
                icon={<Grid3X3 className="h-3.5 w-3.5" />}
                meta={
                  activeReport.hourlyTruncated ? (
                    <Pill tone="info">
                      Hourly retention: last {activeReport.retention.hourlyDays} UTC days
                    </Pill>
                  ) : null
                }
              />
              <UtcHourlyHeatmap
                rows={viewModel.heatmapRows}
                hourlyTruncated={activeReport.hourlyTruncated}
                retentionDays={activeReport.retention.hourlyDays}
              />
            </div>

            <div className="panel min-w-0 rounded-xl p-3 lg:col-span-5">
              <EnergyCardHeader
                title="Power vs. Output Activity"
                subtitle="Covered average watts alongside aligned generated output tokens (TP-deduped)"
                icon={<Flame className="h-3.5 w-3.5" />}
                meta={
                  <div
                    className="flex flex-wrap items-center gap-2 text-[10px]"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    <LegendDot color="var(--accent)" label="Avg W" />
                    <LegendDot color="var(--status-info)" label="Output tok" />
                  </div>
                }
              />
              <PowerVsOutputChart
                buckets={viewModel.activitySeries}
                maxPowerW={viewModel.maxActivityPowerW}
                maxTokens={viewModel.maxActivityTokens}
              />
            </div>
          </section>

          {/* Source Quality & Coverage Gaps Bar */}
          <section className="panel rounded-xl p-3" aria-label="Source Quality and Coverage Gaps">
            <EnergyCardHeader
              title="Measurement Coverage & Source Quality"
              subtitle="Non-overlapping covered time vs. unobserved gaps (never exceeds 100%)"
              icon={<Layers className="h-3.5 w-3.5" />}
              meta={
                <span className="mono-num text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                  Covered {fmtEnergyDuration(activeReport.summary.coveredDurationMs)} · Unobserved{' '}
                  {fmtEnergyDuration(activeReport.summary.uncoveredDurationMs)}
                </span>
              }
            />
            <CoverageAndSourceBar
              summary={activeReport.summary}
              sourceShares={viewModel.sourceShares}
            />
          </section>

          {/* Stage 3 — Historical AI Economics (Aligned Evidence Only) */}
          <section
            className="panel space-y-3 rounded-xl p-3"
            aria-label="Historical AI Economics"
          >
            <EnergyCardHeader
              title="Historical AI Economics (Aligned Evidence Only)"
              subtitle="Measured kWh and electricity cost per 1M generated output tokens — zero live extrapolation"
              icon={<Sparkles className="h-3.5 w-3.5" />}
              meta={
                <span className="mono-num text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                  {viewModel.economics.raw.alignedEnergyPct !== null
                    ? `${viewModel.economics.raw.alignedEnergyPct.toFixed(1)}% energy aligned`
                    : 'No aligned energy'}
                </span>
              }
            />

            <div className="grid grid-cols-1 gap-2.5 lg:grid-cols-12">
              {/* Aligned Electricity Intensity */}
              <div
                className="space-y-2 rounded-lg p-3 lg:col-span-4"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <div
                  className="text-[10px] font-semibold uppercase tracking-wider"
                  style={{ color: 'var(--text-muted)' }}
                >
                  Measured Electricity / 1M Output Tokens
                </div>
                <div className="mono-num flex items-baseline gap-2">
                  <span
                    className="text-lg font-bold"
                    style={{ color: 'var(--status-success)' }}
                  >
                    {fmtEnergyUsd(viewModel.economics.electricityUsdPer1MOutputTokens)}
                  </span>
                  <span className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
                    / 1M output tok
                  </span>
                </div>
                <div className="mono-num space-y-0.5 text-[10.5px]" style={{ color: 'var(--text-secondary)' }}>
                  <div>
                    Intensity:{' '}
                    <strong style={{ color: 'var(--text-primary)' }}>
                      {fmtKwh(viewModel.economics.raw.kwhPer1MOutputTokens, 3)}
                    </strong>{' '}
                    / 1M output tok
                  </div>
                  <div>
                    Aligned output:{' '}
                    <strong style={{ color: 'var(--text-primary)' }}>
                      {viewModel.economics.raw.alignedOutputTokens > 0
                        ? fmtCompactTokens(viewModel.economics.raw.alignedOutputTokens)
                        : '0'}
                    </strong>{' '}
                    · Aligned energy: {fmtKwh(viewModel.economics.raw.alignedEnergyKwh)}
                  </div>
                  <div>
                    Unaligned energy (excluded):{' '}
                    <span style={{ color: 'var(--text-muted)' }}>
                      {fmtKwh(viewModel.economics.raw.unalignedEnergyKwh)}
                    </span>
                  </div>
                </div>
              </div>

              {/* Conservative Activity Split (Active / Idle / Other-or-Unknown) */}
              <div
                className="space-y-2 rounded-lg p-3 lg:col-span-4"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <div
                  className="text-[10px] font-semibold uppercase tracking-wider"
                  style={{ color: 'var(--text-muted)' }}
                >
                  Conservative Activity Energy Split
                </div>
                <div
                  className="flex h-2.5 w-full overflow-hidden rounded-full"
                  style={{ backgroundColor: 'var(--bg-track)' }}
                  aria-label="Active inference, verified idle, and other or unknown energy split"
                >
                  {viewModel.economics.activePct !== null &&
                    viewModel.economics.activePct > 0 && (
                      <div
                        style={{
                          width: `${viewModel.economics.activePct}%`,
                          backgroundColor: 'var(--accent)',
                        }}
                      />
                    )}
                  {viewModel.economics.idlePct !== null &&
                    viewModel.economics.idlePct > 0 && (
                      <div
                        style={{
                          width: `${viewModel.economics.idlePct}%`,
                          backgroundColor: 'var(--status-info)',
                        }}
                      />
                    )}
                  {viewModel.economics.otherOrUnknownPct !== null &&
                    viewModel.economics.otherOrUnknownPct > 0 && (
                      <div
                        style={{
                          width: `${viewModel.economics.otherOrUnknownPct}%`,
                          backgroundColor: 'var(--text-muted)',
                        }}
                      />
                    )}
                </div>
                <div className="mono-num space-y-1 text-[10.5px]">
                  <ActivitySplitRow
                    color="var(--accent)"
                    label="Active inference"
                    kwh={viewModel.economics.raw.activity.activeInferenceKwh}
                    pct={viewModel.economics.activePct}
                  />
                  <ActivitySplitRow
                    color="var(--status-info)"
                    label="Verified idle"
                    kwh={viewModel.economics.raw.activity.idleKwh}
                    pct={viewModel.economics.idlePct}
                  />
                  <ActivitySplitRow
                    color="var(--text-muted)"
                    label="Other / Unknown"
                    kwh={viewModel.economics.raw.activity.otherOrUnknownKwh}
                    pct={viewModel.economics.otherOrUnknownPct}
                  />
                </div>
              </div>

              {/* Strictly Separate Hypothetical Hosted API Equivalent */}
              <div
                className="space-y-2 rounded-lg p-3 lg:col-span-4"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  border: '1px dashed var(--border-strong)',
                }}
              >
                <div className="flex items-center justify-between gap-2">
                  <span
                    className="text-[10px] font-semibold uppercase tracking-wider"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    Hosted API Equivalent
                  </span>
                  <Pill tone="violet">Hypothetical</Pill>
                </div>

                {viewModel.economics.raw.hasHypotheticalHostedComparison ? (
                  <>
                    <div className="mono-num flex items-baseline gap-2">
                      <span
                        className="text-lg font-bold"
                        style={{ color: 'var(--status-violet)' }}
                      >
                        {fmtEnergyUsd(
                          viewModel.economics.raw.hypotheticalHostedCostUsd,
                        )}
                      </span>
                      <span className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
                        hypothetical ref.
                      </span>
                    </div>
                    <div className="mono-num space-y-0.5 text-[10.5px]" style={{ color: 'var(--text-secondary)' }}>
                      <div>
                        Rate:{' '}
                        <strong style={{ color: 'var(--text-primary)' }}>
                          {fmtEnergyUsd(
                            viewModel.economics.raw
                              .hypotheticalHostedUsdPer1MOutputTokens,
                          )}
                        </strong>{' '}
                        / 1M output tok
                      </div>
                      {viewModel.economics.hypotheticalRatioVsElectricity !== null && (
                        <div>
                          Hypothetical ratio:{' '}
                          <strong style={{ color: 'var(--status-violet)' }}>
                            {viewModel.economics.hypotheticalRatioVsElectricity >= 10
                              ? `${Math.round(
                                  viewModel.economics.hypotheticalRatioVsElectricity,
                                )}x`
                              : `${viewModel.economics.hypotheticalRatioVsElectricity.toFixed(
                                  1,
                                )}x`}
                          </strong>{' '}
                          vs. aligned electricity
                        </div>
                      )}
                      <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
                        Hypothetical reference rate — separate from actual electricity cost.
                      </div>
                    </div>
                  </>
                ) : (
                  <p className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
                    Hypothetical hosted API equivalent unavailable — requires aligned
                    measured energy and mapped model pricing in the selected UTC period.
                  </p>
                )}
              </div>
            </div>

            {viewModel.economics.raw.notes.length > 0 && (
              <ul
                className="space-y-0.5 border-t pt-2 text-[10.5px]"
                style={{
                  borderColor: 'var(--border-subtle)',
                  color: 'var(--text-muted)',
                }}
              >
                {viewModel.economics.raw.notes.map((note) => (
                  <li key={note}>• {note}</li>
                ))}
              </ul>
            )}
          </section>

          {/* Drill-Down Section: By Meter | By Node | By Vendor */}
          <section className="panel space-y-2.5 rounded-xl p-3" aria-label="Energy Drill-Down">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <span
                  className="text-xs font-semibold uppercase tracking-wider"
                  style={{ color: 'var(--text-secondary)' }}
                >
                  Breakdown
                </span>
              </div>
              <div
                className="inline-flex items-center gap-0.5 rounded-lg p-0.5"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  border: '1px solid var(--border-subtle)',
                }}
                role="tablist"
                aria-label="Energy breakdown dimension"
              >
                {(
                  [
                    { key: 'meters', label: `By Meter (${viewModel.meters.length})` },
                    { key: 'nodes', label: `By Node (${viewModel.nodes.length})` },
                    { key: 'vendors', label: `By Vendor (${viewModel.vendors.length})` },
                  ] as const
                ).map((t) => {
                  const active = drilldownTab === t.key;
                  return (
                    <button
                      key={t.key}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      onClick={() => setDrilldownTab(t.key)}
                      className="cursor-pointer rounded-md px-2.5 py-1 text-[11px] font-medium"
                      style={
                        active
                          ? {
                              backgroundColor: 'var(--accent-soft)',
                              color: 'var(--accent)',
                            }
                          : { color: 'var(--text-secondary)' }
                      }
                    >
                      {t.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {drilldownTab === 'meters' && (
              <MeterDrilldownTable rows={viewModel.meters} />
            )}
            {drilldownTab === 'nodes' && (
              <NodeDrilldownTable
                rows={viewModel.nodes}
                vendorFilter={vendorFilter}
                totalEstimatedAllocationsKwh={
                  activeReport.summary.estimatedNodeAllocationsKwh
                }
              />
            )}
            {drilldownTab === 'vendors' && (
              <VendorDrilldownTable rows={viewModel.vendors} />
            )}
          </section>
        </>
      ) : (
        <div
          className="panel rounded-xl py-10 text-center text-xs"
          style={{ color: 'var(--text-muted)' }}
        >
          No energy history available yet.
        </div>
      )}
    </div>
  );
}

/* ============================================================================
   SUB-COMPONENTS & ACCESSIBLE PURE-SVG CHARTS
   ============================================================================ */

function EnergyCardHeader({
  title,
  subtitle,
  icon,
  meta,
}: {
  title: string;
  subtitle?: string;
  icon?: React.ReactNode;
  meta?: React.ReactNode;
}) {
  return (
    <div className="mb-2.5 space-y-1">
      <div className="flex items-center gap-1.5">
        {icon && (
          <span className="shrink-0" style={{ color: 'var(--accent)' }}>
            {icon}
          </span>
        )}
        <h2
          className="text-xs font-semibold uppercase leading-snug tracking-wider"
          style={{ color: 'var(--text-secondary)' }}
        >
          {title}
        </h2>
      </div>
      {(subtitle || meta) && (
        <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
          {subtitle && (
            <p className="text-[11px] leading-snug" style={{ color: 'var(--text-muted)' }}>
              {subtitle}
            </p>
          )}
          {meta && <div className="flex flex-wrap items-center gap-2">{meta}</div>}
        </div>
      )}
    </div>
  );
}

function LegendDot({ color, label }: { color: string; label: string }) {
  return (
    <span className="inline-flex items-center gap-1">
      <span
        className="h-2 w-2 rounded-xs"
        style={{ backgroundColor: color }}
        aria-hidden="true"
      />
      <span>{label}</span>
    </span>
  );
}

function EnergyKpiCard({
  label,
  value,
  sub,
  accentColor,
  icon,
}: {
  label: string;
  value: string;
  sub: string;
  accentColor: string;
  icon: React.ReactNode;
}) {
  return (
    <div className="panel flex min-w-0 flex-col justify-between overflow-hidden rounded-xl px-3 py-2.5">
      <div className="flex items-center justify-between gap-1.5">
        <span
          className="text-[10px] font-semibold uppercase leading-tight tracking-wider"
          style={{ color: 'var(--text-muted)' }}
        >
          {label}
        </span>
        <span className="shrink-0" style={{ color: accentColor, opacity: 0.9 }}>
          {icon}
        </span>
      </div>
      <div
        className="mono-num mt-1.5 text-[18px] font-bold leading-none tracking-tight 2xl:text-[20px]"
        style={{ color: 'var(--text-primary)' }}
      >
        {value}
      </div>
      <div
        className="mono-num mt-1.5 break-words text-[10px] leading-snug"
        style={{ color: 'var(--text-muted)' }}
      >
        {sub}
      </div>
    </div>
  );
}

function ActivitySplitRow({
  color,
  label,
  kwh,
  pct,
}: {
  color: string;
  label: string;
  kwh: number;
  pct: number | null;
}) {
  return (
    <div className="flex items-center justify-between gap-2">
      <span className="inline-flex items-center gap-1.5" style={{ color: 'var(--text-secondary)' }}>
        <span
          className="h-2 w-2 rounded-xs"
          style={{ backgroundColor: color }}
          aria-hidden="true"
        />
        <span>{label}</span>
      </span>
      <span style={{ color: 'var(--text-primary)' }}>
        {fmtKwh(kwh)}
        {pct !== null ? (
          <span className="ml-1" style={{ color: 'var(--text-muted)' }}>
            ({pct.toFixed(0)}%)
          </span>
        ) : null}
      </span>
    </div>
  );
}

export function StackedDailyUsageChart({
  rows,
  maxKwh,
  initialHoveredIdx = null,
}: {
  rows: readonly EnergyDailyViewRow[];
  maxKwh: number;
  initialHoveredIdx?: number | null;
}) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(initialHoveredIdx);

  const xLabelIndices = useMemo(() => {
    const n = rows.length;
    if (n === 0) return new Set<number>();
    if (n <= 7) return new Set(Array.from({ length: n }, (_, i) => i));
    const count = n <= 14 ? 5 : 6;
    const set = new Set<number>([0, n - 1]);
    for (let k = 1; k < count - 1; k++) {
      set.add(Math.round((k * (n - 1)) / (count - 1)));
    }
    return set;
  }, [rows.length]);

  if (rows.length === 0) {
    return (
      <div className="py-10 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
        No daily buckets in selected UTC period.
      </div>
    );
  }

  const hovered =
    hoveredIdx !== null && hoveredIdx >= 0 && hoveredIdx < rows.length
      ? rows[hoveredIdx]
      : null;
  const scaleMax = maxKwh > 0 ? maxKwh : 1;
  const barGapClass =
    rows.length <= 7
      ? 'gap-2.5'
      : rows.length <= 30
        ? 'gap-1'
        : rows.length <= 45
          ? 'gap-0.5'
          : 'gap-px';
  const dateSpanLabel =
    rows.length === 1
      ? `${rows[0].bucket.date} UTC`
      : `${fmtShortUtcDate(rows[0].bucket.date)} – ${fmtShortUtcDate(
          rows[rows.length - 1].bucket.date,
        )} UTC`;

  return (
    <div
      className="relative rounded-lg px-2.5 pt-2.5 pb-2"
      style={{
        backgroundColor: 'var(--bg-inset)',
        border: '1px solid var(--border-subtle)',
      }}
      onMouseLeave={() => setHoveredIdx(null)}
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
          setHoveredIdx(null);
        }
      }}
    >
      {/* Compact Hover Readout Bar */}
      <div
        className="mono-num mb-2 flex min-h-[18px] flex-wrap items-center justify-between gap-x-3 gap-y-0.5 text-[10.5px]"
        style={{ color: 'var(--text-secondary)' }}
      >
        {hovered ? (
          <>
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>
                {hovered.bucket.date} UTC
              </span>
              {hovered.hasMeasuredData ? (
                <>
                  <span style={{ color: 'var(--text-primary)' }}>
                    {fmtKwh(hovered.bucket.measuredTotalKwh)}
                  </span>
                  {hovered.bucket.sources.wallCounterKwh > 0 && (
                    <span style={{ color: 'var(--status-success)' }}>
                      {fmtKwh(hovered.bucket.sources.wallCounterKwh)} wall
                    </span>
                  )}
                  {hovered.bucket.sources.wallIntegratedKwh > 0 && (
                    <span style={{ color: 'var(--status-cyan)' }}>
                      {fmtKwh(hovered.bucket.sources.wallIntegratedKwh)} int
                    </span>
                  )}
                  {hovered.bucket.sources.componentUnmeteredKwh > 0 && (
                    <span style={{ color: 'var(--status-violet)' }}>
                      {fmtKwh(hovered.bucket.sources.componentUnmeteredKwh)} comp
                    </span>
                  )}
                </>
              ) : (
                <span style={{ color: 'var(--text-muted)' }}>
                  Unobserved gap (no measured telemetry)
                </span>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {hovered.hasMeasuredData && (
                <>
                  <span className="font-semibold" style={{ color: 'var(--status-success)' }}>
                    {fmtEnergyUsd(hovered.costUsd)}
                  </span>
                  <span style={{ color: 'var(--status-warning)' }}>
                    Avg {fmtEnergyWatts(hovered.bucket.avgPowerW)}
                  </span>
                </>
              )}
              <span style={{ color: 'var(--text-muted)' }}>
                Cov {fmtCoveragePct(hovered.bucket.coveragePct)}
              </span>
            </div>
          </>
        ) : (
          <>
            <span style={{ color: 'var(--text-muted)' }}>
              Hover any day for source breakdown, cost &amp; power
            </span>
            <span style={{ color: 'var(--text-muted)' }}>{dateSpanLabel}</span>
          </>
        )}
      </div>

      {/* Chart Body: Y-Axis + Stacked Bars */}
      <div className="flex items-stretch gap-2">
        {/* Y-Axis */}
        <div
          className="mono-num flex h-[128px] w-14 shrink-0 flex-col justify-between text-right text-[9.5px] leading-none"
          style={{ color: 'var(--text-muted)' }}
        >
          <span>{maxKwh > 0 ? fmtKwh(maxKwh) : '0.00 kWh'}</span>
          <span>{maxKwh > 0 ? fmtKwh(maxKwh / 2) : ''}</span>
          <span>0</span>
        </div>

        {/* Plot Area */}
        <div className="relative min-w-0 flex-1">
          {/* Subtle Horizontal Gridlines */}
          <div className="pointer-events-none absolute inset-x-0 top-0 flex h-[128px] flex-col justify-between">
            <div
              className="w-full border-t border-dashed"
              style={{ borderColor: 'var(--border-subtle)' }}
            />
            <div
              className="w-full border-t border-dashed"
              style={{ borderColor: 'var(--border-subtle)' }}
            />
            <div
              className="w-full border-t"
              style={{ borderColor: 'var(--border-default)' }}
            />
          </div>

          {/* Stacked Vertical Bars */}
          <div
            className={`relative z-10 flex h-[128px] items-end ${barGapClass}`}
            role="list"
            aria-label="Daily energy bars"
          >
            {rows.map((row, idx) => {
              const b = row.bucket;
              const total = b.measuredTotalKwh;
              const isUncovered = total === null;
              const isHovered = hoveredIdx === idx;
              const totalHeightPct =
                !isUncovered && total > 0
                  ? Math.max(2, (total / scaleMax) * 100)
                  : 0;
              const srcSum =
                b.sources.wallCounterKwh +
                b.sources.wallIntegratedKwh +
                b.sources.componentUnmeteredKwh;
              const wcPct = srcSum > 0 ? (b.sources.wallCounterKwh / srcSum) * 100 : 0;
              const wiPct = srcSum > 0 ? (b.sources.wallIntegratedKwh / srcSum) * 100 : 0;
              const compPct =
                srcSum > 0 ? (b.sources.componentUnmeteredKwh / srcSum) * 100 : 0;

              const ariaLabel = `${b.date} UTC: ${
                isUncovered ? 'no measured observations' : fmtKwh(total)
              }, coverage ${fmtCoveragePct(b.coveragePct)}, cost ${fmtEnergyUsd(row.costUsd)}`;

              const nativeTooltip = isUncovered
                ? [
                    `${b.date} (UTC)`,
                    'Unobserved gap (no measured telemetry)',
                    `Coverage: ${fmtCoveragePct(b.coveragePct)}`,
                  ].join('\n')
                : [
                    `${b.date} (UTC)`,
                    `Measured Total: ${fmtKwh(total)}`,
                    `Wall Counter: ${fmtKwh(b.sources.wallCounterKwh)}`,
                    `Wall Integrated: ${fmtKwh(b.sources.wallIntegratedKwh)}`,
                    `Component Sensors: ${fmtKwh(b.sources.componentUnmeteredKwh)}`,
                    `Est. Electricity Cost: ${fmtEnergyUsd(row.costUsd)} @ ${fmtEnergyRate(row.ratePerKwh)}`,
                    `Avg Power: ${fmtEnergyWatts(b.avgPowerW)}${
                      b.coincidentPeakPowerW !== null
                        ? ` · Peak: ${fmtEnergyWatts(b.coincidentPeakPowerW)}`
                        : ''
                    }`,
                    `Coverage: ${fmtCoveragePct(b.coveragePct)}${
                      b.gapCount > 0
                        ? ` (${b.gapCount} ${b.gapCount === 1 ? 'gap' : 'gaps'})`
                        : ''
                    }`,
                  ].join('\n');

              return (
                <button
                  key={b.date}
                  type="button"
                  tabIndex={0}
                  aria-label={ariaLabel}
                  title={nativeTooltip}
                  onMouseEnter={() => setHoveredIdx(idx)}
                  onFocus={() => setHoveredIdx(idx)}
                  onClick={() => setHoveredIdx(idx)}
                  className="group relative flex h-full min-w-0 flex-1 cursor-pointer flex-col justify-end rounded-t-sm outline-none transition-colors"
                  style={{
                    backgroundColor: isHovered ? 'var(--bg-hover)' : 'transparent',
                  }}
                >
                  {/* Stacked Bar Segments (bottom-to-top: Wall Counter -> Wall Integrated -> Component) */}
                  {isUncovered ? (
                    <div
                      className="mx-auto h-full w-full max-w-[36px] rounded-t-[3px] transition-opacity duration-200"
                      style={{
                        border: isHovered
                          ? '1px dashed var(--accent)'
                          : '1px dashed var(--border-default)',
                        opacity: hoveredIdx !== null && !isHovered ? 0.35 : 0.65,
                      }}
                    />
                  ) : totalHeightPct > 0 ? (
                    <div
                      className="mx-auto flex w-full max-w-[36px] flex-col-reverse overflow-hidden rounded-t-[3px] transition-[height,opacity] duration-200"
                      style={{
                        height: `${totalHeightPct}%`,
                        opacity: hoveredIdx !== null && !isHovered ? 0.55 : 1,
                      }}
                    >
                      {wcPct > 0 && (
                        <div
                          className="w-full shrink-0"
                          style={{
                            height: `${wcPct}%`,
                            backgroundColor: 'var(--status-success)',
                          }}
                        />
                      )}
                      {wiPct > 0 && (
                        <div
                          className="w-full shrink-0"
                          style={{
                            height: `${wiPct}%`,
                            backgroundColor: 'var(--status-cyan)',
                          }}
                        />
                      )}
                      {compPct > 0 && (
                        <div
                          className="w-full shrink-0"
                          style={{
                            height: `${compPct}%`,
                            backgroundColor: 'var(--status-violet)',
                          }}
                        />
                      )}
                    </div>
                  ) : (
                    <div
                      className="mx-auto h-[2px] w-full max-w-[36px] rounded-full"
                      style={{
                        backgroundColor: 'var(--status-success)',
                        opacity: hoveredIdx !== null && !isHovered ? 0.45 : 0.85,
                      }}
                    />
                  )}
                </button>
              );
            })}
          </div>

          {/* Floating Popover Tooltip (anchored inside plot area beside hovered bar — never covers top readout/header) */}
          {hovered && hoveredIdx !== null && (
            <div
              className="pointer-events-none absolute top-1 z-30 whitespace-nowrap rounded-lg px-2.5 py-1.5 text-left text-[10px]"
              style={{
                backgroundColor: 'var(--bg-popover)',
                border: '1px solid var(--border-default)',
                boxShadow: 'var(--shadow-popover)',
                color: 'var(--text-primary)',
                ...(rows.length === 1
                  ? { right: '4px' }
                  : hoveredIdx < rows.length / 2
                    ? { left: `${Math.min(50, ((hoveredIdx + 1) / rows.length) * 100 + 1)}%` }
                    : { right: `${Math.min(50, ((rows.length - hoveredIdx) / rows.length) * 100 + 1)}%` }),
              }}
            >
              <div
                className="mono-num font-semibold"
                style={{ color: 'var(--text-primary)' }}
              >
                {hovered.bucket.date} UTC ·{' '}
                {!hovered.hasMeasuredData
                  ? 'Unobserved gap'
                  : fmtKwh(hovered.bucket.measuredTotalKwh)}
              </div>

              {!hovered.hasMeasuredData ? (
                <>
                  <div
                    className="mono-num mt-0.5 text-[9.5px]"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    No measured telemetry recorded
                  </div>
                  <div
                    className="mono-num mt-0.5 flex items-center justify-between gap-2 border-t pt-0.5 text-[9.5px]"
                    style={{
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-muted)',
                    }}
                  >
                    <span>Coverage {fmtCoveragePct(hovered.bucket.coveragePct)}</span>
                    {hovered.bucket.gapCount > 0 && (
                      <span>
                        {hovered.bucket.gapCount}{' '}
                        {hovered.bucket.gapCount === 1 ? 'gap' : 'gaps'}
                      </span>
                    )}
                  </div>
                </>
              ) : (
                <>
                  <div className="mono-num mt-0.5 flex items-center gap-2 text-[9.5px]">
                    <span style={{ color: 'var(--status-success)' }}>
                      Counter {fmtKwh(hovered.bucket.sources.wallCounterKwh)}
                    </span>
                    <span style={{ color: 'var(--status-cyan)' }}>
                      Int. {fmtKwh(hovered.bucket.sources.wallIntegratedKwh)}
                    </span>
                    <span style={{ color: 'var(--status-violet)' }}>
                      Comp. {fmtKwh(hovered.bucket.sources.componentUnmeteredKwh)}
                    </span>
                  </div>
                  <div
                    className="mono-num mt-0.5 flex items-center justify-between gap-3 border-t pt-0.5 text-[9.5px]"
                    style={{
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-secondary)',
                    }}
                  >
                    <span>
                      <span
                        className="font-semibold"
                        style={{ color: 'var(--status-success)' }}
                      >
                        Est. {fmtEnergyUsd(hovered.costUsd)}
                      </span>{' '}
                      <span style={{ color: 'var(--text-muted)' }}>
                        @ {fmtEnergyRate(hovered.ratePerKwh)}
                      </span>
                    </span>
                    <span style={{ color: 'var(--status-warning)' }}>
                      Avg {fmtEnergyWatts(hovered.bucket.avgPowerW)}
                    </span>
                  </div>
                  <div
                    className="mono-num mt-0.5 flex items-center justify-between gap-3 text-[9.5px]"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    <span>
                      Coverage {fmtCoveragePct(hovered.bucket.coveragePct)}
                      {hovered.bucket.gapCount > 0
                        ? ` · ${hovered.bucket.gapCount} ${hovered.bucket.gapCount === 1 ? 'gap' : 'gaps'}`
                        : ''}
                    </span>
                    {hovered.bucket.coincidentPeakPowerW !== null && (
                      <span>Peak {fmtEnergyWatts(hovered.bucket.coincidentPeakPowerW)}</span>
                    )}
                  </div>
                </>
              )}
            </div>
          )}

          {/* X-Axis Labels */}
          <div
            className={`mono-num mt-1.5 flex items-center ${barGapClass} text-[9.5px] leading-none`}
            style={{ color: 'var(--text-muted)' }}
          >
            {rows.map((row, idx) => (
              <div key={row.bucket.date} className="min-w-0 flex-1 text-center">
                {xLabelIndices.has(idx) ? (
                  <span className="inline-block whitespace-nowrap">
                    {fmtShortUtcDate(row.bucket.date)}
                  </span>
                ) : null}
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

function CumulativeCostChart({
  rows,
  maxCostUsd,
}: {
  rows: readonly EnergyDailyViewRow[];
  maxCostUsd: number;
}) {
  const [activeIdx, setActiveIdx] = useState<number | null>(null);

  if (rows.length === 0) {
    return (
      <div className="py-10 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
        No cumulative cost data yet.
      </div>
    );
  }

  const viewW = 480;
  const viewH = 140;
  const padL = 44;
  const padR = 12;
  const padT = 12;
  const padB = 22;
  const innerW = viewW - padL - padR;
  const innerH = viewH - padT - padB;
  const yMax = maxCostUsd > 0 ? maxCostUsd * 1.1 : 1;

  const getX = (i: number) =>
    rows.length === 1 ? padL + innerW / 2 : padL + (i / (rows.length - 1)) * innerW;
  const getY = (val: number) => padT + innerH - (val / yMax) * innerH;

  // Build segmented SVG paths that break cleanly across unobserved gap days (`cumulativeCostUsd === null`)
  const segments: string[] = [];
  let curSeg: string[] = [];
  for (let i = 0; i < rows.length; i++) {
    const val = rows[i].cumulativeCostUsd;
    if (val === null) {
      if (curSeg.length > 0) {
        segments.push(curSeg.join(' '));
        curSeg = [];
      }
      continue;
    }
    const cmd = curSeg.length === 0 ? 'M' : 'L';
    curSeg.push(`${cmd}${getX(i).toFixed(1)},${getY(val).toFixed(1)}`);
  }
  if (curSeg.length > 0) segments.push(curSeg.join(' '));

  const inspected =
    activeIdx !== null && activeIdx < rows.length
      ? rows[activeIdx]
      : rows[rows.length - 1];

  return (
    <div className="space-y-2">
      <svg
        viewBox={`0 0 ${viewW} ${viewH}`}
        className="h-36 w-full overflow-visible"
        role="img"
        aria-label="Cumulative electricity cost curve"
      >
        {[0, 0.5, 1].map((frac) => {
          const y = padT + innerH * (1 - frac);
          const v = yMax * frac;
          return (
            <g key={frac}>
              <line
                x1={padL}
                y1={y}
                x2={viewW - padR}
                y2={y}
                stroke="var(--grid-line)"
                strokeWidth="1"
              />
              <text
                x={padL - 6}
                y={y + 3}
                textAnchor="end"
                fill="var(--text-muted)"
                fontSize="9"
                className="mono-num"
              >
                {fmtEnergyUsd(v)}
              </text>
            </g>
          );
        })}

        {segments.map((d, idx) => (
          <path
            key={idx}
            d={d}
            fill="none"
            stroke="var(--status-success)"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        ))}

        {rows.map((row, i) => {
          const val = row.cumulativeCostUsd;
          if (val === null) return null;
          const cx = getX(i);
          const cy = getY(val);
          const selected = activeIdx === i;
          return (
            <circle
              key={row.bucket.date}
              cx={cx}
              cy={cy}
              r={selected ? 4.5 : 3}
              fill={selected ? 'var(--accent)' : 'var(--status-success)'}
              stroke="var(--bg-surface)"
              strokeWidth="1.5"
              tabIndex={0}
              role="button"
              aria-label={`${row.bucket.date} UTC cumulative cost ${fmtEnergyUsd(val)} (daily ${fmtEnergyUsd(row.costUsd)})`}
              onMouseEnter={() => setActiveIdx(i)}
              onFocus={() => setActiveIdx(i)}
              onClick={() => setActiveIdx(i)}
              className="cursor-pointer focus:outline-none"
            />
          );
        })}
      </svg>

      {inspected && (
        <div
          className="mono-num flex flex-wrap items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-[10.5px]"
          style={{
            backgroundColor: 'var(--bg-inset)',
            border: '1px solid var(--border-subtle)',
            color: 'var(--text-secondary)',
          }}
        >
          <span>
            <strong style={{ color: 'var(--text-primary)' }}>
              {inspected.bucket.date} UTC
            </strong>{' '}
            · Cumulative {fmtEnergyUsd(inspected.cumulativeCostUsd)}
          </span>
          <span style={{ color: 'var(--text-muted)' }}>
            Day {fmtEnergyUsd(inspected.costUsd)} @ {fmtEnergyRate(inspected.ratePerKwh)}
          </span>
        </div>
      )}
    </div>
  );
}

function UtcHourlyHeatmap({
  rows,
  hourlyTruncated,
  retentionDays,
}: {
  rows: readonly EnergyHeatmapRow[];
  hourlyTruncated: boolean;
  retentionDays: number;
}) {
  // Store only the hour key (not a cell snapshot) so tariff changes and live refreshes
  // immediately reflect updated cost/metrics and prune stale keys cleanly.
  const [selectedHourKey, setSelectedHourKey] = useState<string | null>(null);
  const selectedCell = useMemo(
    () => resolveHeatmapCellByKey(rows, selectedHourKey),
    [rows, selectedHourKey],
  );

  if (rows.length === 0) {
    return (
      <div className="py-10 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
        No hourly buckets recorded within the last {retentionDays} UTC days.
      </div>
    );
  }

  return (
    <div className="space-y-2">
      <div className="overflow-x-auto">
        <div className="min-w-[420px] space-y-1">
          {/* UTC Hour Header */}
          <div className="grid grid-cols-[54px_repeat(24,minmax(0,1fr))] items-center gap-0.5 text-[9px]">
            <span className="mono-num" style={{ color: 'var(--text-muted)' }}>
              UTC
            </span>
            {Array.from({ length: 24 }, (_, h) => (
              <span
                key={h}
                className="mono-num text-center"
                style={{ color: 'var(--text-muted)' }}
              >
                {h % 3 === 0 ? String(h).padStart(2, '0') : ''}
              </span>
            ))}
          </div>

          {rows.map((row) => (
            <div
              key={row.date}
              className="grid grid-cols-[54px_repeat(24,minmax(0,1fr))] items-center gap-0.5"
            >
              <span
                className="mono-num truncate text-[9.5px]"
                style={{ color: 'var(--text-secondary)' }}
              >
                {fmtShortUtcDate(row.date)}
              </span>
              {row.cells.map((cell) => {
                const isSelected = selectedCell?.key === cell.key;
                const alpha =
                  cell.isFuture || cell.isGap
                    ? 0
                    : cell.measuredTotalKwh === 0
                      ? 0.14
                      : 0.22 + cell.intensity * 0.78;
                const hourStr = String(cell.hour).padStart(2, '0');
                const ariaLabel = cell.isFuture
                  ? `${cell.date} ${hourStr}:00 UTC: Future UTC hour`
                  : cell.isGap
                    ? `${cell.date} ${hourStr}:00 UTC: Unobserved gap`
                    : `${cell.date} ${hourStr}:00 UTC: ${fmtKwh(
                        cell.measuredTotalKwh,
                        3,
                      )}, cost ${fmtEnergyUsd(cell.costUsd)}, avg ${fmtEnergyWatts(
                        cell.avgPowerW,
                      )}, coverage ${fmtCoveragePct(cell.coveragePct)}`;

                return (
                  <button
                    key={cell.key}
                    type="button"
                    tabIndex={0}
                    aria-label={ariaLabel}
                    onMouseEnter={() => setSelectedHourKey(cell.key)}
                    onFocus={() => setSelectedHourKey(cell.key)}
                    onClick={() => setSelectedHourKey(cell.key)}
                    className="h-4 w-full cursor-pointer rounded-[2px] focus:outline-none"
                    style={{
                      backgroundColor: cell.isFuture
                        ? 'transparent'
                        : cell.isGap
                          ? 'var(--bg-inset)'
                          : `color-mix(in srgb, var(--accent) ${Math.round(
                              alpha * 100,
                            )}%, var(--bg-elevated))`,
                      opacity: cell.isFuture ? 0.35 : 1,
                      border: isSelected
                        ? '1px solid var(--text-primary)'
                        : cell.isFuture
                          ? '1px dotted var(--border-subtle)'
                          : cell.isGap
                            ? '1px dashed var(--border-strong)'
                            : '1px solid transparent',
                    }}
                  />
                );
              })}
            </div>
          ))}
        </div>
      </div>

      <div
        className="flex flex-wrap items-center gap-3 text-[9.5px]"
        style={{ color: 'var(--text-muted)' }}
      >
        <span className="inline-flex items-center gap-1">
          <span
            className="inline-block h-2.5 w-2.5 rounded-[2px]"
            style={{ backgroundColor: 'var(--accent)' }}
          />
          Measured
        </span>
        <span className="inline-flex items-center gap-1">
          <span
            className="inline-block h-2.5 w-2.5 rounded-[2px]"
            style={{
              backgroundColor: 'var(--bg-inset)',
              border: '1px dashed var(--border-strong)',
            }}
          />
          Unobserved gap
        </span>
        <span className="inline-flex items-center gap-1">
          <span
            className="inline-block h-2.5 w-2.5 rounded-[2px] opacity-50"
            style={{ border: '1px dotted var(--border-subtle)' }}
          />
          Future UTC hour
        </span>
      </div>

      <div
        className="mono-num flex flex-wrap items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-[10.5px]"
        style={{
          backgroundColor: 'var(--bg-inset)',
          border: '1px solid var(--border-subtle)',
          color: 'var(--text-secondary)',
        }}
      >
        {selectedCell ? (
          <>
            <span>
              <strong style={{ color: 'var(--text-primary)' }}>
                {selectedCell.date} {String(selectedCell.hour).padStart(2, '0')}:00Z
              </strong>{' '}
              ·{' '}
              {selectedCell.isFuture
                ? 'Future UTC hour (not yet elapsed)'
                : selectedCell.isGap
                  ? 'Unobserved gap (no measured telemetry)'
                  : `${fmtKwh(selectedCell.measuredTotalKwh, 3)} (${fmtEnergyUsd(
                      selectedCell.costUsd,
                    )})`}
            </span>
            {!selectedCell.isFuture && (
              <span style={{ color: 'var(--text-muted)' }}>
                Avg {fmtEnergyWatts(selectedCell.avgPowerW)} · Coverage{' '}
                {fmtCoveragePct(selectedCell.coveragePct)}
              </span>
            )}
          </>
        ) : (
          <span style={{ color: 'var(--text-muted)' }}>
            Select or focus any UTC hour cell to inspect kWh, average watts, and coverage.
            {hourlyTruncated
              ? ` Showing available hourly buckets from the last ${retentionDays} UTC days.`
              : ''}
          </span>
        )}
      </div>
    </div>
  );
}

function PowerVsOutputChart({
  buckets,
  maxPowerW,
  maxTokens,
}: {
  buckets: readonly EnergyPeriodBucket[];
  maxPowerW: number;
  maxTokens: number;
}) {
  const [activeIdx, setActiveIdx] = useState<number | null>(null);

  if (buckets.length === 0) {
    return (
      <div className="py-10 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
        No power/activity samples in selected UTC period.
      </div>
    );
  }

  const pScale = maxPowerW > 0 ? maxPowerW : 1;
  const tScale = maxTokens > 0 ? maxTokens : 1;
  const inspected =
    activeIdx !== null && activeIdx < buckets.length
      ? buckets[activeIdx]
      : buckets[buckets.length - 1];
  const barGapClass =
    buckets.length > 35 ? 'gap-[2px]' : buckets.length > 14 ? 'gap-[3px]' : 'gap-1';
  const minTrackWidthPx = buckets.length > 35 ? buckets.length * 8 : 0;

  return (
    <div className="space-y-2">
      <div className="overflow-x-auto">
        <div
          className={`flex h-36 items-end pt-2 ${barGapClass}`}
          style={minTrackWidthPx > 0 ? { minWidth: `${minTrackWidthPx}px` } : undefined}
          role="list"
          aria-label="Power versus output tokens"
        >
          {buckets.map((b, idx) => {
            const pH = b.avgPowerW !== null ? (b.avgPowerW / pScale) * 100 : 0;
            const tH =
              b.alignedOutputTokens > 0
                ? (b.alignedOutputTokens / tScale) * 100
                : 0;
            const selected = activeIdx === idx;
            const label = fmtActivityBucketLabel(b);

            return (
              <button
                key={b.key}
                type="button"
                tabIndex={0}
                aria-label={`${label}: avg power ${fmtEnergyWatts(b.avgPowerW)}, aligned output ${fmtCompactTokens(b.alignedOutputTokens)} tokens`}
                onMouseEnter={() => setActiveIdx(idx)}
                onFocus={() => setActiveIdx(idx)}
                onClick={() => setActiveIdx(idx)}
                className="flex h-full min-w-[5px] flex-1 cursor-pointer flex-col items-center justify-end focus:outline-none"
              >
                <div
                  className="flex h-[116px] w-full max-w-[26px] items-end gap-[2px] rounded-t-sm px-[1px]"
                  style={{
                    border: selected
                      ? '1px solid var(--accent)'
                      : '1px solid transparent',
                  }}
                >
                  <div
                    className="flex-1 rounded-t-xs"
                    style={{
                      height: `${b.avgPowerW === 0 ? 2 : pH}%`,
                      backgroundColor:
                        b.avgPowerW !== null ? 'var(--accent)' : 'transparent',
                    }}
                  />
                  <div
                    className="flex-1 rounded-t-xs"
                    style={{
                      height: `${tH}%`,
                      backgroundColor: 'var(--status-info)',
                    }}
                  />
                </div>
                <span
                  className="mono-num mt-1 truncate text-[9px]"
                  style={{
                    color: selected ? 'var(--accent)' : 'var(--text-muted)',
                  }}
                >
                  {buckets.length <= 8 ||
                  idx === 0 ||
                  idx === buckets.length - 1 ||
                  idx % Math.ceil(buckets.length / 5) === 0
                    ? label
                    : ''}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {inspected && (
        <div
          className="mono-num flex flex-wrap items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-[10.5px]"
          style={{
            backgroundColor: 'var(--bg-inset)',
            border: '1px solid var(--border-subtle)',
            color: 'var(--text-secondary)',
          }}
        >
          <span>
            <strong style={{ color: 'var(--text-primary)' }}>
              {fmtActivityBucketLabel(inspected)}
            </strong>{' '}
            · Avg {fmtEnergyWatts(inspected.avgPowerW)}
          </span>
          <span style={{ color: 'var(--text-muted)' }}>
            Aligned output:{' '}
            {inspected.alignedOutputTokens > 0
              ? fmtCompactTokens(inspected.alignedOutputTokens)
              : '0'}{' '}
            tok
          </span>
        </div>
      )}
    </div>
  );
}

function CoverageAndSourceBar({
  summary,
  sourceShares,
}: {
  summary: EnergyReportResponse['summary'];
  sourceShares: EnergyViewModel['sourceShares'];
}) {
  const cov = isNum(summary.coveragePct) ? Math.min(100, Math.max(0, summary.coveragePct)) : 0;
  const gap = Math.max(0, 100 - cov);
  const wcW = (cov * sourceShares.wallCounterPct) / 100;
  const wiW = (cov * sourceShares.wallIntegratedPct) / 100;
  const compW = (cov * sourceShares.componentUnmeteredPct) / 100;
  const zeroWOnlyCov =
    cov > 0 && wcW + wiW + compW === 0 ? cov : 0;

  return (
    <div className="space-y-2">
      <div
        className="flex h-3 w-full overflow-hidden rounded-full"
        style={{ backgroundColor: 'var(--bg-track)' }}
        role="img"
        aria-label={`Coverage ${fmtCoveragePct(summary.coveragePct)}, unobserved gaps ${fmtCoveragePct(gap)}`}
      >
        {wcW > 0 && (
          <div style={{ width: `${wcW}%`, backgroundColor: 'var(--status-success)' }} />
        )}
        {wiW > 0 && (
          <div style={{ width: `${wiW}%`, backgroundColor: 'var(--status-cyan)' }} />
        )}
        {compW > 0 && (
          <div style={{ width: `${compW}%`, backgroundColor: 'var(--status-violet)' }} />
        )}
        {zeroWOnlyCov > 0 && (
          <div style={{ width: `${zeroWOnlyCov}%`, backgroundColor: 'var(--status-info)' }} />
        )}
        {gap > 0 && (
          <div
            style={{
              width: `${gap}%`,
              backgroundColor: 'var(--bg-inset)',
            }}
          />
        )}
      </div>

      <div
        className="mono-num flex flex-wrap items-center justify-between gap-2 text-[10.5px]"
        style={{ color: 'var(--text-secondary)' }}
      >
        <div className="flex flex-wrap items-center gap-3">
          <LegendDot
            color="var(--status-success)"
            label={`Wall counter: ${fmtKwh(summary.sources.wallCounterKwh)}`}
          />
          <LegendDot
            color="var(--status-cyan)"
            label={`Integrated wall: ${fmtKwh(summary.sources.wallIntegratedKwh)}`}
          />
          <LegendDot
            color="var(--status-violet)"
            label={`Unmetered sensors: ${fmtKwh(summary.sources.componentUnmeteredKwh)}`}
          />
        </div>
        <span style={{ color: 'var(--text-muted)' }}>
          Unobserved gaps: {fmtCoveragePct(summary.coveragePct !== null ? gap : null)} ({summary.gapCount}{' '}
          {summary.gapCount === 1 ? 'discontinuity' : 'discontinuities'})
        </span>
      </div>
    </div>
  );
}

function EntityDailyTrendPanel({
  title,
  trend,
  showEstimated = false,
}: {
  title: string;
  trend: readonly EnergyEntityTrendPoint[];
  showEstimated?: boolean;
}) {
  if (trend.length === 0) {
    return (
      <div
        className="rounded-lg px-3 py-2 text-[10.5px]"
        style={{
          backgroundColor: 'var(--bg-inset)',
          border: '1px solid var(--border-subtle)',
          color: 'var(--text-muted)',
        }}
      >
        No per-day series recorded for {title}.
      </div>
    );
  }

  const maxVal = Math.max(
    ...trend.map((p) => Math.max(p.measuredKwh, showEstimated ? p.estimatedAllocationKwh : 0)),
    0.001,
  );

  return (
    <div
      className="space-y-1.5 rounded-lg p-2.5 text-[10.5px]"
      style={{
        backgroundColor: 'var(--bg-inset)',
        border: '1px solid var(--border-subtle)',
      }}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>
          Daily UTC Trend — {title}
        </span>
        <span className="mono-num text-[10px]" style={{ color: 'var(--text-muted)' }}>
          {trend.length} active {trend.length === 1 ? 'day' : 'days'}
        </span>
      </div>
      <div className="mono-num max-h-40 space-y-1 overflow-y-auto pr-1">
        {trend.map((pt) => {
          const widthPct = Math.max(
            2,
            Math.min(100, (pt.measuredKwh / maxVal) * 100),
          );
          return (
            <div
              key={pt.date}
              className="grid grid-cols-[74px_1fr_auto] items-center gap-2 text-[10px]"
            >
              <span style={{ color: 'var(--text-secondary)' }}>{pt.date}</span>
              <div
                className="h-2 overflow-hidden rounded-full"
                style={{ backgroundColor: 'var(--bg-track)' }}
              >
                <div
                  className="h-full rounded-full"
                  style={{
                    width: `${pt.measuredKwh > 0 ? widthPct : 0}%`,
                    backgroundColor: 'var(--accent)',
                  }}
                />
              </div>
              <span className="whitespace-nowrap text-right" style={{ color: 'var(--text-primary)' }}>
                {fmtKwh(pt.measuredKwh)} ({fmtEnergyUsd(pt.measuredCostUsd)} @{' '}
                {fmtEnergyRate(pt.ratePerKwh)})
                {showEstimated && pt.estimatedAllocationKwh > 0
                  ? ` · Est. ${fmtKwh(pt.estimatedAllocationKwh)} (${fmtEnergyUsd(
                      pt.estimatedAllocationCostUsd,
                    )})`
                  : ''}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function MeterDrilldownTable({
  rows,
}: {
  rows: EnergyViewModel['meters'];
}) {
  const [selectedId, setSelectedId] = useState<string | null>(null);

  if (rows.length === 0) {
    return (
      <div className="py-6 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
        No wall power meters recorded in this period/vendor view.
      </div>
    );
  }
  const selectedRow = rows.find((r) => r.meter.id === selectedId) ?? null;

  return (
    <div className="space-y-2">
      <div className="overflow-x-auto">
        <table className="w-full text-left text-[11px]">
          <thead>
            <tr
              className="border-b text-[10px] uppercase tracking-wider"
              style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}
            >
              <th className="py-1.5 pr-2 font-semibold">Meter</th>
              <th className="px-2 py-1.5 font-semibold">Vendor</th>
              <th className="px-2 py-1.5 text-right font-semibold">Wall Counter</th>
              <th className="px-2 py-1.5 text-right font-semibold">Wall Integrated</th>
              <th className="px-2 py-1.5 text-right font-semibold">Measured Total</th>
              <th className="px-2 py-1.5 text-right font-semibold">Est. Cost</th>
              <th className="px-2 py-1.5 text-right font-semibold">Avg / Peak W</th>
              <th className="py-1.5 pl-2 text-right font-semibold">Coverage</th>
            </tr>
          </thead>
          <tbody className="mono-num divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
            {rows.map(({ meter, estimatedCostUsd }) => {
              const expanded = selectedRow?.meter.id === meter.id;
              return (
                <tr key={meter.id}>
                  <td className="py-1.5 pr-2 font-medium" style={{ color: 'var(--text-primary)' }}>
                    <button
                      type="button"
                      onClick={() => setSelectedId(expanded ? null : meter.id)}
                      aria-expanded={expanded}
                      className="inline-flex cursor-pointer items-center gap-1 text-left hover:underline"
                    >
                      {expanded ? (
                        <ChevronDown className="h-3 w-3 shrink-0" style={{ color: 'var(--accent)' }} />
                      ) : (
                        <ChevronRight className="h-3 w-3 shrink-0" style={{ color: 'var(--text-muted)' }} />
                      )}
                      <span>{meter.name}</span>
                    </button>
                    {meter.isShared && (
                      <span className="ml-1.5">
                        <Pill tone="neutral">Shared ({meter.nodeIds.length})</Pill>
                      </span>
                    )}
                  </td>
                  <td className="px-2 py-1.5" style={{ color: 'var(--text-secondary)' }}>
                    {fmtVendorTagLabel(meter.vendor)}
                  </td>
                  <td className="px-2 py-1.5 text-right" style={{ color: 'var(--status-success)' }}>
                    {fmtKwh(meter.wallCounterKwh)}
                  </td>
                  <td className="px-2 py-1.5 text-right" style={{ color: 'var(--status-cyan)' }}>
                    {fmtKwh(meter.wallIntegratedKwh)}
                  </td>
                  <td className="px-2 py-1.5 text-right font-semibold" style={{ color: 'var(--text-primary)' }}>
                    {fmtKwh(meter.totalKwh)}
                  </td>
                  <td className="px-2 py-1.5 text-right" style={{ color: 'var(--text-secondary)' }}>
                    {fmtEnergyUsd(estimatedCostUsd)}
                  </td>
                  <td className="px-2 py-1.5 text-right" style={{ color: 'var(--text-secondary)' }}>
                    {fmtEnergyWatts(meter.avgPowerW)} / {fmtEnergyWatts(meter.peakPowerW)}
                  </td>
                  <td className="py-1.5 pl-2 text-right" style={{ color: 'var(--text-muted)' }}>
                    {fmtCoveragePct(meter.coveragePct)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {selectedRow && (
        <EntityDailyTrendPanel
          title={selectedRow.meter.name}
          trend={selectedRow.dailyTrend}
        />
      )}
    </div>
  );
}

function NodeDrilldownTable({
  rows,
  vendorFilter,
  totalEstimatedAllocationsKwh,
}: {
  rows: EnergyViewModel['nodes'];
  vendorFilter: string;
  totalEstimatedAllocationsKwh: number;
}) {
  const [selectedId, setSelectedId] = useState<string | null>(null);

  if (rows.length === 0) {
    return (
      <div className="py-6 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
        No node energy observations recorded in this period/vendor view.
      </div>
    );
  }
  const selectedRow = rows.find((r) => r.node.nodeId === selectedId) ?? null;

  return (
    <div className="space-y-2">
      <div className="overflow-x-auto">
        <table className="w-full text-left text-[11px]">
          <thead>
            <tr
              className="border-b text-[10px] uppercase tracking-wider"
              style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}
            >
              <th className="py-1.5 pr-2 font-semibold">Node</th>
              <th className="px-2 py-1.5 font-semibold">Vendor</th>
              <th className="px-2 py-1.5 text-right font-semibold">Measured (Unmetered / Direct)</th>
              <th className="px-2 py-1.5 text-right font-semibold">Est. Shared Wall Share</th>
              <th className="px-2 py-1.5 text-right font-semibold">Avg Component W</th>
              <th className="px-2 py-1.5 text-right font-semibold">Aligned Output</th>
              <th className="py-1.5 pl-2 text-right font-semibold">Coverage</th>
            </tr>
          </thead>
          <tbody className="mono-num divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
            {rows.map(
              ({
                node,
                measuredDirectAndComponentKwh,
                estimatedAllocationCostUsd,
              }) => {
                const expanded = selectedRow?.node.nodeId === node.nodeId;
                return (
                  <tr key={node.nodeId}>
                    <td className="py-1.5 pr-2 font-medium">
                      <div className="inline-flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => setSelectedId(expanded ? null : node.nodeId)}
                          aria-expanded={expanded}
                          aria-label={`Toggle daily trend for ${node.nodeName}`}
                          className="cursor-pointer rounded p-0.5 hover:bg-[var(--bg-hover)]"
                        >
                          {expanded ? (
                            <ChevronDown className="h-3 w-3" style={{ color: 'var(--accent)' }} />
                          ) : (
                            <ChevronRight className="h-3 w-3" style={{ color: 'var(--text-muted)' }} />
                          )}
                        </button>
                        <Link
                          to={buildEnergyNodeHref(node.nodeId, vendorFilter)}
                          className="hover:underline"
                          style={{ color: 'var(--text-primary)' }}
                        >
                          {node.nodeName}
                        </Link>
                      </div>
                    </td>
                    <td className="px-2 py-1.5" style={{ color: 'var(--text-secondary)' }}>
                      {fmtVendorTagLabel(node.vendor)}
                    </td>
                    <td className="px-2 py-1.5 text-right font-semibold" style={{ color: 'var(--text-primary)' }}>
                      {node.coveredDurationMs > 0
                        ? fmtKwh(measuredDirectAndComponentKwh)
                        : DASH}
                    </td>
                    <td className="px-2 py-1.5 text-right">
                      {node.hasEstimatedAllocation ? (
                        <span
                          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px]"
                          style={{
                            backgroundColor: 'var(--bg-inset)',
                            border: '1px dashed var(--border-strong)',
                            color: 'var(--text-secondary)',
                          }}
                          title="Estimated per-node share of a shared multi-node wall meter (not additive with measured totals)"
                        >
                          Est. {fmtKwh(node.estimatedWallAllocationKwh)}
                          {estimatedAllocationCostUsd !== null
                            ? ` (${fmtEnergyUsd(estimatedAllocationCostUsd)})`
                            : ''}
                        </span>
                      ) : (
                        <span style={{ color: 'var(--text-muted)' }}>{DASH}</span>
                      )}
                    </td>
                    <td className="px-2 py-1.5 text-right" style={{ color: 'var(--text-secondary)' }}>
                      {fmtEnergyWatts(node.avgComponentPowerW)}
                    </td>
                    <td className="px-2 py-1.5 text-right" style={{ color: 'var(--text-secondary)' }}>
                      {node.alignedOutputTokens > 0
                        ? fmtCompactTokens(node.alignedOutputTokens)
                        : '0'}
                    </td>
                    <td className="py-1.5 pl-2 text-right" style={{ color: 'var(--text-muted)' }}>
                      {fmtCoveragePct(node.coveragePct)}
                    </td>
                  </tr>
                );
              },
            )}
          </tbody>
        </table>
      </div>

      {selectedRow && (
        <EntityDailyTrendPanel
          title={selectedRow.node.nodeName}
          trend={selectedRow.dailyTrend}
          showEstimated={selectedRow.node.hasEstimatedAllocation}
        />
      )}

      {totalEstimatedAllocationsKwh > 0 && (
        <p className="text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
          Estimated shared-wall allocations ({fmtKwh(totalEstimatedAllocationsKwh)} across
          shared-meter nodes) are kept strictly separate from measured fleet totals and are
          never added to measured kWh.
        </p>
      )}
    </div>
  );
}

function VendorDrilldownTable({
  rows,
}: {
  rows: EnergyViewModel['vendors'];
}) {
  const [selectedVendor, setSelectedVendor] = useState<string | null>(null);

  if (rows.length === 0) {
    return (
      <div className="py-6 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
        No vendor breakdown data recorded in this period.
      </div>
    );
  }
  const selectedRow = rows.find((r) => r.row.vendor === selectedVendor) ?? null;

  return (
    <div className="space-y-2">
      <div className="overflow-x-auto">
        <table className="w-full text-left text-[11px]">
          <thead>
            <tr
              className="border-b text-[10px] uppercase tracking-wider"
              style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}
            >
              <th className="py-1.5 pr-2 font-semibold">Vendor</th>
              <th className="px-2 py-1.5 text-right font-semibold">Wall Counter</th>
              <th className="px-2 py-1.5 text-right font-semibold">Wall Integrated</th>
              <th className="px-2 py-1.5 text-right font-semibold">Component</th>
              <th className="px-2 py-1.5 text-right font-semibold">Measured Total</th>
              <th className="px-2 py-1.5 text-right font-semibold">Est. Cost</th>
              <th className="px-2 py-1.5 text-right font-semibold">Avg W</th>
              <th className="py-1.5 pl-2 text-right font-semibold">Coverage</th>
            </tr>
          </thead>
          <tbody className="mono-num divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
            {rows.map(({ row, estimatedCostUsd }) => {
              const expanded = selectedRow?.row.vendor === row.vendor;
              return (
                <tr key={row.vendor}>
                  <td className="py-1.5 pr-2 font-medium" style={{ color: 'var(--text-primary)' }}>
                    <button
                      type="button"
                      onClick={() => setSelectedVendor(expanded ? null : row.vendor)}
                      aria-expanded={expanded}
                      className="inline-flex cursor-pointer items-center gap-1 text-left hover:underline"
                    >
                      {expanded ? (
                        <ChevronDown className="h-3 w-3 shrink-0" style={{ color: 'var(--accent)' }} />
                      ) : (
                        <ChevronRight className="h-3 w-3 shrink-0" style={{ color: 'var(--text-muted)' }} />
                      )}
                      <span>{fmtVendorTagLabel(row.vendor)}</span>
                    </button>
                  </td>
                  <td className="px-2 py-1.5 text-right" style={{ color: 'var(--status-success)' }}>
                    {fmtKwh(row.wallCounterKwh)}
                  </td>
                  <td className="px-2 py-1.5 text-right" style={{ color: 'var(--status-cyan)' }}>
                    {fmtKwh(row.wallIntegratedKwh)}
                  </td>
                  <td className="px-2 py-1.5 text-right" style={{ color: 'var(--status-violet)' }}>
                    {fmtKwh(row.componentUnmeteredKwh)}
                  </td>
                  <td className="px-2 py-1.5 text-right font-semibold" style={{ color: 'var(--text-primary)' }}>
                    {fmtKwh(row.measuredTotalKwh)}
                  </td>
                  <td className="px-2 py-1.5 text-right" style={{ color: 'var(--text-secondary)' }}>
                    {fmtEnergyUsd(estimatedCostUsd)}
                  </td>
                  <td className="px-2 py-1.5 text-right" style={{ color: 'var(--text-secondary)' }}>
                    {fmtEnergyWatts(row.avgPowerW)}
                  </td>
                  <td className="py-1.5 pl-2 text-right" style={{ color: 'var(--text-muted)' }}>
                    {fmtCoveragePct(row.coveragePct)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {selectedRow && (
        <EntityDailyTrendPanel
          title={fmtVendorTagLabel(selectedRow.row.vendor)}
          trend={selectedRow.dailyTrend}
        />
      )}
    </div>
  );
}
