import {
  type EnergyEconomicsSummary,
  type EnergyEntityDailyPoint,
  type EnergyMeterDrilldownRow,
  type EnergyNodeDrilldownRow,
  type EnergyPeriodBucket,
  type EnergyPeriodPreset,
  type EnergyReportResponse,
  type EnergySourceQuality,
  type EnergyVendorDrilldownRow,
  type EnergyVendorFilter,
  type EnergyVendorTag,
} from '../../../shared/types.ts';
import {
  computeDailyEnergyCostUsd,
  computeEntityDatedCostUsd,
  DEFAULT_TARIFF_RATE_PER_KWH,
  ENERGY_DAILY_RETENTION_DAYS,
  MAX_TARIFF_RATE_PER_KWH,
  normalizeTariffSchedule,
  parseUtcDateStartMs,
  resolveTariffRateForDate,
  sanitizeTariffRate,
  toUtcDateKey,
  type TariffConfig,
  type TariffScheduleEntry,
} from '../../../shared/energyAccounting.ts';
import { isValidUtcDateKey } from '../../../shared/wsDelta.ts';

export {
  DEFAULT_TARIFF_RATE_PER_KWH,
  ENERGY_DAILY_RETENTION_DAYS,
  MAX_TARIFF_RATE_PER_KWH,
  type TariffConfig,
  type TariffScheduleEntry,
};

export const KWH_STORAGE_KEY = 'polydash-kwh-rate';
export const KWH_RATE_SCHEDULE_STORAGE_KEY = 'polydash-kwh-rate-schedule';
export const TARIFF_PRESETS = [0.15, 0.25, 0.3] as const;

export const ENERGY_PERIOD_OPTIONS: ReadonlyArray<{
  key: EnergyPeriodPreset;
  label: string;
}> = [
  { key: 'today', label: 'Today' },
  { key: 'yesterday', label: 'Yesterday' },
  { key: '7d', label: '7D' },
  { key: '30d', label: '30D' },
  { key: 'month', label: 'This Month' },
  { key: 'custom', label: 'Custom' },
] as const;

const ALLOWED_ACTIVE_VENDORS = new Set<string>(['nvidia', 'apple', 'amd']);

export function createDefaultTariffConfig(
  flatRate = DEFAULT_TARIFF_RATE_PER_KWH,
): TariffConfig {
  const safeRate = sanitizeTariffRate(flatRate, DEFAULT_TARIFF_RATE_PER_KWH);
  return {
    mode: 'flat',
    flatRatePerKwh: safeRate,
    fallbackRatePerKwh: safeRate,
    schedule: [],
  };
}

interface BrowserStorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

function getBrowserLocalStorage(): BrowserStorageLike | null {
  try {
    const g = globalThis as { localStorage?: BrowserStorageLike };
    if (
      g &&
      g.localStorage &&
      typeof g.localStorage.getItem === 'function' &&
      typeof g.localStorage.setItem === 'function'
    ) {
      return g.localStorage;
    }
  } catch {
    // Ignore storage access errors in restricted environments
  }
  return null;
}

interface StoredTariffScheduleBlob {
  mode?: unknown;
  fallbackRatePerKwh?: unknown;
  schedule?: unknown;
}

/**
 * Loads browser-local tariff config (`polydash-kwh-rate` + `polydash-kwh-rate-schedule`).
 * Safe in SSR / Node environments where `localStorage` is unavailable.
 */
export function loadStoredTariffConfig(): TariffConfig {
  let flatRate = DEFAULT_TARIFF_RATE_PER_KWH;
  try {
    const storage = getBrowserLocalStorage();
    if (storage) {
      const rawRate = storage.getItem(KWH_STORAGE_KEY);
      if (rawRate !== null) {
        const parsed = Number.parseFloat(rawRate);
        if (
          Number.isFinite(parsed) &&
          parsed >= 0 &&
          parsed <= MAX_TARIFF_RATE_PER_KWH
        ) {
          flatRate = sanitizeTariffRate(parsed, DEFAULT_TARIFF_RATE_PER_KWH);
        }
      }

      const rawSched = storage.getItem(KWH_RATE_SCHEDULE_STORAGE_KEY);
      if (rawSched) {
        const parsed = JSON.parse(rawSched) as StoredTariffScheduleBlob;
        if (parsed && typeof parsed === 'object') {
          const mode = parsed.mode === 'schedule' ? 'schedule' : 'flat';
          const fallbackRatePerKwh = sanitizeTariffRate(
            typeof parsed.fallbackRatePerKwh === 'number'
              ? parsed.fallbackRatePerKwh
              : flatRate,
            flatRate,
          );
          const rawList = Array.isArray(parsed.schedule)
            ? (parsed.schedule as TariffScheduleEntry[])
            : [];
          const schedule = normalizeTariffSchedule(rawList);
          return {
            mode,
            flatRatePerKwh: flatRate,
            fallbackRatePerKwh,
            schedule,
          };
        }
      }
    }
  } catch {
    // Ignore storage / parse errors in restricted environments
  }
  return createDefaultTariffConfig(flatRate);
}

/**
 * Persists flat tariff (`polydash-kwh-rate`, shared with /efficiency and /tokens)
 * and browser-local effective-UTC-date rate schedule (`polydash-kwh-rate-schedule`).
 */
export function saveStoredTariffConfig(config: TariffConfig): void {
  try {
    const storage = getBrowserLocalStorage();
    if (!storage) return;
    const safeFlat = sanitizeTariffRate(config.flatRatePerKwh);
    const safeFallback = sanitizeTariffRate(
      config.fallbackRatePerKwh,
      safeFlat,
    );
    const schedule = normalizeTariffSchedule(config.schedule);
    storage.setItem(KWH_STORAGE_KEY, String(safeFlat));
    storage.setItem(
      KWH_RATE_SCHEDULE_STORAGE_KEY,
      JSON.stringify({
        mode: config.mode === 'schedule' ? 'schedule' : 'flat',
        fallbackRatePerKwh: safeFallback,
        schedule,
      }),
    );
  } catch {
    // Ignore storage write errors
  }
}

export function upsertTariffScheduleEntry(
  config: TariffConfig,
  effectiveDate: string,
  ratePerKwh: number,
): TariffConfig | null {
  const trimmed = effectiveDate.trim();
  if (!isValidUtcDateKey(trimmed)) return null;
  if (
    !Number.isFinite(ratePerKwh) ||
    ratePerKwh < 0 ||
    ratePerKwh > MAX_TARIFF_RATE_PER_KWH
  ) {
    return null;
  }
  const nextSchedule = normalizeTariffSchedule([
    ...config.schedule,
    { effectiveDate: trimmed, ratePerKwh: sanitizeTariffRate(ratePerKwh) },
  ]);
  return {
    ...config,
    schedule: nextSchedule,
  };
}

export function removeTariffScheduleEntry(
  config: TariffConfig,
  effectiveDate: string,
): TariffConfig {
  return {
    ...config,
    schedule: config.schedule.filter((e) => e.effectiveDate !== effectiveDate),
  };
}

/**
 * Returns the active display tariff for live current-draw projections:
 * in schedule mode uses today's effective UTC rate, in flat mode uses flatRatePerKwh.
 */
export function resolveLiveDisplayRate(
  config: TariffConfig,
  todayUtcDate: string,
): number {
  return resolveTariffRateForDate(todayUtcDate, config);
}

export function formatTariffSemanticsLabel(config: TariffConfig): string {
  if (config.mode === 'schedule') {
    const count = config.schedule.length;
    return count > 0
      ? `Browser-local UTC date schedule (${count} effective ${count === 1 ? 'rate' : 'rates'}, fallback $${config.fallbackRatePerKwh.toFixed(2)}/kWh) · computational estimate, not a utility bill`
      : `Schedule mode (no dates yet — using fallback $${config.fallbackRatePerKwh.toFixed(2)}/kWh) · computational estimate, not a utility bill`;
  }
  return `Flat what-if rate ($${config.flatRatePerKwh.toFixed(2)}/kWh applied across selected UTC window) · computational estimate, not a utility bill`;
}

export function validateCustomEnergyRange(
  fromDate: string,
  toDate: string,
): { ok: true; fromDate: string; toDate: string } | { ok: false; error: string } {
  const from = fromDate.trim();
  const to = toDate.trim();
  if (!from || !to) {
    return { ok: false, error: 'Select both start and end UTC dates.' };
  }
  const startMs = parseUtcDateStartMs(from);
  const endMs = parseUtcDateStartMs(to);
  if (startMs === null || endMs === null) {
    return { ok: false, error: 'Enter valid UTC calendar dates (YYYY-MM-DD).' };
  }
  if (endMs < startMs) {
    return { ok: false, error: 'End date must be on or after start date.' };
  }
  const days = Math.floor((endMs - startMs) / 86_400_000) + 1;
  if (days > ENERGY_DAILY_RETENTION_DAYS) {
    return {
      ok: false,
      error: `Custom range cannot exceed ${ENERGY_DAILY_RETENTION_DAYS} UTC days.`,
    };
  }
  return { ok: true, fromDate: from, toDate: to };
}

export function buildEnergyApiUrl(params: {
  period: EnergyPeriodPreset;
  vendor?: EnergyVendorFilter;
  fromDate?: string;
  toDate?: string;
}): string {
  const qs = new URLSearchParams();
  qs.set('period', params.period);
  if (params.period === 'custom') {
    if (params.fromDate) qs.set('from', params.fromDate.trim());
    if (params.toDate) qs.set('to', params.toDate.trim());
  }
  if (params.vendor && ALLOWED_ACTIVE_VENDORS.has(params.vendor)) {
    qs.set('vendor', params.vendor);
  }
  return `/api/energy?${qs.toString()}`;
}

export function buildEnergyNodeHref(
  nodeId: string,
  vendor?: EnergyVendorFilter | string | null,
): string {
  const base = `/node/${encodeURIComponent(nodeId)}`;
  if (typeof vendor === 'string' && ALLOWED_ACTIVE_VENDORS.has(vendor)) {
    return `${base}?vendor=${vendor}`;
  }
  return base;
}

// ---------------------------------------------------------------------------
// Honest Formatting Helpers (`null` -> "—", valid `0` preserved)
// ---------------------------------------------------------------------------

const DASH = '—';

export function fmtKwh(val: number | null | undefined, digits = 2): string {
  if (typeof val !== 'number' || !Number.isFinite(val)) return DASH;
  if (val === 0) return `0.${'0'.repeat(digits)} kWh`;
  if (val < 0.01 && digits <= 2) return `${val.toFixed(3)} kWh`;
  if (val >= 100) return `${val.toFixed(1)} kWh`;
  return `${val.toFixed(digits)} kWh`;
}

export function fmtEnergyUsd(val: number | null | undefined): string {
  if (typeof val !== 'number' || !Number.isFinite(val)) return DASH;
  if (val === 0) return '$0.00';
  if (val < 0.01) return `$${val.toFixed(4)}`;
  if (val < 100) return `$${val.toFixed(2)}`;
  return `$${val.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

export function fmtEnergyRate(val: number | null | undefined): string {
  if (typeof val !== 'number' || !Number.isFinite(val)) return DASH;
  return `$${val.toFixed(2)}/kWh`;
}

export function fmtEnergyWatts(val: number | null | undefined): string {
  if (typeof val !== 'number' || !Number.isFinite(val)) return DASH;
  if (val === 0) return '0 W';
  if (val >= 100) return `${Math.round(val)} W`;
  return `${val.toFixed(1)} W`;
}

export function fmtCoveragePct(val: number | null | undefined): string {
  if (typeof val !== 'number' || !Number.isFinite(val)) return DASH;
  if (val >= 99.95) return '100%';
  if (val === 0) return '0%';
  return `${val.toFixed(1)}%`;
}

export function fmtEnergyDuration(ms: number | null | undefined): string {
  if (typeof ms !== 'number' || !Number.isFinite(ms) || ms < 0) return DASH;
  const totalSec = Math.round(ms / 1000);
  if (totalSec === 0) return '0m';
  const totalMin = Math.floor(totalSec / 60);
  if (totalMin < 1) return `${totalSec}s`;
  const hrs = Math.floor(totalMin / 60);
  const mins = totalMin % 60;
  if (hrs < 24) {
    return mins > 0 ? `${hrs}h ${mins}m` : `${hrs}h`;
  }
  const days = Math.floor(hrs / 24);
  const remHrs = hrs % 24;
  return remHrs > 0 ? `${days}d ${remHrs}h` : `${days}d`;
}

export function fmtSourceQualityLabel(quality: EnergySourceQuality): string {
  switch (quality) {
    case 'wall-counter':
      return 'Wall Counter';
    case 'wall-integrated':
      return 'Integrated Wall';
    case 'mixed':
      return 'Mixed (Wall + Sensors)';
    case 'component':
      return 'Component Sensors';
    case 'unknown':
    default:
      return 'Unavailable';
  }
}

export function fmtVendorTagLabel(vendor: EnergyVendorTag): string {
  switch (vendor) {
    case 'nvidia':
      return 'NVIDIA';
    case 'apple':
      return 'Apple';
    case 'amd':
      return 'AMD';
    case 'mixed':
      return 'Mixed (Multi-Vendor)';
    case 'other':
    default:
      return 'Other';
  }
}

// ---------------------------------------------------------------------------
// Complete Pure View-Model Computation for `/energy`
// ---------------------------------------------------------------------------

export interface EnergyDailyViewRow {
  bucket: EnergyPeriodBucket;
  ratePerKwh: number;
  costUsd: number | null;
  cumulativeCostUsd: number | null;
  hasMeasuredData: boolean;
}

export interface EnergyHeatmapCell {
  hour: number;
  key: string;
  date: string;
  bucket: EnergyPeriodBucket | null;
  measuredTotalKwh: number | null;
  avgPowerW: number | null;
  coveragePct: number | null;
  gapCount: number;
  costUsd: number | null;
  /** True when this UTC hour is strictly after `report.generatedAt`'s current UTC hour (not a historical gap). */
  isFuture: boolean;
  /** True when this past/current UTC hour has zero measured coverage. */
  isGap: boolean;
  /** `[0, 1]` for measured buckets, `-1` for unobserved gaps, `-2` for future UTC hours. */
  intensity: number;
}

export interface EnergyHeatmapRow {
  date: string;
  cells: EnergyHeatmapCell[];
}

export interface EnergyEntityTrendPoint {
  date: string;
  measuredKwh: number;
  estimatedAllocationKwh: number;
  ratePerKwh: number;
  measuredCostUsd: number;
  estimatedAllocationCostUsd: number;
  coveredDurationMs: number;
}

export interface EnergyMeterViewRow {
  meter: EnergyMeterDrilldownRow;
  estimatedCostUsd: number | null;
  dailyTrend: EnergyEntityTrendPoint[];
}

export interface EnergyNodeViewRow {
  node: EnergyNodeDrilldownRow;
  measuredDirectAndComponentKwh: number;
  estimatedMeasuredCostUsd: number | null;
  estimatedAllocationCostUsd: number | null;
  dailyTrend: EnergyEntityTrendPoint[];
}

export interface EnergyVendorViewRow {
  row: EnergyVendorDrilldownRow;
  estimatedCostUsd: number | null;
  dailyTrend: EnergyEntityTrendPoint[];
}

export function resolveHeatmapCellByKey(
  rows: readonly EnergyHeatmapRow[],
  hourKey: string | null,
): EnergyHeatmapCell | null {
  if (!hourKey) return null;
  for (let i = 0; i < rows.length; i++) {
    const cells = rows[i].cells;
    for (let j = 0; j < cells.length; j++) {
      if (cells[j].key === hourKey) return cells[j];
    }
  }
  return null;
}

function buildEntityDailyTrend(
  dailySeries: readonly EnergyEntityDailyPoint[] | undefined,
  tariff: TariffConfig,
): EnergyEntityTrendPoint[] {
  if (!Array.isArray(dailySeries) || dailySeries.length === 0) return [];
  const out: EnergyEntityTrendPoint[] = [];
  for (let i = 0; i < dailySeries.length; i++) {
    const pt = dailySeries[i];
    if (!pt || !isValidUtcDateKey(pt.date)) continue;
    const ratePerKwh = resolveTariffRateForDate(pt.date, tariff);
    const measuredKwh =
      typeof pt.measuredKwh === 'number' &&
      Number.isFinite(pt.measuredKwh) &&
      pt.measuredKwh >= 0
        ? pt.measuredKwh
        : 0;
    const estimatedAllocationKwh =
      typeof pt.estimatedAllocationKwh === 'number' &&
      Number.isFinite(pt.estimatedAllocationKwh) &&
      pt.estimatedAllocationKwh >= 0
        ? pt.estimatedAllocationKwh
        : 0;
    out.push({
      date: pt.date,
      measuredKwh,
      estimatedAllocationKwh,
      ratePerKwh,
      measuredCostUsd: measuredKwh * ratePerKwh,
      estimatedAllocationCostUsd: estimatedAllocationKwh * ratePerKwh,
      coveredDurationMs:
        typeof pt.coveredDurationMs === 'number' &&
        Number.isFinite(pt.coveredDurationMs) &&
        pt.coveredDurationMs >= 0
          ? pt.coveredDurationMs
          : 0,
    });
  }
  return out;
}

export interface EnergyEconomicsView {
  raw: EnergyEconomicsSummary;
  /** Strictly aligned electricity cost USD across aligned intervals (`null` when unaligned). */
  alignedElectricityCostUsd: number | null;
  /** Strictly aligned electricity USD per 1M output tokens (`null` when unaligned or 0 output). */
  electricityUsdPer1MOutputTokens: number | null;
  /** Hypothetical hosted API cost / aligned electricity cost ratio (strictly hypothetical). */
  hypotheticalRatioVsElectricity: number | null;
  activePct: number | null;
  idlePct: number | null;
  otherOrUnknownPct: number | null;
}

export interface EnergyViewModel {
  hasMeasuredData: boolean;
  totalMeasuredKwh: number | null;
  totalCostUsd: number | null;
  effectiveRatePerKwh: number | null;
  tariffSemanticsLabel: string;
  dailyRows: EnergyDailyViewRow[];
  maxDailyKwh: number;
  maxCumulativeCostUsd: number;
  heatmapRows: EnergyHeatmapRow[];
  maxHourlyKwh: number;
  activitySeries: EnergyPeriodBucket[];
  maxActivityPowerW: number;
  maxActivityTokens: number;
  sourceShares: {
    wallCounterPct: number;
    wallIntegratedPct: number;
    componentUnmeteredPct: number;
  };
  meters: EnergyMeterViewRow[];
  nodes: EnergyNodeViewRow[];
  vendors: EnergyVendorViewRow[];
  economics: EnergyEconomicsView;
}

/**
 * Pure view-model computation transforming `EnergyReportResponse` + browser-local
 * `TariffConfig` into cost curves, heatmap grids, drill-down rows, and aligned
 * Stage 3 AI economics without modifying any measured server arithmetic.
 */
export function buildEnergyViewModel(
  report: EnergyReportResponse,
  tariff: TariffConfig,
): EnergyViewModel {
  const dailyCosts = computeDailyEnergyCostUsd(report.daily, tariff);

  let runningCost = 0;
  let hasRunningCost = false;
  let maxDailyKwh = 0;
  let maxCumulativeCostUsd = 0;

  let alignedCostSum = 0;
  let hasAlignedCost = false;
  let alignedOutputSumFromDaily = 0;
  let alignedEnergySumFromDaily = 0;

  const dailyRows: EnergyDailyViewRow[] = report.daily.map((bucket) => {
    const ratePerKwh = resolveTariffRateForDate(bucket.date, tariff);
    const costUsd = dailyCosts.perDateCostUsd[bucket.date] ?? null;
    const hasMeasuredData =
      bucket.measuredTotalKwh !== null &&
      Number.isFinite(bucket.measuredTotalKwh);

    if (hasMeasuredData && bucket.measuredTotalKwh! > maxDailyKwh) {
      maxDailyKwh = bucket.measuredTotalKwh!;
    }

    let cumulativeCostUsd: number | null = null;
    if (costUsd !== null && Number.isFinite(costUsd)) {
      runningCost += costUsd;
      hasRunningCost = true;
      cumulativeCostUsd = runningCost;
      if (runningCost > maxCumulativeCostUsd) {
        maxCumulativeCostUsd = runningCost;
      }
    } else if (hasRunningCost) {
      // Preserve null for unobserved gap days so chart renders a break instead of a flat fake line
      cumulativeCostUsd = null;
    }

    if (bucket.alignedOutputTokens > 0 && bucket.alignedEnergyKwh >= 0 && hasMeasuredData) {
      alignedCostSum += bucket.alignedEnergyKwh * ratePerKwh;
      alignedOutputSumFromDaily += bucket.alignedOutputTokens;
      alignedEnergySumFromDaily += bucket.alignedEnergyKwh;
      hasAlignedCost = true;
    }

    return {
      bucket,
      ratePerKwh,
      costUsd,
      cumulativeCostUsd,
      hasMeasuredData,
    };
  });

  // Build date-based 7-day UTC hourly heatmap rows (sorted ascending by date)
  const hourlyByKey = new Map<string, EnergyPeriodBucket>();
  const hourlyDatesSet = new Set<string>();
  let maxHourlyKwh = 0;

  for (const hb of report.hourly) {
    hourlyByKey.set(hb.key, hb);
    hourlyDatesSet.add(hb.date);
    if (
      hb.measuredTotalKwh !== null &&
      Number.isFinite(hb.measuredTotalKwh) &&
      hb.measuredTotalKwh > maxHourlyKwh
    ) {
      maxHourlyKwh = hb.measuredTotalKwh;
    }
  }

  const currentUtcDate = toUtcDateKey(report.generatedAt);
  const currentUtcHour = new Date(report.generatedAt).getUTCHours();

  const sortedHeatmapDates = Array.from(hourlyDatesSet).sort();
  const heatmapRows: EnergyHeatmapRow[] = sortedHeatmapDates.map((date) => {
    const rate = resolveTariffRateForDate(date, tariff);
    const cells: EnergyHeatmapCell[] = [];
    for (let hour = 0; hour < 24; hour++) {
      const hourStr = String(hour).padStart(2, '0');
      const key = `${date}T${hourStr}`;
      const bucket = hourlyByKey.get(key) ?? null;
      const isFuture =
        date > currentUtcDate ||
        (date === currentUtcDate && hour > currentUtcHour);
      const kwh =
        !isFuture &&
        bucket &&
        bucket.measuredTotalKwh !== null &&
        Number.isFinite(bucket.measuredTotalKwh)
          ? bucket.measuredTotalKwh
          : null;
      const isGap = !isFuture && kwh === null;
      const intensity = isFuture
        ? -2
        : isGap
          ? -1
          : maxHourlyKwh > 0
            ? Math.min(1, Math.max(0, kwh! / maxHourlyKwh))
            : 0;
      cells.push({
        hour,
        key,
        date,
        bucket: isFuture ? null : bucket,
        measuredTotalKwh: kwh,
        avgPowerW: isFuture ? null : (bucket?.avgPowerW ?? null),
        coveragePct: isFuture ? null : (bucket?.coveragePct ?? null),
        gapCount: isFuture ? 0 : (bucket?.gapCount ?? 0),
        costUsd: kwh !== null ? kwh * rate : null,
        isFuture,
        isGap,
        intensity,
      });
    }
    return { date, cells };
  });

  // Power vs. Output activity series: use hourly for short windows (<= 2 days) when available, else daily
  const useHourlyActivity =
    report.daily.length <= 2 && report.hourly.length > 0;
  const activitySeries = useHourlyActivity ? report.hourly : report.daily;
  let maxActivityPowerW = 0;
  let maxActivityTokens = 0;
  for (const pt of activitySeries) {
    if (pt.avgPowerW !== null && pt.avgPowerW > maxActivityPowerW) {
      maxActivityPowerW = pt.avgPowerW;
    }
    if (pt.alignedOutputTokens > maxActivityTokens) {
      maxActivityTokens = pt.alignedOutputTokens;
    }
  }

  const totalMeasuredKwh = report.summary.measuredTotalKwh;
  const hasMeasuredData =
    totalMeasuredKwh !== null && Number.isFinite(totalMeasuredKwh);

  const src = report.summary.sources;
  const srcDenom =
    src.wallCounterKwh + src.wallIntegratedKwh + src.componentUnmeteredKwh;
  const sourceShares =
    srcDenom > 0
      ? {
          wallCounterPct: (src.wallCounterKwh / srcDenom) * 100,
          wallIntegratedPct: (src.wallIntegratedKwh / srcDenom) * 100,
          componentUnmeteredPct: (src.componentUnmeteredKwh / srcDenom) * 100,
        }
      : {
          wallCounterPct: 0,
          wallIntegratedPct: 0,
          componentUnmeteredPct: 0,
        };

  const drilldownRate =
    dailyCosts.effectiveRatePerKwh ??
    (tariff.mode === 'flat'
      ? sanitizeTariffRate(tariff.flatRatePerKwh)
      : sanitizeTariffRate(tariff.fallbackRatePerKwh));

  const meters: EnergyMeterViewRow[] = report.meters.map((meter) => {
    const dated = computeEntityDatedCostUsd(meter.dailySeries, tariff, {
      measuredKwh: meter.totalKwh,
      fallbackRatePerKwh: drilldownRate,
    });
    return {
      meter,
      estimatedCostUsd: dated.measuredCostUsd,
      dailyTrend: buildEntityDailyTrend(meter.dailySeries, tariff),
    };
  });

  const nodes: EnergyNodeViewRow[] = report.nodes.map((node) => {
    const measuredDirectAndComponentKwh =
      node.directWallKwh + node.componentUnmeteredKwh;
    const dated = computeEntityDatedCostUsd(node.dailySeries, tariff, {
      measuredKwh:
        node.coveredDurationMs > 0 ? measuredDirectAndComponentKwh : null,
      estimatedAllocationKwh: node.hasEstimatedAllocation
        ? node.estimatedWallAllocationKwh
        : null,
      fallbackRatePerKwh: drilldownRate,
    });
    return {
      node,
      measuredDirectAndComponentKwh,
      estimatedMeasuredCostUsd:
        node.coveredDurationMs > 0 ? dated.measuredCostUsd : null,
      estimatedAllocationCostUsd: node.hasEstimatedAllocation
        ? dated.estimatedAllocationCostUsd
        : null,
      dailyTrend: buildEntityDailyTrend(node.dailySeries, tariff),
    };
  });

  const vendors: EnergyVendorViewRow[] = report.vendors.map((row) => {
    const dated = computeEntityDatedCostUsd(row.dailySeries, tariff, {
      measuredKwh: row.measuredTotalKwh,
      fallbackRatePerKwh: drilldownRate,
    });
    return {
      row,
      estimatedCostUsd: dated.measuredCostUsd,
      dailyTrend: buildEntityDailyTrend(row.dailySeries, tariff),
    };
  });

  // Stage 3 Historical AI Economics (strictly aligned; zero live extrapolation)
  const econ = report.economics;
  const alignedElectricityCostUsd =
    econ.kwhPer1MOutputTokens !== null && econ.alignedOutputTokens > 0
      ? hasAlignedCost &&
        Math.abs(alignedOutputSumFromDaily - econ.alignedOutputTokens) <= 1 &&
        Math.abs(alignedEnergySumFromDaily - econ.alignedEnergyKwh) <= 1e-4
        ? alignedCostSum
        : econ.alignedEnergyKwh * drilldownRate
      : null;

  const electricityUsdPer1MOutputTokens =
    alignedElectricityCostUsd !== null && econ.alignedOutputTokens > 0
      ? (alignedElectricityCostUsd / econ.alignedOutputTokens) * 1_000_000
      : null;

  const hypotheticalRatioVsElectricity =
    econ.hasHypotheticalHostedComparison &&
    econ.hypotheticalHostedUsdPer1MOutputTokens !== null &&
    electricityUsdPer1MOutputTokens !== null &&
    electricityUsdPer1MOutputTokens > 0
      ? econ.hypotheticalHostedUsdPer1MOutputTokens /
        electricityUsdPer1MOutputTokens
      : null;

  const actSum =
    econ.activity.activeInferenceKwh +
    econ.activity.idleKwh +
    econ.activity.otherOrUnknownKwh;

  return {
    hasMeasuredData,
    totalMeasuredKwh,
    totalCostUsd: dailyCosts.totalCostUsd,
    effectiveRatePerKwh: dailyCosts.effectiveRatePerKwh,
    tariffSemanticsLabel: formatTariffSemanticsLabel(tariff),
    dailyRows,
    maxDailyKwh,
    maxCumulativeCostUsd,
    heatmapRows,
    maxHourlyKwh,
    activitySeries,
    maxActivityPowerW,
    maxActivityTokens,
    sourceShares,
    meters,
    nodes,
    vendors,
    economics: {
      raw: econ,
      alignedElectricityCostUsd,
      electricityUsdPer1MOutputTokens,
      hypotheticalRatioVsElectricity,
      activePct: actSum > 0 ? (econ.activity.activeInferenceKwh / actSum) * 100 : null,
      idlePct: actSum > 0 ? (econ.activity.idleKwh / actSum) * 100 : null,
      otherOrUnknownPct:
        actSum > 0 ? (econ.activity.otherOrUnknownKwh / actSum) * 100 : null,
    },
  };
}

// ---------------------------------------------------------------------------
// Cross-Page Daily Energy Cost Lookup (for `/tokens` Daily Volume Hover)
// ---------------------------------------------------------------------------

export interface DailyEnergyCostLookupEntry {
  date: string;
  hasMeasuredData: boolean;
  measuredTotalKwh: number | null;
  costUsd: number | null;
  ratePerKwh: number;
  coveragePct: number | null;
  avgPowerW: number | null;
  sourceQuality: EnergySourceQuality;
}

/**
 * Builds a UTC date-keyed lookup of measured daily energy & electricity cost
 * from an `/api/energy` report and browser-local tariff config.
 * Preserves honest `null` for unobserved gap days (never fabricates $0 or extrapolates).
 */
export function buildDailyEnergyCostMap(
  dailyBuckets: readonly EnergyPeriodBucket[] | null | undefined,
  tariff: TariffConfig,
): Record<string, DailyEnergyCostLookupEntry> {
  if (!Array.isArray(dailyBuckets) || dailyBuckets.length === 0) return {};
  const dailyCosts = computeDailyEnergyCostUsd(dailyBuckets, tariff);
  const out: Record<string, DailyEnergyCostLookupEntry> = Object.create(
    null,
  ) as Record<string, DailyEnergyCostLookupEntry>;

  for (let i = 0; i < dailyBuckets.length; i++) {
    const b = dailyBuckets[i];
    if (!b || !isValidUtcDateKey(b.date)) continue;
    const hasMeasuredData =
      b.measuredTotalKwh !== null && Number.isFinite(b.measuredTotalKwh);
    const ratePerKwh = resolveTariffRateForDate(b.date, tariff);
    const rawCost = hasMeasuredData ? dailyCosts.perDateCostUsd[b.date] : null;
    const costUsd =
      typeof rawCost === 'number' && Number.isFinite(rawCost) ? rawCost : null;
    out[b.date] = {
      date: b.date,
      hasMeasuredData,
      measuredTotalKwh: hasMeasuredData ? b.measuredTotalKwh : null,
      costUsd,
      ratePerKwh,
      coveragePct: b.coveragePct,
      avgPowerW: b.avgPowerW,
      sourceQuality: b.sourceQuality,
    };
  }
  return out;
}

/**
 * Resolves the `/api/energy` request URL needed to match the UTC date span of
 * `/tokens` daily buckets (`7d`, `30d`, or up to 90d custom window for `all`).
 * Returns `null` when vendor-filtered (token daily chart is cluster-wide) or empty/invalid.
 */
export function buildTokensEnergyApiUrl(params: {
  range: '7d' | '30d' | 'all';
  isVendorFiltered: boolean;
  bucketDates: readonly string[];
}): string | null {
  if (params.isVendorFiltered || params.bucketDates.length === 0) return null;
  if (params.range === '7d') {
    return buildEnergyApiUrl({ period: '7d', vendor: 'all' });
  }
  if (params.range === '30d') {
    return buildEnergyApiUrl({ period: '30d', vendor: 'all' });
  }
  const fromDate = params.bucketDates[0];
  const toDate = params.bucketDates[params.bucketDates.length - 1];
  const check = validateCustomEnergyRange(fromDate, toDate);
  if (!check.ok) return null;
  return buildEnergyApiUrl({
    period: 'custom',
    fromDate: check.fromDate,
    toDate: check.toDate,
    vendor: 'all',
  });
}
