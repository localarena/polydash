import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowDown,
  ArrowLeft,
  ArrowUp,
  ArrowUpDown,
  ArrowUpRight,
  BarChart3,
  Calendar,
  ChevronDown,
  ChevronRight,
  Cpu,
  Database,
  DollarSign,
  ExternalLink,
  Flame,
  Gauge,
  Info,
  Layers,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  Server,
  Sparkles,
  TrendingUp,
  X,
  Zap,
} from 'lucide-react';
import {
  MAX_PLAUSIBLE_DECODE_TPS,
  MAX_PLAUSIBLE_PREFILL_TPS,
  type DailyTokenBucket,
  type EnergyReportResponse,
  type EngineBackend,
  type LivePricingState,
  type TokenTotalRow,
} from '@shared/types';
import {
  estimateFleetTokenCosts,
  estimateTokenRowCost,
  fmtRatePer1M,
  fmtUsd,
  getEffectiveFrontierBenchmarks,
  getEffectiveModelProfiles,
  PRICING_SNAPSHOT_VERSION,
  type FleetTokenCostEstimate,
  type FrontierComparison,
  type ModelPricingProfile,
  type PricingRateOverrides,
  type TokenRowCostEstimate,
} from '@shared/pricing';
import {
  formatCalibrationFitStats,
  summarizePowerCoverage,
} from '@/lib/efficiency';
import {
  buildDailyEnergyCostMap,
  buildTokensEnergyApiUrl,
  createDefaultTariffConfig,
  fmtCoveragePct,
  fmtEnergyRate,
  fmtEnergyUsd,
  fmtKwh,
  loadStoredTariffConfig,
  type DailyEnergyCostLookupEntry,
  type TariffConfig,
} from '@/lib/energyView';
import {
  DASH,
  engineLabel,
  fmtCompactTokens,
  fmtNum,
  fmtRelativeTime,
  fmtShortModelName,
  fmtTps,
  fmtWatts,
  isNum,
} from '@/lib/format';
import { Link } from '@/lib/router';
import { useClusterData } from '@/lib/useClusterData';
import { getGpuVendorLabel } from '@/lib/vendorFilter';
import { requestOpenAddNodeModal } from '@/components/AppShell';
import { FleetMetricTabs } from '@/components/FleetMetricTabs';
import { EngineBadge, PanelHeader, Pill } from '@/components/ui/Badges';

const KWH_STORAGE_KEY = 'polydash-kwh-rate';
const DEFAULT_KWH_RATE = 0.25;
const ENERGY_REFRESH_INTERVAL_MS = 30_000;

function isAbortError(err: unknown): boolean {
  return (
    (err instanceof DOMException && err.name === 'AbortError') ||
    (err instanceof Error && err.name === 'AbortError')
  );
}

function loadStoredKwhRate(): number {
  try {
    const raw = window.localStorage.getItem(KWH_STORAGE_KEY);
    if (raw !== null) {
      const parsed = Number.parseFloat(raw);
      if (Number.isFinite(parsed) && parsed >= 0 && parsed <= 10) {
        return parsed;
      }
    }
  } catch {
    // Ignore storage access errors in restricted environments
  }
  return DEFAULT_KWH_RATE;
}

type TokenTimeRange = '7d' | '30d' | 'all';

const DAY_MS = 86_400_000;

function toUtcDateKey(ms: number): string {
  return new Date(ms).toISOString().slice(0, 10);
}

function parseUtcDateKeyMs(dateKey: string): number {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(dateKey);
  if (!m) return Number.NaN;
  return Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
}

function fmtShortUtcDate(dateKey: string): string {
  const ms = parseUtcDateKeyMs(dateKey);
  if (!Number.isFinite(ms)) return dateKey;
  return new Date(ms).toLocaleDateString('en-US', {
    month: 'short',
    day: 'numeric',
    timeZone: 'UTC',
  });
}

const MAX_FLEET_PEAK_MULTIPLIER = 64;

function sanitizePeak(val: number | null | undefined, maxPlausible: number): number | null {
  if (!isNum(val) || val <= 0 || val > maxPlausible) return null;
  return val;
}

function sanitizeFleetPeak(
  val: number | null | undefined,
  singleNodeMax: number,
): number | null {
  if (!isNum(val) || val <= 0 || val > singleNodeMax * MAX_FLEET_PEAK_MULTIPLIER) {
    return null;
  }
  return val;
}

function emptyDailyBucket(date: string): DailyTokenBucket {
  return {
    date,
    promptTokens: 0,
    uncachedPromptTokens: 0,
    cachedTokens: 0,
    outputTokens: 0,
    estimatedCostUsd: 0,
    cacheSavingsUsd: 0,
    peakDecodeTps: null,
    peakPrefillTps: null,
    peakFleetDecodeTps: null,
    peakFleetPrefillTps: null,
    models: [],
  };
}

function normalizeConservedCounts(entry: {
  promptTokens?: number;
  uncachedPromptTokens?: number;
  cachedTokens?: number;
  outputTokens?: number;
}): {
  uncachedPromptTokens: number;
  cachedTokens: number;
  promptTokens: number;
  outputTokens: number;
  totalTokens: number;
} {
  const rawCached = Math.max(
    0,
    typeof entry.cachedTokens === 'number' && Number.isFinite(entry.cachedTokens)
      ? entry.cachedTokens
      : 0,
  );
  const rawUncached = Math.max(
    0,
    typeof entry.uncachedPromptTokens === 'number' && Number.isFinite(entry.uncachedPromptTokens)
      ? entry.uncachedPromptTokens
      : 0,
  );
  const rawPrompt = Math.max(
    0,
    typeof entry.promptTokens === 'number' && Number.isFinite(entry.promptTokens)
      ? entry.promptTokens
      : 0,
  );
  const hasRawPrompt =
    typeof entry.promptTokens === 'number' &&
    Number.isFinite(entry.promptTokens) &&
    entry.promptTokens > 0;
  let cachedTokens = rawCached;
  let uncachedPromptTokens = rawUncached;
  if (hasRawPrompt) {
    if (rawCached > rawPrompt) {
      cachedTokens = rawPrompt;
      uncachedPromptTokens = 0;
    } else if (rawUncached + rawCached !== rawPrompt) {
      uncachedPromptTokens = Math.max(0, rawPrompt - cachedTokens);
    }
  }
  const promptTokens = uncachedPromptTokens + cachedTokens;
  const outputTokens = Math.max(
    0,
    typeof entry.outputTokens === 'number' && Number.isFinite(entry.outputTokens)
      ? entry.outputTokens
      : 0,
  );
  return {
    uncachedPromptTokens,
    cachedTokens,
    promptTokens,
    outputTokens,
    totalTokens: promptTokens + outputTokens,
  };
}

function buildWindowBuckets(
  dailyHistory: readonly DailyTokenBucket[],
  range: TokenTimeRange,
  nowMs: number,
): DailyTokenBucket[] {
  const byDate = new Map<string, DailyTokenBucket>();
  for (const b of dailyHistory) {
    if (b && typeof b.date === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(b.date)) {
      byDate.set(b.date, b);
    }
  }

  const todayKey = toUtcDateKey(nowMs);
  const todayStartMs = parseUtcDateKeyMs(todayKey);

  if (range === '7d' || range === '30d') {
    const days = range === '7d' ? 7 : 30;
    const result: DailyTokenBucket[] = [];
    for (let i = days - 1; i >= 0; i--) {
      const key = toUtcDateKey(todayStartMs - i * DAY_MS);
      result.push(byDate.get(key) ?? emptyDailyBucket(key));
    }
    return result;
  }

  // All Time chart: build contiguous UTC days from earliest recorded bucket (capped at 90 days) through today
  if (byDate.size === 0) return [];
  const sortedDates = Array.from(byDate.keys()).sort();
  const earliestMs = parseUtcDateKeyMs(sortedDates[0]);
  const latestBucketMs = parseUtcDateKeyMs(sortedDates[sortedDates.length - 1]);
  const endMs = Math.max(todayStartMs, latestBucketMs);
  const minStartMs = endMs - 89 * DAY_MS;
  const startMs = Math.max(earliestMs, minStartMs);
  const result: DailyTokenBucket[] = [];
  for (let ts = startMs; ts <= endMs; ts += DAY_MS) {
    const key = toUtcDateKey(ts);
    result.push(byDate.get(key) ?? emptyDailyBucket(key));
  }
  return result;
}

type SortKey =
  | 'model'
  | 'backend'
  | 'nodeName'
  | 'promptTokens'
  | 'cachedTokens'
  | 'cacheHitPct'
  | 'outputTokens'
  | 'totalTokens'
  | 'estimatedCostUsd'
  | 'peakDecodeTps'
  | 'peakPrefillTps'
  | 'lastUpdatedTs';

type SortDir = 'asc' | 'desc';

interface EnrichedTokenRow extends TokenTotalRow {
  totalTokens: number;
  uncachedPromptTokens: number;
  effectiveCachedTokens: number;
  effectivePromptDenom: number;
  cacheHitPct: number | null;
  cost: TokenRowCostEstimate;
  /** Populated in 7d/30d daily-rollup mode. */
  activeDays?: number;
  lastActiveDate?: string;
}

interface UsedRateSummary {
  profile: ModelPricingProfile;
  rowCount: number;
  activeRowCount: number;
  totalTokens: number;
  totalCostUsd: number;
  cacheSavingsUsd: number;
}

interface AggregateSlice {
  id: string;
  label: string;
  fullLabel: string;
  promptTokens: number;
  cachedTokens: number;
  effectiveCachedTokens: number;
  uncachedPromptTokens: number;
  outputTokens: number;
  totalTokens: number;
  rowCount: number;
  backend?: EngineBackend;
  nodeId?: string;
}

interface ModelCostSlice {
  id: string;
  label: string;
  fullLabel: string;
  inputCostUsd: number;
  cachedInputCostUsd: number;
  outputCostUsd: number;
  totalCostUsd: number;
  cacheSavingsUsd: number;
  totalTokens: number;
  rowCount: number;
  profile?: ModelPricingProfile;
}

function fmtShortProvider(profile: ModelPricingProfile): string {
  if (profile.matchType === 'tier') return 'Tier est.';
  return profile.provider.split('/')[0].trim();
}

function fmtCostBreakdownTooltip(
  item: ModelCostSlice,
  sharePct: number,
  isSelected: boolean,
): string {
  const lines: string[] = [item.fullLabel];
  if (item.profile) {
    const matchTag =
      item.profile.matchType === 'family' ? 'Family match' : 'Size-tier estimate';
    lines.push(
      `${item.profile.label} (${matchTag} · ${item.profile.provider})`,
      `Rate/1M: ${fmtRatePer1M(item.profile.inputPer1M)} in · ${fmtRatePer1M(item.profile.cachedInputPer1M)} cached · ${fmtRatePer1M(item.profile.outputPer1M)} out`,
    );
  }
  lines.push(
    `Total: ${fmtUsd(item.totalCostUsd)} (${sharePct.toFixed(1)}% of fleet cost · ${fmtCompactTokens(item.totalTokens)} tok)`,
    `Split: ${fmtUsd(item.outputCostUsd)} output + ${fmtUsd(item.inputCostUsd)} uncached + ${fmtUsd(item.cachedInputCostUsd)} cached`,
  );
  if (item.cacheSavingsUsd > 0) {
    lines.push(`Saved ${fmtUsd(item.cacheSavingsUsd)} via cache`);
  }
  if (item.id !== '__other__') {
    lines.push(
      isSelected ? 'Click to clear table filter' : 'Click to filter table to this model',
    );
  }
  return lines.join('\n');
}

function hasNoCacheDiscount(profile: {
  inputPer1M: number;
  cachedInputPer1M: number;
  hasCacheDiscount?: boolean;
}): boolean {
  return profile.hasCacheDiscount === false || profile.cachedInputPer1M === profile.inputPer1M;
}

interface PricingSourceBadgeInfo {
  label: string;
  tone: 'live' | 'cache' | 'snapshot';
  title: string;
}

function formatPricingSourceBadge(
  pricingState: LivePricingState | undefined,
): PricingSourceBadgeInfo {
  if (pricingState?.source === 'openrouter-live') {
    const synced = pricingState.fetchedAt
      ? ` · synced ${fmtRelativeTime(pricingState.fetchedAt)}`
      : '';
    return {
      label: `OpenRouter Live${synced}`,
      tone: 'live',
      title: `Live OpenRouter catalog rates (${pricingState.modelCount} models${pricingState.fetchedAt ? `, synced ${new Date(pricingState.fetchedAt).toLocaleString()}` : ''})`,
    };
  }
  if (pricingState?.source === 'openrouter-cache') {
    const synced = pricingState.fetchedAt
      ? ` · synced ${fmtRelativeTime(pricingState.fetchedAt)}`
      : '';
    return {
      label: `OpenRouter Cached${synced}`,
      tone: 'cache',
      title: `Cached OpenRouter catalog rates (${pricingState.modelCount} models${pricingState.fetchedAt ? `, last synced ${new Date(pricingState.fetchedAt).toLocaleString()}` : ''})${pricingState.lastError ? `\nLast sync note: ${pricingState.lastError}` : ''}`,
    };
  }
  return {
    label: `OpenRouter Snapshot (${PRICING_SNAPSHOT_VERSION})`,
    tone: 'snapshot',
    title: `Built-in OpenRouter pricing snapshot (${PRICING_SNAPSHOT_VERSION})${pricingState?.lastError ? `\nLast sync note: ${pricingState.lastError}` : ''}`,
  };
}

function PricingSourceBadge({ badge }: { badge: PricingSourceBadgeInfo }) {
  const style =
    badge.tone === 'live'
      ? {
          backgroundColor: 'var(--status-success-soft)',
          color: 'var(--status-success)',
          border: '1px solid color-mix(in srgb, var(--status-success) 28%, transparent)',
        }
      : badge.tone === 'cache'
        ? {
            backgroundColor: 'var(--status-info-soft, var(--accent-soft))',
            color: 'var(--status-info)',
            border: '1px solid color-mix(in srgb, var(--status-info) 28%, transparent)',
          }
        : {
            backgroundColor: 'var(--bg-inset)',
            color: 'var(--text-muted)',
            border: '1px solid var(--border-subtle)',
          };

  return (
    <span
      className="mono-num inline-flex items-center gap-1 rounded px-1.5 py-px text-[9.5px] font-medium"
      style={style}
      title={badge.title}
    >
      {badge.tone !== 'snapshot' && (
        <span
          className="h-1.5 w-1.5 shrink-0 rounded-full"
          style={{
            backgroundColor:
              badge.tone === 'live' ? 'var(--status-success)' : 'var(--status-info)',
          }}
        />
      )}
      {badge.label}
    </span>
  );
}

function enrichRow(
  row: TokenTotalRow,
  pricingRates?: PricingRateOverrides,
): EnrichedTokenRow {
  const cost = estimateTokenRowCost(row, pricingRates);
  const uncachedPrompt = cost.uncachedPromptTokens;
  const cached = cost.cachedTokens;
  const output = cost.outputTokens;
  const totalPrompt = uncachedPrompt + cached;
  const totalTokens = uncachedPrompt + cached + output;
  const cacheHitPct =
    totalPrompt > 0 ? Math.min(100, (cached / totalPrompt) * 100) : null;
  const safePeakDecode = sanitizePeak(row.peakDecodeTps, MAX_PLAUSIBLE_DECODE_TPS) ?? 0;
  const safePeakPrefill = sanitizePeak(row.peakPrefillTps, MAX_PLAUSIBLE_PREFILL_TPS) ?? 0;
  return {
    ...row,
    peakDecodeTps: safePeakDecode,
    peakPrefillTps: safePeakPrefill,
    promptTokens: totalPrompt,
    cachedTokens: cached,
    outputTokens: output,
    totalTokens,
    uncachedPromptTokens: uncachedPrompt,
    effectiveCachedTokens: cached,
    effectivePromptDenom: totalPrompt,
    cacheHitPct,
    cost,
  };
}

function fmtCostTooltip(cost: TokenRowCostEstimate): string {
  const matchTag =
    cost.profile.matchType === 'family' ? 'Family match' : 'Size-tier estimate';
  const noCacheTag = hasNoCacheDiscount(cost.profile) ? ' (no cache discount)' : '';
  const lines = [
    `${cost.profile.label} (${matchTag})`,
    `Provider: ${cost.profile.provider} · Ref: ${cost.profile.referenceModel}`,
    `Rate/1M: ${fmtRatePer1M(cost.profile.inputPer1M)} in · ${fmtRatePer1M(cost.profile.cachedInputPer1M)} cached${noCacheTag} · ${fmtRatePer1M(cost.profile.outputPer1M)} out`,
    `Split: ${fmtUsd(cost.inputCostUsd)} input + ${fmtUsd(cost.cachedInputCostUsd)} cached + ${fmtUsd(cost.outputCostUsd)} output = ${fmtUsd(cost.totalCostUsd)}`,
  ];
  if (cost.cacheSavingsUsd > 0) {
    lines.push(`Prefix cache savings: ${fmtUsd(cost.cacheSavingsUsd)}`);
  }
  return lines.join('\n');
}

function fmtExactTooltip(label: string, value: number): string {
  return `${fmtNum(value)} ${label}`;
}

function fmtStackedTooltip(
  label: string,
  output: number,
  uncachedPrompt: number,
  cached: number,
  total: number,
  sharePct: number,
): string {
  return [
    label,
    `Total: ${fmtNum(total)} (${sharePct.toFixed(1)}% of fleet)`,
    `Output: ${fmtNum(output)}`,
    `Uncached Prompt: ${fmtNum(uncachedPrompt)}`,
    `Cached Prompt: ${fmtNum(cached)}`,
  ].join('\n');
}

function StackedTokenBar({
  output,
  uncachedPrompt,
  cached,
  total,
  scaleMax,
  title,
  height = 'h-2',
}: {
  output: number;
  uncachedPrompt: number;
  cached: number;
  total: number;
  scaleMax: number;
  title: string;
  height?: string;
}) {
  const barWidthPct = scaleMax > 0 ? Math.max(total > 0 ? 1.5 : 0, (total / scaleMax) * 100) : 0;
  const sum = output + uncachedPrompt + cached;
  const denom = sum > 0 ? sum : 1;
  const outPct = (output / denom) * 100;
  const uncachedPct = (uncachedPrompt / denom) * 100;
  const cachedPct = (cached / denom) * 100;

  return (
    <div
      className={`w-full overflow-hidden rounded-full ${height}`}
      style={{ backgroundColor: 'var(--bg-track)' }}
      title={title}
    >
      {barWidthPct > 0 && (
        <div
          className="flex h-full overflow-hidden rounded-full transition-[width] duration-300"
          style={{ width: `${Math.min(100, barWidthPct)}%` }}
        >
          {outPct > 0 && (
            <div
              className="h-full shrink-0"
              style={{
                width: `${outPct}%`,
                backgroundColor: 'var(--accent)',
              }}
            />
          )}
          {uncachedPct > 0 && (
            <div
              className="h-full shrink-0"
              style={{
                width: `${uncachedPct}%`,
                backgroundColor: 'var(--status-info)',
              }}
            />
          )}
          {cachedPct > 0 && (
            <div
              className="h-full shrink-0"
              style={{
                width: `${cachedPct}%`,
                backgroundColor: 'var(--status-success)',
              }}
            />
          )}
        </div>
      )}
    </div>
  );
}

export function TokensPage() {
  const {
    snapshot,
    vendorFilter,
    setVendorFilter,
    connection,
    isStale,
    nowTick,
    error,
    refreshNow,
    authRequired,
    authGeneration,
    handleUnauthorized,
  } = useClusterData();
  const isVendorFiltered = vendorFilter !== 'all';

  const [range, setRange] = useState<TokenTimeRange>('all');
  const [search, setSearch] = useState('');
  const [nodeFilter, setNodeFilter] = useState<string>('all');
  const [backendFilter, setBackendFilter] = useState<'all' | EngineBackend>('all');
  const [sortKey, setSortKey] = useState<SortKey>('totalTokens');
  const [sortDir, setSortDir] = useState<SortDir>('desc');
  const [storedTariff] = useState<TariffConfig>(() => loadStoredTariffConfig());
  const [rateEditedInTokens, setRateEditedInTokens] = useState(false);
  const [kwhRateInput, setKwhRateInput] = useState<string>(() =>
    loadStoredKwhRate().toFixed(2),
  );
  const [rateCardOpen, setRateCardOpen] = useState(false);
  const [refreshingPrices, setRefreshingPrices] = useState(false);
  const [pricingRefreshNotice, setPricingRefreshNotice] = useState<{
    tone: 'success' | 'error';
    text: string;
  } | null>(null);

  const pricingState = snapshot?.pricingState;
  const pricingRates = pricingState?.rates;
  const pricingBadge = useMemo(
    () => formatPricingSourceBadge(pricingState),
    [pricingState],
  );
  const effectiveModelProfiles = useMemo(
    () => getEffectiveModelProfiles(pricingRates),
    [pricingRates],
  );
  const effectiveFrontierBenchmarks = useMemo(
    () => getEffectiveFrontierBenchmarks(pricingRates),
    [pricingRates],
  );

  const handleRefreshPrices = async () => {
    if (refreshingPrices) return;
    setRefreshingPrices(true);
    setPricingRefreshNotice(null);
    try {
      const res = await fetch('/api/pricing/refresh', {
        method: 'POST',
        credentials: 'same-origin',
      });
      const body = (await res.json().catch(() => ({}))) as {
        error?: string;
        retryAfterMs?: number;
      };
      if (!res.ok) {
        if (res.status === 401 || res.status === 403) {
          setPricingRefreshNotice({
            tone: 'error',
            text: body.error || 'Admin auth required to refresh prices',
          });
          return;
        }
        if (res.status === 429) {
          const retrySec =
            typeof body.retryAfterMs === 'number' &&
            Number.isFinite(body.retryAfterMs) &&
            body.retryAfterMs > 0
              ? Math.ceil(body.retryAfterMs / 1000)
              : null;
          setPricingRefreshNotice({
            tone: 'error',
            text:
              body.error ||
              (retrySec
                ? `Rate-limited — retry in ${retrySec}s`
                : 'Rate-limited — try again shortly'),
          });
          return;
        }
        setPricingRefreshNotice({
          tone: 'error',
          text: body.error || `Refresh failed (HTTP ${res.status})`,
        });
        return;
      }
      await refreshNow();
      setPricingRefreshNotice({
        tone: 'success',
        text: 'Prices refreshed',
      });
    } catch (err) {
      setPricingRefreshNotice({
        tone: 'error',
        text: err instanceof Error ? err.message : 'Network error refreshing prices',
      });
    } finally {
      setRefreshingPrices(false);
    }
  };

  const effectiveRange: TokenTimeRange = isVendorFiltered ? 'all' : range;
  const isWindowRange = effectiveRange !== 'all';
  const rangeLabel =
    effectiveRange === '7d' ? 'Last 7d' : effectiveRange === '30d' ? 'Last 30d' : 'All Time';

  const kwhRate = useMemo(() => {
    const parsed = Number.parseFloat(kwhRateInput);
    if (!Number.isFinite(parsed) || parsed < 0) return DEFAULT_KWH_RATE;
    return Math.min(10, parsed);
  }, [kwhRateInput]);

  const powerCoverage = useMemo(
    () =>
      snapshot
        ? summarizePowerCoverage(snapshot, {
            mode: 'effective',
            electricityRatePerKwh: kwhRate,
            livePowerWOverride: snapshot.summary.totalPowerW,
            streamStale: isStale,
            nowMs: nowTick,
          })
        : null,
    [snapshot, kwhRate, isStale, nowTick],
  );

  const handleKwhRateChange = (next: string) => {
    setKwhRateInput(next);
    setRateEditedInTokens(true);
    const parsed = Number.parseFloat(next);
    if (Number.isFinite(parsed) && parsed >= 0 && parsed <= 10) {
      try {
        window.localStorage.setItem(KWH_STORAGE_KEY, String(parsed));
      } catch {
        // Ignore storage write errors
      }
    }
  };

  const nowMs = snapshot?.generatedAt ?? Date.now();
  const dailyHistory = useMemo<DailyTokenBucket[]>(
    () => snapshot?.tokenSummary?.dailyHistory ?? [],
    [snapshot?.tokenSummary?.dailyHistory],
  );

  // Contiguous UTC daily buckets for the selected range (7d, 30d, or up to 90d for All Time chart)
  const chartBuckets = useMemo<DailyTokenBucket[]>(
    () => buildWindowBuckets(dailyHistory, effectiveRange, nowMs),
    [dailyHistory, effectiveRange, nowMs],
  );

  const energyRequestUrl = useMemo(
    () =>
      buildTokensEnergyApiUrl({
        range: effectiveRange,
        isVendorFiltered,
        bucketDates: chartBuckets.map((b) => b.date),
      }),
    [effectiveRange, isVendorFiltered, chartBuckets],
  );

  const [energyFetchState, setEnergyFetchState] = useState<{
    url: string | null;
    report: EnergyReportResponse | null;
  }>({ url: null, report: null });
  const energyAbortRef = useRef<AbortController | null>(null);

  // StrictMode-safe periodic fetch of GET /api/energy for real daily electricity cost in the hover popover
  useEffect(() => {
    if (authRequired) {
      if (energyAbortRef.current) {
        energyAbortRef.current.abort();
        energyAbortRef.current = null;
      }
      setEnergyFetchState({ url: null, report: null });
      return;
    }
    if (!energyRequestUrl) {
      if (energyAbortRef.current) {
        energyAbortRef.current.abort();
        energyAbortRef.current = null;
      }
      return;
    }

    let active = true;
    const url = energyRequestUrl;

    const load = async () => {
      if (energyAbortRef.current) {
        energyAbortRef.current.abort();
      }
      const controller = new AbortController();
      energyAbortRef.current = controller;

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
        if (!res.ok) return;
        const json = (await res.json()) as EnergyReportResponse;
        if (!active || controller.signal.aborted) return;
        setEnergyFetchState({ url, report: json });
      } catch (err) {
        if (!active || controller.signal.aborted || isAbortError(err)) return;
        // Gracefully degrade when persisted energy history is unavailable
      } finally {
        if (energyAbortRef.current === controller) {
          energyAbortRef.current = null;
        }
      }
    };

    void load();
    const interval = window.setInterval(() => {
      void load();
    }, ENERGY_REFRESH_INTERVAL_MS);

    return () => {
      active = false;
      window.clearInterval(interval);
      if (energyAbortRef.current) {
        energyAbortRef.current.abort();
        energyAbortRef.current = null;
      }
    };
  }, [energyRequestUrl, authRequired, authGeneration, handleUnauthorized]);

  const effectiveEnergyTariff = useMemo<TariffConfig>(
    () =>
      !rateEditedInTokens && storedTariff.mode === 'schedule'
        ? storedTariff
        : createDefaultTariffConfig(kwhRate),
    [rateEditedInTokens, storedTariff, kwhRate],
  );

  const activeEnergyReport =
    energyRequestUrl !== null && energyFetchState.url === energyRequestUrl
      ? energyFetchState.report
      : null;

  const dailyEnergyByDate = useMemo<Record<string, DailyEnergyCostLookupEntry>>(
    () => buildDailyEnergyCostMap(activeEnergyReport?.daily, effectiveEnergyTariff),
    [activeEnergyReport, effectiveEnergyTariff],
  );

  // All-time enriched rows (node x engine x model)
  const lifetimeRows = useMemo<EnrichedTokenRow[]>(() => {
    if (!snapshot) return [];
    return snapshot.tokenTotals.map((row) => enrichRow(row, pricingRates));
  }, [snapshot, pricingRates]);

  // Windowed per-model rows aggregated from dailyHistory (for 7d / 30d).
  // Prices ALL retained models per day (up to 256/day) so window costs never drop models.
  const windowRows = useMemo<EnrichedTokenRow[]>(() => {
    if (!isWindowRange) return [];
    const byKey = new Map<
      string,
      {
        model: string;
        backend: EngineBackend;
        promptTokens: number;
        uncachedPromptTokens: number;
        cachedTokens: number;
        outputTokens: number;
        activeDays: number;
        lastActiveDate: string;
      }
    >();

    for (const bucket of chartBuckets) {
      if (normalizeConservedCounts(bucket).totalTokens <= 0) continue;
      for (const m of bucket.models ?? []) {
        const counts = normalizeConservedCounts(m);
        if (counts.totalTokens <= 0) continue;

        const backend: EngineBackend = m.backend ?? 'unknown';
        const key = `daily::${backend}::${m.model}`;
        const existing = byKey.get(key);
        if (existing) {
          existing.promptTokens += counts.promptTokens;
          existing.uncachedPromptTokens += counts.uncachedPromptTokens;
          existing.cachedTokens += counts.cachedTokens;
          existing.outputTokens += counts.outputTokens;
          existing.activeDays += 1;
          if (bucket.date > existing.lastActiveDate) {
            existing.lastActiveDate = bucket.date;
          }
        } else {
          byKey.set(key, {
            model: m.model,
            backend,
            promptTokens: counts.promptTokens,
            uncachedPromptTokens: counts.uncachedPromptTokens,
            cachedTokens: counts.cachedTokens,
            outputTokens: counts.outputTokens,
            activeDays: 1,
            lastActiveDate: bucket.date,
          });
        }
      }
    }

    const out: EnrichedTokenRow[] = [];
    for (const [key, agg] of byKey.entries()) {
      const lastMs = parseUtcDateKeyMs(agg.lastActiveDate);
      const synthetic: TokenTotalRow = {
        key,
        nodeId: '',
        nodeName: `${agg.activeDays}d`,
        backend: agg.backend,
        model: agg.model,
        promptTokens: agg.promptTokens,
        uncachedPromptTokens: agg.uncachedPromptTokens,
        cachedTokens: agg.cachedTokens,
        outputTokens: agg.outputTokens,
        peakDecodeTps: 0,
        peakPrefillTps: 0,
        lastUpdatedTs: Number.isFinite(lastMs) ? lastMs : nowMs,
      };
      const enriched = enrichRow(synthetic, pricingRates);
      enriched.activeDays = agg.activeDays;
      enriched.lastActiveDate = agg.lastActiveDate;
      out.push(enriched);
    }
    return out;
  }, [isWindowRange, chartBuckets, nowMs, pricingRates]);

  // Exact daily overflow rollup across chartBuckets (models evicted beyond per-day retention cap)
  const windowOverflow = useMemo(() => {
    if (!isWindowRange) {
      return {
        modelCount: 0,
        uncachedPromptTokens: 0,
        cachedTokens: 0,
        promptTokens: 0,
        outputTokens: 0,
        totalTokens: 0,
        estimatedCostUsd: 0,
        cacheSavingsUsd: 0,
        inputCostUsd: 0,
        cachedInputCostUsd: 0,
        outputCostUsd: 0,
        activeDays: 0,
        lastActiveDate: '',
      };
    }

    let maxModelCount = 0;
    let uncachedPromptTokens = 0;
    let cachedTokens = 0;
    let outputTokens = 0;
    let estimatedCostUsd = 0;
    let cacheSavingsUsd = 0;
    let inputCostUsd = 0;
    let cachedInputCostUsd = 0;
    let outputCostUsd = 0;
    let activeDays = 0;
    let lastActiveDate = '';

    for (const bucket of chartBuckets) {
      if (normalizeConservedCounts(bucket).totalTokens <= 0) continue;
      const ov = bucket.overflow;
      if (!ov) continue;
      const counts = normalizeConservedCounts(ov);
      const cost =
        typeof ov.estimatedCostUsd === 'number' && Number.isFinite(ov.estimatedCostUsd) && ov.estimatedCostUsd > 0
          ? ov.estimatedCostUsd
          : 0;
      const savings =
        typeof ov.cacheSavingsUsd === 'number' && Number.isFinite(ov.cacheSavingsUsd) && ov.cacheSavingsUsd > 0
          ? ov.cacheSavingsUsd
          : 0;
      if (counts.totalTokens <= 0 && cost <= 0) continue;

      activeDays += 1;
      if (bucket.date > lastActiveDate) lastActiveDate = bucket.date;
      const mc =
        typeof ov.modelCount === 'number' && Number.isFinite(ov.modelCount) && ov.modelCount > 0
          ? Math.round(ov.modelCount)
          : 0;
      if (mc > maxModelCount) maxModelCount = mc;

      uncachedPromptTokens += counts.uncachedPromptTokens;
      cachedTokens += counts.cachedTokens;
      outputTokens += counts.outputTokens;
      estimatedCostUsd += cost;
      cacheSavingsUsd += savings;

      const hasSplit =
        typeof ov.inputCostUsd === 'number' &&
        Number.isFinite(ov.inputCostUsd) &&
        typeof ov.cachedInputCostUsd === 'number' &&
        Number.isFinite(ov.cachedInputCostUsd) &&
        typeof ov.outputCostUsd === 'number' &&
        Number.isFinite(ov.outputCostUsd);
      if (hasSplit) {
        inputCostUsd += Math.max(0, ov.inputCostUsd!);
        cachedInputCostUsd += Math.max(0, ov.cachedInputCostUsd!);
        outputCostUsd += Math.max(0, ov.outputCostUsd!);
      } else if (cost > 0) {
        if (counts.totalTokens > 0) {
          inputCostUsd += cost * (counts.uncachedPromptTokens / counts.totalTokens);
          cachedInputCostUsd += cost * (counts.cachedTokens / counts.totalTokens);
          outputCostUsd += cost * (counts.outputTokens / counts.totalTokens);
        } else {
          outputCostUsd += cost;
        }
      }
    }

    const promptTokens = uncachedPromptTokens + cachedTokens;
    return {
      modelCount: maxModelCount,
      uncachedPromptTokens,
      cachedTokens,
      promptTokens,
      outputTokens,
      totalTokens: promptTokens + outputTokens,
      estimatedCostUsd,
      cacheSavingsUsd,
      inputCostUsd,
      cachedInputCostUsd,
      outputCostUsd,
      activeDays,
      lastActiveDate,
    };
  }, [isWindowRange, chartBuckets]);

  const rows = isWindowRange ? windowRows : lifetimeRows;

  // Range-aware fleet cost + frontier comparisons
  const lifetimeFleetCost = useMemo(
    () => estimateFleetTokenCosts(snapshot?.tokenTotals ?? [], snapshot?.tokenSummary, pricingRates),
    [snapshot?.tokenTotals, snapshot?.tokenSummary, pricingRates],
  );

  const fleetCost = useMemo<FleetTokenCostEstimate>(() => {
    if (!isWindowRange) return lifetimeFleetCost;

    let uncachedPromptTokens = 0;
    let cachedTokens = 0;
    let outputTokens = 0;
    let fallbackBucketCostUsd = 0;
    let fallbackBucketSavingsUsd = 0;

    for (const b of chartBuckets) {
      const counts = normalizeConservedCounts(b);
      uncachedPromptTokens += counts.uncachedPromptTokens;
      cachedTokens += counts.cachedTokens;
      outputTokens += counts.outputTokens;
      if (counts.totalTokens <= 0) continue;
      // Only fall back to pre-baked bucket totals when a bucket has neither per-model entries nor overflow rollup
      const hasModels = Boolean(b.models && b.models.length > 0);
      const hasOverflow = Boolean(
        b.overflow &&
          (normalizeConservedCounts(b.overflow).totalTokens > 0 ||
            (Number.isFinite(b.overflow.estimatedCostUsd) && b.overflow.estimatedCostUsd > 0)),
      );
      if (!hasModels && !hasOverflow) {
        if (Number.isFinite(b.estimatedCostUsd) && b.estimatedCostUsd > 0) {
          fallbackBucketCostUsd += b.estimatedCostUsd;
        }
        if (Number.isFinite(b.cacheSavingsUsd) && b.cacheSavingsUsd > 0) {
          fallbackBucketSavingsUsd += b.cacheSavingsUsd;
        }
      }
    }

    let modelInputUsd = 0;
    let modelCachedUsd = 0;
    let modelOutputUsd = 0;
    let modelTotalUsd = 0;
    let modelSavingsUsd = 0;
    let matchedRows = 0;
    let fallbackRows = 0;

    for (const r of windowRows) {
      modelInputUsd += r.cost.inputCostUsd;
      modelCachedUsd += r.cost.cachedInputCostUsd;
      modelOutputUsd += r.cost.outputCostUsd;
      modelTotalUsd += r.cost.totalCostUsd;
      modelSavingsUsd += r.cost.cacheSavingsUsd;
      if (r.cost.profile.matchType === 'family') matchedRows += 1;
      else fallbackRows += 1;
    }

    // Prefer live-computed model costs (using pricingRates) + exact overflow rollup so rate updates
    // refresh 7d/30d immediately and no cost is lost even when a day exceeds per-day model retention.
    const totalCostUsd =
      modelTotalUsd + windowOverflow.estimatedCostUsd + fallbackBucketCostUsd;
    const cacheSavingsUsd =
      modelSavingsUsd + windowOverflow.cacheSavingsUsd + fallbackBucketSavingsUsd;
    const baseInputUsd = modelInputUsd + windowOverflow.inputCostUsd;
    const baseCachedUsd = modelCachedUsd + windowOverflow.cachedInputCostUsd;
    const baseOutputUsd = modelOutputUsd + windowOverflow.outputCostUsd;
    const baseSubtotal = baseInputUsd + baseCachedUsd + baseOutputUsd;
    const scale = baseSubtotal > 0 ? totalCostUsd / baseSubtotal : 1;
    const inputCostUsd = baseInputUsd * scale;
    const cachedInputCostUsd = baseCachedUsd * scale;
    const outputCostUsd = baseOutputUsd * scale;

    const frontierComparisons: FrontierComparison[] = effectiveFrontierBenchmarks.map((benchmark) => {
      const fInput = (uncachedPromptTokens / 1_000_000) * benchmark.inputPer1M;
      const fCached = (cachedTokens / 1_000_000) * benchmark.cachedInputPer1M;
      const fOutput = (outputTokens / 1_000_000) * benchmark.outputPer1M;
      const fTotal = fInput + fCached + fOutput;
      const fSavings =
        (cachedTokens / 1_000_000) *
        Math.max(0, benchmark.inputPer1M - benchmark.cachedInputPer1M);
      return {
        benchmark,
        inputCostUsd: fInput,
        cachedInputCostUsd: fCached,
        outputCostUsd: fOutput,
        totalCostUsd: fTotal,
        cacheSavingsUsd: fSavings,
        multiplierVsMatched:
          totalCostUsd > 0.0001 && fTotal > 0 ? fTotal / totalCostUsd : null,
      };
    });

    return {
      pricingVersion: PRICING_SNAPSHOT_VERSION,
      totalCostUsd,
      inputCostUsd,
      cachedInputCostUsd,
      outputCostUsd,
      cacheSavingsUsd,
      uncachedPromptTokens,
      cachedTokens,
      outputTokens,
      matchedRows,
      fallbackRows,
      archivedRowCount: 0,
      archivedCostUsd: 0,
      frontierComparisons,
    };
  }, [
    isWindowRange,
    lifetimeFleetCost,
    chartBuckets,
    windowRows,
    windowOverflow,
    effectiveFrontierBenchmarks,
  ]);

  // Aggregate unique rate profiles used across the current token table
  const usedRates = useMemo<UsedRateSummary[]>(() => {
    const map = new Map<string, UsedRateSummary>();
    for (const r of rows) {
      const id = r.cost.profile.id;
      const existing = map.get(id);
      if (existing) {
        existing.rowCount += 1;
        if (r.totalTokens > 0) existing.activeRowCount += 1;
        existing.totalTokens += r.totalTokens;
        existing.totalCostUsd += r.cost.totalCostUsd;
        existing.cacheSavingsUsd += r.cost.cacheSavingsUsd;
      } else {
        map.set(id, {
          profile: r.cost.profile,
          rowCount: 1,
          activeRowCount: r.totalTokens > 0 ? 1 : 0,
          totalTokens: r.totalTokens,
          totalCostUsd: r.cost.totalCostUsd,
          cacheSavingsUsd: r.cost.cacheSavingsUsd,
        });
      }
    }
    return Array.from(map.values()).sort(
      (a, b) => b.totalCostUsd - a.totalCostUsd || b.totalTokens - a.totalTokens || b.rowCount - a.rowCount,
    );
  }, [rows]);

  // Effective rate card entries: combine all live OpenRouter model profiles with applied row usage
  const rateCardEntries = useMemo<UsedRateSummary[]>(() => {
    const usedById = new Map<string, UsedRateSummary>(
      usedRates.map((u) => [u.profile.id, u]),
    );
    const seen = new Set<string>();
    const combined: UsedRateSummary[] = [];

    for (const profile of effectiveModelProfiles) {
      seen.add(profile.id);
      const used = usedById.get(profile.id);
      combined.push(
        used
          ? { ...used, profile }
          : {
              profile,
              rowCount: 0,
              activeRowCount: 0,
              totalTokens: 0,
              totalCostUsd: 0,
              cacheSavingsUsd: 0,
            },
      );
    }

    for (const u of usedRates) {
      if (!seen.has(u.profile.id)) {
        combined.push(u);
      }
    }

    return combined.sort(
      (a, b) =>
        (b.rowCount > 0 ? 1 : 0) - (a.rowCount > 0 ? 1 : 0) ||
        b.totalCostUsd - a.totalCostUsd ||
        b.totalTokens - a.totalTokens ||
        b.rowCount - a.rowCount,
    );
  }, [effectiveModelProfiles, usedRates]);
  const fleetStats = useMemo(() => {
    if (isWindowRange) {
      let uncachedPromptTokens = 0;
      let cachedTokens = 0;
      let outputTokens = 0;
      let modelPeakDecode = 0;
      let modelPeakPrefill = 0;
      let fleetPeakDecode = 0;
      let fleetPeakPrefill = 0;
      let activeDays = 0;

      for (const b of chartBuckets) {
        const counts = normalizeConservedCounts(b);
        uncachedPromptTokens += counts.uncachedPromptTokens;
        cachedTokens += counts.cachedTokens;
        outputTokens += counts.outputTokens;
        if (counts.totalTokens > 0) activeDays += 1;
        const pDec = sanitizePeak(b.peakDecodeTps, MAX_PLAUSIBLE_DECODE_TPS);
        if (pDec !== null && pDec > modelPeakDecode) modelPeakDecode = pDec;
        const pPre = sanitizePeak(b.peakPrefillTps, MAX_PLAUSIBLE_PREFILL_TPS);
        if (pPre !== null && pPre > modelPeakPrefill) modelPeakPrefill = pPre;
        const fDec = sanitizeFleetPeak(b.peakFleetDecodeTps, MAX_PLAUSIBLE_DECODE_TPS);
        if (fDec !== null && fDec > fleetPeakDecode) fleetPeakDecode = fDec;
        const fPre = sanitizeFleetPeak(b.peakFleetPrefillTps, MAX_PLAUSIBLE_PREFILL_TPS);
        if (fPre !== null && fPre > fleetPeakPrefill) fleetPeakPrefill = fPre;
      }

      const promptTokens = uncachedPromptTokens + cachedTokens;
      const totalTokens = promptTokens + outputTokens;
      const cacheHitPct =
        promptTokens > 0 ? Math.min(100, (cachedTokens / promptTokens) * 100) : null;
      const outputSharePct = totalTokens > 0 ? (outputTokens / totalTokens) * 100 : null;
      const modelSet = new Set(windowRows.map((r) => r.model));
      const backendSet = new Set(
        windowRows.filter((r) => r.backend !== 'unknown').map((r) => r.backend),
      );

      return {
        totalTokens,
        outputTokens,
        promptTokens,
        cachedTokens,
        uncachedPromptTokens,
        cacheHitPct,
        outputSharePct,
        modelPeakDecode,
        peakDecodeModel: '',
        modelPeakPrefill,
        fleetPeakDecode,
        fleetPeakPrefill,
        uniqueModels: modelSet.size + windowOverflow.modelCount,
        uniqueNodes: 0,
        uniqueBackends: backendSet.size,
        archivedRowCount: 0,
        activeDays,
      };
    }

    let totalTokens = 0;
    let outputTokens = 0;
    let promptTokens = 0;
    let cachedTokens = 0;
    let uncachedPromptTokens = 0;
    let effectivePromptDenom = 0;
    let modelPeakDecode = 0;
    let peakDecodeModel = '';
    let modelPeakPrefill = 0;
    const modelSet = new Set<string>();
    const nodeSet = new Set<string>();
    const backendSet = new Set<EngineBackend>();

    for (const r of lifetimeRows) {
      totalTokens += r.totalTokens;
      outputTokens += r.outputTokens;
      promptTokens += r.promptTokens;
      cachedTokens += r.cachedTokens;
      uncachedPromptTokens += r.uncachedPromptTokens;
      effectivePromptDenom += r.effectivePromptDenom;
      modelSet.add(r.model);
      nodeSet.add(r.nodeId);
      backendSet.add(r.backend);
      if (r.peakDecodeTps > modelPeakDecode) {
        modelPeakDecode = r.peakDecodeTps;
        peakDecodeModel = fmtShortModelName(r.model);
      }
      if (r.peakPrefillTps > modelPeakPrefill) {
        modelPeakPrefill = r.peakPrefillTps;
      }
    }

    const summary = snapshot?.tokenSummary;
    let fleetPeakDecode =
      sanitizeFleetPeak(summary?.peakFleetDecodeTps, MAX_PLAUSIBLE_DECODE_TPS) ?? 0;
    let fleetPeakPrefill =
      sanitizeFleetPeak(summary?.peakFleetPrefillTps, MAX_PLAUSIBLE_PREFILL_TPS) ?? 0;
    for (const b of dailyHistory) {
      const fDec = sanitizeFleetPeak(b.peakFleetDecodeTps, MAX_PLAUSIBLE_DECODE_TPS);
      if (fDec !== null && fDec > fleetPeakDecode) fleetPeakDecode = fDec;
      const fPre = sanitizeFleetPeak(b.peakFleetPrefillTps, MAX_PLAUSIBLE_PREFILL_TPS);
      if (fPre !== null && fPre > fleetPeakPrefill) fleetPeakPrefill = fPre;
    }
    const liveFleetDec = sanitizeFleetPeak(
      snapshot?.summary?.totalDecodeTps,
      MAX_PLAUSIBLE_DECODE_TPS,
    );
    if (liveFleetDec !== null && liveFleetDec > fleetPeakDecode) {
      fleetPeakDecode = liveFleetDec;
    }
    const liveFleetPre = sanitizeFleetPeak(
      snapshot?.summary?.totalPrefillTps,
      MAX_PLAUSIBLE_PREFILL_TPS,
    );
    if (liveFleetPre !== null && liveFleetPre > fleetPeakPrefill) {
      fleetPeakPrefill = liveFleetPre;
    }
    for (const h of snapshot?.summary?.recentHistory ?? []) {
      const hDec = sanitizeFleetPeak(h.decodeTps, MAX_PLAUSIBLE_DECODE_TPS);
      if (hDec !== null && hDec > fleetPeakDecode) fleetPeakDecode = hDec;
      const hPre = sanitizeFleetPeak(h.prefillTps, MAX_PLAUSIBLE_PREFILL_TPS);
      if (hPre !== null && hPre > fleetPeakPrefill) fleetPeakPrefill = hPre;
    }

    const archivedRowCount =
      summary && Number.isFinite(summary.archivedRowCount) && summary.archivedRowCount > 0
        ? Math.round(summary.archivedRowCount)
        : 0;
    const archivedUncached =
      summary && Number.isFinite(summary.archivedUncachedPromptTokens) && summary.archivedUncachedPromptTokens > 0
        ? summary.archivedUncachedPromptTokens
        : 0;
    const archivedCached =
      summary && Number.isFinite(summary.archivedCachedTokens) && summary.archivedCachedTokens > 0
        ? summary.archivedCachedTokens
        : 0;
    const archivedOutput =
      summary && Number.isFinite(summary.archivedOutputTokens) && summary.archivedOutputTokens > 0
        ? summary.archivedOutputTokens
        : 0;
    const archivedPrompt = archivedUncached + archivedCached;

    uncachedPromptTokens += archivedUncached;
    cachedTokens += archivedCached;
    promptTokens += archivedPrompt;
    effectivePromptDenom += archivedPrompt;
    outputTokens += archivedOutput;
    totalTokens += archivedPrompt + archivedOutput;

    const cacheHitPct =
      effectivePromptDenom > 0
        ? Math.min(100, (cachedTokens / effectivePromptDenom) * 100)
        : null;
    const outputSharePct = totalTokens > 0 ? (outputTokens / totalTokens) * 100 : null;
    const activeDays = dailyHistory.filter(
      (b) => (b.uncachedPromptTokens ?? 0) + (b.cachedTokens ?? 0) + (b.outputTokens ?? 0) > 0,
    ).length;

    return {
      totalTokens,
      outputTokens,
      promptTokens,
      cachedTokens,
      uncachedPromptTokens,
      cacheHitPct,
      outputSharePct,
      modelPeakDecode,
      peakDecodeModel,
      modelPeakPrefill,
      fleetPeakDecode,
      fleetPeakPrefill,
      uniqueModels: modelSet.size,
      uniqueNodes: nodeSet.size,
      uniqueBackends: backendSet.size,
      archivedRowCount,
      activeDays,
    };
  }, [
    isWindowRange,
    chartBuckets,
    windowRows,
    windowOverflow.modelCount,
    lifetimeRows,
    snapshot?.tokenSummary,
    snapshot?.summary,
    dailyHistory,
  ]);

  // Daily history coverage vs All-Time totals (P2-1 undated legacy v5 history or >90d rolling retention)
  const dailyCoverage = useMemo(() => {
    const summary = snapshot?.tokenSummary;
    let measuredDailyTokens = 0;
    for (const b of dailyHistory) {
      measuredDailyTokens += normalizeConservedCounts(b).totalTokens;
    }

    let lifetimeTokens = 0;
    if (summary) {
      lifetimeTokens = normalizeConservedCounts(summary).totalTokens;
    } else {
      for (const r of lifetimeRows) {
        lifetimeTokens += r.totalTokens;
      }
    }

    const hasUndatedLegacyFlag = Boolean(summary?.hasUndatedLegacyTotals);
    const uncoveredTokens = Math.max(0, lifetimeTokens - measuredDailyTokens);
    const hasCoverageGap = lifetimeTokens > 0 && uncoveredTokens > 0;
    const measuredDailySince =
      summary?.measuredDailySince ?? (dailyHistory.length > 0 ? dailyHistory[0].date : null);

    return {
      measuredDailyTokens,
      lifetimeTokens,
      uncoveredTokens,
      hasUndatedLegacyTotals: hasUndatedLegacyFlag,
      hasCoverageGap,
      measuredDailySince,
    };
  }, [snapshot?.tokenSummary, dailyHistory, lifetimeRows]);

  // Daily & Weekly Averages derived from firstRecordedAt + active range window
  const periodAverages = useMemo(() => {
    const todayStartMs = parseUtcDateKeyMs(toUtcDateKey(nowMs));
    let earliestTs: number | null = null;

    const firstRecordedAt = snapshot?.tokenSummary?.firstRecordedAt;
    if (typeof firstRecordedAt === 'number' && Number.isFinite(firstRecordedAt) && firstRecordedAt > 0) {
      earliestTs = firstRecordedAt;
    }
    if (dailyHistory.length > 0) {
      const firstBucketMs = parseUtcDateKeyMs(dailyHistory[0].date);
      if (Number.isFinite(firstBucketMs) && (earliestTs === null || firstBucketMs < earliestTs)) {
        earliestTs = firstBucketMs;
      }
    }
    for (const r of lifetimeRows) {
      const candidate =
        typeof r.firstSeenTs === 'number' && Number.isFinite(r.firstSeenTs) && r.firstSeenTs > 0
          ? r.firstSeenTs
          : r.lastUpdatedTs;
      if (Number.isFinite(candidate) && candidate > 0 && (earliestTs === null || candidate < earliestTs)) {
        earliestTs = candidate;
      }
    }

    const firstDayStartMs =
      earliestTs !== null ? parseUtcDateKeyMs(toUtcDateKey(earliestTs)) : todayStartMs;
    const trackedSpanDays = Math.max(
      1,
      Math.floor((todayStartMs - firstDayStartMs) / DAY_MS) + 1,
    );

    // When All-Time includes pre-v6 undated legacy history, base 7d/30d window averages on
    // the measured daily tracking span so fresh post-upgrade days are not artificially diluted.
    let windowSpanDays = trackedSpanDays;
    if (isWindowRange && dailyCoverage.hasUndatedLegacyTotals) {
      if (dailyCoverage.measuredDailySince) {
        const measuredMs = parseUtcDateKeyMs(dailyCoverage.measuredDailySince);
        if (Number.isFinite(measuredMs)) {
          windowSpanDays = Math.max(1, Math.floor((todayStartMs - measuredMs) / DAY_MS) + 1);
        }
      } else {
        windowSpanDays = 1;
      }
    }

    const denominatorDays =
      effectiveRange === '7d'
        ? Math.min(7, windowSpanDays)
        : effectiveRange === '30d'
          ? Math.min(30, windowSpanDays)
          : trackedSpanDays;

    const avgTokensPerDay = fleetStats.totalTokens / denominatorDays;
    const avgOutputPerDay = fleetStats.outputTokens / denominatorDays;
    const avgPromptPerDay = fleetStats.promptTokens / denominatorDays;
    const avgCostPerDay = fleetCost.totalCostUsd / denominatorDays;
    const avgCacheSavingsPerDay = fleetCost.cacheSavingsUsd / denominatorDays;

    const avgTokensPerWeek = avgTokensPerDay * 7;
    const avgOutputPerWeek = avgOutputPerDay * 7;
    const avgPromptPerWeek = avgPromptPerDay * 7;
    const avgCostPerWeek = avgCostPerDay * 7;
    const avgCacheSavingsPerWeek = avgCacheSavingsPerDay * 7;

    const isWeeklyPace = denominatorDays < 7;
    const denomLabel =
      effectiveRange === '7d' && windowSpanDays >= 7
        ? 'over 7d'
        : effectiveRange === '30d' && windowSpanDays >= 30
          ? 'over 30d'
          : `over ${denominatorDays} ${denominatorDays === 1 ? 'day' : 'days'}`;

    return {
      trackedSpanDays,
      denominatorDays,
      activeDays: fleetStats.activeDays,
      denomLabel,
      isWeeklyPace,
      avgTokensPerDay,
      avgOutputPerDay,
      avgPromptPerDay,
      avgCostPerDay,
      avgCacheSavingsPerDay,
      avgTokensPerWeek,
      avgOutputPerWeek,
      avgPromptPerWeek,
      avgCostPerWeek,
      avgCacheSavingsPerWeek,
      firstRecordedDate: earliestTs !== null ? toUtcDateKey(earliestTs) : null,
    };
  }, [
    nowMs,
    snapshot?.tokenSummary?.firstRecordedAt,
    dailyHistory,
    lifetimeRows,
    effectiveRange,
    isWindowRange,
    dailyCoverage.hasUndatedLegacyTotals,
    dailyCoverage.measuredDailySince,
    fleetStats,
    fleetCost,
  ]);

  // Visual breakdown: Top Models by Cost (aggregated by model across nodes/backends)
  const topModelsByCost = useMemo<ModelCostSlice[]>(() => {
    const byModel = new Map<string, ModelCostSlice>();
    for (const r of rows) {
      const existing = byModel.get(r.model);
      if (existing) {
        existing.inputCostUsd += r.cost.inputCostUsd;
        existing.cachedInputCostUsd += r.cost.cachedInputCostUsd;
        existing.outputCostUsd += r.cost.outputCostUsd;
        existing.totalCostUsd += r.cost.totalCostUsd;
        existing.cacheSavingsUsd += r.cost.cacheSavingsUsd;
        existing.totalTokens += r.totalTokens;
        existing.rowCount += 1;
      } else {
        byModel.set(r.model, {
          id: r.model,
          label: fmtShortModelName(r.model),
          fullLabel: r.model,
          inputCostUsd: r.cost.inputCostUsd,
          cachedInputCostUsd: r.cost.cachedInputCostUsd,
          outputCostUsd: r.cost.outputCostUsd,
          totalCostUsd: r.cost.totalCostUsd,
          cacheSavingsUsd: r.cost.cacheSavingsUsd,
          totalTokens: r.totalTokens,
          rowCount: 1,
          profile: r.cost.profile,
        });
      }
    }
    const sorted = Array.from(byModel.values())
      .filter((m) => m.totalCostUsd > 0)
      .sort((a, b) => b.totalCostUsd - a.totalCostUsd || b.totalTokens - a.totalTokens);
    const hasOverflowCost = isWindowRange && windowOverflow.estimatedCostUsd > 0;
    const MAX_VISIBLE = 10;

    if (sorted.length <= MAX_VISIBLE && !hasOverflowCost) return sorted;
    if (sorted.length < MAX_VISIBLE && hasOverflowCost) {
      const overflowSlice: ModelCostSlice = {
        id: '__other__',
        label:
          windowOverflow.modelCount > 0
            ? `Other (${windowOverflow.modelCount} overflow models)`
            : 'Other models (overflow)',
        fullLabel: 'Models beyond per-day retention cap (exact cost rollup)',
        inputCostUsd: windowOverflow.inputCostUsd,
        cachedInputCostUsd: windowOverflow.cachedInputCostUsd,
        outputCostUsd: windowOverflow.outputCostUsd,
        totalCostUsd: windowOverflow.estimatedCostUsd,
        cacheSavingsUsd: windowOverflow.cacheSavingsUsd,
        totalTokens: windowOverflow.totalTokens,
        rowCount: Math.max(1, windowOverflow.modelCount),
      };
      return [...sorted, overflowSlice];
    }

    const head = sorted.slice(0, MAX_VISIBLE - 1);
    const tail = sorted.slice(MAX_VISIBLE - 1);
    const otherModelCount = tail.length + (hasOverflowCost ? windowOverflow.modelCount : 0);
    const other: ModelCostSlice = {
      id: '__other__',
      label: `Other (${otherModelCount} models)`,
      fullLabel: [
        ...tail.map((t) => t.fullLabel),
        ...(hasOverflowCost ? ['+ daily overflow rollup'] : []),
      ].join(', '),
      inputCostUsd:
        tail.reduce((s, t) => s + t.inputCostUsd, 0) +
        (hasOverflowCost ? windowOverflow.inputCostUsd : 0),
      cachedInputCostUsd:
        tail.reduce((s, t) => s + t.cachedInputCostUsd, 0) +
        (hasOverflowCost ? windowOverflow.cachedInputCostUsd : 0),
      outputCostUsd:
        tail.reduce((s, t) => s + t.outputCostUsd, 0) +
        (hasOverflowCost ? windowOverflow.outputCostUsd : 0),
      totalCostUsd:
        tail.reduce((s, t) => s + t.totalCostUsd, 0) +
        (hasOverflowCost ? windowOverflow.estimatedCostUsd : 0),
      cacheSavingsUsd:
        tail.reduce((s, t) => s + t.cacheSavingsUsd, 0) +
        (hasOverflowCost ? windowOverflow.cacheSavingsUsd : 0),
      totalTokens:
        tail.reduce((s, t) => s + t.totalTokens, 0) +
        (hasOverflowCost ? windowOverflow.totalTokens : 0),
      rowCount:
        tail.reduce((s, t) => s + t.rowCount, 0) +
        (hasOverflowCost ? Math.max(1, windowOverflow.modelCount) : 0),
    };
    return [...head, other];
  }, [rows, isWindowRange, windowOverflow]);

  // Visual breakdown: Top Models by Volume (aggregated by model across nodes/backends)
  const topModels = useMemo(() => {
    const byModel = new Map<string, AggregateSlice>();
    for (const r of rows) {
      const existing = byModel.get(r.model);
      if (existing) {
        existing.promptTokens += r.promptTokens;
        existing.cachedTokens += r.cachedTokens;
        existing.effectiveCachedTokens += r.effectiveCachedTokens;
        existing.uncachedPromptTokens += r.uncachedPromptTokens;
        existing.outputTokens += r.outputTokens;
        existing.totalTokens += r.totalTokens;
        existing.rowCount += 1;
      } else {
        byModel.set(r.model, {
          id: r.model,
          label: fmtShortModelName(r.model),
          fullLabel: r.model,
          promptTokens: r.promptTokens,
          cachedTokens: r.cachedTokens,
          effectiveCachedTokens: r.effectiveCachedTokens,
          uncachedPromptTokens: r.uncachedPromptTokens,
          outputTokens: r.outputTokens,
          totalTokens: r.totalTokens,
          rowCount: 1,
        });
      }
    }
    const sorted = Array.from(byModel.values()).sort((a, b) => b.totalTokens - a.totalTokens);
    const hasOverflowTokens = isWindowRange && windowOverflow.totalTokens > 0;
    const MAX_VISIBLE = 10;

    if (sorted.length <= MAX_VISIBLE && !hasOverflowTokens) return sorted;
    if (sorted.length < MAX_VISIBLE && hasOverflowTokens) {
      const overflowSlice: AggregateSlice = {
        id: '__other__',
        label:
          windowOverflow.modelCount > 0
            ? `Other (${windowOverflow.modelCount} overflow models)`
            : 'Other models (overflow)',
        fullLabel: 'Models beyond per-day retention cap (exact token rollup)',
        promptTokens: windowOverflow.promptTokens,
        cachedTokens: windowOverflow.cachedTokens,
        effectiveCachedTokens: windowOverflow.cachedTokens,
        uncachedPromptTokens: windowOverflow.uncachedPromptTokens,
        outputTokens: windowOverflow.outputTokens,
        totalTokens: windowOverflow.totalTokens,
        rowCount: Math.max(1, windowOverflow.modelCount),
      };
      return [...sorted, overflowSlice];
    }

    const head = sorted.slice(0, MAX_VISIBLE - 1);
    const tail = sorted.slice(MAX_VISIBLE - 1);
    const otherModelCount = tail.length + (hasOverflowTokens ? windowOverflow.modelCount : 0);
    const other: AggregateSlice = {
      id: '__other__',
      label: `Other (${otherModelCount} models)`,
      fullLabel: [
        ...tail.map((t) => t.fullLabel),
        ...(hasOverflowTokens ? ['+ daily overflow rollup'] : []),
      ].join(', '),
      promptTokens:
        tail.reduce((s, t) => s + t.promptTokens, 0) +
        (hasOverflowTokens ? windowOverflow.promptTokens : 0),
      cachedTokens:
        tail.reduce((s, t) => s + t.cachedTokens, 0) +
        (hasOverflowTokens ? windowOverflow.cachedTokens : 0),
      effectiveCachedTokens:
        tail.reduce((s, t) => s + t.effectiveCachedTokens, 0) +
        (hasOverflowTokens ? windowOverflow.cachedTokens : 0),
      uncachedPromptTokens:
        tail.reduce((s, t) => s + t.uncachedPromptTokens, 0) +
        (hasOverflowTokens ? windowOverflow.uncachedPromptTokens : 0),
      outputTokens:
        tail.reduce((s, t) => s + t.outputTokens, 0) +
        (hasOverflowTokens ? windowOverflow.outputTokens : 0),
      totalTokens:
        tail.reduce((s, t) => s + t.totalTokens, 0) +
        (hasOverflowTokens ? windowOverflow.totalTokens : 0),
      rowCount:
        tail.reduce((s, t) => s + t.rowCount, 0) +
        (hasOverflowTokens ? Math.max(1, windowOverflow.modelCount) : 0),
    };
    return [...head, other];
  }, [rows, isWindowRange, windowOverflow]);

  // Visual breakdown: By Node
  const byNode = useMemo<AggregateSlice[]>(() => {
    const map = new Map<string, AggregateSlice>();
    for (const r of rows) {
      const existing = map.get(r.nodeId);
      if (existing) {
        existing.promptTokens += r.promptTokens;
        existing.cachedTokens += r.cachedTokens;
        existing.effectiveCachedTokens += r.effectiveCachedTokens;
        existing.uncachedPromptTokens += r.uncachedPromptTokens;
        existing.outputTokens += r.outputTokens;
        existing.totalTokens += r.totalTokens;
        existing.rowCount += 1;
      } else {
        map.set(r.nodeId, {
          id: r.nodeId,
          nodeId: r.nodeId,
          label: r.nodeName.replace(/\.local$/i, ''),
          fullLabel: r.nodeName,
          promptTokens: r.promptTokens,
          cachedTokens: r.cachedTokens,
          effectiveCachedTokens: r.effectiveCachedTokens,
          uncachedPromptTokens: r.uncachedPromptTokens,
          outputTokens: r.outputTokens,
          totalTokens: r.totalTokens,
          rowCount: 1,
        });
      }
    }
    return Array.from(map.values()).sort((a, b) => b.totalTokens - a.totalTokens);
  }, [rows]);

  // Visual breakdown: By Engine/Backend
  const byBackend = useMemo<AggregateSlice[]>(() => {
    const map = new Map<EngineBackend, AggregateSlice>();
    for (const r of rows) {
      const existing = map.get(r.backend);
      if (existing) {
        existing.promptTokens += r.promptTokens;
        existing.cachedTokens += r.cachedTokens;
        existing.effectiveCachedTokens += r.effectiveCachedTokens;
        existing.uncachedPromptTokens += r.uncachedPromptTokens;
        existing.outputTokens += r.outputTokens;
        existing.totalTokens += r.totalTokens;
        existing.rowCount += 1;
      } else {
        map.set(r.backend, {
          id: r.backend,
          backend: r.backend,
          label: engineLabel(r.backend),
          fullLabel: engineLabel(r.backend),
          promptTokens: r.promptTokens,
          cachedTokens: r.cachedTokens,
          effectiveCachedTokens: r.effectiveCachedTokens,
          uncachedPromptTokens: r.uncachedPromptTokens,
          outputTokens: r.outputTokens,
          totalTokens: r.totalTokens,
          rowCount: 1,
        });
      }
    }
    return Array.from(map.values()).sort((a, b) => b.totalTokens - a.totalTokens);
  }, [rows]);

  // Filter options
  const nodeOptions = useMemo(
    () => byNode.map((n) => ({ id: n.id, label: n.label, count: n.rowCount })),
    [byNode],
  );
  const backendOptions = useMemo(
    () =>
      byBackend.map((b) => ({
        id: b.backend!,
        label: b.label,
        count: b.rowCount,
      })),
    [byBackend],
  );

  // Effective node & backend filters (ignore stale selections from another vendor when GPU vendor filter changes)
  const effectiveNodeFilter = useMemo(() => {
    if (nodeFilter === 'all') return 'all';
    return nodeOptions.some((n) => n.id === nodeFilter) ? nodeFilter : 'all';
  }, [nodeFilter, nodeOptions]);

  const effectiveBackendFilter = useMemo<'all' | EngineBackend>(() => {
    if (backendFilter === 'all') return 'all';
    return backendOptions.some((b) => b.id === backendFilter) ? backendFilter : 'all';
  }, [backendFilter, backendOptions]);

  // Filtered + sorted rows for the interactive table
  const filteredRows = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = rows.filter((r) => {
      if (!isWindowRange && effectiveNodeFilter !== 'all' && r.nodeId !== effectiveNodeFilter) return false;
      if (effectiveBackendFilter !== 'all' && r.backend !== effectiveBackendFilter) return false;
      if (q) {
        const hay = `${r.model} ${r.nodeName} ${r.backend} ${engineLabel(r.backend)}`.toLowerCase();
        const terms = q.split(/\s+/);
        if (!terms.every((t) => hay.includes(t))) return false;
      }
      return true;
    });

    const mult = sortDir === 'desc' ? -1 : 1;
    list.sort((a, b) => {
      let cmp = 0;
      switch (sortKey) {
        case 'model':
          cmp = a.model.localeCompare(b.model, undefined, { sensitivity: 'base' });
          break;
        case 'backend':
          cmp = engineLabel(a.backend).localeCompare(engineLabel(b.backend), undefined, {
            sensitivity: 'base',
          });
          break;
        case 'nodeName':
          cmp = isWindowRange
            ? (a.activeDays ?? 0) - (b.activeDays ?? 0)
            : a.nodeName.localeCompare(b.nodeName, undefined, { sensitivity: 'base' });
          break;
        case 'promptTokens':
          cmp = a.promptTokens - b.promptTokens;
          break;
        case 'cachedTokens':
          cmp = a.cachedTokens - b.cachedTokens;
          break;
        case 'cacheHitPct':
          cmp = (a.cacheHitPct ?? -1) - (b.cacheHitPct ?? -1);
          break;
        case 'outputTokens':
          cmp = a.outputTokens - b.outputTokens;
          break;
        case 'totalTokens':
          cmp = a.totalTokens - b.totalTokens;
          break;
        case 'estimatedCostUsd':
          cmp = a.cost.totalCostUsd - b.cost.totalCostUsd;
          break;
        case 'peakDecodeTps':
          cmp = a.peakDecodeTps - b.peakDecodeTps;
          break;
        case 'peakPrefillTps':
          cmp = a.peakPrefillTps - b.peakPrefillTps;
          break;
        case 'lastUpdatedTs':
          cmp = a.lastUpdatedTs - b.lastUpdatedTs;
          break;
      }
      if (cmp !== 0) return cmp * mult;
      return b.totalTokens - a.totalTokens;
    });

    return list;
  }, [rows, isWindowRange, search, effectiveNodeFilter, effectiveBackendFilter, sortKey, sortDir]);

  const hasFilters =
    search.trim().length > 0 ||
    (!isWindowRange && effectiveNodeFilter !== 'all') ||
    effectiveBackendFilter !== 'all';

  const includeOverflowInTable =
    isWindowRange && !hasFilters && (windowOverflow.totalTokens > 0 || windowOverflow.estimatedCostUsd > 0);

  // Footer totals for currently filtered view (includes overflow rollup when unfiltered in 7d/30d)
  const filteredTotals = useMemo(() => {
    let promptTokens = 0;
    let cachedTokens = 0;
    let effectivePromptDenom = 0;
    let outputTokens = 0;
    let totalTokens = 0;
    let totalCostUsd = 0;
    let cacheSavingsUsd = 0;
    let peakDecodeTps = 0;
    let peakPrefillTps = 0;
    let lastUpdatedTs = 0;

    for (const r of filteredRows) {
      promptTokens += r.promptTokens;
      cachedTokens += r.cachedTokens;
      effectivePromptDenom += r.effectivePromptDenom;
      outputTokens += r.outputTokens;
      totalTokens += r.totalTokens;
      totalCostUsd += r.cost.totalCostUsd;
      cacheSavingsUsd += r.cost.cacheSavingsUsd;
      if (r.peakDecodeTps > peakDecodeTps) peakDecodeTps = r.peakDecodeTps;
      if (r.peakPrefillTps > peakPrefillTps) peakPrefillTps = r.peakPrefillTps;
      if (r.lastUpdatedTs > lastUpdatedTs) lastUpdatedTs = r.lastUpdatedTs;
    }

    if (includeOverflowInTable) {
      promptTokens += windowOverflow.promptTokens;
      cachedTokens += windowOverflow.cachedTokens;
      effectivePromptDenom += windowOverflow.promptTokens;
      outputTokens += windowOverflow.outputTokens;
      totalTokens += windowOverflow.totalTokens;
      totalCostUsd += windowOverflow.estimatedCostUsd;
      cacheSavingsUsd += windowOverflow.cacheSavingsUsd;
      if (windowOverflow.lastActiveDate) {
        const ovMs = parseUtcDateKeyMs(windowOverflow.lastActiveDate);
        if (Number.isFinite(ovMs) && ovMs > lastUpdatedTs) lastUpdatedTs = ovMs;
      }
    }

    return {
      promptTokens,
      cachedTokens,
      cacheHitPct:
        effectivePromptDenom > 0
          ? Math.min(100, (cachedTokens / effectivePromptDenom) * 100)
          : null,
      outputTokens,
      totalTokens,
      totalCostUsd,
      cacheSavingsUsd,
      peakDecodeTps,
      peakPrefillTps,
      lastUpdatedTs,
    };
  }, [filteredRows, includeOverflowInTable, windowOverflow]);

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDir((d) => (d === 'desc' ? 'asc' : 'desc'));
    } else {
      setSortKey(key);
      // Text columns default ascending, numeric columns default descending
      setSortDir(key === 'model' || key === 'backend' || key === 'nodeName' ? 'asc' : 'desc');
    }
  };

  const resetFilters = () => {
    setSearch('');
    setNodeFilter('all');
    setBackendFilter('all');
  };

  if (!snapshot) {
    const isDisconnected = connection === 'offline' || Boolean(error);
    return (
      <div className="flex min-h-[60vh] flex-col items-center justify-center gap-3 text-center">
        {isDisconnected ? (
          <div
            className="flex h-10 w-10 items-center justify-center rounded-xl"
            style={{
              backgroundColor: 'var(--status-danger-soft)',
              color: 'var(--status-danger)',
            }}
          >
            <AlertTriangle className="h-5 w-5" />
          </div>
        ) : (
          <div
            className="h-6 w-6 animate-spin rounded-full border-2 border-t-transparent"
            style={{ borderColor: 'var(--accent)', borderTopColor: 'transparent' }}
          />
        )}
        <div className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>
          {isDisconnected ? 'Disconnected from token telemetry' : 'Loading token telemetry…'}
        </div>
        <div className="mono-num text-xs" style={{ color: 'var(--text-muted)' }}>
          {error ? `Waiting for backend (${error})` : `WebSocket status: ${connection}`}
        </div>
        {isDisconnected && (
          <button
            type="button"
            onClick={() => void refreshNow()}
            className="mt-1 inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90"
            style={{
              backgroundColor: 'var(--accent)',
              color: 'var(--text-inverse)',
            }}
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Retry connection
          </button>
        )}
      </div>
    );
  }

  const maxModelCostUsd = topModelsByCost[0]?.totalCostUsd ?? 0;
  const maxModelTokens = topModels[0]?.totalTokens ?? 0;
  const activeNodes = byNode.filter((n) => n.totalTokens > 0);
  const idleNodeCount = byNode.length - activeNodes.length;
  const activeBackends = byBackend.filter((b) => b.totalTokens > 0);
  const idleBackendCount = byBackend.length - activeBackends.length;
  const maxNodeTokens = activeNodes[0]?.totalTokens ?? 0;
  const maxBackendTokens = activeBackends[0]?.totalTokens ?? 0;
  const livePowerW = powerCoverage?.livePowerW ?? null;
  const dailyPowerKwh = powerCoverage?.dailyPowerKwh ?? null;
  const dailyPowerCostUsd = powerCoverage?.projectedDailyCostUsd ?? null;
  const monthlyPowerCostUsd = powerCoverage?.projectedMonthlyCostUsd ?? null;
  const archivedRowCount = fleetCost.archivedRowCount ?? 0;
  const archivedCostUsd = fleetCost.archivedCostUsd ?? 0;
  const activeMatchedRows = rows.filter(
    (r) => r.totalTokens > 0 && r.cost.profile.matchType === 'family',
  ).length;
  const activeFallbackRows = rows.filter(
    (r) => r.totalTokens > 0 && r.cost.profile.matchType === 'tier',
  ).length;
  const hasFleetPeakDecode = fleetStats.fleetPeakDecode > 0;
  const displayPeakDecode = hasFleetPeakDecode
    ? Math.max(fleetStats.fleetPeakDecode, fleetStats.modelPeakDecode)
    : fleetStats.modelPeakDecode;
  const bestPrefillPeak =
    fleetStats.fleetPeakPrefill > 0
      ? Math.max(fleetStats.fleetPeakPrefill, fleetStats.modelPeakPrefill)
      : fleetStats.modelPeakPrefill;
  const peakCardLabel = hasFleetPeakDecode
    ? effectiveRange === '7d'
      ? '7-Day Fleet Peak'
      : effectiveRange === '30d'
        ? '30-Day Fleet Peak'
        : 'All-Time Fleet Peak'
    : effectiveRange === '7d'
      ? '7-Day Model Peak'
      : effectiveRange === '30d'
        ? '30-Day Model Peak'
        : 'All-Time Model Peak';
  const peakCardSub = hasFleetPeakDecode
    ? fleetStats.modelPeakDecode > 0 && bestPrefillPeak > 0
      ? `Single-model peak ${fmtTps(fleetStats.modelPeakDecode)} · Prefill ${fmtTps(bestPrefillPeak)} tok/s`
      : fleetStats.modelPeakDecode > 0
        ? `Single-model peak ${fmtTps(fleetStats.modelPeakDecode)} tok/s`
        : bestPrefillPeak > 0
          ? `Prefill ${fmtTps(bestPrefillPeak)} tok/s`
          : `${rangeLabel} aggregate fleet peak`
    : bestPrefillPeak > 0
      ? `Single-model prefill ${fmtTps(bestPrefillPeak)} tok/s`
      : fleetStats.peakDecodeModel || `${rangeLabel} single-model peak`;
  const peakCardTitle = (() => {
    const lines: string[] = [];
    if (hasFleetPeakDecode) {
      lines.push(
        `${rangeLabel} fleet aggregate decode peak: ${fmtTps(displayPeakDecode)} tok/s`,
      );
    }
    if (fleetStats.modelPeakDecode > 0) {
      lines.push(
        `${rangeLabel} single-model decode peak: ${fmtTps(fleetStats.modelPeakDecode)} tok/s${fleetStats.peakDecodeModel ? ` (${fleetStats.peakDecodeModel})` : ''}`,
      );
    }
    if (fleetStats.fleetPeakPrefill > 0) {
      lines.push(
        `${rangeLabel} fleet aggregate prefill peak: ${fmtTps(Math.max(fleetStats.fleetPeakPrefill, fleetStats.modelPeakPrefill))} tok/s`,
      );
    }
    if (fleetStats.modelPeakPrefill > 0) {
      lines.push(
        `${rangeLabel} single-model prefill peak: ${fmtTps(fleetStats.modelPeakPrefill)} tok/s`,
      );
    }
    return lines.length > 0
      ? lines.join('\n')
      : `No ${rangeLabel.toLowerCase()} decode peak recorded`;
  })();

  return (
    <div className="space-y-3">
      {/* Page Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Link
            to="/"
            className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium transition-colors hover:bg-[var(--bg-hover)]"
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            <ArrowLeft className="h-3 w-3" />
            Overview
          </Link>
          <div className="flex flex-wrap items-center gap-2">
            <h1
              className="text-[15px] font-bold leading-tight tracking-tight"
              style={{ color: 'var(--text-primary)' }}
            >
              Tokens Tracked
            </h1>
            {isVendorFiltered && (
              <button
                type="button"
                onClick={() => setVendorFilter('all')}
                title="Clear GPU vendor filter (show all vendors)"
                className="mono-num inline-flex cursor-pointer items-center gap-1 rounded-md px-1.5 py-0.5 text-[10.5px] font-semibold leading-none transition-opacity hover:opacity-90"
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  color: 'var(--accent)',
                  border: '1px solid var(--accent-border)',
                }}
              >
                <span>{getGpuVendorLabel(vendorFilter)} GPU</span>
                <X className="h-3 w-3" />
              </button>
            )}
            <span className="mono-num text-[11.5px] leading-tight" style={{ color: 'var(--text-muted)' }}>
              {isWindowRange ? (
                <>
                  {rangeLabel} · {fleetStats.uniqueModels} models · {fleetStats.activeDays}/
                  {chartBuckets.length} active days
                  {fleetStats.uniqueBackends > 0 ? ` · ${fleetStats.uniqueBackends} engines` : ''}
                </>
              ) : (
                <>
                  {fleetStats.uniqueModels} models · {rows.length} tracked rows
                  {fleetStats.archivedRowCount > 0 ? ` (+${fleetStats.archivedRowCount} archived)` : ''} ·{' '}
                  {fleetStats.uniqueNodes} nodes · {fleetStats.uniqueBackends} engines
                </>
              )}
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {/* Time-Range Segmented Selector */}
          <div
            role="group"
            aria-label="Token time range"
            className="inline-flex items-center rounded-lg p-0.5"
            style={{
              backgroundColor: 'var(--bg-inset)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            {(
              [
                { id: '7d', label: '7 Days' },
                { id: '30d', label: '30 Days' },
                { id: 'all', label: 'All Time' },
              ] as const
            ).map((opt) => {
              const active = effectiveRange === opt.id;
              const disabled = isVendorFiltered && opt.id !== 'all';
              return (
                <button
                  key={opt.id}
                  type="button"
                  disabled={disabled}
                  onClick={() => {
                    if (!disabled) setRange(opt.id);
                  }}
                  aria-pressed={active}
                  title={
                    disabled
                      ? '7d / 30d daily history is cluster-wide; switch to All Vendors to view daily windows'
                      : undefined
                  }
                  className={`rounded-md px-2.5 py-1 text-[11px] font-semibold transition-colors ${
                    disabled ? 'cursor-not-allowed opacity-45' : 'cursor-pointer'
                  }`}
                  style={
                    active
                      ? {
                          backgroundColor: 'var(--accent-soft)',
                          color: 'var(--accent)',
                          boxShadow: 'inset 0 0 0 1px var(--accent-border)',
                        }
                      : {
                          color: 'var(--text-secondary)',
                        }
                  }
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
          {fleetStats.cacheHitPct !== null && (
            <Pill tone="success">
              {fleetStats.cacheHitPct.toFixed(1)}% prefix cache hit
            </Pill>
          )}
          <Link
            to="/engines"
            className="inline-flex items-center gap-0.5 rounded-md px-2 py-0.5 text-[11px] font-medium transition-colors hover:bg-[var(--bg-hover)]"
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            Engines
            <ArrowUpRight className="h-3 w-3" />
          </Link>
        </div>
      </div>

      {/* Unified 6-Tab Fleet Metric Switcher */}
      <FleetMetricTabs active="tokens" />

      {/* Summary KPI Row (7 compact cards including Est. API Value) */}
      <section
        className="grid grid-cols-2 gap-2 md:grid-cols-4 xl:grid-cols-7"
        aria-label="Token Summary KPIs"
      >
        <TokenKpiCard
          label="Total Tokens"
          value={fmtCompactTokens(fleetStats.totalTokens)}
          exactTitle={fmtExactTooltip('total tokens (prompt + output)', fleetStats.totalTokens)}
          accentColor="var(--status-violet)"
          icon={<Flame className="h-3 w-3" />}
          sub={
            fleetStats.outputSharePct !== null
              ? `${fleetStats.outputSharePct.toFixed(1)}% output · ${(100 - fleetStats.outputSharePct).toFixed(1)}% prompt`
              : 'No tokens yet'
          }
        />
        <TokenKpiCard
          label="Est. API Value"
          value={fmtUsd(fleetCost.totalCostUsd)}
          unit={fleetCost.totalCostUsd > 0 ? 'open-wt' : undefined}
          exactTitle={`Matched open-weight hosted API estimate (${pricingBadge.label}):\nUncached Input: ${fmtUsd(fleetCost.inputCostUsd)}\nCached Input: ${fmtUsd(fleetCost.cachedInputCostUsd)}\nOutput: ${fmtUsd(fleetCost.outputCostUsd)}\nTotal: ${fmtUsd(fleetCost.totalCostUsd)}${archivedRowCount > 0 ? `\nIncludes ${archivedRowCount} archived rows (${fmtUsd(archivedCostUsd)})` : ''}\nSaved via prefix cache: ${fmtUsd(fleetCost.cacheSavingsUsd)}`}
          accentColor="var(--status-success)"
          icon={<DollarSign className="h-3 w-3" />}
          sub={
            archivedRowCount > 0
              ? `incl. ${archivedRowCount} archived (${fmtUsd(archivedCostUsd)})`
              : fleetCost.cacheSavingsUsd > 0
                ? `Saved ${fmtUsd(fleetCost.cacheSavingsUsd)} via cache`
                : `${fmtUsd(fleetCost.inputCostUsd)} in + ${fmtUsd(fleetCost.outputCostUsd)} out`
          }
          subColor={fleetCost.cacheSavingsUsd > 0 ? 'var(--status-success)' : undefined}
        />
        <TokenKpiCard
          label="Output Tokens"
          value={fmtCompactTokens(fleetStats.outputTokens)}
          exactTitle={fmtExactTooltip('output tokens', fleetStats.outputTokens)}
          accentColor="var(--accent)"
          icon={<Sparkles className="h-3 w-3" />}
          sub={
            fleetStats.totalTokens > 0
              ? `${((fleetStats.outputTokens / fleetStats.totalTokens) * 100).toFixed(1)}% of total volume`
              : 'Generated tokens'
          }
        />
        <TokenKpiCard
          label="Prompt Tokens"
          value={fmtCompactTokens(fleetStats.promptTokens)}
          exactTitle={fmtExactTooltip('prompt tokens', fleetStats.promptTokens)}
          accentColor="var(--status-info)"
          icon={<Layers className="h-3 w-3" />}
          sub={`${fmtCompactTokens(fleetStats.uncachedPromptTokens)} uncached input`}
        />
        <TokenKpiCard
          label="Cached Tokens"
          value={fmtCompactTokens(fleetStats.cachedTokens)}
          unit={
            fleetStats.cacheHitPct !== null
              ? `${fleetStats.cacheHitPct.toFixed(1)}% hit`
              : undefined
          }
          exactTitle={`${fmtNum(fleetStats.cachedTokens)} cached / ${fmtNum(fleetStats.promptTokens)} prompt tokens`}
          accentColor="var(--status-success)"
          icon={<Database className="h-3 w-3" />}
          sub={
            fleetStats.cacheHitPct !== null
              ? `KV prefix reuse · ${fmtCompactTokens(fleetStats.uncachedPromptTokens)} uncached`
              : 'No prompt tokens yet'
          }
        />
        <TokenKpiCard
          label={peakCardLabel}
          value={displayPeakDecode > 0 ? fmtTps(displayPeakDecode) : DASH}
          unit={displayPeakDecode > 0 ? 'tok/s' : undefined}
          exactTitle={peakCardTitle}
          accentColor="var(--status-warning)"
          icon={<Gauge className="h-3 w-3" />}
          sub={peakCardSub}
        />
        <TokenKpiCard
          label="Models Tracked"
          value={`${fleetStats.uniqueModels}`}
          unit={fleetStats.uniqueModels === 1 ? 'model' : 'models'}
          exactTitle={
            isWindowRange
              ? `${fleetStats.uniqueModels} unique models active over ${fleetStats.activeDays} days in ${rangeLabel}`
              : `${fleetStats.uniqueModels} unique models across ${rows.length} node-engine rows on ${fleetStats.uniqueNodes} nodes and ${fleetStats.uniqueBackends} engines`
          }
          accentColor="var(--mem-gpu)"
          icon={<Cpu className="h-3 w-3" />}
          sub={
            isWindowRange
              ? `${fleetStats.activeDays} active ${fleetStats.activeDays === 1 ? 'day' : 'days'} · ${fleetStats.uniqueBackends} engines`
              : `${rows.length} rows · ${fleetStats.uniqueNodes} nodes`
          }
        />
      </section>

      {/* Daily & Weekly Averages Strip */}
      <section
        className="grid grid-cols-2 gap-2 lg:grid-cols-4"
        aria-label="Daily and Weekly Averages"
      >
        <TokenKpiCard
          label="Avg Tokens / Day"
          value={fmtCompactTokens(periodAverages.avgTokensPerDay)}
          unit="/day"
          exactTitle={`Average tokens per day (${periodAverages.denomLabel}${periodAverages.activeDays > 0 ? `, ${periodAverages.activeDays} active days` : ''}${periodAverages.firstRecordedDate ? `, since ${periodAverages.firstRecordedDate} UTC` : ''}):\nTotal: ${fmtNum(Math.round(periodAverages.avgTokensPerDay))}/day\nOutput: ${fmtNum(Math.round(periodAverages.avgOutputPerDay))}/day\nPrompt: ${fmtNum(Math.round(periodAverages.avgPromptPerDay))}/day`}
          accentColor="var(--accent)"
          icon={<Calendar className="h-3 w-3" />}
          sub={`${fmtCompactTokens(periodAverages.avgOutputPerDay)} out · ${fmtCompactTokens(periodAverages.avgPromptPerDay)} in · ${periodAverages.denomLabel}`}
        />
        <TokenKpiCard
          label={periodAverages.isWeeklyPace ? 'Weekly Token Pace' : 'Avg Tokens / Week'}
          value={fmtCompactTokens(periodAverages.avgTokensPerWeek)}
          unit="/wk"
          exactTitle={`${periodAverages.isWeeklyPace ? `Annualized weekly pace (avg/day × 7 from ${periodAverages.denominatorDays}d tracked)` : `Weekly average (avg/day × 7 ${periodAverages.denomLabel})`}:\nTotal: ${fmtNum(Math.round(periodAverages.avgTokensPerWeek))}/wk\nOutput: ${fmtNum(Math.round(periodAverages.avgOutputPerWeek))}/wk\nPrompt: ${fmtNum(Math.round(periodAverages.avgPromptPerWeek))}/wk`}
          accentColor="var(--status-info)"
          icon={<TrendingUp className="h-3 w-3" />}
          sub={
            periodAverages.isWeeklyPace
              ? `weekly pace (${periodAverages.denominatorDays}d tracked) · ${fmtCompactTokens(periodAverages.avgOutputPerWeek)} out`
              : `${fmtCompactTokens(periodAverages.avgOutputPerWeek)} out · ${fmtCompactTokens(periodAverages.avgPromptPerWeek)} in`
          }
        />
        <TokenKpiCard
          label="Avg Est. Cost / Day"
          value={fmtUsd(periodAverages.avgCostPerDay)}
          unit="/day"
          exactTitle={`Average estimated hosted API value per day (${periodAverages.denomLabel}):\nEst. Cost: ${fmtUsd(periodAverages.avgCostPerDay)}/day\nAvg Cache Savings: ${fmtUsd(periodAverages.avgCacheSavingsPerDay)}/day`}
          accentColor="var(--status-success)"
          icon={<DollarSign className="h-3 w-3" />}
          sub={
            periodAverages.avgCacheSavingsPerDay > 0
              ? `Saved ${fmtUsd(periodAverages.avgCacheSavingsPerDay)}/day via cache · ${periodAverages.denomLabel}`
              : `Matched open-weight · ${periodAverages.denomLabel}`
          }
          subColor={periodAverages.avgCacheSavingsPerDay > 0 ? 'var(--status-success)' : undefined}
        />
        <TokenKpiCard
          label={periodAverages.isWeeklyPace ? 'Weekly Est. Cost Pace' : 'Avg Est. Cost / Week'}
          value={fmtUsd(periodAverages.avgCostPerWeek)}
          unit="/wk"
          exactTitle={`${periodAverages.isWeeklyPace ? `Weekly pace (avg/day × 7 from ${periodAverages.denominatorDays}d tracked)` : `Weekly average (avg/day × 7 ${periodAverages.denomLabel})`}:\nEst. Cost: ${fmtUsd(periodAverages.avgCostPerWeek)}/wk\nAvg Cache Savings: ${fmtUsd(periodAverages.avgCacheSavingsPerWeek)}/wk`}
          accentColor="var(--status-success)"
          icon={<DollarSign className="h-3 w-3" />}
          sub={
            periodAverages.avgCacheSavingsPerWeek > 0
              ? `${periodAverages.isWeeklyPace ? 'weekly pace' : 'weekly avg'} · saved ${fmtUsd(periodAverages.avgCacheSavingsPerWeek)}/wk`
              : periodAverages.isWeeklyPace
                ? `weekly pace (${periodAverages.denominatorDays}d tracked)`
                : `weekly avg (${periodAverages.denomLabel})`
          }
          subColor={periodAverages.avgCacheSavingsPerWeek > 0 ? 'var(--status-success)' : undefined}
        />
      </section>

      {/* Vendor-Scoped Notice or Daily History Coverage Note + Daily Bar Chart */}
      {isVendorFiltered ? (
        <div
          className="flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-1.5 text-[11px]"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-subtle)',
            color: 'var(--text-secondary)',
          }}
        >
          <div className="flex min-w-0 items-center gap-1.5">
            <Info className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--accent)' }} />
            <span>
              Showing All-Time totals, averages, and Frontier API equivalents strictly for{' '}
              <strong style={{ color: 'var(--text-primary)' }}>
                {getGpuVendorLabel(vendorFilter)}
              </strong>{' '}
              GPU nodes. Daily bar history (7d / 30d) is cluster-wide.
            </span>
          </div>
          <button
            type="button"
            onClick={() => setVendorFilter('all')}
            className="shrink-0 cursor-pointer rounded-md px-2 py-0.5 text-[10.5px] font-semibold transition-colors hover:opacity-90"
            style={{
              backgroundColor: 'var(--accent-soft)',
              color: 'var(--accent)',
              border: '1px solid var(--accent-border)',
            }}
          >
            All Vendors
          </button>
        </div>
      ) : (
        <>
          {(dailyCoverage.hasUndatedLegacyTotals || dailyCoverage.hasCoverageGap) && (
            <div
              className="flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-1.5 text-[11px]"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
            >
              <div className="flex min-w-0 items-center gap-1.5">
                <Info className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--status-info)' }} />
                <span>
                  {dailyCoverage.hasUndatedLegacyTotals ? (
                    dailyCoverage.measuredDailyTokens > 0 ? (
                      <>
                        Daily history covers{' '}
                        <strong className="mono-num" style={{ color: 'var(--text-primary)' }}>
                          {fmtCompactTokens(dailyCoverage.measuredDailyTokens)}
                        </strong>{' '}
                        tokens since{' '}
                        <span className="mono-num" style={{ color: 'var(--text-primary)' }}>
                          {dailyCoverage.measuredDailySince ?? 'upgrade'}
                        </span>{' '}
                        UTC; All-Time also includes{' '}
                        <strong className="mono-num" style={{ color: 'var(--text-primary)' }}>
                          {fmtCompactTokens(dailyCoverage.uncoveredTokens)}
                        </strong>{' '}
                        undated legacy tokens.
                      </>
                    ) : (
                      <>
                        Daily history starts recording new dated tokens from today; All-Time includes{' '}
                        <strong className="mono-num" style={{ color: 'var(--text-primary)' }}>
                          {fmtCompactTokens(dailyCoverage.lifetimeTokens)}
                        </strong>{' '}
                        undated legacy tokens.
                      </>
                    )
                  ) : (
                    <>
                      Daily history retains recent UTC days (
                      <strong className="mono-num" style={{ color: 'var(--text-primary)' }}>
                        {fmtCompactTokens(dailyCoverage.measuredDailyTokens)}
                      </strong>{' '}
                      tokens
                      {dailyCoverage.measuredDailySince ? ` since ${dailyCoverage.measuredDailySince}` : ''}
                      ); All-Time includes{' '}
                      <strong className="mono-num" style={{ color: 'var(--text-primary)' }}>
                        {fmtCompactTokens(dailyCoverage.uncoveredTokens)}
                      </strong>{' '}
                      earlier tokens.
                    </>
                  )}
                </span>
              </div>
              {isWindowRange && (
                <button
                  type="button"
                  onClick={() => setRange('all')}
                  className="shrink-0 cursor-pointer rounded-md px-2 py-0.5 text-[10.5px] font-semibold transition-colors hover:opacity-90"
                  style={{
                    backgroundColor: 'var(--accent-soft)',
                    color: 'var(--accent)',
                    border: '1px solid var(--accent-border)',
                  }}
                >
                  View All Time
                </button>
              )}
            </div>
          )}

          {/* Daily Token Volume Stacked Bar Chart */}
          <DailyVolumeChart
            buckets={chartBuckets}
            range={effectiveRange}
            rangeLabel={rangeLabel}
            pricingRates={pricingRates}
            hasUndatedLegacyTotals={dailyCoverage.hasUndatedLegacyTotals}
            lifetimeTokens={dailyCoverage.lifetimeTokens}
            dailyEnergyByDate={dailyEnergyByDate}
          />
        </>
      )}

      {/* Hosted API Cost Comparison Strip */}
      <section className="panel rounded-xl p-3" aria-label="Hosted API Cost Comparison">
        <PanelHeader
          title="Hosted API Cost Comparison"
          icon={<DollarSign className="h-3.5 w-3.5" />}
          compact
          right={
            <div className="flex flex-wrap items-center gap-2 text-[10.5px]">
              <PricingSourceBadge badge={pricingBadge} />
              <span className="mono-num" style={{ color: 'var(--text-muted)' }}>
                {activeMatchedRows} active matched
                {activeFallbackRows > 0 ? ` · ${activeFallbackRows} tier est.` : ''}
              </span>
              <button
                type="button"
                onClick={() => setRateCardOpen((v) => !v)}
                className="inline-flex cursor-pointer items-center gap-1 rounded-md px-1.5 py-0.5 text-[10px] font-medium transition-colors hover:bg-[var(--bg-hover)]"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--accent)',
                }}
              >
                <Info className="h-2.5 w-2.5" />
                {rateCardOpen ? 'Hide rate card' : 'Rate card'}
              </button>
            </div>
          }
        />

        <div className="grid grid-cols-1 gap-2.5 lg:grid-cols-12">
          {/* Matched Open-Weight Hosted APIs */}
          <div
            className="flex flex-col justify-between rounded-lg p-2.5 lg:col-span-5"
            style={{
              backgroundColor: 'var(--bg-inset)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <div
                  className="text-[10px] font-semibold uppercase tracking-wider"
                  style={{ color: 'var(--text-muted)' }}
                >
                  Matched Open-Weight APIs
                </div>
                <div className="mono-num mt-1 flex items-baseline gap-2">
                  <span
                    className="text-[22px] font-bold leading-none tracking-tight"
                    style={{ color: 'var(--text-primary)' }}
                  >
                    {fmtUsd(fleetCost.totalCostUsd)}
                  </span>
                  <span className="text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                    {archivedRowCount > 0
                      ? `incl. ${archivedRowCount} archived (${fmtUsd(archivedCostUsd)})`
                      : 'public serverless equiv.'}
                  </span>
                </div>
              </div>
              {fleetCost.cacheSavingsUsd > 0 && (
                <span
                  className="mono-num inline-flex items-center rounded-md px-2 py-0.5 text-[10px] font-semibold"
                  style={{
                    backgroundColor: 'var(--status-success-soft)',
                    color: 'var(--status-success)',
                  }}
                  title={`Without prefix caching, cached prompt tokens would have cost ${fmtUsd(fleetCost.cachedInputCostUsd + fleetCost.cacheSavingsUsd)} instead of ${fmtUsd(fleetCost.cachedInputCostUsd)}`}
                >
                  Saved {fmtUsd(fleetCost.cacheSavingsUsd)} via cache
                </span>
              )}
            </div>

            <div className="mt-2.5 grid grid-cols-3 gap-1.5">
              <div
                className="rounded-md px-2 py-1.5"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <div className="text-[9.5px] uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
                  Uncached In
                </div>
                <div className="mono-num mt-0.5 text-[12px] font-semibold" style={{ color: 'var(--status-info)' }}>
                  {fmtUsd(fleetCost.inputCostUsd)}
                </div>
                <div className="mono-num text-[9.5px]" style={{ color: 'var(--text-muted)' }}>
                  {fmtCompactTokens(fleetCost.uncachedPromptTokens)} tok
                </div>
              </div>
              <div
                className="rounded-md px-2 py-1.5"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <div className="text-[9.5px] uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
                  Cached In
                </div>
                <div className="mono-num mt-0.5 text-[12px] font-semibold" style={{ color: 'var(--status-success)' }}>
                  {fmtUsd(fleetCost.cachedInputCostUsd)}
                </div>
                <div className="mono-num text-[9.5px]" style={{ color: 'var(--text-muted)' }}>
                  {fmtCompactTokens(fleetCost.cachedTokens)} tok
                </div>
              </div>
              <div
                className="rounded-md px-2 py-1.5"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <div className="text-[9.5px] uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
                  Output
                </div>
                <div className="mono-num mt-0.5 text-[12px] font-semibold" style={{ color: 'var(--accent)' }}>
                  {fmtUsd(fleetCost.outputCostUsd)}
                </div>
                <div className="mono-num text-[9.5px]" style={{ color: 'var(--text-muted)' }}>
                  {fmtCompactTokens(fleetCost.outputTokens)} tok
                </div>
              </div>
            </div>
          </div>

          {/* Frontier API Benchmarks */}
          <div className="flex flex-col justify-between lg:col-span-7">
            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5">
              <span
                className="text-[10px] font-semibold uppercase tracking-wider"
                style={{ color: 'var(--text-muted)' }}
              >
                Same Tokens on Frontier Hosted APIs
              </span>
              <span className="mono-num text-[10px]" style={{ color: 'var(--text-muted)' }}>
                Includes prompt cache discount · {rangeLabel} total &amp;{' '}
                {periodAverages.isWeeklyPace ? 'weekly pace' : 'avg / wk'}
              </span>
            </div>

            <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
              {fleetCost.frontierComparisons.map((fc) => {
                const frontierDailyUsd =
                  periodAverages.denominatorDays > 0
                    ? fc.totalCostUsd / periodAverages.denominatorDays
                    : 0;
                const frontierWeeklyUsd = frontierDailyUsd * 7;
                const weeklyPrefix =
                  periodAverages.isWeeklyPace && fc.totalCostUsd > 0 ? '~' : '';
                const spanLabel = periodAverages.isWeeklyPace
                  ? `weekly pace, ${periodAverages.denominatorDays}d tracked`
                  : periodAverages.denomLabel;
                return (
                  <div
                    key={fc.benchmark.id}
                    className="flex flex-col justify-between rounded-lg p-2.5"
                    style={{
                      backgroundColor: 'var(--bg-inset)',
                      border: '1px solid var(--border-subtle)',
                    }}
                    title={`${fc.benchmark.provider} ${fc.benchmark.label}\n${fc.benchmark.sourceNote}\nInput: ${fmtUsd(fc.inputCostUsd)} · Cached: ${fmtUsd(fc.cachedInputCostUsd)} · Output: ${fmtUsd(fc.outputCostUsd)}\nCache savings: ${fmtUsd(fc.cacheSavingsUsd)}\nAvg: ${fmtUsd(frontierDailyUsd)}/day · ${weeklyPrefix}${fmtUsd(frontierWeeklyUsd)}/wk (${spanLabel})`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span
                        className="truncate text-[10px] font-semibold uppercase tracking-wider"
                        style={{ color: 'var(--text-secondary)' }}
                      >
                        {fc.benchmark.provider}
                      </span>
                      {fc.multiplierVsMatched !== null && fc.multiplierVsMatched >= 1.1 && (
                        <span
                          className="mono-num shrink-0 rounded px-1.5 py-px text-[9.5px] font-semibold"
                          style={{
                            backgroundColor: 'var(--accent-soft)',
                            color: 'var(--accent)',
                          }}
                        >
                          {fc.multiplierVsMatched >= 10
                            ? `${Math.round(fc.multiplierVsMatched)}×`
                            : `${fc.multiplierVsMatched.toFixed(1)}×`}
                        </span>
                      )}
                    </div>

                    <div className="mt-1 text-[11px] font-medium" style={{ color: 'var(--text-primary)' }}>
                      {fc.benchmark.label}
                    </div>

                    <div
                      className="mono-num mt-1 text-[18px] font-bold leading-tight tracking-tight"
                      style={{ color: 'var(--text-primary)' }}
                    >
                      {fmtUsd(fc.totalCostUsd)}
                    </div>

                    <div
                      className="mono-num mt-0.5 flex min-w-0 items-baseline gap-1 whitespace-nowrap leading-tight"
                      style={{
                        color: fc.totalCostUsd > 0 ? 'var(--text-secondary)' : 'var(--text-muted)',
                      }}
                    >
                      <span className="shrink-0 text-[11.5px] font-semibold">
                        {weeklyPrefix}
                        {fmtUsd(frontierWeeklyUsd)}
                      </span>
                      <span
                        className="shrink-0 text-[10px] font-medium"
                        style={{ color: 'var(--text-muted)' }}
                      >
                        / wk
                      </span>
                      {fc.totalCostUsd > 0 && (
                        <span
                          className="hidden truncate text-[9.5px] font-normal xl:inline"
                          style={{ color: 'var(--text-muted)' }}
                        >
                          · {fmtUsd(frontierDailyUsd)}/day
                        </span>
                      )}
                    </div>

                    <div
                      className="mono-num mt-1 truncate text-[9.5px]"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      {fmtRatePer1M(fc.benchmark.inputPer1M)} / {fmtRatePer1M(fc.benchmark.cachedInputPer1M)} / {fmtRatePer1M(fc.benchmark.outputPer1M)} per 1M
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* Subtle Local Electricity Cost Projection Footer */}
        <div
          className="mt-2.5 space-y-1.5 border-t pt-2 text-[10.5px]"
          style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div
              className="flex flex-wrap items-center gap-1.5"
              title={`24h/30d local electricity projection extrapolated from live power draw (${powerCoverage?.coverageSummary ?? 'Unknown'}). Uses live AC wall meters where available and on-board sensors for unmetered nodes; excludes hardware amortization.`}
            >
              <Zap className="h-3 w-3 shrink-0" style={{ color: 'var(--status-warning)' }} />
              <span>Projected local electricity:</span>
              {dailyPowerCostUsd !== null && dailyPowerKwh !== null && monthlyPowerCostUsd !== null ? (
                <span className="mono-num" style={{ color: 'var(--text-secondary)' }}>
                  <strong style={{ color: 'var(--text-primary)' }}>
                    {fmtUsd(dailyPowerCostUsd)}/day
                  </strong>{' '}
                  projected (~{fmtUsd(monthlyPowerCostUsd)}/mo · {dailyPowerKwh.toFixed(1)} kWh/day at live{' '}
                  {fmtWatts(livePowerW, 0)})
                </span>
              ) : (
                <span className="mono-num" style={{ color: 'var(--text-muted)' }}>
                  {DASH} (live power unavailable)
                </span>
              )}
              {powerCoverage && (
                <span
                  className="mono-num inline-flex items-center rounded px-1.5 py-[1px] text-[10px] font-medium"
                  style={{
                    backgroundColor:
                      powerCoverage.coverage === 'wall'
                        ? 'var(--status-success-soft)'
                        : powerCoverage.coverage === 'mixed'
                          ? 'var(--accent-soft)'
                          : 'var(--bg-inset)',
                    color:
                      powerCoverage.coverage === 'wall'
                        ? 'var(--status-success)'
                        : powerCoverage.coverage === 'mixed'
                          ? 'var(--accent)'
                          : 'var(--text-secondary)',
                    border: '1px solid var(--border-subtle)',
                  }}
                >
                  {powerCoverage.coverageSummary}
                </span>
              )}
            </div>

            <label className="mono-num inline-flex items-center gap-1.5 text-[10.5px]">
              <span>Power rate:</span>
              <span
                className="inline-flex items-center rounded-md px-1.5 py-0.5"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <span className="mr-0.5" style={{ color: 'var(--text-muted)' }}>$</span>
                <input
                  type="number"
                  min="0"
                  max="10"
                  step="0.01"
                  value={kwhRateInput}
                  onChange={(e) => handleKwhRateChange(e.target.value)}
                  aria-label="Electricity rate in USD per kWh"
                  className="mono-num w-11 bg-transparent text-right text-[10.5px] font-medium outline-none"
                  style={{ color: 'var(--text-primary)' }}
                />
                <span className="ml-1" style={{ color: 'var(--text-muted)' }}>/kWh</span>
              </span>
            </label>
          </div>

          {powerCoverage &&
            powerCoverage.bannerKind !== 'none' &&
            powerCoverage.statusGroups.length > 0 && (
              <div
                role={powerCoverage.bannerKind === 'outage' ? 'alert' : 'status'}
                className={`flex flex-wrap items-start justify-between gap-2 ${
                  powerCoverage.bannerKind === 'transient-loss'
                    ? 'text-[10px]'
                    : 'rounded-lg px-2 py-1 text-[10.5px]'
                }`}
                style={
                  powerCoverage.bannerKind === 'outage'
                    ? {
                        backgroundColor: 'var(--status-warning-soft)',
                        border:
                          '1px solid color-mix(in srgb, var(--status-warning) 35%, transparent)',
                        color: 'var(--text-secondary)',
                      }
                    : powerCoverage.bannerKind === 'recovering'
                      ? {
                          backgroundColor: 'var(--accent-soft)',
                          border: '1px solid var(--accent-border)',
                          color: 'var(--text-secondary)',
                        }
                      : { color: 'var(--text-muted)' }
                }
              >
                <div className="min-w-0 flex-1 space-y-0.5">
                  {powerCoverage.statusGroups.map((grp) => (
                    <div key={grp.kind} className="flex min-w-0 items-start gap-1.5">
                      {grp.kind === 'outage' ? (
                        <AlertTriangle
                          className="mt-0.5 h-3 w-3 shrink-0"
                          style={{ color: 'var(--status-warning)' }}
                        />
                      ) : (
                        <Info
                          className="mt-0.5 h-3 w-3 shrink-0"
                          style={{
                            color:
                              grp.kind === 'recovering'
                                ? 'var(--accent)'
                                : 'var(--text-muted)',
                          }}
                        />
                      )}
                      <span className="min-w-0">
                        <span
                          className={
                            grp.kind === 'transient-loss' ? 'font-medium' : 'font-semibold'
                          }
                          style={{
                            color:
                              grp.kind === 'outage'
                                ? 'var(--status-warning)'
                                : grp.kind === 'recovering'
                                  ? 'var(--accent)'
                                  : 'var(--text-secondary)',
                          }}
                        >
                          {grp.message}
                        </span>
                        <span> — {grp.detail}</span>
                      </span>
                    </div>
                  ))}
                  {powerCoverage.calibratedFallback &&
                    powerCoverage.calibratedFallback.calibratedMeters.length > 0 && (
                      <div
                        className="flex min-w-0 flex-wrap items-center gap-1.5 pt-0.5 text-[10px]"
                        style={{ color: 'var(--text-secondary)' }}
                      >
                        <Sparkles
                          className="h-3 w-3 shrink-0"
                          style={{ color: 'var(--accent)' }}
                        />
                        <span
                          className="font-semibold"
                          style={{ color: 'var(--text-primary)' }}
                        >
                          Calibrated wall estimate:
                        </span>
                        <span className="mono-num">
                          {powerCoverage.calibratedFallback.summaryText}
                        </span>
                        {powerCoverage.calibratedFallback.calibratedMeters.map((cm) => {
                          const stats = formatCalibrationFitStats({
                            rSquared: cm.rSquared,
                            rmseW: cm.rmseW,
                            sampleCount: cm.sampleCount,
                          });
                          return (
                            <span
                              key={cm.id}
                              className="mono-num inline-flex items-center gap-1"
                              style={{ color: 'var(--text-muted)' }}
                            >
                              {powerCoverage.calibratedFallback!.calibratedMeters.length > 1
                                ? `${cm.name}: ~${Math.round(cm.estimatedWallWatts!)} W`
                                : null}
                              {stats ? `(${stats})` : null}
                              {cm.isExtrapolated && (
                                <Pill tone="warning">Extrapolated</Pill>
                              )}
                            </span>
                          );
                        })}
                      </div>
                    )}
                </div>
                {powerCoverage.bannerKind !== 'transient-loss' && (
                  <div className="flex shrink-0 items-center gap-2">
                    <Link
                      to="/efficiency"
                      className="font-medium hover:underline"
                      style={{
                        color:
                          powerCoverage.bannerKind === 'outage'
                            ? 'var(--status-warning)'
                            : 'var(--accent)',
                      }}
                    >
                      Efficiency
                    </Link>
                    {powerCoverage.bannerKind === 'outage' && (
                      <Link
                        to="/activity"
                        className="font-medium hover:underline"
                        style={{ color: 'var(--status-warning)' }}
                      >
                        Activity
                      </Link>
                    )}
                  </div>
                )}
              </div>
            )}
        </div>
      </section>

      {/* Visual Breakdown Band: Top Models by Cost | Top Models by Volume | By Node & By Engine */}
      <section className="grid grid-cols-1 gap-2.5 lg:grid-cols-12" aria-label="Token Visual Breakdowns">
        {/* Card 1: Top Models by Cost */}
        <div className="panel flex min-w-0 flex-col rounded-xl p-3 lg:col-span-6 2xl:col-span-4">
          <PanelHeader
            title="Top Models by Cost"
            icon={<DollarSign className="h-3.5 w-3.5" />}
            compact
            right={
              <div className="flex flex-wrap items-center gap-2 text-[10px]" style={{ color: 'var(--text-muted)' }}>
                <span className="inline-flex items-center gap-1">
                  <span className="h-2 w-2 rounded-xs" style={{ backgroundColor: 'var(--accent)' }} />
                  Output $
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-2 w-2 rounded-xs" style={{ backgroundColor: 'var(--status-info)' }} />
                  Uncached $
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-2 w-2 rounded-xs" style={{ backgroundColor: 'var(--status-success)' }} />
                  Cached $
                </span>
              </div>
            }
          />

          {topModelsByCost.length === 0 ? (
            <div className="flex flex-1 items-center justify-center py-8 text-xs" style={{ color: 'var(--text-muted)' }}>
              No estimated model costs yet
            </div>
          ) : (
            <div className="space-y-1.5">
              {topModelsByCost.map((item) => {
                const sharePct =
                  fleetCost.totalCostUsd > 0
                    ? (item.totalCostUsd / fleetCost.totalCostUsd) * 100
                    : 0;
                const isClickable = item.id !== '__other__';
                const isSelected =
                  isClickable && search.trim().toLowerCase() === item.fullLabel.toLowerCase();
                const tooltip = fmtCostBreakdownTooltip(item, sharePct, isSelected);
                const costLabel =
                  item.profile?.matchType === 'tier' && item.totalCostUsd > 0
                    ? `~${fmtUsd(item.totalCostUsd)}`
                    : fmtUsd(item.totalCostUsd);

                const innerContent = (
                  <>
                    <div className="mb-1 flex items-center justify-between gap-2 text-[11px]">
                      <div className="flex min-w-0 items-center gap-1.5">
                        <span
                          className="truncate font-medium"
                          style={{ color: isSelected ? 'var(--accent)' : 'var(--text-primary)' }}
                        >
                          {item.label}
                        </span>
                        {item.rowCount > 1 && isClickable && (
                          <span
                            className="mono-num shrink-0 rounded px-1 py-px text-[9px]"
                            style={{
                              backgroundColor: 'var(--bg-elevated)',
                              color: 'var(--text-muted)',
                            }}
                          >
                            ×{item.rowCount}
                          </span>
                        )}
                        {item.profile && isClickable && (
                          <span
                            className="hidden shrink-0 rounded px-1.5 py-px text-[9px] font-medium sm:inline-flex"
                            style={
                              item.profile.matchType === 'tier'
                                ? {
                                    backgroundColor: 'var(--status-warning-soft)',
                                    color: 'var(--status-warning)',
                                  }
                                : {
                                    backgroundColor: 'var(--bg-elevated)',
                                    color: 'var(--text-muted)',
                                  }
                            }
                          >
                            {fmtShortProvider(item.profile)}
                          </span>
                        )}
                      </div>
                      <div className="mono-num flex shrink-0 items-baseline gap-1.5 whitespace-nowrap text-[10.5px]">
                        <span className="font-bold" style={{ color: 'var(--text-primary)' }}>
                          {costLabel}
                        </span>
                        <span className="w-10 text-right text-[10px]" style={{ color: 'var(--text-muted)' }}>
                          {sharePct.toFixed(1)}%
                        </span>
                      </div>
                    </div>
                    <StackedTokenBar
                      output={item.outputCostUsd}
                      uncachedPrompt={item.inputCostUsd}
                      cached={item.cachedInputCostUsd}
                      total={item.totalCostUsd}
                      scaleMax={maxModelCostUsd}
                      title={tooltip}
                    />
                  </>
                );

                if (isClickable) {
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() =>
                        setSearch((cur) =>
                          cur.trim().toLowerCase() === item.fullLabel.toLowerCase()
                            ? ''
                            : item.fullLabel,
                        )
                      }
                      aria-pressed={isSelected}
                      className="block w-full cursor-pointer rounded-md px-1.5 py-1 text-left transition-colors hover:bg-[var(--bg-hover)]"
                      style={
                        isSelected
                          ? {
                              backgroundColor: 'var(--accent-soft)',
                              outline: '1px solid var(--accent-border)',
                            }
                          : undefined
                      }
                      title={tooltip}
                    >
                      {innerContent}
                    </button>
                  );
                }

                return (
                  <div
                    key={item.id}
                    className="rounded-md px-1.5 py-1"
                    title={tooltip}
                  >
                    {innerContent}
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Card 2: Top Models by Volume */}
        <div className="panel flex min-w-0 flex-col rounded-xl p-3 lg:col-span-6 2xl:col-span-4">
          <PanelHeader
            title="Top Models by Volume"
            icon={<Flame className="h-3.5 w-3.5" />}
            compact
            right={
              <div className="flex flex-wrap items-center gap-2 text-[10px]" style={{ color: 'var(--text-muted)' }}>
                <span className="inline-flex items-center gap-1">
                  <span className="h-2 w-2 rounded-xs" style={{ backgroundColor: 'var(--accent)' }} />
                  Output
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-2 w-2 rounded-xs" style={{ backgroundColor: 'var(--status-info)' }} />
                  Uncached
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-2 w-2 rounded-xs" style={{ backgroundColor: 'var(--status-success)' }} />
                  Cached
                </span>
              </div>
            }
          />

          {topModels.length === 0 ? (
            <div className="flex flex-1 items-center justify-center py-8 text-xs" style={{ color: 'var(--text-muted)' }}>
              No token usage recorded yet
            </div>
          ) : (
            <div className="space-y-1.5">
              {topModels.map((item) => {
                const sharePct =
                  fleetStats.totalTokens > 0
                    ? (item.totalTokens / fleetStats.totalTokens) * 100
                    : 0;
                const isClickable = item.id !== '__other__';
                const isSelected = isClickable && search.trim().toLowerCase() === item.fullLabel.toLowerCase();
                const tooltip = fmtStackedTooltip(
                  item.fullLabel,
                  item.outputTokens,
                  item.uncachedPromptTokens,
                  item.cachedTokens,
                  item.totalTokens,
                  sharePct,
                );

                return (
                  <div
                    key={item.id}
                    onClick={
                      isClickable
                        ? () =>
                            setSearch((cur) =>
                              cur.trim().toLowerCase() === item.fullLabel.toLowerCase()
                                ? ''
                                : item.fullLabel,
                            )
                        : undefined
                    }
                    className={`rounded-md px-1.5 py-1 transition-colors ${
                      isClickable ? 'cursor-pointer hover:bg-[var(--bg-hover)]' : ''
                    }`}
                    style={
                      isSelected
                        ? {
                            backgroundColor: 'var(--accent-soft)',
                            outline: '1px solid var(--accent-border)',
                          }
                        : undefined
                    }
                    title={tooltip}
                  >
                    <div className="mb-1 flex items-baseline justify-between gap-2 text-[11px]">
                      <div className="flex min-w-0 items-center gap-1.5">
                        <span
                          className="truncate font-medium"
                          style={{ color: isSelected ? 'var(--accent)' : 'var(--text-primary)' }}
                        >
                          {item.label}
                        </span>
                        {item.rowCount > 1 && item.id !== '__other__' && (
                          <span
                            className="mono-num shrink-0 rounded px-1 py-px text-[9px]"
                            style={{
                              backgroundColor: 'var(--bg-elevated)',
                              color: 'var(--text-muted)',
                            }}
                          >
                            ×{item.rowCount}
                          </span>
                        )}
                      </div>
                      <div className="mono-num flex shrink-0 items-baseline gap-1.5 whitespace-nowrap text-[10.5px]">
                        <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>
                          {fmtCompactTokens(item.totalTokens)}
                        </span>
                        <span className="w-10 text-right text-[10px]" style={{ color: 'var(--text-muted)' }}>
                          {sharePct.toFixed(1)}%
                        </span>
                      </div>
                    </div>
                    <StackedTokenBar
                      output={item.outputTokens}
                      uncachedPrompt={item.uncachedPromptTokens}
                      cached={item.effectiveCachedTokens}
                      total={item.totalTokens}
                      scaleMax={maxModelTokens}
                      title={tooltip}
                    />
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Card 3: By Node & By Engine Breakdown */}
        <div className="panel flex min-w-0 flex-col rounded-xl p-3 lg:col-span-12 2xl:col-span-4">
          <PanelHeader
            title={isWindowRange ? `By Engine (${rangeLabel})` : 'By Node & By Engine'}
            icon={<Server className="h-3.5 w-3.5" />}
            compact
            right={
              <span className="mono-num text-[10px]" style={{ color: 'var(--text-muted)' }}>
                {isWindowRange ? 'Click engine to filter' : 'Click node to inspect · engine to filter'}
              </span>
            }
          />

          {rows.length === 0 ? (
            <div className="flex flex-1 items-center justify-center py-8 text-xs" style={{ color: 'var(--text-muted)' }}>
              No node or engine breakdown available yet
            </div>
          ) : (
            <div className="grid flex-1 grid-cols-1 gap-3 sm:grid-cols-2">
              {/* Sub-column A: By Node */}
              <div className="min-w-0 space-y-2">
                <div
                  className="flex items-center justify-between border-b pb-1 text-[10px] font-semibold uppercase tracking-wider"
                  style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}
                >
                  <span>By Node</span>
                  <span className="mono-num">{isWindowRange ? DASH : activeNodes.length}</span>
                </div>

                {isWindowRange ? (
                  <div
                    className="flex flex-col items-start gap-2 rounded-lg px-2.5 py-2.5 text-[11px]"
                    style={{
                      backgroundColor: 'var(--bg-inset)',
                      border: '1px solid var(--border-subtle)',
                      color: 'var(--text-muted)',
                    }}
                  >
                    <span>
                      Daily buckets aggregate per model and engine. Switch to All Time for per-node totals.
                    </span>
                    <button
                      type="button"
                      onClick={() => setRange('all')}
                      className="inline-flex cursor-pointer items-center gap-1 rounded-md px-2 py-1 text-[10.5px] font-semibold transition-colors hover:opacity-90"
                      style={{
                        backgroundColor: 'var(--accent-soft)',
                        color: 'var(--accent)',
                        border: '1px solid var(--accent-border)',
                      }}
                    >
                      View All Time
                    </button>
                  </div>
                ) : (
                  <div className="space-y-1.5">
                    {activeNodes.map((item) => {
                      const sharePct =
                        fleetStats.totalTokens > 0
                          ? (item.totalTokens / fleetStats.totalTokens) * 100
                          : 0;
                      const tooltip = fmtStackedTooltip(
                        `${item.fullLabel} (${item.rowCount} rows)`,
                        item.outputTokens,
                        item.uncachedPromptTokens,
                        item.cachedTokens,
                        item.totalTokens,
                        sharePct,
                      );
                      return (
                        <div key={item.id} className="rounded-md px-1.5 py-1 hover:bg-[var(--bg-hover)]" title={tooltip}>
                          <div className="mb-1 flex items-center justify-between gap-2 text-[11px]">
                            <Link
                              to={`/node/${encodeURIComponent(item.nodeId!)}`}
                              className="inline-flex min-w-0 items-center gap-0.5 truncate font-medium hover:underline"
                              style={{ color: 'var(--text-primary)' }}
                            >
                              <span className="truncate">{item.label}</span>
                              <ArrowUpRight className="h-2.5 w-2.5 shrink-0 opacity-60" />
                            </Link>
                            <div className="mono-num flex shrink-0 items-baseline gap-1.5 whitespace-nowrap text-[10px]">
                              <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>
                                {fmtCompactTokens(item.totalTokens)}
                              </span>
                              <span className="w-9 text-right" style={{ color: 'var(--text-muted)' }}>
                                {sharePct.toFixed(0)}%
                              </span>
                            </div>
                          </div>
                          <StackedTokenBar
                            output={item.outputTokens}
                            uncachedPrompt={item.uncachedPromptTokens}
                            cached={item.effectiveCachedTokens}
                            total={item.totalTokens}
                            scaleMax={maxNodeTokens}
                            title={tooltip}
                            height="h-1.5"
                          />
                        </div>
                      );
                    })}
                    {idleNodeCount > 0 && (
                      <div className="px-1.5 pt-0.5 text-[10px]" style={{ color: 'var(--text-muted)' }}>
                        +{idleNodeCount} {idleNodeCount === 1 ? 'node' : 'nodes'} with 0 tokens
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Sub-column B: By Engine */}
              <div className="min-w-0 space-y-2">
                <div
                  className="flex items-center justify-between border-b pb-1 text-[10px] font-semibold uppercase tracking-wider"
                  style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}
                >
                  <span>By Engine</span>
                  <span className="mono-num">{activeBackends.length}</span>
                </div>

                <div className="space-y-1.5">
                  {activeBackends.map((item) => {
                    const sharePct =
                      fleetStats.totalTokens > 0
                        ? (item.totalTokens / fleetStats.totalTokens) * 100
                        : 0;
                    const active = backendFilter === item.backend;
                    const tooltip = fmtStackedTooltip(
                      `${item.label} (${item.rowCount} rows)`,
                      item.outputTokens,
                      item.uncachedPromptTokens,
                      item.cachedTokens,
                      item.totalTokens,
                      sharePct,
                    );
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() =>
                          setBackendFilter((cur) => (cur === item.backend ? 'all' : item.backend!))
                        }
                        className="block w-full cursor-pointer rounded-md px-1.5 py-1 text-left transition-colors hover:bg-[var(--bg-hover)]"
                        style={
                          active
                            ? {
                                backgroundColor: 'var(--accent-soft)',
                                outline: '1px solid var(--accent-border)',
                              }
                            : undefined
                        }
                        title={tooltip}
                      >
                        <div className="mb-1 flex items-center justify-between gap-2 text-[11px]">
                          <EngineBadge backend={item.backend!} compact />
                          <div className="mono-num flex shrink-0 items-baseline gap-1.5 whitespace-nowrap text-[10px]">
                            <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>
                              {fmtCompactTokens(item.totalTokens)}
                            </span>
                            <span className="w-9 text-right" style={{ color: 'var(--text-muted)' }}>
                              {sharePct.toFixed(0)}%
                            </span>
                          </div>
                        </div>
                        <StackedTokenBar
                          output={item.outputTokens}
                          uncachedPrompt={item.uncachedPromptTokens}
                          cached={item.effectiveCachedTokens}
                          total={item.totalTokens}
                          scaleMax={maxBackendTokens}
                          title={tooltip}
                          height="h-1.5"
                        />
                      </button>
                    );
                  })}
                  {idleBackendCount > 0 && (
                    <div className="px-1.5 pt-0.5 text-[10px]" style={{ color: 'var(--text-muted)' }}>
                      +{idleBackendCount} idle {idleBackendCount === 1 ? 'engine' : 'engines'} (0 tokens)
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Full Interactive Token Table */}
      <section className="panel rounded-xl p-3" aria-label="Full Token Totals Table">
        <PanelHeader
          title={isWindowRange ? `Per-Model Token Breakdown (${rangeLabel})` : 'All Tracked Token Usage'}
          icon={<Layers className="h-3.5 w-3.5" />}
          compact
          right={
            <div className="flex items-center gap-2">
              <span className="mono-num text-[11px]" style={{ color: 'var(--text-muted)' }}>
                {hasFilters
                  ? `${filteredRows.length} of ${rows.length} ${isWindowRange ? 'models' : 'rows'}`
                  : `${rows.length} ${rows.length === 1 ? (isWindowRange ? 'model' : 'row') : (isWindowRange ? 'models' : 'rows')}`}
              </span>
              {hasFilters && (
                <button
                  type="button"
                  onClick={resetFilters}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-md px-2 py-0.5 text-[10.5px] font-medium transition-colors hover:bg-[var(--bg-hover)]"
                  style={{
                    backgroundColor: 'var(--bg-elevated)',
                    border: '1px solid var(--border-subtle)',
                    color: 'var(--accent)',
                  }}
                >
                  <RotateCcw className="h-3 w-3" />
                  Reset
                </button>
              )}
            </div>
          }
        />

        {/* Filter Bar */}
        <div className="mb-3 flex flex-wrap items-center gap-2">
          {/* Model Search Input */}
          <div
            className="flex min-w-[200px] flex-1 items-center gap-2 rounded-lg px-2.5 py-1.5 sm:max-w-xs"
            style={{
              backgroundColor: 'var(--bg-inset)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <Search className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--text-muted)' }} />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder={isWindowRange ? 'Search model or engine…' : 'Search model, node, or engine…'}
              aria-label="Search models"
              className="w-full bg-transparent text-xs outline-none placeholder:text-[var(--text-muted)]"
              style={{ color: 'var(--text-primary)' }}
            />
            {search && (
              <button
                type="button"
                onClick={() => setSearch('')}
                aria-label="Clear search"
                className="flex h-4 w-4 shrink-0 items-center justify-center rounded hover:bg-[var(--bg-hover)]"
                style={{ color: 'var(--text-muted)' }}
              >
                <X className="h-3 w-3" />
              </button>
            )}
          </div>

          {/* Node Filter Select (All Time only) */}
          {!isWindowRange && (
            <select
              value={effectiveNodeFilter}
              onChange={(e) => setNodeFilter(e.target.value)}
              aria-label="Filter by node"
              className="rounded-lg px-2.5 py-1.5 text-xs outline-none"
              style={{
                backgroundColor: 'var(--bg-inset)',
                border: `1px solid ${effectiveNodeFilter !== 'all' ? 'var(--accent-border)' : 'var(--border-subtle)'}`,
                color: effectiveNodeFilter !== 'all' ? 'var(--accent)' : 'var(--text-primary)',
              }}
            >
              <option value="all">All Nodes ({nodeOptions.length})</option>
              {nodeOptions.map((n) => (
                <option key={n.id} value={n.id}>
                  {n.label} ({n.count})
                </option>
              ))}
            </select>
          )}

          {/* Backend Filter Select */}
          <select
            value={effectiveBackendFilter}
            onChange={(e) => setBackendFilter(e.target.value as 'all' | EngineBackend)}
            aria-label="Filter by backend"
            className="rounded-lg px-2.5 py-1.5 text-xs outline-none"
            style={{
              backgroundColor: 'var(--bg-inset)',
              border: `1px solid ${effectiveBackendFilter !== 'all' ? 'var(--accent-border)' : 'var(--border-subtle)'}`,
              color: effectiveBackendFilter !== 'all' ? 'var(--accent)' : 'var(--text-primary)',
            }}
          >
            <option value="all">All Engines ({backendOptions.length})</option>
            {backendOptions.map((b) => (
              <option key={b.id} value={b.id}>
                {b.label} ({b.count})
              </option>
            ))}
          </select>

          {/* Quick Backend Filter Pills */}
          {backendOptions.length > 1 && (
            <div className="flex flex-wrap items-center gap-1">
              <FilterPill
                active={backendFilter === 'all'}
                onClick={() => setBackendFilter('all')}
                label="All"
              />
              {backendOptions.map((b) => (
                <FilterPill
                  key={b.id}
                  active={backendFilter === b.id}
                  onClick={() => setBackendFilter((cur) => (cur === b.id ? 'all' : b.id))}
                  label={b.label}
                />
              ))}
            </div>
          )}
        </div>

        {/* Data Table */}
        {rows.length === 0 && !includeOverflowInTable ? (
          <div className="flex flex-col items-center justify-center gap-2 py-10 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
            {snapshot.nodes.length === 0 ? (
              <>
                <div>No cluster nodes configured yet. Add a node to start tracking token usage and API cost equivalents.</div>
                <button
                  type="button"
                  onClick={requestOpenAddNodeModal}
                  className="mt-1 inline-flex cursor-pointer items-center gap-1 rounded-lg px-3 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90"
                  style={{
                    backgroundColor: 'var(--accent)',
                    color: 'var(--text-inverse)',
                  }}
                >
                  <Plus className="h-3.5 w-3.5" />
                  Add Node
                </button>
              </>
            ) : isWindowRange && dailyCoverage.lifetimeTokens > 0 ? (
              <>
                <div>
                  No dated token activity recorded in {rangeLabel.toLowerCase()} yet.
                  {dailyCoverage.hasUndatedLegacyTotals
                    ? ` All-Time includes ${fmtCompactTokens(dailyCoverage.lifetimeTokens)} undated legacy tokens.`
                    : ''}
                </div>
                <button
                  type="button"
                  onClick={() => setRange('all')}
                  className="mt-1 inline-flex cursor-pointer items-center gap-1 rounded-lg px-3 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90"
                  style={{
                    backgroundColor: 'var(--accent-soft)',
                    color: 'var(--accent)',
                    border: '1px solid var(--accent-border)',
                  }}
                >
                  View All Time ({fmtCompactTokens(dailyCoverage.lifetimeTokens)} tokens)
                </button>
              </>
            ) : (
              <div>No token counters recorded yet. Activity will populate automatically as engines serve requests.</div>
            )}
          </div>
        ) : filteredRows.length === 0 && !includeOverflowInTable ? (
          <div className="py-10 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
            No tracked token rows match the current filters.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr
                  className="border-b text-[10px] uppercase tracking-wider"
                  style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}
                >
                  <SortableTh
                    label="Model"
                    col="model"
                    sortKey={sortKey}
                    sortDir={sortDir}
                    onSort={handleSort}
                    className="min-w-[170px] pb-2 pr-2"
                  />
                  <SortableTh
                    label="Backend"
                    col="backend"
                    sortKey={sortKey}
                    sortDir={sortDir}
                    onSort={handleSort}
                    className="whitespace-nowrap px-1.5 pb-2"
                  />
                  <SortableTh
                    label={isWindowRange ? 'Days' : 'Node'}
                    col="nodeName"
                    sortKey={sortKey}
                    sortDir={sortDir}
                    onSort={handleSort}
                    align={isWindowRange ? 'right' : 'left'}
                    className="whitespace-nowrap px-1.5 pb-2"
                  />
                  <SortableTh
                    label="Prompt"
                    col="promptTokens"
                    sortKey={sortKey}
                    sortDir={sortDir}
                    onSort={handleSort}
                    align="right"
                    className="whitespace-nowrap px-1.5 pb-2"
                  />
                  <SortableTh
                    label="Cached"
                    col="cachedTokens"
                    sortKey={sortKey}
                    sortDir={sortDir}
                    onSort={handleSort}
                    align="right"
                    className="whitespace-nowrap px-1.5 pb-2"
                  />
                  <SortableTh
                    label="Cache %"
                    col="cacheHitPct"
                    sortKey={sortKey}
                    sortDir={sortDir}
                    onSort={handleSort}
                    align="right"
                    className="whitespace-nowrap px-1.5 pb-2"
                  />
                  <SortableTh
                    label="Output"
                    col="outputTokens"
                    sortKey={sortKey}
                    sortDir={sortDir}
                    onSort={handleSort}
                    align="right"
                    className="whitespace-nowrap px-1.5 pb-2"
                  />
                  <SortableTh
                    label="Total"
                    col="totalTokens"
                    sortKey={sortKey}
                    sortDir={sortDir}
                    onSort={handleSort}
                    align="right"
                    className="whitespace-nowrap px-1.5 pb-2"
                  />
                  <SortableTh
                    label="Est. Cost"
                    col="estimatedCostUsd"
                    sortKey={sortKey}
                    sortDir={sortDir}
                    onSort={handleSort}
                    align="right"
                    className="whitespace-nowrap px-1.5 pb-2"
                  />
                  {!isWindowRange && (
                    <>
                      <SortableTh
                        label="Peak Dec"
                        col="peakDecodeTps"
                        sortKey={sortKey}
                        sortDir={sortDir}
                        onSort={handleSort}
                        align="right"
                        className="whitespace-nowrap px-1.5 pb-2"
                      />
                      <SortableTh
                        label="Peak Pre"
                        col="peakPrefillTps"
                        sortKey={sortKey}
                        sortDir={sortDir}
                        onSort={handleSort}
                        align="right"
                        className="whitespace-nowrap px-1.5 pb-2"
                      />
                    </>
                  )}
                  <SortableTh
                    label={isWindowRange ? 'Last Day' : 'Last Seen'}
                    col="lastUpdatedTs"
                    sortKey={sortKey}
                    sortDir={sortDir}
                    onSort={handleSort}
                    align="right"
                    className="whitespace-nowrap pb-2 pl-1.5"
                  />
                </tr>
              </thead>

              <tbody className="mono-num divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
                {filteredRows.map((row) => {
                  const cacheColor =
                    row.cacheHitPct === null
                      ? 'var(--text-muted)'
                      : row.cacheHitPct >= 50
                        ? 'var(--status-success)'
                        : row.cacheHitPct >= 15
                          ? 'var(--status-info)'
                          : 'var(--text-secondary)';
                  return (
                    <tr key={row.key} className="transition-colors hover:bg-[var(--bg-hover)]">
                      <td
                        className="py-2 pr-2 font-sans text-[11.5px] font-medium break-words"
                        style={{ color: 'var(--text-primary)' }}
                      >
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span>{row.model}</span>
                          {row.attribution && row.attribution !== 'per-model' && (
                            <span
                              className="mono-num rounded px-1 py-px text-[9px] font-medium"
                              style={{
                                backgroundColor: 'var(--status-warning-soft)',
                                color: 'var(--status-warning)',
                              }}
                              title={
                                row.attribution === 'unattributed'
                                  ? 'Multi-model engine without per-model counters: usage recorded in an explicit unattributed bucket'
                                  : 'Attributed from engine-wide counters'
                              }
                            >
                              {row.attribution === 'unattributed' ? 'multi-model' : 'engine-wide'}
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="whitespace-nowrap px-1.5 py-2 font-sans">
                        <EngineBadge backend={row.backend} compact />
                      </td>
                      <td className={`whitespace-nowrap px-1.5 py-2 ${isWindowRange ? 'text-right' : ''}`}>
                        {isWindowRange ? (
                          <span
                            className="text-[11px]"
                            style={{ color: 'var(--text-secondary)' }}
                            title={`Active on ${row.activeDays ?? 1} UTC ${(row.activeDays ?? 1) === 1 ? 'day' : 'days'} in ${rangeLabel}`}
                          >
                            {row.activeDays ?? 1}d
                          </span>
                        ) : (
                          <Link
                            to={`/node/${encodeURIComponent(row.nodeId)}`}
                            className="text-[11px] font-medium hover:underline"
                            style={{ color: 'var(--accent)' }}
                            title={row.nodeName}
                          >
                            {row.nodeName.replace(/\.local$/i, '')}
                          </Link>
                        )}
                      </td>
                      <td
                        className="whitespace-nowrap px-1.5 py-2 text-right text-[11px]"
                        style={{ color: 'var(--text-secondary)' }}
                        title={`${fmtNum(row.promptTokens)} total prompt (${fmtNum(row.uncachedPromptTokens)} uncached + ${fmtNum(row.cachedTokens)} cached)`}
                      >
                        {fmtCompactTokens(row.promptTokens)}
                      </td>
                      <td
                        className="whitespace-nowrap px-1.5 py-2 text-right text-[11px]"
                        style={{ color: 'var(--status-success)' }}
                        title={fmtExactTooltip('cached tokens', row.cachedTokens)}
                      >
                        {fmtCompactTokens(row.cachedTokens)}
                      </td>
                      <td
                        className="whitespace-nowrap px-1.5 py-2 text-right text-[11px] font-medium"
                        style={{ color: cacheColor }}
                        title={
                          row.cacheHitPct !== null
                            ? `${fmtNum(row.cachedTokens)} cached / ${fmtNum(row.effectivePromptDenom)} total prompt (${row.cacheHitPct.toFixed(2)}%)`
                            : 'No prompt tokens recorded'
                        }
                      >
                        {row.cacheHitPct !== null ? `${row.cacheHitPct.toFixed(1)}%` : DASH}
                      </td>
                      <td
                        className="whitespace-nowrap px-1.5 py-2 text-right text-[11px] font-semibold"
                        style={{ color: 'var(--accent)' }}
                        title={fmtExactTooltip('output tokens', row.outputTokens)}
                      >
                        {fmtCompactTokens(row.outputTokens)}
                      </td>
                      <td
                        className="whitespace-nowrap px-1.5 py-2 text-right text-[11px] font-semibold"
                        style={{ color: 'var(--text-primary)' }}
                        title={fmtExactTooltip('total tokens', row.totalTokens)}
                      >
                        {fmtCompactTokens(row.totalTokens)}
                      </td>
                      <td
                        className="whitespace-nowrap px-1.5 py-2 text-right text-[11px] font-semibold"
                        style={{
                          color:
                            row.cost.totalCostUsd > 0
                              ? 'var(--status-success)'
                              : 'var(--text-muted)',
                        }}
                        title={fmtCostTooltip(row.cost)}
                      >
                        <span>
                          {row.cost.profile.matchType === 'tier' && row.cost.totalCostUsd > 0
                            ? `~${fmtUsd(row.cost.totalCostUsd)}`
                            : fmtUsd(row.cost.totalCostUsd)}
                        </span>
                      </td>
                      {!isWindowRange && (
                        <>
                          <td
                            className="whitespace-nowrap px-1.5 py-2 text-right text-[11px]"
                            style={{ color: row.peakDecodeTps > 0 ? 'var(--text-primary)' : 'var(--text-muted)' }}
                            title={
                              row.peakDecodeTps > 0
                                ? `Peak decode: ${row.peakDecodeTps} tok/s`
                                : undefined
                            }
                          >
                            {row.peakDecodeTps > 0 ? `${fmtTps(row.peakDecodeTps)} t/s` : DASH}
                          </td>
                          <td
                            className="whitespace-nowrap px-1.5 py-2 text-right text-[11px]"
                            style={{ color: row.peakPrefillTps > 0 ? 'var(--status-info)' : 'var(--text-muted)' }}
                            title={
                              row.peakPrefillTps > 0
                                ? `Peak prefill: ${row.peakPrefillTps} tok/s`
                                : undefined
                            }
                          >
                            {row.peakPrefillTps > 0 ? `${fmtTps(row.peakPrefillTps)} t/s` : DASH}
                          </td>
                        </>
                      )}
                      <td
                        className="whitespace-nowrap py-2 pl-1.5 text-right text-[10.5px]"
                        style={{ color: 'var(--text-muted)' }}
                        title={
                          isWindowRange && row.lastActiveDate
                            ? `Last active UTC day: ${row.lastActiveDate}`
                            : row.lastUpdatedTs
                              ? new Date(row.lastUpdatedTs).toLocaleString()
                              : undefined
                        }
                      >
                        {isWindowRange && row.lastActiveDate
                          ? fmtShortUtcDate(row.lastActiveDate)
                          : fmtRelativeTime(row.lastUpdatedTs)}
                      </td>
                    </tr>
                  );
                })}
                {includeOverflowInTable && (
                  <tr
                    className="transition-colors hover:bg-[var(--bg-hover)]"
                    style={{ backgroundColor: 'var(--bg-inset)' }}
                  >
                    <td
                      className="py-2 pr-2 font-sans text-[11.5px] font-medium"
                      style={{ color: 'var(--text-secondary)' }}
                      title="Exact rollup for models beyond the per-day per-model retention cap"
                    >
                      Other models
                      {windowOverflow.modelCount > 0 ? ` (${windowOverflow.modelCount} overflow)` : ' (overflow)'}
                    </td>
                    <td className="whitespace-nowrap px-1.5 py-2 font-sans text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                      {DASH}
                    </td>
                    <td className="whitespace-nowrap px-1.5 py-2 text-right text-[11px]" style={{ color: 'var(--text-muted)' }}>
                      {windowOverflow.activeDays > 0 ? `${windowOverflow.activeDays}d` : DASH}
                    </td>
                    <td
                      className="whitespace-nowrap px-1.5 py-2 text-right text-[11px]"
                      style={{ color: 'var(--text-secondary)' }}
                      title={`${fmtNum(windowOverflow.promptTokens)} total prompt (${fmtNum(windowOverflow.uncachedPromptTokens)} uncached + ${fmtNum(windowOverflow.cachedTokens)} cached)`}
                    >
                      {fmtCompactTokens(windowOverflow.promptTokens)}
                    </td>
                    <td
                      className="whitespace-nowrap px-1.5 py-2 text-right text-[11px]"
                      style={{ color: 'var(--status-success)' }}
                    >
                      {fmtCompactTokens(windowOverflow.cachedTokens)}
                    </td>
                    <td className="whitespace-nowrap px-1.5 py-2 text-right text-[11px]" style={{ color: 'var(--text-muted)' }}>
                      {windowOverflow.promptTokens > 0
                        ? `${Math.min(100, (windowOverflow.cachedTokens / windowOverflow.promptTokens) * 100).toFixed(1)}%`
                        : DASH}
                    </td>
                    <td className="whitespace-nowrap px-1.5 py-2 text-right text-[11px] font-semibold" style={{ color: 'var(--accent)' }}>
                      {fmtCompactTokens(windowOverflow.outputTokens)}
                    </td>
                    <td className="whitespace-nowrap px-1.5 py-2 text-right text-[11px] font-semibold" style={{ color: 'var(--text-primary)' }}>
                      {fmtCompactTokens(windowOverflow.totalTokens)}
                    </td>
                    <td
                      className="whitespace-nowrap px-1.5 py-2 text-right text-[11px] font-semibold"
                      style={{ color: windowOverflow.estimatedCostUsd > 0 ? 'var(--status-success)' : 'var(--text-muted)' }}
                    >
                      {fmtUsd(windowOverflow.estimatedCostUsd)}
                    </td>
                    <td className="whitespace-nowrap py-2 pl-1.5 text-right text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                      {windowOverflow.lastActiveDate ? fmtShortUtcDate(windowOverflow.lastActiveDate) : DASH}
                    </td>
                  </tr>
                )}
              </tbody>

              {/* Footer Totals Row for Currently Filtered View */}
              <tfoot>
                <tr
                  className="mono-num border-t text-[11px] font-semibold"
                  style={{
                    borderColor: 'var(--border-default)',
                    backgroundColor: 'var(--bg-elevated)',
                    color: 'var(--text-primary)',
                  }}
                >
                  <td colSpan={3} className="rounded-bl-lg py-2 pr-2 pl-2 font-sans text-[11px]">
                    <span>
                      {hasFilters ? 'Filtered Total' : 'Total'}
                    </span>
                    <span className="mono-num ml-1.5 font-normal" style={{ color: 'var(--text-muted)' }}>
                      ({filteredRows.length} {filteredRows.length === 1 ? 'row' : 'rows'})
                    </span>
                  </td>
                  <td
                    className="whitespace-nowrap px-1.5 py-2 text-right"
                    style={{ color: 'var(--text-secondary)' }}
                    title={fmtExactTooltip('prompt tokens', filteredTotals.promptTokens)}
                  >
                    {fmtCompactTokens(filteredTotals.promptTokens)}
                  </td>
                  <td
                    className="whitespace-nowrap px-1.5 py-2 text-right"
                    style={{ color: 'var(--status-success)' }}
                    title={fmtExactTooltip('cached tokens', filteredTotals.cachedTokens)}
                  >
                    {fmtCompactTokens(filteredTotals.cachedTokens)}
                  </td>
                  <td
                    className="whitespace-nowrap px-1.5 py-2 text-right"
                    style={{ color: 'var(--status-success)' }}
                    title={
                      filteredTotals.cacheHitPct !== null
                        ? `${fmtNum(filteredTotals.cachedTokens)} cached / ${fmtNum(filteredTotals.promptTokens)} prompt`
                        : undefined
                    }
                  >
                    {filteredTotals.cacheHitPct !== null
                      ? `${filteredTotals.cacheHitPct.toFixed(1)}%`
                      : DASH}
                  </td>
                  <td
                    className="whitespace-nowrap px-1.5 py-2 text-right"
                    style={{ color: 'var(--accent)' }}
                    title={fmtExactTooltip('output tokens', filteredTotals.outputTokens)}
                  >
                    {fmtCompactTokens(filteredTotals.outputTokens)}
                  </td>
                  <td
                    className="whitespace-nowrap px-1.5 py-2 text-right"
                    style={{ color: 'var(--text-primary)' }}
                    title={fmtExactTooltip('total tokens', filteredTotals.totalTokens)}
                  >
                    {fmtCompactTokens(filteredTotals.totalTokens)}
                  </td>
                  <td
                    className="whitespace-nowrap px-1.5 py-2 text-right"
                    style={{
                      color:
                        filteredTotals.totalCostUsd > 0
                          ? 'var(--status-success)'
                          : 'var(--text-muted)',
                    }}
                    title={`Filtered estimated hosted API cost: ${fmtUsd(filteredTotals.totalCostUsd)}${filteredTotals.cacheSavingsUsd > 0 ? ` (saved ${fmtUsd(filteredTotals.cacheSavingsUsd)} via prefix cache)` : ''}`}
                  >
                    {fmtUsd(filteredTotals.totalCostUsd)}
                  </td>
                  {!isWindowRange && (
                    <>
                      <td
                        className="whitespace-nowrap px-1.5 py-2 text-right"
                        style={{
                          color:
                            filteredTotals.peakDecodeTps > 0
                              ? 'var(--text-primary)'
                              : 'var(--text-muted)',
                        }}
                      >
                        {filteredTotals.peakDecodeTps > 0
                          ? `${fmtTps(filteredTotals.peakDecodeTps)} t/s`
                          : DASH}
                      </td>
                      <td
                        className="whitespace-nowrap px-1.5 py-2 text-right"
                        style={{
                          color:
                            filteredTotals.peakPrefillTps > 0
                              ? 'var(--status-info)'
                              : 'var(--text-muted)',
                        }}
                      >
                        {filteredTotals.peakPrefillTps > 0
                          ? `${fmtTps(filteredTotals.peakPrefillTps)} t/s`
                          : DASH}
                      </td>
                    </>
                  )}
                  <td
                    className="rounded-br-lg whitespace-nowrap py-2 pr-2 pl-1.5 text-right text-[10.5px] font-normal"
                    style={{ color: 'var(--text-muted)' }}
                    title={
                      filteredTotals.lastUpdatedTs > 0
                        ? isWindowRange
                          ? `Latest active day: ${toUtcDateKey(filteredTotals.lastUpdatedTs)}`
                          : `Most recent update: ${new Date(filteredTotals.lastUpdatedTs).toLocaleString()}`
                        : undefined
                    }
                  >
                    {filteredTotals.lastUpdatedTs > 0
                      ? isWindowRange
                        ? fmtShortUtcDate(toUtcDateKey(filteredTotals.lastUpdatedTs))
                        : fmtRelativeTime(filteredTotals.lastUpdatedTs)
                      : DASH}
                  </td>
                </tr>
              </tfoot>
            </table>
          </div>
        )}
      </section>

      {/* Collapsible Pricing Rate Card & Methodology */}
      <section className="panel rounded-xl p-3" aria-label="Pricing Rate Card and Methodology">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <button
            type="button"
            onClick={() => setRateCardOpen((v) => !v)}
            aria-expanded={rateCardOpen}
            className="flex min-w-0 flex-1 cursor-pointer flex-wrap items-center gap-2 text-left"
          >
            {rateCardOpen ? (
              <ChevronDown className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--accent)' }} />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--text-muted)' }} />
            )}
            <span
              className="text-[11px] font-semibold uppercase tracking-wider"
              style={{ color: 'var(--text-secondary)' }}
            >
              Pricing Rate Card &amp; Methodology
            </span>
            <PricingSourceBadge badge={pricingBadge} />
          </button>

          <div className="flex flex-wrap items-center gap-2">
            <span className="mono-num text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
              {usedRates.length} applied / {rateCardEntries.length} profiles ·{' '}
              {effectiveFrontierBenchmarks.length} frontier benchmarks
            </span>
            {pricingRefreshNotice && (
              <span
                role="status"
                className="mono-num rounded px-1.5 py-0.5 text-[10px]"
                style={
                  pricingRefreshNotice.tone === 'success'
                    ? {
                        backgroundColor: 'var(--status-success-soft)',
                        color: 'var(--status-success)',
                      }
                    : {
                        backgroundColor: 'var(--status-warning-soft)',
                        color: 'var(--status-warning)',
                      }
                }
              >
                {pricingRefreshNotice.text}
              </span>
            )}
            {pricingState?.syncEnabled !== false && (
              <button
                type="button"
                onClick={() => void handleRefreshPrices()}
                disabled={refreshingPrices}
                className="inline-flex cursor-pointer items-center gap-1 rounded-md px-2 py-0.5 text-[10px] font-medium transition-colors hover:bg-[var(--bg-hover)] disabled:cursor-not-allowed disabled:opacity-60"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--accent)',
                }}
                title="Fetch latest model rates from OpenRouter now"
              >
                <RefreshCw className={`h-2.5 w-2.5 ${refreshingPrices ? 'animate-spin' : ''}`} />
                {refreshingPrices ? 'Refreshing…' : 'Refresh Prices'}
              </button>
            )}
          </div>
        </div>

        {rateCardOpen && (
          <div className="mt-3 space-y-3 border-t pt-3" style={{ borderColor: 'var(--border-subtle)' }}>
            {/* Effective OpenRouter Model Rate Card Table */}
            <div>
              <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                <span
                  className="text-[10px] font-semibold uppercase tracking-wider"
                  style={{ color: 'var(--text-muted)' }}
                >
                  Effective OpenRouter Hosted API Rates (USD per 1M Tokens)
                </span>
                <span className="mono-num text-[10px]" style={{ color: 'var(--text-muted)' }}>
                  {pricingBadge.label} · Base snapshot {fleetCost.pricingVersion}
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-[11px]">
                  <thead>
                    <tr
                      className="border-b text-[9.5px] uppercase tracking-wider"
                      style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}
                    >
                      <th className="pb-1.5 pr-3 font-medium">Profile</th>
                      <th className="px-2 pb-1.5 font-medium">Match</th>
                      <th className="px-2 pb-1.5 font-medium">Provider / Reference</th>
                      <th className="px-2 pb-1.5 text-right font-medium">Rows</th>
                      <th className="px-2 pb-1.5 text-right font-medium">Input / 1M</th>
                      <th className="px-2 pb-1.5 text-right font-medium">Cached / 1M</th>
                      <th className="px-2 pb-1.5 text-right font-medium">Output / 1M</th>
                      <th className="px-2 pb-1.5 text-right font-medium">Est. Cost</th>
                      <th className="px-2 pb-1.5 text-right font-medium">Effective</th>
                      <th className="pb-1.5 pl-2 font-medium">Source &amp; Notes</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
                    {rateCardEntries.map((u) => {
                      const noCache = hasNoCacheDiscount(u.profile);
                      return (
                      <tr key={u.profile.id} className="hover:bg-[var(--bg-hover)]">
                        <td className="whitespace-nowrap py-1.5 pr-3 font-medium" style={{ color: 'var(--text-primary)' }}>
                          {u.profile.label}
                        </td>
                        <td className="whitespace-nowrap px-2 py-1.5">
                          <span
                            className="inline-flex rounded px-1.5 py-px text-[9.5px] font-semibold uppercase tracking-wide"
                            style={
                              u.profile.matchType === 'family'
                                ? {
                                    backgroundColor: 'var(--status-success-soft)',
                                    color: 'var(--status-success)',
                                  }
                                : {
                                    backgroundColor: 'var(--status-warning-soft)',
                                    color: 'var(--status-warning)',
                                  }
                            }
                          >
                            {u.profile.matchType === 'family' ? 'Family' : 'Size Tier'}
                          </span>
                        </td>
                        <td className="px-2 py-1.5" style={{ color: 'var(--text-secondary)' }}>
                          <span className="font-medium">{u.profile.provider}</span>
                          <span className="mono-num ml-1.5 text-[10px]" style={{ color: 'var(--text-muted)' }}>
                            {u.profile.referenceModel}
                          </span>
                        </td>
                        <td className="mono-num whitespace-nowrap px-2 py-1.5 text-right" style={{ color: u.rowCount > 0 ? 'var(--text-secondary)' : 'var(--text-muted)' }}>
                          {u.rowCount > 0 ? `${u.activeRowCount}/${u.rowCount}` : DASH}
                        </td>
                        <td className="mono-num whitespace-nowrap px-2 py-1.5 text-right" style={{ color: 'var(--status-info)' }}>
                          {fmtRatePer1M(u.profile.inputPer1M)}
                        </td>
                        <td
                          className="mono-num whitespace-nowrap px-2 py-1.5 text-right"
                          style={{ color: noCache ? 'var(--text-muted)' : 'var(--status-success)' }}
                          title={
                            noCache
                              ? 'No prompt cache read discount on this OpenRouter route (cached input billed at standard input rate)'
                              : `Prompt cache read rate (${Math.round((1 - u.profile.cachedInputPer1M / Math.max(u.profile.inputPer1M, 1e-9)) * 100)}% discount vs input)`
                          }
                        >
                          <div className="inline-flex items-center justify-end gap-1">
                            <span>{fmtRatePer1M(u.profile.cachedInputPer1M)}</span>
                            {noCache && (
                              <span
                                className="rounded px-1 py-px font-sans text-[8.5px] font-medium"
                                style={{
                                  backgroundColor: 'var(--bg-inset)',
                                  color: 'var(--text-muted)',
                                  border: '1px solid var(--border-subtle)',
                                }}
                              >
                                no disc.
                              </span>
                            )}
                          </div>
                        </td>
                        <td className="mono-num whitespace-nowrap px-2 py-1.5 text-right" style={{ color: 'var(--accent)' }}>
                          {fmtRatePer1M(u.profile.outputPer1M)}
                        </td>
                        <td className="mono-num whitespace-nowrap px-2 py-1.5 text-right font-semibold" style={{ color: u.totalCostUsd > 0 ? 'var(--text-primary)' : 'var(--text-muted)' }}>
                          {u.totalCostUsd > 0 ? fmtUsd(u.totalCostUsd) : DASH}
                        </td>
                        <td className="mono-num whitespace-nowrap px-2 py-1.5 text-right text-[10px]" style={{ color: 'var(--text-muted)' }}>
                          {u.profile.effectiveDate}
                        </td>
                        <td className="py-1.5 pl-2 text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span>{u.profile.sourceNote}</span>
                            {u.profile.sourceUrl && (
                              <a
                                href={u.profile.sourceUrl}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="inline-flex shrink-0 items-center gap-0.5 font-medium hover:underline"
                                style={{ color: 'var(--accent)' }}
                              >
                                Source
                                <ExternalLink className="h-2.5 w-2.5" />
                              </a>
                            )}
                          </div>
                        </td>
                      </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Frontier Reference Benchmarks */}
            <div>
              <div
                className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider"
                style={{ color: 'var(--text-muted)' }}
              >
                Frontier API Comparison Benchmarks (USD per 1M Tokens)
              </div>
              <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
                {effectiveFrontierBenchmarks.map((fb) => (
                  <div
                    key={fb.id}
                    className="rounded-lg px-2.5 py-2 text-[10.5px]"
                    style={{
                      backgroundColor: 'var(--bg-inset)',
                      border: '1px solid var(--border-subtle)',
                    }}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>
                        {fb.provider} · {fb.label}
                      </span>
                      <span className="mono-num text-[10px]" style={{ color: 'var(--accent)' }}>
                        {fmtRatePer1M(fb.inputPer1M)} / {fmtRatePer1M(fb.cachedInputPer1M)} / {fmtRatePer1M(fb.outputPer1M)}
                      </span>
                    </div>
                    <div className="mt-0.5 text-[10px]" style={{ color: 'var(--text-muted)' }}>
                      {fb.sourceNote}
                    </div>
                    <div className="mono-num mt-1 flex items-center justify-between gap-2 text-[9.5px]" style={{ color: 'var(--text-muted)' }}>
                      <span>Effective {fb.effectiveDate}</span>
                      {fb.sourceUrl && (
                        <a
                          href={fb.sourceUrl}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-0.5 font-sans font-medium hover:underline"
                          style={{ color: 'var(--accent)' }}
                        >
                          Pricing source
                          <ExternalLink className="h-2.5 w-2.5" />
                        </a>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Methodology Notes */}
            <div
              className="rounded-lg px-3 py-2 text-[10.5px] leading-relaxed"
              style={{
                backgroundColor: 'var(--bg-inset)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
            >
              <strong style={{ color: 'var(--text-primary)' }}>Methodology ({pricingBadge.label}):</strong>{' '}
              Each tracked row is matched to a reference OpenRouter open-weight API rate (synced
              periodically from OpenRouter when enabled, falling back to the built-in{' '}
              <code className="mono-num">{PRICING_SNAPSHOT_VERSION}</code> snapshot or a
              parameter-size tier fallback when unrecognized; distilled checkpoints are routed by
              their student model/size rather than the teacher family). Routes without an
              OpenRouter prompt-cache read discount bill cached input at the standard input rate
              (marked <code className="mono-num">no disc.</code>). Every engine is normalized at
              ingestion into canonical <code className="mono-num">uncachedPromptTokens</code>,{' '}
              <code className="mono-num">cachedTokens</code>, and{' '}
              <code className="mono-num">outputTokens</code>, so total volume is consistently{' '}
              <code className="mono-num">uncached + cached + output</code> across both inclusive
              backends and separate-cache backends like Hyperflare. Local electricity figures are
              24-hour and 30-day projections extrapolated from live effective power draw (using
              online AC wall power meters for covered nodes and on-board sensors for unmetered
              nodes or during wall-meter fallback; excluding hardware amortization).
            </div>
          </div>
        )}
      </section>
    </div>
  );
}

function TokenKpiCard({
  label,
  value,
  unit,
  sub,
  subColor,
  exactTitle,
  accentColor,
  icon,
}: {
  label: string;
  value: string;
  unit?: string;
  sub?: string;
  subColor?: string;
  exactTitle?: string;
  accentColor: string;
  icon: React.ReactNode;
}) {
  return (
    <div
      className="panel flex min-w-0 flex-col justify-between overflow-hidden rounded-xl px-2.5 py-2"
      title={exactTitle}
    >
      <div className="flex items-center justify-between gap-1">
        <span
          className="truncate text-[10px] font-medium uppercase leading-tight tracking-wider"
          style={{ color: 'var(--text-muted)' }}
        >
          {label}
        </span>
        <span className="shrink-0" style={{ color: accentColor, opacity: 0.85 }}>
          {icon}
        </span>
      </div>

      <div className="mono-num mt-1.5 flex min-w-0 items-baseline gap-1 whitespace-nowrap leading-none">
        <span
          className="text-[16px] font-bold tracking-tight 2xl:text-[18px]"
          style={{ color: 'var(--text-primary)' }}
        >
          {value}
        </span>
        {unit && (
          <span
            className="truncate text-[10px] font-medium"
            style={{ color: accentColor }}
          >
            {unit}
          </span>
        )}
      </div>

      {sub && (
        <div
          className="mono-num mt-1 truncate text-[9.5px] leading-tight"
          style={{ color: subColor ?? 'var(--text-muted)' }}
          title={sub}
        >
          {sub}
        </div>
      )}
    </div>
  );
}

function FilterPill({
  active,
  onClick,
  label,
}: {
  active: boolean;
  onClick: () => void;
  label: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="cursor-pointer rounded-md px-2 py-1 text-[10.5px] font-medium transition-colors"
      style={{
        backgroundColor: active ? 'var(--accent-soft)' : 'var(--bg-inset)',
        color: active ? 'var(--accent)' : 'var(--text-secondary)',
        border: `1px solid ${active ? 'var(--accent-border)' : 'var(--border-subtle)'}`,
      }}
    >
      {label}
    </button>
  );
}

function SortableTh({
  label,
  col,
  sortKey,
  sortDir,
  onSort,
  align = 'left',
  className = '',
}: {
  label: string;
  col: SortKey;
  sortKey: SortKey;
  sortDir: SortDir;
  onSort: (key: SortKey) => void;
  align?: 'left' | 'right';
  className?: string;
}) {
  const active = sortKey === col;
  return (
    <th
      className={`font-medium ${align === 'right' ? 'text-right' : 'text-left'} ${className}`}
      aria-sort={active ? (sortDir === 'asc' ? 'ascending' : 'descending') : 'none'}
    >
      <button
        type="button"
        onClick={() => onSort(col)}
        className={`inline-flex cursor-pointer items-center gap-1 uppercase tracking-wider transition-colors ${
          active ? 'text-[var(--accent)]' : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
        } ${align === 'right' ? 'flex-row-reverse' : ''}`}
      >
        <span>{label}</span>
        {active ? (
          sortDir === 'desc' ? (
            <ArrowDown className="h-3 w-3 shrink-0" />
          ) : (
            <ArrowUp className="h-3 w-3 shrink-0" />
          )
        ) : (
          <ArrowUpDown className="h-2.5 w-2.5 shrink-0 opacity-45" />
        )}
      </button>
    </th>
  );
}

export function DailyVolumeChart({
  buckets,
  range,
  rangeLabel,
  pricingRates,
  hasUndatedLegacyTotals = false,
  lifetimeTokens = 0,
  dailyEnergyByDate,
  initialHoveredIdx = null,
}: {
  buckets: DailyTokenBucket[];
  range: TokenTimeRange;
  rangeLabel: string;
  pricingRates?: PricingRateOverrides;
  hasUndatedLegacyTotals?: boolean;
  lifetimeTokens?: number;
  dailyEnergyByDate?: Readonly<Record<string, DailyEnergyCostLookupEntry>>;
  initialHoveredIdx?: number | null;
}) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(initialHoveredIdx);

  const enriched = useMemo(
    () =>
      buckets.map((b) => {
        const counts = normalizeConservedCounts(b);
        const uncached = counts.uncachedPromptTokens;
        const cached = counts.cachedTokens;
        const output = counts.outputTokens;
        const total = counts.totalTokens;
        let costUsd =
          total > 0 && Number.isFinite(b.estimatedCostUsd) && b.estimatedCostUsd > 0
            ? b.estimatedCostUsd
            : 0;
        let savingsUsd =
          total > 0 && Number.isFinite(b.cacheSavingsUsd) && b.cacheSavingsUsd > 0
            ? b.cacheSavingsUsd
            : 0;
        const hasModels = total > 0 && Boolean(b.models && b.models.length > 0);
        const hasOverflow =
          total > 0 &&
          Boolean(
            b.overflow &&
              (normalizeConservedCounts(b.overflow).totalTokens > 0 ||
                (Number.isFinite(b.overflow.estimatedCostUsd) && b.overflow.estimatedCostUsd > 0)),
          );
        if (hasModels || hasOverflow) {
          let liveCost = 0;
          let liveSavings = 0;
          for (const m of b.models ?? []) {
            const mCounts = normalizeConservedCounts(m);
            if (mCounts.totalTokens <= 0) continue;
            const est = estimateTokenRowCost(
              {
                key: `chart::${b.date}::${m.backend ?? 'unknown'}::${m.model}`,
                nodeId: '',
                nodeName: '',
                backend: m.backend ?? 'unknown',
                model: m.model,
                promptTokens: mCounts.promptTokens,
                uncachedPromptTokens: mCounts.uncachedPromptTokens,
                cachedTokens: mCounts.cachedTokens,
                outputTokens: mCounts.outputTokens,
                peakDecodeTps: 0,
                peakPrefillTps: 0,
                lastUpdatedTs: 0,
              },
              pricingRates,
            );
            liveCost += est.totalCostUsd;
            liveSavings += est.cacheSavingsUsd;
          }
          if (b.overflow) {
            if (Number.isFinite(b.overflow.estimatedCostUsd) && b.overflow.estimatedCostUsd > 0) {
              liveCost += b.overflow.estimatedCostUsd;
            }
            if (Number.isFinite(b.overflow.cacheSavingsUsd) && b.overflow.cacheSavingsUsd > 0) {
              liveSavings += b.overflow.cacheSavingsUsd;
            }
          }
          costUsd = liveCost;
          savingsUsd = liveSavings;
        }
        const peakDec = sanitizePeak(b.peakDecodeTps, MAX_PLAUSIBLE_DECODE_TPS);
        const peakPre = sanitizePeak(b.peakPrefillTps, MAX_PLAUSIBLE_PREFILL_TPS);
        const peakFleetDec = sanitizeFleetPeak(b.peakFleetDecodeTps, MAX_PLAUSIBLE_DECODE_TPS);
        const peakFleetPre = sanitizeFleetPeak(b.peakFleetPrefillTps, MAX_PLAUSIBLE_PREFILL_TPS);
        const displayDec =
          peakFleetDec !== null
            ? Math.max(peakFleetDec, peakDec ?? 0)
            : peakDec;
        const energy = dailyEnergyByDate?.[b.date] ?? null;
        return {
          date: b.date,
          shortDate: fmtShortUtcDate(b.date),
          uncached,
          cached,
          output,
          total,
          costUsd,
          savingsUsd,
          peakDec,
          peakPre,
          peakFleetDec,
          peakFleetPre,
          displayDec,
          energy,
        };
      }),
    [buckets, pricingRates, dailyEnergyByDate],
  );

  const maxDayTokens = useMemo(
    () => enriched.reduce((m, d) => (d.total > m ? d.total : m), 0),
    [enriched],
  );
  const activeDays = useMemo(
    () => enriched.filter((d) => d.total > 0).length,
    [enriched],
  );
  const peakDay = useMemo(
    () => enriched.reduce<(typeof enriched)[number] | null>((best, d) => (!best || d.total > best.total ? d : best), null),
    [enriched],
  );

  const hovered = hoveredIdx !== null && hoveredIdx >= 0 && hoveredIdx < enriched.length
    ? enriched[hoveredIdx]
    : null;

  // Choose evenly spaced X-axis label indices
  const xLabelIndices = useMemo(() => {
    const n = enriched.length;
    if (n === 0) return new Set<number>();
    if (n <= 7) return new Set(Array.from({ length: n }, (_, i) => i));
    const count = n <= 14 ? 5 : 6;
    const set = new Set<number>([0, n - 1]);
    for (let k = 1; k < count - 1; k++) {
      set.add(Math.round((k * (n - 1)) / (count - 1)));
    }
    return set;
  }, [enriched.length]);

  const barGapClass =
    enriched.length <= 7
      ? 'gap-2.5'
      : enriched.length <= 30
        ? 'gap-1'
        : 'gap-0.5';

  return (
    <section className="panel rounded-xl p-3" aria-label="Daily Token Volume">
      <PanelHeader
        title={`Daily Token Volume (${range === 'all' ? `${enriched.length}d UTC` : rangeLabel})`}
        icon={<BarChart3 className="h-3.5 w-3.5" />}
        compact
        right={
          <div className="flex flex-wrap items-center gap-2.5 text-[10px]" style={{ color: 'var(--text-muted)' }}>
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-xs" style={{ backgroundColor: 'var(--accent)' }} />
              Output
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-xs" style={{ backgroundColor: 'var(--status-info)' }} />
              Uncached
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-xs" style={{ backgroundColor: 'var(--status-success)' }} />
              Cached
            </span>
            {peakDay && peakDay.total > 0 && (
              <span className="mono-num hidden sm:inline">
                · {activeDays}/{enriched.length}d active · peak {fmtCompactTokens(peakDay.total)} ({peakDay.shortDate})
              </span>
            )}
          </div>
        }
      />

      {enriched.length === 0 || maxDayTokens === 0 ? (
        <div
          className="flex h-[120px] items-center justify-center rounded-lg px-4 text-center text-xs"
          style={{
            backgroundColor: 'var(--bg-inset)',
            border: '1px solid var(--border-subtle)',
            color: 'var(--text-muted)',
          }}
        >
          {hasUndatedLegacyTotals && lifetimeTokens > 0
            ? `No dated daily token history in ${rangeLabel.toLowerCase()} yet — All-Time includes ${fmtCompactTokens(lifetimeTokens)} undated legacy tokens.`
            : `No daily token history recorded in ${rangeLabel.toLowerCase()} yet`}
        </div>
      ) : (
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
                    {hovered.date} UTC
                  </span>
                  <span style={{ color: 'var(--text-primary)' }}>
                    {fmtCompactTokens(hovered.total)} tok
                  </span>
                  <span style={{ color: 'var(--accent)' }}>
                    {fmtCompactTokens(hovered.output)} out
                  </span>
                  <span style={{ color: 'var(--status-info)' }}>
                    {fmtCompactTokens(hovered.uncached)} in
                  </span>
                  <span style={{ color: 'var(--status-success)' }}>
                    {fmtCompactTokens(hovered.cached)} cached
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-semibold" style={{ color: 'var(--status-success)' }}>
                    API {fmtUsd(hovered.costUsd)}
                  </span>
                  {hovered.savingsUsd > 0 && (
                    <span style={{ color: 'var(--text-muted)' }}>
                      (saved {fmtUsd(hovered.savingsUsd)})
                    </span>
                  )}
                  {hovered.energy && (
                    <span
                      className="inline-flex items-center gap-0.5 font-semibold"
                      style={{
                        color: hovered.energy.hasMeasuredData
                          ? 'var(--status-cyan)'
                          : 'var(--text-muted)',
                      }}
                    >
                      <Zap className="h-2.5 w-2.5 shrink-0" />
                      {hovered.energy.hasMeasuredData
                        ? `Energy ${fmtEnergyUsd(hovered.energy.costUsd)} (${fmtKwh(hovered.energy.measuredTotalKwh)})`
                        : `Energy ${DASH}`}
                    </span>
                  )}
                  {hovered.displayDec !== null && (
                    <span style={{ color: 'var(--status-warning)' }}>
                      {hovered.peakFleetDec !== null ? 'fleet peak' : 'model peak'} {fmtTps(hovered.displayDec)} t/s
                    </span>
                  )}
                </div>
              </>
            ) : (
              <>
                <span style={{ color: 'var(--text-muted)' }}>
                  Hover any day for token split, API equiv., energy cost &amp; peak throughput
                </span>
                <span style={{ color: 'var(--text-muted)' }}>
                  {enriched[0].shortDate} – {enriched[enriched.length - 1].shortDate} UTC
                </span>
              </>
            )}
          </div>

          {/* Chart Body: Y-axis + Stacked Bars */}
          <div className="flex items-stretch gap-2">
            {/* Y-Axis */}
            <div
              className="mono-num flex h-[128px] w-11 shrink-0 flex-col justify-between text-right text-[9.5px] leading-none"
              style={{ color: 'var(--text-muted)' }}
            >
              <span>{fmtCompactTokens(maxDayTokens)}</span>
              <span>{fmtCompactTokens(maxDayTokens / 2)}</span>
              <span>0</span>
            </div>

            {/* Plot Area */}
            <div className="relative min-w-0 flex-1">
              {/* Subtle Horizontal Gridlines */}
              <div className="pointer-events-none absolute inset-x-0 top-0 flex h-[128px] flex-col justify-between">
                <div className="w-full border-t border-dashed" style={{ borderColor: 'var(--border-subtle)' }} />
                <div className="w-full border-t border-dashed" style={{ borderColor: 'var(--border-subtle)' }} />
                <div className="w-full border-t" style={{ borderColor: 'var(--border-default)' }} />
              </div>

              {/* Stacked Vertical Bars */}
              <div className={`relative z-10 flex h-[128px] items-end ${barGapClass}`}>
                {enriched.map((day, idx) => {
                  const totalHeightPct =
                    maxDayTokens > 0 && day.total > 0
                      ? Math.max(2, (day.total / maxDayTokens) * 100)
                      : 0;
                  const outPct = day.total > 0 ? (day.output / day.total) * 100 : 0;
                  const uncachedPct = day.total > 0 ? (day.uncached / day.total) * 100 : 0;
                  const cachedPct = day.total > 0 ? (day.cached / day.total) * 100 : 0;
                  const isHovered = hoveredIdx === idx;

                  const nativeTooltip = [
                    `${day.date} (UTC)`,
                    `Total: ${fmtNum(day.total)} tokens`,
                    `Output: ${fmtNum(day.output)}`,
                    `Uncached Input: ${fmtNum(day.uncached)}`,
                    `Cached Input: ${fmtNum(day.cached)}`,
                    `Est. API Cost: ${fmtUsd(day.costUsd)}${day.savingsUsd > 0 ? ` (saved ${fmtUsd(day.savingsUsd)})` : ''}`,
                    day.energy
                      ? day.energy.hasMeasuredData
                        ? `Real Energy Cost: ${fmtEnergyUsd(day.energy.costUsd)} (${fmtKwh(day.energy.measuredTotalKwh)} @ ${fmtEnergyRate(day.energy.ratePerKwh)}, ${fmtCoveragePct(day.energy.coveragePct)} coverage)`
                        : 'Real Energy Cost: No measured energy data'
                      : null,
                    day.peakFleetDec !== null
                      ? `Fleet Peak Decode: ${fmtTps(Math.max(day.peakFleetDec, day.peakDec ?? 0))} tok/s`
                      : null,
                    day.peakFleetPre !== null
                      ? `Fleet Peak Prefill: ${fmtTps(Math.max(day.peakFleetPre, day.peakPre ?? 0))} tok/s`
                      : null,
                    day.peakDec !== null ? `Model Peak Decode: ${fmtTps(day.peakDec)} tok/s` : null,
                    day.peakPre !== null ? `Model Peak Prefill: ${fmtTps(day.peakPre)} tok/s` : null,
                  ]
                    .filter((line): line is string => line !== null)
                    .join('\n');

                  return (
                    <div
                      key={day.date}
                      onMouseEnter={() => setHoveredIdx(idx)}
                      onFocus={() => setHoveredIdx(idx)}
                      onClick={() => setHoveredIdx(idx)}
                      tabIndex={0}
                      role="img"
                      aria-label={`${day.date}: ${fmtCompactTokens(day.total)} tokens, API est. ${fmtUsd(day.costUsd)}${
                        day.energy?.hasMeasuredData
                          ? `, real energy cost ${fmtEnergyUsd(day.energy.costUsd)} (${fmtKwh(day.energy.measuredTotalKwh)})`
                          : ''
                      }`}
                      title={nativeTooltip}
                      className="group relative flex h-full min-w-0 flex-1 cursor-pointer flex-col justify-end rounded-t-sm outline-none transition-colors"
                      style={{
                        backgroundColor: isHovered ? 'var(--bg-hover)' : 'transparent',
                      }}
                    >
                      {/* Stacked Bar Segments (bottom-to-top: Output -> Uncached -> Cached) */}
                      {totalHeightPct > 0 ? (
                        <div
                          className="mx-auto flex w-full max-w-[36px] flex-col-reverse overflow-hidden rounded-t-[3px] transition-[height,opacity] duration-200"
                          style={{
                            height: `${totalHeightPct}%`,
                            opacity: hoveredIdx !== null && !isHovered ? 0.55 : 1,
                          }}
                        >
                          {outPct > 0 && (
                            <div
                              className="w-full shrink-0"
                              style={{
                                height: `${outPct}%`,
                                backgroundColor: 'var(--accent)',
                              }}
                            />
                          )}
                          {uncachedPct > 0 && (
                            <div
                              className="w-full shrink-0"
                              style={{
                                height: `${uncachedPct}%`,
                                backgroundColor: 'var(--status-info)',
                              }}
                            />
                          )}
                          {cachedPct > 0 && (
                            <div
                              className="w-full shrink-0"
                              style={{
                                height: `${cachedPct}%`,
                                backgroundColor: 'var(--status-success)',
                              }}
                            />
                          )}
                        </div>
                      ) : (
                        <div
                          className="mx-auto h-[2px] w-full max-w-[36px] rounded-full opacity-35"
                          style={{ backgroundColor: 'var(--border-default)' }}
                        />
                      )}
                    </div>
                  );
                })}
              </div>

              {/* Floating Popover Tooltip (anchored inside plot area beside hovered bar — never covers top readout/header) */}
              {hovered && hoveredIdx !== null && (
                <div
                  className="pointer-events-none absolute top-1 z-30 whitespace-nowrap rounded-lg px-2.5 py-1.5 text-[10px]"
                  style={{
                    backgroundColor: 'var(--bg-popover)',
                    border: '1px solid var(--border-default)',
                    boxShadow: 'var(--shadow-popover)',
                    color: 'var(--text-primary)',
                    ...(enriched.length === 1
                      ? { right: '4px' }
                      : hoveredIdx < enriched.length / 2
                        ? { left: `${Math.min(50, ((hoveredIdx + 1) / enriched.length) * 100 + 1)}%` }
                        : { right: `${Math.min(50, ((enriched.length - hoveredIdx) / enriched.length) * 100 + 1)}%` }),
                  }}
                >
                  <div className="mono-num font-semibold" style={{ color: 'var(--text-primary)' }}>
                    {hovered.date} UTC · {fmtCompactTokens(hovered.total)}
                  </div>
                  <div className="mono-num mt-0.5 flex items-center gap-2 text-[9.5px]">
                    <span style={{ color: 'var(--accent)' }}>
                      Out {fmtCompactTokens(hovered.output)}
                    </span>
                    <span style={{ color: 'var(--status-info)' }}>
                      In {fmtCompactTokens(hovered.uncached)}
                    </span>
                    <span style={{ color: 'var(--status-success)' }}>
                      Cache {fmtCompactTokens(hovered.cached)}
                    </span>
                  </div>
                  <div
                    className="mono-num mt-0.5 flex items-center justify-between gap-2 border-t pt-0.5 text-[9.5px]"
                    style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }}
                  >
                    <span className="font-semibold" style={{ color: 'var(--status-success)' }}>
                      API {fmtUsd(hovered.costUsd)}
                    </span>
                    {hovered.displayDec !== null && (
                      <span style={{ color: 'var(--status-warning)' }}>
                        {fmtTps(hovered.displayDec)} t/s
                      </span>
                    )}
                  </div>
                  {hovered.energy && (
                    <div
                      className="mono-num mt-0.5 flex items-center justify-between gap-2 border-t pt-0.5 text-[9.5px]"
                      style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }}
                    >
                      <span
                        className="inline-flex items-center gap-1 font-semibold"
                        style={{
                          color: hovered.energy.hasMeasuredData
                            ? 'var(--status-cyan)'
                            : 'var(--text-muted)',
                        }}
                      >
                        <Zap className="h-2.5 w-2.5 shrink-0" />
                        Real Cost {hovered.energy.hasMeasuredData ? fmtEnergyUsd(hovered.energy.costUsd) : DASH}
                      </span>
                      <span style={{ color: 'var(--text-muted)' }}>
                        {hovered.energy.hasMeasuredData
                          ? hovered.energy.coveragePct !== null && hovered.energy.coveragePct < 99.5
                            ? `${fmtKwh(hovered.energy.measuredTotalKwh)} · ${fmtCoveragePct(hovered.energy.coveragePct)} cov`
                            : `${fmtKwh(hovered.energy.measuredTotalKwh)} @ ${fmtEnergyRate(hovered.energy.ratePerKwh)}`
                          : 'No energy data'}
                      </span>
                    </div>
                  )}
                </div>
              )}

              {/* X-Axis Labels */}
              <div className={`mono-num mt-1.5 flex items-center ${barGapClass} text-[9.5px] leading-none`} style={{ color: 'var(--text-muted)' }}>
                {enriched.map((day, idx) => (
                  <div key={day.date} className="min-w-0 flex-1 text-center">
                    {xLabelIndices.has(idx) ? (
                      <span className="inline-block whitespace-nowrap">{day.shortDate}</span>
                    ) : null}
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
