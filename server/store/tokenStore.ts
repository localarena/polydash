import fs from "node:fs";
import fsp from "node:fs/promises";
import path from "node:path";
import {
  MAX_PLAUSIBLE_DECODE_TPS,
  MAX_PLAUSIBLE_PREFILL_TPS,
  type ArchivedTokenTotals,
  type DailyTokenBucket,
  type DailyTokenModelStats,
  type DailyTokenOverflowStats,
  type EngineSnapshot,
  type EngineTokenCounterSources,
  type LucePerfHistoryEvent,
  type TokenSummary,
  type TokenTotalRow,
} from "../../shared/types.ts";
import {
  computeRowFrontierCosts,
  estimateTokenRowCost,
  getEffectiveFrontierBenchmarks,
  matchModelPricingProfile,
  type PricingRateOverrides,
} from "../../shared/pricing.ts";
import { isValidEngineBackend } from "../../shared/comparisons.ts";
import { getConfigDir } from "../config.ts";

export type { ArchivedTokenTotals, TokenSummary } from "../../shared/types.ts";

interface PerfHistoryBaseline {
  lastUnixMs: number;
  tieCountsAtWatermark: Record<string, number>;
  cumulativePrompt: number;
  cumulativeCached: number;
  cumulativeOutput: number;
  hasCached: boolean;
}

interface SourceCounterState {
  prompt: number | null;
  cached: number | null;
  output: number | null;
  epochId?: string;
  bridgeOverlapPrompt?: number;
  bridgeOverlapCached?: number;
  bridgeOverlapOutput?: number;
}

interface CounterBaseline {
  prompt: number | null;
  cached: number | null;
  output: number | null;
  lastModel?: string;
  cachedMetricSource?: string | null;
  counterSource?: string | null;
  counterSources?: EngineTokenCounterSources;
  sourceBaselines?: Record<string, SourceCounterState>;
  perfHistory?: PerfHistoryBaseline;
  lastSeenTs: number;
}

interface PendingCredit {
  prompt: number;
  uncached: number;
  cached: number;
  output: number;
  backend?: EngineSnapshot["backend"];
  lastSeenTs: number;
}

interface DailyPendingEntry {
  prompt: number;
  uncached: number;
  cached: number;
  output: number;
}

interface PendingDailySourceDebit {
  sourceRowKey: string;
  sourceModel: string;
  sourceBackend: EngineSnapshot["backend"];
  dateKey: string;
  dP: number;
  dU: number;
  dC: number;
  dO: number;
}

interface PendingDailyTargetReclass {
  targetRowKey: string;
  targetModel: string;
  targetBackend: EngineSnapshot["backend"];
  reclassP: number;
  reclassU: number;
  reclassC: number;
  reclassO: number;
}

interface FrontierUnitRate {
  inputPer1M: number;
  cachedInputPer1M: number;
  outputPer1M: number;
}

interface ArchivedPendingDebitSlice {
  prompt: number;
  uncached: number;
  cached: number;
  output: number;
  archivedRows: number;
  inputPer1M: number;
  cachedInputPer1M: number;
  outputPer1M: number;
  inputCostUsd: number;
  cachedInputCostUsd: number;
  outputCostUsd: number;
  totalCostUsd: number;
  cacheSavingsUsd: number;
  frontierRates: Record<string, FrontierUnitRate>;
  frontierCostUsd: Record<string, number>;
}

type AccountingSource = "per-model" | "engine-wide";

interface LegacyTrackedRow extends TokenTotalRow {
  lastRawPrompt?: number | null;
  lastRawCached?: number | null;
  lastRawOutput?: number | null;
}

interface FleetPeakStats {
  peakDecodeTps: number | null;
  peakPrefillTps: number | null;
  peakDecodeAt: number | null;
  peakPrefillAt: number | null;
}

interface PersistedTokens {
  schemaVersion?: number;
  savedAt: number;
  rows: TokenTotalRow[];
  archivedTotals?: ArchivedTokenTotals;
  modelBaselines?: Record<string, CounterBaseline>;
  engineBaselines?: Record<string, CounterBaseline>;
  engineSources?: Record<string, AccountingSource>;
  // Legacy v3 field retained for backward-compatible load()
  pendingUnattributed?: Record<string, PendingCredit>;
  // v4 per-engine, per-target-model pending aggregate coverage
  pendingAggregateCredits?: Record<string, Record<string, PendingCredit>>;
  // v5 per-engine unassigned pending cached tokens awaiting per-model cached attribution
  deferredCached?: Record<string, number>;
  // v5 strict per-row owning engine base keys (`rowKey -> engBaseKey[]`)
  rowOwners?: Record<string, string[]>;
  // v4 archived debit budgets for pending source rows evicted into archivedTotals
  archivedPendingDebits?: Record<string, ArchivedPendingDebitSlice[]>;
  // v6 persisted UTC daily token/cost/peak rollups (up to 90 most recent days)
  dailyBuckets?: Record<string, DailyTokenBucket>;
  // v6 persisted per-row UTC-day uncached prompt ledger for cross-midnight late-cache reclassification
  dailyUncachedLedger?: Record<string, Record<string, number>>;
  // v6 persisted per-(engBaseKey, sourceModel) UTC-day pending-credit ledger for
  // cross-midnight pending attribution transfers (`unattributed/guessed -> targetModel`)
  dailyPendingLedger?: Record<
    string,
    Record<string, Record<string, DailyPendingEntry>>
  >;
  // v6 persisted per-UTC-day spilled `(backend, model)` keys routed to `overflow`
  dailyOverflowModelKeys?: Record<string, string[]>;
  // v6 persisted flag indicating All-Time totals include pre-v6 undated history
  hasUndatedLegacyTotals?: boolean;
  // v6 persisted all-time fleet aggregate throughput peaks
  fleetPeaks?: FleetPeakStats;
  evictedBaselines?: string[];
  evictedBaselineOverflow?: boolean;
}

export interface TokenStoreOptions {
  filePath?: string;
  readOnly?: boolean;
  getPricingOverrides?: () => PricingRateOverrides | undefined;
}

const SCHEMA_VERSION = 6;
const UNATTRIBUTED_MODEL_NAME = "unattributed (multi-model)";
const SYNTHETIC_MULTI_MODEL_RE = /\s+\(\+\d+\)$/;
const MAX_ROWS = 500;
const MAX_BASELINES = 5000;
const MAX_EVICTED_BASELINE_GUARDS = 50_000;
const MAX_DAILY_BUCKETS = 90;
const MAX_MODELS_PER_DAY = 256;
const MAX_PERF_HISTORY_TIE_KEYS = 256;
const MAX_FLEET_NODE_MULTIPLIER = 64;
const UTC_DATE_KEY_RE = /^\d{4}-\d{2}-\d{2}$/;

function utcDateKey(ts: number): string {
  const d = new Date(Number.isFinite(ts) && ts > 0 ? ts : Date.now());
  const y = d.getUTCFullYear();
  const m = String(d.getUTCMonth() + 1).padStart(2, "0");
  const day = String(d.getUTCDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

function utcDateKeyToMs(dateKey: string): number | null {
  if (!UTC_DATE_KEY_RE.test(dateKey)) return null;
  const ms = Date.parse(`${dateKey}T00:00:00.000Z`);
  return Number.isFinite(ms) ? ms : null;
}

function sanitizePeakDecode(v: unknown): number {
  if (
    typeof v === "number" &&
    Number.isFinite(v) &&
    v > 0 &&
    v <= MAX_PLAUSIBLE_DECODE_TPS
  ) {
    return Math.round(v * 10) / 10;
  }
  return 0;
}

function sanitizePeakPrefill(v: unknown): number {
  if (
    typeof v === "number" &&
    Number.isFinite(v) &&
    v > 0 &&
    v <= MAX_PLAUSIBLE_PREFILL_TPS
  ) {
    return Math.round(v * 10) / 10;
  }
  return 0;
}

function sanitizeNullablePeakDecode(v: unknown): number | null {
  const s = sanitizePeakDecode(v);
  return s > 0 ? s : null;
}

function sanitizeNullablePeakPrefill(v: unknown): number | null {
  const s = sanitizePeakPrefill(v);
  return s > 0 ? s : null;
}

function clampFleetNodeMultiplier(activeNodeCount: number): number {
  if (!Number.isFinite(activeNodeCount)) return 1;
  return Math.max(1, Math.min(Math.floor(activeNodeCount), MAX_FLEET_NODE_MULTIPLIER));
}

function sanitizeFleetPeakDecode(
  v: unknown,
  activeNodeCount = MAX_FLEET_NODE_MULTIPLIER,
): number | null {
  const cap = clampFleetNodeMultiplier(activeNodeCount) * MAX_PLAUSIBLE_DECODE_TPS;
  if (typeof v === "number" && Number.isFinite(v) && v > 0 && v <= cap) {
    return Math.round(v * 10) / 10;
  }
  return null;
}

function sanitizeFleetPeakPrefill(
  v: unknown,
  activeNodeCount = MAX_FLEET_NODE_MULTIPLIER,
): number | null {
  const cap = clampFleetNodeMultiplier(activeNodeCount) * MAX_PLAUSIBLE_PREFILL_TPS;
  if (typeof v === "number" && Number.isFinite(v) && v > 0 && v <= cap) {
    return Math.round(v * 10) / 10;
  }
  return null;
}

function sanitizeOptionalTimestamp(v: unknown): number | null {
  if (typeof v === "number" && Number.isFinite(v) && v > 0) {
    return v;
  }
  return null;
}

function computeModelCostDelta(
  model: string,
  dUncached: number,
  dCached: number,
  dOutput: number,
  overrides?: PricingRateOverrides,
): { costUsd: number; savingsUsd: number } {
  const profile = matchModelPricingProfile(model, overrides);
  const costUsd =
    (dUncached / 1_000_000) * profile.inputPer1M +
    (dCached / 1_000_000) * profile.cachedInputPer1M +
    (dOutput / 1_000_000) * profile.outputPer1M;
  const savingsUsd =
    (dCached / 1_000_000) *
    Math.max(0, profile.inputPer1M - profile.cachedInputPer1M);
  return { costUsd, savingsUsd };
}

function emptyArchivedTotals(): ArchivedTokenTotals {
  return {
    promptTokens: 0,
    uncachedPromptTokens: 0,
    cachedTokens: 0,
    outputTokens: 0,
    archivedRowCount: 0,
    archivedEstimatedCostUsd: 0,
    archivedInputCostUsd: 0,
    archivedCachedInputCostUsd: 0,
    archivedOutputCostUsd: 0,
    archivedCacheSavingsUsd: 0,
    archivedFrontierCostUsd: {},
  };
}

function finiteNonNeg(v: unknown): number {
  return typeof v === "number" && Number.isFinite(v) && v > 0 ? v : 0;
}

function normalizeBackendId(backend: string): EngineSnapshot["backend"] {
  if (backend === "flare") return "hyperflare";
  return isValidEngineBackend(backend) ? backend : "unknown";
}

const VLLM_FAMILY_KEY = "vllm-family";
const VLLM_ID_SEGMENT_RE = /:(?:vllm|kaillm)(?=:|$)/;

function resolveBaselineFamily(backend: EngineSnapshot["backend"]): string {
  // vLLM and kaiLLM share the same vLLM runtime & Prometheus counter epoch.
  // Metadata-only backend flips on the same (nodeId, port) preserve baseline
  // and pending-reconciliation continuity without hiding real counter resets.
  if (backend === "vllm" || backend === "kaillm") {
    return VLLM_FAMILY_KEY;
  }
  return backend;
}

function expandFamilyBackends(familyOrBackend: string): string[] {
  if (familyOrBackend === VLLM_FAMILY_KEY) {
    return ["vllm", "kaillm"];
  }
  return [familyOrBackend];
}

function buildEngineBaseKey(
  nodeId: string,
  engine: Pick<EngineSnapshot, "id" | "port" | "backend">,
): string {
  const family = resolveBaselineFamily(engine.backend);
  const rawId = engine.id || `${nodeId}:${engine.port ?? engine.backend}`;
  const canonicalId =
    family === VLLM_FAMILY_KEY && VLLM_ID_SEGMENT_RE.test(rawId)
      ? rawId.replace(VLLM_ID_SEGMENT_RE, `:${VLLM_FAMILY_KEY}`)
      : rawId;
  return `${nodeId}::${canonicalId}::${family}`;
}

function normalizeBaselineKey(key: string): { key: string; migrated: boolean } {
  const parts = key.split("::");
  // Both modelBaselines (`nodeId::engineId::family::model`) and
  // engineBaselines (`nodeId::engineId::family`) store backend/family at index 2.
  if (parts.length >= 3) {
    let migrated = false;
    if (parts[2] === "flare") {
      parts[2] = "hyperflare";
      migrated = true;
    } else if (parts[2] === "vllm" || parts[2] === "kaillm") {
      if (VLLM_ID_SEGMENT_RE.test(parts[1])) {
        parts[1] = parts[1].replace(VLLM_ID_SEGMENT_RE, `:${VLLM_FAMILY_KEY}`);
      }
      parts[2] = VLLM_FAMILY_KEY;
      migrated = true;
    }
    if (migrated) {
      return { key: parts.join("::"), migrated: true };
    }
  }
  return { key, migrated: false };
}

function readCachedMetricSource(engine: EngineSnapshot): string | null {
  const raw = engine.extra?.cachedMetricSource;
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  return trimmed.length > 0 ? trimmed : null;
}

function readTokenCounterSource(engine: EngineSnapshot): string | null {
  if (
    typeof engine.tokenCounterSource === "string" &&
    engine.tokenCounterSource.trim().length > 0
  ) {
    return engine.tokenCounterSource.trim();
  }
  if (engine.backend === "llama.cpp") {
    if (engine.extra?.telemetrySource === "slots-fallback") {
      return "slots";
    }
    if (
      engine.promptTokensTotal !== null ||
      engine.outputTokensTotal !== null
    ) {
      return "prometheus";
    }
  }
  return null;
}

function readTokenCounterEpochId(engine: EngineSnapshot): string | null {
  if (
    typeof engine.tokenCounterEpochId === "string" &&
    engine.tokenCounterEpochId.trim().length > 0
  ) {
    return engine.tokenCounterEpochId.trim();
  }
  return null;
}

function readTokenCounterSources(
  engine: EngineSnapshot,
): EngineTokenCounterSources | undefined {
  const raw = engine.tokenCounterSources;
  if (!raw || typeof raw !== "object") return undefined;
  const out: EngineTokenCounterSources = {};
  if (typeof raw.prompt === "string" && raw.prompt.trim()) {
    out.prompt = raw.prompt.trim();
  }
  if (typeof raw.cached === "string" && raw.cached.trim()) {
    out.cached = raw.cached.trim();
  }
  if (typeof raw.output === "string" && raw.output.trim()) {
    out.output = raw.output.trim();
  }
  return Object.keys(out).length > 0 ? out : undefined;
}

function sanitizePerfHistoryBaseline(raw: unknown): PerfHistoryBaseline | undefined {
  if (!raw || typeof raw !== "object") return undefined;
  const obj = raw as Record<string, unknown>;
  const lastUnixMs =
    typeof obj.lastUnixMs === "number" &&
    Number.isFinite(obj.lastUnixMs) &&
    obj.lastUnixMs >= -1
      ? Math.round(obj.lastUnixMs)
      : null;
  if (lastUnixMs === null) return undefined;
  const tieCountsAtWatermark: Record<string, number> = {};
  if (
    obj.tieCountsAtWatermark &&
    typeof obj.tieCountsAtWatermark === "object"
  ) {
    let n = 0;
    for (const [k, v] of Object.entries(
      obj.tieCountsAtWatermark as Record<string, unknown>,
    )) {
      if (n >= MAX_PERF_HISTORY_TIE_KEYS) break;
      if (typeof k === "string" && k.length > 0) {
        const count = Math.max(0, Math.round(finiteNonNeg(v)));
        if (count > 0) {
          tieCountsAtWatermark[k] = count;
          n++;
        }
      }
    }
  }
  return {
    lastUnixMs,
    tieCountsAtWatermark,
    cumulativePrompt: Math.max(0, Math.round(finiteNonNeg(obj.cumulativePrompt))),
    cumulativeCached: Math.max(0, Math.round(finiteNonNeg(obj.cumulativeCached))),
    cumulativeOutput: Math.max(0, Math.round(finiteNonNeg(obj.cumulativeOutput))),
    hasCached: obj.hasCached === true,
  };
}

function sanitizeSourceBaselines(
  raw: unknown,
): Record<string, SourceCounterState> | undefined {
  if (!raw || typeof raw !== "object") return undefined;
  const out: Record<string, SourceCounterState> = {};
  for (const [src, entry] of Object.entries(raw as Record<string, unknown>)) {
    if (!src || !entry || typeof entry !== "object") continue;
    const obj = entry as Record<string, unknown>;
    const epochId =
      typeof obj.epochId === "string" && obj.epochId.trim().length > 0
        ? obj.epochId.trim()
        : undefined;
    const bridgeOverlapPrompt = Math.max(
      0,
      Math.round(finiteNonNeg(obj.bridgeOverlapPrompt)),
    );
    const bridgeOverlapCached = Math.max(
      0,
      Math.round(finiteNonNeg(obj.bridgeOverlapCached)),
    );
    const bridgeOverlapOutput = Math.max(
      0,
      Math.round(finiteNonNeg(obj.bridgeOverlapOutput)),
    );
    out[src] = {
      prompt: sanitizeCounter(obj.prompt as number | null | undefined),
      cached: sanitizeCounter(obj.cached as number | null | undefined),
      output: sanitizeCounter(obj.output as number | null | undefined),
      ...(epochId ? { epochId } : {}),
      ...(bridgeOverlapPrompt > 0 ? { bridgeOverlapPrompt } : {}),
      ...(bridgeOverlapCached > 0 ? { bridgeOverlapCached } : {}),
      ...(bridgeOverlapOutput > 0 ? { bridgeOverlapOutput } : {}),
    };
  }
  return Object.keys(out).length > 0 ? out : undefined;
}

function sanitizeCounterSources(
  raw: unknown,
): EngineTokenCounterSources | undefined {
  if (!raw || typeof raw !== "object") return undefined;
  const obj = raw as Record<string, unknown>;
  const out: EngineTokenCounterSources = {};
  if (typeof obj.prompt === "string" && obj.prompt.trim()) {
    out.prompt = obj.prompt.trim();
  }
  if (typeof obj.cached === "string" && obj.cached.trim()) {
    out.cached = obj.cached.trim();
  }
  if (typeof obj.output === "string" && obj.output.trim()) {
    out.output = obj.output.trim();
  }
  return Object.keys(out).length > 0 ? out : undefined;
}

function cloneCounterBaseline(b: CounterBaseline): CounterBaseline {
  return {
    prompt: b.prompt,
    cached: b.cached,
    output: b.output,
    ...(b.lastModel ? { lastModel: b.lastModel } : {}),
    ...(b.cachedMetricSource ? { cachedMetricSource: b.cachedMetricSource } : {}),
    ...(b.counterSource ? { counterSource: b.counterSource } : {}),
    ...(b.counterSources ? { counterSources: { ...b.counterSources } } : {}),
    ...(b.sourceBaselines
      ? {
          sourceBaselines: Object.fromEntries(
            Object.entries(b.sourceBaselines).map(([k, v]) => [k, { ...v }]),
          ),
        }
      : {}),
    ...(b.perfHistory
      ? {
          perfHistory: {
            ...b.perfHistory,
            tieCountsAtWatermark: { ...b.perfHistory.tieCountsAtWatermark },
          },
        }
      : {}),
    lastSeenTs: b.lastSeenTs,
  };
}

function buildPerfHistoryTieKey(ev: LucePerfHistoryEvent): string {
  if (typeof ev.eventId === "string" && ev.eventId.trim().length > 0) {
    return `id:${ev.eventId.trim()}`;
  }
  return `tok:${ev.promptTokens}:${ev.outputTokens}:${ev.cachedTokens ?? ""}`;
}

function dedupePerfHistoryEvents(
  events: readonly LucePerfHistoryEvent[],
  prevWatermark: number,
  prevTieCounts: Record<string, number>,
): {
  sawNew: boolean;
  addedPrompt: number;
  addedOutput: number;
  addedCached: number;
  sawCached: boolean;
  nextWatermark: number;
  nextTieCounts: Record<string, number>;
} {
  let maxMs = -1;
  for (const ev of events) {
    if (
      ev &&
      typeof ev.unixMs === "number" &&
      Number.isFinite(ev.unixMs) &&
      ev.unixMs >= 0 &&
      ev.unixMs > maxMs
    ) {
      maxMs = Math.round(ev.unixMs);
    }
  }
  if (maxMs < 0 || maxMs < prevWatermark) {
    return {
      sawNew: false,
      addedPrompt: 0,
      addedOutput: 0,
      addedCached: 0,
      sawCached: false,
      nextWatermark: prevWatermark,
      nextTieCounts: { ...prevTieCounts },
    };
  }

  let sawNew = false;
  let addedPrompt = 0;
  let addedOutput = 0;
  let addedCached = 0;
  let sawCached = false;

  const seenAtPrevWatermark: Record<string, number> = {};
  const countsAtMaxMs: Record<string, number> = {};
  let maxKeyCount = 0;

  for (const ev of events) {
    if (
      !ev ||
      typeof ev.unixMs !== "number" ||
      !Number.isFinite(ev.unixMs) ||
      ev.unixMs < 0
    ) {
      continue;
    }
    const unixMs = Math.round(ev.unixMs);
    const promptTokens = Math.max(0, Math.round(finiteNonNeg(ev.promptTokens)));
    const outputTokens = Math.max(0, Math.round(finiteNonNeg(ev.outputTokens)));
    const cachedTokens =
      typeof ev.cachedTokens === "number" &&
      Number.isFinite(ev.cachedTokens) &&
      ev.cachedTokens >= 0
        ? Math.round(ev.cachedTokens)
        : null;
    const normEv: LucePerfHistoryEvent = {
      unixMs,
      promptTokens,
      outputTokens,
      cachedTokens,
      ...(typeof ev.eventId === "string" && ev.eventId.trim()
        ? { eventId: ev.eventId.trim() }
        : {}),
    };
    const tieKey = buildPerfHistoryTieKey(normEv);

    if (unixMs === maxMs) {
      if (
        countsAtMaxMs[tieKey] !== undefined ||
        maxKeyCount < MAX_PERF_HISTORY_TIE_KEYS
      ) {
        if (countsAtMaxMs[tieKey] === undefined) maxKeyCount++;
        countsAtMaxMs[tieKey] = (countsAtMaxMs[tieKey] ?? 0) + 1;
      }
    }

    if (unixMs < prevWatermark) continue;

    if (unixMs === prevWatermark) {
      const seenCount = (seenAtPrevWatermark[tieKey] ?? 0) + 1;
      seenAtPrevWatermark[tieKey] = seenCount;
      const alreadyCounted = prevTieCounts[tieKey] ?? 0;
      if (seenCount <= alreadyCounted) continue;
    }

    sawNew = true;
    if (promptTokens > 0) addedPrompt += promptTokens;
    if (outputTokens > 0) addedOutput += outputTokens;
    if (cachedTokens !== null) {
      addedCached += cachedTokens;
      sawCached = true;
    }
  }

  let nextWatermark = prevWatermark;
  let nextTieCounts: Record<string, number>;
  if (maxMs > prevWatermark) {
    nextWatermark = maxMs;
    nextTieCounts = countsAtMaxMs;
  } else {
    nextTieCounts = { ...prevTieCounts };
    let totalKeys = Object.keys(nextTieCounts).length;
    for (const [k, count] of Object.entries(countsAtMaxMs)) {
      if (nextTieCounts[k] !== undefined) {
        nextTieCounts[k] = Math.max(nextTieCounts[k], count);
      } else if (totalKeys < MAX_PERF_HISTORY_TIE_KEYS) {
        nextTieCounts[k] = count;
        totalKeys++;
      }
    }
  }

  return {
    sawNew,
    addedPrompt,
    addedOutput,
    addedCached,
    sawCached,
    nextWatermark,
    nextTieCounts,
  };
}

function sanitizeDailyOverflow(raw: unknown): DailyTokenOverflowStats | undefined {
  if (!raw || typeof raw !== "object") return undefined;
  const obj = raw as Record<string, unknown>;
  const modelCount = Math.max(0, Math.round(finiteNonNeg(obj.modelCount)));
  const promptTokens = Math.max(0, Math.round(finiteNonNeg(obj.promptTokens)));
  const cachedTokens = Math.max(0, Math.round(finiteNonNeg(obj.cachedTokens)));
  const uncachedPromptTokens =
    typeof obj.uncachedPromptTokens === "number" &&
    Number.isFinite(obj.uncachedPromptTokens) &&
    obj.uncachedPromptTokens >= 0
      ? Math.round(obj.uncachedPromptTokens)
      : Math.max(0, promptTokens - cachedTokens);
  const outputTokens = Math.max(0, Math.round(finiteNonNeg(obj.outputTokens)));
  const estimatedCostUsd = finiteNonNeg(obj.estimatedCostUsd);
  const cacheSavingsUsd = finiteNonNeg(obj.cacheSavingsUsd);
  if (
    modelCount === 0 &&
    promptTokens === 0 &&
    uncachedPromptTokens === 0 &&
    cachedTokens === 0 &&
    outputTokens === 0 &&
    estimatedCostUsd === 0 &&
    cacheSavingsUsd === 0
  ) {
    return undefined;
  }
  const inputCostUsd =
    typeof obj.inputCostUsd === "number" &&
    Number.isFinite(obj.inputCostUsd) &&
    obj.inputCostUsd >= 0
      ? obj.inputCostUsd
      : undefined;
  const cachedInputCostUsd =
    typeof obj.cachedInputCostUsd === "number" &&
    Number.isFinite(obj.cachedInputCostUsd) &&
    obj.cachedInputCostUsd >= 0
      ? obj.cachedInputCostUsd
      : undefined;
  const outputCostUsd =
    typeof obj.outputCostUsd === "number" &&
    Number.isFinite(obj.outputCostUsd) &&
    obj.outputCostUsd >= 0
      ? obj.outputCostUsd
      : undefined;
  return {
    modelCount: Math.max(1, modelCount),
    promptTokens,
    uncachedPromptTokens,
    cachedTokens,
    outputTokens,
    estimatedCostUsd,
    cacheSavingsUsd,
    ...(inputCostUsd !== undefined ? { inputCostUsd } : {}),
    ...(cachedInputCostUsd !== undefined ? { cachedInputCostUsd } : {}),
    ...(outputCostUsd !== undefined ? { outputCostUsd } : {}),
  };
}

function buildDailyModelKey(
  backend: EngineSnapshot["backend"] | undefined,
  model: string,
): string {
  return `${backend ?? ""}::${model}`;
}

function normalizeDailyModelKey(rawKey: string): { key: string; migrated: boolean } {
  const sep = rawKey.indexOf("::");
  if (sep < 0) return { key: rawKey, migrated: false };
  const rawBackend = rawKey.slice(0, sep);
  if (rawBackend === "flare") {
    return { key: `hyperflare::${rawKey.slice(sep + 2)}`, migrated: true };
  }
  return { key: rawKey, migrated: false };
}

function foldModelsIntoOverflow(
  bucket: DailyTokenBucket,
  evicted: DailyTokenModelStats[],
  spilledKeys?: Set<string>,
  overrides?: PricingRateOverrides,
): void {
  if (evicted.length === 0) return;
  const ov: DailyTokenOverflowStats = bucket.overflow ?? {
    modelCount: 0,
    promptTokens: 0,
    uncachedPromptTokens: 0,
    cachedTokens: 0,
    outputTokens: 0,
    estimatedCostUsd: 0,
    cacheSavingsUsd: 0,
    inputCostUsd: 0,
    cachedInputCostUsd: 0,
    outputCostUsd: 0,
  };
  for (const m of evicted) {
    const key = buildDailyModelKey(m.backend, m.model);
    if (!spilledKeys) {
      ov.modelCount += 1;
    } else if (!spilledKeys.has(key)) {
      spilledKeys.add(key);
      ov.modelCount += 1;
    }
    ov.promptTokens += m.promptTokens;
    ov.uncachedPromptTokens += m.uncachedPromptTokens;
    ov.cachedTokens += m.cachedTokens;
    ov.outputTokens += m.outputTokens;
    ov.estimatedCostUsd += m.estimatedCostUsd;
    ov.cacheSavingsUsd += m.cacheSavingsUsd;
    const profile = matchModelPricingProfile(m.model, overrides);
    ov.inputCostUsd =
      (ov.inputCostUsd ?? 0) +
      (m.uncachedPromptTokens / 1_000_000) * profile.inputPer1M;
    ov.cachedInputCostUsd =
      (ov.cachedInputCostUsd ?? 0) +
      (m.cachedTokens / 1_000_000) * profile.cachedInputPer1M;
    ov.outputCostUsd =
      (ov.outputCostUsd ?? 0) +
      (m.outputTokens / 1_000_000) * profile.outputPer1M;
  }
  bucket.overflow = ov;
}

function mergeBaseline(
  target: Map<string, CounterBaseline>,
  key: string,
  incoming: CounterBaseline,
): void {
  const existing = target.get(key);
  if (!existing || incoming.lastSeenTs >= existing.lastSeenTs) {
    target.set(key, incoming);
  }
}

function sanitizeCounter(v: number | null | undefined): number | null {
  if (typeof v !== "number" || !Number.isFinite(v) || v < 0) return null;
  return v;
}

function maxNullable(a: number | null, b: number | null): number | null {
  if (a === null) return b;
  if (b === null) return a;
  return Math.max(a, b);
}

function computeDelta(
  currentRaw: number | null,
  prevRaw: number | null,
): { delta: number; nextBaseline: number | null; reset: boolean } {
  if (currentRaw === null) {
    return { delta: 0, nextBaseline: prevRaw, reset: false };
  }
  if (prevRaw === null) {
    return {
      delta: Math.round(currentRaw),
      nextBaseline: currentRaw,
      reset: false,
    };
  }
  if (currentRaw === 0 && prevRaw > 0) {
    // Guard against transient 0 scrapes while still detecting real restarts when
    // the next non-zero sample arrives (< prevRaw).
    return { delta: 0, nextBaseline: prevRaw, reset: false };
  }
  if (currentRaw >= prevRaw) {
    return {
      delta: Math.round(currentRaw - prevRaw),
      nextBaseline: currentRaw,
      reset: false,
    };
  }
  return {
    delta: Math.round(currentRaw),
    nextBaseline: currentRaw,
    reset: true,
  };
}

function computeResetDelta(currentRaw: number | null): {
  delta: number;
  nextBaseline: number | null;
  reset: boolean;
} {
  if (currentRaw === null) {
    return { delta: 0, nextBaseline: null, reset: true };
  }
  return {
    delta: Math.round(currentRaw),
    nextBaseline: currentRaw,
    reset: true,
  };
}

function resolvePromptIncludesCached(engine: EngineSnapshot): boolean {
  if (typeof engine.promptIncludesCached === "boolean") {
    return engine.promptIncludesCached;
  }
  // Hyperflare reports uncached prompt tokens separately from cached prefix tokens
  if (engine.backend === "hyperflare") {
    return false;
  }
  return true;
}

/**
 * Canonicalize raw prompt and cached deltas into `(promptDelta, uncachedPromptDelta, cachedDelta)`.
 *
 * When `promptIncludesCached === true` and a cached counter arrives late (e.g. prompt advances
 * `100 -> 110` while cached jumps `null/0 -> 50`), `promptDelta` stays `+10` and
 * `uncachedPromptDelta` is negative (`-40`), instructing `applyRowDelta` to reclassify
 * previously uncached prompt tokens as cached without inflating total prompt tokens.
 */
function canonicalizeDeltas(
  rawPromptDelta: number,
  rawCachedDelta: number,
  promptIncludesCached: boolean,
): {
  promptDelta: number;
  uncachedPromptDelta: number;
  cachedDelta: number;
} {
  const cachedDelta = Math.max(0, rawCachedDelta);
  const promptBase = Math.max(0, rawPromptDelta);
  if (!promptIncludesCached) {
    const uncachedPromptDelta = promptBase;
    return {
      promptDelta: uncachedPromptDelta + cachedDelta,
      uncachedPromptDelta,
      cachedDelta,
    };
  }
  const uncachedPromptDelta = promptBase - cachedDelta;
  return {
    promptDelta: promptBase,
    uncachedPromptDelta,
    cachedDelta,
  };
}

/**
 * Distribute an integer `totalDelta` across `weights` preserving the exact integer sum.
 */
function distributeIntegerDelta(totalDelta: number, weights: number[]): number[] {
  const n = weights.length;
  if (n === 0) return [];
  if (totalDelta <= 0) return new Array<number>(n).fill(0);
  if (n === 1) return [totalDelta];

  const sumW = weights.reduce((acc, w) => acc + (w > 0 ? w : 0), 0);
  if (sumW <= 0) {
    const out = new Array<number>(n).fill(0);
    out[0] = totalDelta;
    return out;
  }

  const shares = weights.map((w) => (w > 0 ? (totalDelta * w) / sumW : 0));
  const floored = shares.map((s) => Math.floor(s));
  let remainder = totalDelta - floored.reduce((a, b) => a + b, 0);
  const order = shares
    .map((s, idx) => ({ idx, frac: s - floored[idx] }))
    .sort((a, b) => b.frac - a.frac);
  for (let i = 0; i < remainder && i < order.length; i++) {
    floored[order[i].idx] += 1;
  }
  return floored;
}

type MetricDimension = "prompt" | "uncached" | "cached" | "output";

interface ReconcileModelInput {
  cur: number | null;
  prev: number | null;
  hasBaseline: boolean;
  evictedReseed: boolean;
  ownPending: number;
}

interface ReconcileMetricResult {
  /** Net tokens to add to each model's row (excludes selfAbsorbedDeltas). */
  modelDeltas: number[];
  /** Tokens absorbed from each model's OWN pending aggregate credit (already in row). */
  selfAbsorbedDeltas: number[];
  unattributedDelta: number;
  /** Tokens reclassified from OTHER pending targets (UNATTRIBUTED first, then other models). */
  reclassifiedDelta: number;
  nextModelBaselines: Array<number | null>;
  nextEngineBaseline: number | null;
  reset: boolean;
  clearPending: boolean;
}

interface AllocatedDimensionResult {
  modelDeltas: number[];
  selfAbsorbedDeltas: number[];
  unattributedDelta: number;
  reclassifiedDelta: number;
}

function allocateAuthoritativeDimension(
  knownDeltas: number[],
  coldWeights: number[],
  ownPending: number[],
  totalPending: number,
  aggregateDelta: number,
  reset: boolean,
): AllocatedDimensionResult {
  const n = knownDeltas.length;
  const pending =
    Number.isFinite(totalPending) && totalPending > 0
      ? Math.round(totalPending)
      : 0;
  const selfAbsorbedDeltas = new Array<number>(n).fill(0);
  const remKnown = new Array<number>(n).fill(0);
  const remCold = new Array<number>(n).fill(0);
  let sumSelfAbsorbed = 0;

  if (!reset) {
    for (let i = 0; i < n; i++) {
      const ownPend =
        Number.isFinite(ownPending[i]) && ownPending[i] > 0
          ? Math.round(ownPending[i])
          : 0;
      const rawD = knownDeltas[i] + coldWeights[i];
      const absorbed = Math.min(rawD, ownPend);
      selfAbsorbedDeltas[i] = absorbed;
      sumSelfAbsorbed += absorbed;
      if (knownDeltas[i] > 0) {
        remKnown[i] = Math.max(0, knownDeltas[i] - absorbed);
      } else if (coldWeights[i] > 0) {
        remCold[i] = Math.max(0, coldWeights[i] - absorbed);
      }
    }
  } else {
    for (let i = 0; i < n; i++) {
      remKnown[i] = knownDeltas[i];
      remCold[i] = coldWeights[i];
    }
  }

  const pendingRem = reset ? 0 : Math.max(0, pending - sumSelfAbsorbed);
  const sumRemKnown = remKnown.reduce((a, b) => a + b, 0);
  const sumRemCold = remCold.reduce((a, b) => a + b, 0);
  const knownBudgetFromAgg = Math.min(aggregateDelta, sumRemKnown);
  const aggAfterKnown = aggregateDelta - knownBudgetFromAgg;
  const coldBudgetFromAgg = Math.min(aggAfterKnown, sumRemCold);
  const unattributedDelta = Math.max(0, aggAfterKnown - coldBudgetFromAgg);

  let reclassKnown = 0;
  let reclassCold = 0;
  if (!reset && unattributedDelta === 0 && pendingRem > 0) {
    reclassKnown = Math.min(sumRemKnown - knownBudgetFromAgg, pendingRem);
    const pendingAfterKnown = pendingRem - reclassKnown;
    reclassCold = Math.min(sumRemCold - coldBudgetFromAgg, pendingAfterKnown);
  }

  const knownTotal = knownBudgetFromAgg + reclassKnown;
  const coldTotal = coldBudgetFromAgg + reclassCold;
  const knownShares =
    knownTotal >= sumRemKnown
      ? remKnown
      : distributeIntegerDelta(knownTotal, remKnown);
  const coldShares =
    coldTotal >= sumRemCold
      ? remCold
      : distributeIntegerDelta(coldTotal, remCold);

  const modelDeltas = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    modelDeltas[i] = knownShares[i] + coldShares[i];
  }

  return {
    modelDeltas,
    selfAbsorbedDeltas,
    unattributedDelta,
    reclassifiedDelta: reclassKnown + reclassCold,
  };
}

function allocatePerModelOnlyDimension(
  knownDeltas: number[],
  coldWeights: number[],
  ownPending: number[],
  totalPending: number,
  prevEng: number | null,
  prevSource: AccountingSource | undefined,
  newKnownTotal: number,
  anyKnownReset: boolean,
): AllocatedDimensionResult & {
  nextEngineBaseline: number | null;
  clearPending: boolean;
} {
  const n = knownDeltas.length;
  const pending =
    Number.isFinite(totalPending) && totalPending > 0
      ? Math.round(totalPending)
      : 0;

  if (anyKnownReset) {
    return {
      modelDeltas: knownDeltas.map((d, i) => d + coldWeights[i]),
      selfAbsorbedDeltas: new Array<number>(n).fill(0),
      unattributedDelta: 0,
      reclassifiedDelta: 0,
      nextEngineBaseline: newKnownTotal,
      clearPending: prevEng === null || newKnownTotal < prevEng,
    };
  }

  const selfAbsorbedDeltas = new Array<number>(n).fill(0);
  const remKnown = new Array<number>(n).fill(0);
  const remCold = new Array<number>(n).fill(0);
  let sumSelfAbsorbed = 0;
  for (let i = 0; i < n; i++) {
    const ownPend =
      Number.isFinite(ownPending[i]) && ownPending[i] > 0
        ? Math.round(ownPending[i])
        : 0;
    const rawD = knownDeltas[i] + coldWeights[i];
    const absorbed = Math.min(rawD, ownPend);
    selfAbsorbedDeltas[i] = absorbed;
    sumSelfAbsorbed += absorbed;
    if (knownDeltas[i] > 0) {
      remKnown[i] = Math.max(0, knownDeltas[i] - absorbed);
    } else if (coldWeights[i] > 0) {
      remCold[i] = Math.max(0, coldWeights[i] - absorbed);
    }
  }

  const pendingRem = Math.max(0, pending - sumSelfAbsorbed);
  const sumRemKnown = remKnown.reduce((a, b) => a + b, 0);
  const sumRemCold = remCold.reduce((a, b) => a + b, 0);

  const transitioningFromEngineWide =
    prevSource === "engine-wide" && prevEng !== null;
  const hasColdModels = coldWeights.some((w) => w > 0);

  if (prevEng !== null && (transitioningFromEngineWide || hasColdModels)) {
    const aggregateDelta = Math.max(0, Math.round(newKnownTotal - prevEng));
    const knownBudgetFromAgg = Math.min(aggregateDelta, sumRemKnown);
    const aggAfterKnown = aggregateDelta - knownBudgetFromAgg;
    const coldBudgetFromAgg = Math.min(aggAfterKnown, sumRemCold);

    const reclassKnown = Math.min(sumRemKnown - knownBudgetFromAgg, pendingRem);
    const pendingAfterKnown = pendingRem - reclassKnown;
    const reclassCold = Math.min(
      sumRemCold - coldBudgetFromAgg,
      pendingAfterKnown,
    );

    const knownTotal = knownBudgetFromAgg + reclassKnown;
    const coldTotal = coldBudgetFromAgg + reclassCold;
    const knownShares =
      knownTotal >= sumRemKnown
        ? remKnown
        : distributeIntegerDelta(knownTotal, remKnown);
    const coldShares =
      coldTotal >= sumRemCold
        ? remCold
        : distributeIntegerDelta(coldTotal, remCold);

    const modelDeltas = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      modelDeltas[i] = knownShares[i] + coldShares[i];
    }

    return {
      modelDeltas,
      selfAbsorbedDeltas,
      unattributedDelta: 0,
      reclassifiedDelta: reclassKnown + reclassCold,
      nextEngineBaseline: Math.max(prevEng, newKnownTotal),
      clearPending: false,
    };
  }

  const modelDeltas = remKnown.map((d, i) => d + remCold[i]);
  const totalRemDelta = sumRemKnown + sumRemCold;
  const reclassifiedDelta = Math.min(totalRemDelta, pendingRem);
  return {
    modelDeltas,
    selfAbsorbedDeltas,
    unattributedDelta: 0,
    reclassifiedDelta,
    nextEngineBaseline: maxNullable(prevEng, newKnownTotal),
    clearPending: false,
  };
}

/**
 * Reconcile per-model cumulative counters against the same-scope engine-wide aggregate
 * counter for a single independent monotonic metric dimension (`prompt`, `uncached`,
 * `cached`, or `output`).
 */
function reconcileMetricDimension(
  inputs: ReconcileModelInput[],
  engRaw: number | null,
  prevEng: number | null,
  prevSource: AccountingSource | undefined,
  knownOmittedSum: number,
  totalPending = 0,
  forceReset = false,
): ReconcileMetricResult {
  const n = inputs.length;
  let sumPm: number | null = null;
  for (const inp of inputs) {
    if (inp.cur !== null) {
      sumPm = (sumPm ?? 0) + inp.cur;
    }
  }

  // Treat an engine-wide 0 as unreported/absent when per-model counters are strictly positive
  // (e.g. engine exposes per-model cached tokens while engine-wide cached stays 0).
  const hasAuthoritativeEng =
    engRaw !== null && !(engRaw === 0 && sumPm !== null && sumPm > 0);

  if (forceReset) {
    if (hasAuthoritativeEng) {
      const effectiveAgg = maxNullable(engRaw, sumPm);
      const aggregateDelta =
        effectiveAgg !== null ? Math.round(effectiveAgg) : 0;
      const knownDeltas = new Array<number>(n).fill(0);
      const coldWeights = inputs.map((inp) =>
        inp.cur !== null ? Math.round(inp.cur) : 0,
      );
      const nextModelBaselines = inputs.map((inp) => inp.cur);
      const alloc = allocateAuthoritativeDimension(
        knownDeltas,
        coldWeights,
        new Array<number>(n).fill(0),
        0,
        aggregateDelta,
        true,
      );
      return {
        ...alloc,
        nextModelBaselines,
        nextEngineBaseline: effectiveAgg,
        reset: true,
        clearPending: true,
      };
    }
    if (sumPm === null) {
      return {
        modelDeltas: new Array<number>(n).fill(0),
        selfAbsorbedDeltas: new Array<number>(n).fill(0),
        unattributedDelta: 0,
        reclassifiedDelta: 0,
        nextModelBaselines: new Array<number | null>(n).fill(null),
        nextEngineBaseline: null,
        reset: true,
        clearPending: true,
      };
    }
    return {
      modelDeltas: inputs.map((inp) =>
        inp.cur !== null ? Math.round(inp.cur) : 0,
      ),
      selfAbsorbedDeltas: new Array<number>(n).fill(0),
      unattributedDelta: 0,
      reclassifiedDelta: 0,
      nextModelBaselines: inputs.map((inp) => inp.cur),
      nextEngineBaseline: sumPm,
      reset: true,
      clearPending: true,
    };
  }

  if (hasAuthoritativeEng) {
    const effectiveAgg = maxNullable(engRaw, sumPm);
    const agg = computeDelta(effectiveAgg, prevEng);
    const reset = agg.reset;
    const aggregateDelta = agg.delta;

    const knownDeltas = new Array<number>(n).fill(0);
    const coldWeights = new Array<number>(n).fill(0);
    const nextModelBaselines = new Array<number | null>(n).fill(null);

    for (let i = 0; i < n; i++) {
      const inp = inputs[i];
      if (inp.evictedReseed && !reset) {
        nextModelBaselines[i] = inp.cur;
      } else if (reset) {
        coldWeights[i] = inp.cur !== null ? Math.round(inp.cur) : 0;
        nextModelBaselines[i] = inp.cur;
      } else if (inp.hasBaseline) {
        const md = computeDelta(inp.cur, inp.prev);
        if (md.reset && md.delta > aggregateDelta) {
          // A single model cannot have reset and produced more tokens than the entire
          // non-resetting engine produced in this poll — preserve its prior baseline.
          knownDeltas[i] = 0;
          nextModelBaselines[i] = inp.prev;
        } else {
          knownDeltas[i] = md.delta;
          nextModelBaselines[i] = md.nextBaseline;
        }
      } else {
        coldWeights[i] = inp.cur !== null ? Math.round(inp.cur) : 0;
        nextModelBaselines[i] = inp.cur;
      }
    }

    const alloc = allocateAuthoritativeDimension(
      knownDeltas,
      coldWeights,
      inputs.map((inp) => inp.ownPending),
      totalPending,
      aggregateDelta,
      reset,
    );

    return {
      ...alloc,
      nextModelBaselines,
      nextEngineBaseline: agg.nextBaseline,
      reset,
      clearPending: reset,
    };
  }

  // No authoritative engine-wide counter available: reconcile strictly via preserved
  // per-model baselines + omitted models' baseline sum + persisted pending aggregate credits.
  if (sumPm === null) {
    return {
      modelDeltas: new Array<number>(n).fill(0),
      selfAbsorbedDeltas: new Array<number>(n).fill(0),
      unattributedDelta: 0,
      reclassifiedDelta: 0,
      nextModelBaselines: inputs.map((inp) => inp.prev),
      nextEngineBaseline: prevEng,
      reset: false,
      clearPending: false,
    };
  }

  const knownDeltas = new Array<number>(n).fill(0);
  const coldWeights = new Array<number>(n).fill(0);
  const nextModelBaselines = new Array<number | null>(n).fill(null);
  let anyKnownReset = false;
  let anyKnownSurvived = false;

  for (let i = 0; i < n; i++) {
    const inp = inputs[i];
    if (inp.evictedReseed) {
      nextModelBaselines[i] = inp.cur;
    } else if (inp.hasBaseline) {
      const md = computeDelta(inp.cur, inp.prev);
      knownDeltas[i] = md.delta;
      nextModelBaselines[i] = md.nextBaseline;
      if (md.reset) {
        anyKnownReset = true;
      } else if (
        inp.prev !== null &&
        inp.prev > 0 &&
        inp.cur !== null &&
        inp.cur > 0
      ) {
        anyKnownSurvived = true;
      }
    } else {
      coldWeights[i] = inp.cur !== null ? Math.round(inp.cur) : 0;
      nextModelBaselines[i] = inp.cur;
    }
  }

  const fullEngineReset =
    anyKnownReset && !anyKnownSurvived && knownOmittedSum === 0;
  if (fullEngineReset) {
    return {
      modelDeltas: inputs.map((inp) =>
        inp.cur !== null ? Math.round(inp.cur) : 0,
      ),
      selfAbsorbedDeltas: new Array<number>(n).fill(0),
      unattributedDelta: 0,
      reclassifiedDelta: 0,
      nextModelBaselines: inputs.map((inp) => inp.cur),
      nextEngineBaseline: sumPm,
      reset: true,
      clearPending: true,
    };
  }

  const newKnownTotal =
    nextModelBaselines.reduce<number>(
      (acc, v) => acc + (v !== null ? v : 0),
      0,
    ) + knownOmittedSum;

  const alloc = allocatePerModelOnlyDimension(
    knownDeltas,
    coldWeights,
    inputs.map((inp) => inp.ownPending),
    totalPending,
    prevEng,
    prevSource,
    newKnownTotal,
    anyKnownReset,
  );

  return {
    modelDeltas: alloc.modelDeltas,
    selfAbsorbedDeltas: alloc.selfAbsorbedDeltas,
    unattributedDelta: alloc.unattributedDelta,
    reclassifiedDelta: alloc.reclassifiedDelta,
    nextModelBaselines,
    nextEngineBaseline: alloc.nextEngineBaseline,
    reset: false,
    clearPending: alloc.clearPending,
  };
}

function slicesHaveEqualRates(
  a: ArchivedPendingDebitSlice,
  b: ArchivedPendingDebitSlice,
): boolean {
  if (
    a.inputPer1M !== b.inputPer1M ||
    a.cachedInputPer1M !== b.cachedInputPer1M ||
    a.outputPer1M !== b.outputPer1M
  ) {
    return false;
  }
  const aKeys = Object.keys(a.frontierRates);
  const bKeys = Object.keys(b.frontierRates);
  if (aKeys.length !== bKeys.length) return false;
  for (const k of aKeys) {
    const ar = a.frontierRates[k];
    const br = b.frontierRates[k];
    if (!br) return false;
    if (
      ar.inputPer1M !== br.inputPer1M ||
      ar.cachedInputPer1M !== br.cachedInputPer1M ||
      ar.outputPer1M !== br.outputPer1M
    ) {
      return false;
    }
  }
  return true;
}

function mergeArchivedPendingSlice(
  slices: ArchivedPendingDebitSlice[],
  incoming: ArchivedPendingDebitSlice,
): boolean {
  for (const existing of slices) {
    if (!slicesHaveEqualRates(existing, incoming)) continue;
    existing.prompt += incoming.prompt;
    existing.uncached += incoming.uncached;
    existing.cached += incoming.cached;
    existing.output += incoming.output;
    existing.archivedRows += incoming.archivedRows;
    existing.inputCostUsd += incoming.inputCostUsd;
    existing.cachedInputCostUsd += incoming.cachedInputCostUsd;
    existing.outputCostUsd += incoming.outputCostUsd;
    existing.totalCostUsd += incoming.totalCostUsd;
    existing.cacheSavingsUsd += incoming.cacheSavingsUsd;
    for (const [bid, usd] of Object.entries(incoming.frontierCostUsd)) {
      if (Number.isFinite(usd) && usd > 0) {
        existing.frontierCostUsd[bid] =
          (existing.frontierCostUsd[bid] ?? 0) + usd;
      }
    }
    return true;
  }
  slices.push(incoming);
  return false;
}

export class TokenStore {
  private rows = new Map<string, TokenTotalRow>();
  private archivedTotals: ArchivedTokenTotals = emptyArchivedTotals();
  // Legacy last-raw baselines loaded from older tokens.json files to avoid double-counting on upgrade
  private legacyRowBaselines = new Map<string, CounterBaseline>();
  // Tracks rows loaded from a legacy tokens.json (without engineBaselines) for one-time safe migration
  private legacyMigratingRowKeys = new Set<string>();
  // Per-instance per-model baselines: `${nodeId}::${engineId}::${backend}::${model}`
  private modelBaselines = new Map<string, CounterBaseline>();
  // Per-instance engine-wide baselines: `${nodeId}::${engineId}::${backend}`
  private engineBaselines = new Map<string, CounterBaseline>();
  // Authoritative accounting source per engine instance: `${nodeId}::${engineId}::${backend}`
  private engineSources = new Map<string, AccountingSource>();
  // Per-instance pending aggregate coverage keyed by target row model name
  // (`UNATTRIBUTED_MODEL_NAME` or a guessed active model) awaiting reconciliation
  private pendingAggregateCredits = new Map<
    string,
    Map<string, PendingCredit>
  >();
  // Per-instance unassigned pending cached tokens (when cached > target row prompt)
  // awaiting per-model cached counters to settle cleanly onto the owning model rows.
  private deferredCached = new Map<string, number>();
  // Strict endpoint ownership: rowKey (`nodeId::backend::model`) -> owning engBaseKeys
  private rowOwners = new Map<string, Set<string>>();
  // Archived debit budgets for rows holding pending coverage that were evicted into archivedTotals
  private archivedPendingDebits = new Map<string, ArchivedPendingDebitSlice[]>();
  // Rolling UTC daily token/cost/peak buckets (`YYYY-MM-DD` -> DailyTokenBucket)
  private dailyBuckets = new Map<string, DailyTokenBucket>();
  // Per-row UTC-day uncached prompt ledger (`rowKey -> dateKey -> uncachedTokens`)
  // so cross-midnight late-cache reclassifications debit/credit the original UTC day.
  private dailyUncachedLedger = new Map<string, Map<string, number>>();
  // Per-(engBaseKey, sourceModel) UTC-day pending-credit ledger so cross-midnight
  // pending attribution transfers debit `sourceModel` and credit `targetModel` on the original UTC day(s).
  private dailyPendingLedger = new Map<
    string,
    Map<string, Map<string, DailyPendingEntry>>
  >();
  // Per-UTC-day set of `(backend, model)` keys spilled into `overflow` so spilled
  // models stay in `overflow` and `overflow.modelCount` counts unique spilled keys.
  private dailyOverflowModelKeys = new Map<string, Set<string>>();
  // True when All-Time totals include pre-v6 undated history not represented in dailyBuckets.
  private hasUndatedLegacyTotals = false;
  // Transient per-observation buffer of archived row uncached->cached reclassifications.
  private pendingArchivedReclass: Array<{
    rowKey: string;
    model: string;
    backend: EngineSnapshot["backend"];
    count: number;
  }> = [];
  // Transient per-observation buffers for pending attribution transfers onto original UTC day(s).
  private pendingDailySourceDebits: PendingDailySourceDebit[] = [];
  private pendingDailyTargetReclass: PendingDailyTargetReclass[] = [];
  private pendingArchivedDebitDelta = {
    prompt: 0,
    uncached: 0,
    cached: 0,
    output: 0,
    costUsd: 0,
    savingsUsd: 0,
  };
  // All-time fleet aggregate throughput peaks (sum across online primary engines)
  private fleetPeaks: FleetPeakStats = {
    peakDecodeTps: null,
    peakPrefillTps: null,
    peakDecodeAt: null,
    peakPrefillAt: null,
  };
  // Keys evicted solely due to the 5k baseline cap; re-seeded safely without recount spikes if seen again
  private evictedBaselines = new Set<string>();
  private evictedBaselineOverflow = false;

  private filePath: string;
  private readOnly: boolean;
  private getPricingOverrides?: () => PricingRateOverrides | undefined;
  private persistTimer: NodeJS.Timeout | null = null;
  private dirty = false;
  private saveVersion = 0;
  private savedVersion = 0;
  private writeQueue: Promise<void> = Promise.resolve();
  private saveSeq = 0;

  constructor(opts?: TokenStoreOptions | string) {
    if (typeof opts === "string") {
      this.filePath = opts;
      this.readOnly = false;
      this.getPricingOverrides = undefined;
    } else {
      this.filePath = opts?.filePath ?? path.join(getConfigDir(), "tokens.json");
      this.readOnly = Boolean(opts?.readOnly);
      this.getPricingOverrides = opts?.getPricingOverrides;
    }

    if (!this.readOnly) {
      this.load();
      this.persistTimer = setInterval(() => {
        this.prunePresentationRows();
        if (this.dirty) {
          void this.save();
        }
      }, 30_000);
      this.persistTimer.unref();
    }
  }

  private resolvePricingOverrides(): PricingRateOverrides | undefined {
    try {
      return this.getPricingOverrides?.();
    } catch {
      return undefined;
    }
  }

  private markDirty(): void {
    this.saveVersion += 1;
    this.dirty = true;
  }

  private setEngineBaseline(key: string, next: CounterBaseline): void {
    const prev = this.engineBaselines.get(key);
    this.engineBaselines.set(key, next);
    if (
      !prev ||
      prev.prompt !== next.prompt ||
      prev.cached !== next.cached ||
      prev.output !== next.output ||
      (prev.lastModel ?? null) !== (next.lastModel ?? null) ||
      (prev.cachedMetricSource ?? null) !== (next.cachedMetricSource ?? null) ||
      (prev.counterSource ?? null) !== (next.counterSource ?? null) ||
      JSON.stringify(prev.counterSources ?? null) !==
        JSON.stringify(next.counterSources ?? null) ||
      JSON.stringify(prev.sourceBaselines ?? null) !==
        JSON.stringify(next.sourceBaselines ?? null) ||
      JSON.stringify(prev.perfHistory ?? null) !==
        JSON.stringify(next.perfHistory ?? null)
    ) {
      this.markDirty();
    }
  }

  private setModelBaseline(key: string, next: CounterBaseline): void {
    const prev = this.modelBaselines.get(key);
    this.modelBaselines.set(key, next);
    if (
      !prev ||
      prev.prompt !== next.prompt ||
      prev.cached !== next.cached ||
      prev.output !== next.output
    ) {
      this.markDirty();
    }
  }

  private load(): void {
    try {
      if (!fs.existsSync(this.filePath)) return;
      const raw = fs.readFileSync(this.filePath, "utf8");
      const parsed = JSON.parse(raw) as Partial<PersistedTokens>;
      const now = Date.now();
      const loadedSchema =
        typeof parsed.schemaVersion === "number" ? parsed.schemaVersion : 1;

      const hasModernBaselines =
        (parsed.engineBaselines &&
          typeof parsed.engineBaselines === "object" &&
          Object.keys(parsed.engineBaselines).length > 0) ||
        (parsed.modelBaselines &&
          typeof parsed.modelBaselines === "object" &&
          Object.keys(parsed.modelBaselines).length > 0);

      if (parsed.archivedTotals && typeof parsed.archivedTotals === "object") {
        const arch = parsed.archivedTotals;
        const frontierCost: Record<string, number> = {};
        if (
          arch.archivedFrontierCostUsd &&
          typeof arch.archivedFrontierCostUsd === "object"
        ) {
          for (const [k, v] of Object.entries(arch.archivedFrontierCostUsd)) {
            const val = finiteNonNeg(v);
            if (val > 0) frontierCost[k] = val;
          }
        }
        this.archivedTotals = {
          promptTokens: Math.max(0, Math.round(Number(arch.promptTokens) || 0)),
          uncachedPromptTokens: Math.max(
            0,
            Math.round(Number(arch.uncachedPromptTokens) || 0),
          ),
          cachedTokens: Math.max(0, Math.round(Number(arch.cachedTokens) || 0)),
          outputTokens: Math.max(0, Math.round(Number(arch.outputTokens) || 0)),
          archivedRowCount: Math.max(
            0,
            Math.round(Number(arch.archivedRowCount) || 0),
          ),
          archivedEstimatedCostUsd: finiteNonNeg(arch.archivedEstimatedCostUsd),
          archivedInputCostUsd: finiteNonNeg(arch.archivedInputCostUsd),
          archivedCachedInputCostUsd: finiteNonNeg(
            arch.archivedCachedInputCostUsd,
          ),
          archivedOutputCostUsd: finiteNonNeg(arch.archivedOutputCostUsd),
          archivedCacheSavingsUsd: finiteNonNeg(arch.archivedCacheSavingsUsd),
          archivedFrontierCostUsd: frontierCost,
        };
      }

      if (Array.isArray(parsed.rows)) {
        for (const item of parsed.rows as LegacyTrackedRow[]) {
          if (!item || typeof item.key !== "string" || !item.key) continue;
          if (
            typeof item.model !== "string" ||
            SYNTHETIC_MULTI_MODEL_RE.test(item.model)
          ) {
            continue;
          }
          const rawBackend = String(item.backend ?? "");
          const normalizedBackend = normalizeBackendId(rawBackend);
          const keyParts = item.key.split("::");
          const keyHadLegacyFlare =
            keyParts.length >= 3 && keyParts[1] === "flare";
          const normalizedKey =
            rawBackend === "flare" || keyHadLegacyFlare
              ? `${item.nodeId}::${normalizedBackend}::${item.model}`
              : item.key;
          if (
            rawBackend === "flare" ||
            keyHadLegacyFlare ||
            (rawBackend.length > 0 && rawBackend !== normalizedBackend)
          ) {
            this.markDirty();
          }

          let promptTokens = Math.max(0, Math.round(item.promptTokens ?? 0));
          const cachedTokens = Math.max(0, Math.round(item.cachedTokens ?? 0));
          const outputTokens = Math.max(0, Math.round(item.outputTokens ?? 0));

          let uncachedPromptTokens: number;
          if (
            typeof item.uncachedPromptTokens === "number" &&
            Number.isFinite(item.uncachedPromptTokens) &&
            item.uncachedPromptTokens >= 0
          ) {
            uncachedPromptTokens = Math.round(item.uncachedPromptTokens);
          } else if (loadedSchema < 2 && normalizedBackend === "hyperflare") {
            // Legacy v1 Hyperflare rows stored uncached prefill tokens in promptTokens
            uncachedPromptTokens = promptTokens;
            promptTokens = uncachedPromptTokens + cachedTokens;
            this.markDirty();
          } else {
            uncachedPromptTokens = Math.max(0, promptTokens - cachedTokens);
            if (loadedSchema < 2) {
              this.markDirty();
            }
          }

          const attribution =
            item.attribution === "per-model" ||
            item.attribution === "engine-wide" ||
            item.attribution === "unattributed"
              ? item.attribution
              : undefined;

          const rawPeakDecode =
            typeof item.peakDecodeTps === "number" &&
            Number.isFinite(item.peakDecodeTps)
              ? item.peakDecodeTps
              : 0;
          const rawPeakPrefill =
            typeof item.peakPrefillTps === "number" &&
            Number.isFinite(item.peakPrefillTps)
              ? item.peakPrefillTps
              : 0;
          const peakDecodeTps = sanitizePeakDecode(rawPeakDecode);
          const peakPrefillTps = sanitizePeakPrefill(rawPeakPrefill);
          if (
            rawPeakDecode > MAX_PLAUSIBLE_DECODE_TPS ||
            rawPeakPrefill > MAX_PLAUSIBLE_PREFILL_TPS
          ) {
            this.markDirty();
          }

          const lastUpdatedTs =
            typeof item.lastUpdatedTs === "number" &&
            Number.isFinite(item.lastUpdatedTs) &&
            item.lastUpdatedTs > 0
              ? item.lastUpdatedTs
              : now;
          const firstSeenTs =
            typeof item.firstSeenTs === "number" &&
            Number.isFinite(item.firstSeenTs) &&
            item.firstSeenTs > 0
              ? Math.min(item.firstSeenTs, lastUpdatedTs)
              : lastUpdatedTs;

          const row: TokenTotalRow = {
            key: normalizedKey,
            nodeId: item.nodeId,
            nodeName: item.nodeName,
            backend: normalizedBackend,
            model: item.model,
            promptTokens,
            uncachedPromptTokens,
            cachedTokens,
            outputTokens,
            ...(attribution ? { attribution } : {}),
            peakDecodeTps,
            peakPrefillTps,
            firstSeenTs,
            lastUpdatedTs,
          };

          const existing = this.rows.get(row.key);
          if (existing) {
            existing.promptTokens += row.promptTokens;
            existing.uncachedPromptTokens =
              (existing.uncachedPromptTokens ?? 0) + uncachedPromptTokens;
            existing.cachedTokens += row.cachedTokens;
            existing.outputTokens += row.outputTokens;
            existing.peakDecodeTps = Math.max(
              existing.peakDecodeTps,
              row.peakDecodeTps,
            );
            existing.peakPrefillTps = Math.max(
              existing.peakPrefillTps,
              row.peakPrefillTps,
            );
            existing.firstSeenTs = Math.min(
              existing.firstSeenTs ?? existing.lastUpdatedTs,
              row.firstSeenTs ?? row.lastUpdatedTs,
            );
            if (row.lastUpdatedTs >= existing.lastUpdatedTs) {
              existing.lastUpdatedTs = row.lastUpdatedTs;
              existing.nodeName = row.nodeName;
            }
            this.markDirty();
          } else {
            this.rows.set(row.key, row);
          }

          if (
            item.lastRawPrompt !== undefined ||
            item.lastRawCached !== undefined ||
            item.lastRawOutput !== undefined
          ) {
            mergeBaseline(this.legacyRowBaselines, row.key, {
              prompt: sanitizeCounter(item.lastRawPrompt),
              cached: sanitizeCounter(item.lastRawCached),
              output: sanitizeCounter(item.lastRawOutput),
              lastSeenTs: row.lastUpdatedTs,
            });
          } else if (!hasModernBaselines) {
            this.legacyMigratingRowKeys.add(row.key);
          }
        }
      }

      if (parsed.modelBaselines && typeof parsed.modelBaselines === "object") {
        for (const [k, b] of Object.entries(parsed.modelBaselines)) {
          if (!b || typeof b !== "object") continue;
          const norm = normalizeBaselineKey(k);
          if (norm.migrated) this.markDirty();
          mergeBaseline(this.modelBaselines, norm.key, {
            prompt: sanitizeCounter(b.prompt),
            cached: sanitizeCounter(b.cached),
            output: sanitizeCounter(b.output),
            lastSeenTs: Number.isFinite(b.lastSeenTs) ? b.lastSeenTs : now,
          });
          // Infer per-model authoritative source when loading pre-v2 files
          const parts = norm.key.split("::");
          if (parts.length >= 3) {
            const engKey = `${parts[0]}::${parts[1]}::${parts[2]}`;
            if (!this.engineSources.has(engKey)) {
              this.engineSources.set(engKey, "per-model");
            }
          }
        }
      }

      if (parsed.engineBaselines && typeof parsed.engineBaselines === "object") {
        for (const [k, b] of Object.entries(parsed.engineBaselines)) {
          if (!b || typeof b !== "object") continue;
          const norm = normalizeBaselineKey(k);
          if (norm.migrated) this.markDirty();
          const lastModel =
            typeof b.lastModel === "string" && b.lastModel.trim().length > 0
              ? b.lastModel.trim()
              : undefined;
          const cachedMetricSource =
            typeof b.cachedMetricSource === "string" &&
            b.cachedMetricSource.trim().length > 0
              ? b.cachedMetricSource.trim()
              : undefined;
          const counterSource =
            typeof b.counterSource === "string" &&
            b.counterSource.trim().length > 0
              ? b.counterSource.trim()
              : undefined;
          const counterSources = sanitizeCounterSources(b.counterSources);
          const sourceBaselines = sanitizeSourceBaselines(b.sourceBaselines);
          const perfHistory = sanitizePerfHistoryBaseline(b.perfHistory);
          mergeBaseline(this.engineBaselines, norm.key, {
            prompt: sanitizeCounter(b.prompt),
            cached: sanitizeCounter(b.cached),
            output: sanitizeCounter(b.output),
            ...(lastModel ? { lastModel } : {}),
            ...(cachedMetricSource ? { cachedMetricSource } : {}),
            ...(counterSource ? { counterSource } : {}),
            ...(counterSources ? { counterSources } : {}),
            ...(sourceBaselines ? { sourceBaselines } : {}),
            ...(perfHistory ? { perfHistory } : {}),
            lastSeenTs: Number.isFinite(b.lastSeenTs) ? b.lastSeenTs : now,
          });
        }
      }

      if (parsed.engineSources && typeof parsed.engineSources === "object") {
        for (const [k, src] of Object.entries(parsed.engineSources)) {
          if (src !== "per-model" && src !== "engine-wide") continue;
          const norm = normalizeBaselineKey(k);
          if (norm.migrated) this.markDirty();
          this.engineSources.set(norm.key, src);
        }
      }

      const mergePendingEntry = (
        engKey: string,
        targetModel: string,
        p: Partial<PendingCredit>,
      ): void => {
        if (!targetModel || SYNTHETIC_MULTI_MODEL_RE.test(targetModel)) return;
        const cached = Math.max(0, Math.round(finiteNonNeg(p.cached)));
        const uncached = Math.max(0, Math.round(finiteNonNeg(p.uncached)));
        const output = Math.max(0, Math.round(finiteNonNeg(p.output)));
        const hasExplicitPrompt =
          typeof p.prompt === "number" && Number.isFinite(p.prompt);
        const prompt = hasExplicitPrompt
          ? Math.max(0, Math.round(p.prompt!))
          : uncached + cached;
        if (prompt === 0 && uncached === 0 && cached === 0 && output === 0) {
          return;
        }
        const backend =
          typeof p.backend === "string" && p.backend.length > 0
            ? normalizeBackendId(p.backend)
            : undefined;
        const lastSeenTs =
          typeof p.lastSeenTs === "number" && Number.isFinite(p.lastSeenTs)
            ? p.lastSeenTs
            : now;
        let byTarget = this.pendingAggregateCredits.get(engKey);
        if (!byTarget) {
          byTarget = new Map<string, PendingCredit>();
          this.pendingAggregateCredits.set(engKey, byTarget);
        }
        const existing = byTarget.get(targetModel);
        if (existing) {
          existing.prompt += prompt;
          existing.uncached += uncached;
          existing.cached += cached;
          existing.output += output;
          if (!existing.backend && backend) existing.backend = backend;
          existing.lastSeenTs = Math.max(existing.lastSeenTs, lastSeenTs);
        } else {
          byTarget.set(targetModel, {
            prompt,
            uncached,
            cached,
            output,
            ...(backend ? { backend } : {}),
            lastSeenTs,
          });
        }
      };

      // Backward-compatible migration of legacy v3 `pendingUnattributed`
      if (
        parsed.pendingUnattributed &&
        typeof parsed.pendingUnattributed === "object"
      ) {
        for (const [k, p] of Object.entries(parsed.pendingUnattributed)) {
          if (!p || typeof p !== "object") continue;
          const norm = normalizeBaselineKey(k);
          if (norm.migrated || loadedSchema < SCHEMA_VERSION) this.markDirty();
          mergePendingEntry(norm.key, UNATTRIBUTED_MODEL_NAME, p);
        }
      }

      if (
        parsed.pendingAggregateCredits &&
        typeof parsed.pendingAggregateCredits === "object"
      ) {
        for (const [k, byTarget] of Object.entries(
          parsed.pendingAggregateCredits,
        )) {
          if (!byTarget || typeof byTarget !== "object") continue;
          const norm = normalizeBaselineKey(k);
          if (norm.migrated) this.markDirty();
          for (const [targetModel, p] of Object.entries(byTarget)) {
            if (!p || typeof p !== "object") continue;
            mergePendingEntry(norm.key, targetModel, p);
          }
        }
      }

      if (parsed.deferredCached && typeof parsed.deferredCached === "object") {
        for (const [k, rawVal] of Object.entries(parsed.deferredCached)) {
          const val = Math.max(0, Math.round(finiteNonNeg(rawVal)));
          if (val <= 0) continue;
          const norm = normalizeBaselineKey(k);
          if (norm.migrated) this.markDirty();
          this.deferredCached.set(
            norm.key,
            (this.deferredCached.get(norm.key) ?? 0) + val,
          );
        }
      }

      if (
        parsed.archivedPendingDebits &&
        typeof parsed.archivedPendingDebits === "object"
      ) {
        for (const [rawRowKey, rawSlices] of Object.entries(
          parsed.archivedPendingDebits,
        )) {
          if (!Array.isArray(rawSlices) || rawSlices.length === 0) continue;
          const parts = rawRowKey.split("::");
          const rowKey =
            parts.length >= 3 && parts[1] === "flare"
              ? `${parts[0]}::hyperflare::${parts.slice(2).join("::")}`
              : rawRowKey;
          if (rowKey !== rawRowKey) this.markDirty();
          const validSlices: ArchivedPendingDebitSlice[] = [];
          for (const rawSlice of rawSlices) {
            if (!rawSlice || typeof rawSlice !== "object") continue;
            let prompt = Math.max(0, Math.round(finiteNonNeg(rawSlice.prompt)));
            let cached = Math.max(0, Math.round(finiteNonNeg(rawSlice.cached)));
            let uncached = Math.max(
              0,
              Math.round(finiteNonNeg(rawSlice.uncached)),
            );
            const output = Math.max(
              0,
              Math.round(finiteNonNeg(rawSlice.output)),
            );
            if (prompt === 0 && (uncached > 0 || cached > 0)) {
              prompt = uncached + cached;
            } else if (uncached + cached !== prompt) {
              cached = Math.min(cached, prompt);
              uncached = Math.max(0, prompt - cached);
            }
            if (
              prompt === 0 &&
              uncached === 0 &&
              cached === 0 &&
              output === 0
            ) {
              continue;
            }
            const frontierRates: Record<string, FrontierUnitRate> = {};
            if (
              rawSlice.frontierRates &&
              typeof rawSlice.frontierRates === "object"
            ) {
              for (const [bid, r] of Object.entries(rawSlice.frontierRates)) {
                if (!r || typeof r !== "object") continue;
                frontierRates[bid] = {
                  inputPer1M: finiteNonNeg(r.inputPer1M),
                  cachedInputPer1M: finiteNonNeg(r.cachedInputPer1M),
                  outputPer1M: finiteNonNeg(r.outputPer1M),
                };
              }
            }
            const frontierCostUsd: Record<string, number> = {};
            if (
              rawSlice.frontierCostUsd &&
              typeof rawSlice.frontierCostUsd === "object"
            ) {
              for (const [bid, usd] of Object.entries(
                rawSlice.frontierCostUsd,
              )) {
                const val = finiteNonNeg(usd);
                if (val > 0) frontierCostUsd[bid] = val;
              }
            }
            const mergedIntoExisting = mergeArchivedPendingSlice(validSlices, {
              prompt,
              uncached,
              cached,
              output,
              archivedRows: Math.max(
                0,
                Math.round(finiteNonNeg(rawSlice.archivedRows)),
              ),
              inputPer1M: finiteNonNeg(rawSlice.inputPer1M),
              cachedInputPer1M: finiteNonNeg(rawSlice.cachedInputPer1M),
              outputPer1M: finiteNonNeg(rawSlice.outputPer1M),
              inputCostUsd: finiteNonNeg(rawSlice.inputCostUsd),
              cachedInputCostUsd: finiteNonNeg(rawSlice.cachedInputCostUsd),
              outputCostUsd: finiteNonNeg(rawSlice.outputCostUsd),
              totalCostUsd: finiteNonNeg(rawSlice.totalCostUsd),
              cacheSavingsUsd: finiteNonNeg(rawSlice.cacheSavingsUsd),
              frontierRates,
              frontierCostUsd,
            });
            if (mergedIntoExisting) this.markDirty();
          }
          if (validSlices.length > 0) {
            const existing = this.archivedPendingDebits.get(rowKey);
            if (existing) {
              for (const slice of validSlices) {
                if (mergeArchivedPendingSlice(existing, slice)) {
                  this.markDirty();
                }
              }
            } else {
              this.archivedPendingDebits.set(rowKey, validSlices);
            }
          }
        }
      }

      if (parsed.rowOwners && typeof parsed.rowOwners === "object") {
        for (const [rawRowKey, rawOwners] of Object.entries(parsed.rowOwners)) {
          if (!Array.isArray(rawOwners)) continue;
          const parts = rawRowKey.split("::");
          const rowKey =
            parts.length >= 3 && parts[1] === "flare"
              ? `${parts[0]}::hyperflare::${parts.slice(2).join("::")}`
              : rawRowKey;
          if (rowKey !== rawRowKey) this.markDirty();
          if (
            !this.rows.has(rowKey) &&
            !this.archivedPendingDebits.has(rowKey)
          ) {
            continue;
          }
          for (const rawEngKey of rawOwners) {
            if (typeof rawEngKey !== "string" || !rawEngKey) continue;
            const norm = normalizeBaselineKey(rawEngKey);
            if (norm.migrated) this.markDirty();
            let owners = this.rowOwners.get(rowKey);
            if (!owners) {
              owners = new Set<string>();
              this.rowOwners.set(rowKey, owners);
            }
            owners.add(norm.key);
          }
        }
      }

      this.backfillMissingRowOwners();
      this.pruneUnreferencedArchivedDebits();

      if (parsed.fleetPeaks && typeof parsed.fleetPeaks === "object") {
        const rawFp = parsed.fleetPeaks;
        const peakDecodeTps = sanitizeFleetPeakDecode(rawFp.peakDecodeTps);
        const peakPrefillTps = sanitizeFleetPeakPrefill(rawFp.peakPrefillTps);
        const peakDecodeAt =
          peakDecodeTps !== null
            ? sanitizeOptionalTimestamp(rawFp.peakDecodeAt)
            : null;
        const peakPrefillAt =
          peakPrefillTps !== null
            ? sanitizeOptionalTimestamp(rawFp.peakPrefillAt)
            : null;
        this.fleetPeaks = {
          peakDecodeTps,
          peakPrefillTps,
          peakDecodeAt,
          peakPrefillAt,
        };
        const decodeSanitized =
          rawFp.peakDecodeTps !== null &&
          rawFp.peakDecodeTps !== undefined &&
          peakDecodeTps === null;
        const prefillSanitized =
          rawFp.peakPrefillTps !== null &&
          rawFp.peakPrefillTps !== undefined &&
          peakPrefillTps === null;
        const decodeTsSanitized =
          rawFp.peakDecodeAt !== null &&
          rawFp.peakDecodeAt !== undefined &&
          peakDecodeAt === null;
        const prefillTsSanitized =
          rawFp.peakPrefillAt !== null &&
          rawFp.peakPrefillAt !== undefined &&
          peakPrefillAt === null;
        if (
          decodeSanitized ||
          prefillSanitized ||
          decodeTsSanitized ||
          prefillTsSanitized
        ) {
          this.markDirty();
        }
      }

      if (
        parsed.dailyBuckets &&
        typeof parsed.dailyBuckets === "object"
      ) {
        for (const [dateKey, rawBucket] of Object.entries(
          parsed.dailyBuckets,
        )) {
          if (
            !UTC_DATE_KEY_RE.test(dateKey) ||
            !rawBucket ||
            typeof rawBucket !== "object"
          ) {
            continue;
          }
          const rawPeakDecode = rawBucket.peakDecodeTps;
          const rawPeakPrefill = rawBucket.peakPrefillTps;
          const peakDecodeTps = sanitizeNullablePeakDecode(rawPeakDecode);
          const peakPrefillTps = sanitizeNullablePeakPrefill(rawPeakPrefill);
          const rawFleetDecode = rawBucket.peakFleetDecodeTps;
          const rawFleetPrefill = rawBucket.peakFleetPrefillTps;
          const peakFleetDecodeTps = sanitizeFleetPeakDecode(rawFleetDecode);
          const peakFleetPrefillTps = sanitizeFleetPeakPrefill(rawFleetPrefill);
          if (
            (typeof rawPeakDecode === "number" &&
              rawPeakDecode > MAX_PLAUSIBLE_DECODE_TPS) ||
            (typeof rawPeakPrefill === "number" &&
              rawPeakPrefill > MAX_PLAUSIBLE_PREFILL_TPS) ||
            (rawFleetDecode !== null &&
              rawFleetDecode !== undefined &&
              peakFleetDecodeTps === null) ||
            (rawFleetPrefill !== null &&
              rawFleetPrefill !== undefined &&
              peakFleetPrefillTps === null)
          ) {
            this.markDirty();
          }
          if (
            peakFleetDecodeTps !== null &&
            (this.fleetPeaks.peakDecodeTps === null ||
              peakFleetDecodeTps > this.fleetPeaks.peakDecodeTps)
          ) {
            this.fleetPeaks.peakDecodeTps = peakFleetDecodeTps;
            if (this.fleetPeaks.peakDecodeAt === null) {
              this.fleetPeaks.peakDecodeAt = utcDateKeyToMs(dateKey);
            }
          }
          if (
            peakFleetPrefillTps !== null &&
            (this.fleetPeaks.peakPrefillTps === null ||
              peakFleetPrefillTps > this.fleetPeaks.peakPrefillTps)
          ) {
            this.fleetPeaks.peakPrefillTps = peakFleetPrefillTps;
            if (this.fleetPeaks.peakPrefillAt === null) {
              this.fleetPeaks.peakPrefillAt = utcDateKeyToMs(dateKey);
            }
          }
          const promptTokens = Math.max(
            0,
            Math.round(finiteNonNeg(rawBucket.promptTokens)),
          );
          const cachedTokens = Math.max(
            0,
            Math.round(finiteNonNeg(rawBucket.cachedTokens)),
          );
          const uncachedPromptTokens =
            typeof rawBucket.uncachedPromptTokens === "number" &&
            Number.isFinite(rawBucket.uncachedPromptTokens) &&
            rawBucket.uncachedPromptTokens >= 0
              ? Math.round(rawBucket.uncachedPromptTokens)
              : Math.max(0, promptTokens - cachedTokens);
          const outputTokens = Math.max(
            0,
            Math.round(finiteNonNeg(rawBucket.outputTokens)),
          );
          const models: DailyTokenModelStats[] = [];
          if (Array.isArray(rawBucket.models)) {
            for (const m of rawBucket.models) {
              if (!m || typeof m !== "object" || typeof m.model !== "string" || !m.model) {
                continue;
              }
              const rawMBackend: string =
                typeof m.backend === "string" ? m.backend : "";
              const mBackend =
                rawMBackend.length > 0
                  ? normalizeBackendId(rawMBackend)
                  : undefined;
              if (rawMBackend.length > 0 && rawMBackend !== mBackend) {
                this.markDirty();
              }
              const mPrompt = Math.max(0, Math.round(finiteNonNeg(m.promptTokens)));
              const mCached = Math.max(0, Math.round(finiteNonNeg(m.cachedTokens)));
              const mUncached =
                typeof m.uncachedPromptTokens === "number" &&
                Number.isFinite(m.uncachedPromptTokens) &&
                m.uncachedPromptTokens >= 0
                  ? Math.round(m.uncachedPromptTokens)
                  : Math.max(0, mPrompt - mCached);
              const mOutput = Math.max(0, Math.round(finiteNonNeg(m.outputTokens)));
              if (mPrompt === 0 && mUncached === 0 && mCached === 0 && mOutput === 0) {
                continue;
              }
              models.push({
                model: m.model,
                ...(mBackend ? { backend: mBackend } : {}),
                promptTokens: mPrompt,
                uncachedPromptTokens: mUncached,
                cachedTokens: mCached,
                outputTokens: mOutput,
                estimatedCostUsd: finiteNonNeg(m.estimatedCostUsd),
                cacheSavingsUsd: finiteNonNeg(m.cacheSavingsUsd),
              });
            }
          }
          const overflow = sanitizeDailyOverflow(rawBucket.overflow);
          const bucket: DailyTokenBucket = {
            date: dateKey,
            promptTokens,
            uncachedPromptTokens,
            cachedTokens,
            outputTokens,
            estimatedCostUsd: finiteNonNeg(rawBucket.estimatedCostUsd),
            cacheSavingsUsd: finiteNonNeg(rawBucket.cacheSavingsUsd),
            peakDecodeTps,
            peakPrefillTps,
            ...(peakFleetDecodeTps !== null ? { peakFleetDecodeTps } : {}),
            ...(peakFleetPrefillTps !== null ? { peakFleetPrefillTps } : {}),
            ...(models.length > 0 ? { models } : {}),
            ...(overflow ? { overflow } : {}),
          };
          if (bucket.models && bucket.models.length > MAX_MODELS_PER_DAY) {
            bucket.models.sort(
              (a, b) =>
                b.outputTokens + b.promptTokens - (a.outputTokens + a.promptTokens),
            );
            const evicted = bucket.models.splice(MAX_MODELS_PER_DAY);
            this.foldModelsIntoBucketOverflow(bucket, evicted);
            this.markDirty();
          }
          this.dailyBuckets.set(dateKey, bucket);
        }
        this.pruneDailyBuckets();
      }

      if (
        parsed.dailyOverflowModelKeys &&
        typeof parsed.dailyOverflowModelKeys === "object"
      ) {
        for (const [dateKey, rawKeys] of Object.entries(
          parsed.dailyOverflowModelKeys,
        )) {
          if (
            !UTC_DATE_KEY_RE.test(dateKey) ||
            !this.dailyBuckets.has(dateKey) ||
            !Array.isArray(rawKeys)
          ) {
            continue;
          }
          const bucket = this.dailyBuckets.get(dateKey)!;
          if (!bucket.overflow) continue;
          let spilled = this.dailyOverflowModelKeys.get(dateKey);
          if (!spilled) {
            spilled = new Set<string>();
            this.dailyOverflowModelKeys.set(dateKey, spilled);
          }
          for (const rawKey of rawKeys) {
            if (typeof rawKey !== "string" || !rawKey) continue;
            const norm = normalizeDailyModelKey(rawKey);
            if (norm.migrated) this.markDirty();
            spilled.add(norm.key);
          }
          if (spilled.size > 0 && bucket.overflow.modelCount < spilled.size) {
            bucket.overflow.modelCount = spilled.size;
          }
        }
      }

      if (parsed.hasUndatedLegacyTotals === true) {
        this.hasUndatedLegacyTotals = true;
      }

      // v5 -> v6 migration: NEVER dump undated v5 lifetime row totals or peaks into
      // dailyBuckets[lastUpdatedTs]. Keep undated v5 history strictly in All-Time
      // (rows + archivedTotals) so 7d/30d windows reflect measured daily deltas only.
      if (loadedSchema < SCHEMA_VERSION) {
        const hasHistoricalTokens =
          this.archivedTotals.promptTokens > 0 ||
          this.archivedTotals.cachedTokens > 0 ||
          this.archivedTotals.outputTokens > 0 ||
          Array.from(this.rows.values()).some(
            (r) =>
              r.promptTokens > 0 || r.cachedTokens > 0 || r.outputTokens > 0,
          );
        if (hasHistoricalTokens && this.dailyBuckets.size === 0) {
          this.hasUndatedLegacyTotals = true;
        }
        this.markDirty();
      }

      if (
        parsed.dailyUncachedLedger &&
        typeof parsed.dailyUncachedLedger === "object"
      ) {
        for (const [rawRowKey, rawByDate] of Object.entries(
          parsed.dailyUncachedLedger,
        )) {
          if (!rawByDate || typeof rawByDate !== "object") continue;
          const parts = rawRowKey.split("::");
          const rowKey =
            parts.length >= 3 && parts[1] === "flare"
              ? `${parts[0]}::hyperflare::${parts.slice(2).join("::")}`
              : rawRowKey;
          if (rowKey !== rawRowKey) this.markDirty();
          for (const [dateKey, rawAmt] of Object.entries(rawByDate)) {
            if (!UTC_DATE_KEY_RE.test(dateKey) || !this.dailyBuckets.has(dateKey)) {
              continue;
            }
            const amt = Math.max(0, Math.round(finiteNonNeg(rawAmt)));
            if (amt <= 0) continue;
            let byDate = this.dailyUncachedLedger.get(rowKey);
            if (!byDate) {
              byDate = new Map<string, number>();
              this.dailyUncachedLedger.set(rowKey, byDate);
            }
            byDate.set(dateKey, (byDate.get(dateKey) ?? 0) + amt);
          }
        }
      }

      if (
        parsed.dailyPendingLedger &&
        typeof parsed.dailyPendingLedger === "object"
      ) {
        for (const [rawEngKey, rawBySource] of Object.entries(
          parsed.dailyPendingLedger,
        )) {
          if (!rawBySource || typeof rawBySource !== "object") continue;
          const norm = normalizeBaselineKey(rawEngKey);
          if (norm.migrated) this.markDirty();
          const activePendingForEng = this.pendingAggregateCredits.get(norm.key);
          if (!activePendingForEng || activePendingForEng.size === 0) continue;
          for (const [sourceModel, rawByDate] of Object.entries(rawBySource)) {
            if (
              !sourceModel ||
              SYNTHETIC_MULTI_MODEL_RE.test(sourceModel) ||
              !activePendingForEng.has(sourceModel) ||
              !rawByDate ||
              typeof rawByDate !== "object"
            ) {
              continue;
            }
            for (const [dateKey, rawEntry] of Object.entries(rawByDate)) {
              if (
                !UTC_DATE_KEY_RE.test(dateKey) ||
                !this.dailyBuckets.has(dateKey) ||
                !rawEntry ||
                typeof rawEntry !== "object"
              ) {
                continue;
              }
              const obj = rawEntry as unknown as Record<string, unknown>;
              const cached = Math.max(0, Math.round(finiteNonNeg(obj.cached)));
              const uncached = Math.max(0, Math.round(finiteNonNeg(obj.uncached)));
              const output = Math.max(0, Math.round(finiteNonNeg(obj.output)));
              const hasExplicitPrompt =
                typeof obj.prompt === "number" && Number.isFinite(obj.prompt);
              const prompt = hasExplicitPrompt
                ? Math.max(0, Math.round(obj.prompt as number))
                : uncached + cached;
              if (prompt === 0 && uncached === 0 && cached === 0 && output === 0) {
                continue;
              }
              this.recordDailyPendingAddition(
                norm.key,
                sourceModel,
                dateKey,
                prompt,
                uncached,
                cached,
                output,
              );
            }
          }
        }
      }

      if (Array.isArray(parsed.evictedBaselines)) {
        for (const k of parsed.evictedBaselines) {
          if (typeof k === "string" && k) {
            const norm = normalizeBaselineKey(k);
            this.evictedBaselines.add(norm.key);
            if (this.evictedBaselines.size >= MAX_EVICTED_BASELINE_GUARDS) {
              break;
            }
          }
        }
      }
      if (parsed.evictedBaselineOverflow === true) {
        this.evictedBaselineOverflow = true;
      }
    } catch (err) {
      console.error("[tokenStore] Failed to load tokens.json:", err);
    }
  }

  private getOrCreateDailyBucket(dateKey: string): DailyTokenBucket {
    let bucket = this.dailyBuckets.get(dateKey);
    if (!bucket) {
      bucket = {
        date: dateKey,
        promptTokens: 0,
        uncachedPromptTokens: 0,
        cachedTokens: 0,
        outputTokens: 0,
        estimatedCostUsd: 0,
        cacheSavingsUsd: 0,
        peakDecodeTps: null,
        peakPrefillTps: null,
      };
      this.dailyBuckets.set(dateKey, bucket);
    }
    return bucket;
  }

  private getOrCreateDailyOverflowKeys(dateKey: string): Set<string> {
    let set = this.dailyOverflowModelKeys.get(dateKey);
    if (!set) {
      set = new Set<string>();
      this.dailyOverflowModelKeys.set(dateKey, set);
    }
    return set;
  }

  private foldModelsIntoBucketOverflow(
    bucket: DailyTokenBucket,
    evicted: DailyTokenModelStats[],
  ): void {
    if (evicted.length === 0) return;
    const spilledKeys = this.getOrCreateDailyOverflowKeys(bucket.date);
    foldModelsIntoOverflow(
      bucket,
      evicted,
      spilledKeys,
      this.resolvePricingOverrides(),
    );
  }

  private applyDeltaToDailyOverflow(
    bucket: DailyTokenBucket,
    model: string,
    backend: EngineSnapshot["backend"] | undefined,
    dPrompt: number,
    dUncached: number,
    dCached: number,
    dOutput: number,
    dCostUsd: number,
    dSavingsUsd: number,
  ): void {
    const modelKey = buildDailyModelKey(backend, model);
    const spilledKeys = this.getOrCreateDailyOverflowKeys(bucket.date);
    const isNewSpilled = !spilledKeys.has(modelKey);
    if (!bucket.overflow) {
      if (dPrompt <= 0 && dUncached <= 0 && dCached <= 0 && dOutput <= 0) {
        return;
      }
      spilledKeys.add(modelKey);
      const profile = matchModelPricingProfile(
        model,
        this.resolvePricingOverrides(),
      );
      const safeUncached = Math.max(0, Math.round(dUncached));
      const safeCached = Math.max(0, Math.round(dCached));
      const safePrompt = Math.max(0, Math.round(dPrompt));
      const safeOutput = Math.max(0, Math.round(dOutput));
      bucket.overflow = {
        modelCount: Math.max(1, spilledKeys.size),
        promptTokens: safePrompt,
        uncachedPromptTokens: safeUncached,
        cachedTokens: safeCached,
        outputTokens: safeOutput,
        estimatedCostUsd: Math.max(0, dCostUsd),
        cacheSavingsUsd: Math.max(0, dSavingsUsd),
        inputCostUsd: (safeUncached / 1_000_000) * profile.inputPer1M,
        cachedInputCostUsd: (safeCached / 1_000_000) * profile.cachedInputPer1M,
        outputCostUsd: (safeOutput / 1_000_000) * profile.outputPer1M,
      };
      return;
    }

    const ov = bucket.overflow;
    if (isNewSpilled && (dPrompt > 0 || dUncached > 0 || dCached > 0 || dOutput > 0)) {
      spilledKeys.add(modelKey);
      ov.modelCount += 1;
    }

    ov.uncachedPromptTokens = Math.max(
      0,
      Math.round(ov.uncachedPromptTokens + dUncached),
    );
    ov.cachedTokens = Math.max(0, Math.round(ov.cachedTokens + dCached));
    ov.promptTokens = Math.max(
      0,
      Math.round(ov.promptTokens + dPrompt),
    );
    ov.outputTokens = Math.max(0, Math.round(ov.outputTokens + dOutput));
    ov.estimatedCostUsd = Math.max(0, ov.estimatedCostUsd + dCostUsd);
    ov.cacheSavingsUsd = Math.max(0, ov.cacheSavingsUsd + dSavingsUsd);
    if (ov.estimatedCostUsd < 1e-15) ov.estimatedCostUsd = 0;
    if (ov.cacheSavingsUsd < 1e-15) ov.cacheSavingsUsd = 0;

    const profile = matchModelPricingProfile(
      model,
      this.resolvePricingOverrides(),
    );
    if (ov.inputCostUsd !== undefined) {
      ov.inputCostUsd = Math.max(
        0,
        ov.inputCostUsd + (dUncached / 1_000_000) * profile.inputPer1M,
      );
      if (ov.inputCostUsd < 1e-15) ov.inputCostUsd = 0;
    }
    if (ov.cachedInputCostUsd !== undefined) {
      ov.cachedInputCostUsd = Math.max(
        0,
        ov.cachedInputCostUsd + (dCached / 1_000_000) * profile.cachedInputPer1M,
      );
      if (ov.cachedInputCostUsd < 1e-15) ov.cachedInputCostUsd = 0;
    }
    if (ov.outputCostUsd !== undefined) {
      ov.outputCostUsd = Math.max(
        0,
        ov.outputCostUsd + (dOutput / 1_000_000) * profile.outputPer1M,
      );
      if (ov.outputCostUsd < 1e-15) ov.outputCostUsd = 0;
    }

    if (
      ov.promptTokens === 0 &&
      ov.uncachedPromptTokens === 0 &&
      ov.cachedTokens === 0 &&
      ov.outputTokens === 0
    ) {
      delete bucket.overflow;
      this.dailyOverflowModelKeys.delete(bucket.date);
    }
  }

  private applyDailyBucketModelDelta(
    bucket: DailyTokenBucket,
    model: string,
    backend: EngineSnapshot["backend"] | undefined,
    dPrompt: number,
    dUncached: number,
    dCached: number,
    dOutput: number,
    dCostUsd: number,
    dSavingsUsd: number,
  ): void {
    if (!model) return;
    const modelKey = buildDailyModelKey(backend, model);
    if (this.dailyOverflowModelKeys.get(bucket.date)?.has(modelKey)) {
      this.applyDeltaToDailyOverflow(
        bucket,
        model,
        backend,
        dPrompt,
        dUncached,
        dCached,
        dOutput,
        dCostUsd,
        dSavingsUsd,
      );
      return;
    }
    if (!bucket.models) {
      bucket.models = [];
    }
    let entry = bucket.models.find(
      (m) => m.model === model && m.backend === backend,
    );
    if (!entry) {
      if (dPrompt <= 0 && dUncached <= 0 && dCached <= 0 && dOutput <= 0) {
        return;
      }
      entry = {
        model,
        ...(backend ? { backend } : {}),
        promptTokens: Math.max(0, Math.round(dPrompt)),
        uncachedPromptTokens: Math.max(0, Math.round(dUncached)),
        cachedTokens: Math.max(0, Math.round(dCached)),
        outputTokens: Math.max(0, Math.round(dOutput)),
        estimatedCostUsd: Math.max(0, dCostUsd),
        cacheSavingsUsd: Math.max(0, dSavingsUsd),
      };
      bucket.models.push(entry);
    } else {
      entry.promptTokens = Math.max(0, Math.round(entry.promptTokens + dPrompt));
      entry.uncachedPromptTokens = Math.max(
        0,
        Math.round(entry.uncachedPromptTokens + dUncached),
      );
      entry.cachedTokens = Math.max(0, Math.round(entry.cachedTokens + dCached));
      entry.outputTokens = Math.max(0, Math.round(entry.outputTokens + dOutput));
      entry.estimatedCostUsd = Math.max(0, entry.estimatedCostUsd + dCostUsd);
      entry.cacheSavingsUsd = Math.max(0, entry.cacheSavingsUsd + dSavingsUsd);
      if (entry.estimatedCostUsd < 1e-15) entry.estimatedCostUsd = 0;
      if (entry.cacheSavingsUsd < 1e-15) entry.cacheSavingsUsd = 0;
      if (
        entry.promptTokens === 0 &&
        entry.uncachedPromptTokens === 0 &&
        entry.cachedTokens === 0 &&
        entry.outputTokens === 0
      ) {
        bucket.models = bucket.models.filter((m) => m !== entry);
      }
    }
    if (bucket.models.length > MAX_MODELS_PER_DAY) {
      bucket.models.sort(
        (a, b) =>
          b.outputTokens + b.promptTokens - (a.outputTokens + a.promptTokens),
      );
      const evicted = bucket.models.splice(MAX_MODELS_PER_DAY);
      this.foldModelsIntoBucketOverflow(bucket, evicted);
    }
    if (bucket.models.length === 0) {
      delete bucket.models;
    }
  }

  private pruneDailyBuckets(): void {
    if (this.dailyBuckets.size <= MAX_DAILY_BUCKETS) return;
    const keys = Array.from(this.dailyBuckets.keys()).sort();
    const excess = keys.length - MAX_DAILY_BUCKETS;
    const removedDates = new Set<string>();
    for (let i = 0; i < excess; i++) {
      this.dailyBuckets.delete(keys[i]);
      this.dailyOverflowModelKeys.delete(keys[i]);
      removedDates.add(keys[i]);
    }
    for (const [rk, byDate] of Array.from(this.dailyUncachedLedger.entries())) {
      for (const d of removedDates) {
        byDate.delete(d);
      }
      if (byDate.size === 0) {
        this.dailyUncachedLedger.delete(rk);
      }
    }
    for (const [engKey, bySource] of Array.from(
      this.dailyPendingLedger.entries(),
    )) {
      for (const [sourceModel, byDate] of Array.from(bySource.entries())) {
        for (const d of removedDates) {
          byDate.delete(d);
        }
        if (byDate.size === 0) {
          bySource.delete(sourceModel);
        }
      }
      if (bySource.size === 0) {
        this.dailyPendingLedger.delete(engKey);
      }
    }
    this.markDirty();
  }

  private recordRowOwner(rowKey: string, engBaseKey: string): void {
    if (!rowKey || !engBaseKey) return;
    let owners = this.rowOwners.get(rowKey);
    if (!owners) {
      owners = new Set<string>();
      this.rowOwners.set(rowKey, owners);
    }
    if (!owners.has(engBaseKey)) {
      owners.add(engBaseKey);
      this.markDirty();
    }
  }

  private isRowOwnedBy(rowKey: string, engBaseKey: string): boolean {
    return this.rowOwners.get(rowKey)?.has(engBaseKey) === true;
  }

  private isRowExclusivelyOtherOwned(
    rowKey: string,
    engBaseKey: string,
  ): boolean {
    const owners = this.rowOwners.get(rowKey);
    return owners !== undefined && owners.size > 0 && !owners.has(engBaseKey);
  }

  private pruneUnreferencedRowOwners(): void {
    for (const rowKey of Array.from(this.rowOwners.keys())) {
      if (!this.rows.has(rowKey) && !this.archivedPendingDebits.has(rowKey)) {
        this.rowOwners.delete(rowKey);
      }
    }
  }

  private backfillMissingRowOwners(): void {
    const addIfPresent = (
      rowKey: string,
      engBaseKey: string,
      onlyIfUnowned = false,
    ): void => {
      if (!this.rows.has(rowKey) && !this.archivedPendingDebits.has(rowKey)) {
        return;
      }
      if (onlyIfUnowned && (this.rowOwners.get(rowKey)?.size ?? 0) > 0) {
        return;
      }
      let owners = this.rowOwners.get(rowKey);
      if (!owners) {
        owners = new Set<string>();
        this.rowOwners.set(rowKey, owners);
      }
      owners.add(engBaseKey);
    };

    // 1a. Exact ownership from pendingAggregateCredits with explicit entry.backend
    for (const [engBaseKey, byTarget] of this.pendingAggregateCredits.entries()) {
      const parts = engBaseKey.split("::");
      if (parts.length < 3) continue;
      const nodeId = parts[0];
      for (const [targetModel, entry] of byTarget.entries()) {
        if (entry.backend) {
          addIfPresent(`${nodeId}::${entry.backend}::${targetModel}`, engBaseKey);
        }
      }
    }
    // 1b. Family-sibling fallback for pendingAggregateCredits entries without explicit backend
    for (const [engBaseKey, byTarget] of this.pendingAggregateCredits.entries()) {
      const parts = engBaseKey.split("::");
      if (parts.length < 3) continue;
      const nodeId = parts[0];
      const familyBackends = expandFamilyBackends(parts[2]);
      for (const [targetModel] of byTarget.entries()) {
        for (const backend of familyBackends) {
          addIfPresent(`${nodeId}::${backend}::${targetModel}`, engBaseKey, true);
        }
      }
    }

    // 2. Exact ownership from modelBaselines (`nodeId::engineId::family::model`)
    for (const baseKey of this.modelBaselines.keys()) {
      const parts = baseKey.split("::");
      if (parts.length < 4) continue;
      const nodeId = parts[0];
      const engBaseKey = `${parts[0]}::${parts[1]}::${parts[2]}`;
      const familyBackends = expandFamilyBackends(parts[2]);
      const model = parts.slice(3).join("::");
      for (const backend of familyBackends) {
        addIfPresent(`${nodeId}::${backend}::${model}`, engBaseKey, true);
      }
    }

    // 3. Unambiguous ownership from engineBaselines ONLY when a (nodeId, family)
    //    has a single engine instance (never guess across multi-port same-family nodes).
    const enginesByNodeFamily = new Map<string, string[]>();
    for (const engBaseKey of this.engineBaselines.keys()) {
      const parts = engBaseKey.split("::");
      if (parts.length < 3) continue;
      const nfKey = `${parts[0]}::${parts[2]}`;
      const list = enginesByNodeFamily.get(nfKey);
      if (list) list.push(engBaseKey);
      else enginesByNodeFamily.set(nfKey, [engBaseKey]);
    }
    for (const [nfKey, engKeys] of enginesByNodeFamily.entries()) {
      if (engKeys.length !== 1) continue;
      const engBaseKey = engKeys[0];
      const parts = nfKey.split("::");
      const nodeId = parts[0];
      const familyBackends = expandFamilyBackends(parts[1]);
      const prefixes = familyBackends.map((b) => `${nodeId}::${b}::`);
      for (const rk of this.rows.keys()) {
        if (prefixes.some((p) => rk.startsWith(p))) {
          addIfPresent(rk, engBaseKey, true);
        }
      }
      for (const rk of this.archivedPendingDebits.keys()) {
        if (prefixes.some((p) => rk.startsWith(p))) {
          addIfPresent(rk, engBaseKey, true);
        }
      }
    }
  }

  private collectDeferredOwnedRowKeys(): Set<string> {
    const rowKeys = new Set<string>();
    if (this.deferredCached.size === 0) return rowKeys;
    for (const [rowKey, owners] of this.rowOwners.entries()) {
      for (const engBaseKey of owners) {
        if ((this.deferredCached.get(engBaseKey) ?? 0) > 0) {
          rowKeys.add(rowKey);
          break;
        }
      }
    }
    return rowKeys;
  }

  private collectPendingRowKeys(): Set<string> {
    const rowKeys = new Set<string>();
    for (const [engBaseKey, byTarget] of this.pendingAggregateCredits.entries()) {
      const parts = engBaseKey.split("::");
      if (parts.length < 3) continue;
      const nodeId = parts[0];
      const familyBackends = expandFamilyBackends(parts[2]);
      for (const [targetModel, entry] of byTarget.entries()) {
        for (const backend of familyBackends) {
          rowKeys.add(`${nodeId}::${backend}::${targetModel}`);
        }
        if (entry.backend) {
          rowKeys.add(`${nodeId}::${entry.backend}::${targetModel}`);
        }
      }
    }
    return rowKeys;
  }

  private collectLiveModelBaselineRowKeys(): Set<string> {
    const rowKeys = new Set<string>();
    for (const [baseKey, baseline] of this.modelBaselines.entries()) {
      if (baseline.prompt === null || baseline.prompt <= 0) continue;
      const parts = baseKey.split("::");
      if (parts.length < 4) continue;
      const model = parts.slice(3).join("::");
      for (const backend of expandFamilyBackends(parts[2])) {
        rowKeys.add(`${parts[0]}::${backend}::${model}`);
      }
    }
    return rowKeys;
  }

  private pruneUnreferencedArchivedDebits(): void {
    if (this.archivedPendingDebits.size === 0) {
      this.pruneUnreferencedRowOwners();
      return;
    }
    const activeRowKeys = this.collectPendingRowKeys();
    for (const rk of this.collectLiveModelBaselineRowKeys()) {
      activeRowKeys.add(rk);
    }
    for (const rk of this.collectDeferredOwnedRowKeys()) {
      activeRowKeys.add(rk);
    }
    for (const rowKey of Array.from(this.archivedPendingDebits.keys())) {
      if (!activeRowKeys.has(rowKey)) {
        this.archivedPendingDebits.delete(rowKey);
        this.markDirty();
      }
    }
    this.pruneUnreferencedRowOwners();
  }

  private archiveRow(row: TokenTotalRow, trackPendingDebit = false): void {
    const overrides = this.resolvePricingOverrides();
    const est = estimateTokenRowCost(row, overrides);
    const frontierCosts = computeRowFrontierCosts(row, overrides);

    const prompt = Math.max(0, Math.round(row.promptTokens));
    const uncached = Math.max(0, Math.round(est.uncachedPromptTokens));
    const cached = Math.max(0, Math.round(row.cachedTokens));
    const output = Math.max(0, Math.round(row.outputTokens));

    this.archivedTotals.promptTokens += prompt;
    this.archivedTotals.uncachedPromptTokens += uncached;
    this.archivedTotals.cachedTokens += cached;
    this.archivedTotals.outputTokens += output;
    this.archivedTotals.archivedRowCount =
      (this.archivedTotals.archivedRowCount ?? 0) + 1;
    this.archivedTotals.archivedEstimatedCostUsd =
      (this.archivedTotals.archivedEstimatedCostUsd ?? 0) + est.totalCostUsd;
    this.archivedTotals.archivedInputCostUsd =
      (this.archivedTotals.archivedInputCostUsd ?? 0) + est.inputCostUsd;
    this.archivedTotals.archivedCachedInputCostUsd =
      (this.archivedTotals.archivedCachedInputCostUsd ?? 0) +
      est.cachedInputCostUsd;
    this.archivedTotals.archivedOutputCostUsd =
      (this.archivedTotals.archivedOutputCostUsd ?? 0) + est.outputCostUsd;
    this.archivedTotals.archivedCacheSavingsUsd =
      (this.archivedTotals.archivedCacheSavingsUsd ?? 0) + est.cacheSavingsUsd;

    const frontierMap = (this.archivedTotals.archivedFrontierCostUsd ??= {});
    const frontierRates: Record<string, FrontierUnitRate> = {};
    const sliceFrontierCost: Record<string, number> = {};
    for (const benchmark of getEffectiveFrontierBenchmarks(overrides)) {
      const usd = frontierCosts[benchmark.id];
      if (Number.isFinite(usd) && usd > 0) {
        frontierMap[benchmark.id] = (frontierMap[benchmark.id] ?? 0) + usd;
        sliceFrontierCost[benchmark.id] = usd;
      }
      frontierRates[benchmark.id] = {
        inputPer1M: benchmark.inputPer1M,
        cachedInputPer1M: benchmark.cachedInputPer1M,
        outputPer1M: benchmark.outputPer1M,
      };
    }

    if (
      trackPendingDebit &&
      (prompt > 0 || uncached > 0 || cached > 0 || output > 0)
    ) {
      const slice: ArchivedPendingDebitSlice = {
        prompt,
        uncached,
        cached,
        output,
        archivedRows: 1,
        inputPer1M: est.profile.inputPer1M,
        cachedInputPer1M: est.profile.cachedInputPer1M,
        outputPer1M: est.profile.outputPer1M,
        inputCostUsd: est.inputCostUsd,
        cachedInputCostUsd: est.cachedInputCostUsd,
        outputCostUsd: est.outputCostUsd,
        totalCostUsd: est.totalCostUsd,
        cacheSavingsUsd: est.cacheSavingsUsd,
        frontierRates,
        frontierCostUsd: sliceFrontierCost,
      };
      const existing = this.archivedPendingDebits.get(row.key);
      if (existing) {
        mergeArchivedPendingSlice(existing, slice);
      } else {
        this.archivedPendingDebits.set(row.key, [slice]);
      }
    }
  }

  private debitArchivedPendingRow(
    rowKey: string,
    decUncached: number,
    decCached: number,
    decOutput: number,
  ): {
    takenPrompt: number;
    takenUncached: number;
    takenCached: number;
    takenOutput: number;
  } {
    const slices = this.archivedPendingDebits.get(rowKey);
    if (!slices || slices.length === 0) {
      return {
        takenPrompt: 0,
        takenUncached: 0,
        takenCached: 0,
        takenOutput: 0,
      };
    }

    let remUncached = Math.max(0, decUncached);
    let remCached = Math.max(0, decCached);
    let remOutput = Math.max(0, decOutput);

    let takenPrompt = 0;
    let takenUncached = 0;
    let takenCached = 0;
    let takenOutput = 0;
    let mutated = false;

    for (let i = 0; i < slices.length; ) {
      if (remUncached <= 0 && remCached <= 0 && remOutput <= 0) {
        break;
      }
      const slice = slices[i];

      const takeUncached = Math.min(slice.uncached, remUncached);
      const takeCached = Math.min(slice.cached, remCached);
      const takePrompt = takeUncached + takeCached;
      const takeOutput = Math.min(slice.output, remOutput);

      if (takeUncached === 0 && takeCached === 0 && takeOutput === 0) {
        i += 1;
        continue;
      }

      mutated = true;
      slice.uncached = Math.max(0, slice.uncached - takeUncached);
      slice.cached = Math.max(0, slice.cached - takeCached);
      slice.prompt = slice.uncached + slice.cached;
      slice.output = Math.max(0, slice.output - takeOutput);

      const sliceDrained =
        slice.prompt === 0 &&
        slice.uncached === 0 &&
        slice.cached === 0 &&
        slice.output === 0;

      let decInputUsd: number;
      let decCachedUsd: number;
      let decOutputUsd: number;
      let decTotalUsd: number;
      let decSavingsUsd: number;

      if (sliceDrained) {
        decInputUsd = slice.inputCostUsd;
        decCachedUsd = slice.cachedInputCostUsd;
        decOutputUsd = slice.outputCostUsd;
        decTotalUsd = slice.totalCostUsd;
        decSavingsUsd = slice.cacheSavingsUsd;
      } else {
        decInputUsd = Math.min(
          slice.inputCostUsd,
          (takeUncached / 1_000_000) * slice.inputPer1M,
        );
        decCachedUsd = Math.min(
          slice.cachedInputCostUsd,
          (takeCached / 1_000_000) * slice.cachedInputPer1M,
        );
        decOutputUsd = Math.min(
          slice.outputCostUsd,
          (takeOutput / 1_000_000) * slice.outputPer1M,
        );
        decTotalUsd = Math.min(
          slice.totalCostUsd,
          decInputUsd + decCachedUsd + decOutputUsd,
        );
        decSavingsUsd = Math.min(
          slice.cacheSavingsUsd,
          (takeCached / 1_000_000) *
            Math.max(0, slice.inputPer1M - slice.cachedInputPer1M),
        );
      }

      slice.inputCostUsd = Math.max(0, slice.inputCostUsd - decInputUsd);
      slice.cachedInputCostUsd = Math.max(
        0,
        slice.cachedInputCostUsd - decCachedUsd,
      );
      slice.outputCostUsd = Math.max(0, slice.outputCostUsd - decOutputUsd);
      slice.totalCostUsd = Math.max(0, slice.totalCostUsd - decTotalUsd);
      slice.cacheSavingsUsd = Math.max(0, slice.cacheSavingsUsd - decSavingsUsd);

      this.archivedTotals.promptTokens = Math.max(
        0,
        this.archivedTotals.promptTokens - takePrompt,
      );
      this.archivedTotals.uncachedPromptTokens = Math.max(
        0,
        this.archivedTotals.uncachedPromptTokens - takeUncached,
      );
      this.archivedTotals.cachedTokens = Math.max(
        0,
        this.archivedTotals.cachedTokens - takeCached,
      );
      this.archivedTotals.outputTokens = Math.max(
        0,
        this.archivedTotals.outputTokens - takeOutput,
      );
      this.archivedTotals.archivedInputCostUsd = Math.max(
        0,
        (this.archivedTotals.archivedInputCostUsd ?? 0) - decInputUsd,
      );
      this.archivedTotals.archivedCachedInputCostUsd = Math.max(
        0,
        (this.archivedTotals.archivedCachedInputCostUsd ?? 0) - decCachedUsd,
      );
      this.archivedTotals.archivedOutputCostUsd = Math.max(
        0,
        (this.archivedTotals.archivedOutputCostUsd ?? 0) - decOutputUsd,
      );
      this.archivedTotals.archivedEstimatedCostUsd = Math.max(
        0,
        (this.archivedTotals.archivedEstimatedCostUsd ?? 0) - decTotalUsd,
      );
      this.archivedTotals.archivedCacheSavingsUsd = Math.max(
        0,
        (this.archivedTotals.archivedCacheSavingsUsd ?? 0) - decSavingsUsd,
      );

      const frontierMap = (this.archivedTotals.archivedFrontierCostUsd ??= {});
      const benchIds = new Set([
        ...Object.keys(slice.frontierCostUsd),
        ...Object.keys(slice.frontierRates),
      ]);
      for (const benchId of benchIds) {
        const sliceRem = slice.frontierCostUsd[benchId] ?? 0;
        let decFrontier: number;
        if (sliceDrained) {
          decFrontier = sliceRem;
        } else {
          const rates = slice.frontierRates[benchId];
          const computed = rates
            ? (takeUncached / 1_000_000) * rates.inputPer1M +
              (takeCached / 1_000_000) * rates.cachedInputPer1M +
              (takeOutput / 1_000_000) * rates.outputPer1M
            : 0;
          decFrontier = Math.min(sliceRem, computed);
        }
        if (decFrontier > 0) {
          slice.frontierCostUsd[benchId] = Math.max(0, sliceRem - decFrontier);
          const nextArchF = Math.max(
            0,
            (frontierMap[benchId] ?? 0) - decFrontier,
          );
          if (nextArchF <= 1e-15) {
            delete frontierMap[benchId];
          } else {
            frontierMap[benchId] = nextArchF;
          }
        }
      }

      takenPrompt += takePrompt;
      takenUncached += takeUncached;
      takenCached += takeCached;
      takenOutput += takeOutput;

      remUncached = Math.max(0, remUncached - takeUncached);
      remCached = Math.max(0, remCached - takeCached);
      remOutput = Math.max(0, remOutput - takeOutput);

      if (sliceDrained) {
        if (slice.archivedRows > 0) {
          this.archivedTotals.archivedRowCount = Math.max(
            0,
            (this.archivedTotals.archivedRowCount ?? 0) - slice.archivedRows,
          );
        }
        slices.splice(i, 1);
      } else {
        i += 1;
      }
    }

    if (slices.length === 0) {
      this.archivedPendingDebits.delete(rowKey);
    }

    if (
      mutated &&
      this.archivedTotals.promptTokens === 0 &&
      this.archivedTotals.uncachedPromptTokens === 0 &&
      this.archivedTotals.cachedTokens === 0 &&
      this.archivedTotals.outputTokens === 0
    ) {
      this.archivedTotals.archivedEstimatedCostUsd = 0;
      this.archivedTotals.archivedInputCostUsd = 0;
      this.archivedTotals.archivedCachedInputCostUsd = 0;
      this.archivedTotals.archivedOutputCostUsd = 0;
      this.archivedTotals.archivedCacheSavingsUsd = 0;
      this.archivedTotals.archivedFrontierCostUsd = {};
    }

    if (mutated) {
      this.markDirty();
    }

    return { takenPrompt, takenUncached, takenCached, takenOutput };
  }

  /**
   * Reclassify previously uncached prompt tokens into cached prompt tokens directly
   * inside `archivedTotals` when a row that already rolled into the archive receives
   * a late-arriving cached counter. Conserves exact lifetime tokens, matched API cost,
   * cache savings, and frontier benchmark costs.
   */
  private reclassifyArchivedRowUncachedToCached(
    rowKey: string,
    reqCount: number,
  ): number {
    if (reqCount <= 0) return 0;
    const slices = this.archivedPendingDebits.get(rowKey);
    if (!slices || slices.length === 0) return 0;

    let rem = Math.round(reqCount);
    let totalMoved = 0;

    for (const slice of slices) {
      if (rem <= 0) break;
      const move = Math.min(slice.uncached, rem);
      if (move <= 0) continue;

      const decInputUsd =
        move === slice.uncached
          ? slice.inputCostUsd
          : Math.min(slice.inputCostUsd, (move / 1_000_000) * slice.inputPer1M);
      const addCachedUsd = (move / 1_000_000) * slice.cachedInputPer1M;
      const addSavingsUsd =
        (move / 1_000_000) *
        Math.max(0, slice.inputPer1M - slice.cachedInputPer1M);

      slice.uncached -= move;
      slice.cached += move;
      slice.inputCostUsd = Math.max(0, slice.inputCostUsd - decInputUsd);
      slice.cachedInputCostUsd += addCachedUsd;
      slice.totalCostUsd = Math.max(
        0,
        slice.inputCostUsd + slice.cachedInputCostUsd + slice.outputCostUsd,
      );
      slice.cacheSavingsUsd += addSavingsUsd;

      this.archivedTotals.uncachedPromptTokens = Math.max(
        0,
        this.archivedTotals.uncachedPromptTokens - move,
      );
      this.archivedTotals.cachedTokens += move;
      this.archivedTotals.archivedInputCostUsd = Math.max(
        0,
        (this.archivedTotals.archivedInputCostUsd ?? 0) - decInputUsd,
      );
      this.archivedTotals.archivedCachedInputCostUsd =
        (this.archivedTotals.archivedCachedInputCostUsd ?? 0) + addCachedUsd;
      this.archivedTotals.archivedEstimatedCostUsd = Math.max(
        0,
        (this.archivedTotals.archivedEstimatedCostUsd ?? 0) -
          decInputUsd +
          addCachedUsd,
      );
      this.archivedTotals.archivedCacheSavingsUsd =
        (this.archivedTotals.archivedCacheSavingsUsd ?? 0) + addSavingsUsd;

      const frontierMap = (this.archivedTotals.archivedFrontierCostUsd ??= {});
      const benchIds = new Set([
        ...Object.keys(slice.frontierCostUsd),
        ...Object.keys(slice.frontierRates),
      ]);
      for (const benchId of benchIds) {
        const rates = slice.frontierRates[benchId];
        if (!rates) continue;
        const deltaFrontier =
          (move / 1_000_000) * (rates.cachedInputPer1M - rates.inputPer1M);
        const nextSliceF = Math.max(
          0,
          (slice.frontierCostUsd[benchId] ?? 0) + deltaFrontier,
        );
        if (nextSliceF <= 1e-15) {
          delete slice.frontierCostUsd[benchId];
        } else {
          slice.frontierCostUsd[benchId] = nextSliceF;
        }
        const nextArchF = Math.max(
          0,
          (frontierMap[benchId] ?? 0) + deltaFrontier,
        );
        if (nextArchF <= 1e-15) {
          delete frontierMap[benchId];
        } else {
          frontierMap[benchId] = nextArchF;
        }
      }

      totalMoved += move;
      rem -= move;
    }

    if (totalMoved > 0) {
      const parts = rowKey.split("::");
      if (parts.length >= 3) {
        this.pendingArchivedReclass.push({
          rowKey,
          backend: normalizeBackendId(parts[1]),
          model: parts.slice(2).join("::"),
          count: totalMoved,
        });
      }
      this.markDirty();
    }
    return totalMoved;
  }

  /**
   * Debit `decPrompt` inclusive prompt tokens from archived debit slices of `rowKey`
   * (consuming uncached first, then cached). Any `takenCached` returned represents
   * cached tokens that spilled out of the archived slice and must move into `deferredCached`.
   */
  private debitArchivedPendingRowPrompt(
    rowKey: string,
    decPrompt: number,
  ): {
    takenPrompt: number;
    takenUncached: number;
    takenCached: number;
  } {
    const slices = this.archivedPendingDebits.get(rowKey);
    if (!slices || slices.length === 0 || decPrompt <= 0) {
      return { takenPrompt: 0, takenUncached: 0, takenCached: 0 };
    }

    let remPrompt = Math.max(0, Math.round(decPrompt));
    let takenPrompt = 0;
    let takenUncached = 0;
    let takenCached = 0;

    while (remPrompt > 0) {
      const currentSlices = this.archivedPendingDebits.get(rowKey);
      if (!currentSlices || currentSlices.length === 0) break;
      const slice = currentSlices.find((s) => s.prompt > 0);
      if (!slice) break;

      const takeP = Math.min(slice.prompt, remPrompt);
      const takeU = Math.min(slice.uncached, takeP);
      const takeC = Math.min(slice.cached, takeP - takeU);
      if (takeU === 0 && takeC === 0) break;

      const res = this.debitArchivedPendingRow(rowKey, takeU, takeC, 0);
      if (res.takenPrompt === 0) break;
      takenPrompt += res.takenPrompt;
      takenUncached += res.takenUncached;
      takenCached += res.takenCached;
      remPrompt = Math.max(0, remPrompt - res.takenPrompt);
    }

    return { takenPrompt, takenUncached, takenCached };
  }

  /**
   * Reclassify previously cached prompt tokens back into uncached prompt tokens directly
   * inside `archivedTotals` when a pending source row that rolled into the archive loses
   * pending cached coverage during per-model cached reconciliation. Conserves exact
   * lifetime tokens, matched API cost, cache savings, and frontier benchmark costs.
   */
  private reclassifyArchivedRowCachedToUncached(
    rowKey: string,
    reqCount: number,
  ): number {
    if (reqCount <= 0) return 0;
    const slices = this.archivedPendingDebits.get(rowKey);
    if (!slices || slices.length === 0) return 0;

    let rem = Math.round(reqCount);
    let totalMoved = 0;

    for (const slice of slices) {
      if (rem <= 0) break;
      const move = Math.min(slice.cached, rem);
      if (move <= 0) continue;

      const decCachedUsd =
        move === slice.cached
          ? slice.cachedInputCostUsd
          : Math.min(
              slice.cachedInputCostUsd,
              (move / 1_000_000) * slice.cachedInputPer1M,
            );
      const addInputUsd = (move / 1_000_000) * slice.inputPer1M;
      const decSavingsUsd =
        move === slice.cached
          ? slice.cacheSavingsUsd
          : Math.min(
              slice.cacheSavingsUsd,
              (move / 1_000_000) *
                Math.max(0, slice.inputPer1M - slice.cachedInputPer1M),
            );

      slice.cached -= move;
      slice.uncached += move;
      slice.cachedInputCostUsd = Math.max(
        0,
        slice.cachedInputCostUsd - decCachedUsd,
      );
      slice.inputCostUsd += addInputUsd;
      slice.totalCostUsd = Math.max(
        0,
        slice.inputCostUsd + slice.cachedInputCostUsd + slice.outputCostUsd,
      );
      slice.cacheSavingsUsd = Math.max(0, slice.cacheSavingsUsd - decSavingsUsd);

      this.archivedTotals.cachedTokens = Math.max(
        0,
        this.archivedTotals.cachedTokens - move,
      );
      this.archivedTotals.uncachedPromptTokens += move;
      this.archivedTotals.archivedCachedInputCostUsd = Math.max(
        0,
        (this.archivedTotals.archivedCachedInputCostUsd ?? 0) - decCachedUsd,
      );
      this.archivedTotals.archivedInputCostUsd =
        (this.archivedTotals.archivedInputCostUsd ?? 0) + addInputUsd;
      this.archivedTotals.archivedEstimatedCostUsd = Math.max(
        0,
        (this.archivedTotals.archivedEstimatedCostUsd ?? 0) -
          decCachedUsd +
          addInputUsd,
      );
      this.archivedTotals.archivedCacheSavingsUsd = Math.max(
        0,
        (this.archivedTotals.archivedCacheSavingsUsd ?? 0) - decSavingsUsd,
      );

      const frontierMap = (this.archivedTotals.archivedFrontierCostUsd ??= {});
      const benchIds = new Set([
        ...Object.keys(slice.frontierCostUsd),
        ...Object.keys(slice.frontierRates),
      ]);
      for (const benchId of benchIds) {
        const rates = slice.frontierRates[benchId];
        if (!rates) continue;
        const deltaFrontier =
          (move / 1_000_000) * (rates.inputPer1M - rates.cachedInputPer1M);
        const nextSliceF = Math.max(
          0,
          (slice.frontierCostUsd[benchId] ?? 0) + deltaFrontier,
        );
        if (nextSliceF <= 1e-15) {
          delete slice.frontierCostUsd[benchId];
        } else {
          slice.frontierCostUsd[benchId] = nextSliceF;
        }
        const nextArchF = Math.max(
          0,
          (frontierMap[benchId] ?? 0) + deltaFrontier,
        );
        if (nextArchF <= 1e-15) {
          delete frontierMap[benchId];
        } else {
          frontierMap[benchId] = nextArchF;
        }
      }

      totalMoved += move;
      rem -= move;
    }

    if (totalMoved > 0) {
      this.markDirty();
    }
    return totalMoved;
  }

  private recordEvictedBaseline(key: string): void {
    if (this.evictedBaselines.size >= MAX_EVICTED_BASELINE_GUARDS) {
      // Evict oldest inserted guard and remember that overflow occurred
      const oldest = this.evictedBaselines.values().next().value;
      if (oldest !== undefined) {
        this.evictedBaselines.delete(oldest);
      }
      this.evictedBaselineOverflow = true;
    }
    this.evictedBaselines.add(key);
  }

  private baselineHasLiveRow(baseKey: string): boolean {
    const parts = baseKey.split("::");
    if (parts.length >= 4) {
      // modelBaselines: nodeId::engineId::family::model -> rowKey: nodeId::backend::model
      const model = parts.slice(3).join("::");
      for (const backend of expandFamilyBackends(parts[2])) {
        const rowKey = `${parts[0]}::${backend}::${model}`;
        const row = this.rows.get(rowKey);
        if (row && row.promptTokens + row.outputTokens > 0) {
          return true;
        }
      }
      return false;
    }
    if (parts.length >= 3) {
      // engineBaselines: nodeId::engineId::family -> check if any row exists for nodeId::backend::
      const prefixes = expandFamilyBackends(parts[2]).map(
        (b) => `${parts[0]}::${b}::`,
      );
      for (const [rk, row] of this.rows.entries()) {
        if (
          prefixes.some((prefix) => rk.startsWith(prefix)) &&
          row.promptTokens + row.outputTokens > 0
        ) {
          return true;
        }
      }
    }
    return false;
  }

  /**
   * Bound presentation rows without EVER losing lifetime fleet totals or API cost
   * estimates (evicted rows are rolled into `archivedTotals` with exact cost rollups).
   * Active/recent baselines are preserved first, and evicted baselines are guarded so
   * returning keys re-seed cleanly without full-counter recount spikes.
   */
  private prunePresentationRows(): void {
    // Bound presentation rows while preserving lifetime totals + cost rollups in archivedTotals.
    // Prefer evicting zero-token and settled (non-pending) rows before rows holding active
    // pending reconciliation coverage; if a pending row must still be evicted (>500 pending rows),
    // archiveRow records its exact debit slice so later reclassification debits archivedTotals atomically.
    if (this.rows.size > MAX_ROWS) {
      const pendingRowKeys = this.collectPendingRowKeys();
      const liveBaselineRowKeys = this.collectLiveModelBaselineRowKeys();
      const deferredOwnedRowKeys = this.collectDeferredOwnedRowKeys();
      const sorted = Array.from(this.rows.entries()).sort((a, b) => {
        const aZero = a[1].outputTokens + a[1].promptTokens === 0 ? 0 : 1;
        const bZero = b[1].outputTokens + b[1].promptTokens === 0 ? 0 : 1;
        if (aZero !== bZero) return aZero - bZero;
        const aPending = pendingRowKeys.has(a[0]) ? 1 : 0;
        const bPending = pendingRowKeys.has(b[0]) ? 1 : 0;
        if (aPending !== bPending) return aPending - bPending;
        return a[1].lastUpdatedTs - b[1].lastUpdatedTs;
      });
      const excess = this.rows.size - MAX_ROWS;
      for (let i = 0; i < excess; i++) {
        const [evictKey, evictedRow] = sorted[i];
        const keepDebit =
          pendingRowKeys.has(evictKey) ||
          liveBaselineRowKeys.has(evictKey) ||
          deferredOwnedRowKeys.has(evictKey);
        this.archiveRow(evictedRow, keepDebit);
        this.rows.delete(evictKey);
        if (!keepDebit && !this.archivedPendingDebits.has(evictKey)) {
          this.rowOwners.delete(evictKey);
        }
      }
      this.markDirty();
    }

    // Safety cap on extreme baseline cardinality (no TTL expiration; preserve active/recent rows first)
    let pendingEvicted = false;
    for (const map of [this.modelBaselines, this.engineBaselines]) {
      if (map.size > MAX_BASELINES) {
        const sorted = Array.from(map.entries()).sort((a, b) => {
          const aLive = this.baselineHasLiveRow(a[0]) ? 1 : 0;
          const bLive = this.baselineHasLiveRow(b[0]) ? 1 : 0;
          if (aLive !== bLive) return aLive - bLive;
          return a[1].lastSeenTs - b[1].lastSeenTs;
        });
        const excess = map.size - MAX_BASELINES;
        for (let i = 0; i < excess; i++) {
          const evictedKey = sorted[i][0];
          map.delete(evictedKey);
          if (map === this.engineBaselines) {
            if (this.pendingAggregateCredits.delete(evictedKey)) {
              pendingEvicted = true;
            }
            this.dailyPendingLedger.delete(evictedKey);
            this.deferredCached.delete(evictedKey);
          } else {
            pendingEvicted = true;
          }
          this.recordEvictedBaseline(evictedKey);
        }
        this.markDirty();
      }
    }

    if (this.pendingAggregateCredits.size > MAX_BASELINES) {
      const sorted = Array.from(this.pendingAggregateCredits.entries())
        .map(([engKey, byTarget]) => {
          let maxTs = 0;
          for (const entry of byTarget.values()) {
            if (entry.lastSeenTs > maxTs) maxTs = entry.lastSeenTs;
          }
          return { engKey, maxTs };
        })
        .sort((a, b) => a.maxTs - b.maxTs);
      const excess = this.pendingAggregateCredits.size - MAX_BASELINES;
      for (let i = 0; i < excess; i++) {
        this.pendingAggregateCredits.delete(sorted[i].engKey);
        this.dailyPendingLedger.delete(sorted[i].engKey);
        pendingEvicted = true;
      }
      this.markDirty();
    }

    if (pendingEvicted) {
      this.pruneUnreferencedArchivedDebits();
    }
  }

  /**
   * Async atomic write serialized through a promise queue (zero sync writeFileSync).
   * Preserves `dirty = true` on failure so writes are safely retried.
   */
  save(): Promise<void> {
    if (this.readOnly) return Promise.resolve();
    this.prunePresentationRows();
    const targetVersion = this.saveVersion;

    let serializedPending: Record<string, Record<string, PendingCredit>> | undefined;
    if (this.pendingAggregateCredits.size > 0) {
      serializedPending = {};
      for (const [engKey, byTarget] of this.pendingAggregateCredits.entries()) {
        if (byTarget.size === 0) continue;
        const inner: Record<string, PendingCredit> = {};
        for (const [targetModel, entry] of byTarget.entries()) {
          inner[targetModel] = { ...entry };
        }
        serializedPending[engKey] = inner;
      }
      if (Object.keys(serializedPending).length === 0) {
        serializedPending = undefined;
      }
    }

    let serializedArchivedDebits:
      | Record<string, ArchivedPendingDebitSlice[]>
      | undefined;
    if (this.archivedPendingDebits.size > 0) {
      serializedArchivedDebits = {};
      for (const [rowKey, slices] of this.archivedPendingDebits.entries()) {
        if (slices.length === 0) continue;
        serializedArchivedDebits[rowKey] = slices.map((s) => ({
          ...s,
          frontierRates: Object.fromEntries(
            Object.entries(s.frontierRates).map(([k, v]) => [k, { ...v }]),
          ),
          frontierCostUsd: { ...s.frontierCostUsd },
        }));
      }
      if (Object.keys(serializedArchivedDebits).length === 0) {
        serializedArchivedDebits = undefined;
      }
    }

    let serializedDeferredCached: Record<string, number> | undefined;
    if (this.deferredCached.size > 0) {
      serializedDeferredCached = {};
      for (const [engKey, val] of this.deferredCached.entries()) {
        if (val > 0) serializedDeferredCached[engKey] = val;
      }
      if (Object.keys(serializedDeferredCached).length === 0) {
        serializedDeferredCached = undefined;
      }
    }

    let serializedRowOwners: Record<string, string[]> | undefined;
    if (this.rowOwners.size > 0) {
      serializedRowOwners = {};
      for (const [rowKey, owners] of this.rowOwners.entries()) {
        if (
          owners.size === 0 ||
          (!this.rows.has(rowKey) && !this.archivedPendingDebits.has(rowKey))
        ) {
          continue;
        }
        serializedRowOwners[rowKey] = Array.from(owners.values());
      }
      if (Object.keys(serializedRowOwners).length === 0) {
        serializedRowOwners = undefined;
      }
    }

    let serializedDailyBuckets: Record<string, DailyTokenBucket> | undefined;
    if (this.dailyBuckets.size > 0) {
      serializedDailyBuckets = {};
      const sortedKeys = Array.from(this.dailyBuckets.keys()).sort();
      for (const dateKey of sortedKeys) {
        const b = this.dailyBuckets.get(dateKey)!;
        serializedDailyBuckets[dateKey] = {
          ...b,
          ...(b.models ? { models: b.models.map((m) => ({ ...m })) } : {}),
          ...(b.overflow ? { overflow: { ...b.overflow } } : {}),
        };
      }
    }

    let serializedDailyUncachedLedger:
      | Record<string, Record<string, number>>
      | undefined;
    if (this.dailyUncachedLedger.size > 0) {
      serializedDailyUncachedLedger = {};
      for (const [rk, byDate] of this.dailyUncachedLedger.entries()) {
        if (byDate.size === 0) continue;
        const inner: Record<string, number> = {};
        for (const [dateKey, amt] of byDate.entries()) {
          if (amt > 0 && this.dailyBuckets.has(dateKey)) {
            inner[dateKey] = amt;
          }
        }
        if (Object.keys(inner).length > 0) {
          serializedDailyUncachedLedger[rk] = inner;
        }
      }
      if (Object.keys(serializedDailyUncachedLedger).length === 0) {
        serializedDailyUncachedLedger = undefined;
      }
    }

    let serializedDailyPendingLedger:
      | Record<string, Record<string, Record<string, DailyPendingEntry>>>
      | undefined;
    if (this.dailyPendingLedger.size > 0) {
      serializedDailyPendingLedger = {};
      for (const [engKey, bySource] of this.dailyPendingLedger.entries()) {
        const activePending = this.pendingAggregateCredits.get(engKey);
        if (!activePending || bySource.size === 0) continue;
        const sourceObj: Record<string, Record<string, DailyPendingEntry>> = {};
        for (const [sourceModel, byDate] of bySource.entries()) {
          if (!activePending.has(sourceModel) || byDate.size === 0) continue;
          const dateObj: Record<string, DailyPendingEntry> = {};
          for (const [dateKey, entry] of byDate.entries()) {
            if (
              this.dailyBuckets.has(dateKey) &&
              (entry.prompt > 0 ||
                entry.uncached > 0 ||
                entry.cached > 0 ||
                entry.output > 0)
            ) {
              dateObj[dateKey] = { ...entry };
            }
          }
          if (Object.keys(dateObj).length > 0) {
            sourceObj[sourceModel] = dateObj;
          }
        }
        if (Object.keys(sourceObj).length > 0) {
          serializedDailyPendingLedger[engKey] = sourceObj;
        }
      }
      if (Object.keys(serializedDailyPendingLedger).length === 0) {
        serializedDailyPendingLedger = undefined;
      }
    }

    let serializedDailyOverflowModelKeys: Record<string, string[]> | undefined;
    if (this.dailyOverflowModelKeys.size > 0) {
      serializedDailyOverflowModelKeys = {};
      for (const [dateKey, keys] of this.dailyOverflowModelKeys.entries()) {
        if (keys.size === 0) continue;
        const b = this.dailyBuckets.get(dateKey);
        if (!b || !b.overflow) continue;
        serializedDailyOverflowModelKeys[dateKey] = Array.from(keys.values());
      }
      if (Object.keys(serializedDailyOverflowModelKeys).length === 0) {
        serializedDailyOverflowModelKeys = undefined;
      }
    }

    const payload: PersistedTokens = {
      schemaVersion: SCHEMA_VERSION,
      savedAt: Date.now(),
      rows: Array.from(this.rows.values()).map((r) => ({ ...r })),
      archivedTotals: {
        ...this.archivedTotals,
        archivedFrontierCostUsd: {
          ...(this.archivedTotals.archivedFrontierCostUsd ?? {}),
        },
      },
      modelBaselines: Object.fromEntries(this.modelBaselines.entries()),
      engineBaselines: Object.fromEntries(
        Array.from(this.engineBaselines.entries()).map(([k, v]) => [
          k,
          cloneCounterBaseline(v),
        ]),
      ),
      engineSources: Object.fromEntries(this.engineSources.entries()),
      ...(serializedPending
        ? { pendingAggregateCredits: serializedPending }
        : {}),
      ...(serializedDeferredCached
        ? { deferredCached: serializedDeferredCached }
        : {}),
      ...(serializedRowOwners ? { rowOwners: serializedRowOwners } : {}),
      ...(serializedArchivedDebits
        ? { archivedPendingDebits: serializedArchivedDebits }
        : {}),
      ...(serializedDailyBuckets
        ? { dailyBuckets: serializedDailyBuckets }
        : {}),
      ...(serializedDailyUncachedLedger
        ? { dailyUncachedLedger: serializedDailyUncachedLedger }
        : {}),
      ...(serializedDailyPendingLedger
        ? { dailyPendingLedger: serializedDailyPendingLedger }
        : {}),
      ...(serializedDailyOverflowModelKeys
        ? { dailyOverflowModelKeys: serializedDailyOverflowModelKeys }
        : {}),
      ...(this.hasUndatedLegacyTotals ? { hasUndatedLegacyTotals: true } : {}),
      ...(this.fleetPeaks.peakDecodeTps !== null ||
      this.fleetPeaks.peakPrefillTps !== null
        ? { fleetPeaks: { ...this.fleetPeaks } }
        : {}),
      ...(this.evictedBaselines.size > 0
        ? { evictedBaselines: Array.from(this.evictedBaselines.values()) }
        : {}),
      ...(this.evictedBaselineOverflow
        ? { evictedBaselineOverflow: true }
        : {}),
    };
    const serialized = JSON.stringify(payload, null, 2);
    const seq = ++this.saveSeq;
    const tmp = `${this.filePath}.tmp.${process.pid}.${seq}`;

    this.writeQueue = this.writeQueue
      .catch(() => undefined)
      .then(async () => {
        try {
          await fsp.mkdir(path.dirname(this.filePath), { recursive: true });
          await fsp.writeFile(tmp, serialized, "utf8");
          await fsp.rename(tmp, this.filePath);
          if (targetVersion > this.savedVersion) {
            this.savedVersion = targetVersion;
          }
          if (this.savedVersion >= this.saveVersion) {
            this.dirty = false;
          }
        } catch (err) {
          this.dirty = true;
          await fsp.unlink(tmp).catch(() => undefined);
          console.error("[tokenStore] Failed to save tokens.json:", err);
        }
      });

    return this.writeQueue;
  }

  /**
   * Invalidate live counter baselines for a node whose target identity changed
   * (`host`/`platform`/`connection` changed) WITHOUT erasing historical token rows.
   */
  invalidateNodeBaselines(nodeId: string): void {
    const prefix = `${nodeId}::`;
    let changed = false;

    for (const key of Array.from(this.modelBaselines.keys())) {
      if (key.startsWith(prefix)) {
        this.modelBaselines.delete(key);
        changed = true;
      }
    }
    for (const key of Array.from(this.engineBaselines.keys())) {
      if (key.startsWith(prefix)) {
        this.engineBaselines.delete(key);
        changed = true;
      }
    }
    for (const key of Array.from(this.engineSources.keys())) {
      if (key.startsWith(prefix)) {
        this.engineSources.delete(key);
        changed = true;
      }
    }
    for (const key of Array.from(this.pendingAggregateCredits.keys())) {
      if (key.startsWith(prefix)) {
        this.pendingAggregateCredits.delete(key);
        changed = true;
      }
    }
    for (const key of Array.from(this.dailyPendingLedger.keys())) {
      if (key.startsWith(prefix)) {
        this.dailyPendingLedger.delete(key);
        changed = true;
      }
    }
    for (const key of Array.from(this.deferredCached.keys())) {
      if (key.startsWith(prefix)) {
        this.deferredCached.delete(key);
        changed = true;
      }
    }
    for (const key of Array.from(this.rowOwners.keys())) {
      if (key.startsWith(prefix)) {
        this.rowOwners.delete(key);
        changed = true;
      }
    }
    for (const key of Array.from(this.archivedPendingDebits.keys())) {
      if (key.startsWith(prefix)) {
        this.archivedPendingDebits.delete(key);
        changed = true;
      }
    }
    for (const key of Array.from(this.evictedBaselines.values())) {
      if (key.startsWith(prefix)) {
        this.evictedBaselines.delete(key);
        changed = true;
      }
    }
    for (const key of Array.from(this.legacyRowBaselines.keys())) {
      if (key.startsWith(prefix)) {
        this.legacyRowBaselines.delete(key);
      }
    }
    for (const key of Array.from(this.legacyMigratingRowKeys.values())) {
      if (key.startsWith(prefix)) {
        this.legacyMigratingRowKeys.delete(key);
      }
    }

    if (changed) {
      this.markDirty();
    }
  }

  /**
   * Archive a deleted node's historical token rows into `archivedTotals` (including
   * exact archived cost rollups) and clear its live baselines.
   */
  removeNode(nodeId: string): void {
    const prefix = `${nodeId}::`;
    let changed = false;

    for (const [key, row] of Array.from(this.rows.entries())) {
      if (key.startsWith(prefix)) {
        this.archiveRow(row);
        this.rows.delete(key);
        changed = true;
      }
    }
    for (const key of Array.from(this.dailyUncachedLedger.keys())) {
      if (key.startsWith(prefix)) {
        this.dailyUncachedLedger.delete(key);
        changed = true;
      }
    }

    this.invalidateNodeBaselines(nodeId);

    if (changed) {
      this.markDirty();
    }
  }

  private applyRowDelta(
    engBaseKey: string,
    nodeId: string,
    nodeName: string,
    backend: EngineSnapshot["backend"],
    model: string,
    promptDelta: number,
    uncachedPromptDelta: number,
    cachedDelta: number,
    outputDelta: number,
    attribution: TokenTotalRow["attribution"],
    decodeTps: number | null,
    prefillTps: number | null,
    now: number,
    deferPrune = false,
  ): void {
    const rowKey = `${nodeId}::${backend}::${model}`;
    let row = this.rows.get(rowKey);
    if (!row) {
      const safePrompt = Math.max(0, promptDelta);
      const safeOutput = Math.max(0, outputDelta);
      let safeUncached: number;
      let safeCached: number;
      if (uncachedPromptDelta < 0) {
        const negU = -uncachedPromptDelta;
        const posC = Math.max(0, cachedDelta);
        // Any excess of (-uncachedPromptDelta) over cachedDelta corresponds to
        // cached tokens already credited on an earlier engine-wide poll: debit
        // that pure uncached excess from archived slices if present.
        const pureUncachedDebit = Math.max(0, negU - posC);
        if (pureUncachedDebit > 0) {
          this.debitArchivedPendingRow(rowKey, pureUncachedDebit, 0, 0);
        }
        const reclassReq = Math.min(negU, posC);
        // Reclassify archived uncached tokens into cached first, then apply the
        // remaining delta to the new live row.
        const archReclass =
          reclassReq > 0
            ? this.reclassifyArchivedRowUncachedToCached(rowKey, reclassReq)
            : 0;
        const remCached = Math.max(0, posC - archReclass);
        safeCached = Math.min(remCached, safePrompt);
        safeUncached = Math.max(0, safePrompt - safeCached);
        if (
          safePrompt === 0 &&
          safeUncached === 0 &&
          safeCached === 0 &&
          safeOutput === 0 &&
          !(decodeTps !== null && Number.isFinite(decodeTps) && decodeTps > 0) &&
          !(prefillTps !== null && Number.isFinite(prefillTps) && prefillTps > 0)
        ) {
          if (!deferPrune) {
            this.prunePresentationRows();
          }
          return;
        }
      } else {
        safeUncached = Math.max(0, uncachedPromptDelta);
        safeCached = Math.max(0, cachedDelta);
      }
      row = {
        key: rowKey,
        nodeId,
        nodeName,
        backend,
        model,
        promptTokens: safePrompt,
        uncachedPromptTokens: safeUncached,
        cachedTokens: safeCached,
        outputTokens: safeOutput,
        attribution,
        peakDecodeTps: sanitizePeakDecode(decodeTps),
        peakPrefillTps: sanitizePeakPrefill(prefillTps),
        firstSeenTs: now,
        lastUpdatedTs: now,
      };
      this.rows.set(rowKey, row);
      this.recordRowOwner(rowKey, engBaseKey);
      this.markDirty();
      if (!deferPrune) {
        this.prunePresentationRows();
      }
      return;
    }

    this.recordRowOwner(rowKey, engBaseKey);
    let changed = false;
    if (row.nodeName !== nodeName) {
      row.nodeName = nodeName;
      changed = true;
    }
    if (attribution && row.attribution !== attribution) {
      // Preserve higher-precision attribution if already per-model unless explicitly unattributed
      if (
        !row.attribution ||
        attribution === "per-model" ||
        attribution === "unattributed"
      ) {
        row.attribution = attribution;
        changed = true;
      }
    }
    if (promptDelta > 0) {
      row.promptTokens += promptDelta;
      changed = true;
    }

    if (uncachedPromptDelta < 0) {
      // Late-arriving cached counter on an inclusive prompt engine:
      // 1) Pure uncached debit (when cached tokens were already credited via an
      //    earlier engine-wide poll, so `-uncachedPromptDelta > cachedDelta`).
      // 2) Reclassification of previously uncached tokens into newly credited cached.
      const negU = -uncachedPromptDelta;
      const posC = Math.max(0, cachedDelta);
      const pureUncachedDebit = Math.max(0, negU - posC);
      const reclassReq = Math.min(negU, posC);

      let currentUncached =
        typeof row.uncachedPromptTokens === "number" &&
        Number.isFinite(row.uncachedPromptTokens)
          ? row.uncachedPromptTokens
          : Math.max(0, row.promptTokens - row.cachedTokens);

      if (pureUncachedDebit > 0) {
        const liveDebit = Math.min(currentUncached, pureUncachedDebit);
        currentUncached -= liveDebit;
        row.uncachedPromptTokens = currentUncached;
        row.promptTokens = Math.max(0, row.promptTokens - liveDebit);
        const remDebit = pureUncachedDebit - liveDebit;
        if (remDebit > 0) {
          this.debitArchivedPendingRow(rowKey, remDebit, 0, 0);
        }
      }

      const liveReclass = Math.min(currentUncached, reclassReq);
      const remReclass = reclassReq - liveReclass;
      const archReclass =
        remReclass > 0
          ? this.reclassifyArchivedRowUncachedToCached(rowKey, remReclass)
          : 0;
      const unreclassifiedExcess = remReclass - archReclass;
      row.uncachedPromptTokens = Math.max(0, currentUncached - liveReclass);
      const effectiveCachedDelta = Math.max(
        0,
        posC - archReclass - unreclassifiedExcess,
      );
      if (effectiveCachedDelta > 0) {
        row.cachedTokens += effectiveCachedDelta;
      }
      changed = true;
    } else {
      if (uncachedPromptDelta > 0) {
        row.uncachedPromptTokens =
          (row.uncachedPromptTokens ??
            Math.max(0, row.promptTokens - row.cachedTokens)) +
          uncachedPromptDelta;
        changed = true;
      } else if (row.uncachedPromptTokens === undefined) {
        row.uncachedPromptTokens = Math.max(
          0,
          row.promptTokens - row.cachedTokens,
        );
        changed = true;
      }
      if (cachedDelta > 0) {
        row.cachedTokens += cachedDelta;
        changed = true;
      }
    }

    if (outputDelta > 0) {
      row.outputTokens += outputDelta;
      changed = true;
    }
    const safeDecode = sanitizePeakDecode(decodeTps);
    if (safeDecode > row.peakDecodeTps) {
      row.peakDecodeTps = safeDecode;
      changed = true;
    }
    const safePrefill = sanitizePeakPrefill(prefillTps);
    if (safePrefill > row.peakPrefillTps) {
      row.peakPrefillTps = safePrefill;
      changed = true;
    }
    if (changed) {
      row.lastUpdatedTs = now;
      this.markDirty();
    }
  }

  private addDeferredCached(engBaseKey: string, delta: number): void {
    const safe = Math.max(0, Math.round(delta));
    if (safe <= 0) return;
    this.deferredCached.set(
      engBaseKey,
      (this.deferredCached.get(engBaseKey) ?? 0) + safe,
    );
    this.markDirty();
  }

  private consumeDeferredCached(engBaseKey: string, req: number): number {
    const cur = this.deferredCached.get(engBaseKey) ?? 0;
    const take = Math.min(cur, Math.max(0, Math.round(req)));
    if (take <= 0) return 0;
    const rem = cur - take;
    if (rem <= 0) {
      this.deferredCached.delete(engBaseKey);
    } else {
      this.deferredCached.set(engBaseKey, rem);
    }
    this.markDirty();
    return take;
  }

  private computeOwnedDeferredCached(): number {
    if (this.deferredCached.size === 0) return 0;

    // Clamp each engine's deferredCached strictly against uncached headroom on
    // rows owned by that exact engBaseKey (live rows + archived slices), never
    // borrowing headroom from unrelated engines/ports.
    const liveHeadroom = new Map<string, number>();
    const archivedHeadroom = new Map<string, number>();
    let total = 0;

    for (const [engBaseKey, deferred] of this.deferredCached.entries()) {
      if (deferred <= 0) continue;
      let rem = deferred;

      for (const [rk, row] of this.rows.entries()) {
        if (rem <= 0) break;
        if (!this.isRowOwnedBy(rk, engBaseKey)) continue;
        let avail = liveHeadroom.get(rk);
        if (avail === undefined) {
          avail = Math.max(0, row.promptTokens - row.cachedTokens);
        }
        if (avail <= 0) continue;
        const take = Math.min(avail, rem);
        liveHeadroom.set(rk, avail - take);
        rem -= take;
        total += take;
      }

      if (rem > 0) {
        for (const [rk, slices] of this.archivedPendingDebits.entries()) {
          if (rem <= 0) break;
          if (!this.isRowOwnedBy(rk, engBaseKey)) continue;
          let avail = archivedHeadroom.get(rk);
          if (avail === undefined) {
            avail = 0;
            for (const s of slices) avail += s.uncached;
          }
          if (avail <= 0) continue;
          const take = Math.min(avail, rem);
          archivedHeadroom.set(rk, avail - take);
          rem -= take;
          total += take;
        }
      }
    }

    return total;
  }

  private settleDeferredCachedBeforeReset(
    engBaseKey: string,
    now: number,
  ): void {
    const deferred = this.deferredCached.get(engBaseKey) ?? 0;
    this.deferredCached.delete(engBaseKey);
    if (deferred <= 0) return;

    let rem = deferred;

    // Strictly settle deferred cached tokens ONLY onto rows owned by this exact
    // engBaseKey (exact nodeId + port + family) — NEVER onto another port's rows!
    for (const [rk, row] of this.rows.entries()) {
      if (rem <= 0) break;
      if (!this.isRowOwnedBy(rk, engBaseKey)) continue;
      const curUncached = Math.max(0, row.promptTokens - row.cachedTokens);
      if (curUncached <= 0) continue;
      const take = Math.min(curUncached, rem);
      row.cachedTokens += take;
      row.uncachedPromptTokens = Math.max(
        0,
        row.promptTokens - row.cachedTokens,
      );
      row.lastUpdatedTs = now;
      rem -= take;
    }

    if (rem > 0) {
      for (const rk of this.archivedPendingDebits.keys()) {
        if (rem <= 0) break;
        if (!this.isRowOwnedBy(rk, engBaseKey)) continue;
        const moved = this.reclassifyArchivedRowUncachedToCached(rk, rem);
        rem -= moved;
      }
    }
    this.markDirty();
  }

  /**
   * Apply non-negative inclusive `prompt` and `output` additions to a row without
   * touching its `cachedTokens` (strictly preserving `uncached = prompt - cached`).
   */
  private applyInclusivePromptAndOutputDelta(
    engBaseKey: string,
    nodeId: string,
    nodeName: string,
    backend: EngineSnapshot["backend"],
    model: string,
    promptDelta: number,
    outputDelta: number,
    attribution: TokenTotalRow["attribution"],
    decodeTps: number | null,
    prefillTps: number | null,
    now: number,
    deferPrune = false,
  ): void {
    const safePrompt = Math.max(0, Math.round(promptDelta));
    const safeOutput = Math.max(0, Math.round(outputDelta));
    const rowKey = `${nodeId}::${backend}::${model}`;
    let row = this.rows.get(rowKey);
    if (!row) {
      row = {
        key: rowKey,
        nodeId,
        nodeName,
        backend,
        model,
        promptTokens: safePrompt,
        uncachedPromptTokens: safePrompt,
        cachedTokens: 0,
        outputTokens: safeOutput,
        attribution,
        peakDecodeTps: sanitizePeakDecode(decodeTps),
        peakPrefillTps: sanitizePeakPrefill(prefillTps),
        firstSeenTs: now,
        lastUpdatedTs: now,
      };
      this.rows.set(rowKey, row);
      this.recordRowOwner(rowKey, engBaseKey);
      this.markDirty();
      if (!deferPrune) {
        this.prunePresentationRows();
      }
      return;
    }

    this.recordRowOwner(rowKey, engBaseKey);
    let changed = false;
    if (row.nodeName !== nodeName) {
      row.nodeName = nodeName;
      changed = true;
    }
    if (attribution && row.attribution !== attribution) {
      if (
        !row.attribution ||
        attribution === "per-model" ||
        attribution === "unattributed"
      ) {
        row.attribution = attribution;
        changed = true;
      }
    }
    if (safePrompt > 0) {
      row.promptTokens += safePrompt;
      row.uncachedPromptTokens = Math.max(
        0,
        row.promptTokens - row.cachedTokens,
      );
      changed = true;
    } else if (row.uncachedPromptTokens === undefined) {
      row.uncachedPromptTokens = Math.max(
        0,
        row.promptTokens - row.cachedTokens,
      );
      changed = true;
    }
    if (safeOutput > 0) {
      row.outputTokens += safeOutput;
      changed = true;
    }
    const safeDecode = sanitizePeakDecode(decodeTps);
    if (safeDecode > row.peakDecodeTps) {
      row.peakDecodeTps = safeDecode;
      changed = true;
    }
    const safePrefill = sanitizePeakPrefill(prefillTps);
    if (safePrefill > row.peakPrefillTps) {
      row.peakPrefillTps = safePrefill;
      changed = true;
    }
    if (changed) {
      row.lastUpdatedTs = now;
      this.markDirty();
    }
  }

  /**
   * Ordered candidate row keys for `(engBaseKey, nodeId, backend, model)`:
   * 1. Primary and family-sibling rows (e.g. `vllm <-> kaillm`) strictly owned by `engBaseKey`.
   * 2. Unowned primary row key fallback (never touching a row exclusively owned by another port/engine).
   */
  private candidateInclusiveRowKeys(
    engBaseKey: string,
    nodeId: string,
    backend: EngineSnapshot["backend"],
    model: string,
  ): string[] {
    const primaryKey = `${nodeId}::${backend}::${model}`;
    const familyBackends = expandFamilyBackends(resolveBaselineFamily(backend));
    const allFamilyKeys = [
      primaryKey,
      ...familyBackends
        .filter((b) => b !== backend)
        .map((b) => `${nodeId}::${b}::${model}`),
    ];

    const candidates: string[] = [];
    for (const rk of allFamilyKeys) {
      if (this.isRowOwnedBy(rk, engBaseKey)) {
        candidates.push(rk);
      }
    }
    if (
      !candidates.includes(primaryKey) &&
      !this.isRowExclusivelyOtherOwned(primaryKey, engBaseKey)
    ) {
      candidates.push(primaryKey);
    }
    return candidates;
  }

  /**
   * Credit up to `cachedDelta` cached tokens onto `model`'s row(s) owned by
   * `engBaseKey` (including same-endpoint `vllm <-> kaillm` sibling rows and
   * archived slices if evicted) without modifying `promptTokens`, maintaining
   * `0 <= cached <= prompt`. Returns the exact number of cached tokens applied
   * (so any overflow can be parked in `deferredCached`).
   */
  private applyInclusiveCachedCredit(
    engBaseKey: string,
    nodeId: string,
    backend: EngineSnapshot["backend"],
    model: string,
    cachedDelta: number,
    now: number,
  ): number {
    const req = Math.max(0, Math.round(cachedDelta));
    if (req <= 0) return 0;
    const candidates = this.candidateInclusiveRowKeys(
      engBaseKey,
      nodeId,
      backend,
      model,
    );
    let applied = 0;

    // Pass 1: live rows owned by engBaseKey (primary backend first, then family sibling)
    for (const rk of candidates) {
      const rem = req - applied;
      if (rem <= 0) break;
      const row = this.rows.get(rk);
      if (!row) continue;
      const headroom = Math.max(0, row.promptTokens - row.cachedTokens);
      const fitLive = Math.min(rem, headroom);
      if (fitLive > 0) {
        row.cachedTokens += fitLive;
        row.uncachedPromptTokens = Math.max(
          0,
          row.promptTokens - row.cachedTokens,
        );
        row.lastUpdatedTs = now;
        this.recordRowOwner(rk, engBaseKey);
        applied += fitLive;
        this.markDirty();
      }
    }

    // Pass 2: archived slices owned by engBaseKey
    for (const rk of candidates) {
      const rem = req - applied;
      if (rem <= 0) break;
      const fitArch = this.reclassifyArchivedRowUncachedToCached(rk, rem);
      applied += fitArch;
    }

    return applied;
  }

  private recordDailyPendingAddition(
    engBaseKey: string,
    targetModel: string,
    dateKey: string,
    promptDelta: number,
    uncachedDelta: number,
    cachedDelta: number,
    outputDelta: number,
  ): void {
    const safeP = Math.max(0, Math.round(promptDelta));
    const safeU = Math.max(0, Math.round(uncachedDelta));
    const safeC = Math.max(0, Math.round(cachedDelta));
    const safeO = Math.max(0, Math.round(outputDelta));
    if (safeP === 0 && safeU === 0 && safeC === 0 && safeO === 0) return;
    let bySource = this.dailyPendingLedger.get(engBaseKey);
    if (!bySource) {
      bySource = new Map<string, Map<string, DailyPendingEntry>>();
      this.dailyPendingLedger.set(engBaseKey, bySource);
    }
    let byDate = bySource.get(targetModel);
    if (!byDate) {
      byDate = new Map<string, DailyPendingEntry>();
      bySource.set(targetModel, byDate);
    }
    const existing = byDate.get(dateKey);
    if (existing) {
      existing.prompt += safeP;
      existing.uncached += safeU;
      existing.cached += safeC;
      existing.output += safeO;
    } else {
      byDate.set(dateKey, {
        prompt: safeP,
        uncached: safeU,
        cached: safeC,
        output: safeO,
      });
    }
  }

  private reclassifyDailyPendingUncachedToCached(
    engBaseKey: string,
    targetModel: string,
    reqCount: number,
  ): void {
    let rem = Math.max(0, Math.round(reqCount));
    if (rem <= 0) return;
    const byDate = this.dailyPendingLedger.get(engBaseKey)?.get(targetModel);
    if (!byDate || byDate.size === 0) return;
    // Match `reclassifyDailyUncachedToCached` ordering (most recent UTC day first)
    const datesDesc = Array.from(byDate.keys()).sort((a, b) =>
      b.localeCompare(a),
    );
    for (const dateKey of datesDesc) {
      if (rem <= 0) break;
      const entry = byDate.get(dateKey)!;
      const move = Math.min(entry.uncached, rem);
      if (move <= 0) continue;
      entry.uncached -= move;
      entry.cached += move;
      rem -= move;
    }
  }

  private clearDailyPendingSource(engBaseKey: string, targetModel: string): void {
    const bySource = this.dailyPendingLedger.get(engBaseKey);
    if (!bySource) return;
    bySource.delete(targetModel);
    if (bySource.size === 0) {
      this.dailyPendingLedger.delete(engBaseKey);
    }
  }

  private debitDailyPendingForSelfAbsorption(
    engBaseKey: string,
    targetModel: string,
    promptOrUncached: number,
    cached: number,
    output: number,
    promptIncludesCached: boolean,
  ): void {
    const bySource = this.dailyPendingLedger.get(engBaseKey);
    const byDate = bySource?.get(targetModel);
    if (!bySource || !byDate || byDate.size === 0) return;

    let remP = Math.max(0, Math.round(promptOrUncached));
    let remC = Math.max(0, Math.round(cached));
    let remO = Math.max(0, Math.round(output));
    const datesAsc = Array.from(byDate.keys()).sort();

    for (const dateKey of datesAsc) {
      if (remP <= 0 && remC <= 0 && remO <= 0) break;
      const entry = byDate.get(dateKey)!;
      if (promptIncludesCached) {
        if (remC > 0 && entry.cached > 0) {
          const takeC = Math.min(entry.cached, remC);
          entry.cached -= takeC;
          remC -= takeC;
        }
        if (remP > 0 && entry.prompt > 0) {
          const takeP = Math.min(entry.prompt, remP);
          entry.prompt -= takeP;
          remP -= takeP;
        }
        entry.uncached = Math.max(0, entry.prompt - entry.cached);
      } else {
        const takeU = Math.min(entry.uncached, remP);
        const takeC = Math.min(entry.cached, remC);
        entry.uncached -= takeU;
        entry.cached -= takeC;
        entry.prompt = entry.uncached + entry.cached;
        remP -= takeU;
        remC -= takeC;
      }
      if (remO > 0 && entry.output > 0) {
        const takeO = Math.min(entry.output, remO);
        entry.output -= takeO;
        remO -= takeO;
      }
      if (
        entry.prompt === 0 &&
        entry.uncached === 0 &&
        entry.cached === 0 &&
        entry.output === 0
      ) {
        byDate.delete(dateKey);
      }
    }
    if (byDate.size === 0) {
      bySource.delete(targetModel);
      if (bySource.size === 0) {
        this.dailyPendingLedger.delete(engBaseKey);
      }
    }
  }

  private mergePendingDailySourceDebit(
    sourceRowKey: string,
    sourceModel: string,
    sourceBackend: EngineSnapshot["backend"],
    dateKey: string,
    dP: number,
    dU: number,
    dC: number,
    dO: number,
  ): void {
    if (dP === 0 && dU === 0 && dC === 0 && dO === 0) return;
    const existing = this.pendingDailySourceDebits.find(
      (item) =>
        item.sourceRowKey === sourceRowKey && item.dateKey === dateKey,
    );
    if (existing) {
      existing.dP += dP;
      existing.dU += dU;
      existing.dC += dC;
      existing.dO += dO;
    } else {
      this.pendingDailySourceDebits.push({
        sourceRowKey,
        sourceModel,
        sourceBackend,
        dateKey,
        dP,
        dU,
        dC,
        dO,
      });
    }
  }

  private debitDailyPendingNonInclusive(
    engBaseKey: string,
    sourceModel: string,
    nodeId: string,
    sourceBackend: EngineSnapshot["backend"],
    reqUncached: number,
    reqCached: number,
    reqOutput: number,
  ): void {
    let remU = Math.max(0, Math.round(reqUncached));
    let remC = Math.max(0, Math.round(reqCached));
    let remO = Math.max(0, Math.round(reqOutput));
    if (remU === 0 && remC === 0 && remO === 0) return;

    const sourceRowKey = `${nodeId}::${sourceBackend}::${sourceModel}`;
    const bySource = this.dailyPendingLedger.get(engBaseKey);
    const byDate = bySource?.get(sourceModel);

    if (byDate && byDate.size > 0) {
      const datesAsc = Array.from(byDate.keys()).sort();
      for (const dateKey of datesAsc) {
        if (remU === 0 && remC === 0 && remO === 0) break;
        const entry = byDate.get(dateKey)!;
        if (!this.dailyBuckets.has(dateKey)) {
          byDate.delete(dateKey);
          continue;
        }
        const takeU = Math.min(entry.uncached, remU);
        const takeC = Math.min(entry.cached, remC);
        const takeO = Math.min(entry.output, remO);
        const takeP = takeU + takeC;
        if (takeP > 0 || takeO > 0) {
          entry.uncached -= takeU;
          entry.cached -= takeC;
          entry.prompt = entry.uncached + entry.cached;
          entry.output -= takeO;
          remU -= takeU;
          remC -= takeC;
          remO -= takeO;
          this.mergePendingDailySourceDebit(
            sourceRowKey,
            sourceModel,
            sourceBackend,
            dateKey,
            -takeP,
            -takeU,
            -takeC,
            -takeO,
          );
        }
        if (
          entry.prompt === 0 &&
          entry.uncached === 0 &&
          entry.cached === 0 &&
          entry.output === 0
        ) {
          byDate.delete(dateKey);
        }
      }
      if (byDate.size === 0 && bySource) {
        bySource.delete(sourceModel);
        if (bySource.size === 0) {
          this.dailyPendingLedger.delete(engBaseKey);
        }
      }
    }

    // Fallback for legacy pre-ledger persisted buckets: scan dailyBuckets (most recent first)
    if (remU > 0 || remC > 0 || remO > 0) {
      const allDatesDesc = Array.from(this.dailyBuckets.keys()).sort((a, b) =>
        b.localeCompare(a),
      );
      const modelKey = buildDailyModelKey(sourceBackend, sourceModel);
      for (const dateKey of allDatesDesc) {
        if (remU === 0 && remC === 0 && remO === 0) break;
        const bucket = this.dailyBuckets.get(dateKey)!;
        const entry = bucket.models?.find(
          (m) => m.model === sourceModel && m.backend === sourceBackend,
        );
        const spilled = this.dailyOverflowModelKeys.get(dateKey)?.has(modelKey) === true;
        const availU =
          (entry?.uncachedPromptTokens ?? 0) +
          (spilled || (!entry && bucket.overflow) ? (bucket.overflow?.uncachedPromptTokens ?? 0) : 0);
        const availC =
          (entry?.cachedTokens ?? 0) +
          (spilled || (!entry && bucket.overflow) ? (bucket.overflow?.cachedTokens ?? 0) : 0);
        const availO =
          (entry?.outputTokens ?? 0) +
          (spilled || (!entry && bucket.overflow) ? (bucket.overflow?.outputTokens ?? 0) : 0);
        const takeU = Math.min(availU, remU);
        const takeC = Math.min(availC, remC);
        const takeO = Math.min(availO, remO);
        const takeP = takeU + takeC;
        if (takeP === 0 && takeO === 0) continue;
        remU -= takeU;
        remC -= takeC;
        remO -= takeO;
        this.mergePendingDailySourceDebit(
          sourceRowKey,
          sourceModel,
          sourceBackend,
          dateKey,
          -takeP,
          -takeU,
          -takeC,
          -takeO,
        );
      }
    }
  }

  private debitDailyPendingInclusiveCached(
    engBaseKey: string,
    sourceModel: string,
    nodeId: string,
    sourceBackend: EngineSnapshot["backend"],
    reqCached: number,
  ): void {
    let remC = Math.max(0, Math.round(reqCached));
    if (remC === 0) return;

    const sourceRowKey = `${nodeId}::${sourceBackend}::${sourceModel}`;
    const bySource = this.dailyPendingLedger.get(engBaseKey);
    const byDate = bySource?.get(sourceModel);

    if (byDate && byDate.size > 0) {
      const datesAsc = Array.from(byDate.keys()).sort();
      for (const dateKey of datesAsc) {
        if (remC === 0) break;
        const entry = byDate.get(dateKey)!;
        if (!this.dailyBuckets.has(dateKey)) {
          byDate.delete(dateKey);
          continue;
        }
        const takeC = Math.min(entry.cached, remC);
        if (takeC > 0) {
          entry.cached -= takeC;
          entry.uncached = Math.max(0, entry.prompt - entry.cached);
          remC -= takeC;
          this.mergePendingDailySourceDebit(
            sourceRowKey,
            sourceModel,
            sourceBackend,
            dateKey,
            0,
            takeC,
            -takeC,
            0,
          );
        }
        if (
          entry.prompt === 0 &&
          entry.uncached === 0 &&
          entry.cached === 0 &&
          entry.output === 0
        ) {
          byDate.delete(dateKey);
        }
      }
      if (byDate.size === 0 && bySource) {
        bySource.delete(sourceModel);
        if (bySource.size === 0) {
          this.dailyPendingLedger.delete(engBaseKey);
        }
      }
    }

    // Fallback for legacy pre-ledger persisted buckets
    if (remC > 0) {
      const allDatesDesc = Array.from(this.dailyBuckets.keys()).sort((a, b) =>
        b.localeCompare(a),
      );
      const modelKey = buildDailyModelKey(sourceBackend, sourceModel);
      for (const dateKey of allDatesDesc) {
        if (remC === 0) break;
        const bucket = this.dailyBuckets.get(dateKey)!;
        const entry = bucket.models?.find(
          (m) => m.model === sourceModel && m.backend === sourceBackend,
        );
        const spilled = this.dailyOverflowModelKeys.get(dateKey)?.has(modelKey) === true;
        const availC =
          (entry?.cachedTokens ?? 0) +
          (spilled || (!entry && bucket.overflow) ? (bucket.overflow?.cachedTokens ?? 0) : 0);
        const takeC = Math.min(availC, remC);
        if (takeC === 0) continue;
        remC -= takeC;
        this.mergePendingDailySourceDebit(
          sourceRowKey,
          sourceModel,
          sourceBackend,
          dateKey,
          0,
          takeC,
          -takeC,
          0,
        );
      }
    }
  }

  private debitDailyPendingInclusivePromptOutput(
    engBaseKey: string,
    sourceModel: string,
    nodeId: string,
    sourceBackend: EngineSnapshot["backend"],
    reqPrompt: number,
    reqSpilledCached: number,
    reqOutput: number,
  ): void {
    let remP = Math.max(0, Math.round(reqPrompt));
    let remSpilledC = Math.max(
      0,
      Math.min(remP, Math.round(reqSpilledCached)),
    );
    let remO = Math.max(0, Math.round(reqOutput));
    if (remP === 0 && remO === 0) return;

    const sourceRowKey = `${nodeId}::${sourceBackend}::${sourceModel}`;
    const bySource = this.dailyPendingLedger.get(engBaseKey);
    const byDate = bySource?.get(sourceModel);

    if (byDate && byDate.size > 0) {
      const datesAsc = Array.from(byDate.keys()).sort();
      for (const dateKey of datesAsc) {
        if (remP === 0 && remO === 0) break;
        const entry = byDate.get(dateKey)!;
        if (!this.dailyBuckets.has(dateKey)) {
          byDate.delete(dateKey);
          continue;
        }
        const takeP = Math.min(entry.prompt, remP);
        const takeC = Math.min(entry.cached, Math.min(takeP, remSpilledC));
        const takeU = takeP - takeC;
        const takeO = Math.min(entry.output, remO);
        if (takeP > 0 || takeO > 0) {
          entry.prompt -= takeP;
          entry.cached -= takeC;
          entry.uncached = Math.max(0, entry.prompt - entry.cached);
          entry.output -= takeO;
          remP -= takeP;
          remSpilledC -= takeC;
          remO -= takeO;
          this.mergePendingDailySourceDebit(
            sourceRowKey,
            sourceModel,
            sourceBackend,
            dateKey,
            -takeP,
            -takeU,
            -takeC,
            -takeO,
          );
        }
        if (
          entry.prompt === 0 &&
          entry.uncached === 0 &&
          entry.cached === 0 &&
          entry.output === 0
        ) {
          byDate.delete(dateKey);
        }
      }
      if (byDate.size === 0 && bySource) {
        bySource.delete(sourceModel);
        if (bySource.size === 0) {
          this.dailyPendingLedger.delete(engBaseKey);
        }
      }
    }

    // Fallback for legacy pre-ledger persisted buckets
    if (remP > 0 || remO > 0) {
      const allDatesDesc = Array.from(this.dailyBuckets.keys()).sort((a, b) =>
        b.localeCompare(a),
      );
      const modelKey = buildDailyModelKey(sourceBackend, sourceModel);
      for (const dateKey of allDatesDesc) {
        if (remP === 0 && remO === 0) break;
        const bucket = this.dailyBuckets.get(dateKey)!;
        const entry = bucket.models?.find(
          (m) => m.model === sourceModel && m.backend === sourceBackend,
        );
        const spilled = this.dailyOverflowModelKeys.get(dateKey)?.has(modelKey) === true;
        const availU =
          (entry?.uncachedPromptTokens ?? 0) +
          (spilled || (!entry && bucket.overflow) ? (bucket.overflow?.uncachedPromptTokens ?? 0) : 0);
        const availC =
          (entry?.cachedTokens ?? 0) +
          (spilled || (!entry && bucket.overflow) ? (bucket.overflow?.cachedTokens ?? 0) : 0);
        const availP = availU + availC;
        const availO =
          (entry?.outputTokens ?? 0) +
          (spilled || (!entry && bucket.overflow) ? (bucket.overflow?.outputTokens ?? 0) : 0);
        const takeP = Math.min(availP, remP);
        const preferC = Math.min(availC, Math.min(takeP, remSpilledC));
        const takeU = Math.min(availU, takeP - preferC);
        const takeC = Math.min(availC, takeP - takeU);
        const actualTakeP = takeU + takeC;
        const takeO = Math.min(availO, remO);
        if (actualTakeP === 0 && takeO === 0) continue;
        remP -= actualTakeP;
        remSpilledC = Math.max(0, remSpilledC - takeC);
        remO -= takeO;
        this.mergePendingDailySourceDebit(
          sourceRowKey,
          sourceModel,
          sourceBackend,
          dateKey,
          -actualTakeP,
          -takeU,
          -takeC,
          -takeO,
        );
      }
    }
  }

  private addInclusivePendingCredit(
    engBaseKey: string,
    targetModel: string,
    backend: EngineSnapshot["backend"],
    promptDelta: number,
    cachedDelta: number,
    outputDelta: number,
    now: number,
  ): void {
    const safePrompt = Math.max(0, Math.round(promptDelta));
    const safeCached = Math.max(0, Math.round(cachedDelta));
    const safeOutput = Math.max(0, Math.round(outputDelta));
    if (safePrompt === 0 && safeCached === 0 && safeOutput === 0) {
      return;
    }
    let byTarget = this.pendingAggregateCredits.get(engBaseKey);
    if (!byTarget) {
      byTarget = new Map<string, PendingCredit>();
      this.pendingAggregateCredits.set(engBaseKey, byTarget);
    }
    const cur = byTarget.get(targetModel);
    if (!cur) {
      byTarget.set(targetModel, {
        prompt: safePrompt,
        uncached: 0,
        cached: safeCached,
        output: safeOutput,
        backend,
        lastSeenTs: now,
      });
    } else {
      cur.prompt += safePrompt;
      cur.cached += safeCached;
      cur.output += safeOutput;
      if (!cur.backend) cur.backend = backend;
      cur.lastSeenTs = now;
    }
    const dateKey = utcDateKey(now);
    if (safeCached <= safePrompt) {
      this.recordDailyPendingAddition(
        engBaseKey,
        targetModel,
        dateKey,
        safePrompt,
        safePrompt - safeCached,
        safeCached,
        safeOutput,
      );
    } else {
      if (safePrompt > 0 || safeOutput > 0) {
        this.recordDailyPendingAddition(
          engBaseKey,
          targetModel,
          dateKey,
          safePrompt,
          0,
          safePrompt,
          safeOutput,
        );
      }
      this.reclassifyDailyPendingUncachedToCached(
        engBaseKey,
        targetModel,
        safeCached - safePrompt,
      );
    }
    this.markDirty();
  }

  private addPendingCredit(
    engBaseKey: string,
    targetModel: string,
    promptDelta: number,
    uncachedPromptDelta: number,
    cachedDelta: number,
    outputDelta: number,
    now: number,
    backend?: EngineSnapshot["backend"],
  ): void {
    const safePrompt = Math.max(0, promptDelta);
    const safeOutput = Math.max(0, outputDelta);
    if (
      safePrompt === 0 &&
      uncachedPromptDelta === 0 &&
      cachedDelta <= 0 &&
      safeOutput === 0
    ) {
      return;
    }

    const dateKey = utcDateKey(now);
    let byTarget = this.pendingAggregateCredits.get(engBaseKey);
    const cur = byTarget?.get(targetModel);
    if (!cur) {
      let safeUncached: number;
      let safeCached: number;
      if (uncachedPromptDelta < 0) {
        safeCached = Math.min(Math.max(0, cachedDelta), safePrompt);
        safeUncached = Math.max(0, safePrompt - safeCached);
      } else {
        safeUncached = Math.max(0, uncachedPromptDelta);
        safeCached = Math.max(0, cachedDelta);
      }
      if (
        safePrompt === 0 &&
        safeUncached === 0 &&
        safeCached === 0 &&
        safeOutput === 0
      ) {
        return;
      }
      if (!byTarget) {
        byTarget = new Map<string, PendingCredit>();
        this.pendingAggregateCredits.set(engBaseKey, byTarget);
      }
      byTarget.set(targetModel, {
        prompt: safePrompt,
        uncached: safeUncached,
        cached: safeCached,
        output: safeOutput,
        ...(backend ? { backend } : {}),
        lastSeenTs: now,
      });
      this.recordDailyPendingAddition(
        engBaseKey,
        targetModel,
        dateKey,
        safePrompt,
        safeUncached,
        safeCached,
        safeOutput,
      );
      this.markDirty();
      return;
    }

    cur.prompt += safePrompt;
    if (uncachedPromptDelta < 0) {
      const reclassify = Math.min(cur.uncached, -uncachedPromptDelta);
      const excess = -uncachedPromptDelta - reclassify;
      cur.uncached = Math.max(0, cur.uncached - reclassify);
      cur.cached += Math.max(0, cachedDelta - excess);
      if (safePrompt > 0 || safeOutput > 0) {
        this.recordDailyPendingAddition(
          engBaseKey,
          targetModel,
          dateKey,
          safePrompt,
          0,
          safePrompt,
          safeOutput,
        );
      }
      if (reclassify > 0) {
        this.reclassifyDailyPendingUncachedToCached(
          engBaseKey,
          targetModel,
          reclassify,
        );
      }
    } else {
      const addU = Math.max(0, uncachedPromptDelta);
      const addC = Math.max(0, cachedDelta);
      cur.uncached += addU;
      cur.cached += addC;
      this.recordDailyPendingAddition(
        engBaseKey,
        targetModel,
        dateKey,
        safePrompt,
        addU,
        addC,
        safeOutput,
      );
    }
    cur.output += safeOutput;
    if (!cur.backend && backend) cur.backend = backend;
    cur.lastSeenTs = now;
    this.markDirty();
  }

  private getPendingCreditDimension(
    entry: PendingCredit | undefined,
    field: "prompt" | "uncached" | "cached" | "output",
  ): number {
    if (!entry) return 0;
    return entry[field];
  }

  private sumEnginePendingDimension(
    engBaseKey: string,
    field: "prompt" | "uncached" | "cached" | "output",
  ): number {
    const byTarget = this.pendingAggregateCredits.get(engBaseKey);
    if (!byTarget) return 0;
    let total = 0;
    for (const entry of byTarget.values()) {
      total += entry[field];
    }
    return total;
  }

  private candidateSourceBackends(
    primary: EngineSnapshot["backend"],
    entryBackend?: EngineSnapshot["backend"],
  ): EngineSnapshot["backend"][] {
    const list: EngineSnapshot["backend"][] = [];
    if (entryBackend) list.push(entryBackend);
    if (!list.includes(primary)) list.push(primary);
    for (const b of expandFamilyBackends(resolveBaselineFamily(primary))) {
      const typed = b as EngineSnapshot["backend"];
      if (!list.includes(typed)) list.push(typed);
    }
    return list;
  }

  private consumeInclusiveSelfAbsorbedPending(
    engBaseKey: string,
    nodeId: string,
    backend: EngineSnapshot["backend"],
    targetModel: string,
    promptAbsorbed: number,
    cachedAbsorbed: number,
    outputAbsorbed: number,
    now: number,
  ): void {
    if (promptAbsorbed <= 0 && cachedAbsorbed <= 0 && outputAbsorbed <= 0) {
      return;
    }
    const byTarget = this.pendingAggregateCredits.get(engBaseKey);
    const cur = byTarget?.get(targetModel);
    if (!byTarget || !cur) return;

    cur.prompt = Math.max(0, cur.prompt - Math.max(0, promptAbsorbed));
    cur.cached = Math.max(0, cur.cached - Math.max(0, cachedAbsorbed));
    cur.output = Math.max(0, cur.output - Math.max(0, outputAbsorbed));
    cur.uncached = 0;
    cur.lastSeenTs = now;
    this.debitDailyPendingForSelfAbsorption(
      engBaseKey,
      targetModel,
      promptAbsorbed,
      cachedAbsorbed,
      outputAbsorbed,
      true,
    );

    for (const b of this.candidateSourceBackends(backend, cur.backend)) {
      const rk = `${nodeId}::${b}::${targetModel}`;
      if (this.isRowExclusivelyOtherOwned(rk, engBaseKey)) continue;
      const row = this.rows.get(rk);
      if (row && row.attribution === "engine-wide") {
        row.attribution = "per-model";
        row.lastUpdatedTs = now;
      }
    }

    let removed = false;
    if (cur.prompt === 0 && cur.cached === 0 && cur.output === 0) {
      byTarget.delete(targetModel);
      this.clearDailyPendingSource(engBaseKey, targetModel);
      removed = true;
      if (byTarget.size === 0) {
        this.pendingAggregateCredits.delete(engBaseKey);
        this.dailyPendingLedger.delete(engBaseKey);
      }
    }
    this.markDirty();
    if (removed) {
      this.pruneUnreferencedArchivedDebits();
    }
  }

  private sortedPendingTargets(
    byTarget: Map<string, PendingCredit>,
  ): string[] {
    return Array.from(byTarget.keys()).sort((a, b) => {
      const aUnattr = a === UNATTRIBUTED_MODEL_NAME ? 0 : 1;
      const bUnattr = b === UNATTRIBUTED_MODEL_NAME ? 0 : 1;
      if (aUnattr !== bUnattr) return aUnattr - bUnattr;
      const aTs = byTarget.get(a)?.lastSeenTs ?? 0;
      const bTs = byTarget.get(b)?.lastSeenTs ?? 0;
      if (aTs !== bTs) return aTs - bTs;
      return a.localeCompare(b);
    });
  }

  private reducePendingSourceRowCached(
    engBaseKey: string,
    nodeId: string,
    backends: EngineSnapshot["backend"][],
    targetModel: string,
    decCached: number,
    now: number,
  ): void {
    let rem = Math.max(0, Math.round(decCached));
    if (rem <= 0) return;

    const orderedRowKeys = [
      ...backends
        .map((b) => `${nodeId}::${b}::${targetModel}`)
        .filter((rk) => this.isRowOwnedBy(rk, engBaseKey)),
      ...backends
        .map((b) => `${nodeId}::${b}::${targetModel}`)
        .filter(
          (rk) =>
            !this.isRowOwnedBy(rk, engBaseKey) &&
            !this.isRowExclusivelyOtherOwned(rk, engBaseKey),
        ),
    ];

    for (const rowKey of orderedRowKeys) {
      if (rem <= 0) break;
      const archBeforeP = this.archivedTotals.promptTokens;
      const archBeforeU = this.archivedTotals.uncachedPromptTokens;
      const archBeforeC = this.archivedTotals.cachedTokens;
      const archBeforeO = this.archivedTotals.outputTokens;
      const archBeforeCost = this.archivedTotals.archivedEstimatedCostUsd ?? 0;
      const archBeforeSav = this.archivedTotals.archivedCacheSavingsUsd ?? 0;
      const archMoved = this.reclassifyArchivedRowCachedToUncached(rowKey, rem);
      if (archMoved > 0) {
        this.pendingArchivedDebitDelta.prompt +=
          this.archivedTotals.promptTokens - archBeforeP;
        this.pendingArchivedDebitDelta.uncached +=
          this.archivedTotals.uncachedPromptTokens - archBeforeU;
        this.pendingArchivedDebitDelta.cached +=
          this.archivedTotals.cachedTokens - archBeforeC;
        this.pendingArchivedDebitDelta.output +=
          this.archivedTotals.outputTokens - archBeforeO;
        this.pendingArchivedDebitDelta.costUsd +=
          (this.archivedTotals.archivedEstimatedCostUsd ?? 0) - archBeforeCost;
        this.pendingArchivedDebitDelta.savingsUsd +=
          (this.archivedTotals.archivedCacheSavingsUsd ?? 0) - archBeforeSav;
      }
      rem = Math.max(0, rem - archMoved);
      if (rem <= 0) break;

      const row = this.rows.get(rowKey);
      if (!row || row.cachedTokens <= 0) continue;
      const liveMoved = Math.min(row.cachedTokens, rem);
      row.cachedTokens -= liveMoved;
      row.uncachedPromptTokens = Math.max(
        0,
        row.promptTokens - row.cachedTokens,
      );
      row.lastUpdatedTs = now;
      rem = Math.max(0, rem - liveMoved);
      this.markDirty();
    }
  }

  /**
   * Remove `decPrompt` prompt tokens and `decOutput` output tokens from a pending
   * source row (archived slices first, then live row). Returns any `cached` tokens
   * that spilled because `promptTokens` shrank below `cachedTokens`.
   */
  private reducePendingSourceRowPromptAndOutput(
    engBaseKey: string,
    nodeId: string,
    backends: EngineSnapshot["backend"][],
    targetModel: string,
    decPrompt: number,
    decOutput: number,
    now: number,
  ): number {
    let remPrompt = Math.max(0, Math.round(decPrompt));
    let remOutput = Math.max(0, Math.round(decOutput));
    if (remPrompt <= 0 && remOutput <= 0) return 0;

    let spilledCached = 0;

    const orderedRowKeys = [
      ...backends
        .map((b) => `${nodeId}::${b}::${targetModel}`)
        .filter((rk) => this.isRowOwnedBy(rk, engBaseKey)),
      ...backends
        .map((b) => `${nodeId}::${b}::${targetModel}`)
        .filter(
          (rk) =>
            !this.isRowOwnedBy(rk, engBaseKey) &&
            !this.isRowExclusivelyOtherOwned(rk, engBaseKey),
        ),
    ];

    for (const rowKey of orderedRowKeys) {
      if (remPrompt <= 0 && remOutput <= 0) break;

      const archBeforeP = this.archivedTotals.promptTokens;
      const archBeforeU = this.archivedTotals.uncachedPromptTokens;
      const archBeforeC = this.archivedTotals.cachedTokens;
      const archBeforeO = this.archivedTotals.outputTokens;
      const archBeforeCost = this.archivedTotals.archivedEstimatedCostUsd ?? 0;
      const archBeforeSav = this.archivedTotals.archivedCacheSavingsUsd ?? 0;
      if (remPrompt > 0) {
        const archP = this.debitArchivedPendingRowPrompt(rowKey, remPrompt);
        remPrompt = Math.max(0, remPrompt - archP.takenPrompt);
        spilledCached += archP.takenCached;
      }
      if (remOutput > 0) {
        const archO = this.debitArchivedPendingRow(rowKey, 0, 0, remOutput);
        remOutput = Math.max(0, remOutput - archO.takenOutput);
      }
      this.pendingArchivedDebitDelta.prompt +=
        this.archivedTotals.promptTokens - archBeforeP;
      this.pendingArchivedDebitDelta.uncached +=
        this.archivedTotals.uncachedPromptTokens - archBeforeU;
      this.pendingArchivedDebitDelta.cached +=
        this.archivedTotals.cachedTokens - archBeforeC;
      this.pendingArchivedDebitDelta.output +=
        this.archivedTotals.outputTokens - archBeforeO;
      this.pendingArchivedDebitDelta.costUsd +=
        (this.archivedTotals.archivedEstimatedCostUsd ?? 0) - archBeforeCost;
      this.pendingArchivedDebitDelta.savingsUsd +=
        (this.archivedTotals.archivedCacheSavingsUsd ?? 0) - archBeforeSav;

      if (remPrompt <= 0 && remOutput <= 0) break;
      const row = this.rows.get(rowKey);
      if (!row) continue;

      let changed = false;
      if (remPrompt > 0 && row.promptTokens > 0) {
        const takeP = Math.min(row.promptTokens, remPrompt);
        row.promptTokens -= takeP;
        remPrompt -= takeP;
        const liveSpill = Math.max(0, row.cachedTokens - row.promptTokens);
        if (liveSpill > 0) {
          row.cachedTokens -= liveSpill;
          spilledCached += liveSpill;
        }
        row.uncachedPromptTokens = Math.max(
          0,
          row.promptTokens - row.cachedTokens,
        );
        changed = true;
      }
      if (remOutput > 0 && row.outputTokens > 0) {
        const takeO = Math.min(row.outputTokens, remOutput);
        row.outputTokens -= takeO;
        remOutput -= takeO;
        changed = true;
      }

      if (
        row.promptTokens === 0 &&
        row.cachedTokens === 0 &&
        row.outputTokens === 0
      ) {
        this.rows.delete(rowKey);
        if (!this.archivedPendingDebits.has(rowKey)) {
          this.rowOwners.delete(rowKey);
        }
        this.markDirty();
      } else if (changed) {
        row.lastUpdatedTs = now;
        this.markDirty();
      }
    }

    return spilledCached;
  }

  private consumeInclusiveCachedReclassification(
    engBaseKey: string,
    nodeId: string,
    backend: EngineSnapshot["backend"],
    cachedReclass: number,
    now: number,
  ): void {
    let remCached = Math.max(0, Math.round(cachedReclass));
    if (remCached <= 0) return;

    // 1. Drain unassigned `deferredCached` pool first (no source row debit needed).
    const fromDeferred = this.consumeDeferredCached(engBaseKey, remCached);
    remCached = Math.max(0, remCached - fromDeferred);
    if (remCached <= 0) return;

    // 2. Reclassify from UNATTRIBUTED first, then other pending targets (oldest first).
    const byTarget = this.pendingAggregateCredits.get(engBaseKey);
    if (!byTarget || byTarget.size === 0) return;

    let anyRemoved = false;
    for (const targetModel of this.sortedPendingTargets(byTarget)) {
      if (remCached <= 0) break;
      const cur = byTarget.get(targetModel);
      if (!cur || cur.cached <= 0) continue;

      const decCached = Math.min(cur.cached, remCached);
      cur.cached -= decCached;
      cur.lastSeenTs = now;
      remCached -= decCached;

      const backends = this.candidateSourceBackends(backend, cur.backend);
      const sourceBackend = cur.backend ?? backend;
      this.debitDailyPendingInclusiveCached(
        engBaseKey,
        targetModel,
        nodeId,
        sourceBackend,
        decCached,
      );
      if (cur.prompt === 0 && cur.cached === 0 && cur.output === 0) {
        byTarget.delete(targetModel);
        this.clearDailyPendingSource(engBaseKey, targetModel);
        anyRemoved = true;
      }
      this.markDirty();

      this.reducePendingSourceRowCached(
        engBaseKey,
        nodeId,
        backends,
        targetModel,
        decCached,
        now,
      );
    }

    if (byTarget.size === 0) {
      this.pendingAggregateCredits.delete(engBaseKey);
      this.dailyPendingLedger.delete(engBaseKey);
    }
    if (anyRemoved) {
      this.pruneUnreferencedArchivedDebits();
    }
  }

  private consumeInclusivePromptOutputReclassification(
    engBaseKey: string,
    nodeId: string,
    backend: EngineSnapshot["backend"],
    promptReclass: number,
    outputReclass: number,
    now: number,
  ): void {
    const byTarget = this.pendingAggregateCredits.get(engBaseKey);
    if (!byTarget || byTarget.size === 0) return;

    let remPrompt = Math.max(0, Math.round(promptReclass));
    let remOutput = Math.max(0, Math.round(outputReclass));
    if (remPrompt === 0 && remOutput === 0) return;

    let anyRemoved = false;
    for (const targetModel of this.sortedPendingTargets(byTarget)) {
      if (remPrompt === 0 && remOutput === 0) break;
      const cur = byTarget.get(targetModel);
      if (!cur) continue;

      const decPrompt = Math.min(cur.prompt, remPrompt);
      const decOutput = Math.min(cur.output, remOutput);
      if (decPrompt === 0 && decOutput === 0) continue;

      cur.prompt -= decPrompt;
      cur.output -= decOutput;
      cur.lastSeenTs = now;
      remPrompt -= decPrompt;
      remOutput -= decOutput;

      const backends = this.candidateSourceBackends(backend, cur.backend);
      const sourceBackend = cur.backend ?? backend;
      const spilledCached = this.reducePendingSourceRowPromptAndOutput(
        engBaseKey,
        nodeId,
        backends,
        targetModel,
        decPrompt,
        decOutput,
        now,
      );
      this.debitDailyPendingInclusivePromptOutput(
        engBaseKey,
        targetModel,
        nodeId,
        sourceBackend,
        decPrompt,
        spilledCached,
        decOutput,
      );

      // Any cached tokens that spilled because targetModel's prompt shrank below its
      // cachedTokens move cleanly out of pending[targetModel].cached into deferredCached,
      // preserving exact Layer-2 cached conservation and monotonic lifetime cachedTokens!
      if (spilledCached > 0) {
        cur.cached = Math.max(0, cur.cached - spilledCached);
        this.addDeferredCached(engBaseKey, spilledCached);
      }

      if (cur.prompt === 0 && cur.cached === 0 && cur.output === 0) {
        byTarget.delete(targetModel);
        this.clearDailyPendingSource(engBaseKey, targetModel);
        anyRemoved = true;
      }
      this.markDirty();
    }

    if (byTarget.size === 0) {
      this.pendingAggregateCredits.delete(engBaseKey);
      this.dailyPendingLedger.delete(engBaseKey);
    }
    if (anyRemoved) {
      this.pruneUnreferencedArchivedDebits();
    }
  }

  private consumeFromPendingEntry(
    cur: PendingCredit,
    reqUncached: number,
    reqCached: number,
    reqOutput: number,
    now: number,
  ): {
    decPrompt: number;
    decUncached: number;
    decCached: number;
    decOutput: number;
    empty: boolean;
  } {
    const decUncached = Math.min(cur.uncached, Math.max(0, reqUncached));
    const decCached = Math.min(cur.cached, Math.max(0, reqCached));
    const decPrompt = decUncached + decCached;
    const decOutput = Math.min(cur.output, Math.max(0, reqOutput));

    cur.uncached = Math.max(0, cur.uncached - decUncached);
    cur.cached = Math.max(0, cur.cached - decCached);
    cur.prompt = cur.uncached + cur.cached;
    cur.output = Math.max(0, cur.output - decOutput);
    cur.lastSeenTs = now;

    const empty =
      cur.prompt === 0 &&
      cur.uncached === 0 &&
      cur.cached === 0 &&
      cur.output === 0;

    return {
      decPrompt,
      decUncached,
      decCached,
      decOutput,
      empty,
    };
  }

  private reducePendingSourceRow(
    nodeId: string,
    backend: EngineSnapshot["backend"],
    targetModel: string,
    decUncached: number,
    decCached: number,
    decOutput: number,
    now: number,
  ): void {
    if (decUncached <= 0 && decCached <= 0 && decOutput <= 0) {
      return;
    }
    const rowKey = `${nodeId}::${backend}::${targetModel}`;

    // 1. Debit archived slice(s) in archivedTotals first so evicted pending source
    //    rows conserve lifetime tokens + matched costs + frontier costs atomically.
    const archBeforeP = this.archivedTotals.promptTokens;
    const archBeforeU = this.archivedTotals.uncachedPromptTokens;
    const archBeforeC = this.archivedTotals.cachedTokens;
    const archBeforeO = this.archivedTotals.outputTokens;
    const archBeforeCost = this.archivedTotals.archivedEstimatedCostUsd ?? 0;
    const archBeforeSav = this.archivedTotals.archivedCacheSavingsUsd ?? 0;
    const archivedTaken = this.debitArchivedPendingRow(
      rowKey,
      decUncached,
      decCached,
      decOutput,
    );
    this.pendingArchivedDebitDelta.prompt +=
      this.archivedTotals.promptTokens - archBeforeP;
    this.pendingArchivedDebitDelta.uncached +=
      this.archivedTotals.uncachedPromptTokens - archBeforeU;
    this.pendingArchivedDebitDelta.cached +=
      this.archivedTotals.cachedTokens - archBeforeC;
    this.pendingArchivedDebitDelta.output +=
      this.archivedTotals.outputTokens - archBeforeO;
    this.pendingArchivedDebitDelta.costUsd +=
      (this.archivedTotals.archivedEstimatedCostUsd ?? 0) - archBeforeCost;
    this.pendingArchivedDebitDelta.savingsUsd +=
      (this.archivedTotals.archivedCacheSavingsUsd ?? 0) - archBeforeSav;

    const remUncached = Math.max(0, decUncached - archivedTaken.takenUncached);
    const remCached = Math.max(0, decCached - archivedTaken.takenCached);
    const remOutput = Math.max(0, decOutput - archivedTaken.takenOutput);

    if (remUncached <= 0 && remCached <= 0 && remOutput <= 0) {
      return;
    }

    // 2. Debit any remaining reclassified tokens from the live presentation row
    //    while strictly preserving promptTokens === uncachedPromptTokens + cachedTokens.
    const row = this.rows.get(rowKey);
    if (!row) return;

    const curUncached =
      typeof row.uncachedPromptTokens === "number" &&
      Number.isFinite(row.uncachedPromptTokens)
        ? row.uncachedPromptTokens
        : Math.max(0, row.promptTokens - row.cachedTokens);

    const nextUncached = Math.max(0, curUncached - remUncached);
    const nextCached = Math.max(0, row.cachedTokens - remCached);
    const nextPrompt = nextUncached + nextCached;
    const nextOutput = Math.max(0, row.outputTokens - remOutput);

    if (
      nextPrompt === 0 &&
      nextUncached === 0 &&
      nextCached === 0 &&
      nextOutput === 0
    ) {
      this.rows.delete(rowKey);
      this.markDirty();
      return;
    }

    if (
      nextPrompt !== row.promptTokens ||
      nextUncached !== curUncached ||
      nextCached !== row.cachedTokens ||
      nextOutput !== row.outputTokens
    ) {
      row.promptTokens = nextPrompt;
      row.uncachedPromptTokens = nextUncached;
      row.cachedTokens = nextCached;
      row.outputTokens = nextOutput;
      row.lastUpdatedTs = now;
      this.markDirty();
    }
  }

  private consumeSelfAbsorbedPending(
    engBaseKey: string,
    nodeId: string,
    backend: EngineSnapshot["backend"],
    targetModel: string,
    uncachedAbsorbed: number,
    cachedAbsorbed: number,
    outputAbsorbed: number,
    now: number,
  ): void {
    if (
      uncachedAbsorbed <= 0 &&
      cachedAbsorbed <= 0 &&
      outputAbsorbed <= 0
    ) {
      return;
    }
    const byTarget = this.pendingAggregateCredits.get(engBaseKey);
    const cur = byTarget?.get(targetModel);
    if (!byTarget || !cur) return;

    const consumed = this.consumeFromPendingEntry(
      cur,
      uncachedAbsorbed,
      cachedAbsorbed,
      outputAbsorbed,
      now,
    );
    this.debitDailyPendingForSelfAbsorption(
      engBaseKey,
      targetModel,
      consumed.decUncached,
      consumed.decCached,
      consumed.decOutput,
      false,
    );

    // Upgrade existing live row attribution from engine-wide to per-model once confirmed.
    const row = this.rows.get(`${nodeId}::${backend}::${targetModel}`);
    if (row && row.attribution === "engine-wide") {
      row.attribution = "per-model";
      row.lastUpdatedTs = now;
    }

    let removed = false;
    if (consumed.empty) {
      byTarget.delete(targetModel);
      this.clearDailyPendingSource(engBaseKey, targetModel);
      removed = true;
      if (byTarget.size === 0) {
        this.pendingAggregateCredits.delete(engBaseKey);
        this.dailyPendingLedger.delete(engBaseKey);
      }
    }
    this.markDirty();
    if (removed) {
      this.pruneUnreferencedArchivedDebits();
    }
  }

  private consumePendingReclassification(
    engBaseKey: string,
    nodeId: string,
    backend: EngineSnapshot["backend"],
    uncachedReclass: number,
    cachedReclass: number,
    outputReclass: number,
    now: number,
  ): void {
    const byTarget = this.pendingAggregateCredits.get(engBaseKey);
    if (!byTarget || byTarget.size === 0) return;

    let remUncached = Math.max(0, uncachedReclass);
    let remCached = Math.max(0, cachedReclass);
    let remOutput = Math.max(0, outputReclass);
    if (remUncached === 0 && remCached === 0 && remOutput === 0) {
      return;
    }

    // Reclassify from UNATTRIBUTED first, then any other pending target model (oldest first).
    const targets = Array.from(byTarget.keys()).sort((a, b) => {
      const aUnattr = a === UNATTRIBUTED_MODEL_NAME ? 0 : 1;
      const bUnattr = b === UNATTRIBUTED_MODEL_NAME ? 0 : 1;
      if (aUnattr !== bUnattr) return aUnattr - bUnattr;
      const aTs = byTarget.get(a)?.lastSeenTs ?? 0;
      const bTs = byTarget.get(b)?.lastSeenTs ?? 0;
      if (aTs !== bTs) return aTs - bTs;
      return a.localeCompare(b);
    });

    let anyRemoved = false;
    for (const targetModel of targets) {
      if (remUncached === 0 && remCached === 0 && remOutput === 0) break;
      const cur = byTarget.get(targetModel);
      if (!cur) continue;

      const consumed = this.consumeFromPendingEntry(
        cur,
        remUncached,
        remCached,
        remOutput,
        now,
      );

      if (
        consumed.decUncached === 0 &&
        consumed.decCached === 0 &&
        consumed.decOutput === 0
      ) {
        continue;
      }

      remUncached = Math.max(0, remUncached - consumed.decUncached);
      remCached = Math.max(0, remCached - consumed.decCached);
      remOutput = Math.max(0, remOutput - consumed.decOutput);

      this.debitDailyPendingNonInclusive(
        engBaseKey,
        targetModel,
        nodeId,
        backend,
        consumed.decUncached,
        consumed.decCached,
        consumed.decOutput,
      );

      if (consumed.empty) {
        byTarget.delete(targetModel);
        this.clearDailyPendingSource(engBaseKey, targetModel);
        anyRemoved = true;
      }
      this.markDirty();

      this.reducePendingSourceRow(
        nodeId,
        backend,
        targetModel,
        consumed.decUncached,
        consumed.decCached,
        consumed.decOutput,
        now,
      );
    }

    if (byTarget.size === 0) {
      this.pendingAggregateCredits.delete(engBaseKey);
      this.dailyPendingLedger.delete(engBaseKey);
    }
    if (anyRemoved) {
      this.pruneUnreferencedArchivedDebits();
    }
  }

  private resetPendingCreditsDimension(
    engBaseKey: string,
    field: MetricDimension,
    promptIncludesCached: boolean,
  ): void {
    const byTarget = this.pendingAggregateCredits.get(engBaseKey);
    if (!byTarget || byTarget.size === 0) return;

    let anyRemoved = false;
    for (const [targetModel, cur] of Array.from(byTarget.entries())) {
      if (field === "output") {
        cur.output = 0;
      } else if (field === "prompt") {
        if (promptIncludesCached) {
          cur.prompt = 0;
          cur.uncached = 0;
          cur.cached = 0;
        } else {
          cur.uncached = 0;
          cur.prompt = cur.cached;
        }
      } else if (field === "uncached") {
        cur.uncached = 0;
        cur.prompt = cur.cached;
      } else if (field === "cached") {
        cur.cached = 0;
        if (!promptIncludesCached) {
          cur.prompt = cur.uncached;
        }
      }
      if (
        cur.prompt === 0 &&
        cur.uncached === 0 &&
        cur.cached === 0 &&
        cur.output === 0
      ) {
        byTarget.delete(targetModel);
        this.clearDailyPendingSource(engBaseKey, targetModel);
        anyRemoved = true;
      } else {
        const byDate = this.dailyPendingLedger.get(engBaseKey)?.get(targetModel);
        if (byDate) {
          for (const [dateKey, entry] of Array.from(byDate.entries())) {
            if (field === "output") {
              entry.output = 0;
            } else if (field === "prompt") {
              if (promptIncludesCached) {
                entry.prompt = 0;
                entry.uncached = 0;
                entry.cached = 0;
              } else {
                entry.uncached = 0;
                entry.prompt = entry.cached;
              }
            } else if (field === "uncached") {
              entry.uncached = 0;
              entry.prompt = entry.cached;
            } else if (field === "cached") {
              entry.cached = 0;
              if (!promptIncludesCached) {
                entry.prompt = entry.uncached;
              }
            }
            if (
              entry.prompt === 0 &&
              entry.uncached === 0 &&
              entry.cached === 0 &&
              entry.output === 0
            ) {
              byDate.delete(dateKey);
            }
          }
          if (byDate.size === 0) {
            this.clearDailyPendingSource(engBaseKey, targetModel);
          }
        }
      }
    }
    if (byTarget.size === 0) {
      this.pendingAggregateCredits.delete(engBaseKey);
      this.dailyPendingLedger.delete(engBaseKey);
    }
    this.markDirty();
    if (anyRemoved) {
      this.pruneUnreferencedArchivedDebits();
    }
  }

  private clearEngineModelBaselines(engBaseKey: string): void {
    const prefix = `${engBaseKey}::`;
    let deleted = false;
    for (const key of Array.from(this.modelBaselines.keys())) {
      if (key.startsWith(prefix)) {
        this.modelBaselines.delete(key);
        deleted = true;
      }
    }
    if (deleted) {
      this.markDirty();
    }
  }

  private sumOmittedModelBaselines(
    engBaseKey: string,
    reportedBaseKeys: Set<string>,
    field: "prompt" | "cached" | "output",
  ): number {
    const prefix = `${engBaseKey}::`;
    let sum = 0;
    for (const [key, baseline] of this.modelBaselines.entries()) {
      if (!key.startsWith(prefix) || reportedBaseKeys.has(key)) continue;
      const val = baseline[field];
      if (typeof val === "number" && Number.isFinite(val) && val > 0) {
        sum += val;
      }
    }
    return sum;
  }

  observeEngine(nodeId: string, nodeName: string, engine: EngineSnapshot): void {
    if (engine.role === "follower" || engine.role === "sidecar") {
      return;
    }
    const now = Date.now();
    const beforeNodeRows = new Map<
      string,
      {
        model: string;
        backend: EngineSnapshot["backend"];
        prompt: number;
        uncached: number;
        cached: number;
        output: number;
      }
    >();
    const nodePrefix = `${nodeId}::`;
    for (const [rk, row] of this.rows.entries()) {
      if (!rk.startsWith(nodePrefix)) continue;
      const uncached =
        typeof row.uncachedPromptTokens === "number" &&
        Number.isFinite(row.uncachedPromptTokens)
          ? row.uncachedPromptTokens
          : Math.max(0, row.promptTokens - row.cachedTokens);
      beforeNodeRows.set(rk, {
        model: row.model,
        backend: row.backend,
        prompt: row.promptTokens,
        uncached,
        cached: row.cachedTokens,
        output: row.outputTokens,
      });
    }
    const beforeArch = {
      prompt: this.archivedTotals.promptTokens,
      uncached: this.archivedTotals.uncachedPromptTokens,
      cached: this.archivedTotals.cachedTokens,
      output: this.archivedTotals.outputTokens,
      costUsd: this.archivedTotals.archivedEstimatedCostUsd ?? 0,
      savingsUsd: this.archivedTotals.archivedCacheSavingsUsd ?? 0,
    };

    this.pendingArchivedReclass = [];
    this.pendingDailySourceDebits = [];
    this.pendingDailyTargetReclass = [];
    this.pendingArchivedDebitDelta = {
      prompt: 0,
      uncached: 0,
      cached: 0,
      output: 0,
      costUsd: 0,
      savingsUsd: 0,
    };
    const observed = this.observeEngineCore(nodeId, nodeName, engine, now);
    if (observed) {
      this.recordDailyObservation(
        nodeId,
        engine,
        beforeNodeRows,
        beforeArch,
        now,
      );
      this.prunePresentationRows();
    }
    this.pendingArchivedReclass = [];
    this.pendingDailySourceDebits = [];
    this.pendingDailyTargetReclass = [];
    this.pendingArchivedDebitDelta = {
      prompt: 0,
      uncached: 0,
      cached: 0,
      output: 0,
      costUsd: 0,
      savingsUsd: 0,
    };
  }

  private recordDailyUncachedAddition(
    rowKey: string,
    dateKey: string,
    amount: number,
  ): void {
    const safe = Math.max(0, Math.round(amount));
    if (safe <= 0) return;
    let byDate = this.dailyUncachedLedger.get(rowKey);
    if (!byDate) {
      byDate = new Map<string, number>();
      this.dailyUncachedLedger.set(rowKey, byDate);
    }
    byDate.set(dateKey, (byDate.get(dateKey) ?? 0) + safe);
  }

  private debitDailyUncachedLedger(
    rowKey: string,
    dateKey: string,
    amount: number,
  ): void {
    const safe = Math.max(0, Math.round(amount));
    if (safe <= 0) return;
    const byDate = this.dailyUncachedLedger.get(rowKey);
    if (!byDate) return;
    const cur = byDate.get(dateKey) ?? 0;
    if (cur <= safe) {
      byDate.delete(dateKey);
      if (byDate.size === 0) {
        this.dailyUncachedLedger.delete(rowKey);
      }
    } else {
      byDate.set(dateKey, cur - safe);
    }
  }

  /**
   * Reclassify up to `reqCount` uncached prompt tokens into cached prompt tokens
   * on the ORIGINAL UTC day(s) recorded in `dailyUncachedLedger` (falling back to
   * scanning matching model entries across `dailyBuckets` for pre-ledger files).
   * Conserves `promptTokens = uncachedPromptTokens + cachedTokens`, per-model
   * rollups (or overflow), and exact USD / cacheSavings across UTC midnight.
   */
  private reclassifyDailyUncachedToCached(
    rowKey: string,
    model: string,
    backend: EngineSnapshot["backend"],
    reqCount: number,
  ): number {
    let rem = Math.max(0, Math.round(reqCount));
    if (rem <= 0) return 0;

    const overrides = this.resolvePricingOverrides();
    const modelKey = buildDailyModelKey(backend, model);
    let totalMoved = 0;

    const applyToBucket = (bucket: DailyTokenBucket, move: number): number => {
      const bucketAvail = Math.max(0, bucket.uncachedPromptTokens);
      if (bucketAvail <= 0) return 0;

      const hasBreakdown = Boolean(
        (bucket.models && bucket.models.length > 0) || bucket.overflow,
      );
      if (!hasBreakdown) {
        const actualMove = Math.min(move, bucketAvail);
        if (actualMove <= 0) return 0;
        const { costUsd, savingsUsd } = computeModelCostDelta(
          model,
          -actualMove,
          actualMove,
          0,
          overrides,
        );
        bucket.uncachedPromptTokens = Math.max(
          0,
          bucket.uncachedPromptTokens - actualMove,
        );
        bucket.cachedTokens += actualMove;
        bucket.estimatedCostUsd = Math.max(0, bucket.estimatedCostUsd + costUsd);
        bucket.cacheSavingsUsd = Math.max(
          0,
          bucket.cacheSavingsUsd + savingsUsd,
        );
        return actualMove;
      }

      const spilled =
        this.dailyOverflowModelKeys.get(bucket.date)?.has(modelKey) === true;
      const entry = bucket.models?.find(
        (m) => m.model === model && m.backend === backend,
      );
      const entryAvail =
        !spilled && entry ? Math.max(0, entry.uncachedPromptTokens) : 0;
      const ovAvail = bucket.overflow
        ? Math.max(0, bucket.overflow.uncachedPromptTokens)
        : 0;

      const req = Math.min(move, bucketAvail);
      // Split late-cache reclassification strictly by available uncached coverage
      // between retained `models[]` and `overflow` so bucket totals and per-model/overflow
      // rollups stay identically conserved.
      const entryMove = Math.min(req, entryAvail);
      const ovMove = Math.min(req - entryMove, ovAvail);
      const actualMove = entryMove + ovMove;
      if (actualMove <= 0) return 0;

      const { costUsd, savingsUsd } = computeModelCostDelta(
        model,
        -actualMove,
        actualMove,
        0,
        overrides,
      );
      bucket.uncachedPromptTokens = Math.max(
        0,
        bucket.uncachedPromptTokens - actualMove,
      );
      bucket.cachedTokens += actualMove;
      bucket.estimatedCostUsd = Math.max(0, bucket.estimatedCostUsd + costUsd);
      bucket.cacheSavingsUsd = Math.max(0, bucket.cacheSavingsUsd + savingsUsd);

      if (entryMove > 0 && entry) {
        const eDelta = computeModelCostDelta(
          model,
          -entryMove,
          entryMove,
          0,
          overrides,
        );
        entry.uncachedPromptTokens = Math.max(
          0,
          entry.uncachedPromptTokens - entryMove,
        );
        entry.cachedTokens += entryMove;
        entry.estimatedCostUsd = Math.max(
          0,
          entry.estimatedCostUsd + eDelta.costUsd,
        );
        entry.cacheSavingsUsd = Math.max(
          0,
          entry.cacheSavingsUsd + eDelta.savingsUsd,
        );
      }

      if (ovMove > 0 && bucket.overflow) {
        const oDelta = computeModelCostDelta(
          model,
          -ovMove,
          ovMove,
          0,
          overrides,
        );
        this.applyDeltaToDailyOverflow(
          bucket,
          model,
          backend,
          0,
          -ovMove,
          ovMove,
          0,
          oDelta.costUsd,
          oDelta.savingsUsd,
        );
      }

      return actualMove;
    };

    // Pass 1: Use persisted per-row UTC-day uncached ledger (most recent day first)
    const byDate = this.dailyUncachedLedger.get(rowKey);
    if (byDate && byDate.size > 0) {
      const datesDesc = Array.from(byDate.keys()).sort((a, b) =>
        b.localeCompare(a),
      );
      for (const origDate of datesDesc) {
        if (rem <= 0) break;
        const availLedger = byDate.get(origDate) ?? 0;
        if (availLedger <= 0) {
          byDate.delete(origDate);
          continue;
        }
        const origBucket = this.dailyBuckets.get(origDate);
        if (!origBucket) {
          byDate.delete(origDate);
          continue;
        }
        const reqMove = Math.min(
          rem,
          availLedger,
          Math.max(0, origBucket.uncachedPromptTokens),
        );
        if (reqMove <= 0) continue;
        const moved = applyToBucket(origBucket, reqMove);
        if (moved <= 0) continue;
        if (availLedger <= moved) {
          byDate.delete(origDate);
        } else {
          byDate.set(origDate, availLedger - moved);
        }
        rem -= moved;
        totalMoved += moved;
      }
      if (byDate.size === 0) {
        this.dailyUncachedLedger.delete(rowKey);
      }
    }

    // Pass 2: Fallback for legacy v6 buckets created before dailyUncachedLedger existed
    if (rem > 0 && model) {
      const allDatesDesc = Array.from(this.dailyBuckets.keys()).sort((a, b) =>
        b.localeCompare(a),
      );
      for (const origDate of allDatesDesc) {
        if (rem <= 0) break;
        const origBucket = this.dailyBuckets.get(origDate)!;
        const entry = origBucket.models?.find(
          (m) => m.model === model && m.backend === backend,
        );
        const spilled =
          this.dailyOverflowModelKeys.get(origDate)?.has(modelKey) === true;
        const avail =
          (entry?.uncachedPromptTokens ?? 0) +
          (spilled || (!entry && origBucket.overflow)
            ? (origBucket.overflow?.uncachedPromptTokens ?? 0)
            : 0);
        if (avail <= 0) continue;
        const reqMove = Math.min(
          rem,
          avail,
          Math.max(0, origBucket.uncachedPromptTokens),
        );
        if (reqMove <= 0) continue;
        const moved = applyToBucket(origBucket, reqMove);
        if (moved <= 0) continue;
        rem -= moved;
        totalMoved += moved;
      }
    }

    return totalMoved;
  }

  /**
   * Debit a pending `sourceModel` on its original UTC day bucket (updating retained
   * `models[]` and/or `overflow` plus exact USD/cacheSavings). Supports pure
   * cached->uncached reversals (`decP = 0, decC > 0`), normal debits (`decP >= decC`),
   * and mixed debits (`0 < decP < decC`, yielding `dU = decC - decP > 0`) while
   * strictly preserving `0 <= cached <= prompt` and `uncached === prompt - cached`.
   * Returns the exact signed deltas applied to the bucket's breakdown so callers
   * keep bucket totals identically conserved.
   */
  private debitDailyBucketModel(
    bucket: DailyTokenBucket,
    model: string,
    backend: EngineSnapshot["backend"],
    decP: number,
    _decU: number,
    decC: number,
    decO: number,
    sourceRowGone: boolean,
  ): {
    dP: number;
    dU: number;
    dC: number;
    dO: number;
    dCostUsd: number;
    dSavingsUsd: number;
  } {
    const overrides = this.resolvePricingOverrides();
    const hasBreakdown = Boolean(
      (bucket.models && bucket.models.length > 0) || bucket.overflow,
    );

    let remP = Math.max(0, Math.round(decP));
    let remC = Math.max(0, Math.round(decC));
    let remO = Math.max(0, Math.round(decO));
    if (remP === 0 && remC === 0 && remO === 0) {
      return { dP: 0, dU: 0, dC: 0, dO: 0, dCostUsd: 0, dSavingsUsd: 0 };
    }

    if (!hasBreakdown) {
      const takeC = Math.min(bucket.cachedTokens, remC);
      const takeP = Math.min(remP, bucket.uncachedPromptTokens + takeC);
      const takeO = Math.min(bucket.outputTokens, remO);
      const dP = -takeP;
      const dC = -takeC;
      const dU = takeC - takeP;
      const dO = -takeO;
      if (dP === 0 && dU === 0 && dC === 0 && dO === 0) {
        return { dP: 0, dU: 0, dC: 0, dO: 0, dCostUsd: 0, dSavingsUsd: 0 };
      }
      const delta = computeModelCostDelta(model, dU, dC, dO, overrides);
      return {
        dP,
        dU,
        dC,
        dO,
        dCostUsd: delta.costUsd,
        dSavingsUsd: delta.savingsUsd,
      };
    }

    let totalP = 0;
    let totalU = 0;
    let totalC = 0;
    let totalO = 0;
    let totalCost = 0;
    let totalSav = 0;

    const entry = bucket.models?.find(
      (m) => m.model === model && m.backend === backend,
    );
    if (entry) {
      const takeC = Math.min(entry.cachedTokens, remC);
      const takeP = Math.min(remP, entry.uncachedPromptTokens + takeC);
      const takeO = Math.min(entry.outputTokens, remO);
      const dP = -takeP;
      const dC = -takeC;
      const dU = takeC - takeP;
      const dO = -takeO;
      if (dP !== 0 || dU !== 0 || dC !== 0 || dO !== 0) {
        entry.uncachedPromptTokens = Math.max(
          0,
          entry.uncachedPromptTokens + dU,
        );
        entry.cachedTokens = Math.max(0, entry.cachedTokens + dC);
        entry.promptTokens = entry.uncachedPromptTokens + entry.cachedTokens;
        entry.outputTokens = Math.max(0, entry.outputTokens + dO);
        const drained =
          entry.promptTokens === 0 &&
          entry.uncachedPromptTokens === 0 &&
          entry.cachedTokens === 0 &&
          entry.outputTokens === 0;
        const delta = drained
          ? { costUsd: -entry.estimatedCostUsd, savingsUsd: -entry.cacheSavingsUsd }
          : computeModelCostDelta(model, dU, dC, dO, overrides);
        if (drained) {
          bucket.models = bucket.models!.filter((m) => m !== entry);
          if (bucket.models.length === 0) {
            delete bucket.models;
          }
        } else {
          entry.estimatedCostUsd = Math.max(
            0,
            entry.estimatedCostUsd + delta.costUsd,
          );
          entry.cacheSavingsUsd = Math.max(
            0,
            entry.cacheSavingsUsd + delta.savingsUsd,
          );
          if (entry.estimatedCostUsd < 1e-15) entry.estimatedCostUsd = 0;
          if (entry.cacheSavingsUsd < 1e-15) entry.cacheSavingsUsd = 0;
        }
        totalP += dP;
        totalU += dU;
        totalC += dC;
        totalO += dO;
        totalCost += delta.costUsd;
        totalSav += delta.savingsUsd;
        remP -= takeP;
        remC -= takeC;
        remO -= takeO;
      }
    }

    if ((remP > 0 || remC > 0 || remO > 0) && bucket.overflow) {
      const ov = bucket.overflow;
      const takeC = Math.min(ov.cachedTokens, remC);
      const takeP = Math.min(remP, ov.uncachedPromptTokens + takeC);
      const takeO = Math.min(ov.outputTokens, remO);
      const dP = -takeP;
      const dC = -takeC;
      const dU = takeC - takeP;
      const dO = -takeO;
      if (dP !== 0 || dU !== 0 || dC !== 0 || dO !== 0) {
        const willDrain =
          ov.promptTokens + dP <= 0 &&
          ov.uncachedPromptTokens + dU <= 0 &&
          ov.cachedTokens + dC <= 0 &&
          ov.outputTokens + dO <= 0;
        const delta = willDrain
          ? { costUsd: -ov.estimatedCostUsd, savingsUsd: -ov.cacheSavingsUsd }
          : computeModelCostDelta(model, dU, dC, dO, overrides);
        this.applyDeltaToDailyOverflow(
          bucket,
          model,
          backend,
          dP,
          dU,
          dC,
          dO,
          delta.costUsd,
          delta.savingsUsd,
        );
        if (bucket.overflow && sourceRowGone) {
          const spilled = this.dailyOverflowModelKeys.get(bucket.date);
          const mk = buildDailyModelKey(backend, model);
          if (spilled?.delete(mk)) {
            bucket.overflow.modelCount = Math.max(
              Math.max(1, spilled.size),
              bucket.overflow.modelCount - 1,
            );
          }
        }
        totalP += dP;
        totalU += dU;
        totalC += dC;
        totalO += dO;
        totalCost += delta.costUsd;
        totalSav += delta.savingsUsd;
      }
    }

    return {
      dP: totalP,
      dU: totalU,
      dC: totalC,
      dO: totalO,
      dCostUsd: totalCost,
      dSavingsUsd: totalSav,
    };
  }

  /**
   * Apply any remaining negative prompt/cached/output residual across existing UTC
   * daily buckets (most recent day first) so bucket totals, per-model/overflow
   * rollups, costs, and `dailyUncachedLedger` remain strictly conserved.
   */
  private applyNegativeDailyResidual(
    rowKey: string,
    model: string,
    backend: EngineSnapshot["backend"],
    dP: number,
    dC: number,
    dO: number,
  ): { appliedP: number; appliedU: number; appliedC: number; appliedO: number } {
    let remP = Math.max(0, Math.round(-dP));
    let remC = Math.max(0, Math.round(-dC));
    let remO = Math.max(0, Math.round(-dO));
    if (remP === 0 && remC === 0 && remO === 0) {
      return { appliedP: 0, appliedU: 0, appliedC: 0, appliedO: 0 };
    }

    let appliedP = 0;
    let appliedU = 0;
    let appliedC = 0;
    let appliedO = 0;
    const sourceRowGone =
      !this.rows.has(rowKey) && !this.archivedPendingDebits.has(rowKey);
    const datesDesc = Array.from(this.dailyBuckets.keys()).sort((a, b) =>
      b.localeCompare(a),
    );

    for (const dateKey of datesDesc) {
      if (remP === 0 && remC === 0 && remO === 0) break;
      const bucket = this.dailyBuckets.get(dateKey)!;
      const applied = this.debitDailyBucketModel(
        bucket,
        model,
        backend,
        remP,
        remP - remC,
        remC,
        remO,
        sourceRowGone,
      );
      if (
        applied.dP === 0 &&
        applied.dU === 0 &&
        applied.dC === 0 &&
        applied.dO === 0
      ) {
        continue;
      }
      bucket.promptTokens = Math.max(
        0,
        Math.round(bucket.promptTokens + applied.dP),
      );
      bucket.uncachedPromptTokens = Math.max(
        0,
        Math.round(bucket.uncachedPromptTokens + applied.dU),
      );
      bucket.cachedTokens = Math.max(
        0,
        Math.round(bucket.cachedTokens + applied.dC),
      );
      bucket.outputTokens = Math.max(
        0,
        Math.round(bucket.outputTokens + applied.dO),
      );
      bucket.estimatedCostUsd = Math.max(
        0,
        bucket.estimatedCostUsd + applied.dCostUsd,
      );
      bucket.cacheSavingsUsd = Math.max(
        0,
        bucket.cacheSavingsUsd + applied.dSavingsUsd,
      );
      if (bucket.estimatedCostUsd < 1e-15) bucket.estimatedCostUsd = 0;
      if (bucket.cacheSavingsUsd < 1e-15) bucket.cacheSavingsUsd = 0;
      if (applied.dU < 0) {
        this.debitDailyUncachedLedger(rowKey, dateKey, -applied.dU);
      } else if (applied.dU > 0) {
        this.recordDailyUncachedAddition(rowKey, dateKey, applied.dU);
      }
      appliedP += applied.dP;
      appliedU += applied.dU;
      appliedC += applied.dC;
      appliedO += applied.dO;
      remP = Math.max(0, remP + applied.dP);
      remC = Math.max(0, remC + applied.dC);
      remO = Math.max(0, remO + applied.dO);
    }

    return { appliedP, appliedU, appliedC, appliedO };
  }

  /**
   * Apply pending attribution transfers (`sourceModel -> targetModel(s)`) directly
   * on the ORIGINAL UTC day(s) where those pending credits were recorded, returning
   * exact signed per-row adjustments already applied historically so
   * `recordDailyObservation` computes exact conserved residuals without sign-clamping.
   */
  private applyPendingDailyTransfers(): {
    changed: boolean;
    rowAdjustments: Map<
      string,
      { dP: number; dU: number; dC: number; dO: number }
    >;
  } {
    const rowAdjustments = new Map<
      string,
      { dP: number; dU: number; dC: number; dO: number }
    >();
    if (this.pendingDailySourceDebits.length === 0) {
      return { changed: false, rowAdjustments };
    }

    const overrides = this.resolvePricingOverrides();
    const recordAdj = (
      rk: string,
      dP: number,
      dU: number,
      dC: number,
      dO: number,
    ): void => {
      const existing = rowAdjustments.get(rk);
      if (existing) {
        existing.dP += dP;
        existing.dU += dU;
        existing.dC += dC;
        existing.dO += dO;
      } else {
        rowAdjustments.set(rk, { dP, dU, dC, dO });
      }
    };

    const debitsByDate = new Map<string, PendingDailySourceDebit[]>();
    for (const deb of this.pendingDailySourceDebits) {
      if (deb.dP === 0 && deb.dU === 0 && deb.dC === 0 && deb.dO === 0) {
        continue;
      }
      let list = debitsByDate.get(deb.dateKey);
      if (!list) {
        list = [];
        debitsByDate.set(deb.dateKey, list);
      }
      list.push(deb);
    }

    const targets = this.pendingDailyTargetReclass.map((t) => ({
      ...t,
      remP: Math.max(0, t.reclassP),
      remC: Math.max(0, t.reclassC),
      remO: Math.max(0, t.reclassO),
    }));

    let changed = false;
    const datesAsc = Array.from(debitsByDate.keys()).sort();

    for (const origDate of datesAsc) {
      const origBucket = this.dailyBuckets.get(origDate);
      if (!origBucket) continue;

      const debits = debitsByDate.get(origDate)!;
      let dayDebP = 0;
      let dayDebC = 0;
      let dayDebO = 0;

      for (const deb of debits) {
        const sourceRowGone =
          !this.rows.has(deb.sourceRowKey) &&
          !this.archivedPendingDebits.has(deb.sourceRowKey);
        const applied = this.debitDailyBucketModel(
          origBucket,
          deb.sourceModel,
          deb.sourceBackend,
          -deb.dP,
          -deb.dU,
          -deb.dC,
          -deb.dO,
          sourceRowGone,
        );
        if (
          applied.dP === 0 &&
          applied.dU === 0 &&
          applied.dC === 0 &&
          applied.dO === 0
        ) {
          continue;
        }
        origBucket.promptTokens = Math.max(
          0,
          Math.round(origBucket.promptTokens + applied.dP),
        );
        origBucket.uncachedPromptTokens = Math.max(
          0,
          Math.round(origBucket.uncachedPromptTokens + applied.dU),
        );
        origBucket.cachedTokens = Math.max(
          0,
          Math.round(origBucket.cachedTokens + applied.dC),
        );
        origBucket.outputTokens = Math.max(
          0,
          Math.round(origBucket.outputTokens + applied.dO),
        );
        origBucket.estimatedCostUsd = Math.max(
          0,
          origBucket.estimatedCostUsd + applied.dCostUsd,
        );
        origBucket.cacheSavingsUsd = Math.max(
          0,
          origBucket.cacheSavingsUsd + applied.dSavingsUsd,
        );
        if (applied.dU < 0) {
          this.debitDailyUncachedLedger(deb.sourceRowKey, origDate, -applied.dU);
        } else if (applied.dU > 0) {
          this.recordDailyUncachedAddition(
            deb.sourceRowKey,
            origDate,
            applied.dU,
          );
        }
        recordAdj(
          deb.sourceRowKey,
          applied.dP,
          applied.dU,
          applied.dC,
          applied.dO,
        );
        dayDebP += Math.max(0, -applied.dP);
        dayDebC += Math.max(0, -applied.dC);
        dayDebO += Math.max(0, -applied.dO);
        changed = true;
      }

      if (dayDebP === 0 && dayDebC === 0 && dayDebO === 0) continue;
      if (targets.length === 0) continue;

      const sumRemP = targets.reduce((s, t) => s + t.remP, 0);
      const sumRemO = targets.reduce((s, t) => s + t.remO, 0);
      const pAlloc = distributeIntegerDelta(
        Math.min(dayDebP, sumRemP),
        targets.map((t) => t.remP),
      );
      const oAlloc = distributeIntegerDelta(
        Math.min(dayDebO, sumRemO),
        targets.map((t) => t.remO),
      );

      // Cap each target's cached allocation on `origBucket` by `pAlloc[j]` plus any
      // existing uncached headroom in its own retained `models[]` entry on `origBucket`
      // (spilled overflow targets never borrow shared overflow headroom here; any
      // excess cached residual is reclassified cleanly by `reclassifyDailyUncachedToCached`).
      const cCaps = targets.map((t, j) => {
        if (t.remC <= 0) return 0;
        const tModelKey = buildDailyModelKey(t.targetBackend, t.targetModel);
        const tSpilled =
          this.dailyOverflowModelKeys.get(origDate)?.has(tModelKey) === true;
        const tEntry = origBucket.models?.find(
          (m) => m.model === t.targetModel && m.backend === t.targetBackend,
        );
        const existingU =
          !tSpilled && tEntry ? Math.max(0, tEntry.uncachedPromptTokens) : 0;
        return Math.min(t.remC, pAlloc[j] + existingU);
      });
      const sumCCaps = cCaps.reduce((s, v) => s + v, 0);
      const cAlloc = distributeIntegerDelta(
        Math.min(dayDebC, sumCCaps),
        cCaps,
      );

      for (let j = 0; j < targets.length; j++) {
        const t = targets[j];
        const tP = pAlloc[j];
        const tC = cAlloc[j];
        const tO = oAlloc[j];
        const tU = tP - tC;
        if (tP === 0 && tU === 0 && tC === 0 && tO === 0) continue;

        t.remP -= tP;
        t.remC -= tC;
        t.remO -= tO;

        const { costUsd, savingsUsd } = computeModelCostDelta(
          t.targetModel,
          tU,
          tC,
          tO,
          overrides,
        );
        origBucket.promptTokens = Math.max(
          0,
          Math.round(origBucket.promptTokens + tP),
        );
        origBucket.uncachedPromptTokens = Math.max(
          0,
          Math.round(origBucket.uncachedPromptTokens + tU),
        );
        origBucket.cachedTokens = Math.max(
          0,
          Math.round(origBucket.cachedTokens + tC),
        );
        origBucket.outputTokens = Math.max(
          0,
          Math.round(origBucket.outputTokens + tO),
        );
        origBucket.estimatedCostUsd = Math.max(
          0,
          origBucket.estimatedCostUsd + costUsd,
        );
        origBucket.cacheSavingsUsd = Math.max(
          0,
          origBucket.cacheSavingsUsd + savingsUsd,
        );

        this.applyDailyBucketModelDelta(
          origBucket,
          t.targetModel,
          t.targetBackend,
          tP,
          tU,
          tC,
          tO,
          costUsd,
          savingsUsd,
        );

        if (tU > 0) {
          this.recordDailyUncachedAddition(t.targetRowKey, origDate, tU);
        } else if (tU < 0) {
          this.debitDailyUncachedLedger(t.targetRowKey, origDate, -tU);
        }

        recordAdj(t.targetRowKey, tP, tU, tC, tO);
        changed = true;
      }

      if (origBucket.estimatedCostUsd < 1e-15) origBucket.estimatedCostUsd = 0;
      if (origBucket.cacheSavingsUsd < 1e-15) origBucket.cacheSavingsUsd = 0;
    }

    return { changed, rowAdjustments };
  }

  private recordDailyObservation(
    nodeId: string,
    engine: EngineSnapshot,
    beforeNodeRows: Map<
      string,
      {
        model: string;
        backend: EngineSnapshot["backend"];
        prompt: number;
        uncached: number;
        cached: number;
        output: number;
      }
    >,
    beforeArch: {
      prompt: number;
      uncached: number;
      cached: number;
      output: number;
      costUsd: number;
      savingsUsd: number;
    },
    now: number,
  ): void {
    const nodePrefix = `${nodeId}::`;
    const allKeys = new Set<string>(beforeNodeRows.keys());
    for (const rk of this.rows.keys()) {
      if (rk.startsWith(nodePrefix)) allKeys.add(rk);
    }

    const dateKey = utcDateKey(now);
    const overrides = this.resolvePricingOverrides();
    let anyHistoricalBucketChanged = false;

    let netPrompt = this.archivedTotals.promptTokens - beforeArch.prompt;
    let netUncached =
      this.archivedTotals.uncachedPromptTokens - beforeArch.uncached;
    let netCached = this.archivedTotals.cachedTokens - beforeArch.cached;
    let netOutput = this.archivedTotals.outputTokens - beforeArch.output;
    let netCostUsd =
      (this.archivedTotals.archivedEstimatedCostUsd ?? 0) - beforeArch.costUsd;
    let netSavingsUsd =
      (this.archivedTotals.archivedCacheSavingsUsd ?? 0) -
      beforeArch.savingsUsd;

    // Route any archived row uncached->cached reclassifications back to their original UTC day(s)
    if (this.pendingArchivedReclass.length > 0) {
      for (const item of this.pendingArchivedReclass) {
        const moved = this.reclassifyDailyUncachedToCached(
          item.rowKey,
          item.model,
          item.backend,
          item.count,
        );
        if (moved > 0) {
          anyHistoricalBucketChanged = true;
        }
        const { costUsd, savingsUsd } = computeModelCostDelta(
          item.model,
          -item.count,
          item.count,
          0,
          overrides,
        );
        netUncached += item.count;
        netCached -= item.count;
        netCostUsd -= costUsd;
        netSavingsUsd -= savingsUsd;
      }
      if (Math.abs(netCostUsd) < 1e-15) netCostUsd = 0;
      if (Math.abs(netSavingsUsd) < 1e-15) netSavingsUsd = 0;
    }

    // Route cross-midnight (or same-day) pending attribution transfers (`sourceModel -> targetModel`)
    // directly onto their ORIGINAL UTC day(s) so neither models[] nor today's bucket overcount.
    const pendingTransfers = this.applyPendingDailyTransfers();
    if (pendingTransfers.changed) {
      anyHistoricalBucketChanged = true;
      netPrompt -= this.pendingArchivedDebitDelta.prompt;
      netUncached -= this.pendingArchivedDebitDelta.uncached;
      netCached -= this.pendingArchivedDebitDelta.cached;
      netOutput -= this.pendingArchivedDebitDelta.output;
      netCostUsd -= this.pendingArchivedDebitDelta.costUsd;
      netSavingsUsd -= this.pendingArchivedDebitDelta.savingsUsd;
      if (Math.abs(netCostUsd) < 1e-15) netCostUsd = 0;
      if (Math.abs(netSavingsUsd) < 1e-15) netSavingsUsd = 0;
    }

    const modelDeltas: Array<{
      model: string;
      backend: EngineSnapshot["backend"];
      dPrompt: number;
      dUncached: number;
      dCached: number;
      dOutput: number;
      dCostUsd: number;
      dSavingsUsd: number;
    }> = [];

    for (const rk of allKeys) {
      const prev = beforeNodeRows.get(rk);
      const cur = this.rows.get(rk);
      const prevP = prev?.prompt ?? 0;
      const prevU = prev?.uncached ?? 0;
      const prevC = prev?.cached ?? 0;
      const prevO = prev?.output ?? 0;
      const curP = cur?.promptTokens ?? 0;
      const curU = cur
        ? typeof cur.uncachedPromptTokens === "number" &&
          Number.isFinite(cur.uncachedPromptTokens)
          ? cur.uncachedPromptTokens
          : Math.max(0, cur.promptTokens - cur.cachedTokens)
        : 0;
      const curC = cur?.cachedTokens ?? 0;
      const curO = cur?.outputTokens ?? 0;

      let dP = curP - prevP;
      let dU = curU - prevU;
      let dC = curC - prevC;
      let dO = curO - prevO;

      const histAdj = pendingTransfers.rowAdjustments.get(rk);
      if (histAdj) {
        // Exact signed subtraction preserves `dP === dU + dC` without dropping
        // compensating negative `dU` residuals when late-arriving cached tokens
        // exceed the remaining prompt delta on today's bucket.
        dP -= histAdj.dP;
        dU -= histAdj.dU;
        dC -= histAdj.dC;
        dO -= histAdj.dO;
      }

      if (dP === 0 && dU === 0 && dC === 0 && dO === 0) continue;

      const model = cur?.model ?? prev?.model ?? "";
      const backend = cur?.backend ?? prev?.backend ?? engine.backend;

      // Apply any remaining negative prompt, cached, or output residual against
      // existing UTC daily buckets (most recent day first) before handling
      // uncached->cached reclassification or positive additions on today's bucket.
      if (dP < 0 || dC < 0 || dO < 0) {
        const neg = this.applyNegativeDailyResidual(
          rk,
          model,
          backend,
          dP < 0 ? dP : 0,
          dC < 0 ? dC : 0,
          dO < 0 ? dO : 0,
        );
        if (
          neg.appliedP !== 0 ||
          neg.appliedU !== 0 ||
          neg.appliedC !== 0 ||
          neg.appliedO !== 0
        ) {
          anyHistoricalBucketChanged = true;
          dP -= neg.appliedP;
          dU -= neg.appliedU;
          dC -= neg.appliedC;
          dO -= neg.appliedO;
        }
        if (dP < 0 || dC < 0 || dO < 0) {
          // Guard against undated legacy pre-v6 tokens or >90d pruned buckets
          // while preserving `dP === dU + dC`.
          dP = Math.max(0, dP);
          dC = Math.max(0, dC);
          dO = Math.max(0, dO);
          dU = dP - dC;
        }
      }

      if (dP === 0 && dU === 0 && dC === 0 && dO === 0) continue;

      // Cross-midnight safe late-cache reclassification: when uncached decreases while
      // cached increases, debit/credit the original UTC day(s) where those uncached tokens
      // were recorded instead of clamping uncached to 0 on today's bucket.
      let adjU = dU;
      let adjC = dC;
      if (dU < 0 && dC > 0) {
        const reclassReq = Math.min(-dU, dC);
        const moved = this.reclassifyDailyUncachedToCached(
          rk,
          model,
          backend,
          reclassReq,
        );
        if (moved > 0) {
          anyHistoricalBucketChanged = true;
        }
        adjU = dU + reclassReq;
        adjC = dC - reclassReq;
      }

      if (adjU > 0) {
        this.recordDailyUncachedAddition(rk, dateKey, adjU);
      } else if (adjU < 0) {
        this.debitDailyUncachedLedger(rk, dateKey, -adjU);
      }

      if (dP === 0 && adjU === 0 && adjC === 0 && dO === 0) {
        continue;
      }

      const { costUsd, savingsUsd } = computeModelCostDelta(
        model,
        adjU,
        adjC,
        dO,
        overrides,
      );
      netPrompt += dP;
      netUncached += adjU;
      netCached += adjC;
      netOutput += dO;
      netCostUsd += costUsd;
      netSavingsUsd += savingsUsd;
      modelDeltas.push({
        model,
        backend,
        dPrompt: dP,
        dUncached: adjU,
        dCached: adjC,
        dOutput: dO,
        dCostUsd: costUsd,
        dSavingsUsd: savingsUsd,
      });
    }

    const safeDecode = sanitizeNullablePeakDecode(engine.decodeTps);
    const safePrefill = sanitizeNullablePeakPrefill(engine.prefillTps);
    const hasTokenChange =
      netPrompt !== 0 ||
      netUncached !== 0 ||
      netCached !== 0 ||
      netOutput !== 0 ||
      modelDeltas.length > 0;

    if (!hasTokenChange && safeDecode === null && safePrefill === null) {
      if (anyHistoricalBucketChanged) {
        this.markDirty();
      }
      return;
    }

    const bucket = this.getOrCreateDailyBucket(dateKey);
    let bucketChanged = anyHistoricalBucketChanged;

    if (hasTokenChange) {
      bucket.promptTokens = Math.max(0, Math.round(bucket.promptTokens + netPrompt));
      bucket.uncachedPromptTokens = Math.max(
        0,
        Math.round(bucket.uncachedPromptTokens + netUncached),
      );
      bucket.cachedTokens = Math.max(0, Math.round(bucket.cachedTokens + netCached));
      bucket.outputTokens = Math.max(0, Math.round(bucket.outputTokens + netOutput));
      bucket.estimatedCostUsd = Math.max(0, bucket.estimatedCostUsd + netCostUsd);
      bucket.cacheSavingsUsd = Math.max(0, bucket.cacheSavingsUsd + netSavingsUsd);
      if (bucket.estimatedCostUsd < 1e-15) bucket.estimatedCostUsd = 0;
      if (bucket.cacheSavingsUsd < 1e-15) bucket.cacheSavingsUsd = 0;
      for (const md of modelDeltas) {
        this.applyDailyBucketModelDelta(
          bucket,
          md.model,
          md.backend,
          md.dPrompt,
          md.dUncached,
          md.dCached,
          md.dOutput,
          md.dCostUsd,
          md.dSavingsUsd,
        );
      }
      bucketChanged = true;
    }

    if (
      safeDecode !== null &&
      (bucket.peakDecodeTps === null || safeDecode > bucket.peakDecodeTps)
    ) {
      bucket.peakDecodeTps = safeDecode;
      bucketChanged = true;
    }
    if (
      safePrefill !== null &&
      (bucket.peakPrefillTps === null || safePrefill > bucket.peakPrefillTps)
    ) {
      bucket.peakPrefillTps = safePrefill;
      bucketChanged = true;
    }

    if (bucketChanged) {
      this.pruneDailyBuckets();
      this.markDirty();
    }
  }

  private observeEngineCore(
    nodeId: string,
    nodeName: string,
    engine: EngineSnapshot,
    now: number,
  ): boolean {
    const engBaseKey = buildEngineBaseKey(nodeId, engine);
    const promptIncludesCached = resolvePromptIncludesCached(engine);
    const prevSource = this.engineSources.get(engBaseKey);
    const curCachedMetricSource = readCachedMetricSource(engine);

    const rawValidPerModel = (engine.perModelTokens ?? []).filter(
      (pm) => pm && pm.model && !SYNTHETIC_MULTI_MODEL_RE.test(pm.model),
    );
    // Deduplicate by model name if a backend ever emits duplicate entries in one poll
    const dedupPerModel = new Map<string, (typeof rawValidPerModel)[number]>();
    for (const pm of rawValidPerModel) {
      dedupPerModel.set(pm.model, pm);
    }
    const validPerModel = Array.from(dedupPerModel.values());

    // Case 1: True per-model cumulative token counters reported (e.g. mlx-serve /metrics.json `usage`).
    if (validPerModel.length > 0) {
      const prevEngBase = this.engineBaselines.get(engBaseKey) ?? null;

      if (prevSource !== "per-model") {
        this.engineSources.set(engBaseKey, "per-model");
        this.markDirty();
      }

      const engP = sanitizeCounter(engine.promptTokensTotal);
      const engC = sanitizeCounter(engine.cachedTokensTotal);
      const engO = sanitizeCounter(engine.outputTokensTotal);

      // Guard against full-counter recount spikes if engine baseline itself was evicted
      const engEvictedReseed =
        !prevEngBase &&
        (this.evictedBaselines.has(engBaseKey) ||
          (this.evictedBaselineOverflow &&
            validPerModel.some((pm) =>
              this.rows.has(`${nodeId}::${engine.backend}::${pm.model}`),
            )));
      if (engEvictedReseed) {
        this.evictedBaselines.delete(engBaseKey);
        this.deferredCached.delete(engBaseKey);
        this.dailyPendingLedger.delete(engBaseKey);
        if (this.pendingAggregateCredits.delete(engBaseKey)) {
          this.pruneUnreferencedArchivedDebits();
        }
        let sumP: number | null = null;
        let sumC: number | null = null;
        let sumO: number | null = null;
        for (const pm of validPerModel) {
          const curP = sanitizeCounter(pm.promptTokens);
          const curC = sanitizeCounter(pm.cachedTokens);
          const curO = sanitizeCounter(pm.outputTokens);
          if (curP !== null) sumP = (sumP ?? 0) + curP;
          if (curC !== null) sumC = (sumC ?? 0) + curC;
          if (curO !== null) sumO = (sumO ?? 0) + curO;
          const baseKey = `${engBaseKey}::${pm.model}`;
          this.evictedBaselines.delete(baseKey);
          this.modelBaselines.set(baseKey, {
            prompt: curP,
            cached: curC,
            output: curO,
            lastSeenTs: now,
          });
        }
        const reseedC = maxNullable(engC, sumC);
        this.engineBaselines.set(engBaseKey, {
          prompt: maxNullable(engP, sumP),
          cached: reseedC,
          output: maxNullable(engO, sumO),
          ...(reseedC !== null && curCachedMetricSource
            ? { cachedMetricSource: curCachedMetricSource }
            : {}),
          lastSeenTs: now,
        });
        this.markDirty();
        this.prunePresentationRows();
        return false;
      }

      const pendingByTarget = this.pendingAggregateCredits.get(engBaseKey);
      const reportedBaseKeys = new Set<string>();
      const pInputs: ReconcileModelInput[] = [];
      const cInputs: ReconcileModelInput[] = [];
      const oInputs: ReconcileModelInput[] = [];
      const modelKeys: string[] = [];

      for (const pm of validPerModel) {
        const curP = sanitizeCounter(pm.promptTokens);
        const curC = sanitizeCounter(pm.cachedTokens);
        const curO = sanitizeCounter(pm.outputTokens);
        const baseKey = `${engBaseKey}::${pm.model}`;
        const rowKey = `${nodeId}::${engine.backend}::${pm.model}`;
        reportedBaseKeys.add(baseKey);
        modelKeys.push(baseKey);

        let prev = this.modelBaselines.get(baseKey);
        const evictedReseed =
          !prev &&
          (this.evictedBaselines.has(baseKey) ||
            (this.evictedBaselineOverflow && this.rows.has(rowKey)));
        if (evictedReseed) {
          this.evictedBaselines.delete(baseKey);
        } else if (!prev && this.legacyRowBaselines.has(rowKey)) {
          prev = this.legacyRowBaselines.get(rowKey);
          this.legacyRowBaselines.delete(rowKey);
        }

        const hasBaseline = prev !== undefined;
        const ownEntry = pendingByTarget?.get(pm.model);
        pInputs.push({
          cur: curP,
          prev: prev?.prompt ?? null,
          hasBaseline: hasBaseline && prev!.prompt !== null,
          evictedReseed,
          ownPending: this.getPendingCreditDimension(
            ownEntry,
            promptIncludesCached ? "prompt" : "uncached",
          ),
        });
        cInputs.push({
          cur: curC,
          prev: prev?.cached ?? null,
          hasBaseline: hasBaseline && prev!.cached !== null,
          evictedReseed,
          ownPending: this.getPendingCreditDimension(ownEntry, "cached"),
        });
        oInputs.push({
          cur: curO,
          prev: prev?.output ?? null,
          hasBaseline: hasBaseline && prev!.output !== null,
          evictedReseed,
          ownPending: this.getPendingCreditDimension(ownEntry, "output"),
        });
      }

      const omittedP =
        engP === null || engP === 0
          ? this.sumOmittedModelBaselines(engBaseKey, reportedBaseKeys, "prompt")
          : 0;
      const omittedC =
        engC === null || engC === 0
          ? this.sumOmittedModelBaselines(engBaseKey, reportedBaseKeys, "cached")
          : 0;
      const omittedO =
        engO === null || engO === 0
          ? this.sumOmittedModelBaselines(engBaseKey, reportedBaseKeys, "output")
          : 0;

      const totalPendingP = this.sumEnginePendingDimension(
        engBaseKey,
        promptIncludesCached ? "prompt" : "uncached",
      );
      const totalPendingC =
        this.sumEnginePendingDimension(engBaseKey, "cached") +
        (promptIncludesCached ? (this.deferredCached.get(engBaseKey) ?? 0) : 0);
      const totalPendingO = this.sumEnginePendingDimension(
        engBaseKey,
        "output",
      );

      // Layer 1: Total prompt (inclusive) or uncached prompt (non-inclusive)
      const pRes0 = reconcileMetricDimension(
        pInputs,
        engP,
        prevEngBase?.prompt ?? null,
        prevSource,
        omittedP,
        totalPendingP,
      );

      // Layer 3 (initial probe): Output tokens — evaluated alongside Layer 1 so
      // an independent output drop confirms an epoch restart across all layers.
      const oRes0 = reconcileMetricDimension(
        oInputs,
        engO,
        prevEngBase?.output ?? null,
        prevSource,
        omittedO,
        totalPendingO,
      );

      const independentEpochReset = pRes0.reset || oRes0.reset;

      // Layer 2: Cached prompt tokens (completely orthogonal from Layer 1!)
      const prevCachedMetricSource = prevEngBase?.cachedMetricSource ?? null;
      const hasAnyCurC = engC !== null || cInputs.some((inp) => inp.cur !== null);
      const prevHasCachedBaseline =
        (prevEngBase?.cached ?? null) !== null ||
        cInputs.some((inp) => inp.hasBaseline && inp.prev !== null);
      const cachedMetricSourceChanged =
        !independentEpochReset &&
        hasAnyCurC &&
        curCachedMetricSource !== null &&
        ((prevCachedMetricSource !== null &&
          curCachedMetricSource !== prevCachedMetricSource) ||
          (prevCachedMetricSource === null && prevHasCachedBaseline));

      let cRes0: ReconcileMetricResult;
      if (cachedMetricSourceChanged) {
        let sumPmC: number | null = null;
        for (const inp of cInputs) {
          if (inp.cur !== null) sumPmC = (sumPmC ?? 0) + inp.cur;
        }
        cRes0 = {
          modelDeltas: new Array<number>(validPerModel.length).fill(0),
          selfAbsorbedDeltas: new Array<number>(validPerModel.length).fill(0),
          unattributedDelta: 0,
          reclassifiedDelta: 0,
          nextModelBaselines: cInputs.map((inp) => inp.cur),
          nextEngineBaseline: maxNullable(engC, sumPmC),
          reset: false,
          clearPending: false,
        };
      } else {
        cRes0 = reconcileMetricDimension(
          cInputs,
          engC,
          prevEngBase?.cached ?? null,
          prevSource,
          omittedC,
          totalPendingC,
          independentEpochReset,
        );
      }

      const epochReset = pRes0.reset || oRes0.reset || cRes0.reset;

      // On confirmed process/counter epoch restart, retire ALL prior baselines
      // across ALL dimensions (prompt, cached, output, and all per-model baselines),
      // seeding missing fields to null and reported 0 fields to 0.
      const pRes =
        epochReset && !pRes0.reset
          ? reconcileMetricDimension(
              pInputs,
              engP,
              prevEngBase?.prompt ?? null,
              prevSource,
              omittedP,
              totalPendingP,
              true,
            )
          : pRes0;
      const cRes =
        epochReset && !cRes0.reset
          ? reconcileMetricDimension(
              cInputs,
              engC,
              prevEngBase?.cached ?? null,
              prevSource,
              omittedC,
              totalPendingC,
              true,
            )
          : cRes0;
      const oRes =
        epochReset && !oRes0.reset
          ? reconcileMetricDimension(
              oInputs,
              engO,
              prevEngBase?.output ?? null,
              prevSource,
              omittedO,
              totalPendingO,
              true,
            )
          : oRes0;

      // For partial per-model resets (e.g. one model resets while another model
      // keeps running), retire that model's missing/zero baselines across sibling dimensions.
      if (!epochReset) {
        for (let i = 0; i < validPerModel.length; i++) {
          const pModelReset =
            pInputs[i].hasBaseline &&
            computeDelta(pInputs[i].cur, pInputs[i].prev).reset &&
            pRes.nextModelBaselines[i] === pInputs[i].cur;
          const oModelReset =
            oInputs[i].hasBaseline &&
            computeDelta(oInputs[i].cur, oInputs[i].prev).reset &&
            oRes.nextModelBaselines[i] === oInputs[i].cur;
          const cModelReset =
            !cachedMetricSourceChanged &&
            cInputs[i].hasBaseline &&
            computeDelta(cInputs[i].cur, cInputs[i].prev).reset &&
            cRes.nextModelBaselines[i] === cInputs[i].cur;
          if (pModelReset || oModelReset || cModelReset) {
            if (pInputs[i].cur === null || pInputs[i].cur === 0) {
              pRes.nextModelBaselines[i] = pInputs[i].cur;
            }
            if (cInputs[i].cur === null || cInputs[i].cur === 0) {
              cRes.nextModelBaselines[i] = cInputs[i].cur;
            }
            if (oInputs[i].cur === null || oInputs[i].cur === 0) {
              oRes.nextModelBaselines[i] = oInputs[i].cur;
            }
          }
        }
      }

      // On confirmed engine-wide restart, settle any deferredCached onto owned rows,
      // then retire ALL prior-epoch per-model baselines and pending aggregate credits
      // before persisting new epoch baselines.
      if (epochReset) {
        if (promptIncludesCached) {
          this.settleDeferredCachedBeforeReset(engBaseKey, now);
        }
        this.clearEngineModelBaselines(engBaseKey);
        this.dailyPendingLedger.delete(engBaseKey);
        if (this.pendingAggregateCredits.delete(engBaseKey)) {
          this.markDirty();
          this.pruneUnreferencedArchivedDebits();
        }
      } else {
        if (pRes.clearPending) {
          this.resetPendingCreditsDimension(
            engBaseKey,
            promptIncludesCached ? "prompt" : "uncached",
            promptIncludesCached,
          );
        }
        if (cRes.clearPending) {
          if (promptIncludesCached) {
            this.settleDeferredCachedBeforeReset(engBaseKey, now);
          }
          this.resetPendingCreditsDimension(
            engBaseKey,
            "cached",
            promptIncludesCached,
          );
        }
        if (oRes.clearPending) {
          this.resetPendingCreditsDimension(
            engBaseKey,
            "output",
            promptIncludesCached,
          );
        }
      }

      const nextCachedMetricSource = epochReset
        ? hasAnyCurC
          ? (curCachedMetricSource ?? undefined)
          : undefined
        : hasAnyCurC && curCachedMetricSource !== null
          ? curCachedMetricSource
          : (prevEngBase?.cachedMetricSource ?? undefined);

      if (
        epochReset ||
        pRes.nextEngineBaseline !== null ||
        cRes.nextEngineBaseline !== null ||
        oRes.nextEngineBaseline !== null
      ) {
        this.evictedBaselines.delete(engBaseKey);
        this.setEngineBaseline(engBaseKey, {
          prompt: pRes.nextEngineBaseline,
          cached: cRes.nextEngineBaseline,
          output: oRes.nextEngineBaseline,
          ...(nextCachedMetricSource
            ? { cachedMetricSource: nextCachedMetricSource }
            : {}),
          lastSeenTs: now,
        });
      }

      for (let i = 0; i < validPerModel.length; i++) {
        this.setModelBaseline(modelKeys[i], {
          prompt: pRes.nextModelBaselines[i],
          cached: cRes.nextModelBaselines[i],
          output: oRes.nextModelBaselines[i],
          lastSeenTs: now,
        });
      }

      if (!promptIncludesCached) {
        // Non-inclusive engines (e.g. Hyperflare): uncached, cached, output are strictly independent.
        for (let i = 0; i < validPerModel.length; i++) {
          const pm = validPerModel[i];
          if (
            pRes.selfAbsorbedDeltas[i] > 0 ||
            cRes.selfAbsorbedDeltas[i] > 0 ||
            oRes.selfAbsorbedDeltas[i] > 0
          ) {
            this.consumeSelfAbsorbedPending(
              engBaseKey,
              nodeId,
              engine.backend,
              pm.model,
              pRes.selfAbsorbedDeltas[i],
              cRes.selfAbsorbedDeltas[i],
              oRes.selfAbsorbedDeltas[i],
              now,
            );
          }

          const uDelta = pRes.modelDeltas[i];
          const cDelta = cRes.modelDeltas[i];
          const pDelta = uDelta + cDelta;
          const oDelta = oRes.modelDeltas[i];
          if (pDelta === 0 && uDelta === 0 && cDelta === 0 && oDelta === 0 && !pm.active) {
            continue;
          }
          this.applyRowDelta(
            engBaseKey,
            nodeId,
            nodeName,
            engine.backend,
            pm.model,
            pDelta,
            uDelta,
            cDelta,
            oDelta,
            "per-model",
            pm.active ? engine.decodeTps : null,
            pm.active ? engine.prefillTps : null,
            now,
            true,
          );
        }

        if (
          pRes.reclassifiedDelta > 0 ||
          cRes.reclassifiedDelta > 0 ||
          oRes.reclassifiedDelta > 0
        ) {
          this.consumePendingReclassification(
            engBaseKey,
            nodeId,
            engine.backend,
            pRes.reclassifiedDelta,
            cRes.reclassifiedDelta,
            oRes.reclassifiedDelta,
            now,
          );
          const uShares = distributeIntegerDelta(
            pRes.reclassifiedDelta,
            pRes.modelDeltas,
          );
          const cShares = distributeIntegerDelta(
            cRes.reclassifiedDelta,
            cRes.modelDeltas,
          );
          const oShares = distributeIntegerDelta(
            oRes.reclassifiedDelta,
            oRes.modelDeltas,
          );
          for (let i = 0; i < validPerModel.length; i++) {
            const rU = uShares[i];
            const rC = cShares[i];
            const rO = oShares[i];
            const rP = rU + rC;
            if (rP > 0 || rU > 0 || rC > 0 || rO > 0) {
              const pm = validPerModel[i];
              this.pendingDailyTargetReclass.push({
                targetRowKey: `${nodeId}::${engine.backend}::${pm.model}`,
                targetModel: pm.model,
                targetBackend: engine.backend,
                reclassP: rP,
                reclassU: rU,
                reclassC: rC,
                reclassO: rO,
              });
            }
          }
        }

        const unattrU = pRes.unattributedDelta;
        const unattrC = cRes.unattributedDelta;
        const unattrP = unattrU + unattrC;
        const unattrO = oRes.unattributedDelta;
        if (unattrP > 0 || unattrU > 0 || unattrC > 0 || unattrO > 0) {
          this.applyRowDelta(
            engBaseKey,
            nodeId,
            nodeName,
            engine.backend,
            UNATTRIBUTED_MODEL_NAME,
            unattrP,
            unattrU,
            unattrC,
            unattrO,
            "unattributed",
            null,
            null,
            now,
            true,
          );
          this.addPendingCredit(
            engBaseKey,
            UNATTRIBUTED_MODEL_NAME,
            unattrP,
            unattrU,
            unattrC,
            unattrO,
            now,
            engine.backend,
          );
        }

        return true;
      }

      // Inclusive prompt engines (`promptIncludesCached === true`):
      // Execute orthogonal 2-layer row updates in strict headroom-preserving order:
      // 1) Prompt & output additions (creates headroom on destination rows)
      // 2) Self-absorption of own pending prompt/cached/output credits
      // 3) Cached reclassifications (drains deferredCached first, then source rows BEFORE prompt debits)
      // 4) Prompt & output reclassifications (spills any remaining cached > prompt into deferredCached)
      // 5) Cached additions onto models and unattributed (overflows excess unattr cached into deferredCached)
      for (let i = 0; i < validPerModel.length; i++) {
        const pm = validPerModel[i];
        const pDelta = pRes.modelDeltas[i];
        const oDelta = oRes.modelDeltas[i];
        if (pDelta > 0 || oDelta > 0 || pm.active) {
          this.applyInclusivePromptAndOutputDelta(
            engBaseKey,
            nodeId,
            nodeName,
            engine.backend,
            pm.model,
            pDelta,
            oDelta,
            "per-model",
            pm.active ? engine.decodeTps : null,
            pm.active ? engine.prefillTps : null,
            now,
            true,
          );
        }
      }

      if (pRes.unattributedDelta > 0 || oRes.unattributedDelta > 0) {
        this.applyInclusivePromptAndOutputDelta(
          engBaseKey,
          nodeId,
          nodeName,
          engine.backend,
          UNATTRIBUTED_MODEL_NAME,
          pRes.unattributedDelta,
          oRes.unattributedDelta,
          "unattributed",
          null,
          null,
          now,
          true,
        );
        this.addInclusivePendingCredit(
          engBaseKey,
          UNATTRIBUTED_MODEL_NAME,
          engine.backend,
          pRes.unattributedDelta,
          0,
          oRes.unattributedDelta,
          now,
        );
      }

      for (let i = 0; i < validPerModel.length; i++) {
        const pm = validPerModel[i];
        if (
          pRes.selfAbsorbedDeltas[i] > 0 ||
          cRes.selfAbsorbedDeltas[i] > 0 ||
          oRes.selfAbsorbedDeltas[i] > 0
        ) {
          this.consumeInclusiveSelfAbsorbedPending(
            engBaseKey,
            nodeId,
            engine.backend,
            pm.model,
            pRes.selfAbsorbedDeltas[i],
            cRes.selfAbsorbedDeltas[i],
            oRes.selfAbsorbedDeltas[i],
            now,
          );
        }
      }

      if (cRes.reclassifiedDelta > 0) {
        this.consumeInclusiveCachedReclassification(
          engBaseKey,
          nodeId,
          engine.backend,
          cRes.reclassifiedDelta,
          now,
        );
      }

      if (pRes.reclassifiedDelta > 0 || oRes.reclassifiedDelta > 0) {
        this.consumeInclusivePromptOutputReclassification(
          engBaseKey,
          nodeId,
          engine.backend,
          pRes.reclassifiedDelta,
          oRes.reclassifiedDelta,
          now,
        );
      }

      const appliedModelC = new Array<number>(validPerModel.length).fill(0);
      for (let i = 0; i < validPerModel.length; i++) {
        const pm = validPerModel[i];
        const cDelta = cRes.modelDeltas[i];
        if (cDelta > 0) {
          const appliedC = this.applyInclusiveCachedCredit(
            engBaseKey,
            nodeId,
            engine.backend,
            pm.model,
            cDelta,
            now,
          );
          appliedModelC[i] = appliedC;
          const overflowC = cDelta - appliedC;
          if (overflowC > 0) {
            this.addDeferredCached(engBaseKey, overflowC);
          }
          for (const rk of this.candidateInclusiveRowKeys(
            engBaseKey,
            nodeId,
            engine.backend,
            pm.model,
          )) {
            const row = this.rows.get(rk);
            if (row && row.attribution !== "per-model") {
              row.attribution = "per-model";
              row.lastUpdatedTs = now;
              this.markDirty();
            }
          }
        }
      }

      if (this.pendingDailySourceDebits.length > 0) {
        const pShares = distributeIntegerDelta(
          pRes.reclassifiedDelta,
          pRes.modelDeltas,
        );
        const oShares = distributeIntegerDelta(
          oRes.reclassifiedDelta,
          oRes.modelDeltas,
        );
        const totalSourceDebitedC = this.pendingDailySourceDebits.reduce(
          (sum, d) => sum + Math.max(0, -d.dC),
          0,
        );
        const totalAppliedC = appliedModelC.reduce((a, b) => a + b, 0);
        const cShares = distributeIntegerDelta(
          Math.min(totalSourceDebitedC, totalAppliedC),
          appliedModelC,
        );
        for (let i = 0; i < validPerModel.length; i++) {
          const rP = pShares[i];
          const rC = cShares[i];
          const rO = oShares[i];
          const rU = rP - rC;
          if (rP > 0 || rC > 0 || rO > 0) {
            const pm = validPerModel[i];
            this.pendingDailyTargetReclass.push({
              targetRowKey: `${nodeId}::${engine.backend}::${pm.model}`,
              targetModel: pm.model,
              targetBackend: engine.backend,
              reclassP: rP,
              reclassU: rU,
              reclassC: rC,
              reclassO: rO,
            });
          }
        }
      }

      if (cRes.unattributedDelta > 0) {
        const appliedUnattrC = this.applyInclusiveCachedCredit(
          engBaseKey,
          nodeId,
          engine.backend,
          UNATTRIBUTED_MODEL_NAME,
          cRes.unattributedDelta,
          now,
        );
        if (appliedUnattrC > 0) {
          this.addInclusivePendingCredit(
            engBaseKey,
            UNATTRIBUTED_MODEL_NAME,
            engine.backend,
            0,
            appliedUnattrC,
            0,
            now,
          );
        }
        const overflowUnattrC = cRes.unattributedDelta - appliedUnattrC;
        if (overflowUnattrC > 0) {
          this.addDeferredCached(engBaseKey, overflowUnattrC);
        }
      }

      return true;
    }

    // Case 2: Engine-wide cumulative counters ONLY (including transitions from per-model
    // when per-model counters disappear — reconciled cleanly via the synchronized engineBaseline).
    const curP = sanitizeCounter(engine.promptTokensTotal);
    const curC = sanitizeCounter(engine.cachedTokensTotal);
    const curO = sanitizeCounter(engine.outputTokensTotal);
    const perfHistoryEvents =
      Array.isArray(engine.perfHistoryEvents) &&
      engine.perfHistoryEvents.length > 0
        ? engine.perfHistoryEvents
        : null;

    const curCounterSource = readTokenCounterSource(engine);
    const curEpochId = readTokenCounterEpochId(engine);
    const curDimSources = readTokenCounterSources(engine);

    if (curP === null && curC === null && curO === null && !perfHistoryEvents) {
      // Handle `/slots` accumulator epoch resets even on the initial zero/null seed
      // poll (e.g. after server restart with a fresh EngineProbe or TTL eviction):
      // rebaseline ONLY `sourceBaselines.slots` while strictly preserving
      // `sourceBaselines.prometheus` and its `bridgeOverlap` credits.
      if (curCounterSource === "slots" && curEpochId !== null) {
        const prevBase = this.engineBaselines.get(engBaseKey);
        const prevSlots = prevBase?.sourceBaselines?.["slots"];
        if (
          prevBase &&
          prevSlots &&
          (prevSlots.epochId ?? null) !== curEpochId
        ) {
          const nextSources: Record<string, SourceCounterState> =
            Object.fromEntries(
              Object.entries(prevBase.sourceBaselines!).map(([k, v]) => [
                k,
                { ...v },
              ]),
            );
          nextSources["slots"] = {
            prompt: null,
            cached: null,
            output: null,
            epochId: curEpochId,
          };
          this.setEngineBaseline(engBaseKey, {
            ...cloneCounterBaseline(prevBase),
            counterSource: "slots",
            sourceBaselines: nextSources,
            lastSeenTs: now,
          });
        }
      }
      return false;
    }

    // Honest attribution for multi-model engines using engine-wide counters.
    const liveActive = (
      engine.currentlyActiveModels && engine.currentlyActiveModels.length > 0
        ? engine.currentlyActiveModels
        : (engine.activeModels ?? [])
    ).filter((m) => m && !SYNTHETIC_MULTI_MODEL_RE.test(m));

    let attributedModel: string | null = null;
    let attribution: TokenTotalRow["attribution"] = "engine-wide";

    if (liveActive.length > 1) {
      attributedModel = UNATTRIBUTED_MODEL_NAME;
      attribution = "unattributed";
    } else if (liveActive.length === 1) {
      attributedModel = liveActive[0];
      attribution = "engine-wide";
    } else if (engine.model && !SYNTHETIC_MULTI_MODEL_RE.test(engine.model)) {
      attributedModel = engine.model;
      attribution = "engine-wide";
    }

    if (!attributedModel) {
      return false;
    }

    if (prevSource !== "engine-wide") {
      this.engineSources.set(engBaseKey, "engine-wide");
      this.markDirty();
    }

    const rowKey = `${nodeId}::${engine.backend}::${attributedModel}`;
    let prev = this.engineBaselines.get(engBaseKey);

    // Verified one-time baseline handoff when an existing running Tundra server
    // previously misclassified as `vllm` on the exact same (nodeId, engineId) is
    // upgraded to `backend: "tundra"`. Requires:
    //  1. Compatible metric source/epoch (rejects genuine vLLM's
    //     `prompt_tokens_cached_total`, non-Prometheus counterSource, or perfHistory)
    //  2. Strict latest-model ownership on `vllmBaseKey` (never inherits a stale
    //     or ambiguous historical model when another model ran more recently on
    //     the same port)
    //  3. Overlapping monotonic non-decreasing counters (P1).
    if (!prev && engine.backend === "tundra") {
      const rawId = engine.id || `${nodeId}:${engine.port ?? engine.backend}`;
      const vllmBaseKey = `${nodeId}::${rawId}::${VLLM_FAMILY_KEY}`;
      const vllmPrev = this.engineBaselines.get(vllmBaseKey);
      if (vllmPrev) {
        const prevCachedSrc = vllmPrev.cachedMetricSource ?? null;
        const compatibleSource =
          (prevCachedSrc === null ||
            prevCachedSrc === "prefix_cache_hits_total") &&
          (vllmPrev.counterSource === undefined ||
            vllmPrev.counterSource === null ||
            vllmPrev.counterSource === "prometheus") &&
          !vllmPrev.perfHistory;

        const candidateModels = new Set<string>([attributedModel]);
        if (
          engine.servedModel &&
          (attributedModel === engine.model ||
            attributedModel === engine.servedModel)
        ) {
          candidateModels.add(engine.servedModel);
        }

        const ownedRows = Array.from(this.rows.entries()).filter(
          ([rk]) =>
            rk.startsWith(`${nodeId}::`) &&
            this.isRowOwnedBy(rk, vllmBaseKey),
        );
        const matchingVllmRows = ownedRows.filter(
          ([rk, row]) =>
            rk.startsWith(`${nodeId}::vllm::`) &&
            candidateModels.has(row.model),
        );

        let ownsLatestModel = false;
        if (matchingVllmRows.length > 0) {
          if (vllmPrev.lastModel) {
            ownsLatestModel =
              candidateModels.has(vllmPrev.lastModel) &&
              matchingVllmRows.some(([, r]) => r.model === vllmPrev.lastModel);
          } else if (ownedRows.length === 1) {
            ownsLatestModel = true;
          } else {
            // Pre-PR persisted tokens.json without `lastModel` on a multi-model
            // port: prefer endpoint-scoped current-epoch `pendingAggregateCredits`
            // (cleared on epochReset) before falling back to aggregate row timestamps.
            const pendingByTarget = this.pendingAggregateCredits.get(vllmBaseKey);
            const currentEpochPending = pendingByTarget
              ? Array.from(pendingByTarget.entries()).filter(
                  ([, cred]) =>
                    cred.prompt > 0 || cred.cached > 0 || cred.output > 0,
                )
              : [];

            if (currentEpochPending.length > 0) {
              const concretePending = currentEpochPending.filter(
                ([model]) => model !== UNATTRIBUTED_MODEL_NAME,
              );
              if (concretePending.length === 1) {
                const [pendingModel, pendingCred] = concretePending[0];
                ownsLatestModel =
                  (!pendingCred.backend || pendingCred.backend === "vllm") &&
                  candidateModels.has(pendingModel) &&
                  matchingVllmRows.some(([, r]) => r.model === pendingModel);
              } else if (concretePending.length > 1) {
                const matchingPending = concretePending.filter(
                  ([model, cred]) =>
                    (!cred.backend || cred.backend === "vllm") &&
                    candidateModels.has(model) &&
                    matchingVllmRows.some(([, r]) => r.model === model),
                );
                const otherPending = concretePending.filter(
                  ([model, cred]) =>
                    !(
                      (!cred.backend || cred.backend === "vllm") &&
                      candidateModels.has(model)
                    ),
                );
                if (matchingPending.length > 0) {
                  const maxMatchPendingTs = Math.max(
                    ...matchingPending.map(([, c]) => c.lastSeenTs),
                  );
                  ownsLatestModel = otherPending.every(
                    ([, c]) => maxMatchPendingTs > c.lastSeenTs,
                  );
                }
              }
            } else {
              // No current-epoch pending credits: fall back to exclusively-owned
              // row timestamps (never infer latest ownership from a shared row).
              const exclusiveMatchingRows = matchingVllmRows.filter(
                ([rk, row]) =>
                  (this.rowOwners.get(rk)?.size ?? 0) === 1 &&
                  row.lastUpdatedTs <= vllmPrev.lastSeenTs,
              );
              if (exclusiveMatchingRows.length > 0) {
                const maxMatchingTs = Math.max(
                  ...exclusiveMatchingRows.map(([, r]) => r.lastUpdatedTs),
                );
                const otherOwnedRows = ownedRows.filter(
                  ([rk, row]) =>
                    !(
                      rk.startsWith(`${nodeId}::vllm::`) &&
                      candidateModels.has(row.model)
                    ),
                );
                ownsLatestModel = otherOwnedRows.every(([rk, r]) => {
                  const isSharedOther = (this.rowOwners.get(rk)?.size ?? 0) > 1;
                  if (isSharedOther) {
                    return (
                      maxMatchingTs > r.lastUpdatedTs ||
                      maxMatchingTs === vllmPrev.lastSeenTs
                    );
                  }
                  return maxMatchingTs > r.lastUpdatedTs;
                });
              }
            }
          }
        }

        const checks: Array<[number | null, number | null]> = [
          [curP, vllmPrev.prompt],
          [curC, vllmPrev.cached],
          [curO, vllmPrev.output],
        ];
        const hasOverlap = checks.some(
          ([cur, prior]) => cur !== null && prior !== null,
        );
        const isMonotonic = checks.every(
          ([cur, prior]) => cur === null || prior === null || cur >= prior,
        );
        if (compatibleSource && ownsLatestModel && hasOverlap && isMonotonic) {
          const inherited = cloneCounterBaseline(vllmPrev);
          if (
            inherited.cached === null &&
            curC !== null &&
            inherited.prompt !== null &&
            curP !== null &&
            curP === inherited.prompt
          ) {
            inherited.cached = curC;
          }
          prev = inherited;
          this.engineBaselines.delete(vllmBaseKey);
          this.markDirty();
        }
      }
    }

    // Guard against full-counter recount spikes after 5k baseline eviction
    if (
      !prev &&
      (this.evictedBaselines.has(engBaseKey) ||
        (this.evictedBaselineOverflow && this.rows.has(rowKey)))
    ) {
      this.evictedBaselines.delete(engBaseKey);
      this.deferredCached.delete(engBaseKey);
      this.dailyPendingLedger.delete(engBaseKey);
      if (this.pendingAggregateCredits.delete(engBaseKey)) {
        this.pruneUnreferencedArchivedDebits();
      }
      let seedPerfHistory: PerfHistoryBaseline | undefined;
      if (perfHistoryEvents) {
        const seedDedup = dedupePerfHistoryEvents(perfHistoryEvents, -1, {});
        seedPerfHistory = {
          lastUnixMs: seedDedup.nextWatermark,
          tieCountsAtWatermark: seedDedup.nextTieCounts,
          cumulativePrompt: 0,
          cumulativeCached: 0,
          cumulativeOutput: 0,
          hasCached: seedDedup.sawCached,
        };
      }
      const seedSourceBaselines =
        curCounterSource === "prometheus" || curCounterSource === "slots"
          ? {
              [curCounterSource]: {
                prompt: curP,
                cached: curC,
                output: curO,
                ...(curCounterSource === "slots" && curEpochId
                  ? { epochId: curEpochId }
                  : {}),
              },
            }
          : undefined;
      this.engineBaselines.set(engBaseKey, {
        prompt: seedPerfHistory ? 0 : curP,
        cached: seedPerfHistory ? (seedPerfHistory.hasCached ? 0 : null) : curC,
        output: seedPerfHistory ? 0 : curO,
        ...(curC !== null && curCachedMetricSource
          ? { cachedMetricSource: curCachedMetricSource }
          : {}),
        ...(curCounterSource ? { counterSource: curCounterSource } : {}),
        ...(curDimSources ? { counterSources: { ...curDimSources } } : {}),
        ...(seedSourceBaselines ? { sourceBaselines: seedSourceBaselines } : {}),
        ...(seedPerfHistory ? { perfHistory: seedPerfHistory } : {}),
        lastSeenTs: now,
      });
      this.markDirty();
      return false;
    }

    if (!prev) {
      const legacy = this.legacyRowBaselines.get(rowKey);
      if (legacy) {
        prev = legacy;
        this.legacyRowBaselines.delete(rowKey);
      } else if (this.legacyMigratingRowKeys.has(rowKey)) {
        this.legacyMigratingRowKeys.delete(rowKey);
        const existingRow = this.rows.get(rowKey);
        if (existingRow) {
          const pDelta =
            curP !== null
              ? Math.max(0, Math.round(curP) - existingRow.promptTokens)
              : 0;
          const cDelta =
            curC !== null
              ? Math.max(0, Math.round(curC) - existingRow.cachedTokens)
              : 0;
          const oDelta =
            curO !== null
              ? Math.max(0, Math.round(curO) - existingRow.outputTokens)
              : 0;
          this.engineBaselines.set(engBaseKey, {
            prompt: curP,
            cached: curC,
            output: curO,
            ...(curC !== null && curCachedMetricSource
              ? { cachedMetricSource: curCachedMetricSource }
              : {}),
            lastSeenTs: now,
          });
          if (promptIncludesCached) {
            this.applyInclusivePromptAndOutputDelta(
              engBaseKey,
              nodeId,
              nodeName,
              engine.backend,
              attributedModel,
              pDelta,
              oDelta,
              attribution,
              engine.decodeTps,
              engine.prefillTps,
              now,
              true,
            );
            const appliedC = this.applyInclusiveCachedCredit(
              engBaseKey,
              nodeId,
              engine.backend,
              attributedModel,
              cDelta,
              now,
            );
            const overflowC = cDelta - appliedC;
            if (overflowC > 0) {
              this.addDeferredCached(engBaseKey, overflowC);
            }
            this.addInclusivePendingCredit(
              engBaseKey,
              attributedModel,
              engine.backend,
              pDelta,
              appliedC,
              oDelta,
              now,
            );
          } else {
            const canon = canonicalizeDeltas(pDelta, cDelta, false);
            this.applyRowDelta(
              engBaseKey,
              nodeId,
              nodeName,
              engine.backend,
              attributedModel,
              canon.promptDelta,
              canon.uncachedPromptDelta,
              canon.cachedDelta,
              oDelta,
              attribution,
              engine.decodeTps,
              engine.prefillTps,
              now,
              true,
            );
            this.addPendingCredit(
              engBaseKey,
              attributedModel,
              canon.promptDelta,
              canon.uncachedPromptDelta,
              canon.cachedDelta,
              oDelta,
              now,
              engine.backend,
            );
          }
          return true;
        }
      }
    }

    let p: { delta: number; nextBaseline: number | null; reset: boolean };
    let c: { delta: number; nextBaseline: number | null; reset: boolean };
    let o: { delta: number; nextBaseline: number | null; reset: boolean };
    let epochReset = false;
    let nextCachedMetricSource: string | undefined;
    let nextCounterSource: string | undefined =
      curCounterSource ?? prev?.counterSource ?? undefined;
    let nextCounterSources: EngineTokenCounterSources | undefined =
      prev?.counterSources ? { ...prev.counterSources } : undefined;
    let nextSourceBaselines: Record<string, SourceCounterState> | undefined =
      prev?.sourceBaselines
        ? Object.fromEntries(
            Object.entries(prev.sourceBaselines).map(([k, v]) => [k, { ...v }]),
          )
        : undefined;
    let nextPerfHistory: PerfHistoryBaseline | undefined = prev?.perfHistory
      ? {
          ...prev.perfHistory,
          tieCountsAtWatermark: { ...prev.perfHistory.tieCountsAtWatermark },
        }
      : undefined;

    if (perfHistoryEvents) {
      // P1-1: Authoritative persisted deduplication for `luce_server` `perf_history`
      // events using watermark + same-timestamp tie-key multiset counts.
      const prevPerf = prev?.perfHistory;
      const legacyPositiveBaselineWithoutWatermark = Boolean(
        prev &&
          !prevPerf &&
          ((prev.prompt !== null && prev.prompt > 0) ||
            (prev.cached !== null && prev.cached > 0) ||
            (prev.output !== null && prev.output > 0)),
      );
      if (legacyPositiveBaselineWithoutWatermark && prev) {
        // One-time upgrade seeding for legacy pre-fix v6 LuceBox baselines that
        // already persisted positive prompt/output/cached totals without a
        // `perfHistory` watermark: seed the watermark & tie-counts from the
        // current ring snapshot with zero delta so already-counted ring entries
        // are not replayed, while subsequent new events ingest normally.
        const seedDedup = dedupePerfHistoryEvents(perfHistoryEvents, -1, {});
        const priorP =
          prev.prompt !== null ? Math.max(0, Math.round(prev.prompt)) : 0;
        const priorC =
          prev.cached !== null ? Math.max(0, Math.round(prev.cached)) : 0;
        const priorO =
          prev.output !== null ? Math.max(0, Math.round(prev.output)) : 0;
        const hasCached = Boolean(prev.cached !== null || seedDedup.sawCached);
        if (seedDedup.nextWatermark >= 0) {
          nextPerfHistory = {
            lastUnixMs: seedDedup.nextWatermark,
            tieCountsAtWatermark: seedDedup.nextTieCounts,
            cumulativePrompt: priorP,
            cumulativeCached: priorC,
            cumulativeOutput: priorO,
            hasCached,
          };
        }
        p = { delta: 0, nextBaseline: priorP, reset: false };
        c = { delta: 0, nextBaseline: hasCached ? priorC : null, reset: false };
        o = { delta: 0, nextBaseline: priorO, reset: false };
        nextCachedMetricSource = prev.cachedMetricSource ?? undefined;
      } else {
        const prevWatermark = prevPerf?.lastUnixMs ?? -1;
        const prevTieCounts = prevPerf?.tieCountsAtWatermark ?? {};
        const dedup = dedupePerfHistoryEvents(
          perfHistoryEvents,
          prevWatermark,
          prevTieCounts,
        );
        const baseCumP = prevPerf?.cumulativePrompt ?? 0;
        const baseCumC = prevPerf?.cumulativeCached ?? 0;
        const baseCumO = prevPerf?.cumulativeOutput ?? 0;
        const hasCached = Boolean(prevPerf?.hasCached || dedup.sawCached);
        nextPerfHistory = {
          lastUnixMs: dedup.nextWatermark,
          tieCountsAtWatermark: dedup.nextTieCounts,
          cumulativePrompt: baseCumP + dedup.addedPrompt,
          cumulativeCached: baseCumC + dedup.addedCached,
          cumulativeOutput: baseCumO + dedup.addedOutput,
          hasCached,
        };
        p = {
          delta: dedup.addedPrompt,
          nextBaseline: nextPerfHistory.cumulativePrompt,
          reset: false,
        };
        c = {
          delta: dedup.addedCached,
          nextBaseline: hasCached ? nextPerfHistory.cumulativeCached : null,
          reset: false,
        };
        o = {
          delta: dedup.addedOutput,
          nextBaseline: nextPerfHistory.cumulativeOutput,
          reset: false,
        };
        nextCachedMetricSource = prev?.cachedMetricSource ?? undefined;
      }
    } else if (prev?.perfHistory && engine.backend === "lucebox") {
      // Transient poll where `luce_server` omitted `perf_history`: preserve persisted
      // watermark & cumulative totals without letting volatile probe totals trigger resets.
      p = { delta: 0, nextBaseline: prev.perfHistory.cumulativePrompt, reset: false };
      c = {
        delta: 0,
        nextBaseline: prev.perfHistory.hasCached
          ? prev.perfHistory.cumulativeCached
          : null,
        reset: false,
      };
      o = { delta: 0, nextBaseline: prev.perfHistory.cumulativeOutput, reset: false };
      nextCachedMetricSource = prev.cachedMetricSource ?? undefined;
    } else if (
      curCounterSource === "prometheus" ||
      curCounterSource === "slots"
    ) {
      // P1-2: Explicit per-source baseline tracking & bridge overlap reconciliation
      // for `llama.cpp` Prometheus `/metrics` <-> `/slots` fallback alternation.
      const sources: Record<string, SourceCounterState> = nextSourceBaselines ?? {};
      if (prev && Object.keys(sources).length === 0) {
        const legacySrc = prev.counterSource ?? "prometheus";
        sources[legacySrc] = {
          prompt: prev.prompt,
          cached: prev.cached,
          output: prev.output,
        };
      }

      if (curCounterSource === "slots") {
        // When transitioning from Prometheus -> /slots, OR when EngineProbe starts
        // a fresh `/slots` accumulator epoch (e.g. after restart or TTL eviction),
        // rebaseline ONLY `sourceBaselines.slots` to 0 before differencing while
        // strictly preserving `sourceBaselines.prometheus` and its bridgeOverlap credits.
        const rawPrevSlots =
          prev?.counterSource === "slots" ? sources["slots"] : undefined;
        const slotsEpochChanged =
          curEpochId !== null &&
          rawPrevSlots !== undefined &&
          (rawPrevSlots.epochId ?? null) !== curEpochId;
        const prevSlots = slotsEpochChanged ? undefined : rawPrevSlots;
        const pRaw = computeDelta(curP, prevSlots?.prompt ?? null);
        const cRaw = computeDelta(curC, prevSlots?.cached ?? null);
        const oRaw = computeDelta(curO, prevSlots?.output ?? null);
        const slotsReset = pRaw.reset || cRaw.reset || oRaw.reset;
        p = slotsReset ? computeResetDelta(curP) : pRaw;
        c = slotsReset ? computeResetDelta(curC) : cRaw;
        o = slotsReset ? computeResetDelta(curO) : oRaw;

        sources["slots"] = {
          prompt: p.nextBaseline,
          cached: c.nextBaseline,
          output: o.nextBaseline,
          ...(curEpochId ? { epochId: curEpochId } : {}),
        };
        // Always accumulate and persist bridge overlap credits for `/slots` deltas even
        // when no Prometheus baseline exists yet, so the first inclusive Prometheus scrape
        // consumes those bridge credits once instead of double-counting cold `/slots` deltas.
        const prevProm = sources["prometheus"];
        const nextOverlapP = (prevProm?.bridgeOverlapPrompt ?? 0) + p.delta;
        const nextOverlapC = (prevProm?.bridgeOverlapCached ?? 0) + c.delta;
        const nextOverlapO = (prevProm?.bridgeOverlapOutput ?? 0) + o.delta;
        if (
          prevProm ||
          nextOverlapP > 0 ||
          nextOverlapC > 0 ||
          nextOverlapO > 0
        ) {
          sources["prometheus"] = {
            prompt: prevProm?.prompt ?? null,
            cached: prevProm?.cached ?? null,
            output: prevProm?.output ?? null,
            ...(nextOverlapP > 0 ? { bridgeOverlapPrompt: nextOverlapP } : {}),
            ...(nextOverlapC > 0 ? { bridgeOverlapCached: nextOverlapC } : {}),
            ...(nextOverlapO > 0 ? { bridgeOverlapOutput: nextOverlapO } : {}),
          };
        }
        nextSourceBaselines = sources;
        nextCounterSource = "slots";
        nextCachedMetricSource = prev?.cachedMetricSource ?? undefined;
      } else {
        // Authoritative Prometheus source: compare strictly against the saved
        // Prometheus baseline and subtract any overlap already counted during /slots.
        const prevProm = sources["prometheus"];
        const pRaw = computeDelta(curP, prevProm?.prompt ?? null);
        const oRaw = computeDelta(curO, prevProm?.output ?? null);
        const independentEpochReset = pRaw.reset || oRaw.reset;
        const prevCachedMetricSource = prev?.cachedMetricSource ?? null;
        const prevHasCachedBaseline =
          prevProm !== undefined && prevProm.cached !== null;
        const cachedMetricSourceChanged =
          !independentEpochReset &&
          curC !== null &&
          curCachedMetricSource !== null &&
          ((prevCachedMetricSource !== null &&
            curCachedMetricSource !== prevCachedMetricSource) ||
            (prevCachedMetricSource === null && prevHasCachedBaseline));
        const cRaw = cachedMetricSourceChanged
          ? { delta: 0, nextBaseline: curC, reset: false }
          : computeDelta(curC, prevProm?.cached ?? null);

        epochReset = pRaw.reset || oRaw.reset || cRaw.reset;
        if (epochReset) {
          p = computeResetDelta(curP);
          c = computeResetDelta(curC);
          o = computeResetDelta(curO);
          delete sources["slots"];
          sources["prometheus"] = {
            prompt: p.nextBaseline,
            cached: c.nextBaseline,
            output: o.nextBaseline,
          };
        } else {
          const overlapP = prevProm?.bridgeOverlapPrompt ?? 0;
          const overlapC = prevProm?.bridgeOverlapCached ?? 0;
          const overlapO = prevProm?.bridgeOverlapOutput ?? 0;
          const netP = Math.max(0, pRaw.delta - overlapP);
          const remOverlapP = Math.max(0, overlapP - pRaw.delta);
          const netC = Math.max(0, cRaw.delta - overlapC);
          const remOverlapC = Math.max(0, overlapC - cRaw.delta);
          const netO = Math.max(0, oRaw.delta - overlapO);
          const remOverlapO = Math.max(0, overlapO - oRaw.delta);

          p = { delta: netP, nextBaseline: pRaw.nextBaseline, reset: false };
          c = { delta: netC, nextBaseline: cRaw.nextBaseline, reset: false };
          o = { delta: netO, nextBaseline: oRaw.nextBaseline, reset: false };
          delete sources["slots"];
          sources["prometheus"] = {
            prompt: p.nextBaseline,
            cached: c.nextBaseline,
            output: o.nextBaseline,
            ...(remOverlapP > 0 ? { bridgeOverlapPrompt: remOverlapP } : {}),
            ...(remOverlapC > 0 ? { bridgeOverlapCached: remOverlapC } : {}),
            ...(remOverlapO > 0 ? { bridgeOverlapOutput: remOverlapO } : {}),
          };
        }
        nextSourceBaselines = sources;
        nextCounterSource = "prometheus";
        nextCachedMetricSource = epochReset
          ? curC !== null
            ? (curCachedMetricSource ?? undefined)
            : undefined
          : curC !== null && curCachedMetricSource !== null
            ? curCachedMetricSource
            : (prev?.cachedMetricSource ?? undefined);
      }
    } else {
      // Standard engine-wide counter path with P1-3 per-dimension source protection
      // (e.g. TensorFold "generation" vs "scheduler" so scheduler never overrides or
      // triggers an epoch reset against completed generation counters).
      const prevDimSources = prev?.counterSources;
      const reconcileDim = (
        dim: "prompt" | "cached" | "output",
        curVal: number | null,
        prevVal: number | null,
      ): {
        delta: number;
        nextBaseline: number | null;
        reset: boolean;
        nextSrc?: string;
        effectiveCur: number | null;
      } => {
        const curSrc = curDimSources?.[dim];
        const prevSrc = prevDimSources?.[dim];
        // Once authoritative "generation" has been seen for this dimension, ignore
        // "scheduler" fallback samples completely (never diff or reset against them).
        if (prevSrc === "generation" && curSrc === "scheduler") {
          return {
            delta: 0,
            nextBaseline: prevVal,
            reset: false,
            nextSrc: "generation",
            effectiveCur: null,
          };
        }
        // Upgrading from "scheduler"-only to authoritative "generation": clean zero-delta
        // re-baseline instead of false reset.
        if (prevSrc === "scheduler" && curSrc === "generation" && curVal !== null) {
          return {
            delta: 0,
            nextBaseline: curVal,
            reset: false,
            nextSrc: "generation",
            effectiveCur: curVal,
          };
        }
        const d = computeDelta(curVal, prevVal);
        return {
          ...d,
          nextSrc: curVal !== null ? (curSrc ?? prevSrc) : prevSrc,
          effectiveCur: curVal,
        };
      };

      const pRaw = reconcileDim("prompt", curP, prev?.prompt ?? null);
      const oRaw = reconcileDim("output", curO, prev?.output ?? null);
      const independentEpochReset = pRaw.reset || oRaw.reset;
      const prevCachedMetricSource = prev?.cachedMetricSource ?? null;
      const prevHasCachedBaseline = prev !== undefined && prev.cached !== null;
      const cachedMetricSourceChanged =
        !independentEpochReset &&
        curC !== null &&
        curCachedMetricSource !== null &&
        ((prevCachedMetricSource !== null &&
          curCachedMetricSource !== prevCachedMetricSource) ||
          (prevCachedMetricSource === null && prevHasCachedBaseline));

      const cRaw = cachedMetricSourceChanged
        ? {
            delta: 0,
            nextBaseline: curC,
            reset: false,
            nextSrc: curDimSources?.cached ?? prevDimSources?.cached,
            effectiveCur: curC,
          }
        : reconcileDim("cached", curC, prev?.cached ?? null);

      epochReset = pRaw.reset || oRaw.reset || cRaw.reset;

      // On confirmed process/counter epoch restart, retire ALL prior counter
      // baselines across ALL dimensions (missing -> null, 0 -> 0, positive -> +val).
      p = epochReset ? computeResetDelta(pRaw.effectiveCur) : pRaw;
      c = epochReset ? computeResetDelta(cRaw.effectiveCur) : cRaw;
      o = epochReset ? computeResetDelta(oRaw.effectiveCur) : oRaw;

      const mergedDimSources: EngineTokenCounterSources = {};
      if (pRaw.nextSrc) mergedDimSources.prompt = pRaw.nextSrc;
      if (cRaw.nextSrc) mergedDimSources.cached = cRaw.nextSrc;
      if (oRaw.nextSrc) mergedDimSources.output = oRaw.nextSrc;
      nextCounterSources =
        Object.keys(mergedDimSources).length > 0 ? mergedDimSources : undefined;

      nextCachedMetricSource = epochReset
        ? cRaw.effectiveCur !== null
          ? (curCachedMetricSource ?? undefined)
          : undefined
        : cRaw.effectiveCur !== null && curCachedMetricSource !== null
          ? curCachedMetricSource
          : (prev?.cachedMetricSource ?? undefined);
    }

    if (epochReset) {
      if (promptIncludesCached) {
        this.settleDeferredCachedBeforeReset(engBaseKey, now);
      }
      this.clearEngineModelBaselines(engBaseKey);
      this.dailyPendingLedger.delete(engBaseKey);
      if (this.pendingAggregateCredits.delete(engBaseKey)) {
        this.markDirty();
        this.pruneUnreferencedArchivedDebits();
      }
    }

    const nextLastModel =
      attribution !== "unattributed"
        ? attributedModel
        : !epochReset
          ? prev?.lastModel
          : undefined;

    this.setEngineBaseline(engBaseKey, {
      prompt: p.nextBaseline,
      cached: c.nextBaseline,
      output: o.nextBaseline,
      ...(nextLastModel ? { lastModel: nextLastModel } : {}),
      ...(nextCachedMetricSource
        ? { cachedMetricSource: nextCachedMetricSource }
        : {}),
      ...(nextCounterSource ? { counterSource: nextCounterSource } : {}),
      ...(nextCounterSources ? { counterSources: nextCounterSources } : {}),
      ...(nextSourceBaselines ? { sourceBaselines: nextSourceBaselines } : {}),
      ...(nextPerfHistory ? { perfHistory: nextPerfHistory } : {}),
      lastSeenTs: now,
    });

    if (promptIncludesCached) {
      const hasAnyDelta = p.delta > 0 || c.delta > 0 || o.delta > 0;
      const shouldTouchRow =
        p.delta > 0 ||
        o.delta > 0 ||
        (attribution !== "unattributed" &&
          (this.rows.has(rowKey) || (!prev && !hasAnyDelta)));
      if (shouldTouchRow) {
        this.applyInclusivePromptAndOutputDelta(
          engBaseKey,
          nodeId,
          nodeName,
          engine.backend,
          attributedModel,
          p.delta,
          o.delta,
          attribution,
          engine.decodeTps,
          engine.prefillTps,
          now,
          true,
        );
      }
      let appliedC = 0;
      if (c.delta > 0) {
        appliedC = this.applyInclusiveCachedCredit(
          engBaseKey,
          nodeId,
          engine.backend,
          attributedModel,
          c.delta,
          now,
        );
        const overflowC = c.delta - appliedC;
        if (overflowC > 0) {
          this.addDeferredCached(engBaseKey, overflowC);
        }
      }
      this.addInclusivePendingCredit(
        engBaseKey,
        attributedModel,
        engine.backend,
        p.delta,
        appliedC,
        o.delta,
        now,
      );
      return true;
    }

    const canon = canonicalizeDeltas(p.delta, c.delta, false);
    const hasAnyNonIncDelta =
      canon.promptDelta > 0 ||
      canon.uncachedPromptDelta !== 0 ||
      canon.cachedDelta > 0 ||
      o.delta > 0;
    if (
      hasAnyNonIncDelta ||
      (attribution !== "unattributed" && (this.rows.has(rowKey) || !prev))
    ) {
      this.applyRowDelta(
        engBaseKey,
        nodeId,
        nodeName,
        engine.backend,
        attributedModel,
        canon.promptDelta,
        canon.uncachedPromptDelta,
        canon.cachedDelta,
        o.delta,
        attribution,
        engine.decodeTps,
        engine.prefillTps,
        now,
        true,
      );
    }
    this.addPendingCredit(
      engBaseKey,
      attributedModel,
      canon.promptDelta,
      canon.uncachedPromptDelta,
      canon.cachedDelta,
      o.delta,
      now,
      engine.backend,
    );
    return true;
  }

  /**
   * Record live or historical fleet aggregate decode/prefill throughput (sum across
   * online primary engines). Rejects non-finite/non-positive values and values
   * exceeding `Math.max(1, Math.min(activeNodeCount, 64)) * MAX_PLAUSIBLE_*`.
   * Updates both lifetime `fleetPeaks` and that UTC day's `DailyTokenBucket`.
   */
  recordFleetThroughput(
    fleetDecodeTps: number | null,
    fleetPrefillTps: number | null,
    activeNodeCount: number,
    ts?: number,
  ): void {
    const safeDec = sanitizeFleetPeakDecode(fleetDecodeTps, activeNodeCount);
    const safePre = sanitizeFleetPeakPrefill(fleetPrefillTps, activeNodeCount);
    if (safeDec === null && safePre === null) return;

    const effectiveTs =
      typeof ts === "number" && Number.isFinite(ts) && ts > 0
        ? ts
        : Date.now();
    let changed = false;

    if (
      safeDec !== null &&
      (this.fleetPeaks.peakDecodeTps === null ||
        safeDec > this.fleetPeaks.peakDecodeTps)
    ) {
      this.fleetPeaks.peakDecodeTps = safeDec;
      this.fleetPeaks.peakDecodeAt = effectiveTs;
      changed = true;
    }

    if (
      safePre !== null &&
      (this.fleetPeaks.peakPrefillTps === null ||
        safePre > this.fleetPeaks.peakPrefillTps)
    ) {
      this.fleetPeaks.peakPrefillTps = safePre;
      this.fleetPeaks.peakPrefillAt = effectiveTs;
      changed = true;
    }

    const dateKey = utcDateKey(effectiveTs);
    let canWriteDaily = true;
    if (
      !this.dailyBuckets.has(dateKey) &&
      this.dailyBuckets.size >= MAX_DAILY_BUCKETS
    ) {
      const oldestKey = Array.from(this.dailyBuckets.keys()).sort()[0];
      if (oldestKey && dateKey < oldestKey) {
        canWriteDaily = false;
      }
    }

    if (canWriteDaily) {
      const bucket = this.getOrCreateDailyBucket(dateKey);
      if (
        safeDec !== null &&
        (bucket.peakFleetDecodeTps === null ||
          bucket.peakFleetDecodeTps === undefined ||
          safeDec > bucket.peakFleetDecodeTps)
      ) {
        bucket.peakFleetDecodeTps = safeDec;
        changed = true;
      }
      if (
        safePre !== null &&
        (bucket.peakFleetPrefillTps === null ||
          bucket.peakFleetPrefillTps === undefined ||
          safePre > bucket.peakFleetPrefillTps)
      ) {
        bucket.peakFleetPrefillTps = safePre;
        changed = true;
      }
      if (this.dailyBuckets.size > MAX_DAILY_BUCKETS) {
        this.pruneDailyBuckets();
      }
    }

    if (changed) {
      this.markDirty();
    }
  }

  getRows(): TokenTotalRow[] {
    return Array.from(this.rows.values())
      .map((r) => ({ ...r }))
      .sort(
        (a, b) =>
          b.outputTokens + b.promptTokens - (a.outputTokens + a.promptTokens),
      );
  }

  getArchivedTotals(): ArchivedTokenTotals {
    return {
      ...this.archivedTotals,
      archivedFrontierCostUsd: {
        ...(this.archivedTotals.archivedFrontierCostUsd ?? {}),
      },
    };
  }

  getSummary(): TokenSummary {
    let promptTokens = this.archivedTotals.promptTokens;
    let uncachedPromptTokens = this.archivedTotals.uncachedPromptTokens;
    let cachedTokens = this.archivedTotals.cachedTokens;
    let outputTokens = this.archivedTotals.outputTokens;
    for (const row of this.rows.values()) {
      promptTokens += row.promptTokens;
      uncachedPromptTokens +=
        typeof row.uncachedPromptTokens === "number" &&
        Number.isFinite(row.uncachedPromptTokens)
          ? row.uncachedPromptTokens
          : Math.max(0, row.promptTokens - row.cachedTokens);
      cachedTokens += row.cachedTokens;
      outputTokens += row.outputTokens;
    }
    const deferredC = Math.min(
      Math.max(0, uncachedPromptTokens),
      this.computeOwnedDeferredCached(),
    );
    if (deferredC > 0) {
      cachedTokens += deferredC;
      uncachedPromptTokens -= deferredC;
    }

    const dailyHistory: DailyTokenBucket[] = Array.from(
      this.dailyBuckets.values(),
    )
      .sort((a, b) => a.date.localeCompare(b.date))
      .map((b) => ({
        ...b,
        ...(b.models ? { models: b.models.map((m) => ({ ...m })) } : {}),
        ...(b.overflow ? { overflow: { ...b.overflow } } : {}),
      }));

    let firstRowTs: number | null = null;
    for (const row of this.rows.values()) {
      const ts =
        typeof row.firstSeenTs === "number" &&
        Number.isFinite(row.firstSeenTs) &&
        row.firstSeenTs > 0
          ? row.firstSeenTs
          : Number.isFinite(row.lastUpdatedTs) && row.lastUpdatedTs > 0
            ? row.lastUpdatedTs
            : null;
      if (ts !== null && (firstRowTs === null || ts < firstRowTs)) {
        firstRowTs = ts;
      }
    }

    let firstRecordedAt: number | null = firstRowTs;
    if (dailyHistory.length > 0) {
      const earliestDate = dailyHistory[0].date;
      const earliestBucketMs = utcDateKeyToMs(earliestDate);
      if (earliestBucketMs !== null) {
        if (firstRowTs === null || earliestDate < utcDateKey(firstRowTs)) {
          firstRecordedAt = earliestBucketMs;
        }
      }
    }

    return {
      promptTokens,
      uncachedPromptTokens,
      cachedTokens,
      outputTokens,
      archivedRowCount: this.archivedTotals.archivedRowCount ?? 0,
      archivedPromptTokens: this.archivedTotals.promptTokens,
      archivedUncachedPromptTokens: this.archivedTotals.uncachedPromptTokens,
      archivedCachedTokens: this.archivedTotals.cachedTokens,
      archivedOutputTokens: this.archivedTotals.outputTokens,
      archivedEstimatedCostUsd:
        this.archivedTotals.archivedEstimatedCostUsd ?? 0,
      archivedInputCostUsd: this.archivedTotals.archivedInputCostUsd ?? 0,
      archivedCachedInputCostUsd:
        this.archivedTotals.archivedCachedInputCostUsd ?? 0,
      archivedOutputCostUsd: this.archivedTotals.archivedOutputCostUsd ?? 0,
      archivedCacheSavingsUsd: this.archivedTotals.archivedCacheSavingsUsd ?? 0,
      archivedFrontierCostUsd: {
        ...(this.archivedTotals.archivedFrontierCostUsd ?? {}),
      },
      dailyHistory,
      firstRecordedAt,
      hasUndatedLegacyTotals: this.hasUndatedLegacyTotals,
      measuredDailySince:
        dailyHistory.length > 0 ? dailyHistory[0].date : null,
      peakFleetDecodeTps: this.fleetPeaks.peakDecodeTps,
      peakFleetPrefillTps: this.fleetPeaks.peakPrefillTps,
      peakFleetDecodeAt: this.fleetPeaks.peakDecodeAt,
      peakFleetPrefillAt: this.fleetPeaks.peakPrefillAt,
    };
  }

  getLifetimeTotals(): TokenSummary {
    return this.getSummary();
  }

  isDirty(): boolean {
    return this.dirty;
  }

  async dispose(timeoutMs = 3000): Promise<boolean> {
    if (this.persistTimer) {
      clearInterval(this.persistTimer);
      this.persistTimer = null;
    }
    if (this.readOnly) return true;
    const pending = this.dirty ? this.save() : this.writeQueue;
    let timer: NodeJS.Timeout | undefined;
    await Promise.race([
      pending.catch(() => undefined),
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, timeoutMs);
        timer.unref();
      }),
    ]);
    if (timer) clearTimeout(timer);
    return !this.dirty;
  }
}
