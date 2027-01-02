import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  MAX_PLAUSIBLE_DECODE_TPS,
  MAX_PLAUSIBLE_PREFILL_TPS,
  type EngineSnapshot,
  type TokenTotalRow,
} from '../shared/types.ts';
import {
  computeRowFrontierCosts,
  estimateFleetTokenCosts,
  estimateTokenRowCost,
  FRONTIER_BENCHMARKS,
  getEffectiveFrontierBenchmarks,
  getEffectiveModelProfiles,
  matchModelPricingProfile,
  MODEL_PRICING_PROFILES,
  parseOpenRouterModelsPayload,
  PRICING_SNAPSHOT_VERSION,
  type PricingRateOverrides,
} from '../shared/pricing.ts';
import { PricingStore } from '../server/store/pricingStore.ts';
import { TokenStore } from '../server/store/tokenStore.ts';
import { EngineProbe, parseLuceServer } from '../server/collectors/engineProbe.ts';
import { parsePrometheusText } from '../server/utils/prometheus.ts';

function makeEngine(overrides: Partial<EngineSnapshot>): EngineSnapshot {
  const model = overrides.model ?? 'Qwen3-32B-MLX-4bit';
  return {
    id: overrides.id ?? 'studio-1:mlx-serve:8080',
    nodeId: overrides.nodeId ?? 'studio-1',
    backend: overrides.backend ?? 'mlx-serve',
    version: null,
    role: 'standalone',
    peerNodeId: null,
    clusterGroup: null,
    tpSize: null,
    status: 'online',
    via: 'direct',
    httpReachable: true,
    directHttpReachable: true,
    port: 8080,
    bindAddress: '0.0.0.0',
    endpoint: 'http://192.0.2.21:8080',
    model,
    models: overrides.models ?? [model],
    activeModels: overrides.activeModels ?? [model],
    currentlyActiveModels: overrides.currentlyActiveModels ?? [model],
    residentModels: overrides.residentModels ?? [model],
    contextLength: 32768,
    modalities: ['text'],
    vision: false,
    drafter: null,
    parallelSlots: 4,
    slots: { total: 4, running: 1, waiting: 0, prefilling: 0, decoding: 1, idle: 3 },
    decodeTps: 60,
    prefillTps: 200,
    cachedPrefillTps: null,
    kvCachePct: 20,
    kvCacheUsedBytes: null,
    kvCacheTotalBytes: null,
    kvPagesTotal: null,
    kvPagesFree: null,
    kvPagesCached: null,
    prefixCacheHitPct: null,
    mtpDraftedTotal: null,
    mtpAcceptedTotal: null,
    mtpAcceptPct: null,
    ttftMedianSec: null,
    ttftP95Sec: null,
    tpotMedianSec: null,
    promptTokensTotal: overrides.promptTokensTotal ?? 0,
    cachedTokensTotal: overrides.cachedTokensTotal ?? 0,
    outputTokensTotal: overrides.outputTokensTotal ?? 0,
    activeRequests: 1,
    deviceMemBytes: null,
    deviceMemPeakBytes: null,
    uptimeSec: 1000,
    containerName: null,
    extra: {},
    ...overrides,
  };
}

test('MLX-Serve transient per-model outage does NOT double-count tokens (P1-7)', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-p17-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  const store = new TokenStore({ filePath });
  try {
    // Tick 1: per-model counters available (100 output)
    store.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        promptTokensTotal: 500,
        outputTokensTotal: 100,
        perModelTokens: [{ model: 'Qwen3-32B-MLX-4bit', promptTokens: 500, cachedTokens: 0, outputTokens: 100, active: true }],
      }),
    );

    // Tick 2: per-model endpoint temporarily unavailable, only engine-wide cumulative 105 visible
    store.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        promptTokensTotal: 520,
        outputTokensTotal: 105,
        perModelTokens: [],
      }),
    );

    // Tick 3: per-model counters return at 110
    store.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        promptTokensTotal: 540,
        outputTokensTotal: 110,
        perModelTokens: [{ model: 'Qwen3-32B-MLX-4bit', promptTokens: 540, cachedTokens: 0, outputTokens: 110, active: true }],
      }),
    );

    const rows = store.getRows();
    assert.equal(rows.length, 1);
    assert.equal(rows[0].outputTokens, 110, 'transient per-model outage must NOT double-count (expected 110, not 215)');
    assert.equal(rows[0].promptTokens, 540);
  } finally {
    await store.dispose(1000);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('Hyperflare promptIncludesCached: false has zero discontinuity across cached === prompt (P1-8)', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-p18-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  const store = new TokenStore({ filePath });
  try {
    // Observe fixed uncached prefill=100 while cached grows 20 -> 100 -> 101
    const readings = [
      { prompt: 100, cached: 20, output: 10 },
      { prompt: 100, cached: 100, output: 20 },
      { prompt: 100, cached: 101, output: 30 },
    ];
    const uncachedHistory: number[] = [];
    const totalHistory: number[] = [];

    for (const r of readings) {
      store.observeEngine(
        'spark-3',
        'DGX Spark 3',
        makeEngine({
          id: 'spark-3:hyperflare:8080',
          nodeId: 'spark-3',
          backend: 'hyperflare',
          model: 'Qwen3-30B-A3B-FP8',
          promptIncludesCached: false,
          promptTokensTotal: r.prompt,
          cachedTokensTotal: r.cached,
          outputTokensTotal: r.output,
        }),
      );
      const row = store.getRows()[0];
      const est = estimateTokenRowCost(row);
      uncachedHistory.push(est.uncachedPromptTokens);
      totalHistory.push(est.uncachedPromptTokens + est.cachedTokens + est.outputTokens);
    }

    // Uncached input must remain constant at 100 across cached=20, 100, 101 (ZERO jump!)
    assert.deepEqual(uncachedHistory, [100, 100, 100]);
    // Total tokens = uncached + cached + output must be strictly monotonic: 130 -> 220 -> 231
    assert.deepEqual(totalHistory, [130, 220, 231]);
  } finally {
    await store.dispose(1000);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('Baselines never expire after 7 days and evicted presentation rows preserve lifetime totals (P1-9)', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-p19-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  try {
    const store1 = new TokenStore({ filePath });
    store1.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:ds41-fast:8000',
        nodeId: 'spark-1',
        backend: 'ds41-fast',
        model: 'DeepSeek-V4.1-Pro',
        promptIncludesCached: true,
        promptTokensTotal: 1000,
        cachedTokensTotal: 200,
        outputTokensTotal: 100,
      }),
    );
    await store1.dispose(2000);

    // Backdate baseline timestamps by 14 days (> 7d old TTL!)
    const raw = JSON.parse(fs.readFileSync(filePath, 'utf8'));
    const fourteenDaysAgo = Date.now() - 14 * 24 * 60 * 60 * 1000;
    for (const key of Object.keys(raw.engineBaselines ?? {})) {
      raw.engineBaselines[key].lastSeenTs = fourteenDaysAgo;
    }
    fs.writeFileSync(filePath, JSON.stringify(raw, null, 2));

    // Reload and observe cumulative output 105 -> must add ONLY +5 (total 105, NOT 205!)
    const store2 = new TokenStore({ filePath });
    store2.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:ds41-fast:8000',
        nodeId: 'spark-1',
        backend: 'ds41-fast',
        model: 'DeepSeek-V4.1-Pro',
        promptIncludesCached: true,
        promptTokensTotal: 1050,
        cachedTokensTotal: 210,
        outputTokensTotal: 105,
      }),
    );
    assert.equal(store2.getRows()[0].outputTokens, 105, '14-day-old engine baseline must NOT expire and double-count');

    // Now push > 500 distinct model rows to trigger presentation-row eviction and verify lifetime totals never drop
    let expectedTotalOutput = 105;
    for (let i = 0; i < 520; i++) {
      store2.observeEngine(
        'spark-1',
        'DGX Spark 1',
        makeEngine({
          id: `spark-1:vllm:${10000 + i}`,
          nodeId: 'spark-1',
          backend: 'vllm',
          model: `Synthetic-Model-${i}`,
          promptIncludesCached: true,
          promptTokensTotal: 100,
          cachedTokensTotal: 0,
          outputTokensTotal: 10,
        }),
      );
      expectedTotalOutput += 10;
    }

    assert.ok(store2.getRows().length <= 500, 'presentation rows stay capped at <= 500');
    assert.ok(store2.getArchivedTotals().outputTokens > 0, 'evicted rows must be folded into archivedTotals');
    assert.equal(
      store2.getLifetimeTotals().outputTokens,
      expectedTotalOutput,
      'lifetime totals must preserve all evicted rows without losing tokens',
    );
    await store2.dispose(2000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('Pricing snapshot provenance & regex family matching (DeepSeek-V4.1-Pro, R1-Distill-Qwen-7B) (P3-1)', () => {
  assert.ok(typeof PRICING_SNAPSHOT_VERSION === 'string' && PRICING_SNAPSHOT_VERSION.length >= 8);
  for (const profile of MODEL_PRICING_PROFILES) {
    assert.ok(profile.effectiveDate, `profile ${profile.id} must have effectiveDate`);
    assert.ok(profile.sourceUrl, `profile ${profile.id} must have sourceUrl`);
  }

  const v41Pro = matchModelPricingProfile('DeepSeek-V4.1-Pro');
  assert.ok(
    v41Pro.id.includes('v4') && !v41Pro.id.includes('v3'),
    `DeepSeek-V4.1-Pro must match DeepSeek V4 Pro, got ${v41Pro.id} (${v41Pro.label})`,
  );

  const distill7b = matchModelPricingProfile('DeepSeek-R1-Distill-Qwen-7B');
  assert.ok(
    !distill7b.id.includes('deepseek-v4') && !distill7b.id.includes('deepseek-r1'),
    `DeepSeek-R1-Distill-Qwen-7B must NOT match flagship DeepSeek R1/V4, got ${distill7b.id} (${distill7b.label})`,
  );

  // Verify estimateTokenRowCost uses canonical uncachedPromptTokens directly
  const row: TokenTotalRow = {
    key: 'spark-3::hyperflare::Qwen3-30B-A3B-FP8',
    nodeId: 'spark-3',
    nodeName: 'DGX Spark 3',
    backend: 'hyperflare',
    model: 'Qwen3-30B-A3B-FP8',
    promptTokens: 201,
    uncachedPromptTokens: 100,
    cachedTokens: 101,
    outputTokens: 50,
    peakDecodeTps: 120,
    peakPrefillTps: 800,
    lastUpdatedTs: Date.now(),
  };
  const cost = estimateTokenRowCost(row);
  assert.equal(cost.uncachedPromptTokens, 100);
  assert.equal(cost.cachedTokens, 101);
  assert.equal(cost.uncachedPromptTokens + cost.cachedTokens + cost.outputTokens, 251);

  // Verify OpenRouter-standardized snapshot version and verified catalog rates
  assert.equal(PRICING_SNAPSHOT_VERSION, '2026-12-26');
  const profilesById = Object.fromEntries(MODEL_PRICING_PROFILES.map((p) => [p.id, p]));
  assert.equal(profilesById['qwen4-35b-a3b']?.inputPer1M, 0.02);
  assert.equal(profilesById['qwen4-35b-a3b']?.cachedInputPer1M, 0.02);
  assert.equal(profilesById['qwen4-35b-a3b']?.outputPer1M, 0.15);
  assert.equal(profilesById['qwen4-35b-a3b']?.hasCacheDiscount, false);
  assert.equal(profilesById['qwen4-35b-a3b']?.referenceModel, 'qwen/qwen4-35b-a3b');

  assert.equal(profilesById['deepseek-v4-flash']?.inputPer1M, 0.02);
  assert.equal(profilesById['deepseek-v4-flash']?.cachedInputPer1M, 0.018);
  assert.equal(profilesById['deepseek-v4-flash']?.outputPer1M, 0.10);

  assert.equal(profilesById['deepseek-v4-pro']?.inputPer1M, 0.89);
  assert.equal(profilesById['deepseek-v4-pro']?.cachedInputPer1M, 0.20);
  assert.equal(profilesById['deepseek-v4-pro']?.outputPer1M, 1.5069);

  assert.equal(profilesById['muse-glimmer']?.inputPer1M, 0.30);
  assert.equal(profilesById['muse-glimmer']?.cachedInputPer1M, 0.04);
  assert.equal(profilesById['muse-glimmer']?.outputPer1M, 1.20);

  assert.equal(profilesById['gemma4-26b-moe']?.inputPer1M, 0.0562);
  assert.equal(profilesById['gemma4-26b-moe']?.cachedInputPer1M, 0.0281);
  assert.equal(profilesById['gemma4-26b-moe']?.outputPer1M, 0.1688);

  assert.equal(profilesById['gemma-large']?.inputPer1M, 0.069);
  assert.equal(profilesById['gemma-large']?.cachedInputPer1M, 0.034);
  assert.equal(profilesById['gemma-large']?.outputPer1M, 0.116);

  assert.equal(profilesById['qwen35-35b-a3b']?.inputPer1M, 0.14);
  assert.equal(profilesById['qwen35-35b-a3b']?.cachedInputPer1M, 0.05);
  assert.equal(profilesById['qwen35-35b-a3b']?.outputPer1M, 1.00);

  assert.equal(profilesById['qwen36-35b-a3b']?.inputPer1M, 0.12);
  assert.equal(profilesById['qwen36-35b-a3b']?.cachedInputPer1M, 0.108);
  assert.equal(profilesById['qwen36-35b-a3b']?.outputPer1M, 0.90);
  assert.equal(matchModelPricingProfile('Qwen3.6-35B-A3B-4bit').id, 'qwen36-35b-a3b');

  assert.equal(profilesById['qwen-large-moe']?.inputPer1M, 0.14);
  assert.equal(profilesById['qwen-large-moe']?.cachedInputPer1M, 0.05);
  assert.equal(profilesById['qwen-large-moe']?.outputPer1M, 0.80);

  // Verify frontier profile release dates and OpenRouter catalog URLs
  const byId = Object.fromEntries(FRONTIER_BENCHMARKS.map((p) => [p.id, p]));
  assert.equal(byId['gpt-6-3-astra']?.effectiveDate, '2026-12-11');
  assert.equal(byId['gpt-6-3-astra']?.sourceUrl, 'https://openrouter.ai/openai/gpt-6.3-astra');
  assert.equal(byId['claude-opus-5-6']?.effectiveDate, '2026-12-21');
  assert.equal(byId['claude-opus-5-6']?.sourceUrl, 'https://openrouter.ai/anthropic/claude-opus-5.6');
  assert.equal(byId['gemini-4-neon']?.effectiveDate, '2026-11-18');
  assert.equal(byId['gemini-4-neon']?.sourceUrl, 'https://openrouter.ai/google/gemini-4-neon');
});

test('TokenStore reconciles bidirectional aggregate <-> per-model transitions (100->110->120 and 100->120->160) (P1-7)', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-trans-'));
  try {
    // Direction A: engine-wide aggregate 100 -> per-model 110 -> per-model 120
    const storeA = new TokenStore({ filePath: path.join(tmpDir, 'a.json') });
    storeA.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx:8080',
        promptTokensTotal: 500,
        outputTokensTotal: 100,
        perModelTokens: [],
      }),
    );
    assert.equal(storeA.getRows()[0].outputTokens, 100);

    storeA.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx:8080',
        promptTokensTotal: 550,
        outputTokensTotal: 110,
        perModelTokens: [
          { model: 'Qwen3-32B-MLX-4bit', promptTokens: 550, cachedTokens: 0, outputTokens: 110, active: true },
        ],
      }),
    );
    assert.equal(storeA.getRows()[0].outputTokens, 110, 'aggregate 100 -> per-model 110 must preserve +10 delta');

    storeA.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx:8080',
        promptTokensTotal: 600,
        outputTokensTotal: 120,
        perModelTokens: [
          { model: 'Qwen3-32B-MLX-4bit', promptTokens: 600, cachedTokens: 0, outputTokens: 120, active: true },
        ],
      }),
    );
    assert.equal(storeA.getRows()[0].outputTokens, 120);
    await storeA.dispose(1000);

    // Direction B: per-model 100 -> engine-wide aggregate 120 -> engine-wide aggregate 160
    const storeB = new TokenStore({ filePath: path.join(tmpDir, 'b.json') });
    storeB.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx:8081',
        promptTokensTotal: 500,
        outputTokensTotal: 100,
        perModelTokens: [
          { model: 'Qwen3-32B-MLX-4bit', promptTokens: 500, cachedTokens: 0, outputTokens: 100, active: true },
        ],
      }),
    );
    assert.equal(storeB.getRows()[0].outputTokens, 100);

    storeB.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx:8081',
        promptTokensTotal: 600,
        outputTokensTotal: 120,
        perModelTokens: [],
      }),
    );
    assert.equal(storeB.getRows()[0].outputTokens, 120, 'per-model 100 -> aggregate 120 must advance to 120');

    storeB.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx:8081',
        promptTokensTotal: 800,
        outputTokensTotal: 160,
        perModelTokens: [],
      }),
    );
    assert.equal(storeB.getRows()[0].outputTokens, 160, 'aggregate continuation must advance to 160');
    await storeB.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore inclusive prompt 100->110 with late-arriving cached null->50 stays 110 total (P1-8)', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-late-cache-'));
  const store = new TokenStore({ filePath: path.join(tmpDir, 'tokens.json') });
  try {
    store.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:vllm:8000',
        nodeId: 'spark-1',
        backend: 'vllm',
        model: 'Qwen3-32B',
        promptIncludesCached: true,
        promptTokensTotal: 100,
        cachedTokensTotal: null,
        outputTokensTotal: 10,
      }),
    );
    assert.equal(store.getRows()[0].promptTokens, 100);
    assert.equal(store.getRows()[0].uncachedPromptTokens, 100);
    assert.equal(store.getRows()[0].cachedTokens, 0);

    store.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:vllm:8000',
        nodeId: 'spark-1',
        backend: 'vllm',
        model: 'Qwen3-32B',
        promptIncludesCached: true,
        promptTokensTotal: 110,
        cachedTokensTotal: 50,
        outputTokensTotal: 20,
      }),
    );

    const row = store.getRows()[0];
    assert.equal(row.promptTokens, 110, 'total prompt must stay 110 (NOT jump to 150)');
    assert.equal(row.cachedTokens, 50);
    assert.equal(row.uncachedPromptTokens, 60);
    assert.equal((row.uncachedPromptTokens ?? 0) + row.cachedTokens, 110);
  } finally {
    await store.dispose(1000);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore 501 archived rows preserve exact matched & frontier cost rollup across persistence (P1-9)', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-501-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  try {
    const store = new TokenStore({ filePath });
    let expectedTotalCost = 0;
    const expectedFrontier: Record<string, number> = {};

    for (let i = 0; i < 501; i++) {
      const model = i % 2 === 0 ? `Qwen3-32B-Variant-${i}` : `DeepSeek-V4.1-Pro-Variant-${i}`;
      const promptTokens = 10_000 + i * 100;
      const cachedTokens = 2_000;
      const outputTokens = 1_500 + i * 10;

      store.observeEngine(
        'spark-1',
        'DGX Spark 1',
        makeEngine({
          id: `spark-1:vllm:${20000 + i}`,
          nodeId: 'spark-1',
          backend: 'vllm',
          model,
          promptIncludesCached: true,
          promptTokensTotal: promptTokens,
          cachedTokensTotal: cachedTokens,
          outputTokensTotal: outputTokens,
        }),
      );

      const syntheticRow: TokenTotalRow = {
        key: `spark-1::vllm::${model}`,
        nodeId: 'spark-1',
        nodeName: 'DGX Spark 1',
        backend: 'vllm',
        model,
        promptTokens,
        uncachedPromptTokens: promptTokens - cachedTokens,
        cachedTokens,
        outputTokens,
        peakDecodeTps: 60,
        peakPrefillTps: 200,
        lastUpdatedTs: Date.now(),
      };
      expectedTotalCost += estimateTokenRowCost(syntheticRow).totalCostUsd;
      for (const [fid, fcost] of Object.entries(computeRowFrontierCosts(syntheticRow))) {
        expectedFrontier[fid] = (expectedFrontier[fid] ?? 0) + fcost;
      }
    }

    assert.equal(store.getRows().length, 500, 'presentation rows capped at 500');
    const summary = store.getSummary();
    assert.equal(summary.archivedRowCount, 1);
    assert.ok(summary.archivedEstimatedCostUsd > 0);

    const fleetCost = estimateFleetTokenCosts(store.getRows(), summary);
    assert.ok(
      Math.abs(fleetCost.totalCostUsd - expectedTotalCost) < 1e-6,
      `501-row fleet cost ${fleetCost.totalCostUsd} must match exact 501-row sum ${expectedTotalCost}`,
    );
    for (const fc of fleetCost.frontierComparisons) {
      assert.ok(
        Math.abs(fc.totalCostUsd - (expectedFrontier[fc.benchmark.id] ?? 0)) < 1e-6,
        `frontier ${fc.benchmark.id} cost must match exact 501-row sum`,
      );
    }

    const clean = await store.dispose(2000);
    assert.equal(clean, true);

    // Reload from disk and confirm archived cost rollup persists intact
    const reloaded = new TokenStore({ filePath });
    const reloadedFleetCost = estimateFleetTokenCosts(reloaded.getRows(), reloaded.getSummary());
    assert.equal(reloaded.getSummary().archivedRowCount, 1);
    assert.ok(Math.abs(reloadedFleetCost.totalCostUsd - expectedTotalCost) < 1e-6);
    await reloaded.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore identity change invalidates baselines without losing history; removeNode archives history & costs (P2)', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-ret-'));
  const store = new TokenStore({ filePath: path.join(tmpDir, 'tokens.json') });
  try {
    store.observeEngine(
      'node-x',
      'Node X',
      makeEngine({
        id: 'node-x:vllm:8000',
        nodeId: 'node-x',
        backend: 'vllm',
        model: 'Qwen3-32B',
        promptIncludesCached: true,
        promptTokensTotal: 1000,
        cachedTokensTotal: 200,
        outputTokensTotal: 500,
      }),
    );

    // Identity change invalidates baselines while preserving historical row (500 output)
    store.invalidateNodeBaselines('node-x');
    assert.equal(store.getRows().length, 1);
    assert.equal(store.getRows()[0].outputTokens, 500);

    // New host starts at cumulative 40 output -> adds +40 cleanly on top of historical 500
    store.observeEngine(
      'node-x',
      'Node X',
      makeEngine({
        id: 'node-x:vllm:8000',
        nodeId: 'node-x',
        backend: 'vllm',
        model: 'Qwen3-32B',
        promptIncludesCached: true,
        promptTokensTotal: 100,
        cachedTokensTotal: 0,
        outputTokensTotal: 40,
      }),
    );
    assert.equal(store.getRows()[0].outputTokens, 540);

    const costBeforeDelete = estimateFleetTokenCosts(store.getRows(), store.getSummary()).totalCostUsd;
    const lifetimeBeforeDelete = store.getLifetimeTotals().outputTokens;
    assert.equal(lifetimeBeforeDelete, 540);

    // Deleting node archives rows & cost rollups into archivedTotals instead of discarding them
    store.removeNode('node-x');
    assert.equal(store.getRows().length, 0);
    assert.equal(store.getLifetimeTotals().outputTokens, 540);
    assert.equal(store.getSummary().archivedRowCount, 1);
    const costAfterDelete = estimateFleetTokenCosts(store.getRows(), store.getSummary()).totalCostUsd;
    assert.ok(Math.abs(costAfterDelete - costBeforeDelete) < 1e-6);
  } finally {
    await store.dispose(1000);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('MLX-Serve 100->100->105 with omitted middle usage and 5 live tokens yields 105 (not 205) (P1-1)', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-p11-mlx-'));
  const store = new TokenStore({ filePath: path.join(tmpDir, 'tokens.json') });
  const probe = new EngineProbe();
  type ParseMlxServeFn = (...args: unknown[]) => EngineSnapshot;
  const parseMlxServe = (probe as unknown as { parseMlxServe: ParseMlxServeFn }).parseMlxServe.bind(probe);

  try {
    const modelsJson = {
      data: [{ id: 'Qwen3-32B-MLX-4bit', loaded: true, bytes_resident: 18_000_000_000 }],
    };
    const t0 = Date.now();

    // Tick 1: cumulative generation_tokens=100 reported in both Prometheus and /metrics.json usage
    const snap1 = parseMlxServe(
      'studio-1:mlx-serve:8080',
      'studio-1',
      8080,
      'direct',
      { status: 'ok' },
      modelsJson,
      parsePrometheusText(`
vllm:prompt_tokens_total 500
vllm:generation_tokens_total 100
mlx_serve:generation_tokens_live 0
`),
      {
        usage: [{ model: 'Qwen3-32B-MLX-4bit', requests: 1, prompt_tokens: 500, cached_tokens: 0, generation_tokens: 100 }],
        sessions: [],
      },
      null,
      null,
      false,
      null,
      t0,
    );
    store.observeEngine('studio-1', 'Mac Studio 1', snap1);
    assert.equal(store.getLifetimeTotals().outputTokens, 100);

    // Tick 2: middle poll omits `usage` while cumulative stays 100 and 5 transient live tokens are in flight
    const snap2 = parseMlxServe(
      'studio-1:mlx-serve:8080',
      'studio-1',
      8080,
      'direct',
      { status: 'ok' },
      modelsJson,
      parsePrometheusText(`
vllm:prompt_tokens_total 500
vllm:generation_tokens_total 100
mlx_serve:generation_tokens_live 5
vllm:num_requests_running 1
`),
      {
        sessions: [{ model: 'Qwen3-32B-MLX-4bit', phase: 'decoding', request_id: 42, generated_tokens: 5 }],
      },
      null,
      null,
      false,
      null,
      t0 + 2500,
    );
    assert.equal(snap2.outputTokensTotal, 100, 'live in-flight tokens must NOT overwrite cumulative outputTokensTotal');
    assert.ok(
      !snap2.perModelTokens || snap2.perModelTokens.length === 0,
      'omitted /metrics.json usage must NOT populate perModelTokens from transient live session tokens',
    );
    store.observeEngine('studio-1', 'Mac Studio 1', snap2);
    assert.equal(store.getLifetimeTotals().outputTokens, 100, 'omitted usage + 5 live tokens must keep lifetime at 100');

    // Tick 3: request finishes; cumulative advances to 105 in both Prometheus and /metrics.json usage
    const snap3 = parseMlxServe(
      'studio-1:mlx-serve:8080',
      'studio-1',
      8080,
      'direct',
      { status: 'ok' },
      modelsJson,
      parsePrometheusText(`
vllm:prompt_tokens_total 520
vllm:generation_tokens_total 105
mlx_serve:generation_tokens_live 0
`),
      {
        usage: [{ model: 'Qwen3-32B-MLX-4bit', requests: 2, prompt_tokens: 520, cached_tokens: 0, generation_tokens: 105 }],
        sessions: [],
      },
      null,
      null,
      false,
      null,
      t0 + 5000,
    );
    store.observeEngine('studio-1', 'Mac Studio 1', snap3);
    assert.equal(store.getLifetimeTotals().outputTokens, 105, '100->100->105 with omitted middle usage must yield 105 (not 205)');
    assert.equal(store.getRows()[0].outputTokens, 105);
  } finally {
    await store.dispose(1000);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore partial model omission and reappearance yields 120 (not 220) (P1-1)', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-p11-reappear-'));
  const store = new TokenStore({ filePath: path.join(tmpDir, 'tokens.json') });
  try {
    // Tick 1: Model-A at 100 output (aggregate 100)
    store.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8080',
        model: 'Model-A',
        models: ['Model-A', 'Model-B'],
        promptTokensTotal: 500,
        outputTokensTotal: 100,
        perModelTokens: [
          { model: 'Model-A', promptTokens: 500, cachedTokens: 0, outputTokens: 100, active: true },
        ],
      }),
    );
    assert.equal(store.getLifetimeTotals().outputTokens, 100);

    // Tick 2: Model-A temporarily omitted from perModelTokens while Model-B generates 20 (aggregate 120)
    store.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8080',
        model: 'Model-B',
        models: ['Model-A', 'Model-B'],
        promptTokensTotal: 600,
        outputTokensTotal: 120,
        perModelTokens: [
          { model: 'Model-B', promptTokens: 100, cachedTokens: 0, outputTokens: 20, active: true },
        ],
      }),
    );
    assert.equal(store.getLifetimeTotals().outputTokens, 120);

    // Tick 3: Model-A reappears at its prior cumulative 100 alongside Model-B at 20 (aggregate still 120)
    store.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8080',
        model: 'Model-A',
        models: ['Model-A', 'Model-B'],
        promptTokensTotal: 600,
        outputTokensTotal: 120,
        perModelTokens: [
          { model: 'Model-A', promptTokens: 500, cachedTokens: 0, outputTokens: 100, active: false },
          { model: 'Model-B', promptTokens: 100, cachedTokens: 0, outputTokens: 20, active: true },
        ],
      }),
    );
    assert.equal(store.getLifetimeTotals().outputTokens, 120, 'partial model reappearance must yield 120 (NOT 220)');
    const byModel = Object.fromEntries(store.getRows().map((r) => [r.model, r.outputTokens]));
    assert.equal(byModel['Model-A'], 100);
    assert.equal(byModel['Model-B'], 20);
  } finally {
    await store.dispose(1000);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore retains and persists pendingUnattributed across aggregate dropout: (100,60,40)->(110,60,missing)->(missing,60,50)->(110,60,50) yields 100->110->110->110 (P1-2)', async () => {
  const probe = new EngineProbe();
  type ParseMlxServeFn = (...args: unknown[]) => EngineSnapshot;
  const parseMlxServe = (probe as unknown as { parseMlxServe: ParseMlxServeFn }).parseMlxServe.bind(probe);

  const modelsJson = {
    data: [
      { id: 'Model-A', loaded: true, bytes_resident: 10_000_000_000 },
      { id: 'Model-B', loaded: true, bytes_resident: 10_000_000_000 },
    ],
  };

  const makeMlxTicks = (t0: number) => {
    // Tick 1: aggregate=100, A=60, B=40
    const s1 = parseMlxServe(
      'studio-1:mlx-serve:8080',
      'studio-1',
      8080,
      'direct',
      { status: 'ok' },
      modelsJson,
      parsePrometheusText(`
vllm:prompt_tokens_total 1000
vllm:generation_tokens_total 100
`),
      {
        usage: [
          { model: 'Model-A', requests: 1, prompt_tokens: 600, cached_tokens: 0, generation_tokens: 60 },
          { model: 'Model-B', requests: 1, prompt_tokens: 400, cached_tokens: 0, generation_tokens: 40 },
        ],
        sessions: [],
      },
      null,
      null,
      false,
      null,
      t0,
    );

    // Tick 2: aggregate=110, A=60, B=missing (10 tokens credited to unattributed)
    const s2 = parseMlxServe(
      'studio-1:mlx-serve:8080',
      'studio-1',
      8080,
      'direct',
      { status: 'ok' },
      modelsJson,
      parsePrometheusText(`
vllm:prompt_tokens_total 1100
vllm:generation_tokens_total 110
`),
      {
        usage: [
          { model: 'Model-A', requests: 1, prompt_tokens: 600, cached_tokens: 0, generation_tokens: 60 },
        ],
        sessions: [],
      },
      null,
      null,
      false,
      null,
      t0 + 2500,
    );

    // Tick 3: aggregate=missing (Prometheus scrape transiently unavailable), A=60, B=50
    const s3 = parseMlxServe(
      'studio-1:mlx-serve:8080',
      'studio-1',
      8080,
      'direct',
      { status: 'ok' },
      modelsJson,
      null,
      {
        usage: [
          { model: 'Model-A', requests: 1, prompt_tokens: 600, cached_tokens: 0, generation_tokens: 60 },
          { model: 'Model-B', requests: 2, prompt_tokens: 500, cached_tokens: 0, generation_tokens: 50 },
        ],
        sessions: [],
      },
      null,
      null,
      false,
      null,
      t0 + 5000,
    );

    // Tick 4: aggregate=110 returns alongside A=60, B=50
    const s4 = parseMlxServe(
      'studio-1:mlx-serve:8080',
      'studio-1',
      8080,
      'direct',
      { status: 'ok' },
      modelsJson,
      parsePrometheusText(`
vllm:prompt_tokens_total 1100
vllm:generation_tokens_total 110
`),
      {
        usage: [
          { model: 'Model-A', requests: 1, prompt_tokens: 600, cached_tokens: 0, generation_tokens: 60 },
          { model: 'Model-B', requests: 2, prompt_tokens: 500, cached_tokens: 0, generation_tokens: 50 },
        ],
        sessions: [],
      },
      null,
      null,
      false,
      null,
      t0 + 7500,
    );

    return [s1, s2, s3, s4] as const;
  };

  // Part A: continuous in-memory sequence
  const tmpDirA = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-p12-mem-'));
  const storeA = new TokenStore({ filePath: path.join(tmpDirA, 'tokens.json') });
  try {
    const [s1, s2, s3, s4] = makeMlxTicks(Date.now());
    const observedOutputs: number[] = [];
    for (const snap of [s1, s2, s3, s4]) {
      storeA.observeEngine('studio-1', 'Mac Studio 1', snap);
      observedOutputs.push(storeA.getLifetimeTotals().outputTokens);
    }
    assert.deepEqual(
      observedOutputs,
      [100, 110, 110, 110],
      'continuous sequence must yield 100 -> 110 -> 110 -> 110 (zero double-counting)',
    );
    const byModelA = Object.fromEntries(storeA.getRows().map((r) => [r.model, r.outputTokens]));
    assert.equal(byModelA['Model-A'], 60);
    assert.equal(byModelA['Model-B'], 50);
    assert.equal(byModelA['unattributed (multi-model)'], undefined, 'reclassified unattributed row must be cleared');
  } finally {
    await storeA.dispose(1000);
    fs.rmSync(tmpDirA, { recursive: true, force: true });
  }

  // Part B: save & reload tokens.json between Tick 2 (pending unattributed) and Tick 3 (aggregate missing, B returns)
  const tmpDirB = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-p12-persist-'));
  const filePathB = path.join(tmpDirB, 'tokens.json');
  try {
    const [s1, s2, s3, s4] = makeMlxTicks(Date.now() + 20_000);

    const store1 = new TokenStore({ filePath: filePathB });
    store1.observeEngine('studio-1', 'Mac Studio 1', s1);
    assert.equal(store1.getLifetimeTotals().outputTokens, 100);
    store1.observeEngine('studio-1', 'Mac Studio 1', s2);
    assert.equal(store1.getLifetimeTotals().outputTokens, 110);
    const flushed = await store1.dispose(2000);
    assert.equal(flushed, true);

    // Reload from persisted tokens.json and replay Tick 3 & Tick 4
    const store2 = new TokenStore({ filePath: filePathB });
    try {
      store2.observeEngine('studio-1', 'Mac Studio 1', s3);
      assert.equal(
        store2.getLifetimeTotals().outputTokens,
        110,
        'after reload, returning Model-B with missing aggregate must stay at 110 (reclassified from persisted pendingUnattributed)',
      );
      store2.observeEngine('studio-1', 'Mac Studio 1', s4);
      assert.equal(store2.getLifetimeTotals().outputTokens, 110, 'Tick 4 must stay at 110');

      const byModelB = Object.fromEntries(store2.getRows().map((r) => [r.model, r.outputTokens]));
      assert.equal(byModelB['Model-A'], 60);
      assert.equal(byModelB['Model-B'], 50);
      assert.equal(byModelB['unattributed (multi-model)'], undefined, 'persisted unattributed row must be fully reclassified');
      assert.equal(store2.getLifetimeTotals().promptTokens, 1100, 'prompt tokens must also stay at 1100 without double-counting');
    } finally {
      await store2.dispose(1000);
    }
  } finally {
    fs.rmSync(tmpDirB, { recursive: true, force: true });
  }
});

test('TokenStore P1-1: exact guessed-model reproducer (100,60,40)->(110,-,-)[B]->(110,60,-)->(-,60,50)->(110,60,50) and exhaustive 343-mask matrix', async () => {
  const probe = new EngineProbe();
  type ParseMlxServeFn = (...args: unknown[]) => EngineSnapshot;
  const parseMlxServe = (probe as unknown as { parseMlxServe: ParseMlxServeFn }).parseMlxServe.bind(probe);

  const modelsJson = {
    data: [
      { id: 'Model-A', loaded: true, bytes_resident: 10_000_000_000 },
      { id: 'Model-B', loaded: true, bytes_resident: 10_000_000_000 },
    ],
  };

  function makeMaskSnap(
    mask: number,
    aggOut: number,
    aOut: number,
    bOut: number,
    activeMode: 'B-only' | 'multi',
    ts: number,
  ): EngineSnapshot {
    const hasAgg = (mask & 1) !== 0;
    const hasA = (mask & 2) !== 0;
    const hasB = (mask & 4) !== 0;
    const prom = hasAgg
      ? parsePrometheusText(`
vllm:prompt_tokens_total ${aggOut * 10}
vllm:generation_tokens_total ${aggOut}
`)
      : null;
    const usage: Array<{
      model: string;
      requests: number;
      prompt_tokens: number;
      cached_tokens: number;
      generation_tokens: number;
    }> = [];
    if (hasA) {
      usage.push({ model: 'Model-A', requests: 1, prompt_tokens: aOut * 10, cached_tokens: 0, generation_tokens: aOut });
    }
    if (hasB) {
      usage.push({ model: 'Model-B', requests: 2, prompt_tokens: bOut * 10, cached_tokens: 0, generation_tokens: bOut });
    }
    const sessions =
      activeMode === 'B-only'
        ? [{ model: 'Model-B', phase: 'decoding', request_id: 7, generated_tokens: 0 }]
        : [
            { model: 'Model-A', phase: 'decoding', request_id: 7, generated_tokens: 0 },
            { model: 'Model-B', phase: 'decoding', request_id: 8, generated_tokens: 0 },
          ];
    return parseMlxServe(
      'studio-1:mlx-serve:8080',
      'studio-1',
      8080,
      'direct',
      { status: 'ok' },
      modelsJson,
      prom,
      usage.length > 0 ? { usage, sessions } : { sessions },
      null,
      null,
      false,
      null,
      ts,
    );
  }

  // Part 1: Exact P1-1 reproducer continuously AND with save/reload between every step
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-r5-p11-'));
  try {
    const t0 = Date.now();
    const seq = [
      makeMaskSnap(7, 100, 60, 40, 'B-only', t0), // (100, 60, 40)
      makeMaskSnap(1, 110, 60, 50, 'B-only', t0 + 2500), // (110, -, -) [B active]
      makeMaskSnap(3, 110, 60, 50, 'B-only', t0 + 5000), // (110, 60, -)
      makeMaskSnap(6, 110, 60, 50, 'B-only', t0 + 7500), // (-, 60, 50)
      makeMaskSnap(7, 110, 60, 50, 'B-only', t0 + 10000), // (110, 60, 50)
    ];

    // 1a. Continuous in-memory
    const memStore = new TokenStore({ filePath: path.join(tmpDir, 'exact-mem.json') });
    const memOutputs: number[] = [];
    const memPrompts: number[] = [];
    for (const snap of seq) {
      memStore.observeEngine('studio-1', 'Mac Studio 1', snap);
      memOutputs.push(memStore.getLifetimeTotals().outputTokens);
      memPrompts.push(memStore.getLifetimeTotals().promptTokens);
    }
    assert.deepEqual(memOutputs, [100, 110, 110, 110, 110], 'exact P1-1 reproducer must yield 100->110->110->110->110');
    assert.deepEqual(memPrompts, [1000, 1100, 1100, 1100, 1100]);
    const byModelMem = Object.fromEntries(memStore.getRows().map((r) => [r.model, r.outputTokens]));
    assert.equal(byModelMem['Model-A'], 60);
    assert.equal(byModelMem['Model-B'], 50);
    assert.equal(byModelMem['unattributed (multi-model)'], undefined);
    await memStore.dispose(1000);

    // 1b. Save/reload tokens.json after EVERY step
    const reloadFile = path.join(tmpDir, 'exact-reload.json');
    const reloadOutputs: number[] = [];
    for (const snap of seq) {
      const s = new TokenStore({ filePath: reloadFile });
      s.observeEngine('studio-1', 'Mac Studio 1', snap);
      reloadOutputs.push(s.getLifetimeTotals().outputTokens);
      assert.equal(await s.dispose(2000), true);
    }
    assert.deepEqual(reloadOutputs, [100, 110, 110, 110, 110], 'exact P1-1 reproducer across save/reload must yield 100->110->110->110->110');
    const finalReloaded = new TokenStore({ filePath: reloadFile });
    const byModelRel = Object.fromEntries(finalReloaded.getRows().map((r) => [r.model, r.outputTokens]));
    assert.equal(byModelRel['Model-A'], 60);
    assert.equal(byModelRel['Model-B'], 50);
    assert.equal(byModelRel['unattributed (multi-model)'], undefined);
    await finalReloaded.dispose(1000);

    // Part 2: Exhaustive 343-mask matrix (all 7^3 nonempty presence masks for 3 intermediate polls)
    // Tested for both B-only active attribution AND multi-active (unattributed) attribution
    for (const activeMode of ['B-only', 'multi'] as const) {
      let passed = 0;
      const failures: string[] = [];
      for (let m1 = 1; m1 <= 7; m1++) {
        for (let m2 = 1; m2 <= 7; m2++) {
          for (let m3 = 1; m3 <= 7; m3++) {
            const store = new TokenStore({ filePath: path.join(tmpDir, `m-${activeMode}-${m1}${m2}${m3}.json`), readOnly: true });
            const baseTs = t0 + (m1 * 100 + m2 * 10 + m3) * 1000;
            store.observeEngine('studio-1', 'Mac Studio 1', makeMaskSnap(7, 100, 60, 40, activeMode, baseTs));
            store.observeEngine('studio-1', 'Mac Studio 1', makeMaskSnap(m1, 110, 60, 50, activeMode, baseTs + 2500));
            store.observeEngine('studio-1', 'Mac Studio 1', makeMaskSnap(m2, 110, 60, 50, activeMode, baseTs + 5000));
            store.observeEngine('studio-1', 'Mac Studio 1', makeMaskSnap(m3, 110, 60, 50, activeMode, baseTs + 7500));
            store.observeEngine('studio-1', 'Mac Studio 1', makeMaskSnap(7, 110, 60, 50, activeMode, baseTs + 10000));

            const life = store.getLifetimeTotals();
            const byM = Object.fromEntries(store.getRows().map((r) => [r.model, r.outputTokens]));
            if (
              life.outputTokens === 110 &&
              life.promptTokens === 1100 &&
              byM['Model-A'] === 60 &&
              byM['Model-B'] === 50 &&
              byM['unattributed (multi-model)'] === undefined
            ) {
              passed++;
            } else {
              failures.push(`mode=${activeMode} masks=(${m1},${m2},${m3}) => out=${life.outputTokens} prompt=${life.promptTokens} rows=${JSON.stringify(byM)}`);
            }
          }
        }
      }
      assert.equal(passed, 343, `343/343 masks must end at 110 for mode=${activeMode}; failures:\n${failures.slice(0, 10).join('\n')}`);
    }

    // Part 3: Save/reload persistence check across tricky 3-mask transitions (aggregate-only -> partial -> aggregate-missing -> full)
    const trickyMasks: Array<[number, number, number]> = [
      [1, 3, 6],
      [1, 2, 4],
      [3, 1, 6],
      [1, 1, 6],
      [3, 2, 4],
    ];
    for (const [m1, m2, m3] of trickyMasks) {
      const pFile = path.join(tmpDir, `persist-${m1}${m2}${m3}.json`);
      const s1 = new TokenStore({ filePath: pFile });
      s1.observeEngine('studio-1', 'Mac Studio 1', makeMaskSnap(7, 100, 60, 40, 'B-only', t0));
      s1.observeEngine('studio-1', 'Mac Studio 1', makeMaskSnap(m1, 110, 60, 50, 'B-only', t0 + 2500));
      s1.observeEngine('studio-1', 'Mac Studio 1', makeMaskSnap(m2, 110, 60, 50, 'B-only', t0 + 5000));
      assert.equal(await s1.dispose(2000), true);

      const s2 = new TokenStore({ filePath: pFile });
      s2.observeEngine('studio-1', 'Mac Studio 1', makeMaskSnap(m3, 110, 60, 50, 'B-only', t0 + 7500));
      s2.observeEngine('studio-1', 'Mac Studio 1', makeMaskSnap(7, 110, 60, 50, 'B-only', t0 + 10000));
      assert.equal(s2.getLifetimeTotals().outputTokens, 110, `persisted masks (${m1},${m2},${m3}) must end at 110`);
      const byM = Object.fromEntries(s2.getRows().map((r) => [r.model, r.outputTokens]));
      assert.equal(byM['Model-A'], 60);
      assert.equal(byM['Model-B'], 50);
      await s2.dispose(1000);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore P1-2: 501-row eviction and forced eviction of pending unattributed row preserve exact 611 lifetime and matched + frontier costs', async () => {
  const probe = new EngineProbe();
  type ParseMlxServeFn = (...args: unknown[]) => EngineSnapshot;
  const parseMlxServe = (probe as unknown as { parseMlxServe: ParseMlxServeFn }).parseMlxServe.bind(probe);

  const modelsJson = {
    data: [
      { id: 'Qwen3-32B-A', loaded: true, bytes_resident: 10_000_000_000 },
      { id: 'DeepSeek-V4.1-Pro-B', loaded: true, bytes_resident: 10_000_000_000 },
    ],
  };

  function makeEvictSequence(t0: number) {
    const s1 = parseMlxServe(
      'studio-1:mlx-serve:8080',
      'studio-1',
      8080,
      'direct',
      { status: 'ok' },
      modelsJson,
      parsePrometheusText('vllm:prompt_tokens_total 1000\nvllm:generation_tokens_total 100\n'),
      {
        usage: [
          { model: 'Qwen3-32B-A', requests: 1, prompt_tokens: 600, cached_tokens: 0, generation_tokens: 60 },
          { model: 'DeepSeek-V4.1-Pro-B', requests: 1, prompt_tokens: 400, cached_tokens: 0, generation_tokens: 40 },
        ],
        sessions: [],
      },
      null,
      null,
      false,
      null,
      t0,
    );
    const s2 = parseMlxServe(
      'studio-1:mlx-serve:8080',
      'studio-1',
      8080,
      'direct',
      { status: 'ok' },
      modelsJson,
      parsePrometheusText('vllm:prompt_tokens_total 1100\nvllm:generation_tokens_total 110\n'),
      {
        usage: [
          { model: 'Qwen3-32B-A', requests: 1, prompt_tokens: 600, cached_tokens: 0, generation_tokens: 60 },
        ],
        sessions: [],
      },
      null,
      null,
      false,
      null,
      t0 + 2500,
    );
    const s3 = parseMlxServe(
      'studio-1:mlx-serve:8080',
      'studio-1',
      8080,
      'direct',
      { status: 'ok' },
      modelsJson,
      null,
      {
        usage: [
          { model: 'Qwen3-32B-A', requests: 1, prompt_tokens: 600, cached_tokens: 0, generation_tokens: 60 },
          { model: 'DeepSeek-V4.1-Pro-B', requests: 2, prompt_tokens: 500, cached_tokens: 0, generation_tokens: 50 },
        ],
        sessions: [],
      },
      null,
      null,
      false,
      null,
      t0 + 5000,
    );
    const s4 = parseMlxServe(
      'studio-1:mlx-serve:8080',
      'studio-1',
      8080,
      'direct',
      { status: 'ok' },
      modelsJson,
      parsePrometheusText('vllm:prompt_tokens_total 1100\nvllm:generation_tokens_total 110\n'),
      {
        usage: [
          { model: 'Qwen3-32B-A', requests: 1, prompt_tokens: 600, cached_tokens: 0, generation_tokens: 60 },
          { model: 'DeepSeek-V4.1-Pro-B', requests: 2, prompt_tokens: 500, cached_tokens: 0, generation_tokens: 50 },
        ],
        sessions: [],
      },
      null,
      null,
      false,
      null,
      t0 + 7500,
    );
    return [s1, s2, s3, s4] as const;
  }

  function expectedCostsForRows(rows: TokenTotalRow[]) {
    let totalCostUsd = 0;
    const frontier: Record<string, number> = {};
    for (const r of rows) {
      totalCostUsd += estimateTokenRowCost(r).totalCostUsd;
      for (const [fid, fcost] of Object.entries(computeRowFrontierCosts(r))) {
        frontier[fid] = (frontier[fid] ?? 0) + fcost;
      }
    }
    return { totalCostUsd, frontier };
  }

  function syntheticRow(nodeId: string, backend: EngineSnapshot['backend'], model: string, promptTokens: number, outputTokens: number): TokenTotalRow {
    return {
      key: `${nodeId}::${backend}::${model}`,
      nodeId,
      nodeName: nodeId,
      backend,
      model,
      promptTokens,
      uncachedPromptTokens: promptTokens,
      cachedTokens: 0,
      outputTokens,
      peakDecodeTps: 60,
      peakPrefillTps: 200,
      lastUpdatedTs: Date.now(),
    };
  }

  // Part 1: Exact P1-2 eviction reproducer: (100,60,40)->(110,60,-) + 501 distinct 1-token rows -> (-,60,50) -> (110,60,50)
  // Tested BOTH continuously AND across tokens.json save/reload!
  for (const withReload of [false, true]) {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), `polydash-tok-r5-p12-evict-${withReload ? 'rel' : 'mem'}-`));
    const filePath = path.join(tmpDir, 'tokens.json');
    try {
      const [s1, s2, s3, s4] = makeEvictSequence(Date.now());
      let store = new TokenStore({ filePath });
      store.observeEngine('studio-1', 'Mac Studio 1', s1);
      assert.equal(store.getLifetimeTotals().outputTokens, 100);
      store.observeEngine('studio-1', 'Mac Studio 1', s2);
      assert.equal(store.getLifetimeTotals().outputTokens, 110);

      const groundTruthRows: TokenTotalRow[] = [
        syntheticRow('studio-1', 'mlx-serve', 'Qwen3-32B-A', 600, 60),
        syntheticRow('studio-1', 'mlx-serve', 'DeepSeek-V4.1-Pro-B', 500, 50),
      ];

      for (let i = 0; i < 501; i++) {
        const model = `Other-Engine-Model-${i}`;
        store.observeEngine(
          'spark-2',
          'DGX Spark 2',
          makeEngine({
            id: `spark-2:vllm:${30000 + i}`,
            nodeId: 'spark-2',
            backend: 'vllm',
            model,
            promptIncludesCached: true,
            promptTokensTotal: 10,
            cachedTokensTotal: 0,
            outputTokensTotal: 1,
          }),
        );
        groundTruthRows.push(syntheticRow('spark-2', 'vllm', model, 10, 1));
      }
      assert.equal(store.getLifetimeTotals().outputTokens, 611);
      assert.equal(store.getLifetimeTotals().promptTokens, 6110);

      if (withReload) {
        assert.equal(await store.dispose(2000), true);
        store = new TokenStore({ filePath });
      }

      store.observeEngine('studio-1', 'Mac Studio 1', s3);
      assert.equal(
        store.getLifetimeTotals().outputTokens,
        611,
        `withReload=${withReload}: lifetime output after (-,60,50) must stay strictly 611 (never 621)`,
      );
      assert.equal(store.getLifetimeTotals().promptTokens, 6110);

      store.observeEngine('studio-1', 'Mac Studio 1', s4);
      assert.equal(
        store.getLifetimeTotals().outputTokens,
        611,
        `withReload=${withReload}: lifetime output after (110,60,50) must stay strictly 611`,
      );
      assert.equal(store.getLifetimeTotals().promptTokens, 6110);

      const expected = expectedCostsForRows(groundTruthRows);
      const actual = estimateFleetTokenCosts(store.getRows(), store.getSummary());
      assert.ok(
        Math.abs(actual.totalCostUsd - expected.totalCostUsd) < 1e-9,
        `withReload=${withReload}: matched fleet cost ${actual.totalCostUsd} must equal exact ground truth ${expected.totalCostUsd}`,
      );
      for (const fc of actual.frontierComparisons) {
        const expF = expected.frontier[fc.benchmark.id] ?? 0;
        assert.ok(
          Math.abs(fc.totalCostUsd - expF) < 1e-9,
          `withReload=${withReload}: frontier ${fc.benchmark.id} cost ${fc.totalCostUsd} must equal exact ground truth ${expF}`,
        );
      }

      await store.dispose(1000);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  }

  // Part 2: Forced eviction of the pending unattributed row itself (>500 pending rows -> archived atomic debit path)
  for (const withReload of [false, true]) {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), `polydash-tok-r5-p12-forced-${withReload ? 'rel' : 'mem'}-`));
    const filePath = path.join(tmpDir, 'tokens.json');
    try {
      const [s1, s2, s3, s4] = makeEvictSequence(Date.now());
      let store = new TokenStore({ filePath });
      store.observeEngine('studio-1', 'Mac Studio 1', s1);
      store.observeEngine('studio-1', 'Mac Studio 1', s2);
      assert.equal(store.getLifetimeTotals().outputTokens, 110);

      const groundTruthRows: TokenTotalRow[] = [
        syntheticRow('studio-1', 'mlx-serve', 'Qwen3-32B-A', 600, 60),
        syntheticRow('studio-1', 'mlx-serve', 'DeepSeek-V4.1-Pro-B', 500, 50),
      ];

      // Create 505 OTHER pending rows (each on its own backend/node with aggregate-only multi-model
      // credits, newer than studio-1's pending unattributed row) so prunePresentationRows() MUST
      // evict studio-1's pending unattributed row into archivedTotals + archivedPendingDebits!
      for (let i = 0; i < 505; i++) {
        const nodeId = `pending-node-${i}`;
        store.observeEngine(
          nodeId,
          `Pending Node ${i}`,
          makeEngine({
            id: `${nodeId}:mlx-serve:8080`,
            nodeId,
            backend: 'mlx-serve',
            model: `Pending-Multi-A-${i} (+1)`,
            models: [`Pending-Multi-A-${i}`, `Pending-Multi-B-${i}`],
            activeModels: [`Pending-Multi-A-${i}`, `Pending-Multi-B-${i}`],
            currentlyActiveModels: [`Pending-Multi-A-${i}`, `Pending-Multi-B-${i}`],
            promptIncludesCached: true,
            promptTokensTotal: 10,
            cachedTokensTotal: 0,
            outputTokensTotal: 1,
            perModelTokens: [],
          }),
        );
        groundTruthRows.push(syntheticRow(nodeId, 'mlx-serve', 'unattributed (multi-model)', 10, 1));
      }

      const expectedTotalOutput = 110 + 505; // 615
      const expectedTotalPrompt = 1100 + 505 * 10; // 6150
      assert.equal(store.getLifetimeTotals().outputTokens, expectedTotalOutput);

      // Confirm studio-1's pending unattributed row was genuinely evicted out of live rows into archivedTotals!
      const liveStudioUnattr = store
        .getRows()
        .find((r) => r.nodeId === 'studio-1' && r.model === 'unattributed (multi-model)');
      assert.equal(
        liveStudioUnattr,
        undefined,
        'studio-1 pending unattributed row MUST be evicted into archivedTotals to exercise archived atomic debit path',
      );
      const archivedBefore = store.getArchivedTotals();
      assert.ok(archivedBefore.outputTokens >= 10, `expected archived output >= 10 before debit, got ${archivedBefore.outputTokens}`);

      if (withReload) {
        assert.equal(await store.dispose(2000), true);
        store = new TokenStore({ filePath });
      }

      // Now replay (-,60,50) and (110,60,50): must atomically debit archivedTotals (and archivedPendingDebits)
      store.observeEngine('studio-1', 'Mac Studio 1', s3);
      assert.equal(
        store.getLifetimeTotals().outputTokens,
        expectedTotalOutput,
        `forced-eviction withReload=${withReload}: lifetime output must stay strictly ${expectedTotalOutput} after (-,60,50)`,
      );
      assert.equal(store.getLifetimeTotals().promptTokens, expectedTotalPrompt);
      const archivedAfter = store.getArchivedTotals();
      // The archived pending unattributed slice (-10 output, -1 row, -unattributed USD) was atomically
      // debited before DeepSeek-V4.1-Pro-B (+10 output, +1 row, +DeepSeek USD) was credited & archived
      // behind the 500 live pending rows — so archivedRowCount stays unchanged and archived USD shifts
      // by the exact pricing difference between DeepSeek-V4.1-Pro-B and unattributed (multi-model)!
      assert.equal(
        archivedAfter.archivedRowCount,
        archivedBefore.archivedRowCount,
        'archivedRowCount must reflect atomic debit of drained archived pending slice',
      );
      const expectedArchivedCostDelta =
        estimateTokenRowCost(syntheticRow('studio-1', 'mlx-serve', 'DeepSeek-V4.1-Pro-B', 100, 10)).totalCostUsd -
        estimateTokenRowCost(syntheticRow('studio-1', 'mlx-serve', 'unattributed (multi-model)', 100, 10)).totalCostUsd;
      assert.ok(
        Math.abs(
          (archivedAfter.archivedEstimatedCostUsd ?? 0) -
            (archivedBefore.archivedEstimatedCostUsd ?? 0) -
            expectedArchivedCostDelta,
        ) < 1e-9,
        'archivedEstimatedCostUsd must reflect atomic debit of archived pending unattributed cost',
      );

      store.observeEngine('studio-1', 'Mac Studio 1', s4);
      assert.equal(store.getLifetimeTotals().outputTokens, expectedTotalOutput);
      assert.equal(store.getLifetimeTotals().promptTokens, expectedTotalPrompt);

      const expected = expectedCostsForRows(groundTruthRows);
      const actual = estimateFleetTokenCosts(store.getRows(), store.getSummary());
      assert.ok(
        Math.abs(actual.totalCostUsd - expected.totalCostUsd) < 1e-9,
        `forced-eviction withReload=${withReload}: matched fleet cost ${actual.totalCostUsd} must equal exact ground truth ${expected.totalCostUsd}`,
      );
      for (const fc of actual.frontierComparisons) {
        const expF = expected.frontier[fc.benchmark.id] ?? 0;
        assert.ok(
          Math.abs(fc.totalCostUsd - expF) < 1e-9,
          `forced-eviction withReload=${withReload}: frontier ${fc.benchmark.id} cost ${fc.totalCostUsd} must equal exact ground truth ${expF}`,
        );
      }

      await store.dispose(1000);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  }
});

test('TokenStore R6 P1: joint uncached/cached reconciliation has zero clamping loss on exact reproducer, save/reload, eviction, and 343-mask growing sweep', async () => {
  const probe = new EngineProbe();
  type ParseMlxServeFn = (...args: unknown[]) => EngineSnapshot;
  const parseMlxServe = (probe as unknown as { parseMlxServe: ParseMlxServeFn }).parseMlxServe.bind(probe);

  const modelsJson = {
    data: [
      { id: 'Qwen3-32B-A', loaded: true, bytes_resident: 10_000_000_000 },
      { id: 'DeepSeek-V4.1-Pro-B', loaded: true, bytes_resident: 10_000_000_000 },
    ],
  };

  type ActiveMode = 'B-only' | 'A-only' | 'multi' | 'none';

  function makePromptCachedSnap(
    mask: number,
    engP: number,
    engC: number,
    aP: number,
    aC: number,
    bP: number,
    bC: number,
    activeMode: ActiveMode,
    ts: number,
  ): EngineSnapshot {
    const hasAgg = (mask & 1) !== 0;
    const hasA = (mask & 2) !== 0;
    const hasB = (mask & 4) !== 0;
    const prom = hasAgg
      ? parsePrometheusText(`
vllm:prompt_tokens_total ${engP}
mlx_serve:prefix_cache_tokens_total ${engC}
vllm:generation_tokens_total ${engP}
`)
      : null;
    const usage: Array<{
      model: string;
      requests: number;
      prompt_tokens: number;
      cached_tokens: number;
      generation_tokens: number;
    }> = [];
    if (hasA) {
      usage.push({
        model: 'Qwen3-32B-A',
        requests: 1,
        prompt_tokens: aP,
        cached_tokens: aC,
        generation_tokens: aP,
      });
    }
    if (hasB) {
      usage.push({
        model: 'DeepSeek-V4.1-Pro-B',
        requests: 2,
        prompt_tokens: bP,
        cached_tokens: bC,
        generation_tokens: bP,
      });
    }
    const sessions =
      activeMode === 'B-only'
        ? [{ model: 'DeepSeek-V4.1-Pro-B', phase: 'decoding', request_id: 7, generated_tokens: 0 }]
        : activeMode === 'A-only'
          ? [{ model: 'Qwen3-32B-A', phase: 'decoding', request_id: 7, generated_tokens: 0 }]
          : activeMode === 'multi'
            ? [
                { model: 'Qwen3-32B-A', phase: 'decoding', request_id: 7, generated_tokens: 0 },
                { model: 'DeepSeek-V4.1-Pro-B', phase: 'decoding', request_id: 8, generated_tokens: 0 },
              ]
            : [];
    return parseMlxServe(
      'studio-1:mlx-serve:8080',
      'studio-1',
      8080,
      'direct',
      { status: 'ok' },
      modelsJson,
      prom,
      usage.length > 0 ? { usage, sessions } : { sessions },
      null,
      null,
      false,
      null,
      ts,
    );
  }

  function makeSyntheticRow(
    nodeId: string,
    backend: EngineSnapshot['backend'],
    model: string,
    promptTokens: number,
    cachedTokens: number,
    outputTokens: number,
  ): TokenTotalRow {
    return {
      key: `${nodeId}::${backend}::${model}`,
      nodeId,
      nodeName: nodeId,
      backend,
      model,
      promptTokens,
      uncachedPromptTokens: promptTokens - cachedTokens,
      cachedTokens,
      outputTokens,
      peakDecodeTps: 60,
      peakPrefillTps: 200,
      lastUpdatedTs: Date.now(),
    };
  }

  function computeGroundTruthCosts(rows: TokenTotalRow[]) {
    let totalCostUsd = 0;
    const frontier: Record<string, number> = {};
    for (const r of rows) {
      totalCostUsd += estimateTokenRowCost(r).totalCostUsd;
      for (const [fid, fcost] of Object.entries(computeRowFrontierCosts(r))) {
        frontier[fid] = (frontier[fid] ?? 0) + fcost;
      }
    }
    return { totalCostUsd, frontier };
  }

  function assertPromptInvariant(store: TokenStore, context: string) {
    const sum = store.getSummary();
    assert.equal(
      sum.promptTokens,
      sum.uncachedPromptTokens + sum.cachedTokens,
      `${context}: summary promptTokens (${sum.promptTokens}) must equal uncached (${sum.uncachedPromptTokens}) + cached (${sum.cachedTokens})`,
    );
    for (const row of store.getRows()) {
      assert.equal(
        row.promptTokens,
        (row.uncachedPromptTokens ?? 0) + row.cachedTokens,
        `${context}: row ${row.model} prompt (${row.promptTokens}) must equal uncached (${row.uncachedPromptTokens}) + cached (${row.cachedTokens})`,
      );
    }
  }

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-r6-p1-'));
  try {
    const t0 = Date.now();

    // Reproducer 1:
    // (100/30, 60/20, 40/10) -> (110/35, -, -) [B active] -> (120/40, 70/22, -)
    // -> (130/45, 75/23, 55/22) -> (130/45, 75/23, 55/22)
    const rep1Snaps = [
      makePromptCachedSnap(7, 100, 30, 60, 20, 40, 10, 'B-only', t0),
      makePromptCachedSnap(1, 110, 35, 65, 21, 45, 14, 'B-only', t0 + 2500),
      makePromptCachedSnap(3, 120, 40, 70, 22, 50, 18, 'B-only', t0 + 5000),
      makePromptCachedSnap(7, 130, 45, 75, 23, 55, 22, 'B-only', t0 + 7500),
      makePromptCachedSnap(7, 130, 45, 75, 23, 55, 22, 'B-only', t0 + 10000),
    ];

    const rep1GroundTruth = computeGroundTruthCosts([
      makeSyntheticRow('studio-1', 'mlx-serve', 'Qwen3-32B-A', 75, 23, 75),
      makeSyntheticRow('studio-1', 'mlx-serve', 'DeepSeek-V4.1-Pro-B', 55, 22, 55),
    ]);

    // 1a. Continuous in-memory
    const memStore = new TokenStore({ filePath: path.join(tmpDir, 'rep1-mem.json') });
    const cachedSeq: number[] = [];
    const uncachedSeq: number[] = [];
    const promptSeq: number[] = [];
    for (let idx = 0; idx < rep1Snaps.length; idx++) {
      memStore.observeEngine('studio-1', 'Mac Studio 1', rep1Snaps[idx]);
      assertPromptInvariant(memStore, `rep1-mem step ${idx}`);
      const life = memStore.getLifetimeTotals();
      cachedSeq.push(life.cachedTokens);
      uncachedSeq.push(life.uncachedPromptTokens);
      promptSeq.push(life.promptTokens);
    }
    assert.deepEqual(cachedSeq, [30, 35, 40, 45, 45], 'Reproducer 1 cached totals must be 30->35->40->45->45');
    assert.deepEqual(uncachedSeq, [70, 75, 80, 85, 85], 'Reproducer 1 uncached totals must be 70->75->80->85->85');
    assert.deepEqual(promptSeq, [100, 110, 120, 130, 130], 'Reproducer 1 prompt totals must be 100->110->120->130->130');

    const byModelMem = Object.fromEntries(memStore.getRows().map((r) => [r.model, r]));
    assert.equal(byModelMem['Qwen3-32B-A']?.promptTokens, 75);
    assert.equal(byModelMem['Qwen3-32B-A']?.cachedTokens, 23);
    assert.equal(byModelMem['Qwen3-32B-A']?.uncachedPromptTokens, 52);
    assert.equal(byModelMem['DeepSeek-V4.1-Pro-B']?.promptTokens, 55);
    assert.equal(byModelMem['DeepSeek-V4.1-Pro-B']?.cachedTokens, 22);
    assert.equal(byModelMem['DeepSeek-V4.1-Pro-B']?.uncachedPromptTokens, 33);
    assert.equal(byModelMem['unattributed (multi-model)'], undefined);

    const memCost = estimateFleetTokenCosts(memStore.getRows(), memStore.getSummary());
    assert.ok(Math.abs(memCost.totalCostUsd - rep1GroundTruth.totalCostUsd) < 1e-12);
    for (const fc of memCost.frontierComparisons) {
      assert.ok(Math.abs(fc.totalCostUsd - (rep1GroundTruth.frontier[fc.benchmark.id] ?? 0)) < 1e-12);
    }
    await memStore.dispose(1000);

    // 1b. Save/reload tokens.json after EVERY step
    const reloadFile = path.join(tmpDir, 'rep1-reload.json');
    const relCachedSeq: number[] = [];
    const relUncachedSeq: number[] = [];
    for (let idx = 0; idx < rep1Snaps.length; idx++) {
      const s = new TokenStore({ filePath: reloadFile });
      s.observeEngine('studio-1', 'Mac Studio 1', rep1Snaps[idx]);
      assertPromptInvariant(s, `rep1-reload step ${idx}`);
      const life = s.getLifetimeTotals();
      relCachedSeq.push(life.cachedTokens);
      relUncachedSeq.push(life.uncachedPromptTokens);
      assert.equal(await s.dispose(2000), true);
    }
    assert.deepEqual(relCachedSeq, [30, 35, 40, 45, 45]);
    assert.deepEqual(relUncachedSeq, [70, 75, 80, 85, 85]);
    const finalRel = new TokenStore({ filePath: reloadFile });
    const relCost = estimateFleetTokenCosts(finalRel.getRows(), finalRel.getSummary());
    assert.ok(Math.abs(relCost.totalCostUsd - rep1GroundTruth.totalCostUsd) < 1e-12);
    for (const fc of relCost.frontierComparisons) {
      assert.ok(Math.abs(fc.totalCostUsd - (rep1GroundTruth.frontier[fc.benchmark.id] ?? 0)) < 1e-12);
    }
    await finalRel.dispose(1000);

    // 1c. Reproducer 1 across 501-row forced eviction (evicting BOTH pending B and pending UNATTRIBUTED) + reload
    for (const withReload of [false, true]) {
      const evFile = path.join(tmpDir, `rep1-evict-${withReload ? 'rel' : 'mem'}.json`);
      let evStore = new TokenStore({ filePath: evFile });
      evStore.observeEngine('studio-1', 'Mac Studio 1', rep1Snaps[0]); // (100/30)
      evStore.observeEngine('studio-1', 'Mac Studio 1', rep1Snaps[1]); // (110/35) [B active]
      evStore.observeEngine('studio-1', 'Mac Studio 1', rep1Snaps[2]); // (120/40, 70/22, -) -> pending B + pending UNATTRIBUTED

      const extraTruth: TokenTotalRow[] = [
        makeSyntheticRow('studio-1', 'mlx-serve', 'Qwen3-32B-A', 75, 23, 75),
        makeSyntheticRow('studio-1', 'mlx-serve', 'DeepSeek-V4.1-Pro-B', 55, 22, 55),
      ];

      // Insert 505 newer pending rows to force eviction of studio-1's pending rows into archivedTotals
      for (let i = 0; i < 505; i++) {
        const nodeId = `ev-node-${i}`;
        evStore.observeEngine(
          nodeId,
          `Ev Node ${i}`,
          makeEngine({
            id: `${nodeId}:mlx-serve:8080`,
            nodeId,
            backend: 'mlx-serve',
            model: `Pending-M-${i}`,
            models: [`Pending-M-${i}`],
            activeModels: [`Pending-M-${i}`],
            currentlyActiveModels: [`Pending-M-${i}`],
            promptIncludesCached: true,
            promptTokensTotal: 10,
            cachedTokensTotal: 2,
            outputTokensTotal: 4,
            perModelTokens: [],
          }),
        );
        extraTruth.push(makeSyntheticRow(nodeId, 'mlx-serve', `Pending-M-${i}`, 10, 2, 4));
      }

      if (withReload) {
        assert.equal(await evStore.dispose(2000), true);
        evStore = new TokenStore({ filePath: evFile });
      }

      evStore.observeEngine('studio-1', 'Mac Studio 1', rep1Snaps[3]); // (130/45, 75/23, 55/22)
      assertPromptInvariant(evStore, `rep1-evict(${withReload}) step 3`);
      evStore.observeEngine('studio-1', 'Mac Studio 1', rep1Snaps[4]); // repeated
      assertPromptInvariant(evStore, `rep1-evict(${withReload}) step 4`);

      const life = evStore.getLifetimeTotals();
      assert.equal(life.promptTokens, 130 + 505 * 10);
      assert.equal(life.cachedTokens, 45 + 505 * 2);
      assert.equal(life.uncachedPromptTokens, 85 + 505 * 8);
      assert.equal(life.outputTokens, 130 + 505 * 4);

      const expEv = computeGroundTruthCosts(extraTruth);
      const actEv = estimateFleetTokenCosts(evStore.getRows(), evStore.getSummary());
      assert.ok(
        Math.abs(actEv.totalCostUsd - expEv.totalCostUsd) < 1e-9,
        `rep1-evict(${withReload}): matched cost ${actEv.totalCostUsd} must equal ${expEv.totalCostUsd}`,
      );
      for (const fc of actEv.frontierComparisons) {
        assert.ok(
          Math.abs(fc.totalCostUsd - (expEv.frontier[fc.benchmark.id] ?? 0)) < 1e-9,
          `rep1-evict(${withReload}): frontier ${fc.benchmark.id} mismatch`,
        );
      }
      await evStore.dispose(1000);
    }

    // Reproducer 2: Exhaustive 343-mask sweep (7^3 nonempty presence masks for 3 intermediate polls)
    // Starting from (100/30, 60/20, 40/10) with A growing +5/+1 and B growing +5/+4 per poll
    // (4 polls of growth -> final (140/50, 80/24, 60/26), uncached 90).
    const rep2GroundTruth = computeGroundTruthCosts([
      makeSyntheticRow('studio-1', 'mlx-serve', 'Qwen3-32B-A', 80, 24, 80),
      makeSyntheticRow('studio-1', 'mlx-serve', 'DeepSeek-V4.1-Pro-B', 60, 26, 60),
    ]);

    for (const activeMode of ['B-only', 'A-only', 'multi', 'none'] as const) {
      let passed = 0;
      const failures: string[] = [];
      for (let m1 = 1; m1 <= 7; m1++) {
        for (let m2 = 1; m2 <= 7; m2++) {
          for (let m3 = 1; m3 <= 7; m3++) {
            const store = new TokenStore({
              filePath: path.join(tmpDir, `r2-${activeMode}-${m1}${m2}${m3}.json`),
              readOnly: true,
            });
            const baseTs = t0 + (m1 * 100 + m2 * 10 + m3) * 1000;
            store.observeEngine('studio-1', 'Mac Studio 1', makePromptCachedSnap(7, 100, 30, 60, 20, 40, 10, activeMode, baseTs));
            store.observeEngine('studio-1', 'Mac Studio 1', makePromptCachedSnap(m1, 110, 35, 65, 21, 45, 14, activeMode, baseTs + 2500));
            store.observeEngine('studio-1', 'Mac Studio 1', makePromptCachedSnap(m2, 120, 40, 70, 22, 50, 18, activeMode, baseTs + 5000));
            store.observeEngine('studio-1', 'Mac Studio 1', makePromptCachedSnap(m3, 130, 45, 75, 23, 55, 22, activeMode, baseTs + 7500));
            store.observeEngine('studio-1', 'Mac Studio 1', makePromptCachedSnap(7, 140, 50, 80, 24, 60, 26, activeMode, baseTs + 10000));

            const life = store.getLifetimeTotals();
            const byM = Object.fromEntries(store.getRows().map((r) => [r.model, r]));
            const rowA = byM['Qwen3-32B-A'];
            const rowB = byM['DeepSeek-V4.1-Pro-B'];
            const fleetCost = estimateFleetTokenCosts(store.getRows(), store.getSummary());
            const costsOk =
              Math.abs(fleetCost.totalCostUsd - rep2GroundTruth.totalCostUsd) < 1e-11 &&
              fleetCost.frontierComparisons.every(
                (fc) => Math.abs(fc.totalCostUsd - (rep2GroundTruth.frontier[fc.benchmark.id] ?? 0)) < 1e-11,
              );

            if (
              life.promptTokens === 140 &&
              life.cachedTokens === 50 &&
              life.uncachedPromptTokens === 90 &&
              life.outputTokens === 140 &&
              rowA?.promptTokens === 80 &&
              rowA?.cachedTokens === 24 &&
              rowA?.uncachedPromptTokens === 56 &&
              rowB?.promptTokens === 60 &&
              rowB?.cachedTokens === 26 &&
              rowB?.uncachedPromptTokens === 34 &&
              byM['unattributed (multi-model)'] === undefined &&
              costsOk
            ) {
              passed++;
            } else {
              failures.push(
                `mode=${activeMode} masks=(${m1},${m2},${m3}) => P=${life.promptTokens} U=${life.uncachedPromptTokens} C=${life.cachedTokens} A=${rowA?.promptTokens}/${rowA?.cachedTokens} B=${rowB?.promptTokens}/${rowB?.cachedTokens} unattr=${byM['unattributed (multi-model)']?.promptTokens ?? 'none'} costsOk=${costsOk}`,
              );
            }
          }
        }
      }
      assert.equal(
        passed,
        343,
        `343/343 masks must end at 140/90/50 for activeMode=${activeMode}; failures (${failures.length}):\n${failures.slice(0, 10).join('\n')}`,
      );
    }

    // Save/reload across tricky masks from Reproducer 2
    const trickyMasks: Array<[number, number, number]> = [
      [1, 3, 5],
      [1, 2, 4],
      [1, 2, 2],
      [1, 3, 2],
      [3, 1, 6],
    ];
    for (const [m1, m2, m3] of trickyMasks) {
      const pFile = path.join(tmpDir, `r2-persist-${m1}${m2}${m3}.json`);
      const s1 = new TokenStore({ filePath: pFile });
      s1.observeEngine('studio-1', 'Mac Studio 1', makePromptCachedSnap(7, 100, 30, 60, 20, 40, 10, 'B-only', t0));
      s1.observeEngine('studio-1', 'Mac Studio 1', makePromptCachedSnap(m1, 110, 35, 65, 21, 45, 14, 'B-only', t0 + 2500));
      s1.observeEngine('studio-1', 'Mac Studio 1', makePromptCachedSnap(m2, 120, 40, 70, 22, 50, 18, 'B-only', t0 + 5000));
      assertPromptInvariant(s1, `r2-persist(${m1},${m2},${m3}) pre-reload`);
      assert.equal(await s1.dispose(2000), true);

      const s2 = new TokenStore({ filePath: pFile });
      s2.observeEngine('studio-1', 'Mac Studio 1', makePromptCachedSnap(m3, 130, 45, 75, 23, 55, 22, 'B-only', t0 + 7500));
      s2.observeEngine('studio-1', 'Mac Studio 1', makePromptCachedSnap(7, 140, 50, 80, 24, 60, 26, 'B-only', t0 + 10000));
      assertPromptInvariant(s2, `r2-persist(${m1},${m2},${m3}) post-reload`);
      const life = s2.getLifetimeTotals();
      assert.equal(life.promptTokens, 140);
      assert.equal(life.cachedTokens, 50);
      assert.equal(life.uncachedPromptTokens, 90);
      const cost = estimateFleetTokenCosts(s2.getRows(), s2.getSummary());
      assert.ok(Math.abs(cost.totalCostUsd - rep2GroundTruth.totalCostUsd) < 1e-11);
      await s2.dispose(1000);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore R6 P2: cycling 501 aggregate-only vLLM rows merges rate-equal archivedPendingDebits slices and stabilizes tokens.json size', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-r6-p2-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  try {
    const store = new TokenStore({ filePath });
    const rowCount = 501;
    const totalPasses = 5;
    const sliceCountsPerPass: number[] = [];
    const maxSlicesPerKeyPerPass: number[] = [];
    const fileSizesPerPass: number[] = [];

    for (let pass = 1; pass <= totalPasses; pass++) {
      for (let i = 0; i < rowCount; i++) {
        const model = i % 2 === 0 ? `Qwen3-32B-Cycle-${i}` : `DeepSeek-V4.1-Pro-Cycle-${i}`;
        store.observeEngine(
          'spark-1',
          'DGX Spark 1',
          makeEngine({
            id: `spark-1:vllm:${30000 + i}`,
            nodeId: 'spark-1',
            backend: 'vllm',
            model,
            promptIncludesCached: true,
            promptTokensTotal: pass * 100,
            cachedTokensTotal: pass * 20,
            outputTokensTotal: pass * 10,
            perModelTokens: [],
          }),
        );
      }

      await store.save();
      const rawText = fs.readFileSync(filePath, 'utf8');
      const parsed = JSON.parse(rawText) as {
        archivedPendingDebits?: Record<string, Array<{ archivedRows: number }>>;
      };
      const debits = parsed.archivedPendingDebits ?? {};
      let totalSlices = 0;
      let maxPerKey = 0;
      for (const slices of Object.values(debits)) {
        totalSlices += slices.length;
        if (slices.length > maxPerKey) maxPerKey = slices.length;
      }
      sliceCountsPerPass.push(totalSlices);
      maxSlicesPerKeyPerPass.push(maxPerKey);
      fileSizesPerPass.push(Buffer.byteLength(rawText, 'utf8'));
    }

    // Pass 1 evicts 1 row (1 slice); Passes 2..5 have all 501 keys with <= 1 merged slice each!
    assert.equal(sliceCountsPerPass[0], 1);
    for (let p = 1; p < totalPasses; p++) {
      assert.equal(
        sliceCountsPerPass[p],
        rowCount,
        `pass ${p + 1}: total archivedPendingDebits slices must stabilize at ${rowCount} (got ${sliceCountsPerPass[p]})`,
      );
      assert.equal(
        maxSlicesPerKeyPerPass[p],
        1,
        `pass ${p + 1}: each source key must merge into <= 1 rate-equal slice (got ${maxSlicesPerKeyPerPass[p]})`,
      );
    }

    // Serialized tokens.json byte size must stabilize across passes 2..5 (no linear growth per pass)
    const sizePass2 = fileSizesPerPass[1];
    const sizePass5 = fileSizesPerPass[totalPasses - 1];
    assert.ok(
      Math.abs(sizePass5 - sizePass2) < sizePass2 * 0.05,
      `tokens.json size must stabilize across passes (pass2=${sizePass2}B, pass5=${sizePass5}B)`,
    );

    // Verify exact lifetime totals & matched/frontier costs after 5 passes
    const life = store.getLifetimeTotals();
    assert.equal(life.promptTokens, rowCount * totalPasses * 100);
    assert.equal(life.cachedTokens, rowCount * totalPasses * 20);
    assert.equal(life.uncachedPromptTokens, rowCount * totalPasses * 80);
    assert.equal(life.outputTokens, rowCount * totalPasses * 10);

    const truthRows: TokenTotalRow[] = [];
    for (let i = 0; i < rowCount; i++) {
      const model = i % 2 === 0 ? `Qwen3-32B-Cycle-${i}` : `DeepSeek-V4.1-Pro-Cycle-${i}`;
      truthRows.push({
        key: `spark-1::vllm::${model}`,
        nodeId: 'spark-1',
        nodeName: 'DGX Spark 1',
        backend: 'vllm',
        model,
        promptTokens: totalPasses * 100,
        uncachedPromptTokens: totalPasses * 80,
        cachedTokens: totalPasses * 20,
        outputTokens: totalPasses * 10,
        peakDecodeTps: 60,
        peakPrefillTps: 200,
        lastUpdatedTs: Date.now(),
      });
    }
    let expectedCost = 0;
    const expectedFrontier: Record<string, number> = {};
    for (const r of truthRows) {
      expectedCost += estimateTokenRowCost(r).totalCostUsd;
      for (const [fid, usd] of Object.entries(computeRowFrontierCosts(r))) {
        expectedFrontier[fid] = (expectedFrontier[fid] ?? 0) + usd;
      }
    }

    const actualCost = estimateFleetTokenCosts(store.getRows(), store.getSummary());
    assert.ok(Math.abs(actualCost.totalCostUsd - expectedCost) < 1e-8);
    for (const fc of actualCost.frontierComparisons) {
      assert.ok(Math.abs(fc.totalCostUsd - (expectedFrontier[fc.benchmark.id] ?? 0)) < 1e-8);
    }

    // Verify reload + atomic reclassification of a multi-evicted source preserves exact totals & costs
    assert.equal(await store.dispose(2000), true);
    const reloaded = new TokenStore({ filePath });
    const targetModel0 = 'Qwen3-32B-Cycle-0';
    // Engine 0 switches from aggregate-only to per-model at same cumulative counters (reclassifying
    // all 5 passes' pending credit, including the multi-pass merged archived slice!)
    reloaded.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:vllm:30000',
        nodeId: 'spark-1',
        backend: 'vllm',
        model: targetModel0,
        promptIncludesCached: true,
        promptTokensTotal: totalPasses * 100,
        cachedTokensTotal: totalPasses * 20,
        outputTokensTotal: totalPasses * 10,
        perModelTokens: [
          {
            model: targetModel0,
            promptTokens: totalPasses * 100,
            cachedTokens: totalPasses * 20,
            outputTokens: totalPasses * 10,
            active: true,
          },
        ],
      }),
    );

    const lifeAfter = reloaded.getLifetimeTotals();
    assert.equal(lifeAfter.promptTokens, rowCount * totalPasses * 100);
    assert.equal(lifeAfter.cachedTokens, rowCount * totalPasses * 20);
    assert.equal(lifeAfter.uncachedPromptTokens, rowCount * totalPasses * 80);
    assert.equal(lifeAfter.outputTokens, rowCount * totalPasses * 10);

    const costAfter = estimateFleetTokenCosts(reloaded.getRows(), reloaded.getSummary());
    assert.ok(Math.abs(costAfter.totalCostUsd - expectedCost) < 1e-8);
    for (const fc of costAfter.frontierComparisons) {
      assert.ok(Math.abs(fc.totalCostUsd - (expectedFrontier[fc.benchmark.id] ?? 0)) < 1e-8);
    }

    await reloaded.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore R7 P1-1: raw inclusive prompt baseline preserved across aggregate-absent late-arriving cached counter (zero false restart)', async () => {
  const probe = new EngineProbe();
  const parseMlxServe = (
    probe as unknown as {
      parseMlxServe: (
        id: string,
        nodeId: string,
        port: number,
        via: 'direct' | 'ssh-tunnel',
        health: Record<string, unknown> | null,
        modelsJson: Record<string, unknown> | null,
        prom: ReturnType<typeof parsePrometheusText> | null,
        metricsJson: Record<string, unknown> | null,
        proc: unknown,
        bindAddr: string | null,
        loopbackOnly: boolean,
        endpoint: string | null,
        now: number,
      ) => EngineSnapshot;
    }
  ).parseMlxServe.bind(probe);

  const modelsJson = {
    data: [{ id: 'Qwen3-32B-A', max_model_len: 32768 }],
  };

  function makeSingleModelSnap(
    aggP: number | null,
    aggC: number | null,
    aP: number | null,
    aC: number | null,
    ts: number,
  ): EngineSnapshot {
    const promLines: string[] = [];
    if (aggP !== null) {
      promLines.push(`vllm:prompt_tokens_total ${aggP}`);
      promLines.push(`vllm:generation_tokens_total ${aggP}`);
    }
    if (aggC !== null) {
      promLines.push(`mlx_serve:prefix_cache_tokens_total ${aggC}`);
    }
    const prom = promLines.length > 0 ? parsePrometheusText(promLines.join('\n')) : null;

    const usage: Array<Record<string, unknown>> = [];
    if (aP !== null) {
      const entry: Record<string, unknown> = {
        model: 'Qwen3-32B-A',
        requests: 1,
        prompt_tokens: aP,
        generation_tokens: aP,
      };
      if (aC !== null) {
        entry.cached_tokens = aC;
      }
      usage.push(entry);
    }

    return parseMlxServe(
      'studio-1:mlx-serve:8080',
      'studio-1',
      8080,
      'direct',
      { status: 'ok' },
      modelsJson,
      prom,
      {
        usage,
        sessions: [{ model: 'Qwen3-32B-A', phase: 'decoding', request_id: 1, generated_tokens: 0 }],
      },
      null,
      null,
      false,
      null,
      ts,
    );
  }

  function assertPromptInvariant(store: TokenStore, context: string) {
    const sum = store.getSummary();
    assert.equal(
      sum.promptTokens,
      sum.uncachedPromptTokens + sum.cachedTokens,
      `${context}: summary prompt (${sum.promptTokens}) !== uncached (${sum.uncachedPromptTokens}) + cached (${sum.cachedTokens})`,
    );
    for (const row of store.getRows()) {
      assert.equal(
        row.promptTokens,
        (row.uncachedPromptTokens ?? 0) + row.cachedTokens,
        `${context}: row ${row.model} prompt (${row.promptTokens}) !== uncached (${row.uncachedPromptTokens}) + cached (${row.cachedTokens})`,
      );
    }
  }

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-r7-p1-1-'));
  try {
    const t0 = Date.now();
    // Exact P1-1 reproducer:
    // Poll 1: agg=100/missing, A=100/missing
    // Poll 2: agg=absent,      A=110/50
    // Poll 3: agg=110/50,      A=110/50
    // Poll 4: repeat Poll 3
    // Poll 5: real engine restart at agg=25/10, A=25/10 -> must count +25 (+15 unc, +10 cac)
    const snaps = [
      makeSingleModelSnap(100, null, 100, null, t0),
      makeSingleModelSnap(null, null, 110, 50, t0 + 2500),
      makeSingleModelSnap(110, 50, 110, 50, t0 + 5000),
      makeSingleModelSnap(110, 50, 110, 50, t0 + 7500),
      makeSingleModelSnap(25, 10, 25, 10, t0 + 10000),
    ];

    const truthAt4: TokenTotalRow = {
      key: 'studio-1::mlx-serve::Qwen3-32B-A',
      nodeId: 'studio-1',
      nodeName: 'Mac Studio 1',
      backend: 'mlx-serve',
      model: 'Qwen3-32B-A',
      promptTokens: 110,
      uncachedPromptTokens: 60,
      cachedTokens: 50,
      outputTokens: 110,
      peakDecodeTps: 60,
      peakPrefillTps: 200,
      lastUpdatedTs: t0,
    };
    const truthAt5: TokenTotalRow = {
      ...truthAt4,
      promptTokens: 135,
      uncachedPromptTokens: 75,
      cachedTokens: 60,
      outputTokens: 135,
    };

    // 1. Continuous in-memory
    const memStore = new TokenStore({ filePath: path.join(tmpDir, 'p1-1-mem.json') });
    const promptSeq: number[] = [];
    const uncachedSeq: number[] = [];
    const cachedSeq: number[] = [];
    for (let i = 0; i < snaps.length; i++) {
      memStore.observeEngine('studio-1', 'Mac Studio 1', snaps[i]);
      assertPromptInvariant(memStore, `p1-1-mem step ${i}`);
      const life = memStore.getLifetimeTotals();
      promptSeq.push(life.promptTokens);
      uncachedSeq.push(life.uncachedPromptTokens);
      cachedSeq.push(life.cachedTokens);
      if (i === 3) {
        const exp4 = estimateTokenRowCost(truthAt4).totalCostUsd;
        const act4 = estimateFleetTokenCosts(memStore.getRows(), memStore.getSummary());
        assert.ok(Math.abs(act4.totalCostUsd - exp4) < 1e-12);
        const f4 = computeRowFrontierCosts(truthAt4);
        for (const fc of act4.frontierComparisons) {
          assert.ok(Math.abs(fc.totalCostUsd - (f4[fc.benchmark.id] ?? 0)) < 1e-12);
        }
      }
    }
    assert.deepEqual(promptSeq, [100, 110, 110, 110, 135]);
    assert.deepEqual(uncachedSeq, [100, 60, 60, 60, 75]);
    assert.deepEqual(cachedSeq, [0, 50, 50, 50, 60]);
    const act5 = estimateFleetTokenCosts(memStore.getRows(), memStore.getSummary());
    assert.ok(Math.abs(act5.totalCostUsd - estimateTokenRowCost(truthAt5).totalCostUsd) < 1e-12);
    await memStore.dispose(1000);

    // 2. Save/reload tokens.json after EVERY single poll
    const reloadFile = path.join(tmpDir, 'p1-1-reload.json');
    const relPromptSeq: number[] = [];
    const relUncachedSeq: number[] = [];
    const relCachedSeq: number[] = [];
    for (let i = 0; i < snaps.length; i++) {
      const s = new TokenStore({ filePath: reloadFile });
      s.observeEngine('studio-1', 'Mac Studio 1', snaps[i]);
      assertPromptInvariant(s, `p1-1-reload step ${i}`);
      const life = s.getLifetimeTotals();
      relPromptSeq.push(life.promptTokens);
      relUncachedSeq.push(life.uncachedPromptTokens);
      relCachedSeq.push(life.cachedTokens);
      assert.equal(await s.dispose(2000), true);
    }
    assert.deepEqual(relPromptSeq, [100, 110, 110, 110, 135]);
    assert.deepEqual(relUncachedSeq, [100, 60, 60, 60, 75]);
    assert.deepEqual(relCachedSeq, [0, 50, 50, 50, 60]);

    // 3. Variants: zero prompt growth on Poll 2 & multi-step aggregate-absent late cached
    const zeroGrowthStore = new TokenStore({
      filePath: path.join(tmpDir, 'p1-1-zero.json'),
      readOnly: true,
    });
    for (const snap of [
      makeSingleModelSnap(100, null, 100, null, t0),
      makeSingleModelSnap(null, null, 100, 50, t0 + 2500),
      makeSingleModelSnap(100, 50, 100, 50, t0 + 5000),
    ]) {
      zeroGrowthStore.observeEngine('studio-1', 'Mac Studio 1', snap);
      assertPromptInvariant(zeroGrowthStore, 'p1-1-zero');
    }
    assert.equal(zeroGrowthStore.getLifetimeTotals().promptTokens, 100);
    assert.equal(zeroGrowthStore.getLifetimeTotals().uncachedPromptTokens, 50);
    assert.equal(zeroGrowthStore.getLifetimeTotals().cachedTokens, 50);

    const multiStepStore = new TokenStore({
      filePath: path.join(tmpDir, 'p1-1-multi.json'),
      readOnly: true,
    });
    const multiSeq: number[] = [];
    for (const snap of [
      makeSingleModelSnap(100, null, 100, null, t0),
      makeSingleModelSnap(null, null, 110, 50, t0 + 2500),
      makeSingleModelSnap(null, null, 115, 80, t0 + 5000),
      makeSingleModelSnap(115, 80, 115, 80, t0 + 7500),
    ]) {
      multiStepStore.observeEngine('studio-1', 'Mac Studio 1', snap);
      assertPromptInvariant(multiStepStore, 'p1-1-multi');
      multiSeq.push(multiStepStore.getLifetimeTotals().promptTokens);
    }
    assert.deepEqual(multiSeq, [100, 110, 115, 115]);
    assert.equal(multiStepStore.getLifetimeTotals().uncachedPromptTokens, 35);
    assert.equal(multiStepStore.getLifetimeTotals().cachedTokens, 80);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore R7 P1-2: signed aggregate uncached allocation, negative delta, eviction, save/reload, and field-level cache omission matrix', async () => {
  const probe = new EngineProbe();
  const parseMlxServe = (
    probe as unknown as {
      parseMlxServe: (
        id: string,
        nodeId: string,
        port: number,
        via: 'direct' | 'ssh-tunnel',
        health: Record<string, unknown> | null,
        modelsJson: Record<string, unknown> | null,
        prom: ReturnType<typeof parsePrometheusText> | null,
        metricsJson: Record<string, unknown> | null,
        proc: unknown,
        bindAddr: string | null,
        loopbackOnly: boolean,
        endpoint: string | null,
        now: number,
      ) => EngineSnapshot;
    }
  ).parseMlxServe.bind(probe);

  const modelsJson = {
    data: [
      { id: 'Qwen3-32B-A', max_model_len: 32768 },
      { id: 'DeepSeek-V4.1-Pro-B', max_model_len: 32768 },
    ],
  };

  function makeTwoModelFieldSnap(opts: {
    aggP: number | null;
    aggC: number | null;
    aP: number | null;
    aC: number | null;
    bP: number | null;
    bC: number | null;
    activeMode?: 'A-only' | 'B-only' | 'multi' | 'none';
    ts: number;
  }): EngineSnapshot {
    const promLines: string[] = [];
    if (opts.aggP !== null) {
      promLines.push(`vllm:prompt_tokens_total ${opts.aggP}`);
      promLines.push(`vllm:generation_tokens_total ${opts.aggP}`);
    }
    if (opts.aggC !== null) {
      promLines.push(`mlx_serve:prefix_cache_tokens_total ${opts.aggC}`);
    }
    const prom = promLines.length > 0 ? parsePrometheusText(promLines.join('\n')) : null;

    const usage: Array<Record<string, unknown>> = [];
    if (opts.aP !== null) {
      const e: Record<string, unknown> = {
        model: 'Qwen3-32B-A',
        requests: 1,
        prompt_tokens: opts.aP,
        generation_tokens: opts.aP,
      };
      if (opts.aC !== null) e.cached_tokens = opts.aC;
      usage.push(e);
    }
    if (opts.bP !== null) {
      const e: Record<string, unknown> = {
        model: 'DeepSeek-V4.1-Pro-B',
        requests: 2,
        prompt_tokens: opts.bP,
        generation_tokens: opts.bP,
      };
      if (opts.bC !== null) e.cached_tokens = opts.bC;
      usage.push(e);
    }

    const mode = opts.activeMode ?? 'multi';
    const sessions =
      mode === 'A-only'
        ? [{ model: 'Qwen3-32B-A', phase: 'decoding', request_id: 1, generated_tokens: 0 }]
        : mode === 'B-only'
          ? [{ model: 'DeepSeek-V4.1-Pro-B', phase: 'decoding', request_id: 2, generated_tokens: 0 }]
          : mode === 'multi'
            ? [
                { model: 'Qwen3-32B-A', phase: 'decoding', request_id: 1, generated_tokens: 0 },
                { model: 'DeepSeek-V4.1-Pro-B', phase: 'decoding', request_id: 2, generated_tokens: 0 },
              ]
            : [];

    return parseMlxServe(
      'studio-1:mlx-serve:8080',
      'studio-1',
      8080,
      'direct',
      { status: 'ok' },
      modelsJson,
      prom,
      usage.length > 0 ? { usage, sessions } : { sessions },
      null,
      null,
      false,
      null,
      opts.ts,
    );
  }

  function makeSyntheticRow(
    nodeId: string,
    backend: EngineSnapshot['backend'],
    model: string,
    promptTokens: number,
    cachedTokens: number,
    outputTokens: number,
  ): TokenTotalRow {
    return {
      key: `${nodeId}::${backend}::${model}`,
      nodeId,
      nodeName: nodeId,
      backend,
      model,
      promptTokens,
      uncachedPromptTokens: promptTokens - cachedTokens,
      cachedTokens,
      outputTokens,
      peakDecodeTps: 60,
      peakPrefillTps: 200,
      lastUpdatedTs: Date.now(),
    };
  }

  function computeGroundTruthCosts(rows: TokenTotalRow[]) {
    let totalCostUsd = 0;
    const frontier: Record<string, number> = {};
    for (const r of rows) {
      totalCostUsd += estimateTokenRowCost(r).totalCostUsd;
      for (const [fid, fcost] of Object.entries(computeRowFrontierCosts(r))) {
        frontier[fid] = (frontier[fid] ?? 0) + fcost;
      }
    }
    return { totalCostUsd, frontier };
  }

  function assertPromptInvariant(store: TokenStore, context: string) {
    const sum = store.getSummary();
    assert.equal(
      sum.promptTokens,
      sum.uncachedPromptTokens + sum.cachedTokens,
      `${context}: summary prompt (${sum.promptTokens}) !== uncached (${sum.uncachedPromptTokens}) + cached (${sum.cachedTokens})`,
    );
    for (const row of store.getRows()) {
      assert.equal(
        row.promptTokens,
        (row.uncachedPromptTokens ?? 0) + row.cachedTokens,
        `${context}: row ${row.model} prompt (${row.promptTokens}) !== uncached (${row.uncachedPromptTokens}) + cached (${row.cachedTokens})`,
      );
    }
  }

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-r7-p1-2-'));
  try {
    const t0 = Date.now();

    // --- Part A: Exact P1-2 Reproducer (positive signedAggUDelta = +40, A=-40, B=+80) ---
    // Poll 1: agg=120/missing, A=100/missing, B=20/0
    // Poll 2: agg=210/50,      A=110/50,      B=100/0
    // Poll 3: repeat Poll 2
    const p12Snaps = [
      makeTwoModelFieldSnap({ aggP: 120, aggC: null, aP: 100, aC: null, bP: 20, bC: 0, ts: t0 }),
      makeTwoModelFieldSnap({ aggP: 210, aggC: 50, aP: 110, aC: 50, bP: 100, bC: 0, ts: t0 + 2500 }),
      makeTwoModelFieldSnap({ aggP: 210, aggC: 50, aP: 110, aC: 50, bP: 100, bC: 0, ts: t0 + 5000 }),
    ];
    const p12Truth = computeGroundTruthCosts([
      makeSyntheticRow('studio-1', 'mlx-serve', 'Qwen3-32B-A', 110, 50, 110),
      makeSyntheticRow('studio-1', 'mlx-serve', 'DeepSeek-V4.1-Pro-B', 100, 0, 100),
    ]);

    // A1. Continuous in-memory
    const p12Mem = new TokenStore({ filePath: path.join(tmpDir, 'p1-2-mem.json') });
    for (let i = 0; i < p12Snaps.length; i++) {
      p12Mem.observeEngine('studio-1', 'Mac Studio 1', p12Snaps[i]);
      assertPromptInvariant(p12Mem, `p1-2-mem step ${i}`);
    }
    const p12Life = p12Mem.getLifetimeTotals();
    assert.equal(p12Life.promptTokens, 210);
    assert.equal(p12Life.uncachedPromptTokens, 160);
    assert.equal(p12Life.cachedTokens, 50);
    assert.equal(p12Life.outputTokens, 210);
    const p12Rows = Object.fromEntries(p12Mem.getRows().map((r) => [r.model, r]));
    assert.equal(p12Rows['Qwen3-32B-A']?.promptTokens, 110);
    assert.equal(p12Rows['Qwen3-32B-A']?.uncachedPromptTokens, 60);
    assert.equal(p12Rows['Qwen3-32B-A']?.cachedTokens, 50);
    assert.equal(p12Rows['DeepSeek-V4.1-Pro-B']?.promptTokens, 100);
    assert.equal(p12Rows['DeepSeek-V4.1-Pro-B']?.uncachedPromptTokens, 100);
    assert.equal(p12Rows['DeepSeek-V4.1-Pro-B']?.cachedTokens, 0);
    assert.equal(p12Rows['unattributed (multi-model)'], undefined);
    const p12Cost = estimateFleetTokenCosts(p12Mem.getRows(), p12Mem.getSummary());
    assert.ok(Math.abs(p12Cost.totalCostUsd - p12Truth.totalCostUsd) < 1e-12);
    for (const fc of p12Cost.frontierComparisons) {
      assert.ok(Math.abs(fc.totalCostUsd - (p12Truth.frontier[fc.benchmark.id] ?? 0)) < 1e-12);
    }
    await p12Mem.dispose(1000);

    // A2. Save/reload after EVERY poll
    const p12RelFile = path.join(tmpDir, 'p1-2-reload.json');
    for (let i = 0; i < p12Snaps.length; i++) {
      const s = new TokenStore({ filePath: p12RelFile });
      s.observeEngine('studio-1', 'Mac Studio 1', p12Snaps[i]);
      assertPromptInvariant(s, `p1-2-reload step ${i}`);
      assert.equal(await s.dispose(2000), true);
    }
    const p12RelFinal = new TokenStore({ filePath: p12RelFile });
    assert.equal(p12RelFinal.getLifetimeTotals().promptTokens, 210);
    assert.equal(p12RelFinal.getLifetimeTotals().uncachedPromptTokens, 160);
    assert.equal(p12RelFinal.getLifetimeTotals().cachedTokens, 50);
    const p12RelCost = estimateFleetTokenCosts(p12RelFinal.getRows(), p12RelFinal.getSummary());
    assert.ok(Math.abs(p12RelCost.totalCostUsd - p12Truth.totalCostUsd) < 1e-12);
    for (const fc of p12RelCost.frontierComparisons) {
      assert.ok(Math.abs(fc.totalCostUsd - (p12Truth.frontier[fc.benchmark.id] ?? 0)) < 1e-12);
    }
    await p12RelFinal.dispose(1000);

    // A3. Eviction between Poll 1 and Poll 2 (in-memory AND with save/reload)
    for (const withReload of [false, true]) {
      const evFile = path.join(tmpDir, `p1-2-evict-${withReload ? 'rel' : 'mem'}.json`);
      let evStore = new TokenStore({ filePath: evFile });
      evStore.observeEngine('studio-1', 'Mac Studio 1', p12Snaps[0]);

      const extraTruth: TokenTotalRow[] = [
        makeSyntheticRow('studio-1', 'mlx-serve', 'Qwen3-32B-A', 110, 50, 110),
        makeSyntheticRow('studio-1', 'mlx-serve', 'DeepSeek-V4.1-Pro-B', 100, 0, 100),
      ];
      for (let i = 0; i < 505; i++) {
        const nodeId = `ev-r7-${i}`;
        evStore.observeEngine(
          nodeId,
          `Ev R7 ${i}`,
          makeEngine({
            id: `${nodeId}:mlx-serve:8080`,
            nodeId,
            backend: 'mlx-serve',
            model: `Evict-Model-${i}`,
            promptIncludesCached: true,
            promptTokensTotal: 10,
            cachedTokensTotal: 2,
            outputTokensTotal: 4,
            perModelTokens: [],
          }),
        );
        extraTruth.push(makeSyntheticRow(nodeId, 'mlx-serve', `Evict-Model-${i}`, 10, 2, 4));
      }

      if (withReload) {
        assert.equal(await evStore.dispose(2000), true);
        evStore = new TokenStore({ filePath: evFile });
      }

      evStore.observeEngine('studio-1', 'Mac Studio 1', p12Snaps[1]);
      assertPromptInvariant(evStore, `p1-2-evict(${withReload}) step 1`);
      evStore.observeEngine('studio-1', 'Mac Studio 1', p12Snaps[2]);
      assertPromptInvariant(evStore, `p1-2-evict(${withReload}) step 2`);

      const life = evStore.getLifetimeTotals();
      assert.equal(life.promptTokens, 210 + 505 * 10);
      assert.equal(life.uncachedPromptTokens, 160 + 505 * 8);
      assert.equal(life.cachedTokens, 50 + 505 * 2);
      assert.equal(life.outputTokens, 210 + 505 * 4);

      const expEv = computeGroundTruthCosts(extraTruth);
      const actEv = estimateFleetTokenCosts(evStore.getRows(), evStore.getSummary());
      assert.ok(
        Math.abs(actEv.totalCostUsd - expEv.totalCostUsd) < 1e-9,
        `p1-2-evict(${withReload}): matched cost ${actEv.totalCostUsd} !== ${expEv.totalCostUsd}`,
      );
      for (const fc of actEv.frontierComparisons) {
        assert.ok(
          Math.abs(fc.totalCostUsd - (expEv.frontier[fc.benchmark.id] ?? 0)) < 1e-9,
          `p1-2-evict(${withReload}): frontier ${fc.benchmark.id} mismatch`,
        );
      }
      await evStore.dispose(1000);
    }

    // --- Part B: Negative signed aggregate uncached delta case ---
    // Poll 1: agg=120/missing, A=100/missing, B=20/0
    // Poll 2: agg=130/80,      A=100/80,      B=30/0  (signedAggUDelta = 50 - 120 = -70; A=-80, B=+10)
    // Poll 3: repeat Poll 2
    const negSnaps = [
      makeTwoModelFieldSnap({ aggP: 120, aggC: null, aP: 100, aC: null, bP: 20, bC: 0, ts: t0 }),
      makeTwoModelFieldSnap({ aggP: 130, aggC: 80, aP: 100, aC: 80, bP: 30, bC: 0, ts: t0 + 2500 }),
      makeTwoModelFieldSnap({ aggP: 130, aggC: 80, aP: 100, aC: 80, bP: 30, bC: 0, ts: t0 + 5000 }),
    ];
    const negTruth = computeGroundTruthCosts([
      makeSyntheticRow('studio-1', 'mlx-serve', 'Qwen3-32B-A', 100, 80, 100),
      makeSyntheticRow('studio-1', 'mlx-serve', 'DeepSeek-V4.1-Pro-B', 30, 0, 30),
    ]);

    const negFile = path.join(tmpDir, 'p1-2-neg-reload.json');
    for (let i = 0; i < negSnaps.length; i++) {
      const s = new TokenStore({ filePath: negFile });
      s.observeEngine('studio-1', 'Mac Studio 1', negSnaps[i]);
      assertPromptInvariant(s, `p1-2-neg step ${i}`);
      assert.equal(await s.dispose(2000), true);
    }
    const negFinal = new TokenStore({ filePath: negFile });
    assert.equal(negFinal.getLifetimeTotals().promptTokens, 130);
    assert.equal(negFinal.getLifetimeTotals().uncachedPromptTokens, 50);
    assert.equal(negFinal.getLifetimeTotals().cachedTokens, 80);
    const negRows = Object.fromEntries(negFinal.getRows().map((r) => [r.model, r]));
    assert.equal(negRows['Qwen3-32B-A']?.promptTokens, 100);
    assert.equal(negRows['Qwen3-32B-A']?.uncachedPromptTokens, 20);
    assert.equal(negRows['Qwen3-32B-A']?.cachedTokens, 80);
    assert.equal(negRows['DeepSeek-V4.1-Pro-B']?.promptTokens, 30);
    assert.equal(negRows['DeepSeek-V4.1-Pro-B']?.uncachedPromptTokens, 30);
    assert.equal(negRows['DeepSeek-V4.1-Pro-B']?.cachedTokens, 0);
    const negCost = estimateFleetTokenCosts(negFinal.getRows(), negFinal.getSummary());
    assert.ok(Math.abs(negCost.totalCostUsd - negTruth.totalCostUsd) < 1e-12);
    for (const fc of negCost.frontierComparisons) {
      assert.ok(Math.abs(fc.totalCostUsd - (negTruth.frontier[fc.benchmark.id] ?? 0)) < 1e-12);
    }
    await negFinal.dispose(1000);

    // --- Part C: Exhaustive Field-Level Cache Omission + Row-Presence Matrix ---
    // Independently vary:
    // - scenario: positive signedAggUDelta (+40) vs negative signedAggUDelta (-70)
    // - Poll 1 row presence mask (1..7: agg, A, B)
    // - Poll 1 field-level `cached` presence bits (0..7: aggC, aC, bC) independent of row presence
    // - activeMode on engine-wide polls ('A-only', 'B-only', 'multi', 'none')
    // Followed by full Poll 2 and unchanged repeat Poll 3!
    const scenarios = [
      {
        name: 'pos-delta-210-50',
        p0: { aggP: 120, aggC: null as number | null, aP: 100, aC: null as number | null, bP: 20, bC: 0 as number | null },
        p1: { aggP: 210, aggC: 50, aP: 110, aC: 50, bP: 100, bC: 0 },
        exp: { P: 210, U: 160, C: 50, aP: 110, aU: 60, aC: 50, bP: 100, bU: 100, bC: 0 },
        truth: p12Truth,
      },
      {
        name: 'neg-delta-130-80',
        p0: { aggP: 120, aggC: null as number | null, aP: 100, aC: null as number | null, bP: 20, bC: 0 as number | null },
        p1: { aggP: 130, aggC: 80, aP: 100, aC: 80, bP: 30, bC: 0 },
        exp: { P: 130, U: 50, C: 80, aP: 100, aU: 20, aC: 80, bP: 30, bU: 30, bC: 0 },
        truth: negTruth,
      },
    ];

    for (const sc of scenarios) {
      for (const activeMode of ['B-only', 'A-only', 'multi', 'none'] as const) {
        let passed = 0;
        const failures: string[] = [];
        for (let rowMask = 1; rowMask <= 7; rowMask++) {
          const hasAgg = (rowMask & 1) !== 0;
          const hasA = (rowMask & 2) !== 0;
          const hasB = (rowMask & 4) !== 0;
          for (let cacheMask = 0; cacheMask <= 7; cacheMask++) {
            const aggHasC = (cacheMask & 1) !== 0;
            const aHasC = (cacheMask & 2) !== 0;
            const bHasC = (cacheMask & 4) !== 0;

            const store = new TokenStore({
              filePath: path.join(tmpDir, `mat-${sc.name}-${activeMode}-${rowMask}-${cacheMask}.json`),
              readOnly: true,
            });
            const baseTs = t0 + (rowMask * 10 + cacheMask) * 1000;

            // Poll 0: initial with missing A cached
            store.observeEngine(
              'studio-1',
              'Mac Studio 1',
              makeTwoModelFieldSnap({
                aggP: sc.p0.aggP,
                aggC: sc.p0.aggC,
                aP: sc.p0.aP,
                aC: sc.p0.aC,
                bP: sc.p0.bP,
                bC: sc.p0.bC,
                activeMode,
                ts: baseTs,
              }),
            );
            assertPromptInvariant(store, `${sc.name} ${activeMode} r=${rowMask} c=${cacheMask} p0`);

            // Poll 1: intermediate with independent row & field-level cache omissions
            store.observeEngine(
              'studio-1',
              'Mac Studio 1',
              makeTwoModelFieldSnap({
                aggP: hasAgg ? sc.p1.aggP : null,
                aggC: hasAgg && aggHasC ? sc.p1.aggC : null,
                aP: hasA ? sc.p1.aP : null,
                aC: hasA && aHasC ? sc.p1.aC : null,
                bP: hasB ? sc.p1.bP : null,
                bC: hasB && bHasC ? sc.p1.bC : null,
                activeMode,
                ts: baseTs + 2500,
              }),
            );
            assertPromptInvariant(store, `${sc.name} ${activeMode} r=${rowMask} c=${cacheMask} p1`);

            // Poll 2: full recovery
            const fullSnap = makeTwoModelFieldSnap({
              aggP: sc.p1.aggP,
              aggC: sc.p1.aggC,
              aP: sc.p1.aP,
              aC: sc.p1.aC,
              bP: sc.p1.bP,
              bC: sc.p1.bC,
              activeMode,
              ts: baseTs + 5000,
            });
            store.observeEngine('studio-1', 'Mac Studio 1', fullSnap);
            assertPromptInvariant(store, `${sc.name} ${activeMode} r=${rowMask} c=${cacheMask} p2`);

            // Poll 3: unchanged final repeat
            store.observeEngine(
              'studio-1',
              'Mac Studio 1',
              makeTwoModelFieldSnap({
                aggP: sc.p1.aggP,
                aggC: sc.p1.aggC,
                aP: sc.p1.aP,
                aC: sc.p1.aC,
                bP: sc.p1.bP,
                bC: sc.p1.bC,
                activeMode,
                ts: baseTs + 7500,
              }),
            );
            assertPromptInvariant(store, `${sc.name} ${activeMode} r=${rowMask} c=${cacheMask} p3`);

            const life = store.getLifetimeTotals();
            const byM = Object.fromEntries(store.getRows().map((r) => [r.model, r]));
            const rA = byM['Qwen3-32B-A'];
            const rB = byM['DeepSeek-V4.1-Pro-B'];
            const fleetCost = estimateFleetTokenCosts(store.getRows(), store.getSummary());
            const costsOk =
              Math.abs(fleetCost.totalCostUsd - sc.truth.totalCostUsd) < 1e-11 &&
              fleetCost.frontierComparisons.every(
                (fc) => Math.abs(fc.totalCostUsd - (sc.truth.frontier[fc.benchmark.id] ?? 0)) < 1e-11,
              );

            if (
              life.promptTokens === sc.exp.P &&
              life.uncachedPromptTokens === sc.exp.U &&
              life.cachedTokens === sc.exp.C &&
              life.outputTokens === sc.exp.P &&
              rA?.promptTokens === sc.exp.aP &&
              rA?.uncachedPromptTokens === sc.exp.aU &&
              rA?.cachedTokens === sc.exp.aC &&
              rB?.promptTokens === sc.exp.bP &&
              rB?.uncachedPromptTokens === sc.exp.bU &&
              rB?.cachedTokens === sc.exp.bC &&
              byM['unattributed (multi-model)'] === undefined &&
              costsOk
            ) {
              passed++;
            } else {
              failures.push(
                `${sc.name} mode=${activeMode} rowMask=${rowMask} cacheMask=${cacheMask} => P=${life.promptTokens} U=${life.uncachedPromptTokens} C=${life.cachedTokens} A=${rA?.promptTokens}/${rA?.uncachedPromptTokens}/${rA?.cachedTokens} B=${rB?.promptTokens}/${rB?.uncachedPromptTokens}/${rB?.cachedTokens} unattr=${byM['unattributed (multi-model)']?.promptTokens ?? 'none'} costsOk=${costsOk}`,
              );
            }
          }
        }
        assert.equal(
          passed,
          56,
          `${sc.name} (${activeMode}): all 56 field-level cache omission x row presence masks must converge; failures (${failures.length}):\n${failures.slice(0, 10).join('\n')}`,
        );
      }
    }

    // --- Part D: Save/reload after EVERY poll on tricky field-level omission cases ---
    const trickyCases = [
      { label: 'agg-cached-before-A', rowMask: 7, cacheMask: 1 },
      { label: 'B-missing-agg-cached-before-A', rowMask: 3, cacheMask: 1 },
      { label: 'agg-and-B-missing-A-late-cached', rowMask: 2, cacheMask: 2 },
      { label: 'agg-only-with-cached-B-active', rowMask: 1, cacheMask: 1 },
      { label: 'agg-only-without-cached-B-active', rowMask: 1, cacheMask: 0 },
    ];
    for (const tc of trickyCases) {
      const f = path.join(tmpDir, `tricky-${tc.label}.json`);
      const hasAgg = (tc.rowMask & 1) !== 0;
      const hasA = (tc.rowMask & 2) !== 0;
      const hasB = (tc.rowMask & 4) !== 0;
      const aggHasC = (tc.cacheMask & 1) !== 0;
      const aHasC = (tc.cacheMask & 2) !== 0;
      const bHasC = (tc.cacheMask & 4) !== 0;
      const seq = [
        makeTwoModelFieldSnap({ aggP: 120, aggC: null, aP: 100, aC: null, bP: 20, bC: 0, activeMode: 'B-only', ts: t0 }),
        makeTwoModelFieldSnap({
          aggP: hasAgg ? 210 : null,
          aggC: hasAgg && aggHasC ? 50 : null,
          aP: hasA ? 110 : null,
          aC: hasA && aHasC ? 50 : null,
          bP: hasB ? 100 : null,
          bC: hasB && bHasC ? 0 : null,
          activeMode: 'B-only',
          ts: t0 + 2500,
        }),
        makeTwoModelFieldSnap({ aggP: 210, aggC: 50, aP: 110, aC: 50, bP: 100, bC: 0, activeMode: 'B-only', ts: t0 + 5000 }),
        makeTwoModelFieldSnap({ aggP: 210, aggC: 50, aP: 110, aC: 50, bP: 100, bC: 0, activeMode: 'B-only', ts: t0 + 7500 }),
      ];
      for (let i = 0; i < seq.length; i++) {
        const s = new TokenStore({ filePath: f });
        s.observeEngine('studio-1', 'Mac Studio 1', seq[i]);
        assertPromptInvariant(s, `tricky-${tc.label} step ${i}`);
        assert.equal(await s.dispose(2000), true);
      }
      const fin = new TokenStore({ filePath: f });
      const life = fin.getLifetimeTotals();
      assert.equal(life.promptTokens, 210, `${tc.label}: prompt`);
      assert.equal(life.uncachedPromptTokens, 160, `${tc.label}: uncached`);
      assert.equal(life.cachedTokens, 50, `${tc.label}: cached`);
      const byM = Object.fromEntries(fin.getRows().map((r) => [r.model, r]));
      assert.equal(byM['Qwen3-32B-A']?.promptTokens, 110, `${tc.label}: A prompt`);
      assert.equal(byM['Qwen3-32B-A']?.cachedTokens, 50, `${tc.label}: A cached`);
      assert.equal(byM['DeepSeek-V4.1-Pro-B']?.promptTokens, 100, `${tc.label}: B prompt`);
      assert.equal(byM['unattributed (multi-model)'], undefined, `${tc.label}: no unattributed`);
      const cost = estimateFleetTokenCosts(fin.getRows(), fin.getSummary());
      assert.ok(Math.abs(cost.totalCostUsd - p12Truth.totalCostUsd) < 1e-11, `${tc.label}: cost`);
      await fin.dispose(1000);
    }

    // --- Part E: Eviction on negative signedAggUDelta + real restart + dual-model late cached ---
    for (const withReload of [false, true]) {
      const evNegFile = path.join(tmpDir, `neg-evict-${withReload ? 'rel' : 'mem'}.json`);
      let evNeg = new TokenStore({ filePath: evNegFile });
      evNeg.observeEngine('studio-1', 'Mac Studio 1', negSnaps[0]);
      const extraTruth: TokenTotalRow[] = [
        makeSyntheticRow('studio-1', 'mlx-serve', 'Qwen3-32B-A', 100 + 25, 80 + 10, 100 + 25),
        makeSyntheticRow('studio-1', 'mlx-serve', 'DeepSeek-V4.1-Pro-B', 30 + 15, 0 + 5, 30 + 15),
      ];
      for (let i = 0; i < 505; i++) {
        const nodeId = `ev-neg-${i}`;
        evNeg.observeEngine(
          nodeId,
          `Ev Neg ${i}`,
          makeEngine({
            id: `${nodeId}:mlx-serve:8080`,
            nodeId,
            backend: 'mlx-serve',
            model: `EvNeg-Model-${i}`,
            promptIncludesCached: true,
            promptTokensTotal: 10,
            cachedTokensTotal: 2,
            outputTokensTotal: 4,
            perModelTokens: [],
          }),
        );
        extraTruth.push(makeSyntheticRow(nodeId, 'mlx-serve', `EvNeg-Model-${i}`, 10, 2, 4));
      }
      if (withReload) {
        assert.equal(await evNeg.dispose(2000), true);
        evNeg = new TokenStore({ filePath: evNegFile });
      }
      evNeg.observeEngine('studio-1', 'Mac Studio 1', negSnaps[1]);
      assertPromptInvariant(evNeg, `neg-evict(${withReload}) step 1`);
      evNeg.observeEngine('studio-1', 'Mac Studio 1', negSnaps[2]);
      assertPromptInvariant(evNeg, `neg-evict(${withReload}) step 2`);
      // Real engine restart after recovery: agg=40/15, A=25/10, B=15/5
      evNeg.observeEngine(
        'studio-1',
        'Mac Studio 1',
        makeTwoModelFieldSnap({ aggP: 40, aggC: 15, aP: 25, aC: 10, bP: 15, bC: 5, ts: t0 + 10000 }),
      );
      assertPromptInvariant(evNeg, `neg-evict(${withReload}) restart`);

      const life = evNeg.getLifetimeTotals();
      assert.equal(life.promptTokens, 170 + 505 * 10);
      assert.equal(life.uncachedPromptTokens, 75 + 505 * 8);
      assert.equal(life.cachedTokens, 95 + 505 * 2);
      assert.equal(life.outputTokens, 170 + 505 * 4);
      const expEv = computeGroundTruthCosts(extraTruth);
      const actEv = estimateFleetTokenCosts(evNeg.getRows(), evNeg.getSummary());
      assert.ok(Math.abs(actEv.totalCostUsd - expEv.totalCostUsd) < 1e-9);
      for (const fc of actEv.frontierComparisons) {
        assert.ok(Math.abs(fc.totalCostUsd - (expEv.frontier[fc.benchmark.id] ?? 0)) < 1e-9);
      }
      await evNeg.dispose(1000);
    }

    // Dual-model late-arriving cached (both A and B missing cached on Poll 0, A=110/50 & B=100/15 on Poll 1)
    const dualStore = new TokenStore({ filePath: path.join(tmpDir, 'dual-late.json'), readOnly: true });
    for (const snap of [
      makeTwoModelFieldSnap({ aggP: 120, aggC: null, aP: 100, aC: null, bP: 20, bC: null, ts: t0 }),
      makeTwoModelFieldSnap({ aggP: 210, aggC: 65, aP: 110, aC: 50, bP: 100, bC: 15, ts: t0 + 2500 }),
      makeTwoModelFieldSnap({ aggP: 210, aggC: 65, aP: 110, aC: 50, bP: 100, bC: 15, ts: t0 + 5000 }),
    ]) {
      dualStore.observeEngine('studio-1', 'Mac Studio 1', snap);
      assertPromptInvariant(dualStore, 'dual-late');
    }
    const dualLife = dualStore.getLifetimeTotals();
    assert.equal(dualLife.promptTokens, 210);
    assert.equal(dualLife.uncachedPromptTokens, 145);
    assert.equal(dualLife.cachedTokens, 65);
    const dualRows = Object.fromEntries(dualStore.getRows().map((r) => [r.model, r]));
    assert.equal(dualRows['Qwen3-32B-A']?.uncachedPromptTokens, 60);
    assert.equal(dualRows['Qwen3-32B-A']?.cachedTokens, 50);
    assert.equal(dualRows['DeepSeek-V4.1-Pro-B']?.uncachedPromptTokens, 85);
    assert.equal(dualRows['DeepSeek-V4.1-Pro-B']?.cachedTokens, 15);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore R8 P1-1 & P1-2: 2-layer orthogonal prompt+cached reconciliation, cold/warm P1-1, P1-2 reload & eviction, and exhaustive 2,704-case sweeps', async () => {
  const probe = new EngineProbe();
  const parseMlxServe = (
    probe as unknown as {
      parseMlxServe: (
        id: string,
        nodeId: string,
        port: number,
        via: 'direct' | 'ssh-tunnel',
        health: Record<string, unknown> | null,
        modelsJson: Record<string, unknown> | null,
        prom: ReturnType<typeof parsePrometheusText> | null,
        metricsJson: Record<string, unknown> | null,
        proc: unknown,
        bindAddr: string | null,
        loopbackOnly: boolean,
        endpoint: string | null,
        now: number,
      ) => EngineSnapshot;
    }
  ).parseMlxServe.bind(probe);

  const modelsJson = {
    data: [
      { id: 'Qwen3-32B-A', max_model_len: 32768 },
      { id: 'DeepSeek-V4.1-Pro-B', max_model_len: 32768 },
    ],
  };

  type ActiveMode = 'none' | 'A-only' | 'B-only' | 'multi';

  function makeFieldSnap(opts: {
    aggP: number | null;
    aggC: number | null;
    aP: number | null;
    aC: number | null;
    bP: number | null;
    bC: number | null;
    activeMode: ActiveMode;
    ts: number;
  }): EngineSnapshot {
    const promLines: string[] = [];
    if (opts.aggP !== null) {
      promLines.push(`vllm:prompt_tokens_total ${opts.aggP}`);
      promLines.push(`vllm:generation_tokens_total ${opts.aggP}`);
    }
    if (opts.aggC !== null) {
      promLines.push(`mlx_serve:prefix_cache_tokens_total ${opts.aggC}`);
    }
    const prom = promLines.length > 0 ? parsePrometheusText(promLines.join('\n')) : null;

    const usage: Array<Record<string, unknown>> = [];
    if (opts.aP !== null) {
      const e: Record<string, unknown> = {
        model: 'Qwen3-32B-A',
        requests: 1,
        prompt_tokens: opts.aP,
        generation_tokens: opts.aP,
      };
      if (opts.aC !== null) e.cached_tokens = opts.aC;
      usage.push(e);
    }
    if (opts.bP !== null) {
      const e: Record<string, unknown> = {
        model: 'DeepSeek-V4.1-Pro-B',
        requests: 2,
        prompt_tokens: opts.bP,
        generation_tokens: opts.bP,
      };
      if (opts.bC !== null) e.cached_tokens = opts.bC;
      usage.push(e);
    }

    const sessions =
      opts.activeMode === 'A-only'
        ? [{ model: 'Qwen3-32B-A', phase: 'decoding', request_id: 1, generated_tokens: 0 }]
        : opts.activeMode === 'B-only'
          ? [{ model: 'DeepSeek-V4.1-Pro-B', phase: 'decoding', request_id: 2, generated_tokens: 0 }]
          : opts.activeMode === 'multi'
            ? [
                { model: 'Qwen3-32B-A', phase: 'decoding', request_id: 1, generated_tokens: 0 },
                { model: 'DeepSeek-V4.1-Pro-B', phase: 'decoding', request_id: 2, generated_tokens: 0 },
              ]
            : [];

    return parseMlxServe(
      'studio-1:mlx-serve:8080',
      'studio-1',
      8080,
      'direct',
      { status: 'ok' },
      modelsJson,
      prom,
      usage.length > 0 ? { usage, sessions } : { sessions },
      null,
      null,
      false,
      null,
      opts.ts,
    );
  }

  function makeSyntheticRow(
    nodeId: string,
    backend: EngineSnapshot['backend'],
    model: string,
    promptTokens: number,
    cachedTokens: number,
    outputTokens: number,
  ): TokenTotalRow {
    return {
      key: `${nodeId}::${backend}::${model}`,
      nodeId,
      nodeName: nodeId,
      backend,
      model,
      promptTokens,
      uncachedPromptTokens: promptTokens - cachedTokens,
      cachedTokens,
      outputTokens,
      peakDecodeTps: 60,
      peakPrefillTps: 200,
      lastUpdatedTs: Date.now(),
    };
  }

  function computeGroundTruthCosts(rows: TokenTotalRow[]) {
    let totalCostUsd = 0;
    const frontier: Record<string, number> = {};
    for (const r of rows) {
      totalCostUsd += estimateTokenRowCost(r).totalCostUsd;
      for (const [fid, fcost] of Object.entries(computeRowFrontierCosts(r))) {
        frontier[fid] = (frontier[fid] ?? 0) + fcost;
      }
    }
    return { totalCostUsd, frontier };
  }

  function assertPromptInvariants(store: TokenStore, context: string) {
    const sum = store.getSummary();
    assert.equal(
      sum.promptTokens,
      sum.uncachedPromptTokens + sum.cachedTokens,
      `${context}: summary prompt (${sum.promptTokens}) !== uncached (${sum.uncachedPromptTokens}) + cached (${sum.cachedTokens})`,
    );
    assert.ok(sum.uncachedPromptTokens >= 0, `${context}: summary uncached < 0`);
    assert.ok(sum.cachedTokens >= 0 && sum.cachedTokens <= sum.promptTokens, `${context}: summary cached out of range`);
    for (const row of store.getRows()) {
      assert.ok(
        row.cachedTokens >= 0 && row.cachedTokens <= row.promptTokens,
        `${context}: row ${row.model} cached (${row.cachedTokens}) > prompt (${row.promptTokens})`,
      );
      assert.equal(
        row.promptTokens,
        (row.uncachedPromptTokens ?? 0) + row.cachedTokens,
        `${context}: row ${row.model} prompt (${row.promptTokens}) !== uncached (${row.uncachedPromptTokens}) + cached (${row.cachedTokens})`,
      );
    }
  }

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-r8-2layer-'));
  try {
    const t0 = Date.now();

    // --- Part 1: Exact R8 P1-1 Reproducer (Cold & Warm starts, continuous & per-poll reload) ---
    // A-only: (100/30, -) -> (-, 100/-) -> (100/30, 100/30) -> repeat -> genuine restart (25/10, 25/10)
    for (const warmStart of [false, true]) {
      const seq: EngineSnapshot[] = [];
      let stepTs = t0;
      if (warmStart) {
        seq.push(makeFieldSnap({ aggP: 50, aggC: 10, aP: 50, aC: 10, bP: null, bC: null, activeMode: 'A-only', ts: stepTs }));
        stepTs += 2500;
      }
      seq.push(
        makeFieldSnap({ aggP: 100, aggC: 30, aP: null, aC: null, bP: null, bC: null, activeMode: 'A-only', ts: stepTs }),
        makeFieldSnap({ aggP: null, aggC: null, aP: 100, aC: null, bP: null, bC: null, activeMode: 'A-only', ts: stepTs + 2500 }),
        makeFieldSnap({ aggP: 100, aggC: 30, aP: 100, aC: 30, bP: null, bC: null, activeMode: 'A-only', ts: stepTs + 5000 }),
        makeFieldSnap({ aggP: 100, aggC: 30, aP: 100, aC: 30, bP: null, bC: null, activeMode: 'A-only', ts: stepTs + 7500 }),
        makeFieldSnap({ aggP: 25, aggC: 10, aP: 25, aC: 10, bP: null, bC: null, activeMode: 'A-only', ts: stepTs + 10000 }),
      );

      const expectedPrompts = warmStart ? [50, 100, 100, 100, 100, 125] : [100, 100, 100, 100, 125];
      const expectedCached = warmStart ? [10, 30, 30, 30, 30, 40] : [30, 30, 30, 30, 40];
      const expectedUncached = warmStart ? [40, 70, 70, 70, 70, 85] : [70, 70, 70, 70, 85];

      for (const reloadEachPoll of [false, true]) {
        const f = path.join(tmpDir, `p11-${warmStart ? 'warm' : 'cold'}-${reloadEachPoll ? 'rel' : 'mem'}.json`);
        let store = new TokenStore({ filePath: f });
        const prompts: number[] = [];
        const cacheds: number[] = [];
        const uncacheds: number[] = [];

        for (let i = 0; i < seq.length; i++) {
          if (reloadEachPoll && i > 0) {
            store = new TokenStore({ filePath: f });
          }
          store.observeEngine('studio-1', 'Mac Studio 1', seq[i]);
          assertPromptInvariants(store, `p11(${warmStart},${reloadEachPoll}) step ${i}`);
          const life = store.getLifetimeTotals();
          prompts.push(life.promptTokens);
          cacheds.push(life.cachedTokens);
          uncacheds.push(life.uncachedPromptTokens);
          if (reloadEachPoll) {
            assert.equal(await store.dispose(2000), true);
          }
        }
        if (!reloadEachPoll) {
          assert.equal(await store.dispose(2000), true);
        }

        assert.deepEqual(prompts, expectedPrompts, `P1-1 warm=${warmStart} reload=${reloadEachPoll} prompt`);
        assert.deepEqual(cacheds, expectedCached, `P1-1 warm=${warmStart} reload=${reloadEachPoll} cached`);
        assert.deepEqual(uncacheds, expectedUncached, `P1-1 warm=${warmStart} reload=${reloadEachPoll} uncached`);

        const checkStore = new TokenStore({ filePath: f });
        const rows = checkStore.getRows();
        assert.equal(rows.length, 1);
        assert.equal(rows[0].model, 'Qwen3-32B-A');
        assert.equal(rows[0].promptTokens, 125);
        assert.equal(rows[0].cachedTokens, 40);
        assert.equal(rows[0].uncachedPromptTokens, 85);
        await checkStore.dispose(1000);
      }
    }

    // --- Part 2: Exact R8 P1-2 Reproducer (continuous, per-poll reload, and forced eviction) ---
    // Multi-active (agg, A, B):
    // (120/-, 100/-, 20/0) -> (150/50, -, -) -> (150/-, 110/-, 40/-) -> (150/50, 110/50, 40/0) -> repeat
    const p12Seq = [
      makeFieldSnap({ aggP: 120, aggC: null, aP: 100, aC: null, bP: 20, bC: 0, activeMode: 'multi', ts: t0 }),
      makeFieldSnap({ aggP: 150, aggC: 50, aP: null, aC: null, bP: null, bC: null, activeMode: 'multi', ts: t0 + 2500 }),
      makeFieldSnap({ aggP: 150, aggC: null, aP: 110, aC: null, bP: 40, bC: null, activeMode: 'multi', ts: t0 + 5000 }),
      makeFieldSnap({ aggP: 150, aggC: 50, aP: 110, aC: 50, bP: 40, bC: 0, activeMode: 'multi', ts: t0 + 7500 }),
      makeFieldSnap({ aggP: 150, aggC: 50, aP: 110, aC: 50, bP: 40, bC: 0, activeMode: 'multi', ts: t0 + 10000 }),
    ];
    const p12Truth = computeGroundTruthCosts([
      makeSyntheticRow('studio-1', 'mlx-serve', 'Qwen3-32B-A', 110, 50, 110),
      makeSyntheticRow('studio-1', 'mlx-serve', 'DeepSeek-V4.1-Pro-B', 40, 0, 40),
    ]);

    for (const reloadEachPoll of [false, true]) {
      const f = path.join(tmpDir, `p12-${reloadEachPoll ? 'rel' : 'mem'}.json`);
      let store = new TokenStore({ filePath: f });
      const prompts: number[] = [];
      const cacheds: number[] = [];
      const uncacheds: number[] = [];

      for (let i = 0; i < p12Seq.length; i++) {
        if (reloadEachPoll && i > 0) {
          store = new TokenStore({ filePath: f });
        }
        store.observeEngine('studio-1', 'Mac Studio 1', p12Seq[i]);
        assertPromptInvariants(store, `p12(${reloadEachPoll}) step ${i}`);
        const life = store.getLifetimeTotals();
        prompts.push(life.promptTokens);
        cacheds.push(life.cachedTokens);
        uncacheds.push(life.uncachedPromptTokens);
        if (reloadEachPoll) {
          assert.equal(await store.dispose(2000), true);
        }
      }
      if (!reloadEachPoll) {
        assert.equal(await store.dispose(2000), true);
      }

      assert.deepEqual(prompts, [120, 150, 150, 150, 150], `P1-2 reload=${reloadEachPoll} prompt`);
      assert.deepEqual(cacheds, [0, 50, 50, 50, 50], `P1-2 reload=${reloadEachPoll} cached must stay monotonic 0->50->50->50->50`);
      assert.deepEqual(uncacheds, [120, 100, 100, 100, 100], `P1-2 reload=${reloadEachPoll} uncached`);

      const fin = new TokenStore({ filePath: f });
      const byM = Object.fromEntries(fin.getRows().map((r) => [r.model, r]));
      assert.equal(byM['Qwen3-32B-A']?.promptTokens, 110);
      assert.equal(byM['Qwen3-32B-A']?.uncachedPromptTokens, 60);
      assert.equal(byM['Qwen3-32B-A']?.cachedTokens, 50);
      assert.equal(byM['DeepSeek-V4.1-Pro-B']?.promptTokens, 40);
      assert.equal(byM['DeepSeek-V4.1-Pro-B']?.uncachedPromptTokens, 40);
      assert.equal(byM['DeepSeek-V4.1-Pro-B']?.cachedTokens, 0);
      assert.equal(byM['unattributed (multi-model)'], undefined);
      const cost = estimateFleetTokenCosts(fin.getRows(), fin.getSummary());
      assert.ok(Math.abs(cost.totalCostUsd - p12Truth.totalCostUsd) < 1e-12);
      for (const fc of cost.frontierComparisons) {
        assert.ok(Math.abs(fc.totalCostUsd - (p12Truth.frontier[fc.benchmark.id] ?? 0)) < 1e-12);
      }
      await fin.dispose(1000);
    }

    // Forced 501-row eviction between Poll 2 (pending unattr + deferredCached) and Poll 3 (prompt transfer while cached absent)
    for (const withReload of [false, true]) {
      const f = path.join(tmpDir, `p12-evict-${withReload ? 'rel' : 'mem'}.json`);
      let store = new TokenStore({ filePath: f });
      store.observeEngine('studio-1', 'Mac Studio 1', p12Seq[0]);
      store.observeEngine('studio-1', 'Mac Studio 1', p12Seq[1]);

      const extraTruth: TokenTotalRow[] = [
        makeSyntheticRow('studio-1', 'mlx-serve', 'Qwen3-32B-A', 110, 50, 110),
        makeSyntheticRow('studio-1', 'mlx-serve', 'DeepSeek-V4.1-Pro-B', 40, 0, 40),
      ];
      for (let i = 0; i < 505; i++) {
        const nodeId = `ev-r8-${i}`;
        store.observeEngine(
          nodeId,
          `Ev R8 ${i}`,
          makeEngine({
            id: `${nodeId}:mlx-serve:8080`,
            nodeId,
            backend: 'mlx-serve',
            model: `EvR8-Model-${i}`,
            promptIncludesCached: true,
            promptTokensTotal: 10,
            cachedTokensTotal: 2,
            outputTokensTotal: 4,
            perModelTokens: [],
          }),
        );
        extraTruth.push(makeSyntheticRow(nodeId, 'mlx-serve', `EvR8-Model-${i}`, 10, 2, 4));
      }

      if (withReload) {
        assert.equal(await store.dispose(2000), true);
        store = new TokenStore({ filePath: f });
      }

      store.observeEngine('studio-1', 'Mac Studio 1', p12Seq[2]);
      assertPromptInvariants(store, `p12-evict(${withReload}) step 2`);
      if (withReload) {
        assert.equal(await store.dispose(2000), true);
        store = new TokenStore({ filePath: f });
      }
      store.observeEngine('studio-1', 'Mac Studio 1', p12Seq[3]);
      assertPromptInvariants(store, `p12-evict(${withReload}) step 3`);
      store.observeEngine('studio-1', 'Mac Studio 1', p12Seq[4]);
      assertPromptInvariants(store, `p12-evict(${withReload}) step 4`);

      const life = store.getLifetimeTotals();
      assert.equal(life.promptTokens, 150 + 505 * 10);
      assert.equal(life.cachedTokens, 50 + 505 * 2);
      assert.equal(life.uncachedPromptTokens, 100 + 505 * 8);
      assert.equal(life.outputTokens, 150 + 505 * 4);

      const expEv = computeGroundTruthCosts(extraTruth);
      const actEv = estimateFleetTokenCosts(store.getRows(), store.getSummary());
      assert.ok(
        Math.abs(actEv.totalCostUsd - expEv.totalCostUsd) < 1e-9,
        `p12-evict(${withReload}): matched cost ${actEv.totalCostUsd} !== ${expEv.totalCostUsd}`,
      );
      for (const fc of actEv.frontierComparisons) {
        assert.ok(
          Math.abs(fc.totalCostUsd - (expEv.frontier[fc.benchmark.id] ?? 0)) < 1e-9,
          `p12-evict(${withReload}): frontier ${fc.benchmark.id} mismatch`,
        );
      }
      await store.dispose(1000);
    }

    // --- Part 3: Exhaustive 2,704-case two-poll mask sweep ---
    // Each entity in (agg, A, B) has 3 states: 0=absent, 1=prompt-only, 2=prompt+cached.
    // Nonempty combinations = 3^3 - 1 = 26 per intermediate poll -> 26 * 26 * 4 active modes = 2,704 runs!
    const sweepScenarios = [
      {
        name: 'r7-2704-single-cached',
        p1: { aggP: 120, aggC: null as number | null, aP: 100, aC: null as number | null, bP: 20, bC: 0 as number | null },
        p2: { aggP: 150, aggC: 50, aP: 110, aC: 50, bP: 40, bC: 0 },
        p3: { aggP: 210, aggC: 50, aP: 110, aC: 50, bP: 100, bC: 0 },
      },
      {
        name: 'r8-2704-dual-growing-cached',
        p1: { aggP: 120, aggC: null as number | null, aP: 100, aC: null as number | null, bP: 20, bC: 0 as number | null },
        p2: { aggP: 150, aggC: 50, aP: 110, aC: 40, bP: 40, bC: 10 },
        p3: { aggP: 210, aggC: 80, aP: 110, aC: 50, bP: 100, bC: 30 },
      },
    ];

    function decodeTriplet(code: number): [number, number, number] {
      const aggMode = code % 3;
      const aMode = Math.floor(code / 3) % 3;
      const bMode = Math.floor(code / 9) % 3;
      return [aggMode, aMode, bMode];
    }

    function applyTriplet(
      gt: { aggP: number; aggC: number; aP: number; aC: number; bP: number; bC: number },
      code: number,
      activeMode: ActiveMode,
      ts: number,
    ): EngineSnapshot {
      const [aggM, aM, bM] = decodeTriplet(code);
      return makeFieldSnap({
        aggP: aggM >= 1 ? gt.aggP : null,
        aggC: aggM === 2 ? gt.aggC : null,
        aP: aM >= 1 ? gt.aP : null,
        aC: aM === 2 ? gt.aC : null,
        bP: bM >= 1 ? gt.bP : null,
        bC: bM === 2 ? gt.bC : null,
        activeMode,
        ts,
      });
    }

    for (const sc of sweepScenarios) {
      const truth = computeGroundTruthCosts([
        makeSyntheticRow('studio-1', 'mlx-serve', 'Qwen3-32B-A', sc.p3.aP, sc.p3.aC, sc.p3.aP),
        makeSyntheticRow('studio-1', 'mlx-serve', 'DeepSeek-V4.1-Pro-B', sc.p3.bP, sc.p3.bC, sc.p3.bP),
      ]);
      let passed = 0;
      const failures: string[] = [];

      for (const activeMode of ['none', 'A-only', 'B-only', 'multi'] as const) {
        for (let m2 = 1; m2 <= 26; m2++) {
          for (let m3 = 1; m3 <= 26; m3++) {
            const store = new TokenStore({
              filePath: path.join(tmpDir, `sw-${sc.name}-${activeMode}-${m2}-${m3}.json`),
              readOnly: true,
            });
            const baseTs = t0 + (m2 * 30 + m3) * 1000;
            // Poll 1: start
            store.observeEngine(
              'studio-1',
              'Mac Studio 1',
              makeFieldSnap({
                aggP: sc.p1.aggP,
                aggC: sc.p1.aggC,
                aP: sc.p1.aP,
                aC: sc.p1.aC,
                bP: sc.p1.bP,
                bC: sc.p1.bC,
                activeMode,
                ts: baseTs,
              }),
            );
            assertPromptInvariants(store, `${sc.name} ${activeMode} (${m2},${m3}) p1`);

            // Poll 2 & Poll 3: independently masked across all 26 nonempty triplets
            store.observeEngine('studio-1', 'Mac Studio 1', applyTriplet(sc.p2, m2, activeMode, baseTs + 2500));
            assertPromptInvariants(store, `${sc.name} ${activeMode} (${m2},${m3}) p2`);

            store.observeEngine('studio-1', 'Mac Studio 1', applyTriplet(sc.p3, m3, activeMode, baseTs + 5000));
            assertPromptInvariants(store, `${sc.name} ${activeMode} (${m2},${m3}) p3`);

            // Polls 4 & 5: full recovery twice
            store.observeEngine('studio-1', 'Mac Studio 1', applyTriplet(sc.p3, 26, activeMode, baseTs + 7500));
            assertPromptInvariants(store, `${sc.name} ${activeMode} (${m2},${m3}) p4`);

            store.observeEngine('studio-1', 'Mac Studio 1', applyTriplet(sc.p3, 26, activeMode, baseTs + 10000));
            assertPromptInvariants(store, `${sc.name} ${activeMode} (${m2},${m3}) p5`);

            const life = store.getLifetimeTotals();
            const byM = Object.fromEntries(store.getRows().map((r) => [r.model, r]));
            const rA = byM['Qwen3-32B-A'];
            const rB = byM['DeepSeek-V4.1-Pro-B'];
            const fleetCost = estimateFleetTokenCosts(store.getRows(), store.getSummary());
            const costsOk =
              Math.abs(fleetCost.totalCostUsd - truth.totalCostUsd) < 1e-11 &&
              fleetCost.frontierComparisons.every(
                (fc) => Math.abs(fc.totalCostUsd - (truth.frontier[fc.benchmark.id] ?? 0)) < 1e-11,
              );

            if (
              life.promptTokens === sc.p3.aggP &&
              life.cachedTokens === sc.p3.aggC &&
              life.uncachedPromptTokens === sc.p3.aggP - sc.p3.aggC &&
              life.outputTokens === sc.p3.aggP &&
              rA?.promptTokens === sc.p3.aP &&
              rA?.cachedTokens === sc.p3.aC &&
              rA?.uncachedPromptTokens === sc.p3.aP - sc.p3.aC &&
              rB?.promptTokens === sc.p3.bP &&
              rB?.cachedTokens === sc.p3.bC &&
              rB?.uncachedPromptTokens === sc.p3.bP - sc.p3.bC &&
              byM['unattributed (multi-model)'] === undefined &&
              costsOk
            ) {
              passed++;
            } else {
              failures.push(
                `${sc.name} mode=${activeMode} m2=${JSON.stringify(decodeTriplet(m2))} m3=${JSON.stringify(decodeTriplet(m3))} => P=${life.promptTokens} U=${life.uncachedPromptTokens} C=${life.cachedTokens} A=${rA?.promptTokens}/${rA?.cachedTokens} B=${rB?.promptTokens}/${rB?.cachedTokens} unattr=${byM['unattributed (multi-model)']?.promptTokens ?? 'none'} costsOk=${costsOk}`,
              );
            }
          }
        }
      }

      assert.equal(
        passed,
        2704,
        `${sc.name}: all 2,704/2,704 cases must converge with 0 overcounts & 0 model errors; failures (${failures.length}):\n${failures.slice(0, 10).join('\n')}`,
      );
    }

    // --- Part 4: Per-poll save/reload across tricky 2-poll spill cases (`pending.prompt === 0 && pending.cached > 0` + `deferredCached > 0`) ---
    for (const activeMode of ['B-only', 'A-only', 'multi', 'none'] as const) {
      const f = path.join(tmpDir, `spill-reload-${activeMode}.json`);
      const seq = [
        makeFieldSnap({ aggP: 120, aggC: null, aP: 100, aC: null, bP: 20, bC: 0, activeMode, ts: t0 }),
        makeFieldSnap({ aggP: 150, aggC: 50, aP: null, aC: null, bP: null, bC: null, activeMode, ts: t0 + 2500 }),
        makeFieldSnap({ aggP: null, aggC: null, aP: 110, aC: null, bP: 40, bC: null, activeMode, ts: t0 + 5000 }),
        makeFieldSnap({ aggP: 210, aggC: 50, aP: 110, aC: 50, bP: 100, bC: 0, activeMode, ts: t0 + 7500 }),
        makeFieldSnap({ aggP: 210, aggC: 50, aP: 110, aC: 50, bP: 100, bC: 0, activeMode, ts: t0 + 10000 }),
      ];
      for (let i = 0; i < seq.length; i++) {
        const s = new TokenStore({ filePath: f });
        s.observeEngine('studio-1', 'Mac Studio 1', seq[i]);
        assertPromptInvariants(s, `spill-reload(${activeMode}) step ${i}`);
        assert.equal(await s.dispose(2000), true);
      }
      const fin = new TokenStore({ filePath: f });
      const life = fin.getLifetimeTotals();
      assert.equal(life.promptTokens, 210, `spill-reload(${activeMode}): prompt`);
      assert.equal(life.cachedTokens, 50, `spill-reload(${activeMode}): cached`);
      assert.equal(life.uncachedPromptTokens, 160, `spill-reload(${activeMode}): uncached`);
      const byM = Object.fromEntries(fin.getRows().map((r) => [r.model, r]));
      assert.equal(byM['Qwen3-32B-A']?.promptTokens, 110);
      assert.equal(byM['Qwen3-32B-A']?.cachedTokens, 50);
      assert.equal(byM['DeepSeek-V4.1-Pro-B']?.promptTokens, 100);
      assert.equal(byM['DeepSeek-V4.1-Pro-B']?.cachedTokens, 0);
      assert.equal(byM['unattributed (multi-model)'], undefined);
      await fin.dispose(1000);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore R8 P1-3: runtime-family baseline continuity across vllm <-> kaillm flips, reload, restarts, and incompatible backend replacement', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-r8-p13-'));
  try {
    // 1. Exact reproducer: kaillm (100/30/25) -> vllm (100/30/25) -> kaillm (100/30/25)
    //    Tested with shared probe engine ID (`spark-1:8000`) AND backend-embedded IDs (`spark-1:kaillm:8000` <-> `spark-1:vllm:8000`)
    //    AND both continuous and across save/reload!
    for (const embeddedId of [false, true]) {
      for (const reloadEachPoll of [false, true]) {
        const f = path.join(tmpDir, `flip-${embeddedId ? 'emb' : 'shared'}-${reloadEachPoll ? 'rel' : 'mem'}.json`);
        const idFor = (backend: 'kaillm' | 'vllm') =>
          embeddedId ? `spark-1:${backend}:8000` : 'spark-1:8000';

        const seq: EngineSnapshot[] = [
          makeEngine({
            id: idFor('kaillm'),
            nodeId: 'spark-1',
            port: 8000,
            backend: 'kaillm',
            model: 'Qwen3-32B-CustomAlias',
            promptIncludesCached: true,
            promptTokensTotal: 100,
            cachedTokensTotal: 30,
            outputTokensTotal: 25,
            perModelTokens: [],
          }),
          makeEngine({
            id: idFor('vllm'),
            nodeId: 'spark-1',
            port: 8000,
            backend: 'vllm',
            model: 'Qwen3-32B-CustomAlias',
            promptIncludesCached: true,
            promptTokensTotal: 100,
            cachedTokensTotal: 30,
            outputTokensTotal: 25,
            perModelTokens: [],
          }),
          makeEngine({
            id: idFor('kaillm'),
            nodeId: 'spark-1',
            port: 8000,
            backend: 'kaillm',
            model: 'Qwen3-32B-CustomAlias',
            promptIncludesCached: true,
            promptTokensTotal: 100,
            cachedTokensTotal: 30,
            outputTokensTotal: 25,
            perModelTokens: [],
          }),
        ];

        let store = new TokenStore({ filePath: f });
        for (let i = 0; i < seq.length; i++) {
          if (reloadEachPoll && i > 0) {
            store = new TokenStore({ filePath: f });
          }
          store.observeEngine('spark-1', 'DGX Spark 1', seq[i]);
          const life = store.getLifetimeTotals();
          assert.equal(life.promptTokens, 100, `step ${i}: prompt must stay 100 (NOT 200)`);
          assert.equal(life.cachedTokens, 30, `step ${i}: cached must stay 30 (NOT 60)`);
          assert.equal(life.uncachedPromptTokens, 70, `step ${i}: uncached must stay 70`);
          assert.equal(life.outputTokens, 25, `step ${i}: output must stay 25 (NOT 50)`);
          if (reloadEachPoll) {
            assert.equal(await store.dispose(2000), true);
          }
        }

        // Verify no ghost 0-token vllm row was created during the metadata flap
        if (reloadEachPoll) {
          store = new TokenStore({ filePath: f });
        }
        assert.equal(store.getRows().length, 1, 'metadata-only flip must not create a ghost 0-token row');
        assert.equal(store.getRows()[0].backend, 'kaillm');

        // Genuine counter restart (100 -> 10, 30 -> 4, 25 -> 5) must STILL count +10/+4/+5!
        store.observeEngine(
          'spark-1',
          'DGX Spark 1',
          makeEngine({
            id: idFor('kaillm'),
            nodeId: 'spark-1',
            port: 8000,
            backend: 'kaillm',
            model: 'Qwen3-32B-CustomAlias',
            promptIncludesCached: true,
            promptTokensTotal: 10,
            cachedTokensTotal: 4,
            outputTokensTotal: 5,
            perModelTokens: [],
          }),
        );
        const afterRestart = store.getLifetimeTotals();
        assert.equal(afterRestart.promptTokens, 110, 'real restart 100->10 must add +10 -> 110');
        assert.equal(afterRestart.cachedTokens, 34, 'real restart 30->4 must add +4 -> 34');
        assert.equal(afterRestart.outputTokens, 30, 'real restart 25->5 must add +5 -> 30');

        // Incompatible backend replacement on the same port (e.g. sglang) must count as a fresh server
        store.observeEngine(
          'spark-1',
          'DGX Spark 1',
          makeEngine({
            id: 'spark-1:8000',
            nodeId: 'spark-1',
            port: 8000,
            backend: 'sglang',
            model: 'Qwen3-32B-CustomAlias',
            promptIncludesCached: true,
            promptTokensTotal: 50,
            cachedTokensTotal: 10,
            outputTokensTotal: 12,
            perModelTokens: [],
          }),
        );
        const afterReplace = store.getLifetimeTotals();
        assert.equal(afterReplace.promptTokens, 160, 'incompatible backend replacement on same port must count +50');
        assert.equal(afterReplace.cachedTokens, 44);
        assert.equal(afterReplace.outputTokens, 42);

        await store.dispose(2000);
      }
    }

    // 2. Monotonic counter growth across kaillm -> vllm -> kaillm flaps
    const growthStore = new TokenStore({ filePath: path.join(tmpDir, 'growth.json') });
    growthStore.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:8000',
        nodeId: 'spark-1',
        port: 8000,
        backend: 'kaillm',
        model: 'Qwen3-32B-CustomAlias',
        promptTokensTotal: 100,
        cachedTokensTotal: 30,
        outputTokensTotal: 25,
        perModelTokens: [],
      }),
    );
    growthStore.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:8000',
        nodeId: 'spark-1',
        port: 8000,
        backend: 'vllm',
        model: 'Qwen3-32B-CustomAlias',
        promptTokensTotal: 120,
        cachedTokensTotal: 35,
        outputTokensTotal: 30,
        perModelTokens: [],
      }),
    );
    growthStore.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:8000',
        nodeId: 'spark-1',
        port: 8000,
        backend: 'kaillm',
        model: 'Qwen3-32B-CustomAlias',
        promptTokensTotal: 150,
        cachedTokensTotal: 45,
        outputTokensTotal: 40,
        perModelTokens: [],
      }),
    );
    const gl = growthStore.getLifetimeTotals();
    assert.equal(gl.promptTokens, 150);
    assert.equal(gl.cachedTokens, 45);
    assert.equal(gl.uncachedPromptTokens, 105);
    assert.equal(gl.outputTokens, 40);
    await growthStore.dispose(1000);

    // 3. Legacy v4 tokens.json migration (`::kaillm` baseline migrates to `::vllm-family` cleanly on load)
    const legacyFile = path.join(tmpDir, 'legacy-v4-kaillm.json');
    fs.writeFileSync(
      legacyFile,
      JSON.stringify({
        schemaVersion: 4,
        savedAt: Date.now(),
        rows: [
          {
            key: 'spark-1::kaillm::Qwen3-32B-CustomAlias',
            nodeId: 'spark-1',
            nodeName: 'DGX Spark 1',
            backend: 'kaillm',
            model: 'Qwen3-32B-CustomAlias',
            promptTokens: 100,
            uncachedPromptTokens: 70,
            cachedTokens: 30,
            outputTokens: 25,
            attribution: 'engine-wide',
            peakDecodeTps: 60,
            peakPrefillTps: 200,
            lastUpdatedTs: Date.now(),
          },
        ],
        engineBaselines: {
          'spark-1::spark-1:8000::kaillm': { prompt: 100, cached: 30, output: 25, lastSeenTs: Date.now() },
        },
        engineSources: {
          'spark-1::spark-1:8000::kaillm': 'engine-wide',
        },
      }),
    );
    const migrated = new TokenStore({ filePath: legacyFile });
    migrated.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:8000',
        nodeId: 'spark-1',
        port: 8000,
        backend: 'vllm',
        model: 'Qwen3-32B-CustomAlias',
        promptTokensTotal: 100,
        cachedTokensTotal: 30,
        outputTokensTotal: 25,
        perModelTokens: [],
      }),
    );
    assert.equal(migrated.getLifetimeTotals().promptTokens, 100);
    assert.equal(migrated.getLifetimeTotals().cachedTokens, 30);
    assert.equal(migrated.getLifetimeTotals().outputTokens, 25);
    await migrated.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore R8 P2-1: cachedMetricSource preserves baseline on dropout and rebaselines cleanly on intentional source change (continuous & reload)', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-r8-p21-'));
  try {
    // 1. Dropout preserves baseline + cachedMetricSource across reload:
    //    Poll 1: 100/30 (`prompt_tokens_cached_total`)
    //    Poll 2: 100/null (dropout!)
    //    Poll 3: 100/30 (`prompt_tokens_cached_total`)
    //    Poll 4: 120/45 (`prompt_tokens_cached_total`) -> +15 cached -> 45 total
    for (const reloadEachPoll of [false, true]) {
      const f = path.join(tmpDir, `dropout-${reloadEachPoll ? 'rel' : 'mem'}.json`);
      const seq: EngineSnapshot[] = [
        makeEngine({
          id: 'spark-1:8000',
          nodeId: 'spark-1',
          port: 8000,
          backend: 'vllm',
          model: 'Qwen3-32B',
          promptTokensTotal: 100,
          cachedTokensTotal: 30,
          outputTokensTotal: 10,
          perModelTokens: [],
          extra: { cachedMetricSource: 'prompt_tokens_cached_total' },
        }),
        makeEngine({
          id: 'spark-1:8000',
          nodeId: 'spark-1',
          port: 8000,
          backend: 'vllm',
          model: 'Qwen3-32B',
          promptTokensTotal: 100,
          cachedTokensTotal: null,
          outputTokensTotal: 10,
          perModelTokens: [],
          extra: {},
        }),
        makeEngine({
          id: 'spark-1:8000',
          nodeId: 'spark-1',
          port: 8000,
          backend: 'vllm',
          model: 'Qwen3-32B',
          promptTokensTotal: 100,
          cachedTokensTotal: 30,
          outputTokensTotal: 10,
          perModelTokens: [],
          extra: { cachedMetricSource: 'prompt_tokens_cached_total' },
        }),
        makeEngine({
          id: 'spark-1:8000',
          nodeId: 'spark-1',
          port: 8000,
          backend: 'vllm',
          model: 'Qwen3-32B',
          promptTokensTotal: 120,
          cachedTokensTotal: 45,
          outputTokensTotal: 15,
          perModelTokens: [],
          extra: { cachedMetricSource: 'prompt_tokens_cached_total' },
        }),
      ];

      let store = new TokenStore({ filePath: f });
      const cachedSeq: number[] = [];
      for (let i = 0; i < seq.length; i++) {
        if (reloadEachPoll && i > 0) store = new TokenStore({ filePath: f });
        store.observeEngine('spark-1', 'DGX Spark 1', seq[i]);
        cachedSeq.push(store.getLifetimeTotals().cachedTokens);
        if (reloadEachPoll) assert.equal(await store.dispose(2000), true);
      }
      if (!reloadEachPoll) assert.equal(await store.dispose(2000), true);
      assert.deepEqual(cachedSeq, [30, 30, 30, 45], `dropout reload=${reloadEachPoll}: cached must be 30->30->30->45`);
    }

    // 2. Intentional upward source change (30 -> 60) AND downward source change (65 -> 30) across reload
    for (const reloadEachPoll of [false, true]) {
      const f = path.join(tmpDir, `switch-${reloadEachPoll ? 'rel' : 'mem'}.json`);
      const seq: EngineSnapshot[] = [
        // Poll 1: prompt_tokens_cached_total = 30
        makeEngine({
          id: 'spark-1:8000',
          nodeId: 'spark-1',
          port: 8000,
          backend: 'vllm',
          model: 'Qwen3-32B',
          promptTokensTotal: 100,
          cachedTokensTotal: 30,
          outputTokensTotal: 10,
          perModelTokens: [],
          extra: { cachedMetricSource: 'prompt_tokens_cached_total' },
        }),
        // Poll 2: intentional switch to prefix_cache_hits_total = 60 -> MUST rebaseline cleanly (NO +30 spike!)
        makeEngine({
          id: 'spark-1:8000',
          nodeId: 'spark-1',
          port: 8000,
          backend: 'vllm',
          model: 'Qwen3-32B',
          promptTokensTotal: 110,
          cachedTokensTotal: 60,
          outputTokensTotal: 12,
          perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }),
        // Poll 3: prefix_cache_hits_total advances 60 -> 65 -> +5 cached -> 35 total
        makeEngine({
          id: 'spark-1:8000',
          nodeId: 'spark-1',
          port: 8000,
          backend: 'vllm',
          model: 'Qwen3-32B',
          promptTokensTotal: 120,
          cachedTokensTotal: 65,
          outputTokensTotal: 14,
          perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }),
        // Poll 4: intentional switch back to prompt_tokens_cached_total = 30 (lower!) -> MUST rebaseline (NO false reset!)
        makeEngine({
          id: 'spark-1:8000',
          nodeId: 'spark-1',
          port: 8000,
          backend: 'vllm',
          model: 'Qwen3-32B',
          promptTokensTotal: 120,
          cachedTokensTotal: 30,
          outputTokensTotal: 14,
          perModelTokens: [],
          extra: { cachedMetricSource: 'prompt_tokens_cached_total' },
        }),
        // Poll 5: prompt_tokens_cached_total advances 30 -> 40 -> +10 cached -> 45 total
        makeEngine({
          id: 'spark-1:8000',
          nodeId: 'spark-1',
          port: 8000,
          backend: 'vllm',
          model: 'Qwen3-32B',
          promptTokensTotal: 140,
          cachedTokensTotal: 40,
          outputTokensTotal: 18,
          perModelTokens: [],
          extra: { cachedMetricSource: 'prompt_tokens_cached_total' },
        }),
        // Poll 6: genuine server restart (prompt drops 140 -> 20, cached drops 40 -> 10) -> counts +20 prompt, +10 cached!
        makeEngine({
          id: 'spark-1:8000',
          nodeId: 'spark-1',
          port: 8000,
          backend: 'vllm',
          model: 'Qwen3-32B',
          promptTokensTotal: 20,
          cachedTokensTotal: 10,
          outputTokensTotal: 5,
          perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }),
      ];

      let store = new TokenStore({ filePath: f });
      const cachedSeq: number[] = [];
      const promptSeq: number[] = [];
      for (let i = 0; i < seq.length; i++) {
        if (reloadEachPoll && i > 0) store = new TokenStore({ filePath: f });
        store.observeEngine('spark-1', 'DGX Spark 1', seq[i]);
        const life = store.getLifetimeTotals();
        cachedSeq.push(life.cachedTokens);
        promptSeq.push(life.promptTokens);
        assert.equal(life.promptTokens, life.uncachedPromptTokens + life.cachedTokens);
        if (reloadEachPoll) assert.equal(await store.dispose(2000), true);
      }
      if (!reloadEachPoll) assert.equal(await store.dispose(2000), true);

      assert.deepEqual(
        cachedSeq,
        [30, 30, 35, 35, 45, 55],
        `source switch reload=${reloadEachPoll}: cached must be 30->30->35->35->45->55`,
      );
      assert.deepEqual(
        promptSeq,
        [100, 110, 120, 120, 140, 160],
        `source switch reload=${reloadEachPoll}: prompt must be 100->110->120->120->140->160`,
      );

      // Confirm persisted tokens.json actually saved cachedMetricSource on engineBaselines
      const persisted = JSON.parse(fs.readFileSync(f, 'utf8')) as {
        engineBaselines?: Record<string, { cachedMetricSource?: string }>;
      };
      assert.equal(
        persisted.engineBaselines?.['spark-1::spark-1:8000::vllm-family']?.cachedMetricSource,
        'prefix_cache_hits_total',
      );
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore R9 P1-1: confirmed epoch restart retires ALL counter baselines (Repro A, Repro B, per-model reset, transient-zero control)', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-r9-p11-'));
  type ParseVllmFn = (
    engineId: string,
    nodeId: string,
    port: number,
    via: 'direct' | 'ssh-tunnel',
    modelsJson: Record<string, unknown> | null,
    prom: ReturnType<typeof parsePrometheusText>,
    containerName: string | null,
    now: number,
    backend: 'vllm' | 'kaillm',
  ) => EngineSnapshot;

  function buildVllmProm(
    p: number | null,
    c: number | null,
    o: number | null,
    cachedMetric: 'prompt_tokens_cached_total' | 'prefix_cache_hits_total' = 'prompt_tokens_cached_total',
  ): ReturnType<typeof parsePrometheusText> {
    const lines: string[] = [
      'vllm:num_requests_running{model_name="kaillm"} 0',
      'vllm:num_requests_waiting{model_name="kaillm"} 0',
    ];
    if (p !== null) lines.push(`vllm:prompt_tokens_total{model_name="kaillm"} ${p}`);
    if (c !== null) lines.push(`vllm:${cachedMetric}{model_name="kaillm"} ${c}`);
    if (o !== null) lines.push(`vllm:generation_tokens_total{model_name="kaillm"} ${o}`);
    return parsePrometheusText(lines.join('\n'));
  }

  try {
    const modelsJson = { data: [{ id: 'kaillm/Qwen3-32B' }] };
    const t0 = Date.now();

    // 1. Exact Repro A: kaiLLM (100/30/25) -> (40/missing/10) -> (50/35/12) => MUST yield 150/65/37!
    for (const reloadEachPoll of [false, true]) {
      const f = path.join(tmpDir, `repro-a-${reloadEachPoll ? 'rel' : 'mem'}.json`);
      const probe = new EngineProbe();
      const parseVllm = (probe as unknown as { parseVllm: ParseVllmFn }).parseVllm.bind(probe);
      const seq = [
        parseVllm('spark-1:8000', 'spark-1', 8000, 'direct', modelsJson, buildVllmProm(100, 30, 25), 'kaillm', t0, 'kaillm'),
        parseVllm('spark-1:8000', 'spark-1', 8000, 'direct', modelsJson, buildVllmProm(40, null, 10), 'kaillm', t0 + 2500, 'kaillm'),
        parseVllm('spark-1:8000', 'spark-1', 8000, 'direct', modelsJson, buildVllmProm(50, 35, 12), 'kaillm', t0 + 5000, 'kaillm'),
      ];

      let store = new TokenStore({ filePath: f });
      for (let i = 0; i < seq.length; i++) {
        if (reloadEachPoll && i > 0) store = new TokenStore({ filePath: f });
        store.observeEngine('spark-1', 'DGX Spark 1', seq[i]);
        const life = store.getLifetimeTotals();
        assert.equal(life.promptTokens, life.uncachedPromptTokens + life.cachedTokens);
        if (reloadEachPoll) assert.equal(await store.dispose(2000), true);
        if (i === 1 && reloadEachPoll) {
          const persisted = JSON.parse(fs.readFileSync(f, 'utf8')) as {
            engineBaselines?: Record<string, { prompt: number | null; cached: number | null; output: number | null }>;
          };
          const base = persisted.engineBaselines?.['spark-1::spark-1:8000::vllm-family'];
          assert.equal(base?.prompt, 40);
          assert.equal(base?.cached, null, 'Repro A poll 2 must retire old cached baseline 30 to null');
          assert.equal(base?.output, 10);
        }
      }
      if (!reloadEachPoll) assert.equal(await store.dispose(2000), true);

      const check = new TokenStore({ filePath: f });
      const life = check.getLifetimeTotals();
      assert.equal(life.promptTokens, 150, `Repro A reload=${reloadEachPoll}: prompt must be 150`);
      assert.equal(life.cachedTokens, 65, `Repro A reload=${reloadEachPoll}: cached must be 65 (NOT 35)`);
      assert.equal(life.uncachedPromptTokens, 85, `Repro A reload=${reloadEachPoll}: uncached must be 85`);
      assert.equal(life.outputTokens, 37, `Repro A reload=${reloadEachPoll}: output must be 37`);
      await check.dispose(1000);
    }

    // 2. Exact Repro B: kaiLLM (100/30/25) -> (20/5/0) -> (35/10/26) => MUST yield 135/40/51!
    for (const reloadEachPoll of [false, true]) {
      const f = path.join(tmpDir, `repro-b-${reloadEachPoll ? 'rel' : 'mem'}.json`);
      const probe = new EngineProbe();
      const parseVllm = (probe as unknown as { parseVllm: ParseVllmFn }).parseVllm.bind(probe);
      const seq = [
        parseVllm('spark-1:8000', 'spark-1', 8000, 'direct', modelsJson, buildVllmProm(100, 30, 25), 'kaillm', t0, 'kaillm'),
        parseVllm('spark-1:8000', 'spark-1', 8000, 'direct', modelsJson, buildVllmProm(20, 5, 0), 'kaillm', t0 + 2500, 'kaillm'),
        parseVllm('spark-1:8000', 'spark-1', 8000, 'direct', modelsJson, buildVllmProm(35, 10, 26), 'kaillm', t0 + 5000, 'kaillm'),
      ];

      let store = new TokenStore({ filePath: f });
      for (let i = 0; i < seq.length; i++) {
        if (reloadEachPoll && i > 0) store = new TokenStore({ filePath: f });
        store.observeEngine('spark-1', 'DGX Spark 1', seq[i]);
        const life = store.getLifetimeTotals();
        assert.equal(life.promptTokens, life.uncachedPromptTokens + life.cachedTokens);
        if (reloadEachPoll) assert.equal(await store.dispose(2000), true);
        if (i === 1 && reloadEachPoll) {
          const persisted = JSON.parse(fs.readFileSync(f, 'utf8')) as {
            engineBaselines?: Record<string, { prompt: number | null; cached: number | null; output: number | null }>;
          };
          const base = persisted.engineBaselines?.['spark-1::spark-1:8000::vllm-family'];
          assert.equal(base?.prompt, 20);
          assert.equal(base?.cached, 5);
          assert.equal(base?.output, 0, 'Repro B poll 2 must retire old output baseline 25 to 0');
        }
      }
      if (!reloadEachPoll) assert.equal(await store.dispose(2000), true);

      const check = new TokenStore({ filePath: f });
      const life = check.getLifetimeTotals();
      assert.equal(life.promptTokens, 135, `Repro B reload=${reloadEachPoll}: prompt must be 135`);
      assert.equal(life.cachedTokens, 40, `Repro B reload=${reloadEachPoll}: cached must be 40`);
      assert.equal(life.uncachedPromptTokens, 95, `Repro B reload=${reloadEachPoll}: uncached must be 95`);
      assert.equal(life.outputTokens, 51, `Repro B reload=${reloadEachPoll}: output must be 51 (NOT 26)`);
      await check.dispose(1000);
    }

    // 3. Output-drop-only confirmed epoch restart retires prompt (0) and cached (null): (100/30/25) -> (0/null/10) -> (50/15/12) => 150/45/37
    {
      const f = path.join(tmpDir, 'output-drop-epoch.json');
      const store = new TokenStore({ filePath: f });
      store.observeEngine('spark-1', 'DGX Spark 1', makeEngine({ id: 'spark-1:8000', nodeId: 'spark-1', port: 8000, backend: 'kaillm', model: 'kaillm/Qwen3-32B', promptTokensTotal: 100, cachedTokensTotal: 30, outputTokensTotal: 25, perModelTokens: [] }));
      store.observeEngine('spark-1', 'DGX Spark 1', makeEngine({ id: 'spark-1:8000', nodeId: 'spark-1', port: 8000, backend: 'kaillm', model: 'kaillm/Qwen3-32B', promptTokensTotal: 0, cachedTokensTotal: null, outputTokensTotal: 10, perModelTokens: [] }));
      store.observeEngine('spark-1', 'DGX Spark 1', makeEngine({ id: 'spark-1:8000', nodeId: 'spark-1', port: 8000, backend: 'kaillm', model: 'kaillm/Qwen3-32B', promptTokensTotal: 50, cachedTokensTotal: 15, outputTokensTotal: 12, perModelTokens: [] }));
      const life = store.getLifetimeTotals();
      assert.equal(life.promptTokens, 150);
      assert.equal(life.cachedTokens, 45);
      assert.equal(life.outputTokens, 37);
      await store.dispose(1000);
    }

    // 4. Per-model (Case 1) epoch restart propagation into output + cached + omitted models (both authoritative & per-model-only)
    for (const withAgg of [true, false]) {
      const f = path.join(tmpDir, `per-model-reset-${withAgg ? 'agg' : 'pmonly'}.json`);
      const store = new TokenStore({ filePath: f });
      // Poll 1: A (100/30/25) + B (50/10/10)
      store.observeEngine('studio-1', 'Mac Studio 1', makeEngine({
        id: 'studio-1:mlx-serve:8080',
        nodeId: 'studio-1',
        backend: 'mlx-serve',
        model: 'Model-A',
        promptTokensTotal: withAgg ? 150 : null,
        cachedTokensTotal: withAgg ? 40 : null,
        outputTokensTotal: withAgg ? 35 : null,
        perModelTokens: [
          { model: 'Model-A', promptTokens: 100, cachedTokens: 30, outputTokens: 25, active: true },
          ...(withAgg ? [{ model: 'Model-B', promptTokens: 50, cachedTokens: 10, outputTokens: 10, active: false }] : []),
        ],
      }));
      // Poll 2: Confirmed restart: A (20/null/0), B omitted!
      store.observeEngine('studio-1', 'Mac Studio 1', makeEngine({
        id: 'studio-1:mlx-serve:8080',
        nodeId: 'studio-1',
        backend: 'mlx-serve',
        model: 'Model-A',
        promptTokensTotal: withAgg ? 20 : null,
        cachedTokensTotal: null,
        outputTokensTotal: withAgg ? 0 : null,
        perModelTokens: [
          { model: 'Model-A', promptTokens: 20, cachedTokens: null as unknown as number, outputTokens: 0, active: true },
        ],
      }));
      // Poll 3: A (35/15/26), B returns fresh in new epoch (10/2/10)
      store.observeEngine('studio-1', 'Mac Studio 1', makeEngine({
        id: 'studio-1:mlx-serve:8080',
        nodeId: 'studio-1',
        backend: 'mlx-serve',
        model: 'Model-A',
        promptTokensTotal: withAgg ? 45 : null,
        cachedTokensTotal: withAgg ? 17 : null,
        outputTokensTotal: withAgg ? 36 : null,
        perModelTokens: [
          { model: 'Model-A', promptTokens: 35, cachedTokens: 15, outputTokens: 26, active: true },
          ...(withAgg ? [{ model: 'Model-B', promptTokens: 10, cachedTokens: 2, outputTokens: 10, active: false }] : []),
        ],
      }));

      const byM = Object.fromEntries(store.getRows().map((r) => [r.model, r]));
      assert.equal(byM['Model-A']?.promptTokens, 135, `per-model withAgg=${withAgg}: A prompt`);
      assert.equal(byM['Model-A']?.cachedTokens, 45, `per-model withAgg=${withAgg}: A cached`);
      assert.equal(byM['Model-A']?.outputTokens, 51, `per-model withAgg=${withAgg}: A output must be 51 (NOT 26)`);
      if (withAgg) {
        assert.equal(byM['Model-B']?.promptTokens, 60, 'omitted B baseline must be retired on epoch reset');
        assert.equal(byM['Model-B']?.cachedTokens, 12);
        assert.equal(byM['Model-B']?.outputTokens, 20);
      }
      await store.dispose(1000);
    }

    // 5. Isolated transient-zero controls (NO epoch restart): MUST NOT double-count!
    for (const perModel of [false, true]) {
      const f = path.join(tmpDir, `transient-zero-${perModel ? 'pm' : 'ew'}.json`);
      const store = new TokenStore({ filePath: f });
      const mk = (p: number, c: number, o: number) =>
        makeEngine({
          id: 'spark-1:8000',
          nodeId: 'spark-1',
          port: 8000,
          backend: 'kaillm',
          model: 'kaillm/Qwen3-32B',
          promptTokensTotal: p,
          cachedTokensTotal: c,
          outputTokensTotal: o,
          perModelTokens: perModel ? [{ model: 'kaillm/Qwen3-32B', promptTokens: p, cachedTokens: c, outputTokens: o, active: true }] : [],
        });

      store.observeEngine('spark-1', 'DGX Spark 1', mk(100, 30, 25));
      store.observeEngine('spark-1', 'DGX Spark 1', mk(100, 30, 0));
      store.observeEngine('spark-1', 'DGX Spark 1', mk(100, 30, 25));
      // Full transient zero scrape (0/0/0) followed by recovery (100/30/25)
      store.observeEngine('spark-1', 'DGX Spark 1', mk(0, 0, 0));
      store.observeEngine('spark-1', 'DGX Spark 1', mk(100, 30, 25));

      const life = store.getLifetimeTotals();
      assert.equal(life.promptTokens, 100, `transient-zero perModel=${perModel}: prompt must stay 100`);
      assert.equal(life.cachedTokens, 30, `transient-zero perModel=${perModel}: cached must stay 30`);
      assert.equal(life.outputTokens, 25, `transient-zero perModel=${perModel}: output must stay 25 (NOT 50)`);
      await store.dispose(1000);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore R9 P1-2: strict (engineBaseKey, model) row & deferredCached ownership across insertion orders, reload, archival, and exact USD', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-r9-p12-'));
  type ParseVllmFn = (
    engineId: string,
    nodeId: string,
    port: number,
    via: 'direct' | 'ssh-tunnel',
    modelsJson: Record<string, unknown> | null,
    prom: ReturnType<typeof parsePrometheusText>,
    containerName: string | null,
    now: number,
    backend: 'vllm' | 'kaillm',
  ) => EngineSnapshot;

  function makeVllmProm(modelName: string, p: number, c: number | null, o: number) {
    const lines = [
      `vllm:num_requests_running{model_name="${modelName}"} 0`,
      `vllm:num_requests_waiting{model_name="${modelName}"} 0`,
      `vllm:prompt_tokens_total{model_name="${modelName}"} ${p}`,
      `vllm:generation_tokens_total{model_name="${modelName}"} ${o}`,
    ];
    if (c !== null) {
      lines.push(`vllm:prompt_tokens_cached_total{model_name="${modelName}"} ${c}`);
    }
    return parsePrometheusText(lines.join('\n'));
  }

  function makeSyntheticRow(
    nodeId: string,
    backend: EngineSnapshot['backend'],
    model: string,
    promptTokens: number,
    cachedTokens: number,
    outputTokens: number,
  ): TokenTotalRow {
    return {
      key: `${nodeId}::${backend}::${model}`,
      nodeId,
      nodeName: nodeId,
      backend,
      model,
      promptTokens,
      uncachedPromptTokens: promptTokens - cachedTokens,
      cachedTokens,
      outputTokens,
      peakDecodeTps: 60,
      peakPrefillTps: 200,
      lastUpdatedTs: Date.now(),
    };
  }

  function computeGroundTruthCosts(rows: TokenTotalRow[]) {
    let totalCostUsd = 0;
    const frontier: Record<string, number> = {};
    for (const r of rows) {
      totalCostUsd += estimateTokenRowCost(r).totalCostUsd;
      for (const [fid, fcost] of Object.entries(computeRowFrontierCosts(r))) {
        frontier[fid] = (frontier[fid] ?? 0) + fcost;
      }
    }
    return { totalCostUsd, frontier };
  }

  const modelA = 'Qwen3-32B-CustomA';
  const modelB = 'DeepSeek-V4.1-Pro';

  try {
    const t0 = Date.now();
    const beforeResetTruth = computeGroundTruthCosts([
      makeSyntheticRow('spark-1', 'vllm', modelB, 200, 20, 10),
      makeSyntheticRow('spark-1', 'kaillm', modelA, 100, 30, 25),
    ]);
    const afterResetTruth = computeGroundTruthCosts([
      makeSyntheticRow('spark-1', 'vllm', modelB, 200, 20, 10),
      makeSyntheticRow('spark-1', 'kaillm', modelA, 110, 32, 26),
    ]);

    // 1. Exact reproducer: BOTH insertion orders (B before A, A before B), continuous & per-poll save/reload
    for (const order of ['B-before-A', 'A-before-B'] as const) {
      for (const reloadEachPoll of [false, true]) {
        const f = path.join(tmpDir, `p12-${order}-${reloadEachPoll ? 'rel' : 'mem'}.json`);
        const probe = new EngineProbe();
        const parseVllm = (probe as unknown as { parseVllm: ParseVllmFn }).parseVllm.bind(probe);

        const snapB = parseVllm('spark-1:8001', 'spark-1', 8001, 'direct', { data: [{ id: modelB }] }, makeVllmProm(modelB, 200, 20, 10), null, t0, 'vllm');
        const snapA1 = parseVllm('spark-1:8000', 'spark-1', 8000, 'direct', { data: [{ id: modelA }] }, makeVllmProm(modelA, 100, null, 25), 'kaillm-srv', t0, 'kaillm');
        // >90s later with Docker absent: port 8000 same PID/model A reports vllm with 100/30/25
        const snapA2 = parseVllm('spark-1:8000', 'spark-1', 8000, 'direct', { data: [{ id: modelA }] }, makeVllmProm(modelA, 100, 30, 25), null, t0 + 95_000, 'vllm');
        // Port 8000 resets to 10/2/1
        const snapA3 = parseVllm('spark-1:8000', 'spark-1', 8000, 'direct', { data: [{ id: modelA }] }, makeVllmProm(modelA, 10, 2, 1), null, t0 + 100_000, 'vllm');

        const poll1 = order === 'B-before-A' ? [snapB, snapA1] : [snapA1, snapB];
        const steps = [...poll1, snapA2, snapA3];

        let store = new TokenStore({ filePath: f });
        for (let i = 0; i < steps.length; i++) {
          if (reloadEachPoll && i > 0) store = new TokenStore({ filePath: f });
          store.observeEngine('spark-1', 'DGX Spark 1', steps[i]);

          if (i === 2) {
            // Before reset assertions
            const sum = store.getSummary();
            const rows = store.getRows();
            const rowB = rows.find((r) => r.model === modelB);
            const rowsA = rows.filter((r) => r.model === modelA);
            const sumRowCached = rows.reduce((acc, r) => acc + r.cachedTokens, 0);
            const sumA = rowsA.reduce(
              (acc, r) => ({
                p: acc.p + r.promptTokens,
                u: acc.u + (r.uncachedPromptTokens ?? 0),
                c: acc.c + r.cachedTokens,
                o: acc.o + r.outputTokens,
              }),
              { p: 0, u: 0, c: 0, o: 0 },
            );

            assert.equal(sum.cachedTokens, 50, `${order} rel=${reloadEachPoll}: summary cache before reset must be 50`);
            assert.equal(sumRowCached, 50, `${order} rel=${reloadEachPoll}: rows total cache before reset must be 50 (zero stranded deferredCached!)`);
            assert.equal(rowB?.promptTokens, 200);
            assert.equal(rowB?.cachedTokens, 20);
            assert.equal(rowB?.outputTokens, 10);
            assert.deepEqual(sumA, { p: 100, u: 70, c: 30, o: 25 });

            const costsBefore = estimateFleetTokenCosts(rows, sum);
            assert.ok(Math.abs(costsBefore.totalCostUsd - beforeResetTruth.totalCostUsd) < 1e-12);
            for (const fc of costsBefore.frontierComparisons) {
              assert.ok(Math.abs(fc.totalCostUsd - (beforeResetTruth.frontier[fc.benchmark.id] ?? 0)) < 1e-12);
            }
          }

          if (reloadEachPoll) assert.equal(await store.dispose(2000), true);
        }
        if (!reloadEachPoll) assert.equal(await store.dispose(2000), true);

        const fin = new TokenStore({ filePath: f });
        const rows = fin.getRows();
        const sum = fin.getSummary();
        const rowB = rows.find((r) => r.model === modelB);
        const rowsA = rows.filter((r) => r.model === modelA);
        const sumA = rowsA.reduce(
          (acc, r) => ({
            p: acc.p + r.promptTokens,
            u: acc.u + (r.uncachedPromptTokens ?? 0),
            c: acc.c + r.cachedTokens,
            o: acc.o + r.outputTokens,
          }),
          { p: 0, u: 0, c: 0, o: 0 },
        );

        assert.equal(rowB?.promptTokens, 200, `${order} rel=${reloadEachPoll}: B prompt must stay 200`);
        assert.equal(rowB?.cachedTokens, 20, `${order} rel=${reloadEachPoll}: B cached must stay 20 (NEVER jump 20->50!)`);
        assert.equal(rowB?.uncachedPromptTokens, 180);
        assert.equal(rowB?.outputTokens, 10);
        assert.deepEqual(sumA, { p: 110, u: 78, c: 32, o: 26 }, `${order} rel=${reloadEachPoll}: A rows must total 110/32/26`);
        assert.equal(sum.promptTokens, 310);
        assert.equal(sum.cachedTokens, 52);
        assert.equal(sum.uncachedPromptTokens, 258);
        assert.equal(sum.outputTokens, 36);

        const costsAfter = estimateFleetTokenCosts(rows, sum);
        assert.ok(Math.abs(costsAfter.totalCostUsd - afterResetTruth.totalCostUsd) < 1e-12);
        for (const fc of costsAfter.frontierComparisons) {
          assert.ok(Math.abs(fc.totalCostUsd - (afterResetTruth.frontier[fc.benchmark.id] ?? 0)) < 1e-12);
        }
        await fin.dispose(1000);
      }
    }

    // 2. Archival variant: BOTH insertion orders + forced 505-row eviction of A & B before Poll 2 + save/reload
    for (const order of ['B-before-A', 'A-before-B'] as const) {
      for (const withReload of [false, true]) {
        const f = path.join(tmpDir, `p12-arch-${order}-${withReload ? 'rel' : 'mem'}.json`);
        let store = new TokenStore({ filePath: f });
        const snapB = makeEngine({ id: 'spark-1:8001', nodeId: 'spark-1', port: 8001, backend: 'vllm', model: modelB, promptTokensTotal: 200, cachedTokensTotal: 20, outputTokensTotal: 10, perModelTokens: [], extra: { cachedMetricSource: 'prompt_tokens_cached_total' } });
        const snapA1 = makeEngine({ id: 'spark-1:8000', nodeId: 'spark-1', port: 8000, backend: 'kaillm', model: modelA, promptTokensTotal: 100, cachedTokensTotal: null, outputTokensTotal: 25, perModelTokens: [] });
        const snapA2 = makeEngine({ id: 'spark-1:8000', nodeId: 'spark-1', port: 8000, backend: 'vllm', model: modelA, promptTokensTotal: 100, cachedTokensTotal: 30, outputTokensTotal: 25, perModelTokens: [], extra: { cachedMetricSource: 'prompt_tokens_cached_total' } });
        const snapA3 = makeEngine({ id: 'spark-1:8000', nodeId: 'spark-1', port: 8000, backend: 'vllm', model: modelA, promptTokensTotal: 10, cachedTokensTotal: 2, outputTokensTotal: 1, perModelTokens: [], extra: { cachedMetricSource: 'prompt_tokens_cached_total' } });

        for (const s of order === 'B-before-A' ? [snapB, snapA1] : [snapA1, snapB]) {
          store.observeEngine('spark-1', 'DGX Spark 1', s);
        }

        const fillerTruth: TokenTotalRow[] = [
          makeSyntheticRow('spark-1', 'vllm', modelB, 200, 20, 10),
          makeSyntheticRow('spark-1', 'kaillm', modelA, 110, 32, 26),
        ];
        for (let i = 0; i < 505; i++) {
          const nid = `ev-p12-${i}`;
          store.observeEngine(nid, `Ev ${i}`, makeEngine({
            id: `${nid}:vllm:8000`,
            nodeId: nid,
            port: 8000,
            backend: 'vllm',
            model: `EvModel-${i}`,
            promptTokensTotal: 10,
            cachedTokensTotal: 2,
            outputTokensTotal: 4,
            perModelTokens: [],
          }));
          fillerTruth.push(makeSyntheticRow(nid, 'vllm', `EvModel-${i}`, 10, 2, 4));
        }

        if (withReload) {
          assert.equal(await store.dispose(2000), true);
          store = new TokenStore({ filePath: f });
        }
        // Poll 2 arrives while spark-1::kaillm::A is archived!
        store.observeEngine('spark-1', 'DGX Spark 1', snapA2);
        if (withReload) {
          assert.equal(await store.dispose(2000), true);
          store = new TokenStore({ filePath: f });
        }
        // Poll 3 resets port 8000!
        store.observeEngine('spark-1', 'DGX Spark 1', snapA3);

        const sum = store.getSummary();
        assert.equal(sum.promptTokens, 310 + 505 * 10);
        assert.equal(sum.cachedTokens, 52 + 505 * 2);
        assert.equal(sum.uncachedPromptTokens, 258 + 505 * 8);
        assert.equal(sum.outputTokens, 36 + 505 * 4);

        const expCosts = computeGroundTruthCosts(fillerTruth);
        const actCosts = estimateFleetTokenCosts(store.getRows(), sum);
        assert.ok(
          Math.abs(actCosts.totalCostUsd - expCosts.totalCostUsd) < 1e-9,
          `archival ${order} rel=${withReload}: matched cost ${actCosts.totalCostUsd} !== ${expCosts.totalCostUsd}`,
        );
        for (const fc of actCosts.frontierComparisons) {
          assert.ok(
            Math.abs(fc.totalCostUsd - (expCosts.frontier[fc.benchmark.id] ?? 0)) < 1e-9,
            `archival ${order} rel=${withReload}: frontier ${fc.benchmark.id} mismatch`,
          );
        }
        await store.dispose(1000);
      }
    }

    // 3. Explicit settleDeferredCachedBeforeReset isolation: even when port 8000 has genuine deferredCached > 0,
    //    resetting port 8000 MUST NEVER touch port 8001's model B!
    {
      const f = path.join(tmpDir, 'p12-deferred-isolation.json');
      const store = new TokenStore({ filePath: f });
      // Port 8001 model B: 200/20/10 (180 uncached headroom)
      store.observeEngine('spark-1', 'DGX Spark 1', makeEngine({ id: 'spark-1:8001', nodeId: 'spark-1', port: 8001, backend: 'vllm', model: modelB, promptTokensTotal: 200, cachedTokensTotal: 20, outputTokensTotal: 10, perModelTokens: [] }));
      // Port 8000 model A: 50/50/10 (0 uncached headroom), then cached jumps to 80 (30 overflows into deferredCached for port 8000!)
      store.observeEngine('spark-1', 'DGX Spark 1', makeEngine({ id: 'spark-1:8000', nodeId: 'spark-1', port: 8000, backend: 'vllm', model: modelA, promptTokensTotal: 50, cachedTokensTotal: 50, outputTokensTotal: 10, perModelTokens: [] }));
      store.observeEngine('spark-1', 'DGX Spark 1', makeEngine({ id: 'spark-1:8000', nodeId: 'spark-1', port: 8000, backend: 'vllm', model: modelA, promptTokensTotal: 50, cachedTokensTotal: 80, outputTokensTotal: 10, perModelTokens: [] }));
      // Summary MUST NOT borrow port 8001's uncached headroom for port 8000's overflow deferredCached!
      assert.equal(store.getSummary().cachedTokens, 70, 'getSummary must clamp deferredCached strictly to owning engine headroom');
      // Port 8000 resets to 10/2/1 -> settleDeferredCachedBeforeReset(port 8000) MUST NOT touch port 8001's B!
      store.observeEngine('spark-1', 'DGX Spark 1', makeEngine({ id: 'spark-1:8000', nodeId: 'spark-1', port: 8000, backend: 'vllm', model: modelA, promptTokensTotal: 10, cachedTokensTotal: 2, outputTokensTotal: 1, perModelTokens: [] }));
      const rowB = store.getRows().find((r) => r.model === modelB);
      assert.equal(rowB?.promptTokens, 200);
      assert.equal(rowB?.cachedTokens, 20, 'port 8000 settleDeferredCachedBeforeReset must NEVER touch port 8001 model B');
      assert.equal(rowB?.outputTokens, 10);
      await store.dispose(1000);
    }

    // 4. Legacy persisted tokens.json migration WITHOUT rowOwners field still isolates ports 8000 & 8001 cleanly
    {
      const legacyFile = path.join(tmpDir, 'p12-legacy-no-row-owners.json');
      fs.writeFileSync(
        legacyFile,
        JSON.stringify({
          schemaVersion: 5,
          savedAt: t0,
          rows: [
            makeSyntheticRow('spark-1', 'vllm', modelB, 200, 20, 10),
            makeSyntheticRow('spark-1', 'kaillm', modelA, 100, 0, 25),
          ],
          engineBaselines: {
            'spark-1::spark-1:8001::vllm-family': { prompt: 200, cached: 20, output: 10, cachedMetricSource: 'prompt_tokens_cached_total', lastSeenTs: t0 },
            'spark-1::spark-1:8000::vllm-family': { prompt: 100, cached: null, output: 25, lastSeenTs: t0 },
          },
          engineSources: {
            'spark-1::spark-1:8001::vllm-family': 'engine-wide',
            'spark-1::spark-1:8000::vllm-family': 'engine-wide',
          },
          pendingAggregateCredits: {
            'spark-1::spark-1:8001::vllm-family': { [modelB]: { prompt: 200, uncached: 0, cached: 20, output: 10, backend: 'vllm', lastSeenTs: t0 } },
            'spark-1::spark-1:8000::vllm-family': { [modelA]: { prompt: 100, uncached: 0, cached: 0, output: 25, backend: 'kaillm', lastSeenTs: t0 } },
          },
        }),
      );
      const store = new TokenStore({ filePath: legacyFile });
      store.observeEngine('spark-1', 'DGX Spark 1', makeEngine({ id: 'spark-1:8000', nodeId: 'spark-1', port: 8000, backend: 'vllm', model: modelA, promptTokensTotal: 100, cachedTokensTotal: 30, outputTokensTotal: 25, perModelTokens: [], extra: { cachedMetricSource: 'prompt_tokens_cached_total' } }));
      store.observeEngine('spark-1', 'DGX Spark 1', makeEngine({ id: 'spark-1:8000', nodeId: 'spark-1', port: 8000, backend: 'vllm', model: modelA, promptTokensTotal: 10, cachedTokensTotal: 2, outputTokensTotal: 1, perModelTokens: [], extra: { cachedMetricSource: 'prompt_tokens_cached_total' } }));
      const rowB = store.getRows().find((r) => r.model === modelB);
      const rowsA = store.getRows().filter((r) => r.model === modelA);
      assert.equal(rowB?.cachedTokens, 20);
      assert.equal(rowsA.reduce((acc, r) => acc + r.cachedTokens, 0), 32);
      await store.dispose(1000);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore R9 P2-2: legacy v4 unknown cachedMetricSource performs one-time zero-delta rebaseline without hiding genuine restarts', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-r9-p22-'));
  const t0 = Date.now() - 60_000;

  function writeLegacyV4(filePath: string) {
    fs.writeFileSync(
      filePath,
      JSON.stringify({
        schemaVersion: 4,
        savedAt: t0,
        rows: [
          {
            key: 'spark-1::vllm::Qwen3-32B',
            nodeId: 'spark-1',
            nodeName: 'DGX Spark 1',
            backend: 'vllm',
            model: 'Qwen3-32B',
            promptTokens: 100,
            uncachedPromptTokens: 40,
            cachedTokens: 60,
            outputTokens: 25,
            attribution: 'engine-wide',
            peakDecodeTps: 60,
            peakPrefillTps: 200,
            lastUpdatedTs: t0,
          },
        ],
        engineBaselines: {
          'spark-1::spark-1:8000::vllm': {
            prompt: 100,
            cached: 60,
            output: 25,
            lastSeenTs: t0,
          },
        },
        engineSources: {
          'spark-1::spark-1:8000::vllm': 'engine-wide',
        },
      }),
    );
  }

  try {
    // 1. Exact reproducer: v4 (100/60/25, unknown cachedMetricSource) -> v5 (100/30/25, prompt_tokens_cached_total) -> (120/40/30)
    //    MUST stay 60 cached on migration (NOT 90!), then advance +10 -> 70!
    for (const reloadEachPoll of [false, true]) {
      const f = path.join(tmpDir, `v4-to-v5-prompt-cached-${reloadEachPoll ? 'rel' : 'mem'}.json`);
      writeLegacyV4(f);
      let store = new TokenStore({ filePath: f });
      store.observeEngine('spark-1', 'DGX Spark 1', makeEngine({
        id: 'spark-1:8000',
        nodeId: 'spark-1',
        port: 8000,
        backend: 'vllm',
        model: 'Qwen3-32B',
        promptTokensTotal: 100,
        cachedTokensTotal: 30,
        outputTokensTotal: 25,
        perModelTokens: [],
        extra: { cachedMetricSource: 'prompt_tokens_cached_total' },
      }));
      const afterMig = store.getLifetimeTotals();
      assert.equal(afterMig.promptTokens, 100);
      assert.equal(afterMig.cachedTokens, 60, `v4->v5 prompt_tokens_cached_total reload=${reloadEachPoll}: must keep 60 cached (NOT inflate to 90!)`);
      assert.equal(afterMig.uncachedPromptTokens, 40);
      assert.equal(afterMig.outputTokens, 25);

      if (reloadEachPoll) {
        assert.equal(await store.dispose(2000), true);
        store = new TokenStore({ filePath: f });
      }
      store.observeEngine('spark-1', 'DGX Spark 1', makeEngine({
        id: 'spark-1:8000',
        nodeId: 'spark-1',
        port: 8000,
        backend: 'vllm',
        model: 'Qwen3-32B',
        promptTokensTotal: 120,
        cachedTokensTotal: 40,
        outputTokensTotal: 30,
        perModelTokens: [],
        extra: { cachedMetricSource: 'prompt_tokens_cached_total' },
      }));
      const afterNext = store.getLifetimeTotals();
      assert.equal(afterNext.promptTokens, 120);
      assert.equal(afterNext.cachedTokens, 70, 'subsequent poll after v4->v5 rebaseline must credit +10 cached');
      assert.equal(afterNext.uncachedPromptTokens, 50);
      assert.equal(afterNext.outputTokens, 30);
      await store.dispose(2000);
    }

    // 2. Legacy v4 -> v5 with prefix_cache_hits_total (also one-time zero-delta rebaseline, then normal growth)
    {
      const f = path.join(tmpDir, 'v4-to-v5-prefix-hits.json');
      writeLegacyV4(f);
      const store = new TokenStore({ filePath: f });
      store.observeEngine('spark-1', 'DGX Spark 1', makeEngine({
        id: 'spark-1:8000',
        nodeId: 'spark-1',
        port: 8000,
        backend: 'vllm',
        model: 'Qwen3-32B',
        promptTokensTotal: 100,
        cachedTokensTotal: 75,
        outputTokensTotal: 25,
        perModelTokens: [],
        extra: { cachedMetricSource: 'prefix_cache_hits_total' },
      }));
      assert.equal(store.getLifetimeTotals().cachedTokens, 60, 'prefix_cache_hits_total adoption must zero-delta rebaseline (keep 60)');

      store.observeEngine('spark-1', 'DGX Spark 1', makeEngine({
        id: 'spark-1:8000',
        nodeId: 'spark-1',
        port: 8000,
        backend: 'vllm',
        model: 'Qwen3-32B',
        promptTokensTotal: 120,
        cachedTokensTotal: 85,
        outputTokensTotal: 30,
        perModelTokens: [],
        extra: { cachedMetricSource: 'prefix_cache_hits_total' },
      }));
      assert.equal(store.getLifetimeTotals().cachedTokens, 70, 'subsequent prefix_cache_hits_total growth 75->85 must add +10');
      await store.dispose(2000);
    }

    // 3. Legacy v4 -> dropout poll (cached: null) -> save/reload -> v5 prompt_tokens_cached_total still rebaselines cleanly
    {
      const f = path.join(tmpDir, 'v4-dropout-reload-v5.json');
      writeLegacyV4(f);
      const s1 = new TokenStore({ filePath: f });
      s1.observeEngine('spark-1', 'DGX Spark 1', makeEngine({
        id: 'spark-1:8000',
        nodeId: 'spark-1',
        port: 8000,
        backend: 'vllm',
        model: 'Qwen3-32B',
        promptTokensTotal: 100,
        cachedTokensTotal: null,
        outputTokensTotal: 25,
        perModelTokens: [],
        extra: {},
      }));
      assert.equal(await s1.dispose(2000), true);

      const s2 = new TokenStore({ filePath: f });
      s2.observeEngine('spark-1', 'DGX Spark 1', makeEngine({
        id: 'spark-1:8000',
        nodeId: 'spark-1',
        port: 8000,
        backend: 'vllm',
        model: 'Qwen3-32B',
        promptTokensTotal: 100,
        cachedTokensTotal: 30,
        outputTokensTotal: 25,
        perModelTokens: [],
        extra: { cachedMetricSource: 'prompt_tokens_cached_total' },
      }));
      assert.equal(s2.getLifetimeTotals().cachedTokens, 60, 'dropout + reload between v4 and first v5 cached sample must still rebaseline cleanly');
      await s2.dispose(1000);
    }

    // 4. Genuine restart control on first v5 sample after legacy v4 (prompt/output drop -> MUST count as genuine restart!)
    for (const mode of ['both-drop', 'output-only-drop'] as const) {
      const f = path.join(tmpDir, `v4-genuine-restart-${mode}.json`);
      writeLegacyV4(f);
      const store = new TokenStore({ filePath: f });
      const p = mode === 'both-drop' ? 20 : 100;
      const c = 10;
      const o = 5;
      store.observeEngine('spark-1', 'DGX Spark 1', makeEngine({
        id: 'spark-1:8000',
        nodeId: 'spark-1',
        port: 8000,
        backend: 'vllm',
        model: 'Qwen3-32B',
        promptTokensTotal: p,
        cachedTokensTotal: c,
        outputTokensTotal: o,
        perModelTokens: [],
        extra: { cachedMetricSource: 'prompt_tokens_cached_total' },
      }));
      const life = store.getLifetimeTotals();
      assert.equal(life.promptTokens, 100 + p, `${mode}: genuine restart must count new-epoch prompt`);
      assert.equal(life.cachedTokens, 60 + c, `${mode}: genuine restart must count new-epoch cached (70)`);
      assert.equal(life.outputTokens, 25 + o, `${mode}: genuine restart must count new-epoch output (30)`);
      await store.dispose(1000);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test(`TokenStore rejects implausible peak decode (>${MAX_PLAUSIBLE_DECODE_TPS}) and prefill (>${MAX_PLAUSIBLE_PREFILL_TPS}) TPS while preserving valid peaks`, async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-peaks-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  const store = new TokenStore({ filePath });
  try {
    // Tick 1: bogus 59,108 decode & 718,174 prefill peaks must be ignored
    store.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:omlx:8888',
        nodeId: 'studio-1',
        backend: 'omlx',
        model: 'Qwen3-32B-MLX-4bit',
        decodeTps: 59_108,
        prefillTps: 718_174,
        promptTokensTotal: 1_000,
        cachedTokensTotal: 200,
        outputTokensTotal: 100,
      }),
    );
    let row = store.getRows()[0];
    assert.equal(row.peakDecodeTps, 0, 'decodeTps > MAX_PLAUSIBLE_DECODE_TPS must not set row peak');
    assert.equal(row.peakPrefillTps, 0, 'prefillTps > MAX_PLAUSIBLE_PREFILL_TPS must not set row peak');
    let day = store.getSummary().dailyHistory?.[0];
    assert.ok(day, 'daily bucket must be created');
    assert.equal(day.peakDecodeTps, null, 'implausible decode must leave daily peakDecodeTps null');
    assert.equal(day.peakPrefillTps, null, 'implausible prefill must leave daily peakPrefillTps null');

    // Tick 2: plausible peaks recorded cleanly on both row and daily bucket
    store.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:omlx:8888',
        nodeId: 'studio-1',
        backend: 'omlx',
        model: 'Qwen3-32B-MLX-4bit',
        decodeTps: 142.6,
        prefillTps: 2_450.5,
        promptTokensTotal: 2_000,
        cachedTokensTotal: 400,
        outputTokensTotal: 250,
      }),
    );
    row = store.getRows()[0];
    assert.equal(row.peakDecodeTps, 142.6);
    assert.equal(row.peakPrefillTps, 2_450.5);
    day = store.getSummary().dailyHistory?.[0];
    assert.equal(day?.peakDecodeTps, 142.6);
    assert.equal(day?.peakPrefillTps, 2_450.5);

    // Tick 3: boundary values right at MAX_PLAUSIBLE_* accepted; +1 above (and legacy TensorFold bursts) rejected
    store.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:omlx:8888',
        nodeId: 'studio-1',
        backend: 'omlx',
        model: 'Qwen3-32B-MLX-4bit',
        decodeTps: MAX_PLAUSIBLE_DECODE_TPS + 1,
        prefillTps: MAX_PLAUSIBLE_PREFILL_TPS + 1,
        promptTokensTotal: 2_500,
        cachedTokensTotal: 500,
        outputTokensTotal: 300,
      }),
    );
    row = store.getRows()[0];
    assert.equal(row.peakDecodeTps, 142.6, 'implausible spike must never overwrite valid peak');
    assert.equal(row.peakPrefillTps, 2_450.5, 'implausible prefill spike must never overwrite valid peak');
    assert.equal(row.outputTokens, 300, 'tokens must still be counted even when TPS spike is rejected');

    // Tick 4: legacy TensorFold completion burst (4,355.5 decode) & cached prefill burst (33,148.4) rejected;
    // values right at MAX_PLAUSIBLE_DECODE_TPS (2,500) / MAX_PLAUSIBLE_PREFILL_TPS (25,000) accepted
    store.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:omlx:8888',
        nodeId: 'studio-1',
        backend: 'omlx',
        model: 'Qwen3-32B-MLX-4bit',
        decodeTps: 4_355.5,
        prefillTps: 33_148.4,
        promptTokensTotal: 2_700,
        cachedTokensTotal: 550,
        outputTokensTotal: 350,
      }),
    );
    row = store.getRows()[0];
    assert.equal(row.peakDecodeTps, 142.6, '4,355.5 TensorFold burst must be rejected under 2,500 ceiling');
    assert.equal(row.peakPrefillTps, 2_450.5, '33,148.4 prefill burst must be rejected under 25,000 ceiling');

    store.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:omlx:8888',
        nodeId: 'studio-1',
        backend: 'omlx',
        model: 'Qwen3-32B-MLX-4bit',
        decodeTps: MAX_PLAUSIBLE_DECODE_TPS,
        prefillTps: MAX_PLAUSIBLE_PREFILL_TPS,
        promptTokensTotal: 3_000,
        cachedTokensTotal: 600,
        outputTokensTotal: 400,
      }),
    );
    row = store.getRows()[0];
    assert.equal(row.peakDecodeTps, MAX_PLAUSIBLE_DECODE_TPS);
    assert.equal(row.peakPrefillTps, MAX_PLAUSIBLE_PREFILL_TPS);
  } finally {
    await store.dispose(1000);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore v5->v6 load sanitizes legacy bogus peaks, preserves 100% of All-Time totals, and does NOT backfill undated history into dailyBuckets (P1-5)', async (t) => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-v5v6-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  try {
    const day1Ts = Date.parse('2026-12-22T14:30:00.000Z');
    const day2Ts = Date.parse('2026-12-24T18:45:00.000Z');
    const legacyV5 = {
      schemaVersion: 5,
      savedAt: day2Ts,
      rows: [
        {
          key: 'studio-1::omlx::Qwen3-32B-MLX-4bit',
          nodeId: 'studio-1',
          nodeName: 'Mac Studio 1',
          backend: 'omlx',
          model: 'Qwen3-32B-MLX-4bit',
          promptTokens: 172_000,
          uncachedPromptTokens: 72_000,
          cachedTokens: 100_000,
          outputTokens: 16_000_000,
          peakDecodeTps: 59_108,
          peakPrefillTps: 718_174,
          lastUpdatedTs: day1Ts,
        },
        {
          key: 'spark-1::ds41-fast::DeepSeek-V4.1-Pro',
          nodeId: 'spark-1',
          nodeName: 'DGX Spark 1',
          backend: 'ds41-fast',
          model: 'DeepSeek-V4.1-Pro',
          promptTokens: 500_000,
          uncachedPromptTokens: 200_000,
          cachedTokens: 300_000,
          outputTokens: 50_000,
          peakDecodeTps: 84.2,
          peakPrefillTps: 1_850.0,
          lastUpdatedTs: day2Ts,
        },
      ],
      engineBaselines: {
        'studio-1::studio-1:omlx:8888::omlx': {
          prompt: 172_000,
          cached: 100_000,
          output: 16_000_000,
          lastSeenTs: day1Ts,
        },
      },
    };
    fs.writeFileSync(filePath, JSON.stringify(legacyV5, null, 2));

    const store = new TokenStore({ filePath });
    const rowsByModel = Object.fromEntries(store.getRows().map((r) => [r.model, r]));

    // 1. Corrupted legacy peaks sanitized to 0; valid peaks preserved
    assert.equal(rowsByModel['Qwen3-32B-MLX-4bit'].peakDecodeTps, 0, 'legacy 59108 decode peak must be sanitized to 0');
    assert.equal(rowsByModel['Qwen3-32B-MLX-4bit'].peakPrefillTps, 0, 'legacy 718174 prefill peak must be sanitized to 0');
    assert.equal(rowsByModel['DeepSeek-V4.1-Pro'].peakDecodeTps, 84.2, 'valid legacy decode peak must be preserved');
    assert.equal(rowsByModel['DeepSeek-V4.1-Pro'].peakPrefillTps, 1_850, 'valid legacy prefill peak must be preserved');

    // 2. 100% of historical All-Time token counts & costs preserved untouched
    assert.equal(rowsByModel['Qwen3-32B-MLX-4bit'].promptTokens, 172_000);
    assert.equal(rowsByModel['Qwen3-32B-MLX-4bit'].uncachedPromptTokens, 72_000);
    assert.equal(rowsByModel['Qwen3-32B-MLX-4bit'].cachedTokens, 100_000);
    assert.equal(rowsByModel['Qwen3-32B-MLX-4bit'].outputTokens, 16_000_000);
    assert.equal(rowsByModel['DeepSeek-V4.1-Pro'].outputTokens, 50_000);

    // 3. v5->v6 load MUST leave dailyHistory empty (never dumping lifetime totals into lastUpdatedTs)
    const summary = store.getSummary();
    assert.equal(summary.firstRecordedAt, day1Ts);
    assert.equal(summary.promptTokens, 672_000);
    assert.equal(summary.outputTokens, 16_050_000);
    assert.deepEqual(summary.dailyHistory, [], 'v5 migration must leave dailyBuckets empty');
    assert.equal(summary.hasUndatedLegacyTotals, true);
    assert.equal(summary.measuredDailySince, null);
    const lifetimeCost = estimateFleetTokenCosts(store.getRows(), summary);
    assert.ok(lifetimeCost.totalCostUsd > 0, 'All-Time lifetime cost must remain intact');

    // 4. Flush (marked dirty by sanitization + v5->v6 upgrade) and verify persisted v6 on disk
    assert.equal(await store.dispose(2000), true);
    const saved = JSON.parse(fs.readFileSync(filePath, 'utf8'));
    assert.equal(saved.schemaVersion, 6);
    assert.equal(saved.dailyBuckets, undefined, 'upgraded v6 file must not persist backfilled dailyBuckets');
    assert.equal(saved.hasUndatedLegacyTotals, true);

    // 5. Reload from disk and verify strictly measured v6 deltas populate dailyHistory cleanly
    const reloaded = new TokenStore({ filePath });
    const reloadedSummary = reloaded.getSummary();
    assert.deepEqual(reloadedSummary.dailyHistory, []);
    assert.equal(reloadedSummary.hasUndatedLegacyTotals, true);
    assert.equal(reloadedSummary.outputTokens, 16_050_000);

    const day3Ts = Date.parse('2026-12-25T10:00:00.000Z');
    t.mock.method(Date, 'now', () => day3Ts);
    reloaded.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:omlx:8888',
        nodeId: 'studio-1',
        backend: 'omlx',
        model: 'Qwen3-32B-MLX-4bit',
        promptIncludesCached: true,
        promptTokensTotal: 173_000, // +1,000 measured delta
        cachedTokensTotal: 100_400, // +400 measured delta
        outputTokensTotal: 16_000_250, // +250 measured delta
        decodeTps: 62.5,
        prefillTps: 450,
      }),
    );
    const afterDelta = reloaded.getSummary();
    assert.equal(afterDelta.dailyHistory?.length, 1);
    assert.equal(afterDelta.dailyHistory?.[0].date, '2026-12-25');
    assert.equal(afterDelta.dailyHistory?.[0].promptTokens, 1_000);
    assert.equal(afterDelta.dailyHistory?.[0].cachedTokens, 400);
    assert.equal(afterDelta.dailyHistory?.[0].uncachedPromptTokens, 600);
    assert.equal(afterDelta.dailyHistory?.[0].outputTokens, 250);
    assert.equal(afterDelta.measuredDailySince, '2026-12-25');
    assert.equal(afterDelta.hasUndatedLegacyTotals, true);
    await reloaded.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore v6 load sanitizes legacy TensorFold decode bursts (4,355.5 / 3,149.9) and prefill bursts (70,113.8 / 33,148.4) without losing tokens', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-tf-sanitize-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  try {
    const ts = Date.parse('2026-12-26T18:00:00.000Z');
    const persistedV6 = {
      schemaVersion: 6,
      savedAt: ts,
      rows: [
        {
          key: 'dgx3::tensorfold::DeepSeek-V3.1-FP8',
          nodeId: 'dgx3',
          nodeName: 'DGX Spark 3',
          backend: 'tensorfold',
          model: 'DeepSeek-V3.1-FP8',
          promptTokens: 2_500_000,
          uncachedPromptTokens: 400_000,
          cachedTokens: 2_100_000,
          outputTokens: 185_000,
          peakDecodeTps: 4_355.5,
          peakPrefillTps: 70_113.8,
          firstSeenTs: ts,
          lastUpdatedTs: ts,
        },
        {
          key: 'dgx3::tensorfold::Qwen3-235B',
          nodeId: 'dgx3',
          nodeName: 'DGX Spark 3',
          backend: 'tensorfold',
          model: 'Qwen3-235B',
          promptTokens: 1_200_000,
          uncachedPromptTokens: 300_000,
          cachedTokens: 900_000,
          outputTokens: 92_000,
          peakDecodeTps: 3_149.9,
          peakPrefillTps: 33_148.4,
          firstSeenTs: ts,
          lastUpdatedTs: ts,
        },
        {
          key: 'dgx1::vllm::Qwen3-32B',
          nodeId: 'dgx1',
          nodeName: 'DGX Spark 1',
          backend: 'vllm',
          model: 'Qwen3-32B',
          promptTokens: 800_000,
          uncachedPromptTokens: 250_000,
          cachedTokens: 550_000,
          outputTokens: 64_000,
          peakDecodeTps: 660.0,
          peakPrefillTps: 5_200.0,
          firstSeenTs: ts,
          lastUpdatedTs: ts,
        },
      ],
      dailyBuckets: {
        '2026-12-26': {
          date: '2026-12-26',
          promptTokens: 4_500_000,
          uncachedPromptTokens: 950_000,
          cachedTokens: 3_550_000,
          outputTokens: 341_000,
          estimatedCostUsd: 1.25,
          cacheSavingsUsd: 0.4,
          peakDecodeTps: 4_355.5,
          peakPrefillTps: 70_113.8,
        },
      },
    };
    fs.writeFileSync(filePath, JSON.stringify(persistedV6, null, 2));

    const store = new TokenStore({ filePath });
    const rowsByModel = Object.fromEntries(store.getRows().map((r) => [r.model, r]));
    assert.equal(rowsByModel['DeepSeek-V3.1-FP8'].peakDecodeTps, 0);
    assert.equal(rowsByModel['DeepSeek-V3.1-FP8'].peakPrefillTps, 0);
    assert.equal(rowsByModel['DeepSeek-V3.1-FP8'].outputTokens, 185_000);
    assert.equal(rowsByModel['Qwen3-235B'].peakDecodeTps, 0);
    assert.equal(rowsByModel['Qwen3-235B'].peakPrefillTps, 0);
    assert.equal(rowsByModel['Qwen3-235B'].outputTokens, 92_000);
    assert.equal(rowsByModel['Qwen3-32B'].peakDecodeTps, 660.0);
    assert.equal(rowsByModel['Qwen3-32B'].peakPrefillTps, 5_200.0);

    const summary = store.getSummary();
    assert.equal(summary.outputTokens, 341_000);
    assert.equal(summary.promptTokens, 4_500_000);
    assert.equal(summary.dailyHistory?.[0]?.peakDecodeTps, null);
    assert.equal(summary.dailyHistory?.[0]?.peakPrefillTps, null);

    assert.equal(await store.dispose(2000), true);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore dailyBuckets accumulates multi-day deltas, enforces 90-day retention cap, and persists across reload', async (t) => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-daily-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  try {
    let now = Date.parse('2026-12-20T10:00:00.000Z');
    t.mock.method(Date, 'now', () => now);

    const store = new TokenStore({ filePath });

    // Day 1 (2026-12-20): initial tokens
    store.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:vllm:8000',
        nodeId: 'spark-1',
        backend: 'vllm',
        model: 'Qwen3-32B',
        promptIncludesCached: true,
        promptTokensTotal: 1_000,
        cachedTokensTotal: 200,
        outputTokensTotal: 100,
        decodeTps: 65,
        prefillTps: 800,
      }),
    );

    // Day 2 (2026-12-21): incremental delta (+500 prompt, +150 cached, +80 output)
    now = Date.parse('2026-12-21T15:00:00.000Z');
    store.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:vllm:8000',
        nodeId: 'spark-1',
        backend: 'vllm',
        model: 'Qwen3-32B',
        promptIncludesCached: true,
        promptTokensTotal: 1_500,
        cachedTokensTotal: 350,
        outputTokensTotal: 180,
        decodeTps: 72,
        prefillTps: 950,
      }),
    );

    // Day 3 (2026-12-22): second model adds tokens
    now = Date.parse('2026-12-22T09:00:00.000Z');
    store.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:vllm:8001',
        nodeId: 'spark-1',
        backend: 'vllm',
        model: 'DeepSeek-V4.1-Pro',
        promptIncludesCached: true,
        promptTokensTotal: 4_000,
        cachedTokensTotal: 1_000,
        outputTokensTotal: 500,
        decodeTps: 50,
        prefillTps: 600,
      }),
    );

    const summary = store.getSummary();
    assert.equal(summary.firstRecordedAt, Date.parse('2026-12-20T10:00:00.000Z'));
    assert.equal(summary.dailyHistory?.length, 3);
    assert.deepEqual(
      summary.dailyHistory?.map((d) => d.date),
      ['2026-12-20', '2026-12-21', '2026-12-22'],
    );
    assert.equal(summary.dailyHistory?.[0].promptTokens, 1_000);
    assert.equal(summary.dailyHistory?.[0].uncachedPromptTokens, 800);
    assert.equal(summary.dailyHistory?.[0].cachedTokens, 200);
    assert.equal(summary.dailyHistory?.[0].outputTokens, 100);
    assert.equal(summary.dailyHistory?.[0].peakDecodeTps, 65);

    assert.equal(summary.dailyHistory?.[1].promptTokens, 500);
    assert.equal(summary.dailyHistory?.[1].uncachedPromptTokens, 350);
    assert.equal(summary.dailyHistory?.[1].cachedTokens, 150);
    assert.equal(summary.dailyHistory?.[1].outputTokens, 80);
    assert.equal(summary.dailyHistory?.[1].peakDecodeTps, 72);

    assert.equal(summary.dailyHistory?.[2].outputTokens, 500);
    assert.equal(summary.dailyHistory?.[2].models?.[0]?.model, 'DeepSeek-V4.1-Pro');

    // Persist and reload cleanly
    assert.equal(await store.dispose(2000), true);
    const reloaded = new TokenStore({ filePath });
    const reloadedSummary = reloaded.getSummary();
    assert.equal(reloadedSummary.dailyHistory?.length, 3);
    assert.equal(reloadedSummary.dailyHistory?.[1].outputTokens, 80);
    assert.equal(reloadedSummary.firstRecordedAt, Date.parse('2026-12-20T10:00:00.000Z'));
    await reloaded.dispose(1000);

    // 90-day retention cap: seed 95 distinct UTC days and verify only the 90 most recent remain
    const capPath = path.join(tmpDir, 'tokens-90cap.json');
    const capStore = new TokenStore({ filePath: capPath });
    const baseMs = Date.parse('2026-06-01T12:00:00.000Z');
    let cumOut = 0;
    for (let d = 0; d < 95; d++) {
      now = baseMs + d * 86_400_000;
      cumOut += 10;
      capStore.observeEngine(
        'spark-1',
        'DGX Spark 1',
        makeEngine({
          id: 'spark-1:vllm:8000',
          nodeId: 'spark-1',
          backend: 'vllm',
          model: 'Qwen3-32B',
          promptIncludesCached: true,
          promptTokensTotal: cumOut * 5,
          cachedTokensTotal: 0,
          outputTokensTotal: cumOut,
        }),
      );
    }
    const capHistory = capStore.getSummary().dailyHistory ?? [];
    assert.equal(capHistory.length, 90, 'dailyHistory must enforce 90-day retention cap');
    assert.equal(capHistory[0].date, new Date(baseMs + 5 * 86_400_000).toISOString().slice(0, 10));
    assert.equal(capHistory[89].date, new Date(baseMs + 94 * 86_400_000).toISOString().slice(0, 10));
    assert.equal(await capStore.dispose(2000), true);

    const capReloaded = new TokenStore({ filePath: capPath });
    assert.equal(capReloaded.getSummary().dailyHistory?.length, 90);
    await capReloaded.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('parseOpenRouterModelsPayload converts USD/token * 1e6, handles missing cache read, clamps cached <= input, and rejects invalid/variant entries', () => {
  const payload = {
    data: [
      {
        id: 'DeepSeek/DeepSeek-V4.1-Flash-1214',
        name: 'DeepSeek V4.1 Flash',
        pricing: {
          prompt: '0.00000002',
          completion: '0.0000001',
          input_cache_read: '0.000000018',
        },
      },
      {
        id: 'qwen/qwen4-35b-a3b',
        name: 'Qwen4 35B-A3B',
        pricing: {
          prompt: '0.00000002',
          completion: '0.00000015',
          // Omitted input_cache_read -> cachedInputPer1M === inputPer1M & hasCacheDiscount: false
        },
      },
      {
        id: 'acme/clamped-cache-model',
        name: 'Clamped Cache Model',
        pricing: {
          prompt: '0.0000002',
          completion: '0.0000008',
          // Higher cache read than input -> must clamp cachedInputPer1M <= inputPer1M
          input_cache_read: '0.0000005',
        },
      },
      {
        id: 'acme/numeric-pricing-model',
        pricing: {
          prompt: 0.000001,
          completion: 0.000003,
          input_cache_read: 0.00000025,
        },
      },
      // Rejected entries:
      { id: 'bad/nan', pricing: { prompt: 'NaN', completion: '0.000001' } },
      { id: 'bad/negative', pricing: { prompt: '-0.000001', completion: '0.000001' } },
      { id: 'bad/inf', pricing: { prompt: 'Infinity', completion: '0.000001' } },
      { id: 'bad/missing-pricing' },
      { id: '   ', pricing: { prompt: '0.000001', completion: '0.000001' } },
      { id: 'bad/zero-free', pricing: { prompt: '0', completion: '0' } },
      { id: 'qwen/qwen4-35b-a3b:free', pricing: { prompt: '0.00000001', completion: '0.00000005' } },
      { id: 'openai/gpt-6.3-astra:batch', pricing: { prompt: '0.000004', completion: '0.00002' } },
      { id: 'meta/muse-glimmer-1.5:tee', pricing: { prompt: '0.0000005', completion: '0.000002' } },
      null,
      42,
    ],
  };

  const parsed = parseOpenRouterModelsPayload(payload);
  assert.deepEqual(Object.keys(parsed).sort(), [
    'acme/clamped-cache-model',
    'acme/numeric-pricing-model',
    'deepseek/deepseek-v4.1-flash-1214',
    'qwen/qwen4-35b-a3b',
  ]);

  const ds = parsed['deepseek/deepseek-v4.1-flash-1214'];
  assert.equal(ds.inputPer1M, 0.02);
  assert.equal(ds.cachedInputPer1M, 0.018);
  assert.equal(ds.outputPer1M, 0.10);
  assert.equal(ds.hasCacheDiscount, true);
  assert.equal(ds.sourceId, 'DeepSeek/DeepSeek-V4.1-Flash-1214');
  assert.equal(ds.name, 'DeepSeek V4.1 Flash');

  const qwen4 = parsed['qwen/qwen4-35b-a3b'];
  assert.equal(qwen4.inputPer1M, 0.02);
  assert.equal(qwen4.cachedInputPer1M, 0.02);
  assert.equal(qwen4.outputPer1M, 0.15);
  assert.equal(qwen4.hasCacheDiscount, false);

  const clamped = parsed['acme/clamped-cache-model'];
  assert.equal(clamped.inputPer1M, 0.2);
  assert.equal(clamped.cachedInputPer1M, 0.2, 'cachedInputPer1M must clamp to <= inputPer1M');
  assert.equal(clamped.hasCacheDiscount, false, 'clamped cached === input must report hasCacheDiscount: false');

  const numeric = parsed['acme/numeric-pricing-model'];
  assert.equal(numeric.inputPer1M, 1);
  assert.equal(numeric.cachedInputPer1M, 0.25);
  assert.equal(numeric.outputPer1M, 3);
  assert.equal(numeric.hasCacheDiscount, true);

  // Malformed root payloads must safely return {}
  assert.deepEqual(parseOpenRouterModelsPayload(null), {});
  assert.deepEqual(parseOpenRouterModelsPayload('not-an-object'), {});
  assert.deepEqual(parseOpenRouterModelsPayload({ data: 'not-an-array' }), {});
});

test('Live PricingRateOverrides flow through estimateTokenRowCost, estimateFleetTokenCosts, and effective rate card helpers', () => {
  const qwenRow: TokenTotalRow = {
    key: 'studio-1::mlx-serve::Qwen4-35B-A3B-4bit',
    nodeId: 'studio-1',
    nodeName: 'Mac Studio 1',
    backend: 'mlx-serve',
    model: 'Qwen4-35B-A3B-4bit',
    promptTokens: 3_000_000,
    uncachedPromptTokens: 1_000_000,
    cachedTokens: 2_000_000,
    outputTokens: 1_000_000,
    peakDecodeTps: 90,
    peakPrefillTps: 1_200,
    lastUpdatedTs: Date.now(),
  };

  // Baseline (built-in OpenRouter snapshot): qwen4-35b-a3b $0.02 / $0.02 (no cache disc) / $0.15
  // 1M uncached ($0.02) + 2M cached ($0.04) + 1M output ($0.15) = $0.21, savings = $0
  const baseRowEst = estimateTokenRowCost(qwenRow);
  assert.equal(baseRowEst.profile.id, 'qwen4-35b-a3b');
  assert.equal(baseRowEst.profile.hasCacheDiscount, false);
  assert.ok(Math.abs(baseRowEst.totalCostUsd - 0.21) < 1e-9);
  assert.equal(baseRowEst.cacheSavingsUsd, 0);

  const baseFleet = estimateFleetTokenCosts([qwenRow]);
  assert.ok(Math.abs(baseFleet.totalCostUsd - 0.21) < 1e-9);
  const baseGpt = baseFleet.frontierComparisons.find((f) => f.benchmark.id === 'gpt-6-3-astra');
  assert.ok(baseGpt, 'gpt-6-3-astra frontier benchmark must exist');
  // GPT-6.3 Astra baseline: 1M*$8 + 2M*$0.40 + 1M*$40 = $48.80
  assert.ok(Math.abs(baseGpt.totalCostUsd - 48.8) < 1e-9);

  // Live OpenRouter override: Qwen4 changes to $0.10 in / $0.02 cached / $0.50 out;
  // GPT-6.3 Astra drops to $5.00 in / $0.25 cached / $25.00 out;
  // plus a custom catalog slug not in MODEL_PRICING_PROFILES.
  const overrides: PricingRateOverrides = {
    'qwen/qwen4-35b-a3b': {
      inputPer1M: 0.10,
      cachedInputPer1M: 0.02,
      outputPer1M: 0.50,
      hasCacheDiscount: true,
      sourceId: 'qwen/qwen4-35b-a3b',
    },
    'openai/gpt-6.3-astra': {
      inputPer1M: 5.0,
      cachedInputPer1M: 0.25,
      outputPer1M: 25.0,
      hasCacheDiscount: true,
      sourceId: 'openai/gpt-6.3-astra',
    },
    'acme/special-12b': {
      inputPer1M: 0.40,
      cachedInputPer1M: 0.40,
      outputPer1M: 1.20,
      hasCacheDiscount: false,
      sourceId: 'acme/special-12b',
      name: 'Acme Special 12B',
    },
  };

  // Effective profile helpers reflect live overrides
  const effProfiles = getEffectiveModelProfiles(overrides);
  const effQwen4 = effProfiles.find((p) => p.id === 'qwen4-35b-a3b');
  assert.equal(effQwen4?.inputPer1M, 0.10);
  assert.equal(effQwen4?.cachedInputPer1M, 0.02);
  assert.equal(effQwen4?.outputPer1M, 0.50);
  assert.equal(effQwen4?.hasCacheDiscount, true);

  const effFrontiers = getEffectiveFrontierBenchmarks(overrides);
  const effGpt = effFrontiers.find((f) => f.id === 'gpt-6-3-astra');
  assert.equal(effGpt?.inputPer1M, 5.0);
  assert.equal(effGpt?.cachedInputPer1M, 0.25);
  assert.equal(effGpt?.outputPer1M, 25.0);

  // Row cost updates immediately: 1M*$0.10 + 2M*$0.02 + 1M*$0.50 = $0.64; cache savings = 2M*($0.10-$0.02) = $0.16
  const liveRowEst = estimateTokenRowCost(qwenRow, overrides);
  assert.ok(Math.abs(liveRowEst.totalCostUsd - 0.64) < 1e-9);
  assert.ok(Math.abs(liveRowEst.cacheSavingsUsd - 0.16) < 1e-9);

  // Fleet total cost, frontier comparison total, and multiplierVsMatched all update cleanly
  const liveFleet = estimateFleetTokenCosts([qwenRow], null, overrides);
  assert.ok(Math.abs(liveFleet.totalCostUsd - 0.64) < 1e-9);
  assert.ok(Math.abs(liveFleet.cacheSavingsUsd - 0.16) < 1e-9);
  const liveGpt = liveFleet.frontierComparisons.find((f) => f.benchmark.id === 'gpt-6-3-astra');
  assert.ok(liveGpt);
  // 1M*$5 + 2M*$0.25 + 1M*$25 = $30.50; multiplier = 30.50 / 0.64
  assert.ok(Math.abs(liveGpt.totalCostUsd - 30.5) < 1e-9);
  assert.ok(
    liveGpt.multiplierVsMatched !== null &&
      Math.abs(liveGpt.multiplierVsMatched - 30.5 / 0.64) < 1e-9,
  );
  assert.notEqual(
    liveGpt.multiplierVsMatched,
    baseGpt.multiplierVsMatched,
    'frontier multiplier must change when live overrides update rates',
  );

  // Direct OpenRouter catalog match works for an uncurated slug
  const customRow: TokenTotalRow = {
    ...qwenRow,
    key: 'spark-1::vllm::acme/special-12b',
    model: 'acme/special-12b',
  };
  const customEst = estimateTokenRowCost(customRow, overrides);
  assert.equal(customEst.profile.id, 'openrouter:acme/special-12b');
  assert.equal(customEst.profile.hasCacheDiscount, false);
  // 1M*$0.40 + 2M*$0.40 + 1M*$1.20 = $2.40
  assert.ok(Math.abs(customEst.totalCostUsd - 2.40) < 1e-9);
});

test('PricingStore live fetch, atomic 0600 cache reload, air-gap zero-fetch, cooldown, fallback, and compact projection', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-pricing-store-'));
  try {
    // Build a synthetic OpenRouter catalog with curated models + 400 unused models + 1 custom active model
    const catalogData: Array<{
      id: string;
      name: string;
      pricing: { prompt: string; completion: string; input_cache_read?: string };
    }> = [
      {
        id: 'qwen/qwen4-35b-a3b',
        name: 'Qwen4 35B-A3B',
        pricing: { prompt: '0.00000003', completion: '0.00000018' },
      },
      {
        id: 'deepseek/deepseek-v4.1-flash-1214',
        name: 'DeepSeek V4.1 Flash',
        pricing: {
          prompt: '0.000000025',
          completion: '0.00000012',
          input_cache_read: '0.00000001',
        },
      },
      {
        id: 'openai/gpt-6.3-astra',
        name: 'GPT-6.3 Astra',
        pricing: {
          prompt: '0.0000075',
          completion: '0.000038',
          input_cache_read: '0.00000035',
        },
      },
      {
        id: 'acme/active-custom-model',
        name: 'Acme Active Custom',
        pricing: {
          prompt: '0.0000005',
          completion: '0.0000015',
          input_cache_read: '0.0000001',
        },
      },
    ];
    for (let i = 0; i < 400; i++) {
      catalogData.push({
        id: `unused-org/unused-model-${i}`,
        name: `Unused Model ${i}`,
        pricing: { prompt: '0.0000005', completion: '0.000001' },
      });
    }

    // 1. Live fetch + atomic 0600 cache persistence + compact getClientPricingState() projection
    const nestedDir = path.join(tmpDir, 'cfg-nested');
    const cacheFile = path.join(nestedDir, 'pricing-cache.json');
    let fetchCalls = 0;
    const okFetch = (async () => {
      fetchCalls += 1;
      return new Response(JSON.stringify({ data: catalogData }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });
    }) as unknown as typeof fetch;

    const store1 = new PricingStore({
      filePath: cacheFile,
      enabled: true,
      fetchImpl: okFetch,
      refreshCooldownMs: 60_000,
    });
    assert.equal(store1.getClientPricingState().source, 'builtin-snapshot');

    const res1 = await store1.refresh();
    assert.equal(res1.ok, true);
    assert.equal(fetchCalls, 1);
    assert.equal(res1.state.source, 'openrouter-live');
    assert.equal(res1.state.syncEnabled, true);
    assert.equal(res1.state.modelCount, 404);
    assert.equal(res1.state.lastError, null);
    assert.ok(typeof res1.state.fetchedAt === 'number' && res1.state.fetchedAt > 0);
    assert.equal(Object.keys(store1.getRates()).length, 404);

    // Compact projection must NOT dump the 400 unused models into snapshots
    const clientState = store1.getClientPricingState(['acme/active-custom-model', 'nonexistent/model']);
    const projectedKeys = Object.keys(clientState.rates).sort();
    assert.deepEqual(projectedKeys, [
      'acme/active-custom-model',
      'deepseek/deepseek-v4.1-flash-1214',
      'openai/gpt-6.3-astra',
      'qwen/qwen4-35b-a3b',
    ]);
    assert.equal(clientState.rates['qwen/qwen4-35b-a3b'].inputPer1M, 0.03);
    assert.equal(clientState.rates['qwen/qwen4-35b-a3b'].cachedInputPer1M, 0.03);
    assert.equal(clientState.rates['qwen/qwen4-35b-a3b'].hasCacheDiscount, false);
    assert.ok(
      Buffer.byteLength(JSON.stringify(clientState), 'utf8') < 3072,
      'projected client pricing state must remain compact (< 3 KB)',
    );

    // Verify atomic 0600 file permissions and 0700 parent directory
    assert.equal(fs.existsSync(cacheFile), true);
    assert.equal(fs.statSync(cacheFile).mode & 0o777, 0o600, 'pricing-cache.json must be 0600');
    assert.equal(fs.statSync(nestedDir).mode & 0o777, 0o700, 'newly created parent dir must be 0700');

    // 2. Rate-limit cooldown blocks non-forced refresh without calling fetchImpl; force=true bypasses cooldown
    const rateLimited = await store1.refresh(false);
    assert.equal(rateLimited.ok, false);
    assert.equal(rateLimited.rateLimited, true);
    assert.ok(typeof rateLimited.retryAfterMs === 'number' && rateLimited.retryAfterMs > 0);
    assert.equal(fetchCalls, 1, 'cooldown must prevent duplicate upstream fetch');

    const forced = await store1.refresh(true);
    assert.equal(forced.ok, true);
    assert.equal(fetchCalls, 2, 'refresh(true) must bypass cooldown');
    store1.dispose();

    // 3. Fresh store reloads persisted cache as "openrouter-cache"
    const store2 = new PricingStore({
      filePath: cacheFile,
      enabled: true,
      fetchImpl: (async () => {
        throw new Error('upstream down');
      }) as unknown as typeof fetch,
      refreshCooldownMs: 0,
    });
    const loadedState = store2.getClientPricingState();
    assert.equal(loadedState.source, 'openrouter-cache');
    assert.equal(loadedState.modelCount, 404);
    assert.equal(loadedState.rates['qwen/qwen4-35b-a3b']?.inputPer1M, 0.03);

    // Failed refresh preserves existing cached rates & source while recording lastError
    const failedRefresh = await store2.refresh(true);
    assert.equal(failedRefresh.ok, false);
    assert.equal(failedRefresh.state.source, 'openrouter-cache');
    assert.equal(failedRefresh.state.rates['qwen/qwen4-35b-a3b']?.inputPer1M, 0.03);
    assert.match(failedRefresh.state.lastError ?? '', /upstream down/);
    store2.dispose();

    // 4. Air-gap mode (enabled: false) guarantees ZERO fetch calls on start() and refresh(true)
    let airgapFetchCalls = 0;
    const airgapStore = new PricingStore({
      filePath: path.join(tmpDir, 'airgap-cache.json'),
      enabled: false,
      fetchImpl: (async () => {
        airgapFetchCalls += 1;
        return new Response(JSON.stringify({ data: catalogData }), { status: 200 });
      }) as unknown as typeof fetch,
    });
    airgapStore.start();
    const airgapRes = await airgapStore.refresh(true);
    assert.equal(airgapRes.ok, false);
    assert.equal(airgapFetchCalls, 0, 'enabled: false must NEVER invoke fetchImpl');
    assert.equal(airgapRes.state.source, 'builtin-snapshot');
    assert.equal(airgapRes.state.syncEnabled, false);
    airgapStore.dispose();

    // 5. Invalid/malformed upstream payloads & corrupt disk cache fall back cleanly to builtin-snapshot
    const corruptPath = path.join(tmpDir, 'corrupt-cache.json');
    fs.writeFileSync(corruptPath, '{not valid json', { mode: 0o600 });
    const badPayloads = [
      new Response('not-json', { status: 200 }),
      new Response(JSON.stringify({ data: [] }), { status: 200 }),
      new Response('service unavailable', { status: 503 }),
    ];
    let badIdx = 0;
    const fallbackStore = new PricingStore({
      filePath: corruptPath,
      enabled: true,
      refreshCooldownMs: 0,
      fetchImpl: (async () => badPayloads[badIdx++]) as unknown as typeof fetch,
    });
    assert.equal(
      fallbackStore.getClientPricingState().source,
      'builtin-snapshot',
      'corrupt cache file must fall back to builtin-snapshot',
    );
    for (let i = 0; i < badPayloads.length; i++) {
      const r = await fallbackStore.refresh(true);
      assert.equal(r.ok, false);
      assert.equal(r.state.source, 'builtin-snapshot');
      assert.ok(r.state.lastError && r.state.lastError.length > 0);
    }
    fallbackStore.dispose();
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore.recordFleetThroughput tracks lifetime & daily fleet peaks, rejects spikes, persists across reload, and sanitizes legacy fleetPeaks on load', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-fleet-peaks-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  try {
    const store = new TokenStore({ filePath });
    const day1Ts = Date.parse('2026-12-25T10:15:00.000Z');
    const day2Ts = Date.parse('2026-12-26T18:30:00.000Z');

    // 1. Reject non-finite, negative, zero, and implausible spikes without marking dirty
    store.recordFleetThroughput(Number.NaN, Number.POSITIVE_INFINITY, 4, day1Ts);
    store.recordFleetThroughput(-50, -100, 4, day1Ts);
    store.recordFleetThroughput(0, 0, 4, day1Ts);
    store.recordFleetThroughput(
      MAX_PLAUSIBLE_DECODE_TPS + 1,
      MAX_PLAUSIBLE_PREFILL_TPS + 1,
      1,
      day1Ts,
    );
    store.recordFleetThroughput(
      4 * MAX_PLAUSIBLE_DECODE_TPS + 0.1,
      4 * MAX_PLAUSIBLE_PREFILL_TPS + 0.1,
      4,
      day1Ts,
    );
    assert.equal(store.isDirty(), false, 'rejected fleet spikes must not mark store dirty');
    assert.equal(store.getSummary().peakFleetDecodeTps, null);
    assert.equal(store.getSummary().peakFleetPrefillTps, null);
    assert.equal(store.getSummary().dailyHistory?.length, 0);

    // 2. Record valid multi-node fleet peak on day 1 (e.g., 947.7 decode / 18,420.4 prefill across 4 nodes)
    store.recordFleetThroughput(947.74, 18_420.36, 4, day1Ts);
    assert.equal(store.isDirty(), true);
    let summary = store.getSummary();
    assert.equal(summary.peakFleetDecodeTps, 947.7);
    assert.equal(summary.peakFleetPrefillTps, 18_420.4);
    assert.equal(summary.peakFleetDecodeAt, day1Ts);
    assert.equal(summary.peakFleetPrefillAt, day1Ts);
    assert.equal(summary.dailyHistory?.length, 1);
    assert.equal(summary.dailyHistory?.[0].date, '2026-12-25');
    assert.equal(summary.dailyHistory?.[0].peakFleetDecodeTps, 947.7);
    assert.equal(summary.dailyHistory?.[0].peakFleetPrefillTps, 18_420.4);

    // 3. Lower reading on the same day does NOT overwrite peak or mark dirty after save
    await store.save();
    assert.equal(store.isDirty(), false);
    store.recordFleetThroughput(512.3, 9_500.0, 4, day1Ts + 5_000);
    assert.equal(store.isDirty(), false, 'lower reading on same day must not mark dirty');
    assert.equal(store.getSummary().peakFleetDecodeTps, 947.7);

    // 4. Day 2 has a lower decode than lifetime (820.5) but higher prefill (32,500 across 4 nodes -> valid!)
    store.recordFleetThroughput(820.5, 32_500.0, 4, day2Ts);
    assert.equal(store.isDirty(), true);
    summary = store.getSummary();
    assert.equal(summary.peakFleetDecodeTps, 947.7, 'lifetime decode peak stays 947.7');
    assert.equal(summary.peakFleetDecodeAt, day1Ts);
    assert.equal(summary.peakFleetPrefillTps, 32_500.0, 'multi-node prefill 32,500 accepted across 4 nodes');
    assert.equal(summary.peakFleetPrefillAt, day2Ts);
    assert.equal(summary.dailyHistory?.length, 2);
    assert.equal(summary.dailyHistory?.[1].date, '2026-12-26');
    assert.equal(summary.dailyHistory?.[1].peakFleetDecodeTps, 820.5);
    assert.equal(summary.dailyHistory?.[1].peakFleetPrefillTps, 32_500.0);

    // 5. Multiplier cap at 64 nodes: > 64 * MAX_PLAUSIBLE_* rejected even if activeNodeCount = 128
    store.recordFleetThroughput(
      64 * MAX_PLAUSIBLE_DECODE_TPS + 1,
      64 * MAX_PLAUSIBLE_PREFILL_TPS + 1,
      128,
      day2Ts + 1_000,
    );
    assert.equal(store.getSummary().peakFleetDecodeTps, 947.7);
    assert.equal(store.getSummary().peakFleetPrefillTps, 32_500.0);

    // 6. Persist and reload cleanly
    assert.equal(await store.dispose(2000), true);
    const reloaded = new TokenStore({ filePath });
    assert.equal(reloaded.isDirty(), false);
    const reloadedSummary = reloaded.getSummary();
    assert.equal(reloadedSummary.peakFleetDecodeTps, 947.7);
    assert.equal(reloadedSummary.peakFleetDecodeAt, day1Ts);
    assert.equal(reloadedSummary.peakFleetPrefillTps, 32_500.0);
    assert.equal(reloadedSummary.peakFleetPrefillAt, day2Ts);
    assert.equal(reloadedSummary.dailyHistory?.[0].peakFleetDecodeTps, 947.7);
    assert.equal(reloadedSummary.dailyHistory?.[1].peakFleetDecodeTps, 820.5);
    assert.equal(reloadedSummary.dailyHistory?.[1].peakFleetPrefillTps, 32_500.0);
    await reloaded.dispose(1000);

    // 7. Legacy / corrupted fleetPeaks & daily peakFleet* sanitized on load() and marked dirty
    const corruptFile = path.join(tmpDir, 'tokens-corrupt-fleet.json');
    fs.writeFileSync(
      corruptFile,
      JSON.stringify(
        {
          schemaVersion: 6,
          savedAt: day2Ts,
          rows: [],
          fleetPeaks: {
            peakDecodeTps: 64 * MAX_PLAUSIBLE_DECODE_TPS + 500,
            peakPrefillTps: -99,
            peakDecodeAt: day2Ts,
            peakPrefillAt: day2Ts,
          },
          dailyBuckets: {
            '2026-12-25': {
              date: '2026-12-25',
              promptTokens: 1000,
              uncachedPromptTokens: 800,
              cachedTokens: 200,
              outputTokens: 100,
              estimatedCostUsd: 0.01,
              cacheSavingsUsd: 0.001,
              peakDecodeTps: 450.2,
              peakPrefillTps: 3_200,
              peakFleetDecodeTps: 947.7,
              peakFleetPrefillTps: 64 * MAX_PLAUSIBLE_PREFILL_TPS + 1,
            },
          },
        },
        null,
        2,
      ),
    );
    const sanitizedStore = new TokenStore({ filePath: corruptFile });
    assert.equal(sanitizedStore.isDirty(), true, 'corrupted persisted fleet peaks must mark store dirty');
    const sanSummary = sanitizedStore.getSummary();
    assert.equal(
      sanSummary.peakFleetDecodeTps,
      947.7,
      'corrupt lifetime decode peak dropped and reconciled from clean daily bucket 947.7',
    );
    assert.equal(sanSummary.peakFleetPrefillTps, null, 'corrupt negative/oversized prefill peaks cleared to null');
    assert.equal(sanSummary.dailyHistory?.[0].peakFleetDecodeTps, 947.7);
    assert.equal(sanSummary.dailyHistory?.[0].peakFleetPrefillTps, undefined);
    await sanitizedStore.dispose(2000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('P1-1: luce_server perf_history deduplication persists across TokenStore restart, fresh EngineProbe, TTL eviction, and same-timestamp ties', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-luce-perf-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  try {
    const propsJson = {
      build_info: 'luce-dflash-0.9.5',
      server: { name: 'luce-dflash', version: '0.9.5' },
      default_generation_settings: { n_ctx: 131072 },
    };
    const modelsJson = {
      object: 'list',
      data: [{ id: 'luceqwen4-35b-fast', owned_by: 'luce' }],
    };

    // Poll 1 with Probe #1: A=100/50 (t=1000), B=40/20 (t=2000) -> 140/70
    const probe1Store = new Map<string, import('../server/collectors/engineProbe.ts').LuceServerTokenState>();
    const snap1 = parseLuceServer({
      engineId: 'luce-1:lucebox:8080',
      nodeId: 'luce-1',
      port: 8080,
      via: 'ssh-tunnel',
      propsJson,
      modelsJson,
      statusJson: {
        perf_history: [
          { unix_ms: 1000, prompt_tokens: 100, gen_tokens: 50 },
          { unix_ms: 2000, prompt_tokens: 40, gen_tokens: 20 },
        ],
      },
      tokenStateStore: probe1Store,
      now: 1_700_000_000_000,
    });

    const store1 = new TokenStore({ filePath });
    store1.observeEngine('luce-1', 'LuceBox 1', snap1);
    assert.equal(store1.getSummary().promptTokens, 140);
    assert.equal(store1.getSummary().outputTokens, 70);
    assert.equal(await store1.dispose(2000), true);

    // Simulate process restart: reload TokenStore AND use a brand-new empty EngineProbe map
    const store2 = new TokenStore({ filePath });
    const freshProbeStore = new Map<string, import('../server/collectors/engineProbe.ts').LuceServerTokenState>();
    const snap2 = parseLuceServer({
      engineId: 'luce-1:lucebox:8080',
      nodeId: 'luce-1',
      port: 8080,
      via: 'ssh-tunnel',
      propsJson,
      modelsJson,
      statusJson: {
        perf_history: [
          { unix_ms: 2000, prompt_tokens: 40, gen_tokens: 20 },
          { unix_ms: 3000, prompt_tokens: 10, gen_tokens: 5 },
        ],
      },
      tokenStateStore: freshProbeStore,
      now: 1_700_000_005_000,
    });
    // Fresh EngineProbe itself only saw B+C = 50/25, but TokenStore must deduplicate B and yield 150/75!
    assert.equal(snap2.promptTokensTotal, 50);
    assert.equal(snap2.outputTokensTotal, 25);
    store2.observeEngine('luce-1', 'LuceBox 1', snap2);
    assert.equal(store2.getSummary().promptTokens, 150, 'B must NOT be recounted across restart (expected 150, not 190)');
    assert.equal(store2.getSummary().outputTokens, 75, 'B must NOT be recounted across restart (expected 75, not 95)');

    // Same-timestamp tie #1: C1(3000, 10/5) already counted; C2(3000, 12/6) arrives at same unix_ms=3000 after restart!
    assert.equal(await store2.dispose(2000), true);
    const store3 = new TokenStore({ filePath });
    const freshProbeStore3 = new Map<string, import('../server/collectors/engineProbe.ts').LuceServerTokenState>();
    const snap3 = parseLuceServer({
      engineId: 'luce-1:lucebox:8080',
      nodeId: 'luce-1',
      port: 8080,
      via: 'ssh-tunnel',
      propsJson,
      modelsJson,
      statusJson: {
        perf_history: [
          { unix_ms: 3000, prompt_tokens: 10, gen_tokens: 5 },
          { unix_ms: 3000, prompt_tokens: 12, gen_tokens: 6 },
        ],
      },
      tokenStateStore: freshProbeStore3,
      now: 1_700_000_010_000,
    });
    store3.observeEngine('luce-1', 'LuceBox 1', snap3);
    assert.equal(store3.getSummary().promptTokens, 162);
    assert.equal(store3.getSummary().outputTokens, 81);

    // Same-timestamp identical duplicate tie: C3(3000, 10/5) arrives alongside C1(3000, 10/5) and C2(3000, 12/6)
    // Simulate EngineProbe TTL eviction by clearing freshProbeStore3
    freshProbeStore3.clear();
    const snap4 = parseLuceServer({
      engineId: 'luce-1:lucebox:8080',
      nodeId: 'luce-1',
      port: 8080,
      via: 'ssh-tunnel',
      propsJson,
      modelsJson,
      statusJson: {
        perf_history: [
          { unix_ms: 3000, prompt_tokens: 10, gen_tokens: 5 },
          { unix_ms: 3000, prompt_tokens: 12, gen_tokens: 6 },
          { unix_ms: 3000, prompt_tokens: 10, gen_tokens: 5 },
        ],
      },
      tokenStateStore: freshProbeStore3,
      now: 1_700_002_000_000, // > 30m TTL later
    });
    store3.observeEngine('luce-1', 'LuceBox 1', snap4);
    assert.equal(store3.getSummary().promptTokens, 172);
    assert.equal(store3.getSummary().outputTokens, 86);

    // Ring buffer trims one of the 10/5 entries at t=3000 -> must NOT double-count when replayed
    freshProbeStore3.clear();
    const snap5 = parseLuceServer({
      engineId: 'luce-1:lucebox:8080',
      nodeId: 'luce-1',
      port: 8080,
      via: 'ssh-tunnel',
      propsJson,
      modelsJson,
      statusJson: {
        perf_history: [
          { unix_ms: 3000, prompt_tokens: 12, gen_tokens: 6 },
          { unix_ms: 3000, prompt_tokens: 10, gen_tokens: 5 },
        ],
      },
      tokenStateStore: freshProbeStore3,
      now: 1_700_004_000_000,
    });
    store3.observeEngine('luce-1', 'LuceBox 1', snap5);
    assert.equal(store3.getSummary().promptTokens, 172);
    assert.equal(store3.getSummary().outputTokens, 86);

    await store3.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('P1-2 & P1-3 persistence: llama.cpp Prom<->/slots overlap and TensorFold generation<->scheduler isolation survive TokenStore reload', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-sources-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  try {
    // 1. llama.cpp Prom (1000/4000) -> /slots (+10) -> save/reload -> Prom (1010/4000) === 1010/4000
    const s1 = new TokenStore({ filePath });
    s1.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:llama.cpp:11434',
        nodeId: 'studio-1',
        backend: 'llama.cpp',
        model: 'Qwen3-235B.gguf',
        promptTokensTotal: 4000,
        cachedTokensTotal: null,
        outputTokensTotal: 1000,
        tokenCounterSource: 'prometheus',
      }),
    );
    s1.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:llama.cpp:11434',
        nodeId: 'studio-1',
        backend: 'llama.cpp',
        model: 'Qwen3-235B.gguf',
        promptTokensTotal: null,
        cachedTokensTotal: null,
        outputTokensTotal: 10,
        tokenCounterSource: 'slots',
        extra: { telemetrySource: 'slots-fallback' },
      }),
    );
    assert.equal(s1.getSummary().outputTokens, 1010);
    assert.equal(s1.getSummary().promptTokens, 4000);
    assert.equal(await s1.dispose(2000), true);

    const s2 = new TokenStore({ filePath });
    s2.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:llama.cpp:11434',
        nodeId: 'studio-1',
        backend: 'llama.cpp',
        model: 'Qwen3-235B.gguf',
        promptTokensTotal: 4000,
        cachedTokensTotal: null,
        outputTokensTotal: 1010,
        tokenCounterSource: 'prometheus',
      }),
    );
    assert.equal(s2.getSummary().outputTokens, 1010);
    assert.equal(s2.getSummary().promptTokens, 4000);

    // 2. TensorFold generation (1000/4000) -> reload + fresh probe emitting scheduler (1510) -> generation (1000/4000)
    s2.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:tensorfold:8888',
        nodeId: 'spark-1',
        backend: 'tensorfold',
        model: 'DeepSeek-V3.1-FP8',
        promptTokensTotal: 4000,
        cachedTokensTotal: null,
        outputTokensTotal: 1000,
        tokenCounterSources: { prompt: 'generation', output: 'generation' },
      }),
    );
    assert.equal(await s2.dispose(2000), true);

    const s3 = new TokenStore({ filePath });
    // Even if a freshly restarted EngineProbe emits scheduler=1510 when generation is absent:
    s3.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:tensorfold:8888',
        nodeId: 'spark-1',
        backend: 'tensorfold',
        model: 'DeepSeek-V3.1-FP8',
        promptTokensTotal: 4000,
        cachedTokensTotal: null,
        outputTokensTotal: 1510,
        tokenCounterSources: { prompt: 'generation', output: 'scheduler' },
      }),
    );
    s3.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:tensorfold:8888',
        nodeId: 'spark-1',
        backend: 'tensorfold',
        model: 'DeepSeek-V3.1-FP8',
        promptTokensTotal: 4000,
        cachedTokensTotal: null,
        outputTokensTotal: 1000,
        tokenCounterSources: { prompt: 'generation', output: 'generation' },
      }),
    );
    const tfRow = s3.getRows().find((r) => r.backend === 'tensorfold');
    assert.ok(tfRow);
    assert.equal(tfRow.outputTokens, 1000, 'scheduler fallback across restart must never inflate or reset generation baseline');
    assert.equal(tfRow.promptTokens, 4000);
    await s3.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('P1-4: cross-UTC-midnight late-cache reclassification debits/credits original day and preserves exact prompt, model, and USD across save/reload', async (t) => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-midnight-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  try {
    let now = Date.parse('2026-12-20T23:59:50.000Z');
    t.mock.method(Date, 'now', () => now);

    // Day 1: 100 inclusive prompt tokens with unknown cache (cachedTokensTotal: null)
    const store1 = new TokenStore({ filePath });
    store1.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:vllm:8000',
        nodeId: 'spark-1',
        backend: 'vllm',
        model: 'Qwen3-32B',
        promptIncludesCached: true,
        promptTokensTotal: 100,
        cachedTokensTotal: null,
        outputTokensTotal: 0,
        decodeTps: null,
        prefillTps: null,
      }),
    );
    assert.equal(store1.getSummary().dailyHistory?.length, 1);
    assert.equal(store1.getSummary().dailyHistory?.[0].date, '2026-12-20');
    assert.equal(store1.getSummary().dailyHistory?.[0].uncachedPromptTokens, 100);
    assert.equal(store1.getSummary().dailyHistory?.[0].cachedTokens, 0);

    // Save & reload across UTC midnight!
    assert.equal(await store1.dispose(2000), true);
    now = Date.parse('2026-12-21T00:00:10.000Z');
    const store2 = new TokenStore({ filePath });

    // Day 2: late-arriving cached counter reports 100 prompt / 40 cached
    store2.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:vllm:8000',
        nodeId: 'spark-1',
        backend: 'vllm',
        model: 'Qwen3-32B',
        promptIncludesCached: true,
        promptTokensTotal: 100,
        cachedTokensTotal: 40,
        outputTokensTotal: 0,
        decodeTps: null,
        prefillTps: null,
      }),
    );

    const summary = store2.getSummary();
    assert.equal(summary.promptTokens, 100);
    assert.equal(summary.uncachedPromptTokens, 60);
    assert.equal(summary.cachedTokens, 40);

    const history = summary.dailyHistory ?? [];
    const day1 = history.find((d) => d.date === '2026-12-20');
    const day2 = history.find((d) => d.date === '2026-12-21');
    assert.ok(day1, 'Day 1 bucket must exist');
    assert.equal(day1.promptTokens, 100, 'Day 1 prompt stays 100');
    assert.equal(day1.uncachedPromptTokens, 60, 'Day 1 uncached must be debited to 60');
    assert.equal(day1.cachedTokens, 40, 'Day 1 cached must be credited to 40');
    assert.equal(day1.models?.length, 1);
    assert.equal(day1.models?.[0].promptTokens, 100);
    assert.equal(day1.models?.[0].uncachedPromptTokens, 60);
    assert.equal(day1.models?.[0].cachedTokens, 40);

    assert.equal(day2?.promptTokens ?? 0, 0, 'Day 2 prompt must remain 0');
    assert.equal(day2?.uncachedPromptTokens ?? 0, 0, 'Day 2 uncached must remain 0');
    assert.equal(day2?.cachedTokens ?? 0, 0, 'Day 2 cached must remain 0');

    const windowPromptSum = history.reduce((sum, d) => sum + d.promptTokens, 0);
    const windowUncachedPlusCached = history.reduce(
      (sum, d) => sum + d.uncachedPromptTokens + d.cachedTokens,
      0,
    );
    assert.equal(windowPromptSum, 100, 'window prompt sum must equal 100 (NOT 140!)');
    assert.equal(windowUncachedPlusCached, 100);

    const expectedLifetimeCost = estimateTokenRowCost(store2.getRows()[0]);
    assert.ok(
      Math.abs(day1.estimatedCostUsd - expectedLifetimeCost.totalCostUsd) < 1e-12,
      `Day 1 USD (${day1.estimatedCostUsd}) must match lifetime (${expectedLifetimeCost.totalCostUsd})`,
    );
    assert.ok(
      Math.abs(day1.cacheSavingsUsd - expectedLifetimeCost.cacheSavingsUsd) < 1e-12,
      `Day 1 cacheSavings (${day1.cacheSavingsUsd}) must match lifetime (${expectedLifetimeCost.cacheSavingsUsd})`,
    );
    assert.ok(
      Math.abs((day1.models?.[0].estimatedCostUsd ?? 0) - expectedLifetimeCost.totalCostUsd) < 1e-12,
    );

    // Day 2 now ALSO grows prompt (+20 prompt, +10 more cached => 120 prompt / 50 cached)
    // -> Day 1 keeps 60/40=100, Day 2 gets 10 uncached + 10 cached = 20
    store2.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:vllm:8000',
        nodeId: 'spark-1',
        backend: 'vllm',
        model: 'Qwen3-32B',
        promptIncludesCached: true,
        promptTokensTotal: 120,
        cachedTokensTotal: 50,
        outputTokensTotal: 0,
        decodeTps: null,
        prefillTps: null,
      }),
    );
    const h2 = store2.getSummary().dailyHistory ?? [];
    assert.equal(h2.reduce((s, d) => s + d.promptTokens, 0), 120);
    assert.equal(h2.reduce((s, d) => s + d.uncachedPromptTokens, 0), 70);
    assert.equal(h2.reduce((s, d) => s + d.cachedTokens, 0), 50);

    await store2.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('P2-1: dailyBuckets preserves exact window tokens and cost across 40 models (no top-32 truncation) and folds extreme cardinality (>256) into exact overflow', async (t) => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-p2-1-'));
  const filePath40 = path.join(tmpDir, 'tokens-40.json');
  const filePath270 = path.join(tmpDir, 'tokens-270.json');
  try {
    const dayTs = Date.parse('2026-12-26T12:00:00.000Z');
    t.mock.method(Date, 'now', () => dayTs);

    // Custom uniform pricing override: $0.25 / 1M output so 40 models * 100 output = 4,000 tokens = exact $0.001!
    const overrides: PricingRateOverrides = {};
    for (let i = 0; i < 270; i++) {
      overrides[`custom-equal-model-${i}`] = {
        inputPer1M: 0.25,
        cachedInputPer1M: 0.05,
        outputPer1M: 0.25,
        hasCacheDiscount: true,
      };
    }

    // 1. 40 equal models = 4,000 tokens = exact $0.001 (must NOT truncate at 32!)
    const store40 = new TokenStore({
      filePath: filePath40,
      getPricingOverrides: () => overrides,
    });
    for (let i = 0; i < 40; i++) {
      store40.observeEngine(
        'spark-1',
        'DGX Spark 1',
        makeEngine({
          id: `spark-1:vllm:${18000 + i}`,
          nodeId: 'spark-1',
          backend: 'vllm',
          model: `custom-equal-model-${i}`,
          promptIncludesCached: true,
          promptTokensTotal: 0,
          cachedTokensTotal: 0,
          outputTokensTotal: 100,
          decodeTps: null,
          prefillTps: null,
        }),
      );
    }

    const bucket40 = store40.getSummary().dailyHistory?.[0];
    assert.ok(bucket40);
    assert.equal(bucket40.outputTokens, 4_000);
    assert.equal(bucket40.models?.length, 40, 'all 40 models must be preserved without top-32 truncation');
    assert.equal(bucket40.overflow, undefined);
    const sum40ModelTokens = (bucket40.models ?? []).reduce((s, m) => s + m.outputTokens, 0);
    const sum40ModelCost = (bucket40.models ?? []).reduce((s, m) => s + m.estimatedCostUsd, 0);
    assert.equal(sum40ModelTokens, 4_000);
    assert.ok(Math.abs(bucket40.estimatedCostUsd - 0.001) < 1e-12);
    assert.ok(Math.abs(sum40ModelCost - 0.001) < 1e-12);

    assert.equal(await store40.dispose(2000), true);
    const reloaded40 = new TokenStore({
      filePath: filePath40,
      getPricingOverrides: () => overrides,
    });
    const rBucket40 = reloaded40.getSummary().dailyHistory?.[0];
    assert.equal(rBucket40?.models?.length, 40);
    assert.ok(Math.abs((rBucket40?.estimatedCostUsd ?? 0) - 0.001) < 1e-12);
    await reloaded40.dispose(1000);

    // 2. Extreme cardinality: 270 equal models -> 256 in models[] + 14 folded into exact overflow (zero cost dropped!)
    const store270 = new TokenStore({
      filePath: filePath270,
      getPricingOverrides: () => overrides,
    });
    for (let i = 0; i < 270; i++) {
      store270.observeEngine(
        'spark-1',
        'DGX Spark 1',
        makeEngine({
          id: `spark-1:vllm:${19000 + i}`,
          nodeId: 'spark-1',
          backend: 'vllm',
          model: `custom-equal-model-${i}`,
          promptIncludesCached: true,
          promptTokensTotal: 100,
          cachedTokensTotal: 20,
          outputTokensTotal: 100,
          decodeTps: null,
          prefillTps: null,
        }),
      );
    }
    const bucket270 = store270.getSummary().dailyHistory?.[0];
    assert.ok(bucket270);
    assert.equal(bucket270.models?.length, 256);
    assert.ok(bucket270.overflow, 'models beyond 256 cap must be folded into overflow');
    assert.equal(bucket270.overflow.modelCount, 14);
    assert.equal(bucket270.overflow.outputTokens, 1_400);
    assert.equal(bucket270.overflow.promptTokens, 1_400);

    const combinedOutput =
      (bucket270.models ?? []).reduce((s, m) => s + m.outputTokens, 0) +
      bucket270.overflow.outputTokens;
    const combinedCost =
      (bucket270.models ?? []).reduce((s, m) => s + m.estimatedCostUsd, 0) +
      bucket270.overflow.estimatedCostUsd;
    const combinedSavings =
      (bucket270.models ?? []).reduce((s, m) => s + m.cacheSavingsUsd, 0) +
      bucket270.overflow.cacheSavingsUsd;
    assert.equal(combinedOutput, bucket270.outputTokens);
    assert.ok(Math.abs(combinedCost - bucket270.estimatedCostUsd) < 1e-12);
    assert.ok(Math.abs(combinedSavings - bucket270.cacheSavingsUsd) < 1e-12);

    assert.equal(await store270.dispose(2000), true);
    const reloaded270 = new TokenStore({
      filePath: filePath270,
      getPricingOverrides: () => overrides,
    });
    const rBucket270 = reloaded270.getSummary().dailyHistory?.[0];
    assert.equal(rBucket270?.models?.length, 256);
    assert.equal(rBucket270?.overflow?.modelCount, 14);
    assert.ok(
      Math.abs(
        ((rBucket270?.models ?? []).reduce((s, m) => s + m.estimatedCostUsd, 0) +
          (rBucket270?.overflow?.estimatedCostUsd ?? 0)) -
          (rBucket270?.estimatedCostUsd ?? 0),
      ) < 1e-12,
    );
    await reloaded270.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('R15 P1-1: cold llama.cpp /slots (+10) -> first Prometheus (1010/4000) yields exact 1010/4000 both continuously and across save/reload, preserving warm Prom<->slots and genuine Prom resets', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-r15-p1-1-'));
  const contPath = path.join(tmpDir, 'tokens-cont.json');
  const reloadPath = path.join(tmpDir, 'tokens-reload.json');
  try {
    // 1. Continuous: cold /slots (+10 output) -> first Prom (1010/4000) -> warm slots (+15) -> Prom (1025/4000) -> Prom reset (50/200)
    const contStore = new TokenStore({ filePath: contPath });
    contStore.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:llama.cpp:11434',
        nodeId: 'studio-1',
        backend: 'llama.cpp',
        model: 'Qwen3-235B.gguf',
        promptTokensTotal: null,
        cachedTokensTotal: null,
        outputTokensTotal: 10,
        tokenCounterSource: 'slots',
        extra: { telemetrySource: 'slots-fallback' },
      }),
    );
    assert.equal(contStore.getSummary().outputTokens, 10);
    assert.equal(contStore.getSummary().promptTokens, 0);

    // First inclusive Prometheus scrape (includes the 10 tokens already counted via /slots)
    contStore.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:llama.cpp:11434',
        nodeId: 'studio-1',
        backend: 'llama.cpp',
        model: 'Qwen3-235B.gguf',
        promptTokensTotal: 4000,
        cachedTokensTotal: null,
        outputTokensTotal: 1010,
        tokenCounterSource: 'prometheus',
      }),
    );
    assert.equal(contStore.getSummary().outputTokens, 1010, 'cold /slots (+10) -> first Prom (1010) must NOT double-count to 1020');
    assert.equal(contStore.getSummary().promptTokens, 4000);

    // Warm Prom -> /slots (+15) -> Prom (1025/4000)
    contStore.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:llama.cpp:11434',
        nodeId: 'studio-1',
        backend: 'llama.cpp',
        model: 'Qwen3-235B.gguf',
        promptTokensTotal: null,
        cachedTokensTotal: null,
        outputTokensTotal: 15,
        tokenCounterSource: 'slots',
        extra: { telemetrySource: 'slots-fallback' },
      }),
    );
    assert.equal(contStore.getSummary().outputTokens, 1025);
    contStore.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:llama.cpp:11434',
        nodeId: 'studio-1',
        backend: 'llama.cpp',
        model: 'Qwen3-235B.gguf',
        promptTokensTotal: 4000,
        cachedTokensTotal: null,
        outputTokensTotal: 1025,
        tokenCounterSource: 'prometheus',
      }),
    );
    assert.equal(contStore.getSummary().outputTokens, 1025);
    assert.equal(contStore.getSummary().promptTokens, 4000);

    // Genuine same-source Prom reset (1025/4000 -> 50/200) must add +50/+200
    contStore.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:llama.cpp:11434',
        nodeId: 'studio-1',
        backend: 'llama.cpp',
        model: 'Qwen3-235B.gguf',
        promptTokensTotal: 200,
        cachedTokensTotal: null,
        outputTokensTotal: 50,
        tokenCounterSource: 'prometheus',
      }),
    );
    assert.equal(contStore.getSummary().outputTokens, 1075);
    assert.equal(contStore.getSummary().promptTokens, 4200);
    await contStore.dispose(1000);

    // 2. Across save/reload: cold /slots (+10) -> persist & reload -> first Prom (1010/4000)
    const s1 = new TokenStore({ filePath: reloadPath });
    s1.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:llama.cpp:11434',
        nodeId: 'studio-1',
        backend: 'llama.cpp',
        model: 'Qwen3-235B.gguf',
        promptTokensTotal: null,
        cachedTokensTotal: null,
        outputTokensTotal: 10,
        tokenCounterSource: 'slots',
        extra: { telemetrySource: 'slots-fallback' },
      }),
    );
    assert.equal(s1.getSummary().outputTokens, 10);
    assert.equal(await s1.dispose(2000), true);

    const s2 = new TokenStore({ filePath: reloadPath });
    s2.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:llama.cpp:11434',
        nodeId: 'studio-1',
        backend: 'llama.cpp',
        model: 'Qwen3-235B.gguf',
        promptTokensTotal: 4000,
        cachedTokensTotal: null,
        outputTokensTotal: 1010,
        tokenCounterSource: 'prometheus',
      }),
    );
    assert.equal(s2.getSummary().outputTokens, 1010, 'bridge overlap must persist across save/reload before first Prom');
    assert.equal(s2.getSummary().promptTokens, 4000);

    // Subsequent Prom growth (+40 output, +500 prompt) must NOT re-apply bridge overlap
    s2.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:llama.cpp:11434',
        nodeId: 'studio-1',
        backend: 'llama.cpp',
        model: 'Qwen3-235B.gguf',
        promptTokensTotal: 4500,
        cachedTokensTotal: null,
        outputTokensTotal: 1050,
        tokenCounterSource: 'prometheus',
      }),
    );
    assert.equal(s2.getSummary().outputTokens, 1050);
    assert.equal(s2.getSummary().promptTokens, 4500);
    await s2.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('R15 P1-2: cross-UTC-midnight pending attribution transfer debits sourceModel and credits targetModel on original UTC day (both normal and overflow)', async (t) => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-r15-p1-2-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  const guessedPath = path.join(tmpDir, 'tokens-guessed.json');
  const overflowPath = path.join(tmpDir, 'tokens-overflow.json');
  try {
    let now = Date.parse('2026-12-20T23:59:30.000Z');
    t.mock.method(Date, 'now', () => now);

    // Distinct rates for A, B, and unattributed so exact USD repricing is verified
    const overrides: PricingRateOverrides = {
      'model-a': {
        inputPer1M: 0.20,
        cachedInputPer1M: 0.05,
        outputPer1M: 0.40,
        hasCacheDiscount: true,
      },
      'model-b': {
        inputPer1M: 0.60,
        cachedInputPer1M: 0.15,
        outputPer1M: 1.20,
        hasCacheDiscount: true,
      },
    };
    for (let i = 0; i < 260; i++) {
      overrides[`filler-${i}`] = {
        inputPer1M: 0.25,
        cachedInputPer1M: 0.05,
        outputPer1M: 0.25,
        hasCacheDiscount: true,
      };
    }

    // 1. Exact repro: Day 1 multi-model A=60, B=40 -> agg 110 alone (pending unattributed +10 on Day 1)
    //    -> save & reload -> Day 2 agg 110, A=60, B=50 (zero new growth!)
    const store1 = new TokenStore({ filePath, getPricingOverrides: () => overrides });
    store1.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8080',
        nodeId: 'studio-1',
        backend: 'mlx-serve',
        model: 'model-a',
        activeModels: ['model-a', 'model-b'],
        currentlyActiveModels: ['model-a', 'model-b'],
        promptIncludesCached: true,
        promptTokensTotal: 100,
        cachedTokensTotal: 20,
        outputTokensTotal: 100,
        decodeTps: null,
        prefillTps: null,
        perModelTokens: [
          { model: 'model-a', promptTokens: 60, cachedTokens: 12, outputTokens: 60, active: true },
          { model: 'model-b', promptTokens: 40, cachedTokens: 8, outputTokens: 40, active: true },
        ],
      }),
    );
    store1.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8080',
        nodeId: 'studio-1',
        backend: 'mlx-serve',
        model: 'model-a',
        activeModels: ['model-a', 'model-b'],
        currentlyActiveModels: ['model-a', 'model-b'],
        promptIncludesCached: true,
        promptTokensTotal: 110,
        cachedTokensTotal: 25,
        outputTokensTotal: 110,
        decodeTps: null,
        prefillTps: null,
        perModelTokens: [],
      }),
    );

    const d1Before = store1.getSummary().dailyHistory?.[0];
    assert.ok(d1Before);
    assert.equal(d1Before.date, '2026-12-20');
    assert.equal(d1Before.outputTokens, 110);
    assert.equal(d1Before.models?.length, 3);
    assert.equal(await store1.dispose(2000), true);

    // Reload across UTC midnight -> Day 2: agg 110, A=60, B=50 (zero new growth)
    now = Date.parse('2026-12-21T00:00:30.000Z');
    const store2 = new TokenStore({ filePath, getPricingOverrides: () => overrides });
    store2.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8080',
        nodeId: 'studio-1',
        backend: 'mlx-serve',
        model: 'model-a',
        activeModels: ['model-a', 'model-b'],
        currentlyActiveModels: ['model-a', 'model-b'],
        promptIncludesCached: true,
        promptTokensTotal: 110,
        cachedTokensTotal: 25,
        outputTokensTotal: 110,
        decodeTps: null,
        prefillTps: null,
        perModelTokens: [
          { model: 'model-a', promptTokens: 60, cachedTokens: 12, outputTokens: 60, active: false },
          { model: 'model-b', promptTokens: 50, cachedTokens: 13, outputTokens: 50, active: true },
        ],
      }),
    );

    const sum2 = store2.getSummary();
    assert.equal(sum2.promptTokens, 110);
    assert.equal(sum2.cachedTokens, 25);
    assert.equal(sum2.uncachedPromptTokens, 85);
    assert.equal(sum2.outputTokens, 110);

    const hist2 = sum2.dailyHistory ?? [];
    const day1 = hist2.find((b) => b.date === '2026-12-20');
    const day2 = hist2.find((b) => b.date === '2026-12-21');
    assert.ok(day1, 'Day 1 bucket must exist');
    assert.equal(day1.promptTokens, 110);
    assert.equal(day1.uncachedPromptTokens, 85);
    assert.equal(day1.cachedTokens, 25);
    assert.equal(day1.outputTokens, 110);

    const d1A = day1.models?.find((m) => m.model === 'model-a');
    const d1B = day1.models?.find((m) => m.model === 'model-b');
    const d1Unattr = day1.models?.find((m) => m.model.includes('unattributed'));
    assert.equal(d1A?.outputTokens, 60);
    assert.equal(d1A?.promptTokens, 60);
    assert.equal(d1A?.cachedTokens, 12);
    assert.equal(d1B?.outputTokens, 50);
    assert.equal(d1B?.promptTokens, 50);
    assert.equal(d1B?.cachedTokens, 13);
    assert.equal(d1Unattr, undefined, 'unattributed must be removed from Day 1 models');

    assert.equal(day2?.promptTokens ?? 0, 0, 'Day 2 bucket must have 0 prompt tokens');
    assert.equal(day2?.outputTokens ?? 0, 0, 'Day 2 bucket must have 0 output tokens');
    assert.equal(day2?.models?.length ?? 0, 0, 'Day 2 bucket must have empty models');

    const totalPricedModelOutput = hist2.reduce(
      (s, b) => s + (b.models ?? []).reduce((ms, m) => ms + m.outputTokens, 0),
      0,
    );
    const totalPricedModelPrompt = hist2.reduce(
      (s, b) => s + (b.models ?? []).reduce((ms, m) => ms + m.promptTokens, 0),
      0,
    );
    assert.equal(totalPricedModelOutput, 110, 'total priced model output tokens across days must equal 110 (NOT 120!)');
    assert.equal(totalPricedModelPrompt, 110, 'total priced model prompt tokens across days must equal 110 (NOT 120!)');

    const expectedFleet = estimateFleetTokenCosts(store2.getRows(), sum2, overrides);
    assert.ok(
      Math.abs(day1.estimatedCostUsd - expectedFleet.totalCostUsd) < 1e-12,
      `Day 1 USD (${day1.estimatedCostUsd}) must match repriced lifetime (${expectedFleet.totalCostUsd})`,
    );
    assert.ok(
      Math.abs(day1.cacheSavingsUsd - expectedFleet.cacheSavingsUsd) < 1e-12,
    );
    const sumD1ModelCost = (day1.models ?? []).reduce((s, m) => s + m.estimatedCostUsd, 0);
    assert.ok(Math.abs(sumD1ModelCost - day1.estimatedCostUsd) < 1e-12);
    await store2.dispose(1000);

    // 2. Guessed-model transfer across UTC midnight (Day 1 guesses model-a for +10 -> reload -> Day 2 reveals model-b=10)
    now = Date.parse('2026-12-20T23:55:00.000Z');
    const g1 = new TokenStore({ filePath: guessedPath, getPricingOverrides: () => overrides });
    g1.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8081',
        nodeId: 'studio-1',
        backend: 'mlx-serve',
        model: 'model-a',
        activeModels: ['model-a'],
        currentlyActiveModels: ['model-a'],
        promptIncludesCached: true,
        promptTokensTotal: 10,
        cachedTokensTotal: 0,
        outputTokensTotal: 10,
        decodeTps: null,
        prefillTps: null,
        perModelTokens: [],
      }),
    );
    assert.equal(await g1.dispose(2000), true);

    now = Date.parse('2026-12-21T00:05:00.000Z');
    const g2 = new TokenStore({ filePath: guessedPath, getPricingOverrides: () => overrides });
    g2.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8081',
        nodeId: 'studio-1',
        backend: 'mlx-serve',
        model: 'model-b',
        activeModels: ['model-a', 'model-b'],
        currentlyActiveModels: ['model-b'],
        promptIncludesCached: true,
        promptTokensTotal: 10,
        cachedTokensTotal: 0,
        outputTokensTotal: 10,
        decodeTps: null,
        prefillTps: null,
        perModelTokens: [
          { model: 'model-a', promptTokens: 0, cachedTokens: 0, outputTokens: 0, active: false },
          { model: 'model-b', promptTokens: 10, cachedTokens: 0, outputTokens: 10, active: true },
        ],
      }),
    );
    const gHist = g2.getSummary().dailyHistory ?? [];
    assert.equal(gHist.length, 1);
    assert.equal(gHist[0].date, '2026-12-20');
    assert.equal(gHist[0].models?.length, 1);
    assert.equal(gHist[0].models?.[0].model, 'model-b');
    assert.equal(gHist[0].models?.[0].outputTokens, 10);
    await g2.dispose(1000);

    // 3. Cross-midnight pending attribution transfer WITH overflow (>256 models on Day 1)
    now = Date.parse('2026-12-20T23:58:00.000Z');
    const ov1 = new TokenStore({ filePath: overflowPath, getPricingOverrides: () => overrides });
    // 255 high-volume filler models + model-a (60) + model-b (40) -> 257 models so model-b spills to overflow!
    for (let i = 0; i < 255; i++) {
      ov1.observeEngine(
        'studio-1',
        'Mac Studio 1',
        makeEngine({
          id: `studio-1:vllm:${20000 + i}`,
          nodeId: 'studio-1',
          backend: 'vllm',
          model: `filler-${i}`,
          promptIncludesCached: true,
          promptTokensTotal: 0,
          cachedTokensTotal: 0,
          outputTokensTotal: 200,
          decodeTps: null,
          prefillTps: null,
        }),
      );
    }
    ov1.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8082',
        nodeId: 'studio-1',
        backend: 'mlx-serve',
        model: 'model-a',
        activeModels: ['model-a', 'model-b'],
        currentlyActiveModels: ['model-a', 'model-b'],
        promptIncludesCached: true,
        promptTokensTotal: 0,
        cachedTokensTotal: 0,
        outputTokensTotal: 100,
        decodeTps: null,
        prefillTps: null,
        perModelTokens: [
          { model: 'model-a', promptTokens: 0, cachedTokens: 0, outputTokens: 60, active: true },
          { model: 'model-b', promptTokens: 0, cachedTokens: 0, outputTokens: 40, active: true },
        ],
      }),
    );
    // Aggregate +10 -> unattributed (+10) also spills into Day 1 overflow (model-b=40 + unattr=10 -> overflow=50, modelCount=2)
    ov1.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8082',
        nodeId: 'studio-1',
        backend: 'mlx-serve',
        model: 'model-a',
        activeModels: ['model-a', 'model-b'],
        currentlyActiveModels: ['model-a', 'model-b'],
        promptIncludesCached: true,
        promptTokensTotal: 0,
        cachedTokensTotal: 0,
        outputTokensTotal: 110,
        decodeTps: null,
        prefillTps: null,
        perModelTokens: [],
      }),
    );
    const ovD1Before = ov1.getSummary().dailyHistory?.[0];
    assert.equal(ovD1Before?.models?.length, 256);
    assert.equal(ovD1Before?.overflow?.outputTokens, 50);
    assert.equal(ovD1Before?.overflow?.modelCount, 2);
    assert.equal(await ov1.dispose(2000), true);

    // Reload on Day 2 -> model-b claims the 10 unattributed tokens!
    now = Date.parse('2026-12-21T00:02:00.000Z');
    const ov2 = new TokenStore({ filePath: overflowPath, getPricingOverrides: () => overrides });
    ov2.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8082',
        nodeId: 'studio-1',
        backend: 'mlx-serve',
        model: 'model-a',
        activeModels: ['model-a', 'model-b'],
        currentlyActiveModels: ['model-a', 'model-b'],
        promptIncludesCached: true,
        promptTokensTotal: 0,
        cachedTokensTotal: 0,
        outputTokensTotal: 110,
        decodeTps: null,
        prefillTps: null,
        perModelTokens: [
          { model: 'model-a', promptTokens: 0, cachedTokens: 0, outputTokens: 60, active: false },
          { model: 'model-b', promptTokens: 0, cachedTokens: 0, outputTokens: 50, active: true },
        ],
      }),
    );

    const ovHist = ov2.getSummary().dailyHistory ?? [];
    assert.equal(ovHist.length, 1, 'Day 2 must have 0 tokens and no bucket created');
    const ovD1 = ovHist[0];
    assert.equal(ovD1.date, '2026-12-20');
    assert.equal(ovD1.models?.length, 256);
    assert.equal(ovD1.models?.find((m) => m.model === 'model-b'), undefined, 'spilled model-b must remain in overflow');
    assert.equal(ovD1.overflow?.outputTokens, 50, 'overflow holds all 50 output tokens of model-b');
    assert.equal(ovD1.overflow?.modelCount, 1, 'unattributed removed from overflow so modelCount drops 2 -> 1');

    const expectedTotalOutput = 255 * 200 + 60 + 50;
    const sumModelAndOvOutput =
      (ovD1.models ?? []).reduce((s, m) => s + m.outputTokens, 0) +
      (ovD1.overflow?.outputTokens ?? 0);
    assert.equal(ovD1.outputTokens, expectedTotalOutput);
    assert.equal(sumModelAndOvOutput, expectedTotalOutput);

    const ovFleetCost = estimateFleetTokenCosts(ov2.getRows(), ov2.getSummary(), overrides);
    const sumModelAndOvCost =
      (ovD1.models ?? []).reduce((s, m) => s + m.estimatedCostUsd, 0) +
      (ovD1.overflow?.estimatedCostUsd ?? 0);
    assert.ok(Math.abs(ovD1.estimatedCostUsd - ovFleetCost.totalCostUsd) < 1e-12);
    assert.ok(Math.abs(sumModelAndOvCost - ovD1.estimatedCostUsd) < 1e-12);
    await ov2.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('R15 P2-1: legacy pre-fix v6 LuceBox baseline without perfHistory watermark seeds watermark with zero replay and ingests new events normally', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-r15-p2-1-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  try {
    const ts = Date.parse('2026-12-26T12:00:00.000Z');
    // Simulated pre-fix v6 tokens.json: positive LuceBox baseline (prompt=140, output=70) WITHOUT perfHistory watermark
    const legacyV6 = {
      schemaVersion: 6,
      savedAt: ts,
      rows: [
        {
          key: 'luce-1::lucebox::luceqwen4-35b-fast',
          nodeId: 'luce-1',
          nodeName: 'LuceBox 1',
          backend: 'lucebox',
          model: 'luceqwen4-35b-fast',
          promptTokens: 140,
          uncachedPromptTokens: 140,
          cachedTokens: 0,
          outputTokens: 70,
          attribution: 'engine-wide',
          peakDecodeTps: 120,
          peakPrefillTps: 800,
          firstSeenTs: ts,
          lastUpdatedTs: ts,
        },
      ],
      engineBaselines: {
        'luce-1::luce-1:lucebox:8080::lucebox': {
          prompt: 140,
          cached: null,
          output: 70,
          lastSeenTs: ts,
        },
      },
      engineSources: {
        'luce-1::luce-1:lucebox:8080::lucebox': 'engine-wide',
      },
    };
    fs.writeFileSync(filePath, JSON.stringify(legacyV6, null, 2));

    const propsJson = {
      build_info: 'luce-dflash-0.9.5',
      server: { name: 'luce-dflash', version: '0.9.5' },
      default_generation_settings: { n_ctx: 131072 },
    };
    const modelsJson = {
      object: 'list',
      data: [{ id: 'luceqwen4-35b-fast', owned_by: 'luce' }],
    };

    // Reload legacy file and poll with the SAME A+B ring (100/50 + 40/20)
    const store1 = new TokenStore({ filePath });
    const probeStore = new Map<string, import('../server/collectors/engineProbe.ts').LuceServerTokenState>();
    const snapAB = parseLuceServer({
      engineId: 'luce-1:lucebox:8080',
      nodeId: 'luce-1',
      port: 8080,
      via: 'ssh-tunnel',
      propsJson,
      modelsJson,
      statusJson: {
        perf_history: [
          { unix_ms: 1000, prompt_tokens: 100, gen_tokens: 50 },
          { unix_ms: 2000, prompt_tokens: 40, gen_tokens: 20 },
        ],
      },
      tokenStateStore: probeStore,
      now: ts + 5_000,
    });
    store1.observeEngine('luce-1', 'LuceBox 1', snapAB);
    assert.equal(store1.getSummary().promptTokens, 140, 'must NOT replay A+B onto pre-fix 140/70 baseline');
    assert.equal(store1.getSummary().outputTokens, 70, 'must NOT replay A+B onto pre-fix 140/70 baseline');

    // Persist seeded perfHistory watermark, reload, then ingest C=10/5 -> exact 150/75!
    assert.equal(await store1.dispose(2000), true);
    const store2 = new TokenStore({ filePath });
    const freshProbeStore = new Map<string, import('../server/collectors/engineProbe.ts').LuceServerTokenState>();
    const snapABC = parseLuceServer({
      engineId: 'luce-1:lucebox:8080',
      nodeId: 'luce-1',
      port: 8080,
      via: 'ssh-tunnel',
      propsJson,
      modelsJson,
      statusJson: {
        perf_history: [
          { unix_ms: 1000, prompt_tokens: 100, gen_tokens: 50 },
          { unix_ms: 2000, prompt_tokens: 40, gen_tokens: 20 },
          { unix_ms: 3000, prompt_tokens: 10, gen_tokens: 5 },
        ],
      },
      tokenStateStore: freshProbeStore,
      now: ts + 10_000,
    });
    store2.observeEngine('luce-1', 'LuceBox 1', snapABC);
    assert.equal(store2.getSummary().promptTokens, 150, 'adding C=10/5 after legacy upgrade must yield exact 150/75');
    assert.equal(store2.getSummary().outputTokens, 75, 'adding C=10/5 after legacy upgrade must yield exact 150/75');
    await store2.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('R15 P2-2: daily overflow spilled model never re-enters models[] or inflates modelCount, and late-cache reclassification conserves exact tokens and USD across reload', async (t) => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-r15-p2-2-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  const legacySplitPath = path.join(tmpDir, 'tokens-legacy-split.json');
  try {
    const dayTs = Date.parse('2026-12-26T12:00:00.000Z');
    t.mock.method(Date, 'now', () => dayTs);

    const overrides: PricingRateOverrides = {};
    for (let i = 0; i < 257; i++) {
      overrides[`ov-model-${i}`] = {
        inputPer1M: 0.40,
        cachedInputPer1M: 0.10,
        outputPer1M: 1.00,
        hasCacheDiscount: true,
      };
    }

    // 1. 257 equal 100-prompt models in one day -> 257th spills to overflow (modelCount = 1)
    const store1 = new TokenStore({ filePath, getPricingOverrides: () => overrides });
    for (let i = 0; i < 257; i++) {
      store1.observeEngine(
        'spark-1',
        'DGX Spark 1',
        makeEngine({
          id: `spark-1:vllm:${21000 + i}`,
          nodeId: 'spark-1',
          backend: 'vllm',
          model: `ov-model-${i}`,
          promptIncludesCached: true,
          promptTokensTotal: 100,
          cachedTokensTotal: null,
          outputTokensTotal: 0,
          decodeTps: null,
          prefillTps: null,
        }),
      );
    }

    const b0 = store1.getSummary().dailyHistory?.[0];
    assert.ok(b0);
    assert.equal(b0.models?.length, 256);
    assert.ok(b0.overflow);
    assert.equal(b0.overflow.modelCount, 1);
    assert.equal(b0.overflow.promptTokens, 100);
    assert.equal(b0.overflow.uncachedPromptTokens, 100);

    // Identify the spilled model (ov-model-256)
    const retainedNames = new Set((b0.models ?? []).map((m) => m.model));
    let spilledIdx = -1;
    for (let i = 0; i < 257; i++) {
      if (!retainedNames.has(`ov-model-${i}`)) {
        spilledIdx = i;
        break;
      }
    }
    assert.ok(spilledIdx >= 0, 'one of the 257 models must have spilled to overflow');
    const spilledModel = `ov-model-${spilledIdx}`;

    // 2. Advance the spilled model to 101, 102, 302 prompt (still cached: null)
    for (const nextPrompt of [101, 102, 302]) {
      store1.observeEngine(
        'spark-1',
        'DGX Spark 1',
        makeEngine({
          id: `spark-1:vllm:${21000 + spilledIdx}`,
          nodeId: 'spark-1',
          backend: 'vllm',
          model: spilledModel,
          promptIncludesCached: true,
          promptTokensTotal: nextPrompt,
          cachedTokensTotal: null,
          outputTokensTotal: 0,
          decodeTps: null,
          prefillTps: null,
        }),
      );
      const bStep = store1.getSummary().dailyHistory?.[0];
      assert.equal(bStep?.models?.length, 256);
      assert.equal(
        bStep?.models?.find((m) => m.model === spilledModel),
        undefined,
        `spilled model must NEVER re-enter models[] at prompt=${nextPrompt}`,
      );
      assert.equal(
        bStep?.overflow?.modelCount,
        1,
        `overflow.modelCount must stay 1 (never inflate) at prompt=${nextPrompt}`,
      );
      assert.equal(bStep?.overflow?.promptTokens, nextPrompt);
      assert.equal(bStep?.overflow?.uncachedPromptTokens, nextPrompt);
    }

    // 3. Save & reload, then apply late-cache reclassification: 302 prompt / 290 cached!
    assert.equal(await store1.dispose(2000), true);
    const store2 = new TokenStore({ filePath, getPricingOverrides: () => overrides });
    store2.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: `spark-1:vllm:${21000 + spilledIdx}`,
        nodeId: 'spark-1',
        backend: 'vllm',
        model: spilledModel,
        promptIncludesCached: true,
        promptTokensTotal: 302,
        cachedTokensTotal: 290,
        outputTokensTotal: 0,
        decodeTps: null,
        prefillTps: null,
      }),
    );

    const bFinal = store2.getSummary().dailyHistory?.[0];
    assert.ok(bFinal);
    assert.equal(bFinal.models?.length, 256);
    assert.equal(bFinal.models?.find((m) => m.model === spilledModel), undefined);
    assert.ok(bFinal.overflow);
    assert.equal(bFinal.overflow.modelCount, 1, 'overflow.modelCount must remain exact 1');
    assert.equal(bFinal.overflow.promptTokens, 302);
    assert.equal(bFinal.overflow.uncachedPromptTokens, 12);
    assert.equal(bFinal.overflow.cachedTokens, 290);

    const sumModelsUncached = (bFinal.models ?? []).reduce((s, m) => s + m.uncachedPromptTokens, 0);
    const sumModelsCached = (bFinal.models ?? []).reduce((s, m) => s + m.cachedTokens, 0);
    const sumModelsPrompt = (bFinal.models ?? []).reduce((s, m) => s + m.promptTokens, 0);
    const sumModelsCost = (bFinal.models ?? []).reduce((s, m) => s + m.estimatedCostUsd, 0);
    const sumModelsSavings = (bFinal.models ?? []).reduce((s, m) => s + m.cacheSavingsUsd, 0);

    assert.equal(bFinal.uncachedPromptTokens, 25_612);
    assert.equal(
      sumModelsUncached + bFinal.overflow.uncachedPromptTokens,
      bFinal.uncachedPromptTokens,
      'sum(models.uncached) + overflow.uncached must equal bucket.uncachedPromptTokens (25612)',
    );
    assert.equal(bFinal.cachedTokens, 290);
    assert.equal(
      sumModelsCached + bFinal.overflow.cachedTokens,
      bFinal.cachedTokens,
      'sum(models.cached) + overflow.cached must equal bucket.cachedTokens (290)',
    );
    assert.equal(sumModelsPrompt + bFinal.overflow.promptTokens, bFinal.promptTokens);

    const fleetCost = estimateFleetTokenCosts(store2.getRows(), store2.getSummary(), overrides);
    assert.ok(Math.abs(bFinal.estimatedCostUsd - fleetCost.totalCostUsd) < 1e-12);
    assert.ok(Math.abs(bFinal.cacheSavingsUsd - fleetCost.cacheSavingsUsd) < 1e-12);
    assert.ok(Math.abs((sumModelsCost + bFinal.overflow.estimatedCostUsd) - bFinal.estimatedCostUsd) < 1e-12);
    assert.ok(Math.abs((sumModelsSavings + bFinal.overflow.cacheSavingsUsd) - bFinal.cacheSavingsUsd) < 1e-12);

    // Verify reload preserves exact overflow state & modelCount === 1
    assert.equal(await store2.dispose(2000), true);
    const store3 = new TokenStore({ filePath, getPricingOverrides: () => overrides });
    const bReloaded = store3.getSummary().dailyHistory?.[0];
    assert.equal(bReloaded?.overflow?.modelCount, 1);
    assert.equal(bReloaded?.overflow?.uncachedPromptTokens, 12);
    assert.equal(bReloaded?.overflow?.cachedTokens, 290);
    await store3.dispose(1000);

    // 4. Defensive check: pre-fix persisted bucket where a model was split across models[] (200u) and overflow (102u)
    //    must cleanly split a -290u/+290c late-cache reclassification by available uncached coverage (200 + 90)
    const legacySplit = {
      schemaVersion: 6,
      savedAt: dayTs,
      rows: [
        {
          key: 'spark-1::vllm::ov-model-0',
          nodeId: 'spark-1',
          nodeName: 'DGX Spark 1',
          backend: 'vllm',
          model: 'ov-model-0',
          promptTokens: 302,
          uncachedPromptTokens: 302,
          cachedTokens: 0,
          outputTokens: 0,
          attribution: 'engine-wide',
          peakDecodeTps: 0,
          peakPrefillTps: 0,
          firstSeenTs: dayTs,
          lastUpdatedTs: dayTs,
        },
      ],
      engineBaselines: {
        'spark-1::spark-1:vllm-family:21000::vllm-family': {
          prompt: 302,
          cached: null,
          output: 0,
          lastSeenTs: dayTs,
        },
      },
      engineSources: {
        'spark-1::spark-1:vllm-family:21000::vllm-family': 'engine-wide',
      },
      dailyBuckets: {
        '2026-12-26': {
          date: '2026-12-26',
          promptTokens: 302,
          uncachedPromptTokens: 302,
          cachedTokens: 0,
          outputTokens: 0,
          estimatedCostUsd: (302 / 1_000_000) * 0.40,
          cacheSavingsUsd: 0,
          peakDecodeTps: null,
          peakPrefillTps: null,
          models: [
            {
              model: 'ov-model-0',
              backend: 'vllm',
              promptTokens: 200,
              uncachedPromptTokens: 200,
              cachedTokens: 0,
              outputTokens: 0,
              estimatedCostUsd: (200 / 1_000_000) * 0.40,
              cacheSavingsUsd: 0,
            },
          ],
          overflow: {
            modelCount: 1,
            promptTokens: 102,
            uncachedPromptTokens: 102,
            cachedTokens: 0,
            outputTokens: 0,
            estimatedCostUsd: (102 / 1_000_000) * 0.40,
            cacheSavingsUsd: 0,
            inputCostUsd: (102 / 1_000_000) * 0.40,
            cachedInputCostUsd: 0,
            outputCostUsd: 0,
          },
        },
      },
      dailyUncachedLedger: {
        'spark-1::vllm::ov-model-0': {
          '2026-12-26': 302,
        },
      },
    };
    fs.writeFileSync(legacySplitPath, JSON.stringify(legacySplit, null, 2));

    const splitStore = new TokenStore({
      filePath: legacySplitPath,
      getPricingOverrides: () => overrides,
    });
    splitStore.observeEngine(
      'spark-1',
      'DGX Spark 1',
      makeEngine({
        id: 'spark-1:vllm:21000',
        nodeId: 'spark-1',
        backend: 'vllm',
        model: 'ov-model-0',
        promptIncludesCached: true,
        promptTokensTotal: 302,
        cachedTokensTotal: 290,
        outputTokensTotal: 0,
        decodeTps: null,
        prefillTps: null,
      }),
    );
    const sb = splitStore.getSummary().dailyHistory?.[0];
    assert.ok(sb);
    assert.equal(sb.uncachedPromptTokens, 12);
    assert.equal(sb.cachedTokens, 290);
    assert.equal(sb.models?.[0].uncachedPromptTokens, 0);
    assert.equal(sb.models?.[0].cachedTokens, 200);
    assert.equal(sb.overflow?.uncachedPromptTokens, 12);
    assert.equal(sb.overflow?.cachedTokens, 90);
    assert.equal(
      (sb.models?.[0].uncachedPromptTokens ?? 0) + (sb.overflow?.uncachedPromptTokens ?? 0),
      sb.uncachedPromptTokens,
    );
    assert.equal(
      (sb.models?.[0].cachedTokens ?? 0) + (sb.overflow?.cachedTokens ?? 0),
      sb.cachedTokens,
    );
    await splitStore.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

function assertStrictDailyConservation(
  store: TokenStore,
  overrides: PricingRateOverrides,
  context: string,
): void {
  const summary = store.getSummary();
  const rows = store.getRows();
  const daily = summary.dailyHistory ?? [];

  let sumDayP = 0;
  let sumDayU = 0;
  let sumDayC = 0;
  let sumDayO = 0;
  let sumDayCost = 0;
  let sumDaySavings = 0;

  const perModelDaily = new Map<
    string,
    { prompt: number; uncached: number; cached: number; output: number; cost: number; savings: number }
  >();

  for (const b of daily) {
    assert.ok(b.promptTokens >= 0, `${context}: bucket ${b.date} prompt >= 0`);
    assert.ok(b.uncachedPromptTokens >= 0, `${context}: bucket ${b.date} uncached >= 0`);
    assert.ok(b.cachedTokens >= 0, `${context}: bucket ${b.date} cached >= 0`);
    assert.ok(b.outputTokens >= 0, `${context}: bucket ${b.date} output >= 0`);
    assert.ok(b.cachedTokens <= b.promptTokens, `${context}: bucket ${b.date} cached (${b.cachedTokens}) <= prompt (${b.promptTokens})`);
    assert.equal(
      b.uncachedPromptTokens + b.cachedTokens,
      b.promptTokens,
      `${context}: bucket ${b.date} U (${b.uncachedPromptTokens}) + C (${b.cachedTokens}) === P (${b.promptTokens})`,
    );

    let mP = 0;
    let mU = 0;
    let mC = 0;
    let mO = 0;
    let mCost = 0;
    let mSav = 0;

    for (const m of b.models ?? []) {
      assert.ok(m.promptTokens >= 0, `${context}: ${b.date} ${m.model} prompt >= 0`);
      assert.ok(m.uncachedPromptTokens >= 0, `${context}: ${b.date} ${m.model} uncached >= 0`);
      assert.ok(m.cachedTokens >= 0, `${context}: ${b.date} ${m.model} cached >= 0`);
      assert.ok(m.outputTokens >= 0, `${context}: ${b.date} ${m.model} output >= 0`);
      assert.ok(
        m.cachedTokens <= m.promptTokens,
        `${context}: ${b.date} ${m.model} cached (${m.cachedTokens}) <= prompt (${m.promptTokens})`,
      );
      assert.equal(
        m.uncachedPromptTokens + m.cachedTokens,
        m.promptTokens,
        `${context}: ${b.date} ${m.model} U (${m.uncachedPromptTokens}) + C (${m.cachedTokens}) === P (${m.promptTokens})`,
      );
      const expectedRowCost = estimateTokenRowCost(
        {
          key: `check::${m.backend ?? 'mlx-serve'}::${m.model}`,
          nodeId: 'studio-1',
          nodeName: 'Mac Studio 1',
          backend: m.backend ?? 'mlx-serve',
          model: m.model,
          promptTokens: m.promptTokens,
          uncachedPromptTokens: m.uncachedPromptTokens,
          cachedTokens: m.cachedTokens,
          outputTokens: m.outputTokens,
          peakDecodeTps: 0,
          peakPrefillTps: 0,
          lastUpdatedTs: 0,
        },
        overrides,
      );
      assert.ok(
        Math.abs(m.estimatedCostUsd - expectedRowCost.totalCostUsd) < 1e-12,
        `${context}: ${b.date} ${m.model} cost ${m.estimatedCostUsd} vs ${expectedRowCost.totalCostUsd}`,
      );
      assert.ok(
        Math.abs(m.cacheSavingsUsd - expectedRowCost.cacheSavingsUsd) < 1e-12,
        `${context}: ${b.date} ${m.model} savings ${m.cacheSavingsUsd} vs ${expectedRowCost.cacheSavingsUsd}`,
      );

      mP += m.promptTokens;
      mU += m.uncachedPromptTokens;
      mC += m.cachedTokens;
      mO += m.outputTokens;
      mCost += m.estimatedCostUsd;
      mSav += m.cacheSavingsUsd;

      const mk = `${m.backend ?? ''}::${m.model}`;
      const acc = perModelDaily.get(mk) ?? {
        prompt: 0,
        uncached: 0,
        cached: 0,
        output: 0,
        cost: 0,
        savings: 0,
      };
      acc.prompt += m.promptTokens;
      acc.uncached += m.uncachedPromptTokens;
      acc.cached += m.cachedTokens;
      acc.output += m.outputTokens;
      acc.cost += m.estimatedCostUsd;
      acc.savings += m.cacheSavingsUsd;
      perModelDaily.set(mk, acc);
    }

    if (b.overflow) {
      assert.ok(b.overflow.cachedTokens <= b.overflow.promptTokens, `${context}: ${b.date} overflow cached <= prompt`);
      assert.equal(
        b.overflow.uncachedPromptTokens + b.overflow.cachedTokens,
        b.overflow.promptTokens,
        `${context}: ${b.date} overflow U + C === P`,
      );
      mP += b.overflow.promptTokens;
      mU += b.overflow.uncachedPromptTokens;
      mC += b.overflow.cachedTokens;
      mO += b.overflow.outputTokens;
      mCost += b.overflow.estimatedCostUsd;
      mSav += b.overflow.cacheSavingsUsd;
    }

    assert.equal(mP, b.promptTokens, `${context}: ${b.date} sum(models.P) === bucket.P`);
    assert.equal(mU, b.uncachedPromptTokens, `${context}: ${b.date} sum(models.U) === bucket.U`);
    assert.equal(mC, b.cachedTokens, `${context}: ${b.date} sum(models.C) === bucket.C`);
    assert.equal(mO, b.outputTokens, `${context}: ${b.date} sum(models.O) === bucket.O`);
    assert.ok(Math.abs(mCost - b.estimatedCostUsd) < 1e-12, `${context}: ${b.date} sum(models.cost) === bucket.cost`);
    assert.ok(Math.abs(mSav - b.cacheSavingsUsd) < 1e-12, `${context}: ${b.date} sum(models.savings) === bucket.savings`);

    sumDayP += b.promptTokens;
    sumDayU += b.uncachedPromptTokens;
    sumDayC += b.cachedTokens;
    sumDayO += b.outputTokens;
    sumDayCost += b.estimatedCostUsd;
    sumDaySavings += b.cacheSavingsUsd;
  }

  assert.equal(sumDayP, summary.promptTokens, `${context}: sum(daily.P) === lifetime.P`);
  assert.equal(sumDayU, summary.uncachedPromptTokens, `${context}: sum(daily.U) === lifetime.U`);
  assert.equal(sumDayC, summary.cachedTokens, `${context}: sum(daily.C) === lifetime.C`);
  assert.equal(sumDayO, summary.outputTokens, `${context}: sum(daily.O) === lifetime.O`);

  const fleetCost = estimateFleetTokenCosts(rows, summary, overrides);
  assert.ok(
    Math.abs(sumDayCost - fleetCost.totalCostUsd) < 1e-12,
    `${context}: sum(daily.cost) (${sumDayCost}) === lifetime.cost (${fleetCost.totalCostUsd})`,
  );
  assert.ok(
    Math.abs(sumDaySavings - fleetCost.cacheSavingsUsd) < 1e-12,
    `${context}: sum(daily.savings) (${sumDaySavings}) === lifetime.savings (${fleetCost.cacheSavingsUsd})`,
  );

  const perModelLifetime = new Map<
    string,
    { prompt: number; uncached: number; cached: number; output: number }
  >();
  for (const r of rows) {
    const u = r.uncachedPromptTokens ?? Math.max(0, r.promptTokens - r.cachedTokens);
    assert.equal(u + r.cachedTokens, r.promptTokens, `${context}: row ${r.model} U + C === P`);
    const mk = `${r.backend}::${r.model}`;
    const acc = perModelLifetime.get(mk) ?? { prompt: 0, uncached: 0, cached: 0, output: 0 };
    acc.prompt += r.promptTokens;
    acc.uncached += u;
    acc.cached += r.cachedTokens;
    acc.output += r.outputTokens;
    perModelLifetime.set(mk, acc);
  }
  assert.equal(perModelDaily.size, perModelLifetime.size, `${context}: daily model set matches lifetime`);
  for (const [mk, life] of perModelLifetime.entries()) {
    const d = perModelDaily.get(mk);
    assert.ok(d, `${context}: daily missing model ${mk}`);
    assert.equal(d.prompt, life.prompt, `${context}: ${mk} daily P === lifetime P`);
    assert.equal(d.uncached, life.uncached, `${context}: ${mk} daily U === lifetime U`);
    assert.equal(d.cached, life.cached, `${context}: ${mk} daily C === lifetime C`);
    assert.equal(d.output, life.output, `${context}: ${mk} daily O === lifetime O`);
  }
}

test('R16 P1: same-day mixed pending attribution + late cache recovery conserves exact daily bucket, per-model U+C=P, and USD', async (t) => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-r16-p1-sameday-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  try {
    const dayTs = Date.parse('2026-12-27T12:00:00.000Z');
    t.mock.method(Date, 'now', () => dayTs);

    const overrides: PricingRateOverrides = {
      'Model-A': { inputPer1M: 1.0, cachedInputPer1M: 0.2, outputPer1M: 2.0, hasCacheDiscount: true },
      'Model-B': { inputPer1M: 2.0, cachedInputPer1M: 0.5, outputPer1M: 4.0, hasCacheDiscount: true },
    };
    const store = new TokenStore({ filePath, getPricingOverrides: () => overrides });

    // Poll 1: agg 100/30, A 60/20, B 40/10 (output mirrors prompt)
    store.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8080',
        backend: 'mlx-serve',
        model: 'Model-A',
        models: ['Model-A', 'Model-B'],
        activeModels: ['Model-A', 'Model-B'],
        currentlyActiveModels: ['Model-A', 'Model-B'],
        promptIncludesCached: true,
        promptTokensTotal: 100,
        cachedTokensTotal: 30,
        outputTokensTotal: 100,
        perModelTokens: [
          { model: 'Model-A', promptTokens: 60, cachedTokens: 20, outputTokens: 60, active: true },
          { model: 'Model-B', promptTokens: 40, cachedTokens: 10, outputTokens: 40, active: true },
        ],
      }),
    );

    // Poll 2: agg 110/35 (aggregate only)
    store.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8080',
        backend: 'mlx-serve',
        model: 'Model-A',
        models: ['Model-A', 'Model-B'],
        activeModels: ['Model-A', 'Model-B'],
        currentlyActiveModels: ['Model-A', 'Model-B'],
        promptIncludesCached: true,
        promptTokensTotal: 110,
        cachedTokensTotal: 35,
        outputTokensTotal: 110,
        perModelTokens: undefined,
      }),
    );

    // Poll 3: agg 120/missing (aggregate only)
    store.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8080',
        backend: 'mlx-serve',
        model: 'Model-A',
        models: ['Model-A', 'Model-B'],
        activeModels: ['Model-A', 'Model-B'],
        currentlyActiveModels: ['Model-A', 'Model-B'],
        promptIncludesCached: true,
        promptTokensTotal: 120,
        cachedTokensTotal: null,
        outputTokensTotal: 120,
        perModelTokens: undefined,
      }),
    );

    // Poll 4: agg 120/40, A 70/22, B 50/18
    store.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8080',
        backend: 'mlx-serve',
        model: 'Model-A',
        models: ['Model-A', 'Model-B'],
        activeModels: ['Model-A', 'Model-B'],
        currentlyActiveModels: ['Model-A', 'Model-B'],
        promptIncludesCached: true,
        promptTokensTotal: 120,
        cachedTokensTotal: 40,
        outputTokensTotal: 120,
        perModelTokens: [
          { model: 'Model-A', promptTokens: 70, cachedTokens: 22, outputTokens: 70, active: true },
          { model: 'Model-B', promptTokens: 50, cachedTokens: 18, outputTokens: 50, active: true },
        ],
      }),
    );

    const summary = store.getSummary();
    assert.equal(summary.promptTokens, 120);
    assert.equal(summary.uncachedPromptTokens, 80);
    assert.equal(summary.cachedTokens, 40);
    assert.equal(summary.outputTokens, 120);

    const b = summary.dailyHistory?.[0];
    assert.ok(b);
    assert.equal(b.promptTokens, 120);
    assert.equal(b.uncachedPromptTokens, 80);
    assert.equal(b.cachedTokens, 40);
    assert.equal(b.outputTokens, 120);

    const mA = b.models?.find((m) => m.model === 'Model-A');
    const mB = b.models?.find((m) => m.model === 'Model-B');
    assert.deepEqual(
      { p: mA?.promptTokens, u: mA?.uncachedPromptTokens, c: mA?.cachedTokens, o: mA?.outputTokens },
      { p: 70, u: 48, c: 22, o: 70 },
    );
    assert.deepEqual(
      { p: mB?.promptTokens, u: mB?.uncachedPromptTokens, c: mB?.cachedTokens, o: mB?.outputTokens },
      { p: 50, u: 32, c: 18, o: 50 },
    );

    assertStrictDailyConservation(store, overrides, 'same-day 4-poll');
    await store.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('R16 P1: cross-midnight mixed pending attribution + late cache split conserves daily buckets, models, and USD across save/reload', async (t) => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-r16-p1-midnight-'));
  const filePath = path.join(tmpDir, 'tokens.json');
  try {
    let now = Date.parse('2026-12-26T23:55:00.000Z');
    t.mock.method(Date, 'now', () => now);

    const overrides: PricingRateOverrides = {
      'Model-A': { inputPer1M: 1.0, cachedInputPer1M: 0.2, outputPer1M: 2.0, hasCacheDiscount: true },
      'Model-B': { inputPer1M: 2.0, cachedInputPer1M: 0.5, outputPer1M: 4.0, hasCacheDiscount: true },
    };

    const store1 = new TokenStore({ filePath, getPricingOverrides: () => overrides });

    // Day 1 Poll 1: agg 100/30, A 60/20, B 40/10
    store1.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8080',
        backend: 'mlx-serve',
        model: 'Model-A',
        models: ['Model-A', 'Model-B'],
        activeModels: ['Model-A', 'Model-B'],
        currentlyActiveModels: ['Model-A', 'Model-B'],
        promptIncludesCached: true,
        promptTokensTotal: 100,
        cachedTokensTotal: 30,
        outputTokensTotal: 100,
        perModelTokens: [
          { model: 'Model-A', promptTokens: 60, cachedTokens: 20, outputTokens: 60, active: true },
          { model: 'Model-B', promptTokens: 40, cachedTokens: 10, outputTokens: 40, active: true },
        ],
      }),
    );

    // Day 1 Poll 2: agg 110/missing (aggregate only)
    store1.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8080',
        backend: 'mlx-serve',
        model: 'Model-A',
        models: ['Model-A', 'Model-B'],
        activeModels: ['Model-A', 'Model-B'],
        currentlyActiveModels: ['Model-A', 'Model-B'],
        promptIncludesCached: true,
        promptTokensTotal: 110,
        cachedTokensTotal: null,
        outputTokensTotal: 110,
        perModelTokens: undefined,
      }),
    );

    // Save & reload across UTC midnight!
    assert.equal(await store1.dispose(2000), true);
    now = Date.parse('2026-12-27T00:05:00.000Z');
    const store2 = new TokenStore({ filePath, getPricingOverrides: () => overrides });

    // Day 2 Poll 3: agg 120/40 (aggregate only)
    store2.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8080',
        backend: 'mlx-serve',
        model: 'Model-A',
        models: ['Model-A', 'Model-B'],
        activeModels: ['Model-A', 'Model-B'],
        currentlyActiveModels: ['Model-A', 'Model-B'],
        promptIncludesCached: true,
        promptTokensTotal: 120,
        cachedTokensTotal: 40,
        outputTokensTotal: 120,
        perModelTokens: undefined,
      }),
    );

    // Day 2 Poll 4: agg 120/40, A 70/22, B 50/18
    store2.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8080',
        backend: 'mlx-serve',
        model: 'Model-A',
        models: ['Model-A', 'Model-B'],
        activeModels: ['Model-A', 'Model-B'],
        currentlyActiveModels: ['Model-A', 'Model-B'],
        promptIncludesCached: true,
        promptTokensTotal: 120,
        cachedTokensTotal: 40,
        outputTokensTotal: 120,
        perModelTokens: [
          { model: 'Model-A', promptTokens: 70, cachedTokens: 22, outputTokens: 70, active: true },
          { model: 'Model-B', promptTokens: 50, cachedTokens: 18, outputTokens: 50, active: true },
        ],
      }),
    );

    assertStrictDailyConservation(store2, overrides, 'cross-midnight split');
    assert.equal(store2.getSummary().promptTokens, 120);
    assert.equal(store2.getSummary().uncachedPromptTokens, 80);
    assert.equal(store2.getSummary().cachedTokens, 40);
    assert.equal(store2.getSummary().outputTokens, 120);

    // Verify reload after reconciliation preserves exact conservation
    assert.equal(await store2.dispose(2000), true);
    const store3 = new TokenStore({ filePath, getPricingOverrides: () => overrides });
    assertStrictDailyConservation(store3, overrides, 'cross-midnight split post-reload');
    await store3.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('R16 P1: full 784-case cross-midnight sweep (2-poll agg/A/B visibility x cache-presence x active-mode) achieves 784/784 exact daily, model, and USD conservation with reload', async (t) => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-r16-p1-784-'));
  try {
    let now = Date.parse('2026-12-26T23:50:00.000Z');
    t.mock.method(Date, 'now', () => now);

    const overrides: PricingRateOverrides = {
      'Model-A': { inputPer1M: 1.2, cachedInputPer1M: 0.25, outputPer1M: 2.4, hasCacheDiscount: true },
      'Model-B': { inputPer1M: 3.0, cachedInputPer1M: 0.6, outputPer1M: 6.0, hasCacheDiscount: true },
    };

    type VisMode = 'agg' | 'A' | 'B' | 'agg+A' | 'agg+B' | 'A+B' | 'agg+A+B';
    const visModes: VisMode[] = ['agg', 'A', 'B', 'agg+A', 'agg+B', 'A+B', 'agg+A+B'];
    const cacheModes = [true, false] as const;

    interface PollShape {
      vis: VisMode;
      cachePresent: boolean;
      active: string[];
    }

    const poll2Shapes: PollShape[] = [];
    const poll3Shapes: PollShape[] = [];
    for (const vis of visModes) {
      for (const cachePresent of cacheModes) {
        for (const active of [['Model-A'], ['Model-A', 'Model-B']]) {
          poll2Shapes.push({ vis, cachePresent, active });
        }
        for (const active of [['Model-B'], ['Model-A', 'Model-B']]) {
          poll3Shapes.push({ vis, cachePresent, active });
        }
      }
    }
    assert.equal(poll2Shapes.length, 28);
    assert.equal(poll3Shapes.length, 28);

    const buildPoll = (
      shape: PollShape,
      aggP: number,
      aggC: number,
      aP: number,
      aC: number,
      bP: number,
      bC: number,
    ): EngineSnapshot => {
      const hasAgg = shape.vis.includes('agg');
      const hasA = shape.vis.includes('A');
      const hasB = shape.vis.includes('B');
      const perModel: NonNullable<EngineSnapshot['perModelTokens']> = [];
      if (hasA) {
        perModel.push({
          model: 'Model-A',
          promptTokens: aP,
          cachedTokens: shape.cachePresent ? aC : null,
          outputTokens: aP,
          active: shape.active.includes('Model-A'),
        });
      }
      if (hasB) {
        perModel.push({
          model: 'Model-B',
          promptTokens: bP,
          cachedTokens: shape.cachePresent ? bC : null,
          outputTokens: bP,
          active: shape.active.includes('Model-B'),
        });
      }
      return makeEngine({
        id: 'studio-1:mlx-serve:8080',
        backend: 'mlx-serve',
        model: shape.active[0] ?? 'Model-A',
        models: ['Model-A', 'Model-B'],
        activeModels: shape.active,
        currentlyActiveModels: shape.active,
        promptIncludesCached: true,
        promptTokensTotal: hasAgg ? aggP : null,
        cachedTokensTotal: hasAgg ? (shape.cachePresent ? aggC : null) : null,
        outputTokensTotal: hasAgg ? aggP : null,
        perModelTokens: perModel.length > 0 ? perModel : undefined,
      });
    };

    let casesChecked = 0;
    for (let i = 0; i < poll2Shapes.length; i++) {
      for (let j = 0; j < poll3Shapes.length; j++) {
        const s2 = poll2Shapes[i];
        const s3 = poll3Shapes[j];
        const label = `case[${i},${j}] p2=${s2.vis}/${s2.cachePresent ? 'C' : 'noC'}/${s2.active.join('+')} -> p3=${s3.vis}/${s3.cachePresent ? 'C' : 'noC'}/${s3.active.join('+')}`;

        const casePath = path.join(tmpDir, `case-${i}-${j}.json`);
        now = Date.parse('2026-12-26T23:50:00.000Z');
        const store1 = new TokenStore({ filePath: casePath, getPricingOverrides: () => overrides });

        // Day 1 Poll 1: baseline per-model (A: 60/20, B: 40/10, agg: 100/30)
        store1.observeEngine(
          'studio-1',
          'Mac Studio 1',
          makeEngine({
            id: 'studio-1:mlx-serve:8080',
            backend: 'mlx-serve',
            model: 'Model-A',
            models: ['Model-A', 'Model-B'],
            activeModels: ['Model-A', 'Model-B'],
            currentlyActiveModels: ['Model-A', 'Model-B'],
            promptIncludesCached: true,
            promptTokensTotal: 100,
            cachedTokensTotal: 30,
            outputTokensTotal: 100,
            perModelTokens: [
              { model: 'Model-A', promptTokens: 60, cachedTokens: 20, outputTokens: 60, active: true },
              { model: 'Model-B', promptTokens: 40, cachedTokens: 10, outputTokens: 40, active: true },
            ],
          }),
        );

        // Day 1 Poll 2: true state A: 65/21, B: 45/14, agg: 110/35
        store1.observeEngine(
          'studio-1',
          'Mac Studio 1',
          buildPoll(s2, 110, 35, 65, 21, 45, 14),
        );

        // Persist and reload across UTC midnight (every case reloads across midnight!)
        assert.equal(await store1.dispose(2000), true);
        now = Date.parse('2026-12-27T00:05:00.000Z');
        const store2 = new TokenStore({ filePath: casePath, getPricingOverrides: () => overrides });

        // Day 2 Poll 3: true state A: 70/22, B: 50/18, agg: 120/40
        store2.observeEngine(
          'studio-1',
          'Mac Studio 1',
          buildPoll(s3, 120, 40, 70, 22, 50, 18),
        );

        // Day 2 Poll 4: full reconciliation (A: 70/22, B: 50/18, agg: 120/40)
        store2.observeEngine(
          'studio-1',
          'Mac Studio 1',
          makeEngine({
            id: 'studio-1:mlx-serve:8080',
            backend: 'mlx-serve',
            model: 'Model-A',
            models: ['Model-A', 'Model-B'],
            activeModels: ['Model-A', 'Model-B'],
            currentlyActiveModels: ['Model-A', 'Model-B'],
            promptIncludesCached: true,
            promptTokensTotal: 120,
            cachedTokensTotal: 40,
            outputTokensTotal: 120,
            perModelTokens: [
              { model: 'Model-A', promptTokens: 70, cachedTokens: 22, outputTokens: 70, active: true },
              { model: 'Model-B', promptTokens: 50, cachedTokens: 18, outputTokens: 50, active: true },
            ],
          }),
        );

        const sum = store2.getSummary();
        assert.equal(sum.promptTokens, 120, `${label}: lifetime P`);
        assert.equal(sum.uncachedPromptTokens, 80, `${label}: lifetime U`);
        assert.equal(sum.cachedTokens, 40, `${label}: lifetime C`);
        assert.equal(sum.outputTokens, 120, `${label}: lifetime O`);
        assertStrictDailyConservation(store2, overrides, label);
        await store2.dispose(1000);
        fs.rmSync(casePath, { force: true });
        casesChecked += 1;
      }
    }

    assert.equal(casesChecked, 784, 'must execute all 784 cross-midnight sweep cases');
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('R16 P2: llama.cpp /slots accumulator epoch across restart, TTL eviction, and Prometheus bridgeOverlap reconciliation', async (t) => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-r16-p2-slots-epoch-'));
  const restartPath = path.join(tmpDir, 'tokens-restart.json');
  const ttlPath = path.join(tmpDir, 'tokens-ttl.json');
  const bridgePath = path.join(tmpDir, 'tokens-bridge.json');
  try {
    let now = 1_700_200_000_000;
    t.mock.method(Date, 'now', () => now);

    const node: import('../shared/types.ts').NodeConfig = {
      id: 'studio-4',
      name: 'Mac Studio 4',
      platform: 'apple-silicon',
      host: '127.0.0.1',
      connection: 'local',
      enabled: true,
      order: 0,
    };

    let metricsOnline = false;
    let promPred = 1030;
    let promPrompt = 4000;
    let slotDecoded = 100;

    t.mock.method(globalThis, 'fetch', async (url: string) => {
      const pathname = new URL(url).pathname;
      if (pathname === '/health') return Response.json({ status: 'ok' });
      if (pathname === '/v1/models') {
        return Response.json({
          data: [{ id: 'Qwen3-235B-A22B-Q4_K_M.gguf', owned_by: 'llamacpp' }],
        });
      }
      if (pathname === '/metrics') {
        if (!metricsOnline) {
          return new Response('metrics unavailable', { status: 501 });
        }
        return new Response(
          [
            'llamacpp:requests_processing 1',
            'llamacpp:requests_deferred 0',
            `llamacpp:tokens_predicted_total ${promPred}`,
            `llamacpp:prompt_tokens_total ${promPrompt}`,
            'llamacpp:predicted_tokens_seconds 50.0',
            'llamacpp:prompt_tokens_seconds 400.0',
          ].join('\n'),
          { status: 200, headers: { 'content-type': 'text/plain; version=0.0.4' } },
        );
      }
      if (pathname === '/slots') {
        return Response.json([
          {
            id: 0,
            n_ctx: 131072,
            speculative: false,
            is_processing: true,
            id_task: 777,
            n_prompt_tokens: 4000,
            n_prompt_tokens_processed: 4000,
            n_prompt_tokens_cache: 0,
            next_token: [{ has_next_token: true, n_remain: 900, n_decoded: slotDecoded }],
          },
        ]);
      }
      return new Response('', { status: 404 });
    });

    const pollSlots = async (probe: EngineProbe) => {
      const engines = await probe.probeNodeEngines(
        node,
        node.host,
        [{ port: 11520, process: 'llama-server', bind: '127.0.0.1', pid: 4400 }],
        [],
      );
      assert.equal(engines.length, 1);
      return engines[0];
    };

    // 1. Restart reproducer: 100 -> 110 (+10) -> save/reload TokenStore + fresh EngineProbe -> 110 -> 120 -> 130 === 10 -> 20 -> 30
    const probe1 = new EngineProbe();
    const store1 = new TokenStore({ filePath: restartPath });
    slotDecoded = 100;
    const rSeed1 = await pollSlots(probe1);
    assert.equal(rSeed1.tokenCounterSource, 'slots');
    assert.ok(rSeed1.tokenCounterEpochId, 'seed poll must emit tokenCounterEpochId');
    store1.observeEngine(node.id, node.name, rSeed1);
    assert.equal(store1.getSummary().outputTokens, 0);

    now += 2_000;
    slotDecoded = 110;
    const rDelta1 = await pollSlots(probe1);
    assert.equal(rDelta1.tokenCounterEpochId, rSeed1.tokenCounterEpochId);
    assert.equal(rDelta1.outputTokensTotal, 10);
    store1.observeEngine(node.id, node.name, rDelta1);
    assert.equal(store1.getSummary().outputTokens, 10);

    // Save/reload TokenStore + fresh EngineProbe
    assert.equal(await store1.dispose(2000), true);
    const probe2 = new EngineProbe();
    const store2 = new TokenStore({ filePath: restartPath });

    now += 2_000;
    slotDecoded = 110;
    const rSeed2 = await pollSlots(probe2);
    assert.ok(rSeed2.tokenCounterEpochId);
    assert.notEqual(rSeed2.tokenCounterEpochId, rSeed1.tokenCounterEpochId, 'fresh EngineProbe must start a new slots epochId');
    store2.observeEngine(node.id, node.name, rSeed2);
    assert.equal(store2.getSummary().outputTokens, 10);

    now += 2_000;
    slotDecoded = 120;
    const rDelta2 = await pollSlots(probe2);
    assert.equal(rDelta2.outputTokensTotal, 10);
    store2.observeEngine(node.id, node.name, rDelta2);
    assert.equal(store2.getSummary().outputTokens, 20, 'fresh EngineProbe first +10 must advance lifetime 10 -> 20');

    now += 2_000;
    slotDecoded = 130;
    const rDelta3 = await pollSlots(probe2);
    assert.equal(rDelta3.outputTokensTotal, 20);
    store2.observeEngine(node.id, node.name, rDelta3);
    assert.equal(store2.getSummary().outputTokens, 30, 'subsequent +10 must advance lifetime 20 -> 30');
    await store2.dispose(1000);

    // 2. TTL eviction reproducer: 100 -> 110 (+10) -> evict slots state on EngineProbe -> 110 -> 120 -> 130 === 10 -> 20 -> 30
    const probeTtl = new EngineProbe();
    const storeTtl = new TokenStore({ filePath: ttlPath });
    slotDecoded = 100;
    now += 10_000;
    storeTtl.observeEngine(node.id, node.name, await pollSlots(probeTtl));
    now += 2_000;
    slotDecoded = 110;
    const tDelta1 = await pollSlots(probeTtl);
    storeTtl.observeEngine(node.id, node.name, tDelta1);
    assert.equal(storeTtl.getSummary().outputTokens, 10);

    // Advance past PROBE_STATE_TTL_MS (30m) and trigger pruneCaches TTL eviction
    now += 35 * 60_000;
    const internalProbe = probeTtl as unknown as {
      llamaSlotState: Map<string, import('../server/collectors/engineProbe.ts').LlamaSlotEndpointState>;
      pruneCaches: (ts: number) => void;
    };
    internalProbe.pruneCaches(now);
    assert.equal(internalProbe.llamaSlotState.has('studio-4:11520'), false, 'llamaSlotState must be TTL-evicted');

    slotDecoded = 110;
    const tSeed2 = await pollSlots(probeTtl);
    assert.notEqual(tSeed2.tokenCounterEpochId, tDelta1.tokenCounterEpochId, 'TTL eviction must mint a new epochId');
    storeTtl.observeEngine(node.id, node.name, tSeed2);
    assert.equal(storeTtl.getSummary().outputTokens, 10);

    now += 2_000;
    slotDecoded = 120;
    storeTtl.observeEngine(node.id, node.name, await pollSlots(probeTtl));
    assert.equal(storeTtl.getSummary().outputTokens, 20, 'TTL eviction recovery must advance 10 -> 20');

    now += 2_000;
    slotDecoded = 130;
    storeTtl.observeEngine(node.id, node.name, await pollSlots(probeTtl));
    assert.equal(storeTtl.getSummary().outputTokens, 30, 'TTL eviction recovery must advance 20 -> 30');
    await storeTtl.dispose(1000);

    // 3. Combined slots epoch change + Prometheus bridgeOverlap preservation:
    //    10 + 10 + 10 = 30 slots across restart -> first Prom 1030 === lifetime 1030 (NOT 1060!)
    const probeB1 = new EngineProbe();
    const storeB1 = new TokenStore({ filePath: bridgePath });
    slotDecoded = 100;
    now += 10_000;
    storeB1.observeEngine(node.id, node.name, await pollSlots(probeB1));
    now += 2_000;
    slotDecoded = 110;
    storeB1.observeEngine(node.id, node.name, await pollSlots(probeB1));
    assert.equal(storeB1.getSummary().outputTokens, 10);
    assert.equal(await storeB1.dispose(2000), true);

    const probeB2 = new EngineProbe();
    const storeB2 = new TokenStore({ filePath: bridgePath });
    now += 2_000;
    slotDecoded = 110;
    storeB2.observeEngine(node.id, node.name, await pollSlots(probeB2));
    now += 2_000;
    slotDecoded = 120;
    storeB2.observeEngine(node.id, node.name, await pollSlots(probeB2));
    assert.equal(storeB2.getSummary().outputTokens, 20);
    now += 2_000;
    slotDecoded = 130;
    storeB2.observeEngine(node.id, node.name, await pollSlots(probeB2));
    assert.equal(storeB2.getSummary().outputTokens, 30);

    // First Prometheus scrape arrives with 1030 output / 4000 prompt (includes all 30 slots tokens)
    metricsOnline = true;
    promPred = 1030;
    promPrompt = 4000;
    now += 2_000;
    const promSnap = await pollSlots(probeB2);
    assert.equal(promSnap.tokenCounterSource, 'prometheus');
    storeB2.observeEngine(node.id, node.name, promSnap);
    assert.equal(
      storeB2.getSummary().outputTokens,
      1030,
      'slots epoch change must preserve cumulative prometheus bridgeOverlap (30), yielding 1030 instead of 1060',
    );
    assert.equal(storeB2.getSummary().promptTokens, 4000);

    // Subsequent Prometheus growth (+50) advances cleanly to 1080
    promPred = 1080;
    promPrompt = 4200;
    now += 2_000;
    storeB2.observeEngine(node.id, node.name, await pollSlots(probeB2));
    assert.equal(storeB2.getSummary().outputTokens, 1080);
    assert.equal(storeB2.getSummary().promptTokens, 4200);
    await storeB2.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('Official Thinking Machines Tinker Serving pricing for Inkling models resists OpenRouter overrides', () => {
  const thirdPartyOverrides: PricingRateOverrides = {
    'thinkingmachines/inkling-2-mini': {
      inputPer1M: 0.02475,
      cachedInputPer1M: 0.01176,
      outputPer1M: 0.099,
      hasCacheDiscount: true,
      sourceId: 'thinkingmachines/inkling-2-mini',
    },
    'inkling-2-mini': {
      inputPer1M: 0.02475,
      cachedInputPer1M: 0.01176,
      outputPer1M: 0.099,
      hasCacheDiscount: true,
      sourceId: 'thinkingmachines/inkling-2-mini',
    },
    'unsloth/inkling-2-mini-gguf:ud-q4_k_m': {
      inputPer1M: 0.02,
      cachedInputPer1M: 0.01,
      outputPer1M: 0.08,
      hasCacheDiscount: true,
      sourceId: 'unsloth/inkling-2-mini-gguf:ud-q4_k_m',
    },
    'thinkingmachines/inkling-2-small': {
      inputPer1M: 0.05,
      cachedInputPer1M: 0.02,
      outputPer1M: 0.20,
      hasCacheDiscount: true,
      sourceId: 'thinkingmachines/inkling-2-small',
    },
    'thinkingmachines/inkling-small': {
      inputPer1M: 0.06,
      cachedInputPer1M: 0.03,
      outputPer1M: 0.25,
      hasCacheDiscount: true,
      sourceId: 'thinkingmachines/inkling-small',
    },
  };

  // Inkling 2 Mini variants match official Tinker Serving rates with or without OpenRouter overrides
  const miniVariants = [
    'Inkling-2-Mini',
    'Inkling 2 Mini',
    'Inkling-2-Mini-Base',
    'thinkingmachines/Inkling-2-Mini',
    'unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M',
    'Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed',
    'mlx-community/Inkling-2-Mini-4bit',
  ];
  for (const variant of miniVariants) {
    for (const overrides of [undefined, thirdPartyOverrides]) {
      const matched = matchModelPricingProfile(variant, overrides);
      assert.equal(matched.id, 'inkling-2-mini', `${variant} must match inkling-2-mini`);
      assert.equal(matched.label, 'Inkling 2 Mini');
      assert.equal(matched.provider, 'Thinking Machines');
      assert.equal(matched.referenceModel, 'thinkingmachines/Inkling-2-Mini');
      assert.equal(matched.inputPer1M, 0.15);
      assert.equal(matched.cachedInputPer1M, 0.015);
      assert.equal(matched.outputPer1M, 0.50);
      assert.equal(matched.hasCacheDiscount, true);
      assert.equal(matched.preferOfficialPricing, true);
      assert.equal(matched.effectiveDate, '2026-10-19');
      assert.equal(matched.sourceUrl, 'https://thinkingmachines.ai/tinker/pricing/');
    }
  }

  // Inkling 2 Small must match inkling-2-small (NOT inkling-small)
  for (const variant of ['Inkling-2-Small', 'Inkling 2 Small', 'thinkingmachines/Inkling-2-Small']) {
    for (const overrides of [undefined, thirdPartyOverrides]) {
      const matched = matchModelPricingProfile(variant, overrides);
      assert.equal(matched.id, 'inkling-2-small', `${variant} must match inkling-2-small`);
      assert.equal(matched.label, 'Inkling 2 Small');
      assert.equal(matched.provider, 'Thinking Machines');
      assert.equal(matched.referenceModel, 'thinkingmachines/Inkling-2-Small');
      assert.equal(matched.inputPer1M, 0.30);
      assert.equal(matched.cachedInputPer1M, 0.03);
      assert.equal(matched.outputPer1M, 1.00);
      assert.equal(matched.hasCacheDiscount, true);
      assert.equal(matched.preferOfficialPricing, true);
      assert.equal(matched.effectiveDate, '2026-10-19');
      assert.equal(matched.sourceUrl, 'https://thinkingmachines.ai/tinker/pricing/');
    }
  }

  // Inkling-Small matches inkling-small at $0.30 / $0.06 / $1.20
  for (const variant of ['Inkling-Small', 'Inkling Small', 'thinkingmachines/Inkling-Small']) {
    for (const overrides of [undefined, thirdPartyOverrides]) {
      const matched = matchModelPricingProfile(variant, overrides);
      assert.equal(matched.id, 'inkling-small', `${variant} must match inkling-small`);
      assert.equal(matched.label, 'Inkling-Small');
      assert.equal(matched.provider, 'Thinking Machines');
      assert.equal(matched.referenceModel, 'thinkingmachines/Inkling-Small');
      assert.equal(matched.inputPer1M, 0.30);
      assert.equal(matched.cachedInputPer1M, 0.06);
      assert.equal(matched.outputPer1M, 1.20);
      assert.equal(matched.hasCacheDiscount, true);
      assert.equal(matched.preferOfficialPricing, true);
      assert.equal(matched.effectiveDate, '2026-10-19');
      assert.equal(matched.sourceUrl, 'https://thinkingmachines.ai/tinker/pricing/');
    }
  }

  // getEffectiveModelProfiles also preserves official Tinker Serving rates when OpenRouter overrides exist
  const effProfiles = Object.fromEntries(
    getEffectiveModelProfiles(thirdPartyOverrides).map((p) => [p.id, p]),
  );
  assert.equal(effProfiles['inkling-2-mini']?.provider, 'Thinking Machines');
  assert.equal(effProfiles['inkling-2-mini']?.inputPer1M, 0.15);
  assert.equal(effProfiles['inkling-2-mini']?.cachedInputPer1M, 0.015);
  assert.equal(effProfiles['inkling-2-mini']?.outputPer1M, 0.50);
  assert.equal(effProfiles['inkling-2-small']?.inputPer1M, 0.30);
  assert.equal(effProfiles['inkling-2-small']?.cachedInputPer1M, 0.03);
  assert.equal(effProfiles['inkling-2-small']?.outputPer1M, 1.00);
  assert.equal(effProfiles['inkling-small']?.inputPer1M, 0.30);
  assert.equal(effProfiles['inkling-small']?.cachedInputPer1M, 0.06);
  assert.equal(effProfiles['inkling-small']?.outputPer1M, 1.20);

  // estimateTokenRowCost computes exact USD & 90% cache savings for Inkling-2-Mini
  const row: TokenTotalRow = {
    key: 'studio-1::mtplx::Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed',
    nodeId: 'studio-1',
    nodeName: 'Mac Studio 1',
    backend: 'mtplx',
    model: 'Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed',
    promptTokens: 3_000_000,
    uncachedPromptTokens: 1_000_000,
    cachedTokens: 2_000_000,
    outputTokens: 1_000_000,
    peakDecodeTps: 180,
    peakPrefillTps: 1200,
    lastUpdatedTs: Date.now(),
  };

  for (const overrides of [undefined, thirdPartyOverrides]) {
    const est = estimateTokenRowCost(row, overrides);
    assert.equal(est.profile.id, 'inkling-2-mini');
    assert.equal(est.confidence, 'high');
    // 1M * $0.15 = $0.15 uncached; 2M * $0.015 = $0.03 cached; 1M * $0.50 = $0.50 output -> $0.68 total
    assert.ok(Math.abs(est.inputCostUsd - 0.15) < 1e-9);
    assert.ok(Math.abs(est.cachedInputCostUsd - 0.03) < 1e-9);
    assert.ok(Math.abs(est.outputCostUsd - 0.50) < 1e-9);
    assert.ok(Math.abs(est.totalCostUsd - 0.68) < 1e-9);
    // 90% cache discount: 2M * ($0.15 - $0.015) = $0.27 saved (90% of $0.30)
    assert.ok(Math.abs(est.cacheSavingsUsd - 0.27) < 1e-9);
  }
});

test('LuceBox luceqwen4-35b-fast and qwen4-35b variants match qwen4-35b-a3b (default and with OpenRouter overrides)', () => {
  const openRouterOverrides: PricingRateOverrides = {
    'qwen/qwen4-35b-a3b': {
      inputPer1M: 0.10,
      cachedInputPer1M: 0.02,
      outputPer1M: 0.50,
      hasCacheDiscount: true,
      sourceId: 'qwen/qwen4-35b-a3b',
    },
  };

  const baseLuce = matchModelPricingProfile('luceqwen4-35b-fast');
  const baseStd = matchModelPricingProfile('Qwen4-35B-A3B');
  const baseNoA3b = matchModelPricingProfile('Qwen4-35B');

  assert.equal(baseLuce.id, 'qwen4-35b-a3b');
  assert.equal(baseNoA3b.id, 'qwen4-35b-a3b');
  assert.equal(baseLuce.inputPer1M, baseStd.inputPer1M);
  assert.equal(baseLuce.cachedInputPer1M, baseStd.cachedInputPer1M);
  assert.equal(baseLuce.outputPer1M, baseStd.outputPer1M);
  assert.equal(baseLuce.hasCacheDiscount, false);

  const liveLuce = matchModelPricingProfile('luceqwen4-35b-fast', openRouterOverrides);
  const liveStd = matchModelPricingProfile('Qwen4-35B-A3B', openRouterOverrides);
  assert.equal(liveLuce.id, 'qwen4-35b-a3b');
  assert.equal(liveLuce.inputPer1M, 0.10);
  assert.equal(liveLuce.cachedInputPer1M, 0.02);
  assert.equal(liveLuce.outputPer1M, 0.50);
  assert.equal(liveLuce.hasCacheDiscount, true);
  assert.equal(liveLuce.inputPer1M, liveStd.inputPer1M);
  assert.equal(liveLuce.cachedInputPer1M, liveStd.cachedInputPer1M);
  assert.equal(liveLuce.outputPer1M, liveStd.outputPer1M);

  // Larger Qwen4 MoE models must not match qwen4-35b-a3b
  assert.equal(matchModelPricingProfile('Qwen4-235B-A22B').id, 'qwen-large-moe');
});

test('TokenStore preserves baseline continuity across verified vllm->tundra reclassification without merging unrelated engines (P1)', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-tok-tundra-reclass-'));
  try {
    // 1. Reload with same (gpu-1:8080, qwen4) and same counters (100/20/50) -> zero double count,
    //    followed by real increment (+30/+5/+20) and real restart reset (+15/+3/+8).
    {
      const filePath = path.join(tmpDir, 'reclass-same-model.json');
      const s1 = new TokenStore({ filePath });
      s1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'vllm',
        model: 'qwen4',
        models: ['qwen4'],
        residentModels: ['qwen4'],
        promptTokensTotal: 100,
        cachedTokensTotal: 20,
        outputTokensTotal: 50,
        promptIncludesCached: true,
        perModelTokens: [],
      }));
      assert.deepEqual(
        {
          p: s1.getLifetimeTotals().promptTokens,
          c: s1.getLifetimeTotals().cachedTokens,
          o: s1.getLifetimeTotals().outputTokens,
        },
        { p: 100, c: 20, o: 50 },
      );
      assert.equal(await s1.dispose(2000), true);

      const s2 = new TokenStore({ filePath });
      // Same counters after upgrade to tundra -> must NOT double-count to 200/40/100
      s2.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'tundra',
        model: 'qwen4',
        models: ['qwen4'],
        residentModels: ['qwen4'],
        promptTokensTotal: 100,
        cachedTokensTotal: 20,
        outputTokensTotal: 50,
        promptIncludesCached: true,
        perModelTokens: [],
      }));
      assert.deepEqual(
        {
          p: s2.getLifetimeTotals().promptTokens,
          c: s2.getLifetimeTotals().cachedTokens,
          o: s2.getLifetimeTotals().outputTokens,
        },
        { p: 100, c: 20, o: 50 },
      );

      // Real increment (+30/+5/+20)
      s2.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'tundra',
        model: 'qwen4',
        models: ['qwen4'],
        residentModels: ['qwen4'],
        promptTokensTotal: 130,
        cachedTokensTotal: 25,
        outputTokensTotal: 70,
        promptIncludesCached: true,
        perModelTokens: [],
      }));
      assert.deepEqual(
        {
          p: s2.getLifetimeTotals().promptTokens,
          c: s2.getLifetimeTotals().cachedTokens,
          o: s2.getLifetimeTotals().outputTokens,
        },
        { p: 130, c: 25, o: 70 },
      );

      // Real counter reset after Tundra restart (+15/+3/+8)
      s2.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'tundra',
        model: 'qwen4',
        models: ['qwen4'],
        residentModels: ['qwen4'],
        promptTokensTotal: 15,
        cachedTokensTotal: 3,
        outputTokensTotal: 8,
        promptIncludesCached: true,
        perModelTokens: [],
      }));
      assert.deepEqual(
        {
          p: s2.getLifetimeTotals().promptTokens,
          c: s2.getLifetimeTotals().cachedTokens,
          o: s2.getLifetimeTotals().outputTokens,
        },
        { p: 145, c: 28, o: 78 },
      );
      await s2.dispose(2000);
    }

    // 2. Upgraded GGUF display name ('Qwen4-35B-A3B-FROST3.5') with preserved servedModel='qwen4'
    //    still matches prior vllm row for 'qwen4' and avoids double-counting.
    {
      const filePath = path.join(tmpDir, 'reclass-served-model.json');
      const s1 = new TokenStore({ filePath });
      s1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'vllm',
        model: 'qwen4',
        models: ['qwen4'],
        residentModels: ['qwen4'],
        promptTokensTotal: 100,
        cachedTokensTotal: 20,
        outputTokensTotal: 50,
        promptIncludesCached: true,
        perModelTokens: [],
      }));
      assert.equal(await s1.dispose(2000), true);

      const s2 = new TokenStore({ filePath });
      s2.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'tundra',
        model: 'Qwen4-35B-A3B-FROST3.5',
        models: ['Qwen4-35B-A3B-FROST3.5'],
        servedModel: 'qwen4',
        servedModels: ['qwen4'],
        residentModels: ['Qwen4-35B-A3B-FROST3.5'],
        promptTokensTotal: 100,
        cachedTokensTotal: 20,
        outputTokensTotal: 50,
        promptIncludesCached: true,
        perModelTokens: [],
      }));
      assert.deepEqual(
        {
          p: s2.getLifetimeTotals().promptTokens,
          c: s2.getLifetimeTotals().cachedTokens,
          o: s2.getLifetimeTotals().outputTokens,
        },
        { p: 100, c: 20, o: 50 },
      );
      await s2.dispose(2000);
    }

    // 3. Unrelated vLLM engine (different model) on the same port must NOT merge with Tundra
    {
      const filePath = path.join(tmpDir, 'unrelated-engine-no-merge.json');
      const s1 = new TokenStore({ filePath });
      s1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'vllm',
        model: 'Qwen/Qwen3-32B',
        models: ['Qwen/Qwen3-32B'],
        residentModels: ['Qwen/Qwen3-32B'],
        promptTokensTotal: 100,
        cachedTokensTotal: 20,
        outputTokensTotal: 50,
        promptIncludesCached: true,
        perModelTokens: [],
      }));
      assert.equal(await s1.dispose(2000), true);

      const s2 = new TokenStore({ filePath });
      s2.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'tundra',
        model: 'qwen4',
        models: ['qwen4'],
        residentModels: ['qwen4'],
        promptTokensTotal: 120,
        cachedTokensTotal: 25,
        outputTokensTotal: 60,
        promptIncludesCached: true,
        perModelTokens: [],
      }));
      assert.deepEqual(
        {
          p: s2.getLifetimeTotals().promptTokens,
          c: s2.getLifetimeTotals().cachedTokens,
          o: s2.getLifetimeTotals().outputTokens,
        },
        { p: 220, c: 45, o: 110 },
      );
      await s2.dispose(2000);
    }

    // 4. Real restart during upgrade (lower counters on first Tundra poll) counts new tokens
    {
      const filePath = path.join(tmpDir, 'real-restart-during-upgrade.json');
      const s1 = new TokenStore({ filePath });
      s1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'vllm',
        model: 'qwen4',
        models: ['qwen4'],
        residentModels: ['qwen4'],
        promptTokensTotal: 100,
        cachedTokensTotal: 20,
        outputTokensTotal: 50,
        promptIncludesCached: true,
        perModelTokens: [],
      }));
      assert.equal(await s1.dispose(2000), true);

      const s2 = new TokenStore({ filePath });
      s2.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'tundra',
        model: 'qwen4',
        models: ['qwen4'],
        residentModels: ['qwen4'],
        promptTokensTotal: 15,
        cachedTokensTotal: 3,
        outputTokensTotal: 8,
        promptIncludesCached: true,
        perModelTokens: [],
      }));
      assert.deepEqual(
        {
          p: s2.getLifetimeTotals().promptTokens,
          c: s2.getLifetimeTotals().cachedTokens,
          o: s2.getLifetimeTotals().outputTokens,
        },
        { p: 115, c: 23, o: 58 },
      );
      await s2.dispose(2000);
    }

    // 5. Strict endpoint ownership (P1): pre-PR vllm model-a on gpu-1:8080 (100/20/50)
    //    + vllm qwen4 on gpu-1:9090 (10/2/5) -> reload + new Tundra qwen4 on gpu-1:8080
    //    at 120/25/60 must NOT inherit model-a's baseline using the row owned by :9090,
    //    nor via an unrelated catalog entry in engine.models.
    {
      const filePath = path.join(tmpDir, 'cross-port-row-ownership.json');
      const s1 = new TokenStore({ filePath });
      s1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'vllm',
        model: 'model-a',
        models: ['model-a'],
        residentModels: ['model-a'],
        promptTokensTotal: 100,
        cachedTokensTotal: 20,
        outputTokensTotal: 50,
        promptIncludesCached: true,
        perModelTokens: [],
      }));
      s1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:9090',
        nodeId: 'gpu-1',
        port: 9090,
        backend: 'vllm',
        model: 'qwen4',
        models: ['qwen4'],
        residentModels: ['qwen4'],
        promptTokensTotal: 10,
        cachedTokensTotal: 2,
        outputTokensTotal: 5,
        promptIncludesCached: true,
        perModelTokens: [],
      }));
      assert.equal(await s1.dispose(2000), true);

      const s2 = new TokenStore({ filePath });
      s2.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'tundra',
        model: 'qwen4',
        models: ['qwen4', 'model-a'],
        residentModels: ['qwen4'],
        promptTokensTotal: 120,
        cachedTokensTotal: 25,
        outputTokensTotal: 60,
        promptIncludesCached: true,
        perModelTokens: [],
      }));
      assert.deepEqual(
        {
          p: s2.getLifetimeTotals().promptTokens,
          c: s2.getLifetimeTotals().cachedTokens,
          o: s2.getLifetimeTotals().outputTokens,
        },
        { p: 230, c: 47, o: 115 },
      );
      await s2.dispose(2000);
    }

    // 6. Genuine vLLM replacement with incompatible cachedMetricSource ('prompt_tokens_cached_total')
    //    must NOT inherit baseline when replaced by Tundra ('prefix_cache_hits_total'), whereas
    //    valid pre-PR Tundra ('prefix_cache_hits_total') still migrates cleanly without double counting.
    {
      const filePath = path.join(tmpDir, 'incompatible-cached-source.json');
      const s1 = new TokenStore({ filePath });
      s1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'vllm',
        model: 'qwen4',
        models: ['qwen4'],
        residentModels: ['qwen4'],
        promptTokensTotal: 100,
        cachedTokensTotal: 20,
        outputTokensTotal: 50,
        promptIncludesCached: true,
        perModelTokens: [],
        extra: { cachedMetricSource: 'prompt_tokens_cached_total' },
      }));
      assert.equal(await s1.dispose(2000), true);

      const s2 = new TokenStore({ filePath });
      s2.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'tundra',
        model: 'qwen4',
        models: ['qwen4'],
        residentModels: ['qwen4'],
        promptTokensTotal: 120,
        cachedTokensTotal: 25,
        outputTokensTotal: 60,
        promptIncludesCached: true,
        perModelTokens: [],
        extra: { cachedMetricSource: 'prefix_cache_hits_total' },
      }));
      assert.deepEqual(
        {
          p: s2.getLifetimeTotals().promptTokens,
          c: s2.getLifetimeTotals().cachedTokens,
          o: s2.getLifetimeTotals().outputTokens,
        },
        { p: 220, c: 45, o: 110 },
      );
      await s2.dispose(2000);
    }

    // 7. Valid pre-PR Tundra (misclassified as vllm with cachedMetricSource='prefix_cache_hits_total')
    //    migrates cleanly with zero double counting.
    {
      const filePath = path.join(tmpDir, 'valid-prefix-cache-migration.json');
      const s1 = new TokenStore({ filePath });
      s1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'vllm',
        model: 'qwen4',
        models: ['qwen4'],
        residentModels: ['qwen4'],
        promptTokensTotal: 100,
        cachedTokensTotal: 20,
        outputTokensTotal: 50,
        promptIncludesCached: true,
        perModelTokens: [],
        extra: { cachedMetricSource: 'prefix_cache_hits_total' },
      }));
      assert.equal(await s1.dispose(2000), true);

      const s2 = new TokenStore({ filePath });
      s2.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'tundra',
        model: 'qwen4',
        models: ['qwen4'],
        residentModels: ['qwen4'],
        promptTokensTotal: 120,
        cachedTokensTotal: 25,
        outputTokensTotal: 60,
        promptIncludesCached: true,
        perModelTokens: [],
      }));
      assert.deepEqual(
        {
          p: s2.getLifetimeTotals().promptTokens,
          c: s2.getLifetimeTotals().cachedTokens,
          o: s2.getLifetimeTotals().outputTokens,
        },
        { p: 120, c: 25, o: 60 },
      );
      await s2.dispose(2000);
    }

    // 8. Same-port stale historical ownership: vllm serves qwen4 then switches to model-a
    //    (leaving both rows owned by gpu-1:8080), then reloads with Tundra qwen4 ->
    //    must NOT inherit model-a's baseline (tested both with and without persisted lastModel).
    for (const stripLastModel of [false, true]) {
      const filePath = path.join(tmpDir, `same-port-stale-owner-${stripLastModel}.json`);
      const s1 = new TokenStore({ filePath });
      s1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'vllm',
        model: 'qwen4',
        models: ['qwen4'],
        residentModels: ['qwen4'],
        promptTokensTotal: 40,
        cachedTokensTotal: 5,
        outputTokensTotal: 10,
        promptIncludesCached: true,
        perModelTokens: [],
        extra: { cachedMetricSource: 'prefix_cache_hits_total' },
      }));
      s1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'vllm',
        model: 'model-a',
        models: ['model-a'],
        residentModels: ['model-a'],
        promptTokensTotal: 100,
        cachedTokensTotal: 20,
        outputTokensTotal: 50,
        promptIncludesCached: true,
        perModelTokens: [],
        extra: { cachedMetricSource: 'prefix_cache_hits_total' },
      }));
      assert.equal(await s1.dispose(2000), true);

      if (stripLastModel) {
        // Simulate pre-PR persisted tokens.json lacking `lastModel`
        const raw = JSON.parse(fs.readFileSync(filePath, 'utf8'));
        for (const base of Object.values(raw.engineBaselines ?? {}) as Array<Record<string, unknown>>) {
          delete base.lastModel;
        }
        fs.writeFileSync(filePath, JSON.stringify(raw, null, 2));
      }

      const s2 = new TokenStore({ filePath });
      s2.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
        id: 'gpu-1:8080',
        nodeId: 'gpu-1',
        port: 8080,
        backend: 'tundra',
        model: 'qwen4',
        models: ['qwen4'],
        residentModels: ['qwen4'],
        promptTokensTotal: 120,
        cachedTokensTotal: 25,
        outputTokensTotal: 60,
        promptIncludesCached: true,
        perModelTokens: [],
      }));
      assert.deepEqual(
        {
          p: s2.getLifetimeTotals().promptTokens,
          c: s2.getLifetimeTotals().cachedTokens,
          o: s2.getLifetimeTotals().outputTokens,
        },
        { p: 220, c: 45, o: 110 },
      );
      await s2.dispose(2000);
    }

    // 9. Legacy fallback shared-row timestamp guard (P1):
    //    (a) Forward reproducer: 8080 qwen4 (t=1, 200/40/100) -> 8080 model-a (t=2, 100/20/50)
    //        -> 9090 qwen4 (t=3, 10/2/5). Lifetime 310/62/155. Reload legacy file without
    //        lastModel, observe NEW Tundra qwen4 on 8080 at 120/25/60 -> MUST be 430/87/215
    //        (shared qwen4 row timestamp from 9090 must NOT inherit model-a's baseline on 8080).
    //    (b) Reverse case: 8080 model-a (t=1, 200/40/100) -> 8080 qwen4 (t=2, 100/20/50)
    //        -> 9090 model-a (t=3, 10/2/5). Lifetime 310/62/155. Reload legacy file without
    //        lastModel, observe upgraded Tundra qwen4 on 8080 at 120/25/60 -> MUST migrate
    //        cleanly (+20/+5/+10 => 330/67/165) because exclusive qwen4 matches 8080 lastSeenTs
    //        and shared model-a touched later on 9090 must NOT veto it.
    //    (c) Reverse negative case: 8080 qwen4 (t=1) -> 8080 model-a (t=2) -> 9090 model-a (t=3).
    //        Reload legacy file without lastModel, observe Tundra qwen4 on 8080 at 120/25/60 ->
    //        MUST NOT inherit model-a (430/87/215).
    //    (d) Unambiguous single-port handoff: 8080 qwen4 (t=1, 100/20/50) + 9090 qwen4 (t=2, 10/2/5).
    //        Reload legacy file without lastModel, observe upgraded Tundra qwen4 on 8080 at 120/25/60 ->
    //        MUST migrate cleanly (+20/+5/+10 => 130/27/65).
    {
      const runWithFakeNow = async <T>(fn: (setNow: (t: number) => void) => Promise<T>): Promise<T> => {
        const origNow = Date.now;
        let fakeNow = 1_700_000_001_000;
        Date.now = () => fakeNow;
        try {
          return await fn((t) => { fakeNow = t; });
        } finally {
          Date.now = origNow;
        }
      };

      const stripLegacyLastModel = (filePath: string): void => {
        const raw = JSON.parse(fs.readFileSync(filePath, 'utf8'));
        for (const base of Object.values(raw.engineBaselines ?? {}) as Array<Record<string, unknown>>) {
          delete base.lastModel;
        }
        fs.writeFileSync(filePath, JSON.stringify(raw, null, 2));
      };

      await runWithFakeNow(async (setNow) => {
        // 9a. Forward reproducer
        const fForward = path.join(tmpDir, 'legacy-shared-forward.json');
        const s1 = new TokenStore({ filePath: fForward });
        setNow(1_700_000_001_000);
        s1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'vllm',
          model: 'qwen4', models: ['qwen4'], residentModels: ['qwen4'],
          promptTokensTotal: 200, cachedTokensTotal: 40, outputTokensTotal: 100,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        setNow(1_700_000_002_000);
        s1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'vllm',
          model: 'model-a', models: ['model-a'], residentModels: ['model-a'],
          promptTokensTotal: 100, cachedTokensTotal: 20, outputTokensTotal: 50,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        setNow(1_700_000_003_000);
        s1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:9090', nodeId: 'gpu-1', port: 9090, backend: 'vllm',
          model: 'qwen4', models: ['qwen4'], residentModels: ['qwen4'],
          promptTokensTotal: 10, cachedTokensTotal: 2, outputTokensTotal: 5,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        assert.deepEqual(
          { p: s1.getLifetimeTotals().promptTokens, c: s1.getLifetimeTotals().cachedTokens, o: s1.getLifetimeTotals().outputTokens },
          { p: 310, c: 62, o: 155 },
        );
        assert.equal(await s1.dispose(2000), true);
        stripLegacyLastModel(fForward);

        const s2 = new TokenStore({ filePath: fForward });
        setNow(1_700_000_004_000);
        s2.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'tundra',
          model: 'qwen4', models: ['qwen4'], residentModels: ['qwen4'],
          promptTokensTotal: 120, cachedTokensTotal: 25, outputTokensTotal: 60,
          promptIncludesCached: true, perModelTokens: [],
        }));
        assert.deepEqual(
          { p: s2.getLifetimeTotals().promptTokens, c: s2.getLifetimeTotals().cachedTokens, o: s2.getLifetimeTotals().outputTokens },
          { p: 430, c: 87, o: 215 },
        );
        await s2.dispose(2000);

        // 9b. Reverse case (shared nonmatching model-a touched later on 9090 must NOT veto valid 8080 qwen4 migration)
        const fReverse = path.join(tmpDir, 'legacy-shared-reverse.json');
        const r1 = new TokenStore({ filePath: fReverse });
        setNow(1_700_000_001_000);
        r1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'vllm',
          model: 'model-a', models: ['model-a'], residentModels: ['model-a'],
          promptTokensTotal: 200, cachedTokensTotal: 40, outputTokensTotal: 100,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        setNow(1_700_000_002_000);
        r1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'vllm',
          model: 'qwen4', models: ['qwen4'], residentModels: ['qwen4'],
          promptTokensTotal: 100, cachedTokensTotal: 20, outputTokensTotal: 50,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        setNow(1_700_000_003_000);
        r1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:9090', nodeId: 'gpu-1', port: 9090, backend: 'vllm',
          model: 'model-a', models: ['model-a'], residentModels: ['model-a'],
          promptTokensTotal: 10, cachedTokensTotal: 2, outputTokensTotal: 5,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        assert.equal(await r1.dispose(2000), true);
        stripLegacyLastModel(fReverse);

        const r2 = new TokenStore({ filePath: fReverse });
        setNow(1_700_000_004_000);
        r2.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'tundra',
          model: 'qwen4', models: ['qwen4'], residentModels: ['qwen4'],
          promptTokensTotal: 120, cachedTokensTotal: 25, outputTokensTotal: 60,
          promptIncludesCached: true, perModelTokens: [],
        }));
        assert.deepEqual(
          { p: r2.getLifetimeTotals().promptTokens, c: r2.getLifetimeTotals().cachedTokens, o: r2.getLifetimeTotals().outputTokens },
          { p: 330, c: 67, o: 165 },
        );
        await r2.dispose(2000);

        // 9c. Reverse negative case (8080 switched qwen4 -> model-a, then 9090 touched model-a -> must NOT inherit)
        const fRevNeg = path.join(tmpDir, 'legacy-shared-reverse-neg.json');
        const rn1 = new TokenStore({ filePath: fRevNeg });
        setNow(1_700_000_001_000);
        rn1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'vllm',
          model: 'qwen4', models: ['qwen4'], residentModels: ['qwen4'],
          promptTokensTotal: 200, cachedTokensTotal: 40, outputTokensTotal: 100,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        setNow(1_700_000_002_000);
        rn1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'vllm',
          model: 'model-a', models: ['model-a'], residentModels: ['model-a'],
          promptTokensTotal: 100, cachedTokensTotal: 20, outputTokensTotal: 50,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        setNow(1_700_000_003_000);
        rn1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:9090', nodeId: 'gpu-1', port: 9090, backend: 'vllm',
          model: 'model-a', models: ['model-a'], residentModels: ['model-a'],
          promptTokensTotal: 10, cachedTokensTotal: 2, outputTokensTotal: 5,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        assert.equal(await rn1.dispose(2000), true);
        stripLegacyLastModel(fRevNeg);

        const rn2 = new TokenStore({ filePath: fRevNeg });
        setNow(1_700_000_004_000);
        rn2.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'tundra',
          model: 'qwen4', models: ['qwen4'], residentModels: ['qwen4'],
          promptTokensTotal: 120, cachedTokensTotal: 25, outputTokensTotal: 60,
          promptIncludesCached: true, perModelTokens: [],
        }));
        assert.deepEqual(
          { p: rn2.getLifetimeTotals().promptTokens, c: rn2.getLifetimeTotals().cachedTokens, o: rn2.getLifetimeTotals().outputTokens },
          { p: 430, c: 87, o: 215 },
        );
        await rn2.dispose(2000);

        // 9d. Unambiguous single-model port handoff preserved even when row is shared across 8080 & 9090
        const fSingle = path.join(tmpDir, 'legacy-shared-single-model.json');
        const sp1 = new TokenStore({ filePath: fSingle });
        setNow(1_700_000_001_000);
        sp1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'vllm',
          model: 'qwen4', models: ['qwen4'], residentModels: ['qwen4'],
          promptTokensTotal: 100, cachedTokensTotal: 20, outputTokensTotal: 50,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        setNow(1_700_000_002_000);
        sp1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:9090', nodeId: 'gpu-1', port: 9090, backend: 'vllm',
          model: 'qwen4', models: ['qwen4'], residentModels: ['qwen4'],
          promptTokensTotal: 10, cachedTokensTotal: 2, outputTokensTotal: 5,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        assert.equal(await sp1.dispose(2000), true);
        stripLegacyLastModel(fSingle);

        const sp2 = new TokenStore({ filePath: fSingle });
        setNow(1_700_000_003_000);
        sp2.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'tundra',
          model: 'qwen4', models: ['qwen4'], residentModels: ['qwen4'],
          promptTokensTotal: 120, cachedTokensTotal: 25, outputTokensTotal: 60,
          promptIncludesCached: true, perModelTokens: [],
        }));
        assert.deepEqual(
          { p: sp2.getLifetimeTotals().promptTokens, c: sp2.getLifetimeTotals().cachedTokens, o: sp2.getLifetimeTotals().outputTokens },
          { p: 130, c: 27, o: 65 },
        );
        await sp2.dispose(2000);

        // 9e. Idle/no-delta poll variant of 9b (P1): 8080 model-a (200/40/100) ->
        //     8080 qwen4 (100/20/50) -> 8080 qwen4 (100/20/50 UNCHANGED, advancing lastSeenTs) ->
        //     9090 model-a (10/2/5). Reload pre-PR file without lastModel, observe continuing
        //     Tundra 8080 qwen4 (120/25/60) -> MUST migrate via current-epoch pendingAggregateCredits
        //     yielding 330/67/165 (NOT 430/87/215).
        const fIdle = path.join(tmpDir, 'legacy-shared-reverse-idle.json');
        const id1 = new TokenStore({ filePath: fIdle });
        setNow(1_700_000_001_000);
        id1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'vllm',
          model: 'model-a', models: ['model-a'], residentModels: ['model-a'],
          promptTokensTotal: 200, cachedTokensTotal: 40, outputTokensTotal: 100,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        setNow(1_700_000_002_000);
        id1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'vllm',
          model: 'qwen4', models: ['qwen4'], residentModels: ['qwen4'],
          promptTokensTotal: 100, cachedTokensTotal: 20, outputTokensTotal: 50,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        setNow(1_700_000_003_000);
        // Ordinary idle/no-delta poll advances lastSeenTs without touching row.lastUpdatedTs
        id1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'vllm',
          model: 'qwen4', models: ['qwen4'], residentModels: ['qwen4'],
          promptTokensTotal: 100, cachedTokensTotal: 20, outputTokensTotal: 50,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        setNow(1_700_000_004_000);
        id1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:9090', nodeId: 'gpu-1', port: 9090, backend: 'vllm',
          model: 'model-a', models: ['model-a'], residentModels: ['model-a'],
          promptTokensTotal: 10, cachedTokensTotal: 2, outputTokensTotal: 5,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        assert.equal(await id1.dispose(2000), true);
        stripLegacyLastModel(fIdle);

        const id2 = new TokenStore({ filePath: fIdle });
        setNow(1_700_000_005_000);
        id2.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'tundra',
          model: 'qwen4', models: ['qwen4'], residentModels: ['qwen4'],
          promptTokensTotal: 120, cachedTokensTotal: 25, outputTokensTotal: 60,
          promptIncludesCached: true, perModelTokens: [],
        }));
        assert.deepEqual(
          { p: id2.getLifetimeTotals().promptTokens, c: id2.getLifetimeTotals().cachedTokens, o: id2.getLifetimeTotals().outputTokens },
          { p: 330, c: 67, o: 165 },
        );
        await id2.dispose(2000);

        // 9f. Same-epoch unattributed poll preserves lastModel (Cursor 5118486337),
        //     while an epochReset unattributed poll clears stale lastModel.
        const fUnattrSame = path.join(tmpDir, 'unattributed-same-epoch.json');
        const u1 = new TokenStore({ filePath: fUnattrSame });
        setNow(1_700_000_001_000);
        u1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'vllm',
          model: 'qwen4', models: ['qwen4'], residentModels: ['qwen4'],
          promptTokensTotal: 100, cachedTokensTotal: 20, outputTokensTotal: 50,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        setNow(1_700_000_002_000);
        u1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'vllm',
          model: 'qwen4', models: ['qwen4', 'other'],
          currentlyActiveModels: ['qwen4', 'other'],
          residentModels: ['qwen4', 'other'],
          promptTokensTotal: 110, cachedTokensTotal: 21, outputTokensTotal: 52,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        assert.equal(await u1.dispose(2000), true);

        const u2 = new TokenStore({ filePath: fUnattrSame });
        setNow(1_700_000_003_000);
        u2.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'tundra',
          model: 'qwen4', models: ['qwen4'], residentModels: ['qwen4'],
          promptTokensTotal: 120, cachedTokensTotal: 25, outputTokensTotal: 60,
          promptIncludesCached: true, perModelTokens: [],
        }));
        assert.deepEqual(
          { p: u2.getLifetimeTotals().promptTokens, c: u2.getLifetimeTotals().cachedTokens, o: u2.getLifetimeTotals().outputTokens },
          { p: 120, c: 25, o: 60 },
        );
        await u2.dispose(2000);

        // Negative: epochReset during unattributed poll must NOT carry stale qwen4 lastModel
        const fUnattrReset = path.join(tmpDir, 'unattributed-epoch-reset.json');
        const ur1 = new TokenStore({ filePath: fUnattrReset });
        setNow(1_700_000_001_000);
        ur1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'vllm',
          model: 'qwen4', models: ['qwen4'], residentModels: ['qwen4'],
          promptTokensTotal: 100, cachedTokensTotal: 20, outputTokensTotal: 50,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        setNow(1_700_000_002_000);
        ur1.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'vllm',
          model: 'model-a', models: ['model-a', 'model-b'],
          currentlyActiveModels: ['model-a', 'model-b'],
          residentModels: ['model-a', 'model-b'],
          promptTokensTotal: 20, cachedTokensTotal: 4, outputTokensTotal: 10,
          promptIncludesCached: true, perModelTokens: [],
          extra: { cachedMetricSource: 'prefix_cache_hits_total' },
        }));
        assert.equal(await ur1.dispose(2000), true);

        const ur2 = new TokenStore({ filePath: fUnattrReset });
        setNow(1_700_000_003_000);
        ur2.observeEngine('gpu-1', 'Linux GPU 1', makeEngine({
          id: 'gpu-1:8080', nodeId: 'gpu-1', port: 8080, backend: 'tundra',
          model: 'qwen4', models: ['qwen4'], residentModels: ['qwen4'],
          promptTokensTotal: 30, cachedTokensTotal: 6, outputTokensTotal: 15,
          promptIncludesCached: true, perModelTokens: [],
        }));
        assert.deepEqual(
          { p: ur2.getLifetimeTotals().promptTokens, c: ur2.getLifetimeTotals().cachedTokens, o: ur2.getLifetimeTotals().outputTokens },
          { p: 150, c: 30, o: 75 },
        );
        await ur2.dispose(2000);
      });
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TokenStore normalizes retired backend IDs (e.g. legacy litellm) to unknown while preserving totals and keys (Issue #17)', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-legacy-litellm-'));
  try {
    const filePath = path.join(tmpDir, 'tokens.json');
    const legacyPayload = {
      schemaVersion: 2,
      updatedAt: 1_700_000_000_000,
      rows: [
        {
          key: 'spark-1::litellm::legacy-model',
          nodeId: 'spark-1',
          nodeName: 'Spark 1',
          backend: 'litellm',
          model: 'legacy-model',
          promptTokens: 1000,
          cachedTokens: 200,
          uncachedPromptTokens: 800,
          outputTokens: 400,
          firstSeenTs: 1_700_000_000_000,
          lastSeenTs: 1_700_000_000_000,
        },
      ],
      dailyBuckets: {
        '2026-06-01': {
          date: '2026-06-01',
          promptTokens: 1000,
          cachedTokens: 200,
          uncachedPromptTokens: 800,
          outputTokens: 400,
          models: [
            {
              model: 'legacy-model',
              backend: 'litellm',
              promptTokens: 1000,
              cachedTokens: 200,
              uncachedPromptTokens: 800,
              outputTokens: 400,
            },
          ],
        },
      },
    };
    fs.writeFileSync(filePath, JSON.stringify(legacyPayload, null, 2), 'utf8');

    const store = new TokenStore({ filePath });
    const rows = store.getRows();
    assert.equal(rows.length, 1);
    assert.equal(rows[0].key, 'spark-1::litellm::legacy-model');
    assert.equal(rows[0].backend, 'unknown');
    assert.equal(rows[0].promptTokens, 1000);
    assert.equal(rows[0].cachedTokens, 200);
    assert.equal(rows[0].uncachedPromptTokens, 800);
    assert.equal(rows[0].outputTokens, 400);

    const summary = store.getSummary();
    assert.equal(summary.dailyHistory?.length, 1);
    assert.equal(summary.dailyHistory?.[0]?.models?.[0]?.backend, 'unknown');
    assert.equal(summary.promptTokens, 1000);
    assert.equal(summary.outputTokens, 400);

    assert.equal(await store.dispose(2000), true);

    const reloaded = new TokenStore({ filePath });
    assert.equal(reloaded.getRows()[0].backend, 'unknown');
    assert.equal(reloaded.getSummary().dailyHistory?.[0]?.models?.[0]?.backend, 'unknown');
    assert.equal(await reloaded.dispose(2000), true);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
