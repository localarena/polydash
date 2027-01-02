import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  formatHostForUrl,
  isValidIpv6Host,
  normalizeHostForSsh,
  stripIpv6Brackets,
  validateSshHost,
} from '../server/collectors/ssh.ts';
import {
  applyKaiLlmGgufModelName,
  applyTundraGgufModelName,
  containerOwnsPort,
  EngineProbe,
  extractKaiLlmGgufModelName,
  extractTundraGgufModelName,
  isLoopbackBind,
  normalizeBindAddress,
  pruneBoundedMap,
  resolveListeningEndpoint,
  resolveUniquePortContainer,
} from '../server/collectors/engineProbe.ts';
import {
  DgxCollector,
  isStrataServerCmdline,
  isTundraServerCmdline,
  parseAmdGpuSection,
  parseListeningPorts,
} from '../server/collectors/dgxCollector.ts';
import {
  MacCollector,
  parsePerfLevels,
  type MacExecFn,
} from '../server/collectors/macCollector.ts';
import { TokenStore } from '../server/store/tokenStore.ts';
import { parsePrometheusText } from '../server/utils/prometheus.ts';
import {
  MAX_PLAUSIBLE_DECODE_TPS,
  MAX_PLAUSIBLE_PREFILL_TPS,
} from '../shared/types.ts';

test('IPv6 normalization accepts bare and bracketed literals without rewriting ::1 to IPv4 (P2-6)', () => {
  assert.equal(isValidIpv6Host('::1'), true);
  assert.equal(isValidIpv6Host('[::1]'), true);
  assert.equal(isValidIpv6Host('fd00::1'), true);
  assert.equal(isValidIpv6Host('[fd00::1]'), true);
  assert.equal(isValidIpv6Host('fe80::1%en0'), true);
  assert.equal(isValidIpv6Host('[::1'), false);

  assert.equal(stripIpv6Brackets('[::1]'), '::1');
  assert.equal(stripIpv6Brackets('::1'), '::1');

  assert.equal(normalizeHostForSsh('::1'), '::1');
  assert.equal(normalizeHostForSsh('[::1]'), '::1');
  assert.equal(normalizeHostForSsh('[fd00::1]'), 'fd00::1');
  assert.equal(validateSshHost('[fd00::1]'), 'fd00::1');

  assert.equal(formatHostForUrl('::1'), '[::1]');
  assert.equal(formatHostForUrl('[::1]'), '[::1]');
  assert.equal(formatHostForUrl('fd00::1'), '[fd00::1]');
  assert.equal(formatHostForUrl('[fd00::1]'), '[fd00::1]');
  assert.equal(formatHostForUrl('192.0.2.11'), '192.0.2.11');
  assert.equal(formatHostForUrl('spark-1'), 'spark-1');
});

test('resolveListeningEndpoint preserves IPv6 loopback family instead of rewriting to 127.0.0.1 (P2-6)', () => {
  assert.equal(isLoopbackBind('::1'), true);
  assert.equal(isLoopbackBind('[::1]'), true);
  assert.equal(isLoopbackBind('127.0.0.1'), true);

  const res = resolveListeningEndpoint(
    8080,
    [{ port: 8080, bind: '::1', process: 'mlx-serve', pid: 1234 }],
    '192.0.2.11',
  );
  assert.equal(res.bindAddress, '::1');
  assert.equal(res.endpoint, 'http://[::1]:8080');
  assert.ok(!res.endpoint!.includes('127.0.0.1'), 'IPv6 loopback must not be rewritten to IPv4 127.0.0.1');

  const v6Wildcard = resolveListeningEndpoint(
    8000,
    [{ port: 8000, bind: '::', process: 'vllm', pid: 4321 }],
    'fd00::11',
  );
  assert.equal(v6Wildcard.bindAddress, '::');
  assert.equal(v6Wildcard.endpoint, 'http://[fd00::11]:8000');
});

test('Sushi native prefilling + decoding fallback populates activeRequests and preserves empty residentModels (P2-9, P2-11)', () => {
  const probe = new EngineProbe();
  const prom = parsePrometheusText(`
# TYPE sushi:requests_prefilling gauge
sushi:requests_prefilling 2
# TYPE sushi:requests_decoding gauge
sushi:requests_decoding 3
# TYPE sushi:max_concurrent gauge
sushi:max_concurrent 8
`);

  const modelsJson = {
    data: [
      { id: 'Qwen3-32B-MLX-4bit', loaded: true, state: 'ready', bytes_resident: 18_000_000_000 },
    ],
  };

  const snap = (probe as unknown as {
    parseSushi: (...args: unknown[]) => import('../shared/types.ts').EngineSnapshot;
  }).parseSushi(
    'studio-1:sushi:8080',
    'studio-1',
    8080,
    'direct',
    { status: 'ok' },
    200,
    modelsJson,
    prom,
    null,
    null,
    false,
    null,
    Date.now(),
  );

  assert.equal(snap.backend, 'sushi');
  assert.equal(snap.slots.prefilling, 2);
  assert.equal(snap.slots.decoding, 3);
  assert.equal(snap.activeRequests, 5, 'activeRequests must fall back to prefilling (2) + decoding (3) = 5');
  assert.equal(snap.promptIncludesCached, true);

  // P2-11: Empty residentModels when installed models exist but none are loaded/running
  const idleProm = parsePrometheusText(`
# TYPE sushi:requests_prefilling gauge
sushi:requests_prefilling 0
# TYPE sushi:requests_decoding gauge
sushi:requests_decoding 0
`);
  const unloadedModels = {
    data: [
      { id: 'Installed-Model-A', loaded: false, state: 'unloaded' },
      { id: 'Installed-Model-B', loaded: false, state: 'unloaded' },
    ],
  };
  const idleSnap = (probe as unknown as {
    parseSushi: (...args: unknown[]) => import('../shared/types.ts').EngineSnapshot;
  }).parseSushi(
    'studio-1:sushi:8081',
    'studio-1',
    8081,
    'direct',
    { status: 'ok' },
    200,
    unloadedModels,
    idleProm,
    null,
    null,
    false,
    null,
    Date.now(),
  );

  assert.deepEqual(idleSnap.residentModels, [], 'empty residentModels must NOT fall back to installed catalog');
  assert.deepEqual(idleSnap.currentlyActiveModels, []);
});

test('Hyperflare parser marks promptIncludesCached: false for separate prefill/cached counters (P1-8)', () => {
  const probe = new EngineProbe();
  const prom = parsePrometheusText(`
# TYPE hyperflare_prefill_tokens_total counter
hyperflare_prefill_tokens_total 100
# TYPE hyperflare_cache_reused_tokens_total counter
hyperflare_cache_reused_tokens_total 101
# TYPE hyperflare_generated_tokens_total counter
hyperflare_generated_tokens_total 50
# TYPE hyperflare_active_requests gauge
hyperflare_active_requests 1
`);

  const snap = (probe as unknown as {
    parseHyperflare: (...args: unknown[]) => import('../shared/types.ts').EngineSnapshot;
  }).parseHyperflare(
    'spark-1:hyperflare:8000',
    'spark-1',
    8000,
    'direct',
    { status: 'ok' },
    { data: [{ id: 'Qwen3-30B-A3B-FP8' }] },
    null,
    prom,
    null,
    Date.now(),
  );

  assert.equal(snap.backend, 'hyperflare');
  assert.equal(snap.promptIncludesCached, false);
  assert.equal(snap.promptTokensTotal, 100);
  assert.equal(snap.cachedTokensTotal, 101);
  assert.equal(snap.outputTokensTotal, 50);
  assert.equal(snap.activeRequests, 1);
});

test('Apple Silicon parsePerfLevels parses S/P/E clusters cleanly (P2-10)', () => {
  const raw = [
    'hw.perflevel0.name: Super',
    'hw.perflevel0.physicalcpu: 6',
    'hw.perflevel1.name: Performance',
    'hw.perflevel1.physicalcpu: 12',
    'hw.perflevel2.name: Efficiency',
    'hw.perflevel2.physicalcpu: 4',
  ].join('\n');

  const clusters = parsePerfLevels(raw);
  assert.ok(clusters);
  assert.equal(clusters.s, 6);
  assert.equal(clusters.p, 12);
  assert.equal(clusters.e, 4);
});

test('Strata parser extracts live TPS, slots, KV/prefix cache, DFlash2/MTP, latency, and token totals from Prometheus + /v1/status', () => {
  const probe = new EngineProbe();
  const prom = parsePrometheusText(`
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="Inkling-2-Mini-SQ-10"} 1
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{model_name="Inkling-2-Mini-SQ-10"} 0
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{model_name="Inkling-2-Mini-SQ-10"} 0.25
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{model_name="Inkling-2-Mini-SQ-10"} 1000
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{model_name="Inkling-2-Mini-SQ-10"} 250
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total{model_name="Inkling-2-Mini-SQ-10"} 1000
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{model_name="Inkling-2-Mini-SQ-10"} 400
# TYPE vllm:spec_decode_num_draft_tokens_total counter
vllm:spec_decode_num_draft_tokens_total{model_name="Inkling-2-Mini-SQ-10"} 200
# TYPE vllm:spec_decode_num_accepted_tokens_total counter
vllm:spec_decode_num_accepted_tokens_total{model_name="Inkling-2-Mini-SQ-10"} 150
# TYPE strata:live_state gauge
strata:live_state{model_name="Inkling-2-Mini-SQ-10",state="generating"} 1
# TYPE strata:live_tok_s gauge
strata:live_tok_s{model_name="Inkling-2-Mini-SQ-10"} 62.4
# TYPE strata:live_prefill_tok_s_mean gauge
strata:live_prefill_tok_s_mean{model_name="Inkling-2-Mini-SQ-10"} 410.5
# TYPE strata:live_slots gauge
strata:live_slots{model_name="Inkling-2-Mini-SQ-10",state="idle"} 3
strata:live_slots{model_name="Inkling-2-Mini-SQ-10",state="reading"} 0
strata:live_slots{model_name="Inkling-2-Mini-SQ-10",state="generating"} 1
# TYPE strata:engine_max_context gauge
strata:engine_max_context{model_name="Inkling-2-Mini-SQ-10"} 32768
# TYPE strata:last_decode_tok_s gauge
strata:last_decode_tok_s{model_name="Inkling-2-Mini-SQ-10"} 58.2
# TYPE strata:gpu_mem_used_bytes gauge
strata:gpu_mem_used_bytes{model_name="Inkling-2-Mini-SQ-10",gpu="0"} 11811160064
`);

  const health = {
    status: 'ok',
    service: 'strata',
    model: 'Inkling-2-Mini-SQ-10',
    family: 'inkling-2-mini',
    max_context: 32768,
    images: false,
    api_key: false,
    loaded: true,
  };
  const modelsJson = {
    data: [
      { id: 'Inkling-2-Mini-SQ-10', owned_by: 'strata', max_model_len: 32768 },
      { id: 'inkling-alias', owned_by: 'strata', alias_of: 'Inkling-2-Mini-SQ-10' },
    ],
  };
  const statusJson = {
    service: 'strata',
    model: 'Inkling-2-Mini-SQ-10',
    loaded: true,
    engine: 'strata-inkling-0.1.83',
    uptime_s: 3600,
    concurrency: { serving: 4, requested: 4 },
    vision: { enabled: false, available: false },
    last_timings: { prompt_per_second: 420.3, predicted_per_second: 58.2 },
  };

  const snap = (probe as unknown as {
    parseStrata: (...args: unknown[]) => import('../shared/types.ts').EngineSnapshot;
  }).parseStrata(
    'mac-1:8080',
    'mac-1',
    8080,
    'direct',
    health,
    modelsJson,
    prom,
    null,
    statusJson,
    false,
    null,
    Date.now(),
  );

  assert.equal(snap.backend, 'strata');
  assert.equal(snap.version, '0.1.83');
  assert.equal(snap.status, 'online');
  assert.equal(snap.model, 'Inkling-2-Mini-SQ-10');
  assert.deepEqual(snap.models, ['Inkling-2-Mini-SQ-10']);
  assert.deepEqual(snap.residentModels, ['Inkling-2-Mini-SQ-10']);
  assert.deepEqual(snap.currentlyActiveModels, ['Inkling-2-Mini-SQ-10']);
  assert.equal(snap.contextLength, 32768);
  assert.equal(snap.decodeTps, 62.4);
  assert.equal(snap.prefillTps, 410.5);
  assert.equal(snap.kvCachePct, 25);
  assert.equal(snap.prefixCacheHitPct, 40);
  assert.equal(snap.promptTokensTotal, 1000);
  assert.equal(snap.cachedTokensTotal, 400);
  assert.equal(snap.outputTokensTotal, 250);
  assert.equal(snap.promptIncludesCached, true);
  assert.equal(snap.mtpDraftedTotal, 200);
  assert.equal(snap.mtpAcceptedTotal, 150);
  assert.equal(snap.mtpAcceptPct, 75);
  assert.equal(snap.drafter, true);
  assert.equal(snap.slots.total, 4);
  assert.equal(snap.slots.running, 1);
  assert.equal(snap.slots.decoding, 1);
  assert.equal(snap.slots.idle, 3);
  assert.equal(snap.activeRequests, 1);
  assert.equal(snap.deviceMemBytes, 11811160064);
  assert.equal(snap.uptimeSec, 3600);
  assert.equal(snap.extra?.lastDecodeTps, 58.2);
  assert.equal(snap.extra?.lastPrefillTps, 420.3);

  // Unloaded + auth-gated /health-only fallback preserves empty residentModels
  const unloadedSnap = (probe as unknown as {
    parseStrata: (...args: unknown[]) => import('../shared/types.ts').EngineSnapshot;
  }).parseStrata(
    'mac-1:8081',
    'mac-1',
    8081,
    'ssh-tunnel',
    { ...health, loaded: false, api_key: true },
    null,
    null,
    null,
    null,
    true,
    null,
    Date.now(),
  );

  assert.equal(unloadedSnap.backend, 'strata');
  assert.equal(unloadedSnap.model, 'Inkling-2-Mini-SQ-10');
  assert.deepEqual(unloadedSnap.residentModels, []);
  assert.deepEqual(unloadedSnap.currentlyActiveModels, []);
  assert.equal(unloadedSnap.extra?.authRequired, true);

  // Solo-path reconciliation + drafting: "off" must never set drafter=true
  const soloProm = parsePrometheusText(`
vllm:num_requests_running{model_name="inkling-2-mini-sq-10"} 1
strata:live_state{model_name="inkling-2-mini-sq-10",state="generating"} 1
strata:live_slots{model_name="inkling-2-mini-sq-10",state="idle"} 1
strata:live_slots{model_name="inkling-2-mini-sq-10",state="reading"} 0
strata:live_slots{model_name="inkling-2-mini-sq-10",state="generating"} 0
strata:live_tok_s{model_name="inkling-2-mini-sq-10"} 24.7
`);
  const soloSnap = (probe as unknown as {
    parseStrata: (...args: unknown[]) => import('../shared/types.ts').EngineSnapshot;
  }).parseStrata(
    'mac-1:8082',
    'mac-1',
    8082,
    'ssh-tunnel',
    health,
    modelsJson,
    soloProm,
    { engine: { drafting: 'off', kv_dtype: 'fp16' }, live: { state: 'generating', running: 1, parallel: 1 } },
    { ...statusJson, concurrency: { serving: 1, requested: 1 } },
    false,
    null,
    Date.now(),
  );
  assert.equal(soloSnap.slots.total, 1);
  assert.equal(soloSnap.slots.running, 1);
  assert.equal(soloSnap.slots.decoding, 1);
  assert.equal(soloSnap.slots.idle, 0);
  assert.equal(soloSnap.drafter, false);
  assert.equal(soloSnap.extra?.kvCacheDtype, 'fp16');
});

test('oMLX parser emits promptIncludesCached: true matching inclusive total_prompt_tokens & cache_efficiency (P3)', () => {
  const probe = new EngineProbe();
  const snap = (probe as unknown as {
    parseOmlx: (...args: unknown[]) => import('../shared/types.ts').EngineSnapshot;
  }).parseOmlx(
    'studio-1:omlx:8888',
    'studio-1',
    8888,
    'direct',
    { status: 'ok', default_model: 'Qwen3-32B-MLX-4bit' },
    {
      version: '0.4.2',
      uptime_seconds: 1200,
      active_requests: 1,
      waiting_requests: 0,
      total_prompt_tokens: 1000,
      total_cached_tokens: 400,
      total_completion_tokens: 250,
      avg_generation_tps: 48.5,
      avg_prefill_tps: 320.0,
      cache_efficiency: 40.0,
      loaded_models: ['Qwen3-32B-MLX-4bit'],
      default_model: 'Qwen3-32B-MLX-4bit',
    },
    {
      models: [
        {
          id: 'Qwen3-32B-MLX-4bit',
          loaded: true,
          last_access: 1700000000,
          actual_size: 18_000_000_000,
          model_context_length: 32768,
        },
      ],
    },
    { data: [{ id: 'Qwen3-32B-MLX-4bit', max_model_len: 32768 }] },
    null,
    Date.now(),
  );

  assert.equal(snap.backend, 'omlx');
  assert.equal(snap.promptIncludesCached, true, 'oMLX total_prompt_tokens includes cached tokens');
  assert.equal(snap.promptTokensTotal, 1000);
  assert.equal(snap.cachedTokensTotal, 400);
  assert.equal(snap.outputTokensTotal, 250);
  assert.equal(snap.prefixCacheHitPct, 40);
  assert.deepEqual(snap.residentModels, ['Qwen3-32B-MLX-4bit']);
});

test('Strata unloaded/idle suppresses stale TPS & active models, handles JSON-only metrics, auth-gating, and generating->idle transitions (P2)', () => {
  const probe = new EngineProbe();
  type ParseStrataFn = (...args: unknown[]) => import('../shared/types.ts').EngineSnapshot;
  const parseStrata = (probe as unknown as { parseStrata: ParseStrataFn }).parseStrata.bind(probe);

  // 1. Unloaded Strata server with stale 40 TPS gauge must report 0/null TPS, residentModels: [], currentlyActiveModels: []
  const staleProm = parsePrometheusText(`
vllm:num_requests_running{model_name="Inkling-2-Mini-SQ-10"} 0
strata:live_state{model_name="Inkling-2-Mini-SQ-10",state="idle"} 1
strata:live_tok_s{model_name="Inkling-2-Mini-SQ-10"} 40.0
strata:live_prefill_tok_s_mean{model_name="Inkling-2-Mini-SQ-10"} 350.0
strata:last_decode_tok_s{model_name="Inkling-2-Mini-SQ-10"} 40.0
`);
  const unloaded = parseStrata(
    'mac-1:8080',
    'mac-1',
    8080,
    'direct',
    { status: 'ok', service: 'strata', model: 'Inkling-2-Mini-SQ-10', loaded: false, api_key: false },
    { data: [{ id: 'Inkling-2-Mini-SQ-10', owned_by: 'strata' }] },
    staleProm,
    { live: { state: 'idle', running: 0, decode_tokens_per_second: 40.0 } },
    { service: 'strata', model: 'Inkling-2-Mini-SQ-10', loaded: false },
    false,
    null,
    Date.now(),
  );
  assert.deepEqual(unloaded.residentModels, []);
  assert.deepEqual(unloaded.currentlyActiveModels, []);
  assert.ok(unloaded.decodeTps === 0 || unloaded.decodeTps === null, `unloaded decodeTps must be 0 or null, got ${unloaded.decodeTps}`);
  assert.ok(unloaded.prefillTps === 0 || unloaded.prefillTps === null, `unloaded prefillTps must be 0 or null, got ${unloaded.prefillTps}`);

  // 2. JSON-only /metrics payload (prom === null) parses live TPS, tokens, KV cache, and slots cleanly
  const jsonOnly = parseStrata(
    'mac-1:8081',
    'mac-1',
    8081,
    'direct',
    { status: 'ok', service: 'strata', model: 'Inkling-2-Mini-SQ-10', loaded: true, max_context: 32768 },
    { data: [{ id: 'Inkling-2-Mini-SQ-10', owned_by: 'strata' }] },
    null,
    {
      engine: { max_context: 32768, drafting: 'dflash2', kv_dtype: 'q8_0' },
      live: {
        state: 'generating',
        running: 1,
        waiting: 0,
        parallel: 4,
        tok_s: 52.3,
        prefill_tok_s_mean: 380.0,
        prompt_tokens: 7168,
        generated: 1024,
      },
      totals: {
        prompt_tokens: 2000,
        reused: 600,
        output_tokens: 450,
        drafts_offered: 100,
        drafts_accepted: 80,
      },
    },
    null,
    false,
    null,
    Date.now(),
  );
  assert.equal(jsonOnly.backend, 'strata');
  assert.equal(jsonOnly.activeRequests, 1);
  assert.equal(jsonOnly.decodeTps, 52.3);
  assert.equal(jsonOnly.prefillTps, 380);
  assert.equal(jsonOnly.promptTokensTotal, 2000);
  assert.equal(jsonOnly.cachedTokensTotal, 600);
  assert.equal(jsonOnly.outputTokensTotal, 450);
  assert.equal(jsonOnly.prefixCacheHitPct, 30);
  assert.equal(jsonOnly.kvCachePct, 25);
  assert.equal(jsonOnly.mtpAcceptPct, 80);
  assert.equal(jsonOnly.drafter, true);
  assert.deepEqual(jsonOnly.currentlyActiveModels, ['Inkling-2-Mini-SQ-10']);

  // 3. Auth-gated /health-only fallback (401 on /v1/models & /metrics) reports honest nulls and authRequired
  const authGated = parseStrata(
    'mac-1:8082',
    'mac-1',
    8082,
    'direct',
    { status: 'ok', service: 'strata', model: 'Inkling-2-Mini-SQ-10', loaded: true, api_key: true, max_context: 32768 },
    null,
    null,
    null,
    null,
    true,
    null,
    Date.now(),
  );
  assert.equal(authGated.extra?.authRequired, true);
  assert.equal(authGated.decodeTps, null);
  assert.deepEqual(authGated.residentModels, ['Inkling-2-Mini-SQ-10']);
  assert.deepEqual(authGated.currentlyActiveModels, []);

  // 4. Generating -> Idle transition on same engineId clears live TPS and currentlyActiveModels
  const t0 = Date.now();
  const genSnap = parseStrata(
    'mac-1:8083',
    'mac-1',
    8083,
    'direct',
    { status: 'ok', service: 'strata', model: 'Inkling-2-Mini-SQ-10', loaded: true },
    { data: [{ id: 'Inkling-2-Mini-SQ-10', owned_by: 'strata' }] },
    parsePrometheusText(`
vllm:num_requests_running{model_name="Inkling-2-Mini-SQ-10"} 1
vllm:prompt_tokens_total{model_name="Inkling-2-Mini-SQ-10"} 1000
vllm:generation_tokens_total{model_name="Inkling-2-Mini-SQ-10"} 200
strata:live_state{model_name="Inkling-2-Mini-SQ-10",state="generating"} 1
strata:live_tok_s{model_name="Inkling-2-Mini-SQ-10"} 55.5
`),
    null,
    { service: 'strata', model: 'Inkling-2-Mini-SQ-10', loaded: true, last_timings: { predicted_per_second: 55.5 } },
    false,
    null,
    t0,
  );
  assert.equal(genSnap.decodeTps, 55.5);
  assert.deepEqual(genSnap.currentlyActiveModels, ['Inkling-2-Mini-SQ-10']);

  const idleSnap = parseStrata(
    'mac-1:8083',
    'mac-1',
    8083,
    'direct',
    { status: 'ok', service: 'strata', model: 'Inkling-2-Mini-SQ-10', loaded: true },
    { data: [{ id: 'Inkling-2-Mini-SQ-10', owned_by: 'strata' }] },
    parsePrometheusText(`
vllm:num_requests_running{model_name="Inkling-2-Mini-SQ-10"} 0
vllm:prompt_tokens_total{model_name="Inkling-2-Mini-SQ-10"} 1000
vllm:generation_tokens_total{model_name="Inkling-2-Mini-SQ-10"} 200
strata:live_state{model_name="Inkling-2-Mini-SQ-10",state="idle"} 1
strata:live_tok_s{model_name="Inkling-2-Mini-SQ-10"} 55.5
strata:last_decode_tok_s{model_name="Inkling-2-Mini-SQ-10"} 55.5
`),
    null,
    { service: 'strata', model: 'Inkling-2-Mini-SQ-10', loaded: true, last_timings: { predicted_per_second: 55.5 } },
    false,
    null,
    t0 + 2500,
  );
  assert.ok(idleSnap.decodeTps === 0 || idleSnap.decodeTps === null, `idle decodeTps must be 0 or null, got ${idleSnap.decodeTps}`);
  assert.deepEqual(idleSnap.currentlyActiveModels, []);
  assert.deepEqual(idleSnap.residentModels, ['Inkling-2-Mini-SQ-10']);
  assert.equal(idleSnap.extra?.lastDecodeTps, 55.5);
});

// Exercise discovery and dispatch through the real HTTP parser. kaiLLM runs
// vLLM, so testing a private parser alone would miss a detection regression.
function kaiProbe(t: import('node:test').TestContext) {
  const probe = new EngineProbe();
  const node = {
    id: 'gpu-1', name: 'GPU', platform: 'linux-gpu', host: '127.0.0.1',
    connection: 'local', enabled: true, order: 0,
  } as const;
  const responses = new Map<string, () => Response>();
  const paths: string[] = [];
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const path = new URL(url).pathname;
    paths.push(path);
    return responses.get(path)?.() ?? new Response('', { status: 404 });
  });
  responses.set('/health', () => new Response(''));
  const models = (id: string, owned_by = 'vllm') => {
    responses.set('/v1/models', () => Response.json({
      data: [{ id, owned_by, max_model_len: 8192, root: '/models/private.gguf' }],
    }));
  };
  const poll = async (
    process = 'python',
    port = 8000,
    containers: import('../shared/types.ts').ContainerInfo[] = [],
    pid: number | null = 24,
  ) => {
    const engines = await probe.probeNodeEngines(node, node.host, [
      { port, process, bind: '127.0.0.1', pid },
    ], containers);
    assert.equal(engines.length, 1);
    return engines[0];
  };
  return { responses, paths, models, poll };
}

test('kaiLLM measures vLLM counter deltas, cache reuse, speculation and latency across active and idle polls', async (t) => {
  const { models, responses, paths, poll } = kaiProbe(t);
  let now = Date.now();
  t.mock.method(Date, 'now', () => now);
  models('kaillm');
  let active = 1;
  let step = 0;
  responses.set('/metrics', () => new Response(`
vllm:num_requests_running{model_name="kaillm",engine="0"} ${active}
vllm:num_requests_waiting{model_name="kaillm",engine="0"} ${2 * active}
vllm:kv_cache_usage_perc{model_name="kaillm"} 0.375
vllm:cache_config_info{cache_dtype="fp8"} 1
vllm:prompt_tokens_total{model_name="kaillm"} ${100 + step * 40}
vllm:prompt_tokens_cached_total{model_name="kaillm"} ${30 + step * 10}
vllm:prefix_cache_hits_total{model_name="kaillm"} 60
vllm:prefix_cache_queries_total{model_name="kaillm"} 80
vllm:generation_tokens_total{model_name="kaillm"} ${25 + step * 24}
vllm:spec_decode_num_draft_tokens_total{model_name="kaillm"} ${10 + step * 8}
vllm:spec_decode_num_accepted_tokens_total{model_name="kaillm"} ${5 + step * 6}
vllm:time_to_first_token_seconds_bucket{le="1"} 20
vllm:time_to_first_token_seconds_bucket{le="+Inf"} 20
vllm:inter_token_latency_seconds_bucket{le="0.08"} 20
vllm:inter_token_latency_seconds_bucket{le="+Inf"} 20
`));
  const first = await poll();
  assert.deepEqual(paths.sort(), ['/health', '/metrics', '/v1/models']);
  assert.equal(first.backend, 'kaillm');
  assert.equal(first.contextLength, 8192);
  assert.equal(first.model, 'kaillm');
  assert.ok(!JSON.stringify(first).includes('private.gguf'));
  assert.equal(first.directHttpReachable, false);
  assert.equal(first.decodeTps, null);
  assert.equal(first.mtpAcceptPct, 50);
  now += 2000;
  step++;
  const live = await poll();
  assert.equal(live.slots.running, 1);
  assert.equal(live.slots.waiting, 2);
  assert.equal(live.slots.decoding, null);
  assert.equal(live.activeRequests, 1);
  assert.deepEqual(live.currentlyActiveModels, ['kaillm']);
  assert.equal(live.kvCachePct, 37.5);
  assert.equal(live.extra?.kvCacheDtype, 'fp8');
  assert.equal(live.prefixCacheHitPct, 75);
  assert.equal(live.promptIncludesCached, true);
  assert.equal(live.promptTokensTotal, 140);
  assert.equal(live.cachedTokensTotal, 40);
  assert.equal(live.outputTokensTotal, 49);
  assert.equal(live.decodeTps, 12);
  assert.equal(live.prefillTps, 15);
  assert.equal(live.cachedPrefillTps, 5);
  assert.equal(live.drafter, true);
  assert.equal(live.mtpAcceptPct, 75);
  assert.equal(live.ttftMedianSec, 0.5);
  assert.equal(live.ttftP95Sec, 0.95);
  assert.equal(live.tpotMedianSec, 0.04);
  active = 0;
  now += 2000;
  const idle = await poll();
  assert.deepEqual(idle.residentModels, ['kaillm']);
  assert.deepEqual(idle.currentlyActiveModels, []);
  assert.equal(idle.decodeTps, 0);
});

test('kaiLLM detection supports partial responses and preserves other servers sharing the vLLM protocol', async (t) => {
  const { models, responses, poll } = kaiProbe(t);
  models('kaillm/model-a');
  const catalog = await poll();
  assert.equal(catalog.backend, 'kaillm');
  assert.equal(catalog.model, 'kaillm/model-a');
  assert.equal(catalog.decodeTps, null);
  assert.equal(catalog.activeRequests, null);
  responses.set('/v1/models', () => new Response('', { status: 401 }));
  responses.set('/metrics', () => new Response('vllm:num_requests_running{model_name="kaillm"} 0'));
  const gated = await poll();
  assert.equal(gated.backend, 'kaillm');
  assert.equal(gated.extra?.authRequired, true);
  assert.equal(gated.model, 'kaillm');
  assert.equal(gated.cachedTokensTotal, null);
  responses.set('/health', () => new Response('', { status: 503 }));
  assert.equal((await poll()).status, 'degraded');
  responses.set('/health', () => new Response(''));
  responses.set('/v1/models', () => Response.json({ data: [] }));
  assert.deepEqual((await poll()).residentModels, []);
  models('kaillm', 'other');
  responses.delete('/metrics');
  assert.equal((await poll()).backend, 'openai-compat');
  models('model-a');
  responses.set('/metrics', () => new Response('vllm:num_requests_running{model_name="model-a"} 0'));
  const container = {
    id: 'c1', name: 'kaillm-1', image: 'kaillm:latest', command: 'kaillm serve model.gguf --port 8000',
    state: 'running', status: 'Up', ports: '0.0.0.0:8001->8000/tcp',
  };
  assert.equal((await poll('python', 8000, [container])).backend, 'vllm');
  assert.equal((await poll('python', 8001, [container])).backend, 'kaillm');
  models('kaillm');
  responses.set('/health', () => Response.json({ service: 'strata', loaded: true }));
  assert.equal((await poll()).backend, 'strata');
});

test('kaiLLM process hint discovers a custom port without fabricating a reachable endpoint', async (t) => {
  const { responses, poll } = kaiProbe(t);
  responses.clear();
  const offline = await poll('kaillm', 9751);
  assert.equal(offline.backend, 'kaillm');
  assert.equal(offline.status, 'degraded');
  assert.equal(offline.httpReachable, false);
  assert.equal(offline.endpoint, null);
});

test('P2-1: vLLM/kaiLLM cached counter source stays sticky on prompt_tokens_cached_total dropout without falling back to prefix_cache_hits_total', async (t) => {
  const { models, responses, poll } = kaiProbe(t);
  let now = Date.now();
  t.mock.method(Date, 'now', () => now);
  models('meta-llama/Llama-3-8B', 'vllm');

  const store = new TokenStore({ readOnly: true });

  // Poll 1: Both prompt_tokens_cached_total (30) and prefix_cache_hits_total (60) present
  responses.set('/metrics', () => new Response(`
vllm:prompt_tokens_total{model_name="meta-llama/Llama-3-8B"} 100
vllm:prompt_tokens_cached_total{model_name="meta-llama/Llama-3-8B"} 30
vllm:prefix_cache_hits_total{model_name="meta-llama/Llama-3-8B"} 60
vllm:prefix_cache_queries_total{model_name="meta-llama/Llama-3-8B"} 80
vllm:generation_tokens_total{model_name="meta-llama/Llama-3-8B"} 25
`));
  const p1 = await poll('vllm', 8000);
  assert.equal(p1.backend, 'vllm');
  assert.equal(p1.cachedTokensTotal, 30);
  assert.equal(p1.extra?.cachedMetricSource, 'prompt_tokens_cached_total');
  store.observeEngine('gpu-1', 'GPU', p1);

  // Poll 2: prompt_tokens_cached_total drops out while prefix_cache_hits_total remains 60
  now += 2500;
  responses.set('/metrics', () => new Response(`
vllm:prompt_tokens_total{model_name="meta-llama/Llama-3-8B"} 100
vllm:prefix_cache_hits_total{model_name="meta-llama/Llama-3-8B"} 60
vllm:prefix_cache_queries_total{model_name="meta-llama/Llama-3-8B"} 80
vllm:generation_tokens_total{model_name="meta-llama/Llama-3-8B"} 25
`));
  const p2 = await poll('vllm', 8000);
  assert.equal(p2.backend, 'vllm');
  assert.equal(p2.cachedTokensTotal, null, 'must NOT fall back to prefix_cache_hits_total after prompt_tokens_cached_total was observed');
  assert.equal(p2.extra?.cachedMetricSource, undefined, 'cachedMetricSource must be unset during dropout');
  store.observeEngine('gpu-1', 'GPU', p2);

  // Poll 3: prompt_tokens_cached_total returns at 30
  now += 2500;
  responses.set('/metrics', () => new Response(`
vllm:prompt_tokens_total{model_name="meta-llama/Llama-3-8B"} 100
vllm:prompt_tokens_cached_total{model_name="meta-llama/Llama-3-8B"} 30
vllm:prefix_cache_hits_total{model_name="meta-llama/Llama-3-8B"} 60
vllm:prefix_cache_queries_total{model_name="meta-llama/Llama-3-8B"} 80
vllm:generation_tokens_total{model_name="meta-llama/Llama-3-8B"} 25
`));
  const p3 = await poll('vllm', 8000);
  assert.equal(p3.cachedTokensTotal, 30);
  assert.equal(p3.extra?.cachedMetricSource, 'prompt_tokens_cached_total');
  store.observeEngine('gpu-1', 'GPU', p3);

  const summary = store.getSummary();
  assert.equal(summary.promptTokens, 100);
  assert.equal(summary.cachedTokens, 30, 'lifetime cached tokens must stay strictly 30 (not 90)');
  assert.equal(summary.uncachedPromptTokens, 70);
  assert.equal(summary.outputTokens, 25);

  // Legacy vLLM on a separate port that has NEVER emitted prompt_tokens_cached_total
  // uses prefix_cache_hits_total and tags extra.cachedMetricSource cleanly.
  responses.set('/metrics', () => new Response(`
vllm:prompt_tokens_total{model_name="meta-llama/Llama-3-8B"} 100
vllm:prefix_cache_hits_total{model_name="meta-llama/Llama-3-8B"} 60
vllm:generation_tokens_total{model_name="meta-llama/Llama-3-8B"} 25
`));
  const legacy1 = await poll('vllm', 8001);
  assert.equal(legacy1.cachedTokensTotal, 60);
  assert.equal(legacy1.extra?.cachedMetricSource, 'prefix_cache_hits_total');

  // If prompt_tokens_cached_total later appears on that endpoint, it upgrades source cleanly
  // without a cross-source cachedPrefillTps spike, and becomes sticky against later dropouts.
  now += 2500;
  responses.set('/metrics', () => new Response(`
vllm:prompt_tokens_total{model_name="meta-llama/Llama-3-8B"} 120
vllm:prompt_tokens_cached_total{model_name="meta-llama/Llama-3-8B"} 90
vllm:prefix_cache_hits_total{model_name="meta-llama/Llama-3-8B"} 60
vllm:generation_tokens_total{model_name="meta-llama/Llama-3-8B"} 35
`));
  const upgraded = await poll('vllm', 8001);
  assert.equal(upgraded.cachedTokensTotal, 90);
  assert.equal(upgraded.extra?.cachedMetricSource, 'prompt_tokens_cached_total');
  assert.equal(upgraded.cachedPrefillTps, null, 'must not compute cachedPrefillTps across different metric sources');

  now += 2500;
  responses.set('/metrics', () => new Response(`
vllm:prompt_tokens_total{model_name="meta-llama/Llama-3-8B"} 120
vllm:prefix_cache_hits_total{model_name="meta-llama/Llama-3-8B"} 60
vllm:generation_tokens_total{model_name="meta-llama/Llama-3-8B"} 35
`));
  const upgradedDropout = await poll('vllm', 8001);
  assert.equal(upgradedDropout.cachedTokensTotal, null);
  assert.equal(upgradedDropout.extra?.cachedMetricSource, undefined);

  // kaiLLM preserves extra.cachedMetricSource alongside backendSummary
  models('kaillm/model-b', 'vllm');
  responses.set('/metrics', () => new Response(`
vllm:prompt_tokens_total{model_name="kaillm/model-b"} 100
vllm:prompt_tokens_cached_total{model_name="kaillm/model-b"} 30
vllm:prefix_cache_hits_total{model_name="kaillm/model-b"} 60
vllm:generation_tokens_total{model_name="kaillm/model-b"} 25
`));
  const kaiSnap = await poll('python', 8080);
  assert.equal(kaiSnap.backend, 'kaillm');
  assert.equal(kaiSnap.cachedTokensTotal, 30);
  assert.equal(kaiSnap.extra?.cachedMetricSource, 'prompt_tokens_cached_total');
  assert.equal(kaiSnap.extra?.backendSummary, 'kaiLLM · vLLM');

  // kaiLLM dropout returns null cachedTokensTotal and unsets cachedMetricSource
  now += 2500;
  responses.set('/metrics', () => new Response(`
vllm:prompt_tokens_total{model_name="kaillm/model-b"} 100
vllm:prefix_cache_hits_total{model_name="kaillm/model-b"} 60
vllm:generation_tokens_total{model_name="kaillm/model-b"} 25
`));
  const kaiDropout = await poll('python', 8080);
  assert.equal(kaiDropout.backend, 'kaillm');
  assert.equal(kaiDropout.cachedTokensTotal, null);
  assert.equal(kaiDropout.extra?.cachedMetricSource, undefined);
  assert.equal(kaiDropout.extra?.backendSummary, 'kaiLLM · vLLM');
});

test('P2-2: containerOwnsPort and matchContainerName enforce strict TCP port/flag ownership and reject outbound URLs & ambiguous claims', async (t) => {
  const mkContainer = (
    overrides: Partial<import('../shared/types.ts').ContainerInfo>,
  ): import('../shared/types.ts').ContainerInfo => ({
    id: 'c1',
    name: 'kaillm-1',
    image: 'kaillm:latest',
    state: 'running',
    status: 'Up',
    command: '',
    ports: '',
    ...overrides,
  });

  // Outbound URLs / free-form :8000 suffixes MUST NOT claim port 8000
  assert.equal(
    containerOwnsPort(
      mkContainer({ command: 'kaillm serve model.gguf --port 8001 --upstream http://192.0.2.10:8000' }),
      8000,
    ),
    false,
  );
  assert.equal(
    containerOwnsPort(
      mkContainer({ command: 'kaillm serve model.gguf --port 8001 --upstream http://192.0.2.10:8000' }),
      8001,
    ),
    true,
  );
  assert.equal(
    containerOwnsPort(
      mkContainer({ command: 'OPENAI_BASE_URL=http://host:8000 kaillm serve model.gguf --port=8001' }),
      8000,
    ),
    false,
  );
  assert.equal(
    containerOwnsPort(
      mkContainer({ command: 'kaillm serve model.gguf --base-url http://foo:8000' }),
      8000,
    ),
    false,
  );
  assert.equal(
    containerOwnsPort(
      mkContainer({ command: 'kaillm serve model.gguf --listen http://foo:8000' }),
      8000,
    ),
    false,
  );

  // Explicit published TCP mappings MUST match host port only (never UDP or container-side port)
  assert.equal(containerOwnsPort(mkContainer({ ports: '0.0.0.0:8000->8000/tcp' }), 8000), true);
  assert.equal(containerOwnsPort(mkContainer({ ports: '127.0.0.1:8000->8000/tcp' }), 8000), true);
  assert.equal(containerOwnsPort(mkContainer({ ports: '[::]:8000->8000/tcp' }), 8000), true);
  assert.equal(containerOwnsPort(mkContainer({ ports: ':::8000->8000/tcp' }), 8000), true);
  assert.equal(containerOwnsPort(mkContainer({ ports: '0.0.0.0:8000->8000/udp' }), 8000), false);
  assert.equal(
    containerOwnsPort(
      mkContainer({ ports: '0.0.0.0:8001->8000/tcp', command: 'kaillm serve model.gguf --port 8000' }),
      8000,
    ),
    false,
  );

  // Explicit listen/bind flags in container command MUST match exact port
  assert.equal(containerOwnsPort(mkContainer({ command: 'kaillm serve model.gguf --port 8000' }), 8000), true);
  assert.equal(containerOwnsPort(mkContainer({ command: '"kaillm serve model.gguf --port=8000"' }), 8000), true);
  assert.equal(containerOwnsPort(mkContainer({ command: 'kaillm serve model.gguf -p 8000' }), 8000), true);
  assert.equal(containerOwnsPort(mkContainer({ command: 'kaillm serve --listen 0.0.0.0:8000' }), 8000), true);
  assert.equal(containerOwnsPort(mkContainer({ command: 'kaillm serve --listen=[::]:8000' }), 8000), true);
  assert.equal(containerOwnsPort(mkContainer({ command: 'kaillm serve --bind 127.0.0.1:8000' }), 8000), true);
  assert.equal(containerOwnsPort(mkContainer({ command: 'kaillm serve --host-port 8000' }), 8000), true);

  // End-to-end probeNodeEngines checks
  const { models, responses, poll } = kaiProbe(t);
  models('custom-model', 'vllm');
  responses.set('/metrics', () => new Response('vllm:num_requests_running{model_name="custom-model"} 0'));

  // 1. kaiLLM on --port 8001 with outbound URL :8000 does NOT claim plain vLLM on :8000
  const outboundKai = mkContainer({
    command: 'kaillm serve model.gguf --port 8001 --upstream http://192.0.2.10:8000',
    ports: '',
  });
  const port8000 = await poll('python', 8000, [outboundKai]);
  assert.equal(port8000.backend, 'vllm');
  assert.equal(port8000.containerName, null);

  // 2. Same container DOES claim :8001 via --port 8001
  const port8001 = await poll('python', 8001, [outboundKai]);
  assert.equal(port8001.backend, 'kaillm');
  assert.equal(port8001.containerName, 'kaillm-1');

  // 3. Published TCP mapping DOES claim :8000
  const publishedKai = mkContainer({
    command: 'kaillm serve model.gguf',
    ports: '[::]:8000->8000/tcp',
  });
  const claimedPublished = await poll('python', 8000, [publishedKai]);
  assert.equal(claimedPublished.backend, 'kaillm');
  assert.equal(claimedPublished.containerName, 'kaillm-1');

  // 4. Ambiguous multi-container port claims MUST be rejected (do NOT guess!)
  const freshProbe = kaiProbe(t);
  freshProbe.models('custom-model', 'vllm');
  freshProbe.responses.set('/metrics', () => new Response('vllm:num_requests_running{model_name="custom-model"} 0'));
  const ambigKai = mkContainer({ id: 'c1', name: 'kaillm-1', image: 'kaillm:latest', command: 'kaillm serve --port 8000', ports: '' });
  const ambigVllm = mkContainer({ id: 'c2', name: 'vllm-1', image: 'vllm/vllm-openai:latest', command: 'vllm serve --port 8000', ports: '' });
  const ambigCmd = await freshProbe.poll('python', 8000, [ambigKai, ambigVllm]);
  assert.equal(ambigCmd.backend, 'vllm', 'ambiguous --port 8000 across multiple containers must not claim kaillm');
  assert.equal(ambigCmd.containerName, null);

  const ambigPubKai = mkContainer({ id: 'c1', name: 'kaillm-1', image: 'kaillm:latest', ports: '0.0.0.0:8000->8000/tcp' });
  const ambigPubVllm = mkContainer({ id: 'c2', name: 'vllm-1', image: 'vllm/vllm-openai:latest', ports: '127.0.0.1:8000->8000/tcp' });
  const ambigPub = await freshProbe.poll('python', 8000, [ambigPubKai, ambigPubVllm]);
  assert.equal(ambigPub.backend, 'vllm', 'ambiguous published :8000 across multiple containers must not claim kaillm');
  assert.equal(ambigPub.containerName, null);
});

test('P1-3: port-matched kaiLLM container visible -> absent -> visible preserves lifetime tokens without double counting and still detects genuine replacement', async (t) => {
  const { models, responses, poll } = kaiProbe(t);
  let now = Date.now();
  t.mock.method(Date, 'now', () => now);
  models('my-custom-alias', 'vllm');

  let prompt = 100;
  let cached = 30;
  let output = 25;
  responses.set('/metrics', () => new Response(`
vllm:num_requests_running{model_name="my-custom-alias"} 0
vllm:prompt_tokens_total{model_name="my-custom-alias"} ${prompt}
vllm:prompt_tokens_cached_total{model_name="my-custom-alias"} ${cached}
vllm:generation_tokens_total{model_name="my-custom-alias"} ${output}
`));

  const kaiContainer: import('../shared/types.ts').ContainerInfo = {
    id: 'c1',
    name: 'kaillm-1',
    image: 'kaillm:latest',
    command: 'kaillm serve model.gguf --port 8000',
    state: 'running',
    status: 'Up',
    ports: '0.0.0.0:8000->8000/tcp',
  };

  const store = new TokenStore({ readOnly: true });

  // Poll 1: kaiLLM container visible
  const p1 = await poll('python', 8000, [kaiContainer], 24);
  assert.equal(p1.backend, 'kaillm');
  assert.equal(p1.containerName, 'kaillm-1');
  store.observeEngine('gpu-1', 'GPU', p1);

  // Poll 2: transient slow-poll Docker omission (containers = []), same PID 24, within grace window
  now += 2500;
  const p2 = await poll('python', 8000, [], 24);
  assert.equal(p2.backend, 'kaillm', 'transient container omission with same PID & monotonic counters should not flap backend');
  store.observeEngine('gpu-1', 'GPU', p2);

  // Poll 3: container returns
  now += 2500;
  const p3 = await poll('python', 8000, [kaiContainer], 24);
  assert.equal(p3.backend, 'kaillm');
  assert.equal(p3.containerName, 'kaillm-1');
  store.observeEngine('gpu-1', 'GPU', p3);

  let summary = store.getSummary();
  assert.equal(summary.promptTokens, 100, 'lifetime prompt must stay strictly 100 (not 200)');
  assert.equal(summary.cachedTokens, 30, 'lifetime cached must stay strictly 30 (not 60)');
  assert.equal(summary.outputTokens, 25, 'lifetime output must stay strictly 25 (not 50)');

  // Poll 4: Extended omission beyond grace window -> EngineProbe drops to vllm,
  // Poll 5: container returns -> kaillm; TokenStore runtime-family continuity STILL keeps 100/30/25!
  now += 120_000;
  const p4 = await poll('python', 8000, [], 24);
  assert.equal(p4.backend, 'vllm', 'grace window must be bounded so prolonged absence is not hidden forever');
  store.observeEngine('gpu-1', 'GPU', p4);

  now += 2500;
  const p5 = await poll('python', 8000, [kaiContainer], 24);
  assert.equal(p5.backend, 'kaillm');
  store.observeEngine('gpu-1', 'GPU', p5);

  summary = store.getSummary();
  assert.equal(summary.promptTokens, 100, 'vllm <-> kaillm transition with monotonic counters must stay strictly 100');
  assert.equal(summary.cachedTokens, 30, 'vllm <-> kaillm transition with monotonic counters must stay strictly 30');
  assert.equal(summary.outputTokens, 25, 'vllm <-> kaillm transition with monotonic counters must stay strictly 25');

  // Poll 6: Stopped kaiLLM container explicitly reported by Docker MUST immediately
  // clear stabilization (do not mask stopped container as kaillm within grace window).
  now += 2500;
  const exitedKai = { ...kaiContainer, state: 'exited', status: 'Exited (0) 2 seconds ago' };
  const p6Exited = await poll('python', 8000, [exitedKai], 24);
  assert.equal(p6Exited.backend, 'vllm', 'exited kaiLLM container must immediately clear stabilization');

  // Re-confirm running kaiLLM container before testing PID + counter replacement
  now += 2500;
  const p6Reconfirmed = await poll('python', 8000, [kaiContainer], 24);
  assert.equal(p6Reconfirmed.backend, 'kaillm');
  store.observeEngine('gpu-1', 'GPU', p6Reconfirmed);

  // Poll 7: Genuine server replacement (PID changes 24 -> 99 and counters restart at 10/2/5)
  // MUST NOT be hidden by stabilization and MUST count the new server's tokens!
  now += 2500;
  prompt = 10;
  cached = 2;
  output = 5;
  const p7 = await poll('python', 8000, [], 99);
  assert.equal(p7.backend, 'vllm', 'genuine server replacement (new PID & reset counters) must immediately classify as vllm');
  store.observeEngine('gpu-1', 'GPU', p7);

  const summary2 = store.getSummary();
  assert.equal(summary2.promptTokens, 110);
  assert.equal(summary2.cachedTokens, 32);
  assert.equal(summary2.outputTokens, 30);
});

test('R9 P2-1: shared resolveUniquePortContainer prevents ambiguous TP/slot enrichment across EngineProbe and DgxCollector in both container orders', async (t) => {
  const mkContainer = (
    overrides: Partial<import('../shared/types.ts').ContainerInfo>,
  ): import('../shared/types.ts').ContainerInfo => ({
    id: 'c1',
    name: 'kaillm-1',
    image: 'kaillm:latest',
    state: 'running',
    status: 'Up',
    command: '',
    ports: '',
    ...overrides,
  });

  const c1 = mkContainer({
    id: 'c1',
    name: 'kaillm-1',
    image: 'kaillm:latest',
    command: 'kaillm serve model-a.gguf --port 8000 --tp 2 --max-num-seqs 8',
    ports: '',
  });
  const c2 = mkContainer({
    id: 'c2',
    name: 'kaillm-2',
    image: 'kaillm:latest',
    command: 'kaillm serve model-b.gguf --port 8000 --tp 4 --max-num-seqs 16',
    ports: '',
  });
  const vllmIncompatible = mkContainer({
    id: 'c3',
    name: 'vllm-1',
    image: 'vllm/vllm-openai:latest',
    command: 'vllm serve model-c --port 8000 --tp 4 --max-num-seqs 16',
    ports: '',
  });
  const vllmPublished = mkContainer({
    id: 'c4',
    name: 'vllm-pub',
    image: 'vllm/vllm-openai:latest',
    command: 'vllm serve model-c --port 8000 --tp 4',
    ports: '0.0.0.0:8000->8000/tcp',
  });

  // 1. Direct resolver checks
  assert.equal(resolveUniquePortContainer([c1, c2], 8000), null);
  assert.equal(resolveUniquePortContainer([c2, c1], 8000), null);
  assert.equal(resolveUniquePortContainer([c1, c2], 8000, 'kaillm'), null);
  assert.equal(resolveUniquePortContainer([c2, c1], 8000, 'kaillm'), null);
  // Ambiguous mixed-backend owners must be rejected BEFORE backend filtering
  assert.equal(resolveUniquePortContainer([c1, vllmIncompatible], 8000, 'kaillm'), null);
  assert.equal(resolveUniquePortContainer([vllmIncompatible, c1], 8000, 'kaillm'), null);
  assert.equal(resolveUniquePortContainer([c1, vllmIncompatible], 8000, 'vllm'), null);
  // Published TCP owner takes precedence; incompatible backend on published owner must NOT fall through
  assert.equal(resolveUniquePortContainer([vllmPublished, c1], 8000, 'kaillm'), null);
  assert.equal(resolveUniquePortContainer([vllmPublished, c1], 8000, 'vllm')?.name, 'vllm-pub');
  // Single unique compatible container resolves cleanly; incompatible backend rejected
  assert.equal(resolveUniquePortContainer([c1], 8000, 'kaillm')?.name, 'kaillm-1');
  assert.equal(resolveUniquePortContainer([vllmIncompatible], 8000, 'kaillm'), null);
  assert.equal(resolveUniquePortContainer([c1], 8000, 'vllm'), null);

  // 2. End-to-end EngineProbe -> DgxCollector.detectFollowerAndSidecars
  type DetectFn = (
    cfg: import('../shared/types.ts').NodeConfig,
    httpEngines: import('../shared/types.ts').EngineSnapshot[],
    rawContainers: import('../shared/types.ts').ContainerInfo[],
    gpuProcesses: import('../shared/types.ts').GpuProcess[],
    procMetaByPid: Map<number, { etimesSec: number | null; cmdline: string }>,
    reachableHost: string | null,
  ) => {
    engines: import('../shared/types.ts').EngineSnapshot[];
    role: import('../shared/types.ts').NodeSnapshot['role'];
    clusterGroup: string | null;
    tpSize: number | null;
  };

  const nodeCfg: import('../shared/types.ts').NodeConfig = {
    id: 'gpu-1',
    name: 'GPU',
    platform: 'linux-gpu',
    host: '127.0.0.1',
    connection: 'local',
    enabled: true,
    order: 0,
  };

  const runPipeline = async (
    containers: import('../shared/types.ts').ContainerInfo[],
  ) => {
    const { models, responses, poll } = kaiProbe(t);
    models('kaillm');
    responses.set('/metrics', () => new Response('vllm:num_requests_running{model_name="kaillm"} 0'));
    const probed = await poll('python', 8000, containers);
    const collector = new DgxCollector(nodeCfg, new EngineProbe());
    const detect = (
      collector as unknown as { detectFollowerAndSidecars: DetectFn }
    ).detectFollowerAndSidecars.bind(collector);
    return detect(nodeCfg, [probed], containers, [], new Map(), '127.0.0.1');
  };

  // Both ambiguous orders [c1, c2] and [c2, c1] must yield containerName: null, standalone, zero TP/slot enrichment
  for (const order of [[c1, c2], [c2, c1]]) {
    const out = await runPipeline(order);
    assert.equal(out.role, 'standalone');
    assert.equal(out.tpSize, null);
    assert.equal(out.clusterGroup, null);
    assert.equal(out.engines.length, 1);
    const eng = out.engines[0];
    assert.equal(eng.backend, 'kaillm');
    assert.equal(eng.containerName, null);
    assert.equal(eng.role, 'standalone');
    assert.equal(eng.tpSize, null);
    assert.equal(eng.clusterGroup, null);
    assert.equal(eng.parallelSlots, null);
    assert.equal(eng.slots.total, null);
  }

  // Single unique compatible container enriches cleanly
  const singleOut = await runPipeline([c1]);
  assert.equal(singleOut.role, 'head');
  assert.equal(singleOut.tpSize, 2);
  assert.equal(singleOut.clusterGroup, 'kaillm-1');
  assert.equal(singleOut.engines[0].backend, 'kaillm');
  assert.equal(singleOut.engines[0].containerName, 'kaillm-1');
  assert.equal(singleOut.engines[0].role, 'head');
  assert.equal(singleOut.engines[0].tpSize, 2);
  assert.equal(singleOut.engines[0].parallelSlots, 8);
  assert.equal(singleOut.engines[0].slots.total, 8);

  // Single incompatible backend container on port 8000 is rejected for TP/slot enrichment
  const incompatOut = await runPipeline([vllmIncompatible]);
  assert.equal(incompatOut.role, 'standalone');
  assert.equal(incompatOut.tpSize, null);
  assert.equal(incompatOut.clusterGroup, null);
  assert.equal(incompatOut.engines[0].backend, 'kaillm');
  assert.equal(incompatOut.engines[0].role, 'standalone');
  assert.equal(incompatOut.engines[0].tpSize, null);
  assert.equal(incompatOut.engines[0].parallelSlots, null);
  assert.equal(incompatOut.engines[0].slots.total, null);
});

test('R9 P3: pruneBoundedMap and EngineProbe.pruneCaches evict exact excess leaving 500 freshest entries', () => {
  // 1. Direct pruneBoundedMap check: 600 entries -> cap 500 leaves exact 500 freshest
  const sample = new Map<string, { ts: number; locked?: boolean }>();
  for (let i = 0; i < 600; i++) {
    sample.set(`k-${i}`, { ts: 1000 + i });
  }
  const removed = pruneBoundedMap(sample, 500, (v) => v.ts);
  assert.equal(removed, 100);
  assert.equal(sample.size, 500, 'pruning 600 entries with cap 500 must leave exactly 500');
  for (let i = 0; i < 100; i++) {
    assert.equal(sample.has(`k-${i}`), false, `stale entry k-${i} should be evicted`);
  }
  for (let i = 100; i < 600; i++) {
    assert.equal(sample.has(`k-${i}`), true, `fresh entry k-${i} should be retained`);
  }

  // Protected entries (e.g. halfOpenInFlight) are skipped while still reaching exact cap 500
  const withProtected = new Map<string, { ts: number; locked: boolean }>();
  for (let i = 0; i < 600; i++) {
    withProtected.set(`p-${i}`, { ts: 1000 + i, locked: i < 5 });
  }
  const removedProtected = pruneBoundedMap(
    withProtected,
    500,
    (v) => v.ts,
    (v) => !v.locked,
  );
  assert.equal(removedProtected, 100);
  assert.equal(withProtected.size, 500);
  for (let i = 0; i < 5; i++) {
    assert.equal(withProtected.has(`p-${i}`), true, `locked entry p-${i} must be preserved`);
  }
  for (let i = 5; i < 105; i++) {
    assert.equal(withProtected.has(`p-${i}`), false, `unlocked oldest entry p-${i} must be evicted`);
  }

  // 2. End-to-end EngineProbe.pruneCaches across all bounded maps
  const probe = new EngineProbe();
  const internal = probe as unknown as {
    prevCounters: Map<string, { ts: number; outputTokens: number | null; promptTokens: number | null; cachedTokens: number | null; mtpDrafted: number | null; mtpAccepted: number | null }>;
    vllmCachedSources: Map<string, { source: 'prompt_tokens_cached_total'; hasSeenAuthoritative: boolean; lastObservedAt: number }>;
    confirmedKaiLlm: Map<string, { containerName: string; pids: number[]; processHint: string | null; model: string | null; promptTokens: number | null; outputTokens: number | null; confirmedAt: number }>;
    directBreaker: Map<string, { failures: number; openUntil: number; halfOpenInFlight: boolean; lastTouchedAt: number }>;
    modelActivity: Map<string, Map<string, { lastActiveAt: number; lastObservedAt: number; lastGenTokens: number | null; lastPromptTokens: number | null; lastAccessSec: number | null; liveTps: number; runningReqs: number }>>;
    pruneCaches: (now: number) => void;
  };

  const now = 10_000_000;
  for (let i = 0; i < 600; i++) {
    const ts = now - 10_000 + i;
    internal.prevCounters.set(`n:${i}`, {
      ts,
      outputTokens: i,
      promptTokens: i,
      cachedTokens: 0,
      mtpDrafted: null,
      mtpAccepted: null,
    });
    internal.vllmCachedSources.set(`n:${i}`, {
      source: 'prompt_tokens_cached_total',
      hasSeenAuthoritative: true,
      lastObservedAt: ts,
    });
    internal.confirmedKaiLlm.set(`n:${i}`, {
      containerName: `kaillm-${i}`,
      pids: [i],
      processHint: 'python',
      model: 'kaillm',
      promptTokens: i,
      outputTokens: i,
      confirmedAt: ts,
    });
    internal.directBreaker.set(`host-${i}:8000`, {
      failures: 0,
      openUntil: 0,
      halfOpenInFlight: false,
      lastTouchedAt: ts,
    });
  }

  // Also test modelActivity inner map (cap 64) and outer map (cap 300)
  for (let e = 0; e < 350; e++) {
    const inner = new Map<string, { lastActiveAt: number; lastObservedAt: number; lastGenTokens: number | null; lastPromptTokens: number | null; lastAccessSec: number | null; liveTps: number; runningReqs: number }>();
    const modelCount = e === 349 ? 100 : 1;
    for (let m = 0; m < modelCount; m++) {
      const ts = now - 20_000 + e * 10 + m;
      inner.set(`m-${m}`, {
        lastActiveAt: ts,
        lastObservedAt: ts,
        lastGenTokens: null,
        lastPromptTokens: null,
        lastAccessSec: null,
        liveTps: 0,
        runningReqs: 0,
      });
    }
    internal.modelActivity.set(`eng-${e}`, inner);
  }

  internal.pruneCaches(now);

  assert.equal(internal.prevCounters.size, 500);
  assert.equal(internal.vllmCachedSources.size, 500);
  assert.equal(internal.confirmedKaiLlm.size, 500);
  assert.equal(internal.directBreaker.size, 500);
  assert.equal(internal.modelActivity.size, 300);
  assert.equal(internal.modelActivity.get('eng-349')?.size, 64);

  // Confirm the 500 freshest (100..599) survived and 0..99 were evicted
  assert.equal(internal.prevCounters.has('n:99'), false);
  assert.equal(internal.prevCounters.has('n:100'), true);
  assert.equal(internal.vllmCachedSources.has('n:99'), false);
  assert.equal(internal.vllmCachedSources.has('n:100'), true);
  assert.equal(internal.confirmedKaiLlm.has('n:99'), false);
  assert.equal(internal.confirmedKaiLlm.has('n:100'), true);
  assert.equal(internal.directBreaker.has('host-99:8000'), false);
  assert.equal(internal.directBreaker.has('host-100:8000'), true);
  assert.equal(internal.modelActivity.has('eng-49'), false);
  assert.equal(internal.modelActivity.has('eng-50'), true);
  assert.equal(internal.modelActivity.get('eng-349')?.has('m-35'), false);
  assert.equal(internal.modelActivity.get('eng-349')?.has('m-36'), true);
});

test('R9 enhancement: default "kaillm" GGUF model-name extraction handles sharded filenames, verified listener/container cmdlines, non-override of custom served names, and refuses ambiguous containers', async (t) => {
  // 1. Direct GGUF filename parser checks
  assert.equal(
    extractKaiLlmGgufModelName(
      'kaillm serve /models/Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S-00001-of-00002.gguf --port 8000',
    ),
    'Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S',
  );
  assert.equal(
    extractKaiLlmGgufModelName(
      '"/bin/sh -c \'kaillm serve /data/Llama-3.3-70B-Q4_K_M.gguf --port 8000\'"',
    ),
    'Llama-3.3-70B-Q4_K_M',
  );
  assert.equal(
    extractKaiLlmGgufModelName(
      '/opt/venv/bin/python -m vllm.entrypoints.openai.api_server --model /models/Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S-00001-of-00002.gguf --served-model-name kaillm --port 8000',
    ),
    'Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S',
  );
  assert.equal(
    extractKaiLlmGgufModelName(
      'kaillm serve --draft-model /models/draft-0.5B.gguf /models/Main-Model-Q4_K_M.gguf --port 8000',
    ),
    'Main-Model-Q4_K_M',
  );
  assert.equal(
    extractKaiLlmGgufModelName('vllm serve meta-llama/Llama-3-8B --port 8000'),
    null,
  );

  const mkContainer = (
    overrides: Partial<import('../shared/types.ts').ContainerInfo>,
  ): import('../shared/types.ts').ContainerInfo => ({
    id: 'c1',
    name: 'kaillm-1',
    image: 'kaillm:latest',
    state: 'running',
    status: 'Up',
    command: '',
    ports: '',
    ...overrides,
  });

  const shardedContainer = mkContainer({
    id: 'c1',
    name: 'kaillm-1',
    command:
      'kaillm serve /models/Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S-00001-of-00002.gguf --port 8000',
    ports: '0.0.0.0:8000->8000/tcp',
  });
  const altContainer = mkContainer({
    id: 'c2',
    name: 'kaillm-2',
    command: 'kaillm serve /models/Other-Model-Q8_0.gguf --port 8000',
    ports: '',
  });
  const unmappedContainerA = mkContainer({
    id: 'c3',
    name: 'kaillm-a',
    command:
      'kaillm serve /models/Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S-00001-of-00002.gguf --port 8000',
    ports: '',
  });

  // 2. Unique port+backend container extracts GGUF model name & preserves extra.servedModel = "kaillm"
  {
    const { models, responses, poll } = kaiProbe(t);
    let now = Date.now();
    t.mock.method(Date, 'now', () => now);
    models('kaillm');
    responses.set('/metrics', () => new Response(`
vllm:num_requests_running{model_name="kaillm"} 1
vllm:prompt_tokens_total{model_name="kaillm"} 120
vllm:generation_tokens_total{model_name="kaillm"} 45
`));

    const snap = await poll('python', 8000, [shardedContainer], 42);
    assert.equal(snap.backend, 'kaillm');
    assert.equal(snap.model, 'Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S');
    assert.deepEqual(snap.models, ['Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S']);
    assert.deepEqual(snap.residentModels, ['Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S']);
    assert.deepEqual(snap.currentlyActiveModels, ['Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S']);
    assert.equal(snap.extra?.servedModel, 'kaillm');

    // Transient slow-poll container omission within grace window retains extracted GGUF model name
    now += 2500;
    const stabilized = await poll('python', 8000, [], 42);
    assert.equal(stabilized.backend, 'kaillm');
    assert.equal(stabilized.model, 'Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S');
    assert.equal(stabilized.extra?.servedModel, 'kaillm');
  }

  // 3. Custom --served-model-name is NEVER overridden
  {
    const { models, responses, poll } = kaiProbe(t);
    models('kaillm/my-custom-name');
    responses.set('/metrics', () => new Response('vllm:num_requests_running{model_name="kaillm/my-custom-name"} 1'));
    const customNamespaced = await poll('python', 8000, [shardedContainer], 42);
    assert.equal(customNamespaced.backend, 'kaillm');
    assert.equal(customNamespaced.model, 'kaillm/my-custom-name');
    assert.deepEqual(customNamespaced.residentModels, ['kaillm/my-custom-name']);
    assert.equal(customNamespaced.extra?.servedModel, undefined);

    models('my-explicit-alias');
    responses.set('/metrics', () => new Response('vllm:num_requests_running{model_name="my-explicit-alias"} 0'));
    const customPlain = await poll('python', 8000, [shardedContainer], 42);
    assert.equal(customPlain.backend, 'kaillm');
    assert.equal(customPlain.model, 'my-explicit-alias');
    assert.equal(customPlain.extra?.servedModel, undefined);
    // Direct helper check confirms non-override as well
    assert.equal(applyKaiLlmGgufModelName(customPlain, shardedContainer.command), false);
  }

  // 4. Ambiguous containers claiming --port 8000 MUST NOT leak GGUF model name in either order
  for (const order of [[unmappedContainerA, altContainer], [altContainer, unmappedContainerA]]) {
    const { models, responses, poll } = kaiProbe(t);
    models('kaillm');
    responses.set('/metrics', () => new Response('vllm:num_requests_running{model_name="kaillm"} 1'));
    const probed = await poll('python', 8000, order, 42);
    assert.equal(probed.backend, 'kaillm');
    assert.equal(probed.containerName, null);
    assert.equal(probed.model, 'kaillm');
    assert.equal(probed.extra?.servedModel, undefined);

    const nodeCfg: import('../shared/types.ts').NodeConfig = {
      id: 'gpu-1',
      name: 'GPU',
      platform: 'linux-gpu',
      host: '127.0.0.1',
      connection: 'local',
      enabled: true,
      order: 0,
    };
    const collector = new DgxCollector(nodeCfg, new EngineProbe());
    const detect = (
      collector as unknown as {
        detectFollowerAndSidecars: (
          cfg: import('../shared/types.ts').NodeConfig,
          httpEngines: import('../shared/types.ts').EngineSnapshot[],
          rawContainers: import('../shared/types.ts').ContainerInfo[],
          gpuProcesses: import('../shared/types.ts').GpuProcess[],
          procMetaByPid: Map<number, { etimesSec: number | null; cmdline: string }>,
          reachableHost: string | null,
        ) => { engines: import('../shared/types.ts').EngineSnapshot[] };
      }
    ).detectFollowerAndSidecars.bind(collector);

    const out = detect(nodeCfg, [probed], order, [], new Map(), '127.0.0.1');
    assert.equal(out.engines[0].model, 'kaillm');
    assert.equal(out.engines[0].extra?.servedModel, undefined);
  }

  // 5. Verified host listener process cmdline on port 8000 extracts GGUF model name in DgxCollector
  {
    const { models, responses, poll } = kaiProbe(t);
    models('kaillm');
    responses.set('/metrics', () => new Response('vllm:num_requests_running{model_name="kaillm"} 1'));
    const probed = await poll('python', 8000, [], 777);
    assert.equal(probed.model, 'kaillm');

    const nodeCfg: import('../shared/types.ts').NodeConfig = {
      id: 'gpu-1',
      name: 'GPU',
      platform: 'linux-gpu',
      host: '127.0.0.1',
      connection: 'local',
      enabled: true,
      order: 0,
    };
    const collector = new DgxCollector(nodeCfg, new EngineProbe());
    const collectorInternal = collector as unknown as {
      slowCache: {
        listeningPorts: import('../shared/types.ts').ListeningPort[];
        portCmdlineByPid: Map<number, string>;
      };
      detectFollowerAndSidecars: (
        cfg: import('../shared/types.ts').NodeConfig,
        httpEngines: import('../shared/types.ts').EngineSnapshot[],
        rawContainers: import('../shared/types.ts').ContainerInfo[],
        gpuProcesses: import('../shared/types.ts').GpuProcess[],
        procMetaByPid: Map<number, { etimesSec: number | null; cmdline: string }>,
        reachableHost: string | null,
      ) => { engines: import('../shared/types.ts').EngineSnapshot[] };
    };
    collectorInternal.slowCache.listeningPorts = [
      { port: 8000, bind: '0.0.0.0', process: 'python', pid: 777 },
    ];
    collectorInternal.slowCache.portCmdlineByPid.set(
      777,
      '/opt/venv/bin/python -m vllm.entrypoints.openai.api_server --model /models/Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S-00001-of-00002.gguf --served-model-name kaillm --port 8000',
    );

    const out = collectorInternal.detectFollowerAndSidecars(
      nodeCfg,
      [probed],
      [],
      [],
      new Map(),
      '127.0.0.1',
    );
    assert.equal(out.engines[0].model, 'Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S');
    assert.deepEqual(out.engines[0].residentModels, ['Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S']);
    assert.deepEqual(out.engines[0].currentlyActiveModels, ['Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S']);
    assert.equal(out.engines[0].servedModel, 'kaillm');
    assert.deepEqual(out.engines[0].servedModels, ['kaillm']);
    assert.equal(out.engines[0].extra?.servedModel, 'kaillm');
  }
});

test('R10 P2-2 & P1-4: ambiguous containers + no listening PID + unrelated kaiLLM GPU process must NOT assign other.gguf to :8000 in either order, and verified extraction sets servedModel/servedModels', async (t) => {
  const mkContainer = (
    overrides: Partial<import('../shared/types.ts').ContainerInfo>,
  ): import('../shared/types.ts').ContainerInfo => ({
    id: 'c1',
    name: 'kaillm-a',
    image: 'kaillm:latest',
    state: 'running',
    status: 'Up',
    command: 'kaillm serve /models/ModelA-Q4_K_M.gguf --port 8000',
    ports: '',
    ...overrides,
  });

  const containerA = mkContainer({
    id: 'ca',
    name: 'kaillm-a',
    command: 'kaillm serve /models/ModelA-Q4_K_M.gguf --port 8000',
  });
  const containerB = mkContainer({
    id: 'cb',
    name: 'kaillm-b',
    command: 'kaillm serve /models/ModelB-Q8_0.gguf --port 8000',
  });

  const unrelatedGpuProcess: import('../shared/types.ts').GpuProcess = {
    pid: 9999,
    name: 'kaillm',
    gpuMemMiB: 24576,
    rssMiB: 1024,
    command: 'kaillm serve /models/other.gguf',
  };

  const procMeta = new Map<number, { etimesSec: number | null; cmdline: string }>([
    [9999, { etimesSec: 120, cmdline: 'kaillm serve /models/other.gguf' }],
  ]);

  const nodeCfg: import('../shared/types.ts').NodeConfig = {
    id: 'gpu-1',
    name: 'GPU',
    platform: 'linux-gpu',
    host: '127.0.0.1',
    connection: 'local',
    enabled: true,
    order: 0,
  };

  for (const order of [
    [containerA, containerB],
    [containerB, containerA],
  ]) {
    const { models, responses, poll } = kaiProbe(t);
    models('kaillm');
    responses.set(
      '/metrics',
      () => new Response('vllm:num_requests_running{model_name="kaillm"} 1'),
    );

    // No listening PID (null) + 2 ambiguous containers + 1 unrelated kaiLLM GPU proc with no --port flag
    const probed = await poll('python', 8000, order, null);
    assert.equal(probed.backend, 'kaillm');
    assert.equal(probed.model, 'kaillm');
    assert.equal(probed.servedModel, undefined);

    const collector = new DgxCollector(nodeCfg, new EngineProbe());
    const collectorInternal = collector as unknown as {
      slowCache: {
        listeningPorts: import('../shared/types.ts').ListeningPort[];
        portCmdlineByPid: Map<number, string>;
      };
      detectFollowerAndSidecars: (
        cfg: import('../shared/types.ts').NodeConfig,
        httpEngines: import('../shared/types.ts').EngineSnapshot[],
        rawContainers: import('../shared/types.ts').ContainerInfo[],
        gpuProcesses: import('../shared/types.ts').GpuProcess[],
        procMetaByPid: Map<number, { etimesSec: number | null; cmdline: string }>,
        reachableHost: string | null,
      ) => { engines: import('../shared/types.ts').EngineSnapshot[] };
    };
    collectorInternal.slowCache.listeningPorts = [
      { port: 8000, bind: '0.0.0.0', process: 'python', pid: null },
    ];

    const out = collectorInternal.detectFollowerAndSidecars(
      nodeCfg,
      [probed],
      order,
      [unrelatedGpuProcess],
      procMeta,
      '127.0.0.1',
    );
    assert.equal(
      out.engines[0].model,
      'kaillm',
      'must NOT assign other.gguf from an unrelated no-port kaiLLM GPU process',
    );
    assert.equal(out.engines[0].extra?.servedModel, undefined);
    assert.equal(out.engines[0].servedModel, undefined);
  }
});

test('AMD amdgpu DRM + hwmon parser (parseAmdGpuSection): Dual-GPU R9700 + Strix Halo Radeon 8060S aggregation and per-device metrics', () => {
  const GB = 1_000_000_000;
  const r9700VramUsed = Math.round(29.8 * GB);
  const r9700VramTotal = Math.round(34.2 * GB);
  const apuVramUsed = Math.round(0.2 * GB);
  const apuVramTotal = Math.round(0.5 * GB); // <= 2 GiB triggers APU unified GTT pool
  const apuGttUsed = Math.round(46.3 * GB); // 0.2 + 46.3 = 46.5 GB combined
  const apuGttTotal = Math.round(128.8 * GB);

  const section = [
    // card1: AMD Radeon AI PRO R9700 (0x7551), 3% busy, 29.8GB/34.2GB VRAM, 12W, 28°C, 1728 RPM
    `AMDGPU|card1|0x7551||3|${r9700VramUsed}|${r9700VramTotal}|0|0|2150Mhz|28000|31000|12000000|1728|2950Mhz|300000000`,
    // card2: Strix Halo AMD Radeon 8060S (0x1586), 100% busy, 46.5GB/128.8GB GTT, 38W, 42°C
    `AMDGPU|card2|0x1586||100|${apuVramUsed}|${apuVramTotal}|${apuGttUsed}|${apuGttTotal}|2800Mhz|42000|45000|38000000||2900Mhz|65000000`,
  ].join('\n');

  const parsed = parseAmdGpuSection(section);
  assert.ok(parsed, 'parseAmdGpuSection must return a parsed result for valid AMDGPU lines');
  assert.equal(parsed.hasUnifiedApu, true);

  // Aggregated top-level GPU metrics
  assert.equal(parsed.gpu.utilPct, 100);
  assert.equal(parsed.gpu.powerW, 50);
  assert.equal(parsed.gpu.tempC, 42);
  assert.equal(parsed.gpu.smClockMhz, 2800);
  assert.equal(parsed.gpu.throttling, false);
  assert.equal(parsed.gpu.name, 'R9700 + Radeon 8060S');

  // Per-device breakdown (2 GPUs)
  assert.ok(parsed.gpu.devices);
  assert.equal(parsed.gpu.devices.length, 2);

  const d0 = parsed.gpu.devices[0];
  assert.equal(d0.index, 0);
  assert.equal(d0.name, 'AMD Radeon AI PRO R9700');
  assert.equal(d0.unifiedMemory, false);
  assert.equal(d0.utilPct, 3);
  assert.equal(d0.vramUsedBytes, r9700VramUsed);
  assert.equal(d0.vramTotalBytes, r9700VramTotal);
  assert.equal(d0.powerW, 12);
  assert.equal(d0.tempC, 28);
  assert.equal(d0.smClockMhz, 2150);

  const d1 = parsed.gpu.devices[1];
  assert.equal(d1.index, 1);
  assert.equal(d1.name, 'AMD Radeon 8060S');
  assert.equal(d1.unifiedMemory, true);
  assert.equal(d1.utilPct, 100);
  assert.equal(d1.vramUsedBytes, apuVramUsed + apuGttUsed);
  assert.equal(d1.vramTotalBytes, apuGttTotal);
  assert.equal(d1.powerW, 38);
  assert.equal(d1.tempC, 42);
  assert.equal(d1.smClockMhz, 2800);

  // Fan sensor from R9700 card1
  assert.equal(parsed.fans.length, 1);
  assert.equal(parsed.fans[0].rpm, 1728);

  // Empty section returns null
  assert.equal(parseAmdGpuSection(''), null);
});

test('LuceBox dual-AMD memory accounting excludes discrete R9700 VRAM from host unified RAM and keeps pure discrete AMD boxes with gpuUsedBytes=null', () => {
  const GiB = 1024 ** 3;
  const KiB = 1024;
  const r9700VramUsed = Math.round(28.1 * GiB);
  const r9700VramTotal = Math.round(31.9 * GiB);
  const apuVramUsed = 0;
  const apuVramTotal = Math.round(0.5 * GiB); // <= 2 GiB triggers APU unified GTT pool
  const apuGttUsed = Math.round(36.8 * GiB);
  const apuGttTotal = Math.round(120.0 * GiB);

  const hybridSection = [
    `AMDGPU|card1|0x7551||12|${r9700VramUsed}|${r9700VramTotal}|0|0|2150Mhz|34000|36000|24000000|1800|2950Mhz|300000000|auto`,
    `AMDGPU|card2|0x1586||100|${apuVramUsed}|${apuVramTotal}|${apuGttUsed}|${apuGttTotal}|2900Mhz|45000|48000|41000000||2900Mhz|65000000|high`,
  ].join('\n');

  const hybridParsed = parseAmdGpuSection(hybridSection);
  assert.ok(hybridParsed);
  assert.equal(hybridParsed.hasUnifiedApu, true);
  assert.ok(hybridParsed.gpu.devices);
  assert.equal(hybridParsed.gpu.devices.length, 2);

  // Per-card unifiedMemory flag & discrete R9700 VRAM intact
  const card1 = hybridParsed.gpu.devices[0];
  const card2 = hybridParsed.gpu.devices[1];
  assert.equal(card1.unifiedMemory, false);
  assert.equal(card1.vramUsedBytes, r9700VramUsed);
  assert.equal(card1.vramTotalBytes, r9700VramTotal);
  assert.equal(card1.vramFreeBytes, r9700VramTotal - r9700VramUsed);
  assert.equal(card2.unifiedMemory, true);
  assert.equal(card2.vramUsedBytes, apuGttUsed);
  assert.equal(card2.vramTotalBytes, apuGttTotal);

  const hostTotalKiB = Math.round((125.1 * GiB) / KiB);
  const hostAvailKiB = Math.round((74.7 * GiB) / KiB);
  const meminfoText = [
    `MemTotal:       ${hostTotalKiB} kB`,
    `MemFree:        ${Math.round((50.0 * GiB) / KiB)} kB`,
    `MemAvailable:   ${hostAvailKiB} kB`,
    `Buffers:        ${Math.round((1.0 * GiB) / KiB)} kB`,
    `Cached:         ${Math.round((23.7 * GiB) / KiB)} kB`,
    `SReclaimable:   ${Math.round((0.5 * GiB) / KiB)} kB`,
    `SwapTotal:      0 kB`,
    `SwapFree:       0 kB`,
  ].join('\n');

  const luceboxCfg: import('../shared/types.ts').NodeConfig = {
    id: 'lucebox-ssh',
    name: 'LuceBox',
    platform: 'lucebox',
    host: '192.0.2.50',
    connection: 'ssh',
    enabled: true,
    order: 0,
  };
  const collector = new DgxCollector(luceboxCfg, new EngineProbe());
  const parseMemory = (
    collector as unknown as {
      parseMemory: (
        cfg: import('../shared/types.ts').NodeConfig,
        text: string,
        gpuProcesses: import('../shared/types.ts').GpuProcess[],
        amdGpuInfo?: ReturnType<typeof parseAmdGpuSection>,
      ) => import('../shared/types.ts').MemoryMetrics | null;
    }
  ).parseMemory.bind(collector);

  const hybridMem = parseMemory(luceboxCfg, meminfoText, [], hybridParsed);
  assert.ok(hybridMem);
  assert.equal(hybridMem.unified, true);
  const expectedUsedBytes = (hostTotalKiB - hostAvailKiB) * KiB; // ~50.4 GiB
  assert.equal(hybridMem.usedBytes, expectedUsedBytes);
  assert.equal(
    hybridMem.gpuUsedBytes,
    apuGttUsed,
    'host memory.gpuUsedBytes must count ONLY APU shared GTT (36.8 GiB), never discrete R9700 VRAM',
  );
  assert.ok(
    hybridMem.gpuUsedBytes! <= hybridMem.usedBytes,
    'memory.gpuUsedBytes must never exceed host memory.usedBytes',
  );
  assert.equal(
    hybridMem.gpuUsedBytes! + hybridMem.cpuUsedBytes!,
    hybridMem.usedBytes,
    'gpuUsedBytes + cpuUsedBytes must equal usedBytes with zero overflow',
  );

  // Clamping: if APU GTT exceeds host usedBytes, clamp gpuUsedBytes to usedBytes and cpuUsedBytes to 0
  const highAvailMeminfo = [
    `MemTotal:       ${hostTotalKiB} kB`,
    `MemAvailable:   ${Math.round((105.1 * GiB) / KiB)} kB`, // only 20 GiB used < 36.8 GiB GTT
  ].join('\n');
  const clampedMem = parseMemory(luceboxCfg, highAvailMeminfo, [], hybridParsed);
  assert.ok(clampedMem);
  assert.equal(clampedMem.gpuUsedBytes, clampedMem.usedBytes);
  assert.equal(clampedMem.cpuUsedBytes, 0);

  // Pure discrete AMD GPU box (no APU): memory.unified=false, memory.gpuUsedBytes=null, cpuUsedBytes=usedBytes
  const discreteOnlySection = `AMDGPU|card1|0x7551||45|${r9700VramUsed}|${r9700VramTotal}|0|0|2400Mhz|55000|58000|145000000|2200|2950Mhz|300000000|auto`;
  const discreteParsed = parseAmdGpuSection(discreteOnlySection);
  assert.ok(discreteParsed);
  assert.equal(discreteParsed.hasUnifiedApu, false);
  assert.equal(discreteParsed.gpu.devices?.[0].unifiedMemory, false);

  const linuxGpuCfg: import('../shared/types.ts').NodeConfig = {
    id: 'amd-linux-1',
    name: 'AMD Linux Box',
    platform: 'linux-gpu',
    host: '192.0.2.55',
    connection: 'ssh',
    enabled: true,
    order: 1,
  };
  const discreteMem = parseMemory(linuxGpuCfg, meminfoText, [], discreteParsed);
  assert.ok(discreteMem);
  assert.equal(discreteMem.unified, false);
  assert.equal(discreteMem.gpuUsedBytes, null);
  assert.equal(discreteMem.cpuUsedBytes, discreteMem.usedBytes);

  collector.dispose();
});

test('AMD amdgpu parser suppresses pegged 100% gpu_busy_percent on Strix Halo APU in DPM high mode while preserving dGPU util and APU telemetry', () => {
  const GB = 1_000_000_000;
  const r9700VramUsed = Math.round(29.8 * GB);
  const r9700VramTotal = Math.round(34.2 * GB);
  const apuVramUsed = Math.round(0.2 * GB);
  const apuVramTotal = Math.round(0.5 * GB);
  const apuGttUsed = Math.round(46.3 * GB);
  const apuGttTotal = Math.round(128.8 * GB);

  const section = [
    // card1: AMD Radeon AI PRO R9700 (0x7551), 3% busy, perfLevel=auto
    `AMDGPU|card1|0x7551||3|${r9700VramUsed}|${r9700VramTotal}|0|0|2150Mhz|28000|31000|12000000|1728|2950Mhz|300000000|auto`,
    // card2: Strix Halo AMD Radeon 8060S (0x1586), 100% busy pegged under perfLevel=high
    `AMDGPU|card2|0x1586||100|${apuVramUsed}|${apuVramTotal}|${apuGttUsed}|${apuGttTotal}|2900Mhz|42000|45000|38000000||2900Mhz|65000000|high`,
  ].join('\n');

  const parsed = parseAmdGpuSection(section);
  assert.ok(parsed);
  assert.equal(parsed.hasUnifiedApu, true);
  assert.ok(parsed.gpu.devices);
  assert.equal(parsed.gpu.devices.length, 2);

  // Per-device utilization & preserved APU telemetry
  assert.equal(parsed.gpu.devices[0].utilPct, 3);
  assert.equal(parsed.gpu.devices[1].utilPct, null);
  assert.equal(parsed.gpu.devices[1].powerW, 38);
  assert.equal(parsed.gpu.devices[1].tempC, 42);
  assert.equal(parsed.gpu.devices[1].smClockMhz, 2900);
  assert.equal(parsed.gpu.devices[1].vramUsedBytes, apuVramUsed + apuGttUsed);
  assert.equal(parsed.gpu.devices[1].vramTotalBytes, apuGttTotal);

  // Aggregated top-level GPU metrics use real dGPU util instead of pegged APU 100%
  assert.equal(parsed.gpu.utilPct, 3);
  assert.equal(parsed.gpu.powerW, 50);
  assert.equal(parsed.gpu.tempC, 42);

  // APU in perfLevel=auto still reports its 100% busy reading honestly
  const autoSection = [
    `AMDGPU|card1|0x7551||3|${r9700VramUsed}|${r9700VramTotal}|0|0|2150Mhz|28000|31000|12000000|1728|2950Mhz|300000000|auto`,
    `AMDGPU|card2|0x1586||100|${apuVramUsed}|${apuVramTotal}|${apuGttUsed}|${apuGttTotal}|2900Mhz|42000|45000|38000000||2900Mhz|65000000|auto`,
  ].join('\n');
  const autoParsed = parseAmdGpuSection(autoSection);
  assert.ok(autoParsed);
  assert.equal(autoParsed.gpu.devices?.[1].utilPct, 100);
  assert.equal(autoParsed.gpu.utilPct, 100);
});

test('ss -tlnp parseListeningPorts strips %zone and IPv6 brackets (no [[...]]) and resolveListeningEndpoint prefers non-loopback IPv4 over IPv6 and loopback', () => {
  const ssIpv6Only = [
    'State  Recv-Q Send-Q Local Address:Port Peer Address:Port Process',
    'LISTEN 0 4096 [fd7a:115c:a1e0::1234:5678]%tailscale0:8080 [::]:* users:(("luce_server",pid=1234,fd=7))',
  ].join('\n');

  const ipv6OnlyPorts = parseListeningPorts(ssIpv6Only);
  assert.equal(ipv6OnlyPorts.length, 1);
  assert.equal(ipv6OnlyPorts[0].port, 8080);
  assert.equal(ipv6OnlyPorts[0].bind, 'fd7a:115c:a1e0::1234:5678');
  assert.equal(ipv6OnlyPorts[0].process, 'luce_server');
  assert.equal(ipv6OnlyPorts[0].pid, 1234);

  const ipv6OnlyEp = resolveListeningEndpoint(8080, ipv6OnlyPorts, '192.0.2.50');
  assert.equal(ipv6OnlyEp.bindAddress, 'fd7a:115c:a1e0::1234:5678');
  assert.equal(ipv6OnlyEp.endpoint, 'http://[fd7a:115c:a1e0::1234:5678]:8080');
  assert.ok(!ipv6OnlyEp.endpoint!.includes('[['), 'endpoint must never double-bracket IPv6');

  // Multi-bind on same port: 127.0.0.1 + 100.64.0.7%tailscale0 + [fd7a:...]%tailscale0 -> clean IPv4 regardless of order
  const ssMultiBind = [
    'LISTEN 0 4096 127.0.0.1:8080 0.0.0.0:* users:(("luce_server",pid=1234,fd=5))',
    'LISTEN 0 4096 100.64.0.7%tailscale0:8080 0.0.0.0:* users:(("luce_server",pid=1234,fd=6))',
    'LISTEN 0 4096 [fd7a:115c:a1e0::1234:5678]%tailscale0:8080 [::]:* users:(("luce_server",pid=1234,fd=7))',
  ].join('\n');

  const multiPorts = parseListeningPorts(ssMultiBind);
  assert.equal(multiPorts.length, 3);
  assert.deepEqual(
    multiPorts.map((p) => p.bind),
    ['127.0.0.1', '100.64.0.7', 'fd7a:115c:a1e0::1234:5678'],
  );

  for (const ordered of [multiPorts, [...multiPorts].reverse()]) {
    const ep = resolveListeningEndpoint(8080, ordered, '192.0.2.50');
    assert.equal(ep.bindAddress, '100.64.0.7');
    assert.equal(ep.endpoint, 'http://100.64.0.7:8080');
  }

  // Non-loopback IPv6 still beats loopback IPv4 when no non-loopback IPv4 exists
  const v6AndLoopback = multiPorts.filter((p) => p.bind !== '100.64.0.7');
  const v6Wins = resolveListeningEndpoint(8080, v6AndLoopback, '192.0.2.50');
  assert.equal(v6Wins.bindAddress, 'fd7a:115c:a1e0::1234:5678');
  assert.equal(v6Wins.endpoint, 'http://[fd7a:115c:a1e0::1234:5678]:8080');

  // Defensive bracket + %zone stripping inside normalizeBindAddress & resolveListeningEndpoint directly
  assert.equal(
    normalizeBindAddress('[fd7a:115c:a1e0::1234:5678]%tailscale0'),
    'fd7a:115c:a1e0::1234:5678',
  );
  assert.equal(
    normalizeBindAddress('[[fd7a:115c:a1e0::1234:5678]]'),
    'fd7a:115c:a1e0::1234:5678',
  );
  assert.equal(normalizeBindAddress('[fe80::1%eth0]'), 'fe80::1');

  const rawUnparsedRes = resolveListeningEndpoint(
    8080,
    [
      {
        port: 8080,
        bind: '[fd7a:115c:a1e0::1234:5678]%tailscale0',
        process: 'luce_server',
        pid: 1234,
      },
    ],
    '[[fd7a:115c:a1e0::1234:5678]]',
  );
  assert.equal(rawUnparsedRes.bindAddress, 'fd7a:115c:a1e0::1234:5678');
  assert.equal(rawUnparsedRes.endpoint, 'http://[fd7a:115c:a1e0::1234:5678]:8080');

  const wildcardDoubleBracketHost = resolveListeningEndpoint(
    8080,
    [{ port: 8080, bind: '::', process: 'luce_server', pid: 1234 }],
    '[[fd7a:115c:a1e0::1234:5678]]',
  );
  assert.equal(wildcardDoubleBracketHost.endpoint, 'http://[fd7a:115c:a1e0::1234:5678]:8080');
});

test('Hyperflare distributed TP (--tensor-parallel, --rendezvous, --rank, --hosts) promotes head and scopes follower without false positives on comma lists', () => {
  type DetectFn = (
    cfg: import('../shared/types.ts').NodeConfig,
    httpEngines: import('../shared/types.ts').EngineSnapshot[],
    rawContainers: import('../shared/types.ts').ContainerInfo[],
    gpuProcesses: import('../shared/types.ts').GpuProcess[],
    procMetaByPid: Map<number, { etimesSec: number | null; cmdline: string }>,
    reachableHost: string | null,
  ) => {
    engines: import('../shared/types.ts').EngineSnapshot[];
    role: import('../shared/types.ts').NodeSnapshot['role'];
    clusterGroup: string | null;
    tpSize: number | null;
  };

  const makeCfg = (id: string): import('../shared/types.ts').NodeConfig => ({
    id,
    name: id,
    platform: 'dgx-spark',
    host: id,
    connection: 'ssh',
    enabled: true,
    order: 0,
  });

  const makeHttpHyperflare = (nodeId: string): import('../shared/types.ts').EngineSnapshot => ({
    id: `${nodeId}:8000`,
    nodeId,
    port: 8000,
    endpoint: 'http://192.0.2.11:8000',
    bindAddress: '0.0.0.0',
    via: 'direct',
    backend: 'hyperflare',
    version: null,
    role: 'standalone',
    peerNodeId: null,
    clusterGroup: null,
    tpSize: null,
    status: 'online',
    model: 'Muse-Glimmer-1.5-30B-NVFP4',
    models: ['Muse-Glimmer-1.5-30B-NVFP4'],
    contextLength: 1048576,
    modalities: ['text', 'image'],
    vision: true,
    drafter: true,
    parallelSlots: 64,
    slots: { total: 64, running: 0, waiting: 0, prefilling: null, decoding: 0, idle: 64 },
    decodeTps: 0,
    prefillTps: 0,
    cachedPrefillTps: 0,
    kvCachePct: 0,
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
    promptTokensTotal: 0,
    cachedTokensTotal: 0,
    outputTokensTotal: 0,
    activeRequests: 0,
    deviceMemBytes: null,
    deviceMemPeakBytes: null,
    uptimeSec: null,
    httpReachable: true,
    directHttpReachable: true,
    containerName: null,
  });

  // 1. Head node: `flare run ... --tensor-parallel 2 --rank 0 --rendezvous 10.10.0.1:29800 ...`
  const headCfg = makeCfg('dgx1');
  const headCollector = new DgxCollector(headCfg, new EngineProbe());
  const headDetect = (
    headCollector as unknown as { detectFollowerAndSidecars: DetectFn }
  ).detectFollowerAndSidecars.bind(headCollector);
  const headRes = headDetect(
    headCfg,
    [makeHttpHyperflare('dgx1')],
    [],
    [{ pid: 2419089, name: 'flare', gpuMemMiB: 99866, command: null, gpuIndex: 0 }],
    new Map([
      [
        2419089,
        {
          etimesSec: 3419,
          cmdline:
            '/home/user/.local/bin/flare run sparkarena/Muse-Glimmer-1.5-30B-NVFP4 --tensor-parallel 2 --rank 0 --rendezvous 10.10.0.1:29800 --host 0.0.0.0 --port 8000',
        },
      ],
    ]),
    '192.0.2.11',
  );
  assert.equal(headRes.role, 'head');
  assert.equal(headRes.tpSize, 2);
  assert.equal(headRes.clusterGroup, 'hyperflare:tp2@10.10.0.1');
  assert.equal(headRes.engines[0].role, 'head');
  assert.equal(headRes.engines[0].tpSize, 2);
  assert.equal(headRes.engines[0].clusterGroup, 'hyperflare:tp2@10.10.0.1');
  assert.equal(headRes.engines[0].extra?.masterAddr, '10.10.0.1');
  assert.equal(headRes.engines[0].extra?.worldSize, 2);
  assert.equal(headRes.engines[0].extra?.rank, 0);

  // 2. Follower node: `flare run --rank 1 --rendezvous 10.10.0.1:29800 ...` (no --tensor-parallel flag)
  const followerCfg = makeCfg('dgx2');
  const followerCollector = new DgxCollector(followerCfg, new EngineProbe());
  const followerDetect = (
    followerCollector as unknown as { detectFollowerAndSidecars: DetectFn }
  ).detectFollowerAndSidecars.bind(followerCollector);
  const followerRes = followerDetect(
    followerCfg,
    [],
    [],
    [{ pid: 2767788, name: 'flare', gpuMemMiB: 99866, command: null, gpuIndex: 0 }],
    new Map([
      [
        2767788,
        {
          etimesSec: 3417,
          cmdline:
            '/home/user/.local/bin/flare run --rank 1 --rendezvous 10.10.0.1:29800 --prefix-cache-disk /tmp/cache',
        },
      ],
    ]),
    '192.0.2.12',
  );
  assert.equal(followerRes.role, 'follower');
  assert.equal(followerRes.tpSize, 2);
  assert.equal(followerRes.clusterGroup, 'hyperflare:tp2@10.10.0.1');
  assert.equal(followerRes.engines.length, 1);
  assert.equal(followerRes.engines[0].role, 'follower');
  assert.equal(followerRes.engines[0].peerNodeId, '10.10.0.1');
  assert.equal(followerRes.engines[0].extra?.masterAddr, '10.10.0.1');

  // 3. Comma-separated `--tensor-parallel 1,2` prepare list must NOT falsely promote standalone head
  const commaRes = headDetect(
    headCfg,
    [makeHttpHyperflare('dgx1')],
    [],
    [{ pid: 999, name: 'flare', gpuMemMiB: 32000, command: null, gpuIndex: 0 }],
    new Map([
      [999, { etimesSec: 120, cmdline: 'flare run model --tensor-parallel 1,2 --host 0.0.0.0 --port 8000' }],
    ]),
    '192.0.2.11',
  );
  assert.equal(commaRes.role, 'standalone');
  assert.equal(commaRes.tpSize, null);
  assert.equal(commaRes.engines[0].role, 'standalone');

  // 4. Multi-host `--hosts dgx1,dgx2` promotes head with tpSize=2
  const hostsRes = headDetect(
    headCfg,
    [makeHttpHyperflare('dgx1')],
    [],
    [{ pid: 1000, name: 'flare', gpuMemMiB: 64000, command: null, gpuIndex: 0 }],
    new Map([
      [1000, { etimesSec: 120, cmdline: 'flare run model --hosts dgx1,dgx2 --host 0.0.0.0 --port 8000' }],
    ]),
    '192.0.2.11',
  );
  assert.equal(hostsRes.role, 'head');
  assert.equal(hostsRes.tpSize, 2);
  assert.deepEqual(hostsRes.engines[0].extra?.peers, ['dgx1', 'dgx2']);
});

test('computeRates computes uncached prefill TPS, rejects tiny-dt/stale gaps, and enforces plausibility caps', () => {
  const probe = new EngineProbe();
  type ComputeRatesFn = (
    engineId: string,
    now: number,
    outputTokens: number | null,
    promptTokens: number | null,
    cachedTokens: number | null,
    mtpDrafted: number | null,
    mtpAccepted: number | null,
    cachedMetricSource?: string | null,
    promptIncludesCached?: boolean,
  ) => {
    decodeDeltaTps: number | null;
    prefillDeltaTps: number | null;
    cachedPrefillDeltaTps: number | null;
    mtpRecentAcceptPct: number | null;
  };
  const computeRates = (
    probe as unknown as { computeRates: ComputeRatesFn }
  ).computeRates.bind(probe);

  const t0 = 1_700_000_000_000;

  // 1. 256K prefix-cache hit in 0.3s (dt < 0.5s): must return nulls, NEVER 718k prefill TPS!
  computeRates('e-short', t0, 100, 1_000, 500, null, null, null, true);
  const tinyDt = computeRates(
    'e-short',
    t0 + 300,
    130,
    257_000,
    256_400,
    null,
    null,
    null,
    true,
  );
  assert.equal(tinyDt.decodeDeltaTps, null, 'dt < 0.5s must reject decode rate');
  assert.equal(tinyDt.prefillDeltaTps, null, 'dt < 0.5s must reject prefill rate (no 718k spike)');
  assert.equal(tinyDt.cachedPrefillDeltaTps, null, 'dt < 0.5s must reject cached prefill rate');

  // 2. 256K prefix-cache hit in 2.0s (promptIncludesCached=true): prefill uses UNCACHED delta only
  computeRates('e-cache', t0, 100, 1_000, 500, null, null, null, true);
  const cachedHit = computeRates(
    'e-cache',
    t0 + 2_000,
    220, // +120 output -> 60 tok/s
    257_000, // +256,000 total prompt
    256_400, // +255,900 cached -> only 100 uncached -> 50 tok/s
    null,
    null,
    null,
    true,
  );
  assert.equal(cachedHit.decodeDeltaTps, 60);
  assert.equal(
    cachedHit.prefillDeltaTps,
    50,
    'prefillDeltaTps must use uncached delta (100 / 2s = 50), not raw 256K / 2s',
  );
  assert.equal(cachedHit.cachedPrefillDeltaTps, 127_950);

  // 3. Stale gap (> 30s) returns nulls
  computeRates('e-stale', t0, 100, 1_000, 500, null, null, null, true);
  const stale = computeRates('e-stale', t0 + 35_000, 1_000, 10_000, 2_000, null, null, null, true);
  assert.equal(stale.decodeDeltaTps, null);
  assert.equal(stale.prefillDeltaTps, null);

  // 4. Implausible burst spikes (> MAX_PLAUSIBLE_DECODE_TPS / > MAX_PLAUSIBLE_PREFILL_TPS) rejected to null
  computeRates('e-burst', t0, 0, 0, 0, null, null, null, true);
  const burst = computeRates(
    'e-burst',
    t0 + 1_000,
    MAX_PLAUSIBLE_DECODE_TPS + 1_855.5, // e.g. 4,355.5 > MAX_PLAUSIBLE_DECODE_TPS (2,500)
    MAX_PLAUSIBLE_PREFILL_TPS + 8_148.4, // e.g. 33,148.4 > MAX_PLAUSIBLE_PREFILL_TPS (25,000)
    0,
    null,
    null,
    null,
    true,
  );
  assert.equal(burst.decodeDeltaTps, null, 'implausible decode burst > MAX_PLAUSIBLE_DECODE_TPS must be rejected');
  assert.equal(burst.prefillDeltaTps, null, 'implausible prefill burst > MAX_PLAUSIBLE_PREFILL_TPS must be rejected');

  // 5. promptIncludesCached=false (e.g. Hyperflare): prompt delta is already uncached
  computeRates('e-sep', t0, 0, 100, 0, null, null, null, false);
  const sep = computeRates('e-sep', t0 + 2_000, 80, 500, 10_000, null, null, null, false);
  assert.equal(sep.decodeDeltaTps, 40);
  assert.equal(sep.prefillDeltaTps, 200, 'separate prompt/cached counters must not subtract cached from prompt');
});

test('parseOmlx clamps completion-burst spikes and rejects implausible TPS values', () => {
  const probe = new EngineProbe();
  type ParseOmlxFn = (...args: unknown[]) => import('../shared/types.ts').EngineSnapshot;
  const parseOmlx = (probe as unknown as { parseOmlx: ParseOmlxFn }).parseOmlx.bind(probe);

  const modelsStatus = {
    models: [
      {
        id: 'Qwen3-32B-MLX-4bit',
        loaded: true,
        last_access: 1700000000,
        actual_size: 18_000_000_000,
        model_context_length: 32768,
      },
    ],
  };
  const modelsJson = { data: [{ id: 'Qwen3-32B-MLX-4bit', max_model_len: 32768 }] };
  const health = { status: 'ok', default_model: 'Qwen3-32B-MLX-4bit' };
  const t0 = 1_700_000_000_000;

  // Poll 1: baseline
  parseOmlx(
    'studio-1:omlx:8888',
    'studio-1',
    8888,
    'direct',
    health,
    {
      active_requests: 1,
      waiting_requests: 0,
      total_prompt_tokens: 10_000,
      total_cached_tokens: 4_000,
      total_completion_tokens: 1_000,
      avg_generation_tps: 48.5,
      avg_prefill_tps: 320.0,
      loaded_models: ['Qwen3-32B-MLX-4bit'],
    },
    modelsStatus,
    modelsJson,
    null,
    t0,
  );

  // Poll 2 (2.0s later): massive completion burst (+118,216 completion tokens -> 59,108 tok/s raw)
  // and 256K cached prompt hit (+256,000 prompt, +255,600 cached -> 200 tok/s uncached)
  const burstSnap = parseOmlx(
    'studio-1:omlx:8888',
    'studio-1',
    8888,
    'direct',
    health,
    {
      active_requests: 1,
      waiting_requests: 0,
      total_prompt_tokens: 266_000,
      total_cached_tokens: 259_600,
      total_completion_tokens: 119_216,
      avg_generation_tps: 48.5,
      avg_prefill_tps: 320.0,
      loaded_models: ['Qwen3-32B-MLX-4bit'],
    },
    modelsStatus,
    modelsJson,
    null,
    t0 + 2_000,
  );
  assert.equal(burstSnap.decodeTps, 48.5, 'active oMLX must prefer measured avg_generation_tps over burst delta');
  assert.equal(burstSnap.prefillTps, 200, 'oMLX prefill must use uncached prompt delta (400 / 2s = 200)');

  // Poll 3 (2.0s later): idle completion flush (+600 completion tokens -> 300 tok/s > 2x avg 48.5)
  const idleBurstSnap = parseOmlx(
    'studio-1:omlx:8888',
    'studio-1',
    8888,
    'direct',
    health,
    {
      active_requests: 0,
      waiting_requests: 0,
      total_prompt_tokens: 266_000,
      total_cached_tokens: 259_600,
      total_completion_tokens: 119_816,
      avg_generation_tps: 48.5,
      avg_prefill_tps: 320.0,
      loaded_models: ['Qwen3-32B-MLX-4bit'],
    },
    modelsStatus,
    modelsJson,
    null,
    t0 + 4_000,
  );
  assert.equal(
    idleBurstSnap.decodeTps,
    48.5,
    'idle completion burst > 2x avg_generation_tps must clamp to avg_generation_tps',
  );

  // Poll 4: bogus server-reported avg_generation_tps (59,108) & avg_prefill_tps (718,174) are rejected
  const bogusAvgSnap = parseOmlx(
    'studio-1:omlx:8889',
    'studio-1',
    8889,
    'direct',
    health,
    {
      active_requests: 1,
      waiting_requests: 0,
      total_prompt_tokens: 1000,
      total_cached_tokens: 0,
      total_completion_tokens: 100,
      avg_generation_tps: 59_108,
      avg_prefill_tps: 718_174,
      loaded_models: ['Qwen3-32B-MLX-4bit'],
    },
    modelsStatus,
    modelsJson,
    null,
    t0,
  );
  assert.equal(
    bogusAvgSnap.decodeTps,
    null,
    `implausible avg_generation_tps > ${MAX_PLAUSIBLE_DECODE_TPS} must be rejected`,
  );
  assert.equal(
    bogusAvgSnap.prefillTps,
    null,
    `implausible avg_prefill_tps > ${MAX_PLAUSIBLE_PREFILL_TPS} must be rejected`,
  );
});

test('parseTensorFold prefers per-step scheduler_tokens_total for live rates, preserves cumulative generation/prompt totals, and clamps idle completion bursts', () => {
  const probe = new EngineProbe();
  type ParseTensorFoldFn = (
    engineId: string,
    nodeId: string,
    port: number,
    via: 'direct' | 'ssh-tunnel' | 'process',
    health: Record<string, unknown> | null,
    modelsJson: Record<string, unknown> | null,
    prom: ReturnType<typeof parsePrometheusText> | null,
    containerName: string | null,
    now: number,
  ) => import('../shared/types.ts').EngineSnapshot;
  const parseTensorFold = (
    probe as unknown as { parseTensorFold: ParseTensorFoldFn }
  ).parseTensorFold.bind(probe);

  const health = { status: 'ok', version: '1.3.2', model: 'DeepSeek-V3.1-FP8' };
  const modelsJson = {
    data: [{ id: 'DeepSeek-V3.1-FP8', max_model_len: 131072 }],
  };
  const t0 = 1_700_000_000_000;

  // Poll 1: baseline with both completion-burst counters and per-step scheduler_tokens_total
  const prom1 = parsePrometheusText(`
tensorfold:requests_running 1
tensorfold:generation_tokens_total 50000
tensorfold:prompt_tokens_total 100000
tensorfold:prompt_tokens_cached_total 80000
tensorfold:scheduler_tokens_total{mode="decode"} 60000
tensorfold:scheduler_tokens_total{mode="prefill_compute"} 20000
tensorfold:scheduler_tokens_total{mode="prefill_cache"} 80000
`);
  parseTensorFold('dgx3:tensorfold:8888', 'dgx3', 8888, 'direct', health, modelsJson, prom1, null, t0);

  // Poll 2 (2.5s later): 11k-token reasoning request completes -> generation_tokens_total jumps +11,000
  // (would be 4,400 tok/s if used for rates!), while scheduler_tokens_total advances +200 decode (80 tok/s),
  // +500 prefill_compute (200 tok/s), and +10,000 prefill_cache (4,000 tok/s).
  const prom2 = parsePrometheusText(`
tensorfold:requests_running 0
tensorfold:generation_tokens_total 61000
tensorfold:prompt_tokens_total 110500
tensorfold:prompt_tokens_cached_total 90000
tensorfold:scheduler_tokens_total{mode="decode"} 60200
tensorfold:scheduler_tokens_total{mode="prefill_compute"} 20500
tensorfold:scheduler_tokens_total{mode="prefill_cache"} 90000
`);
  const snap2 = parseTensorFold(
    'dgx3:tensorfold:8888',
    'dgx3',
    8888,
    'direct',
    health,
    modelsJson,
    prom2,
    null,
    t0 + 2_500,
  );
  assert.equal(snap2.decodeTps, 80, 'decodeTps must come from scheduler_tokens_total{mode="decode"} (+200 / 2.5s = 80), not +11,000 completion burst');
  assert.equal(snap2.prefillTps, 200, 'prefillTps must come from scheduler_tokens_total{mode="prefill_compute"} (+500 / 2.5s = 200) without subtracting prefill_cache');
  assert.equal(snap2.cachedPrefillTps, 4000, 'cachedPrefillTps must come from scheduler_tokens_total{mode="prefill_cache"} (+10,000 / 2.5s = 4000)');
  assert.equal(snap2.outputTokensTotal, 61000, 'outputTokensTotal must continue tracking generation_tokens_total for continuous TokenStore baselines');
  assert.equal(snap2.promptTokensTotal, 110500, 'promptTokensTotal must continue tracking prompt_tokens_total');
  assert.equal(snap2.cachedTokensTotal, 90000, 'cachedTokensTotal must continue tracking prompt_tokens_cached_total');
  assert.equal(snap2.promptIncludesCached, true);

  // Fallback path (older build without scheduler_tokens_total): idle completion tick (requests_running === 0)
  // must clamp completion-only generation_tokens_total jump (+4,000 in 2.5s = 1,600 tok/s) to 0.
  const promLegacy1 = parsePrometheusText(`
tensorfold:requests_running 1
tensorfold:generation_tokens_total 10000
tensorfold:prompt_tokens_total 20000
tensorfold:prompt_tokens_cached_total 15000
`);
  parseTensorFold('dgx3:tensorfold:8889', 'dgx3', 8889, 'direct', health, modelsJson, promLegacy1, null, t0);

  const promLegacy2 = parsePrometheusText(`
tensorfold:requests_running 0
tensorfold:generation_tokens_total 14000
tensorfold:prompt_tokens_total 20000
tensorfold:prompt_tokens_cached_total 15000
`);
  const legacyIdleSnap = parseTensorFold(
    'dgx3:tensorfold:8889',
    'dgx3',
    8889,
    'direct',
    health,
    modelsJson,
    promLegacy2,
    null,
    t0 + 2_500,
  );
  assert.equal(
    legacyIdleSnap.decodeTps,
    0,
    'idle completion tick without scheduler_tokens_total must clamp completion-only decodeDeltaTps to 0',
  );
  assert.equal(legacyIdleSnap.outputTokensTotal, 14000);
});

test('parseTensorFold maps mobile /metrics fields for iOS Metal and Android Vulkan', () => {
  const probe = new EngineProbe();
  type ParseTensorFoldFn = (
    engineId: string,
    nodeId: string,
    port: number,
    via: 'direct' | 'ssh-tunnel' | 'process',
    health: Record<string, unknown> | null,
    modelsJson: Record<string, unknown> | null,
    prom: ReturnType<typeof parsePrometheusText> | null,
    containerName: string | null,
    now: number,
  ) => import('../shared/types.ts').EngineSnapshot;
  const parseTensorFold = (
    probe as unknown as { parseTensorFold: ParseTensorFoldFn }
  ).parseTensorFold.bind(probe);

  const modelsJson = {
    data: [{ id: 'qwen4-35b-a3b', max_model_len: 16384 }],
  };
  const now = 1_700_000_010_000;

  const iosProm = parsePrometheusText(`
tensorfold:up 1
tensorfold:model_loaded 1
tensorfold:model_info{model="qwen4-35b-a3b",backend="localfrontier-ios"} 1
tensorfold:lanes 1
tensorfold:requests_running 0
tensorfold:requests_waiting 0
tensorfold:generation_tokens_total 512
tensorfold:prompt_tokens_total 2048
tensorfold:last_decode_tokens_per_second 31.46
tensorfold:last_prefill_tokens_per_second 142.84
tensorfold:uptime_seconds 42.1
tensorfold:device_memory_bytes 4000000000
tensorfold:device_memory_peak_bytes 4500000000
tensorfold:memory_available_bytes 1500000000
tensorfold:thermal_state 1
`);
  const iosSnap = parseTensorFold(
    'mobile-ios-1:tensorfold:8080',
    'mobile-ios-1',
    8080,
    'direct',
    { status: 'ok', model: 'qwen4-35b-a3b' },
    modelsJson,
    iosProm,
    null,
    now,
  );
  assert.equal(iosSnap.uptimeSec, 42.1);
  assert.equal(iosSnap.deviceMemBytes, 4000000000);
  assert.equal(iosSnap.deviceMemPeakBytes, 4500000000);
  assert.equal(iosSnap.extra?.backendLabel, 'localfrontier-ios');
  assert.equal(iosSnap.extra?.lastDecodeTps, 31.5);
  assert.equal(iosSnap.extra?.lastPrefillTps, 142.8);
  assert.equal(iosSnap.extra?.thermalState, 1);
  assert.equal(iosSnap.extra?.thermalStateLabel, 'Fair');
  assert.equal(iosSnap.extra?.memoryAvailableBytes, 1500000000);

  const iosSerious = parseTensorFold(
    'mobile-ios-2:tensorfold:8080',
    'mobile-ios-2',
    8080,
    'direct',
    { status: 'ok', model: 'qwen4-35b-a3b' },
    modelsJson,
    parsePrometheusText(`
tensorfold:model_info{model="qwen4-35b-a3b",backend="localfrontier-ios"} 1
tensorfold:thermal_state 2
`),
    null,
    now,
  );
  assert.equal(iosSerious.extra?.thermalStateLabel, 'Serious');

  const iosCritical = parseTensorFold(
    'mobile-ios-3:tensorfold:8080',
    'mobile-ios-3',
    8080,
    'direct',
    { status: 'ok', model: 'qwen4-35b-a3b' },
    modelsJson,
    parsePrometheusText(`
tensorfold:model_info{model="qwen4-35b-a3b",backend="localfrontier-ios"} 1
tensorfold:thermal_state 3
`),
    null,
    now,
  );
  assert.equal(iosCritical.extra?.thermalStateLabel, 'Critical');

  const androidProm = parsePrometheusText(`
tensorfold:up 1
tensorfold:model_loaded 1
tensorfold:model_info{model="qwen4-35b-a3b",backend="localfrontier-android"} 1
tensorfold:lanes 1
tensorfold:requests_running 0
tensorfold:requests_waiting 0
tensorfold:generation_tokens_total 256
tensorfold:last_decode_tokens_per_second 19.74
tensorfold:uptime_seconds 120.5
tensorfold:memory_available_bytes 2500000000
tensorfold:thermal_state 3
`);
  const androidSnap = parseTensorFold(
    'mobile-android-1:tensorfold:8765',
    'mobile-android-1',
    8765,
    'direct',
    { status: 'ok', service: 'TensorFold Connect' },
    null,
    androidProm,
    null,
    now,
  );
  assert.equal(androidSnap.model, 'qwen4-35b-a3b');
  assert.equal(androidSnap.uptimeSec, 120.5);
  assert.equal(androidSnap.deviceMemBytes, null);
  assert.equal(androidSnap.deviceMemPeakBytes, null);
  assert.equal(androidSnap.extra?.backendLabel, 'localfrontier-android');
  assert.equal(androidSnap.extra?.lastDecodeTps, 19.7);
  assert.equal(androidSnap.extra?.lastPrefillTps, undefined);
  assert.equal(androidSnap.extra?.thermalState, 3);
  assert.equal(androidSnap.extra?.thermalStateLabel, 'Severe');
  assert.equal(androidSnap.extra?.memoryAvailableBytes, 2500000000);

  const androidStates: Array<[number, string]> = [
    [0, 'Nominal'],
    [1, 'Light'],
    [2, 'Moderate'],
  ];
  for (const [level, label] of androidStates) {
    const snap = parseTensorFold(
      `mobile-android-t${level}:tensorfold:8765`,
      `mobile-android-t${level}`,
      8765,
      'direct',
      { status: 'ok' },
      modelsJson,
      parsePrometheusText(`
tensorfold:model_info{model="qwen4-35b-a3b",backend="localfrontier-android"} 1
tensorfold:thermal_state ${level}
`),
      null,
      now,
    );
    assert.equal(snap.extra?.thermalState, level);
    assert.equal(snap.extra?.thermalStateLabel, label);
  }

  // Boundary guards: reject negative or implausible mobile /metrics values
  const invalidSnap = parseTensorFold(
    'mobile-invalid-1:tensorfold:8080',
    'mobile-invalid-1',
    8080,
    'direct',
    { status: 'ok', model: 'qwen4-35b-a3b' },
    modelsJson,
    parsePrometheusText(`
tensorfold:model_info{model="qwen4-35b-a3b",backend="localfrontier-ios"} 1
tensorfold:uptime_seconds -5
tensorfold:thermal_state -1
tensorfold:memory_available_bytes -1024
tensorfold:last_decode_tokens_per_second 0
tensorfold:last_prefill_tokens_per_second 999999999
`),
    null,
    now,
  );
  assert.equal(invalidSnap.uptimeSec, null);
  assert.equal(invalidSnap.extra?.thermalState, undefined);
  assert.equal(invalidSnap.extra?.thermalStateLabel, undefined);
  assert.equal(invalidSnap.extra?.memoryAvailableBytes, undefined);
  assert.equal(invalidSnap.extra?.lastDecodeTps, undefined);
  assert.equal(invalidSnap.extra?.lastPrefillTps, undefined);

  // model_loaded=0 reports empty residentModels while preserving catalog models,
  // and positive model_info series is preferred over an inactive 0-valued series.
  const unloadedSnap = parseTensorFold(
    'mobile-ios-unloaded:tensorfold:8080',
    'mobile-ios-unloaded',
    8080,
    'direct',
    { status: 'ok' },
    modelsJson,
    parsePrometheusText(`
tensorfold:up 1
tensorfold:model_loaded 0
tensorfold:model_info{model="stale-model",backend="localfrontier-ios"} 0
tensorfold:model_info{model="qwen4-35b-a3b",backend="localfrontier-ios"} 1
tensorfold:memory_available_bytes 0
`),
    null,
    now,
  );
  assert.deepEqual(unloadedSnap.models, ['qwen4-35b-a3b']);
  assert.deepEqual(unloadedSnap.residentModels, []);
  assert.equal(unloadedSnap.extra?.memoryAvailableBytes, 0);

  const positiveSeriesSnap = parseTensorFold(
    'mobile-ios-series:tensorfold:8080',
    'mobile-ios-series',
    8080,
    'direct',
    { status: 'ok' },
    null,
    parsePrometheusText(`
tensorfold:model_loaded 1
tensorfold:model_info{model="inactive-model",backend="vulkan"} 0
tensorfold:model_info{model="active-model",backend="metal"} 1
tensorfold:thermal_state 1
`),
    null,
    now,
  );
  assert.equal(positiveSeriesSnap.model, 'active-model');
  assert.deepEqual(positiveSeriesSnap.residentModels, ['active-model']);
  assert.equal(positiveSeriesSnap.extra?.backendLabel, 'metal');
  assert.equal(positiveSeriesSnap.extra?.thermalStateLabel, 'Fair');

  // Empty/whitespace model_info labels fall back cleanly to health.backend / "tensorfold"
  const emptyBackendWithHealth = parseTensorFold(
    'mobile-empty-backend-1:tensorfold:8080',
    'mobile-empty-backend-1',
    8080,
    'direct',
    { status: 'ok', backend: 'vulkan' },
    modelsJson,
    parsePrometheusText(`
tensorfold:model_info{model="  ",backend=""} 1
tensorfold:thermal_state 3
`),
    null,
    now,
  );
  assert.equal(emptyBackendWithHealth.model, 'qwen4-35b-a3b');
  assert.equal(emptyBackendWithHealth.extra?.backendLabel, 'vulkan');
  assert.equal(emptyBackendWithHealth.extra?.thermalStateLabel, 'Severe');

  const emptyBackendDefault = parseTensorFold(
    'mobile-empty-backend-2:tensorfold:8080',
    'mobile-empty-backend-2',
    8080,
    'direct',
    { status: 'ok' },
    null,
    parsePrometheusText(`
tensorfold:model_info{model="  ",backend="   "} 1
`),
    null,
    now,
  );
  assert.equal(emptyBackendDefault.model, null);
  assert.equal(emptyBackendDefault.extra?.backendLabel, 'tensorfold');

  // Android thermal levels 4..6 and generic thermal fallback labels 0..6
  const androidHighStates: Array<[number, string]> = [
    [4, 'Critical'],
    [5, 'Emergency'],
    [6, 'Shutdown'],
  ];
  for (const [level, label] of androidHighStates) {
    const snap = parseTensorFold(
      `mobile-android-hi-${level}:tensorfold:8765`,
      `mobile-android-hi-${level}`,
      8765,
      'direct',
      { status: 'ok' },
      modelsJson,
      parsePrometheusText(`
tensorfold:model_info{model="qwen4-35b-a3b",backend="vulkan"} 1
tensorfold:thermal_state ${level}
`),
      null,
      now,
    );
    assert.equal(snap.extra?.thermalState, level);
    assert.equal(snap.extra?.thermalStateLabel, label);
  }

  const genericStates: Array<[number, string]> = [
    [0, 'Nominal'],
    [1, 'Light'],
    [2, 'Moderate'],
    [3, 'Serious'],
    [4, 'Critical'],
    [6, 'Critical'],
  ];
  for (const [level, label] of genericStates) {
    const snap = parseTensorFold(
      `mobile-generic-t${level}:tensorfold:8080`,
      `mobile-generic-t${level}`,
      8080,
      'direct',
      { status: 'ok' },
      modelsJson,
      parsePrometheusText(`
tensorfold:model_info{model="qwen4-35b-a3b",backend="cuda"} 1
tensorfold:thermal_state ${level}
`),
      null,
      now,
    );
    assert.equal(snap.extra?.thermalState, level);
    assert.equal(snap.extra?.thermalStateLabel, label);
  }

  // Out-of-range (> 6) thermal_state and NaN/+Inf/-Inf Prometheus values are rejected
  for (const bogusThermal of [7, 999999]) {
    const outOfRangeSnap = parseTensorFold(
      `mobile-thermal-oor-${bogusThermal}:tensorfold:8080`,
      `mobile-thermal-oor-${bogusThermal}`,
      8080,
      'direct',
      { status: 'ok', model: 'qwen4-35b-a3b' },
      modelsJson,
      parsePrometheusText(`
tensorfold:model_info{model="qwen4-35b-a3b",backend="localfrontier-ios"} 1
tensorfold:thermal_state ${bogusThermal}
`),
      null,
      now,
    );
    assert.equal(outOfRangeSnap.extra?.thermalState, undefined);
    assert.equal(outOfRangeSnap.extra?.thermalStateLabel, undefined);
  }

  const nonFiniteSnap = parseTensorFold(
    'mobile-nonfinite-1:tensorfold:8080',
    'mobile-nonfinite-1',
    8080,
    'direct',
    { status: 'ok', model: 'qwen4-35b-a3b' },
    modelsJson,
    parsePrometheusText(`
tensorfold:model_info{model="qwen4-35b-a3b",backend="localfrontier-ios"} 1
tensorfold:uptime_seconds NaN
tensorfold:thermal_state +Inf
tensorfold:memory_available_bytes -Inf
tensorfold:last_decode_tokens_per_second NaN
tensorfold:last_prefill_tokens_per_second +Inf
`),
    null,
    now,
  );
  assert.equal(nonFiniteSnap.uptimeSec, null);
  assert.equal(nonFiniteSnap.extra?.thermalState, undefined);
  assert.equal(nonFiniteSnap.extra?.thermalStateLabel, undefined);
  assert.equal(nonFiniteSnap.extra?.memoryAvailableBytes, undefined);
  assert.equal(nonFiniteSnap.extra?.lastDecodeTps, undefined);
  assert.equal(nonFiniteSnap.extra?.lastPrefillTps, undefined);
});

test('llama.cpp /slots fallback computes live TPS, KV-cache, context length, prefill/decode slots, and monotonic tokens when --metrics is disabled (501), while keeping Prometheus /metrics authoritative when enabled', async (t) => {
  const probe = new EngineProbe();
  const node: import('../shared/types.ts').NodeConfig = {
    id: 'studio-2',
    name: 'Mac Studio 2',
    platform: 'apple-silicon',
    host: '127.0.0.1',
    connection: 'local',
    enabled: true,
    order: 0,
  };

  let now = 1_700_000_000_000;
  t.mock.method(Date, 'now', () => now);

  let metricsResponse: () => Response = () =>
    new Response(
      JSON.stringify({
        error: {
          code: 501,
          message: 'This server does not support metrics endpoint. Start it with `--metrics`',
          type: 'not_supported_error',
        },
      }),
      { status: 501, headers: { 'content-type': 'application/json' } },
    );
  let slotsPayload: unknown[] = [];

  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const pathname = new URL(url).pathname;
    if (pathname === '/health') {
      return Response.json({ status: 'ok' });
    }
    if (pathname === '/v1/models') {
      return Response.json({
        data: [{ id: 'Qwen3-235B-A22B-Q4_K_M.gguf', owned_by: 'llamacpp' }],
      });
    }
    if (pathname === '/metrics') {
      return metricsResponse();
    }
    if (pathname === '/slots') {
      return Response.json(slotsPayload);
    }
    return new Response('', { status: 404 });
  });

  const poll = async (port = 11499) => {
    const engines = await probe.probeNodeEngines(
      node,
      node.host,
      [{ port, process: 'llama-server', bind: '127.0.0.1', pid: 4242 }],
      [],
    );
    assert.equal(engines.length, 1);
    return engines[0];
  };

  const store = new TokenStore({ readOnly: true });

  // Poll 1: Attaching mid-generation across 4 slots (slot 0 at n_decoded = 62031).
  // Total KV = 62926 + 35000 + 30000 + 25167 = 153093 / (4 * 262144 = 1048576) = 14.6%
  slotsPayload = [
    {
      id: 0,
      n_ctx: 262144,
      speculative: true,
      is_processing: true,
      id_task: 301011,
      n_prompt_tokens: 62925,
      n_prompt_tokens_processed: 270,
      n_prompt_tokens_cache: 625,
      next_token: [{ has_next_token: true, n_remain: 200742, n_decoded: 62031 }],
    },
    {
      id: 1,
      n_ctx: 262144,
      speculative: true,
      is_processing: true,
      id_task: 301012,
      n_prompt_tokens: 35000,
      n_prompt_tokens_processed: 200,
      n_prompt_tokens_cache: 800,
      next_token: [{ has_next_token: true, n_remain: 100000, n_decoded: 34000 }],
    },
    {
      id: 2,
      n_ctx: 262144,
      speculative: true,
      is_processing: true,
      id_task: 301013,
      n_prompt_tokens: 30000,
      n_prompt_tokens_processed: 150,
      n_prompt_tokens_cache: 350,
      next_token: [{ has_next_token: true, n_remain: 100000, n_decoded: 29500 }],
    },
    {
      id: 3,
      n_ctx: 262144,
      speculative: true,
      is_processing: true,
      id_task: 301014,
      n_prompt_tokens: 25167,
      n_prompt_tokens_processed: 100,
      n_prompt_tokens_cache: 200,
      next_token: [{ has_next_token: true, n_remain: 100000, n_decoded: 24867 }],
    },
  ];

  const p1 = await poll();
  assert.equal(p1.backend, 'llama.cpp');
  assert.equal(p1.decodeTps, null, 'Poll 1 must seed cleanly with decodeTps: null (zero spike)');
  assert.equal(p1.prefillTps, null, 'Poll 1 must seed cleanly with prefillTps: null');
  assert.equal(p1.outputTokensTotal, null, 'Poll 1 must not expose seeded tokens before any delta');
  assert.equal(p1.promptTokensTotal, null);
  assert.equal(p1.cachedTokensTotal, null);
  assert.equal(p1.contextLength, 262144);
  assert.equal(p1.kvCachePct, 14.6);
  assert.deepEqual(p1.slots, {
    total: 4,
    running: 4,
    waiting: null,
    prefilling: 0,
    decoding: 4,
    idle: 0,
  });
  assert.equal(p1.drafter, true);
  assert.equal(p1.extra?.speculative, true);
  assert.equal(p1.extra?.telemetrySource, 'slots-fallback');
  store.observeEngine(node.id, node.name, p1);

  // Poll 2 (+2.0s): +325 decoded tokens across 4 slots (+82, +81, +81, +81) -> 162.5 tok/s
  now += 2_000;
  slotsPayload = [
    {
      id: 0,
      n_ctx: 262144,
      speculative: true,
      is_processing: true,
      id_task: 301011,
      n_prompt_tokens: 63007,
      n_prompt_tokens_processed: 270,
      n_prompt_tokens_cache: 625,
      next_token: [{ has_next_token: true, n_remain: 200660, n_decoded: 62113 }],
    },
    {
      id: 1,
      n_ctx: 262144,
      speculative: true,
      is_processing: true,
      id_task: 301012,
      n_prompt_tokens: 35081,
      n_prompt_tokens_processed: 200,
      n_prompt_tokens_cache: 800,
      next_token: [{ has_next_token: true, n_remain: 99919, n_decoded: 34081 }],
    },
    {
      id: 2,
      n_ctx: 262144,
      speculative: true,
      is_processing: true,
      id_task: 301013,
      n_prompt_tokens: 30081,
      n_prompt_tokens_processed: 150,
      n_prompt_tokens_cache: 350,
      next_token: [{ has_next_token: true, n_remain: 99919, n_decoded: 29581 }],
    },
    {
      id: 3,
      n_ctx: 262144,
      speculative: true,
      is_processing: true,
      id_task: 301014,
      n_prompt_tokens: 25248,
      n_prompt_tokens_processed: 100,
      n_prompt_tokens_cache: 200,
      next_token: [{ has_next_token: true, n_remain: 99919, n_decoded: 24948 }],
    },
  ];

  const p2 = await poll();
  assert.equal(p2.decodeTps, 162.5);
  assert.equal(p2.prefillTps, 0);
  assert.equal(p2.outputTokensTotal, 325);
  assert.equal(p2.promptTokensTotal, null);
  assert.equal(p2.cachedTokensTotal, null);
  assert.equal(p2.extra?.telemetrySource, 'slots-fallback');
  store.observeEngine(node.id, node.name, p2);

  // Poll 3 (+2.0s): slot 0 starts brand-new task id_task: 999999 (1200 uncached + 400 cached + 10 decoded),
  // slots 1..3 become idle
  now += 2_000;
  slotsPayload = [
    {
      id: 0,
      n_ctx: 262144,
      speculative: true,
      is_processing: true,
      id_task: 999999,
      n_prompt_tokens: 1610,
      n_prompt_tokens_processed: 1200,
      n_prompt_tokens_cache: 400,
      next_token: [{ has_next_token: true, n_remain: 1000, n_decoded: 10 }],
    },
    { id: 1, n_ctx: 262144, speculative: true, is_processing: false, id_task: -1, n_prompt_tokens: 0 },
    { id: 2, n_ctx: 262144, speculative: true, is_processing: false, id_task: -1, n_prompt_tokens: 0 },
    { id: 3, n_ctx: 262144, speculative: true, is_processing: false, id_task: -1, n_prompt_tokens: 0 },
  ];

  const p3 = await poll();
  assert.equal(p3.prefillTps, 600);
  assert.equal(p3.decodeTps, 5);
  assert.equal(p3.promptTokensTotal, 1600);
  assert.equal(p3.cachedTokensTotal, 400);
  assert.equal(p3.outputTokensTotal, 335);
  assert.equal(p3.promptIncludesCached, true);
  assert.deepEqual(p3.slots, {
    total: 4,
    running: 1,
    waiting: null,
    prefilling: 0,
    decoding: 1,
    idle: 3,
  });
  store.observeEngine(node.id, node.name, p3);

  // Poll 4 (+2.0s): slot 1 starts prefilling (decoded === 0) while slot 0 is idle -> slots.prefilling === 1
  now += 2_000;
  slotsPayload = [
    { id: 0, n_ctx: 262144, speculative: true, is_processing: false, id_task: -1, n_prompt_tokens: 1610 },
    {
      id: 1,
      n_ctx: 262144,
      speculative: true,
      is_processing: true,
      id_task: 1000000,
      n_prompt_tokens: 1000,
      n_prompt_tokens_processed: 800,
      n_prompt_tokens_cache: 200,
      next_token: [{ has_next_token: true, n_remain: 1000, n_decoded: 0 }],
    },
    { id: 2, n_ctx: 262144, speculative: true, is_processing: false, id_task: -1, n_prompt_tokens: 0 },
    { id: 3, n_ctx: 262144, speculative: true, is_processing: false, id_task: -1, n_prompt_tokens: 0 },
  ];

  const p4 = await poll();
  assert.deepEqual(p4.slots, {
    total: 4,
    running: 1,
    waiting: null,
    prefilling: 1,
    decoding: 0,
    idle: 3,
  });
  assert.equal(p4.prefillTps, 400);
  assert.equal(p4.decodeTps, 0);
  assert.equal(p4.promptTokensTotal, 2600);
  assert.equal(p4.cachedTokensTotal, 600);
  assert.equal(p4.outputTokensTotal, 335);
  store.observeEngine(node.id, node.name, p4);

  // Poll 5 (+2.0s): all slots idle -> TPS drops to 0 while cumulative totals stay monotonic
  now += 2_000;
  slotsPayload = [
    { id: 0, n_ctx: 262144, speculative: true, is_processing: false, id_task: -1, n_prompt_tokens: 0 },
    { id: 1, n_ctx: 262144, speculative: true, is_processing: false, id_task: -1, n_prompt_tokens: 0 },
    { id: 2, n_ctx: 262144, speculative: true, is_processing: false, id_task: -1, n_prompt_tokens: 0 },
    { id: 3, n_ctx: 262144, speculative: true, is_processing: false, id_task: -1, n_prompt_tokens: 0 },
  ];
  const p5 = await poll();
  assert.equal(p5.decodeTps, 0);
  assert.equal(p5.prefillTps, 0);
  assert.equal(p5.outputTokensTotal, 335);
  assert.equal(p5.promptTokensTotal, 2600);
  assert.equal(p5.cachedTokensTotal, 600);
  store.observeEngine(node.id, node.name, p5);

  const summary = store.getSummary();
  assert.equal(summary.outputTokens, 335);
  assert.equal(summary.promptTokens, 2600);
  assert.equal(summary.cachedTokens, 600);
  assert.equal(summary.uncachedPromptTokens, 2000);

  // Spike guard: brand-new task with implausible decoded > MAX_PLAUSIBLE_DECODE_TPS * dtSec does not spike
  now += 2_000;
  slotsPayload = [
    {
      id: 0,
      n_ctx: 262144,
      speculative: true,
      is_processing: true,
      id_task: 2000000,
      n_prompt_tokens: 50500,
      n_prompt_tokens_processed: 500,
      n_prompt_tokens_cache: 0,
      next_token: [{ has_next_token: true, n_remain: 1000, n_decoded: 50000 }],
    },
    { id: 1, n_ctx: 262144, speculative: true, is_processing: false, id_task: -1, n_prompt_tokens: 0 },
    { id: 2, n_ctx: 262144, speculative: true, is_processing: false, id_task: -1, n_prompt_tokens: 0 },
    { id: 3, n_ctx: 262144, speculative: true, is_processing: false, id_task: -1, n_prompt_tokens: 0 },
  ];
  const pSpike = await poll();
  assert.equal(pSpike.decodeTps, 0, 'new task with decoded > MAX_PLAUSIBLE_DECODE_TPS * dtSec must not spike');
  assert.equal(pSpike.outputTokensTotal, 335, 'implausible new-task decoded count must not inflate cumulative output');

  // Verify Prometheus /metrics takes precedence when --metrics IS enabled (separate port 11500),
  // while still enriching contextLength, kvCachePct, prefilling/decoding, and speculative from /slots
  let promPred = 1000;
  let promPrompt = 4000;
  metricsResponse = () =>
    new Response(
      [
        '# TYPE llamacpp:requests_processing gauge',
        'llamacpp:requests_processing 2',
        '# TYPE llamacpp:requests_deferred gauge',
        'llamacpp:requests_deferred 1',
        '# TYPE llamacpp:tokens_predicted_total counter',
        `llamacpp:tokens_predicted_total ${promPred}`,
        '# TYPE llamacpp:prompt_tokens_total counter',
        `llamacpp:prompt_tokens_total ${promPrompt}`,
        '# TYPE llamacpp:predicted_tokens_seconds gauge',
        'llamacpp:predicted_tokens_seconds 88.4',
        '# TYPE llamacpp:prompt_tokens_seconds gauge',
        'llamacpp:prompt_tokens_seconds 720.5',
      ].join('\n'),
      { status: 200, headers: { 'content-type': 'text/plain; version=0.0.4' } },
    );

  slotsPayload = [
    {
      id: 0,
      n_ctx: 262144,
      speculative: true,
      is_processing: true,
      id_task: 5001,
      n_prompt_tokens: 131072,
      n_prompt_tokens_processed: 1000,
      n_prompt_tokens_cache: 0,
      next_token: [{ has_next_token: true, n_remain: 1000, n_decoded: 0 }],
    },
    {
      id: 1,
      n_ctx: 262144,
      speculative: false,
      is_processing: true,
      id_task: 5002,
      n_prompt_tokens: 131072,
      n_prompt_tokens_processed: 1000,
      n_prompt_tokens_cache: 0,
      next_token: [{ has_next_token: true, n_remain: 1000, n_decoded: 500 }],
    },
  ];

  const prom1 = await poll(11500);
  assert.equal(prom1.backend, 'llama.cpp');
  assert.equal(prom1.decodeTps, 88.4, 'Prometheus predicted_tokens_seconds must be used on Poll 1');
  assert.equal(prom1.prefillTps, 720.5, 'Prometheus prompt_tokens_seconds must be used on Poll 1');
  assert.equal(prom1.outputTokensTotal, 1000);
  assert.equal(prom1.promptTokensTotal, 4000);
  assert.equal(prom1.extra?.telemetrySource, undefined, 'Prometheus mode must not set telemetrySource=slots-fallback');
  assert.equal(prom1.contextLength, 262144, '/slots still enriches contextLength when --metrics is enabled');
  assert.equal(prom1.kvCachePct, 50, '/slots still enriches kvCachePct when missing from /metrics');
  assert.deepEqual(prom1.slots, {
    total: 2,
    running: 2,
    waiting: 1,
    prefilling: 1,
    decoding: 1,
    idle: 0,
  });
  assert.equal(prom1.drafter, true);
  assert.equal(prom1.extra?.speculative, true);

  // Poll 2 (+2.0s) with --metrics enabled: Prometheus counter deltas remain authoritative
  // even if /slots shows different numbers
  now += 2_000;
  promPred = 1150; // +150 / 2s = 75.0 tok/s
  promPrompt = 4800; // +800 / 2s = 400.0 tok/s
  slotsPayload = [
    {
      id: 0,
      n_ctx: 262144,
      speculative: true,
      is_processing: true,
      id_task: 5001,
      n_prompt_tokens: 131072,
      n_prompt_tokens_processed: 1000,
      n_prompt_tokens_cache: 0,
      next_token: [{ has_next_token: true, n_remain: 1000, n_decoded: 999 }],
    },
    {
      id: 1,
      n_ctx: 262144,
      speculative: false,
      is_processing: true,
      id_task: 5002,
      n_prompt_tokens: 131072,
      n_prompt_tokens_processed: 1000,
      n_prompt_tokens_cache: 0,
      next_token: [{ has_next_token: true, n_remain: 1000, n_decoded: 999 }],
    },
  ];
  const prom2 = await poll(11500);
  assert.equal(prom2.decodeTps, 75, 'Prometheus counter delta must remain authoritative over /slots');
  assert.equal(prom2.prefillTps, 400, 'Prometheus prompt counter delta must remain authoritative over /slots');
  assert.equal(prom2.outputTokensTotal, 1150);
  assert.equal(prom2.promptTokensTotal, 4800);
  assert.equal(prom2.extra?.telemetrySource, undefined);

  // Verify removeNode clears llamaSlotState cleanly
  const internal = probe as unknown as {
    llamaSlotState: Map<string, import('../server/collectors/engineProbe.ts').LlamaSlotEndpointState>;
    pruneCaches: (ts: number) => void;
  };
  assert.equal(internal.llamaSlotState.has('studio-2:11499'), true);
  probe.removeNode('studio-2');
  assert.equal(internal.llamaSlotState.has('studio-2:11499'), false);

  // Verify pruneCaches bounds llamaSlotState to 500 freshest entries
  const pruneNow = now + 120_000;
  for (let i = 0; i < 600; i++) {
    internal.llamaSlotState.set(`n:${i}`, {
      lastTs: pruneNow - 10_000 + i,
      slots: new Map(),
      cumulativeOutput: i,
      cumulativeUncachedPrompt: 0,
      cumulativeCachedPrompt: 0,
    });
  }
  internal.pruneCaches(pruneNow);
  assert.equal(internal.llamaSlotState.size, 500);
  assert.equal(internal.llamaSlotState.has('n:99'), false);
  assert.equal(internal.llamaSlotState.has('n:100'), true);
});

test('P1-2: llama.cpp Prometheus -> /slots (+10) -> Prometheus (1010/4000) reconciles overlap without double-counting, while genuine Prometheus restart resets cleanly', async (t) => {
  const probe = new EngineProbe();
  const node: import('../shared/types.ts').NodeConfig = {
    id: 'studio-3',
    name: 'Mac Studio 3',
    platform: 'apple-silicon',
    host: '127.0.0.1',
    connection: 'local',
    enabled: true,
    order: 0,
  };

  let now = 1_700_100_000_000;
  t.mock.method(Date, 'now', () => now);

  let metricsOnline = true;
  let promPred = 1000;
  let promPrompt = 4000;
  let slotDecoded = 500;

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
          id_task: 9001,
          n_prompt_tokens: 4000,
          n_prompt_tokens_processed: 4000,
          n_prompt_tokens_cache: 0,
          next_token: [{ has_next_token: true, n_remain: 500, n_decoded: slotDecoded }],
        },
      ]);
    }
    return new Response('', { status: 404 });
  });

  const poll = async () => {
    const engines = await probe.probeNodeEngines(
      node,
      node.host,
      [{ port: 11510, process: 'llama-server', bind: '127.0.0.1', pid: 4300 }],
      [],
    );
    assert.equal(engines.length, 1);
    return engines[0];
  };

  const store = new TokenStore({ readOnly: true });

  // Poll 1: Prometheus returns 1000 output / 4000 prompt
  const p1 = await poll();
  assert.equal(p1.tokenCounterSource, 'prometheus');
  assert.equal(p1.outputTokensTotal, 1000);
  assert.equal(p1.promptTokensTotal, 4000);
  store.observeEngine(node.id, node.name, p1);
  assert.equal(store.getSummary().outputTokens, 1000);
  assert.equal(store.getSummary().promptTokens, 4000);

  // Poll 2 & 3: /metrics drops out; two /slots-only polls advance +10 output
  metricsOnline = false;
  now += 2_000;
  const s1 = await poll();
  assert.equal(s1.tokenCounterSource, 'slots');
  assert.equal(s1.outputTokensTotal, null, 'first /slots poll seeds baseline only');
  store.observeEngine(node.id, node.name, s1);

  now += 2_000;
  slotDecoded = 510; // +10 output
  const s2 = await poll();
  assert.equal(s2.tokenCounterSource, 'slots');
  assert.equal(s2.outputTokensTotal, 10);
  store.observeEngine(node.id, node.name, s2);
  assert.equal(store.getSummary().outputTokens, 1010);
  assert.equal(store.getSummary().promptTokens, 4000);

  // Poll 4: Prometheus resumes at 1010 output / 4000 prompt -> MUST stay 1010/4000 (NOT 2010/8000!)
  metricsOnline = true;
  now += 2_000;
  promPred = 1010;
  promPrompt = 4000;
  const p2 = await poll();
  assert.equal(p2.tokenCounterSource, 'prometheus');
  assert.equal(p2.outputTokensTotal, 1010);
  assert.equal(p2.promptTokensTotal, 4000);
  store.observeEngine(node.id, node.name, p2);
  assert.equal(store.getSummary().outputTokens, 1010, 'returning to Prometheus must not double-count /slots overlap');
  assert.equal(store.getSummary().promptTokens, 4000, 'returning to Prometheus must not reset prompt baseline');

  // Poll 5: Genuine same-source Prometheus restart (50 output / 200 prompt) -> MUST count as restart (+50/+200)
  now += 2_000;
  promPred = 50;
  promPrompt = 200;
  const p3 = await poll();
  store.observeEngine(node.id, node.name, p3);
  assert.equal(store.getSummary().outputTokens, 1060);
  assert.equal(store.getSummary().promptTokens, 4200);
});

test('P1-3: TensorFold generation dropout never substitutes scheduler counters and scheduler dropout -> return re-seeds live TPS without spurious spike', () => {
  const probe = new EngineProbe();
  const parseTensorFold = (
    probe as unknown as {
      parseTensorFold: (
        engineId: string,
        nodeId: string,
        port: number,
        via: 'direct' | 'ssh-tunnel' | 'process',
        health: Record<string, unknown> | null,
        modelsJson: Record<string, unknown> | null,
        prom: ReturnType<typeof parsePrometheusText> | null,
        containerName: string | null,
        now: number,
      ) => import('../shared/types.ts').EngineSnapshot;
    }
  ).parseTensorFold.bind(probe);

  const health = { status: 'ok', model: 'DeepSeek-V3.1-FP8', max_batch_size: 4 };
  const modelsJson = { data: [{ id: 'DeepSeek-V3.1-FP8', context_length: 131072 }] };
  const store = new TokenStore({ readOnly: true });
  const t0 = 1_700_200_000_000;

  // Scenario A: generation 1000 -> absent -> 1000 with scheduler 1500/1510/1520 and prompt fixed at 4000
  const s1 = parseTensorFold(
    'spark-1:tensorfold:8888',
    'spark-1',
    8888,
    'direct',
    health,
    modelsJson,
    parsePrometheusText(`
tensorfold:requests_running 1
tensorfold:generation_tokens_total 1000
tensorfold:prompt_tokens_total 4000
tensorfold:scheduler_tokens_total{mode="decode"} 1500
`),
    null,
    t0,
  );
  assert.equal(s1.outputTokensTotal, 1000);
  assert.equal(s1.promptTokensTotal, 4000);
  assert.equal(s1.tokenCounterSources?.output, 'generation');
  assert.equal(s1.tokenCounterSources?.prompt, 'generation');
  store.observeEngine('spark-1', 'DGX Spark 1', s1);

  const s2 = parseTensorFold(
    'spark-1:tensorfold:8888',
    'spark-1',
    8888,
    'direct',
    health,
    modelsJson,
    parsePrometheusText(`
tensorfold:requests_running 1
tensorfold:prompt_tokens_total 4000
tensorfold:scheduler_tokens_total{mode="decode"} 1510
`),
    null,
    t0 + 2_000,
  );
  assert.equal(s2.outputTokensTotal, null, 'once generation_tokens_total was seen, dropout must emit null rather than scheduler_tokens_total');
  assert.equal(s2.promptTokensTotal, 4000);
  store.observeEngine('spark-1', 'DGX Spark 1', s2);

  const s3 = parseTensorFold(
    'spark-1:tensorfold:8888',
    'spark-1',
    8888,
    'direct',
    health,
    modelsJson,
    parsePrometheusText(`
tensorfold:requests_running 1
tensorfold:generation_tokens_total 1000
tensorfold:prompt_tokens_total 4000
tensorfold:scheduler_tokens_total{mode="decode"} 1520
`),
    null,
    t0 + 4_000,
  );
  assert.equal(s3.outputTokensTotal, 1000);
  assert.equal(s3.promptTokensTotal, 4000);
  store.observeEngine('spark-1', 'DGX Spark 1', s3);

  assert.equal(store.getSummary().outputTokens, 1000, 'generation dropout/return must keep output at 1000 (NOT 2510!)');
  assert.equal(store.getSummary().promptTokens, 4000, 'generation dropout/return must keep prompt at 4000 (NOT 8000!)');

  // Scenario B: scheduler dropout -> return MUST re-seed cleanly with ZERO spurious 265 TPS spike
  const r1 = parseTensorFold(
    'spark-1:tensorfold:8889',
    'spark-1',
    8889,
    'direct',
    health,
    modelsJson,
    parsePrometheusText(`
tensorfold:requests_running 1
tensorfold:generation_tokens_total 1000
tensorfold:prompt_tokens_total 4000
tensorfold:scheduler_tokens_total{mode="decode"} 1500
`),
    null,
    t0,
  );
  assert.equal(r1.decodeTps, null);

  // Poll 2: scheduler drops out (only generation=1000 present)
  const r2 = parseTensorFold(
    'spark-1:tensorfold:8889',
    'spark-1',
    8889,
    'direct',
    health,
    modelsJson,
    parsePrometheusText(`
tensorfold:requests_running 1
tensorfold:generation_tokens_total 1000
tensorfold:prompt_tokens_total 4000
`),
    null,
    t0 + 2_000,
  );
  assert.equal(r2.decodeTps, null, 'switching from scheduler to generation on dropout must re-seed cleanly');

  // Poll 3: scheduler returns at 1530 (+2s later; previously diffed (1530-1000)/2 = 265 TPS!)
  const r3 = parseTensorFold(
    'spark-1:tensorfold:8889',
    'spark-1',
    8889,
    'direct',
    health,
    modelsJson,
    parsePrometheusText(`
tensorfold:requests_running 1
tensorfold:generation_tokens_total 1000
tensorfold:prompt_tokens_total 4000
tensorfold:scheduler_tokens_total{mode="decode"} 1530
`),
    null,
    t0 + 4_000,
  );
  assert.equal(r3.decodeTps, null, 'scheduler return after dropout must re-seed cleanly (ZERO 265 TPS spike!)');

  // Poll 4: normal scheduler progression (+20 in 2s = 10.0 TPS)
  const r4 = parseTensorFold(
    'spark-1:tensorfold:8889',
    'spark-1',
    8889,
    'direct',
    health,
    modelsJson,
    parsePrometheusText(`
tensorfold:requests_running 1
tensorfold:generation_tokens_total 1000
tensorfold:prompt_tokens_total 4000
tensorfold:scheduler_tokens_total{mode="decode"} 1550
`),
    null,
    t0 + 6_000,
  );
  assert.equal(r4.decodeTps, 10);
});

test('R16 P2: EngineProbe emits stable tokenCounterEpochId per /slots epoch, rotates on reset/TTL, and ClusterManager strips it from snapshots', async (t) => {
  const probe = new EngineProbe();
  const node: import('../shared/types.ts').NodeConfig = {
    id: 'studio-r16',
    name: 'Mac Studio R16',
    platform: 'apple-silicon',
    host: '127.0.0.1',
    connection: 'local',
    enabled: true,
    order: 0,
  };

  let now = 1_700_300_000_000;
  t.mock.method(Date, 'now', () => now);
  let decoded = 100;

  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const pathname = new URL(url).pathname;
    if (pathname === '/health') return Response.json({ status: 'ok' });
    if (pathname === '/v1/models') {
      return Response.json({ data: [{ id: 'Qwen3-32B.gguf', owned_by: 'llamacpp' }] });
    }
    if (pathname === '/metrics') {
      return new Response('disabled', { status: 501 });
    }
    if (pathname === '/slots') {
      return Response.json([
        {
          id: 0,
          n_ctx: 65536,
          speculative: false,
          is_processing: true,
          id_task: 42,
          n_prompt_tokens: 512,
          n_prompt_tokens_processed: 512,
          n_prompt_tokens_cache: 0,
          next_token: [{ has_next_token: true, n_remain: 200, n_decoded: decoded }],
        },
      ]);
    }
    return new Response('', { status: 404 });
  });

  const poll = async () => {
    const engines = await probe.probeNodeEngines(
      node,
      node.host,
      [{ port: 11530, process: 'llama-server', bind: '127.0.0.1', pid: 4500 }],
      [],
    );
    assert.equal(engines.length, 1);
    return engines[0];
  };

  const s0 = await poll();
  assert.equal(s0.tokenCounterSource, 'slots');
  assert.equal(s0.outputTokensTotal, null);
  assert.ok(typeof s0.tokenCounterEpochId === 'string' && s0.tokenCounterEpochId.length > 0);

  now += 2_000;
  decoded = 110;
  const s1 = await poll();
  assert.equal(s1.outputTokensTotal, 10);
  assert.equal(s1.tokenCounterEpochId, s0.tokenCounterEpochId, 'same epoch keeps identical tokenCounterEpochId');

  // Resetting slots state rotates tokenCounterEpochId immediately on next seed poll
  probe.resetLlamaSlotState('studio-r16:11530');
  now += 2_000;
  const s2 = await poll();
  assert.ok(typeof s2.tokenCounterEpochId === 'string' && s2.tokenCounterEpochId.length > 0);
  assert.notEqual(s2.tokenCounterEpochId, s0.tokenCounterEpochId, 'resetLlamaSlotState must rotate tokenCounterEpochId');

  // Verify ClusterManager strips tokenCounterEpochId from client-facing snapshots after TokenStore ingestion
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-r16-cm-strip-'));
  try {
    const configPath = path.join(tmpDir, 'nodes.json');
    fs.writeFileSync(
      configPath,
      JSON.stringify({
        pollIntervalMs: 2500,
        nodes: [node],
      }),
    );
    const { ConfigStore } = await import('../server/config.ts');
    const { ClusterManager } = await import('../server/store/clusterManager.ts');
    const cfgStore = new ConfigStore({ filePath: configPath });
    const manager = new ClusterManager(cfgStore, {
      historyFilePath: path.join(tmpDir, 'history.json'),
      tokensFilePath: path.join(tmpDir, 'tokens.json'),
      activityFilePath: path.join(tmpDir, 'activity.json'),
      pricingFilePath: path.join(tmpDir, 'pricing-cache.json'),
    });
    const schedulers = (
      manager as unknown as {
        schedulers: Map<
          string,
          {
            collector: {
              poll: () => Promise<import('../shared/types.ts').NodeSnapshot>;
              getLastSnapshot: () => import('../shared/types.ts').NodeSnapshot;
              updateConfig: (cfg: import('../shared/types.ts').NodeConfig) => void;
              dispose: () => void;
            };
          }
        >;
      }
    ).schedulers;
    const nodeSnap: import('../shared/types.ts').NodeSnapshot = {
      id: node.id,
      name: node.name,
      platform: node.platform,
      host: node.host,
      status: 'online',
      role: 'standalone',
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      lastSeenTs: now,
      sampleSeq: 1,
      observedAt: now,
      stale: false,
      pollLatencyMs: 5,
      error: null,
      uptimeSec: 100,
      staticInfo: {
        hostname: node.host,
        arch: 'arm64',
        os: 'macOS',
        kernel: '24.0',
        cpuModel: 'Apple M3 Ultra',
        cpuCores: 28,
        gpuModel: 'Apple M3 Ultra',
        chipLabel: 'Apple M3 Ultra',
        driverVersion: null,
        cudaVersion: null,
        totalMemoryBytes: 512 * 1024 ** 3,
        lanIp: null,
        tailscaleIp: null,
        ringIp: null,
      },
      gpu: null,
      memory: null,
      cpu: null,
      thermals: null,
      storage: [],
      diskIo: [],
      network: [],
      rdma: [],
      engines: [{ ...s1 }],
      containers: [],
      listeningPorts: [],
      alerts: [],
      unavailable: [],
      recentHistory: [],
    };
    const entry = schedulers.get(node.id);
    assert.ok(entry);
    entry.collector = {
      poll: async () => nodeSnap,
      getLastSnapshot: () => nodeSnap,
      updateConfig: () => {},
      dispose: () => {},
    };

    const clusterSnap = await manager.pollAll();
    const clientJson = JSON.stringify(clusterSnap);
    assert.ok(!clientJson.includes('tokenCounterEpochId'), 'client snapshot JSON must NOT leak tokenCounterEpochId');
    assert.ok(!clientJson.includes(s1.tokenCounterEpochId!), 'client snapshot JSON must NOT leak epoch UUID');
    const outEng = clusterSnap.nodes[0]?.engines[0];
    assert.ok(outEng);
    assert.equal(Object.prototype.hasOwnProperty.call(outEng, 'tokenCounterEpochId'), false);
    assert.equal(clusterSnap.summary.totalOutputTokens, 10, 'TokenStore must still ingest the slots tokens');
    await manager.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('parseMlxServe does not double-subtract cached tokens from uncached mlx_serve:prefill_tokens_total and supports vllm:prompt_tokens_total fallback', () => {
  const probe = new EngineProbe();
  type ParseMlxServeFn = (...args: unknown[]) => import('../shared/types.ts').EngineSnapshot;
  const parseMlxServe = (probe as unknown as { parseMlxServe: ParseMlxServeFn }).parseMlxServe.bind(probe);

  const modelsJson = {
    data: [{ id: 'Qwen3-32B-MLX-4bit', loaded: true, bytes_resident: 18_000_000_000 }],
  };
  const t0 = 1_750_000_000_000;

  // High prefix cache hit (>90%): mlx_serve:prefill_tokens_total is already uncached (+2,000),
  // mlx_serve:prefix_cache_tokens_total advances +20,000, vllm:prompt_tokens_total advances +22,000.
  const p1 = parseMlxServe(
    'studio-1:8080',
    'studio-1',
    8080,
    'direct',
    { status: 'ok' },
    modelsJson,
    parsePrometheusText(`
vllm:prompt_tokens_total 100000
vllm:generation_tokens_total 5000
mlx_serve:prefill_tokens_total 10000
mlx_serve:prefill_tokens_live 0
mlx_serve:prefix_cache_tokens_total 90000
mlx_serve:generation_tokens_live 5000
vllm:num_requests_running 1
`),
    null,
    null,
    null,
    false,
    null,
    t0,
  );
  assert.equal(p1.promptTokensTotal, 100_000);
  assert.equal(p1.cachedTokensTotal, 90_000);
  assert.equal(p1.promptIncludesCached, true);

  const p2 = parseMlxServe(
    'studio-1:8080',
    'studio-1',
    8080,
    'direct',
    { status: 'ok' },
    modelsJson,
    parsePrometheusText(`
vllm:prompt_tokens_total 122000
vllm:generation_tokens_total 5400
mlx_serve:prefill_tokens_total 12000
mlx_serve:prefill_tokens_live 0
mlx_serve:prefix_cache_tokens_total 110000
mlx_serve:generation_tokens_live 5400
vllm:num_requests_running 1
`),
    null,
    null,
    null,
    false,
    null,
    t0 + 2000,
  );
  assert.equal(p2.prefillTps, 1000, 'uncached mlx_serve:prefill_tokens_total (+2000/2s) must yield 1000 tok/s, NOT 0');
  assert.equal(p2.cachedPrefillTps, 10000, 'mlx_serve:prefix_cache_tokens_total (+20000/2s) must yield 10000 tok/s');
  assert.equal(p2.decodeTps, 200);
  assert.equal(p2.promptTokensTotal, 122_000, 'promptTokensTotal stays anchored on inclusive vllm:prompt_tokens_total');
  assert.equal(p2.cachedTokensTotal, 110_000);
  assert.equal(p2.promptIncludesCached, true);

  // If mlx_serve:prefill_tokens_total drops out on a later poll and falls back to vllm:prompt_tokens_total,
  // ratePromptSource switches ("mlx_prefill_live" -> "vllm_prompt") so prefillTps is suppressed (no fake spike).
  const p3 = parseMlxServe(
    'studio-1:8080',
    'studio-1',
    8080,
    'direct',
    { status: 'ok' },
    modelsJson,
    parsePrometheusText(`
vllm:prompt_tokens_total 144000
vllm:generation_tokens_total 5800
mlx_serve:prefix_cache_tokens_total 130000
mlx_serve:generation_tokens_live 5800
vllm:num_requests_running 1
`),
    null,
    null,
    null,
    false,
    null,
    t0 + 4000,
  );
  assert.equal(p3.prefillTps, null, 'source switch from mlx_prefill_live to vllm_prompt must suppress cross-source spike');

  // vllm:prompt_tokens_total-only fallback (no mlx_serve:prefill_tokens_total):
  // computeRates uses promptIncludesCached = true and subtracts cached delta (+20,000) from inclusive prompt (+22,000).
  parseMlxServe(
    'studio-1:8081',
    'studio-1',
    8081,
    'direct',
    { status: 'ok' },
    modelsJson,
    parsePrometheusText(`
vllm:prompt_tokens_total 100000
vllm:generation_tokens_total 5000
mlx_serve:prefix_cache_tokens_total 90000
`),
    null,
    null,
    null,
    false,
    null,
    t0,
  );
  const fb2 = parseMlxServe(
    'studio-1:8081',
    'studio-1',
    8081,
    'direct',
    { status: 'ok' },
    modelsJson,
    parsePrometheusText(`
vllm:prompt_tokens_total 122000
vllm:generation_tokens_total 5400
mlx_serve:prefix_cache_tokens_total 110000
`),
    null,
    null,
    null,
    false,
    null,
    t0 + 2000,
  );
  assert.equal(fb2.prefillTps, 1000, 'vllm:prompt_tokens_total fallback must subtract cached delta (+22000 - +20000) / 2s = 1000');
  assert.equal(fb2.cachedPrefillTps, 10000);
  assert.equal(fb2.decodeTps, 200);
  assert.equal(fb2.promptTokensTotal, 122_000);
  assert.equal(fb2.cachedTokensTotal, 110_000);
});

test('parseSushi does not double-subtract cached tokens from uncached sushi:prefill_tokens_total and supports vllm:prompt_tokens_total fallback', () => {
  const probe = new EngineProbe();
  type ParseSushiFn = (...args: unknown[]) => import('../shared/types.ts').EngineSnapshot;
  const parseSushi = (probe as unknown as { parseSushi: ParseSushiFn }).parseSushi.bind(probe);

  const modelsJson = {
    data: [{ id: 'Qwen3-32B-MLX-4bit', loaded: true, state: 'ready', bytes_resident: 18_000_000_000 }],
  };
  const t0 = 1_750_000_000_000;

  parseSushi(
    'studio-1:sushi:8080',
    'studio-1',
    8080,
    'direct',
    { status: 'ok' },
    200,
    modelsJson,
    parsePrometheusText(`
vllm:prompt_tokens_total 100000
vllm:generation_tokens_total 5000
sushi:prefill_tokens_total 10000
sushi:prefill_tokens_live 0
sushi:prefix_cache_tokens_total 90000
sushi:generation_tokens_live 5000
sushi:requests_prefilling 1
sushi:requests_decoding 0
`),
    null,
    null,
    false,
    null,
    t0,
  );

  const s2 = parseSushi(
    'studio-1:sushi:8080',
    'studio-1',
    8080,
    'direct',
    { status: 'ok' },
    200,
    modelsJson,
    parsePrometheusText(`
vllm:prompt_tokens_total 122000
vllm:generation_tokens_total 5400
sushi:prefill_tokens_total 12000
sushi:prefill_tokens_live 0
sushi:prefix_cache_tokens_total 110000
sushi:generation_tokens_live 5400
sushi:requests_prefilling 1
sushi:requests_decoding 0
`),
    null,
    null,
    false,
    null,
    t0 + 2000,
  );
  assert.equal(s2.prefillTps, 1000, 'uncached sushi:prefill_tokens_total (+2000/2s) must yield 1000 tok/s, NOT 0');
  assert.equal(s2.cachedPrefillTps, 10000, 'sushi:prefix_cache_tokens_total (+20000/2s) must yield 10000 tok/s');
  assert.equal(s2.decodeTps, 200);
  assert.equal(s2.promptTokensTotal, 122_000);
  assert.equal(s2.cachedTokensTotal, 110_000);
  assert.equal(s2.promptIncludesCached, true);

  // vllm:prompt_tokens_total-only fallback (no sushi:prefill_tokens_total)
  parseSushi(
    'studio-1:sushi:8081',
    'studio-1',
    8081,
    'direct',
    { status: 'ok' },
    200,
    modelsJson,
    parsePrometheusText(`
vllm:prompt_tokens_total 100000
vllm:generation_tokens_total 5000
sushi:prefix_cache_tokens_total 90000
`),
    null,
    null,
    false,
    null,
    t0,
  );
  const sfb2 = parseSushi(
    'studio-1:sushi:8081',
    'studio-1',
    8081,
    'direct',
    { status: 'ok' },
    200,
    modelsJson,
    parsePrometheusText(`
vllm:prompt_tokens_total 122000
vllm:generation_tokens_total 5400
sushi:prefix_cache_tokens_total 110000
`),
    null,
    null,
    false,
    null,
    t0 + 2000,
  );
  assert.equal(sfb2.prefillTps, 1000);
  assert.equal(sfb2.cachedPrefillTps, 10000);
  assert.equal(sfb2.decodeTps, 200);
});

test('parseVllm discovers single custom *_prompt_tokens_cached_total metric (e.g. nemochonk_prompt_tokens_cached_total) with strict precedence and dropout safety', () => {
  const probe = new EngineProbe();
  type ParseVllmFn = (...args: unknown[]) => import('../shared/types.ts').EngineSnapshot;
  const parseVllm = (probe as unknown as { parseVllm: ParseVllmFn }).parseVllm.bind(probe);

  const modelsJson = { data: [{ id: 'NemoChonk-Nano' }] };
  const t0 = 1_750_000_000_000;
  const store = new TokenStore({ readOnly: true });

  // Poll 1: baseline with custom nemochonk_prompt_tokens_cached_total (multi-series sum)
  const v1 = parseVllm(
    'dgx4:8888',
    'dgx4',
    8888,
    'direct',
    modelsJson,
    parsePrometheusText(`
vllm:num_requests_running{model_name="NemoChonk-Nano"} 1
vllm:prompt_tokens_total{model_name="NemoChonk-Nano"} 100000
vllm:generation_tokens_total{model_name="NemoChonk-Nano"} 5000
nemochonk_prompt_tokens_cached_total{model_name="NemoChonk-Nano",engine="0"} 50000
nemochonk_prompt_tokens_cached_total{model_name="NemoChonk-Nano",engine="1"} 40000
`),
    null,
    t0,
    'vllm',
  );
  assert.equal(v1.cachedTokensTotal, 90_000);
  assert.equal(v1.extra?.cachedMetricSource, 'nemochonk_prompt_tokens_cached_total');
  assert.equal(v1.prefixCacheHitPct, 90);
  store.observeEngine('dgx4', 'DGX 4', v1);

  // Poll 2 (+2s): prompt +22,000, nemochonk_prompt_tokens_cached_total +20,000 -> prefillTps === 1000, cachedPrefillTps === 10000
  const v2 = parseVllm(
    'dgx4:8888',
    'dgx4',
    8888,
    'direct',
    modelsJson,
    parsePrometheusText(`
vllm:num_requests_running{model_name="NemoChonk-Nano"} 1
vllm:prompt_tokens_total{model_name="NemoChonk-Nano"} 122000
vllm:generation_tokens_total{model_name="NemoChonk-Nano"} 5400
nemochonk_prompt_tokens_cached_total{model_name="NemoChonk-Nano",engine="0"} 60000
nemochonk_prompt_tokens_cached_total{model_name="NemoChonk-Nano",engine="1"} 50000
`),
    null,
    t0 + 2000,
    'vllm',
  );
  assert.equal(v2.prefillTps, 1000, 'prompt (+22000) minus nemochonk cached (+20000) over 2s must yield 1000 tok/s');
  assert.equal(v2.cachedPrefillTps, 10000, 'nemochonk cached (+20000) over 2s must yield 10000 tok/s');
  assert.equal(v2.decodeTps, 200);
  assert.equal(v2.cachedTokensTotal, 110_000);
  assert.equal(v2.extra?.cachedMetricSource, 'nemochonk_prompt_tokens_cached_total');
  assert.deepEqual(v2.currentlyActiveModels, ['NemoChonk-Nano']);
  store.observeEngine('dgx4', 'DGX 4', v2);

  const summary = store.getSummary();
  assert.equal(summary.promptTokens, 122_000);
  assert.equal(summary.cachedTokens, 110_000);
  assert.equal(summary.uncachedPromptTokens, 12_000);

  // Dropout safety: if nemochonk_prompt_tokens_cached_total disappears while legacy prefix_cache_hits_total exists,
  // it must NOT fall back to prefix_cache_hits_total.
  const v3 = parseVllm(
    'dgx4:8888',
    'dgx4',
    8888,
    'direct',
    modelsJson,
    parsePrometheusText(`
vllm:num_requests_running{model_name="NemoChonk-Nano"} 0
vllm:prompt_tokens_total{model_name="NemoChonk-Nano"} 122000
vllm:generation_tokens_total{model_name="NemoChonk-Nano"} 5400
vllm:prefix_cache_hits_total{model_name="NemoChonk-Nano"} 500000
`),
    null,
    t0 + 4000,
    'vllm',
  );
  assert.equal(v3.cachedTokensTotal, null, 'must NOT fall back to prefix_cache_hits_total after custom authoritative counter dropped out');
  assert.equal(v3.extra?.cachedMetricSource, undefined);

  // Strict precedence: standard vllm:prompt_tokens_cached_total always wins when both are present
  const vStd = parseVllm(
    'dgx4:8889',
    'dgx4',
    8889,
    'direct',
    modelsJson,
    parsePrometheusText(`
vllm:prompt_tokens_total{model_name="NemoChonk-Nano"} 100000
vllm:prompt_tokens_cached_total{model_name="NemoChonk-Nano"} 70000
nemochonk_prompt_tokens_cached_total{model_name="NemoChonk-Nano"} 90000
vllm:generation_tokens_total{model_name="NemoChonk-Nano"} 5000
`),
    null,
    t0,
    'vllm',
  );
  assert.equal(vStd.cachedTokensTotal, 70_000);
  assert.equal(vStd.extra?.cachedMetricSource, 'prompt_tokens_cached_total');
});

test('NemoChonk-Engine full /health + /v1/models + /metrics discovery, live TPS, paged KV, MTP, copy-draft, and TokenStore conservation', async (t) => {
  const probe = new EngineProbe();
  const node = {
    id: 'dgx-1',
    name: 'DGX 1',
    platform: 'dgx-spark',
    host: '192.0.2.10',
    connection: 'local',
    enabled: true,
    order: 0,
  } as const;

  let now = 1_750_000_000_000;
  t.mock.method(Date, 'now', () => now);

  let step = 0;
  let upGauge = 1;
  let omitCachedMetric = false;
  let activeSessions = 6;

  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const pathname = new URL(url).pathname;
    if (pathname === '/health') {
      return Response.json({
        status: upGauge === 1 ? 'ok' : 'warming',
        device: 'NVIDIA GB10',
        sm: '12.1',
        vision: true,
        max_slots: 8,
        active_sessions: activeSessions,
        pending_requests: 0,
        max_seq_len: 524288,
        kv_used_tokens: 629760,
        kv_capacity_tokens: 4194304,
        kv_paged: true,
        kv_used_pages: 2460,
        kv_total_pages: 16384,
        prompt_tokens_total: 371541701 + step * 22000,
        cached_tokens_total: 317494013 + step * 20000,
        generation_tokens_total: 8817166 + step * 240,
        prefix_cache_hits: 3756,
        prefix_cache_queries: 4407,
        mtp_drafted_total: 2040114 + step * 200,
        mtp_accepted_total: 1227709 + step * 150,
        copy_draft_accepted_total: 995875 + step * 125,
      });
    }
    if (pathname === '/v1/models') {
      return Response.json({
        object: 'list',
        data: [
          {
            id: 'NemoChonk-Nano',
            object: 'model',
            created: 1750000000,
            owned_by: 'mistralai',
            max_model_len: 524288,
          },
        ],
      });
    }
    if (pathname === '/metrics') {
      const lines = [
        `nemochonk_up ${upGauge}`,
        `vllm:num_requests_running{model_name="NemoChonk-Nano"} ${activeSessions}`,
        `vllm:num_requests_waiting{model_name="NemoChonk-Nano"} 0`,
        `vllm:gpu_cache_usage_perc{model_name="NemoChonk-Nano"} 0.15`,
        `vllm:prompt_tokens_total{model_name="NemoChonk-Nano"} ${371541701 + step * 22000}`,
        `vllm:generation_tokens_total{model_name="NemoChonk-Nano"} ${8817166 + step * 240}`,
        `vllm:prefix_cache_hits_total{model_name="NemoChonk-Nano"} 3756`,
        `vllm:prefix_cache_queries_total{model_name="NemoChonk-Nano"} 4407`,
        ...(omitCachedMetric
          ? []
          : [
              `nemochonk_prompt_tokens_cached_total{model_name="NemoChonk-Nano"} ${317494013 + step * 20000}`,
            ]),
        `nemochonk_mtp_drafted_total{model_name="NemoChonk-Nano"} ${2040114 + step * 200}`,
        `nemochonk_mtp_accepted_total{model_name="NemoChonk-Nano"} ${1227709 + step * 150}`,
        `nemochonk_copy_draft_accepted_total{model_name="NemoChonk-Nano"} ${995875 + step * 125}`,
        `nemochonk_max_model_len{model_name="NemoChonk-Nano"} 524288`,
        `nemochonk_max_slots{model_name="NemoChonk-Nano"} 8`,
      ];
      return new Response(lines.join('\n'), {
        status: 200,
        headers: { 'content-type': 'text/plain; version=0.0.4' },
      });
    }
    return new Response('', { status: 404 });
  });

  const poll = async () => {
    const engines = await probe.probeNodeEngines(
      node,
      node.host,
      [{ port: 8888, process: 'python', bind: '0.0.0.0', pid: 4102 }],
      [],
    );
    assert.equal(engines.length, 1);
    return engines[0];
  };

  const store = new TokenStore({ readOnly: true });

  // Poll 1: baseline snapshot
  const p1 = await poll();
  assert.equal(p1.backend, 'nemochonk');
  assert.equal(p1.status, 'online');
  assert.equal(p1.httpReachable, true);
  assert.equal(p1.model, 'NemoChonk-Nano');
  assert.deepEqual(p1.residentModels, ['NemoChonk-Nano']);
  assert.deepEqual(p1.currentlyActiveModels, ['NemoChonk-Nano']);
  assert.equal(p1.contextLength, 524288);
  assert.equal(p1.parallelSlots, 8);
  assert.equal(p1.activeRequests, 6);
  assert.equal(p1.queuedRequests, 0);
  assert.deepEqual(p1.slots, {
    total: 8,
    running: 6,
    waiting: 0,
    prefilling: null,
    decoding: null,
    idle: 2,
  });
  assert.equal(p1.kvCachePct, 15);
  assert.equal(p1.kvPagesTotal, 16384);
  assert.equal(p1.kvPagesFree, 13924);
  assert.equal(p1.extra?.kvUsedTokens, 629760);
  assert.equal(p1.extra?.kvCapacityTokens, 4194304);
  assert.equal(p1.extra?.kvPaged, true);
  assert.equal(p1.extra?.kvUsedPages, 2460);
  assert.equal(p1.extra?.kvTotalPages, 16384);
  assert.equal(p1.promptTokensTotal, 371541701);
  assert.equal(p1.cachedTokensTotal, 317494013);
  assert.equal(p1.outputTokensTotal, 8817166);
  assert.equal(p1.promptIncludesCached, true);
  assert.equal(p1.extra?.cachedMetricSource, 'nemochonk_prompt_tokens_cached_total');
  assert.equal(p1.prefixCacheHitPct, 85.2);
  assert.equal(p1.drafter, true);
  assert.equal(p1.mtpDraftedTotal, 2040114);
  assert.equal(p1.mtpAcceptedTotal, 1227709);
  assert.equal(p1.mtpAcceptPct, 60.2);
  assert.equal(p1.extra?.copyDraftAcceptedTotal, 995875);
  assert.equal(p1.vision, true);
  assert.equal(p1.extra?.vision, true);
  assert.equal(p1.extra?.device, 'NVIDIA GB10');
  assert.equal(p1.extra?.sm, '12.1');
  assert.ok(p1.modalities.includes('vision'));
  assert.equal(p1.decodeTps, null);
  store.observeEngine('dgx-1', 'DGX 1', p1);

  // Poll 2 (+2s): verify live decode, uncached prefill, cached prefill, and recent MTP delta
  now += 2000;
  step = 1;
  const p2 = await poll();
  assert.equal(p2.backend, 'nemochonk');
  assert.equal(p2.decodeTps, 120, 'output (+240) over 2s must yield 120 tok/s');
  assert.equal(p2.prefillTps, 1000, 'uncached prompt (+22000 - +20000) over 2s must yield 1000 tok/s');
  assert.equal(p2.cachedPrefillTps, 10000, 'cached prompt (+20000) over 2s must yield 10000 tok/s');
  assert.equal(p2.mtpAcceptPct, 75, 'recent MTP delta (+150 / +200) must yield 75%');
  assert.equal(p2.extra?.copyDraftAcceptedTotal, 996000);
  store.observeEngine('dgx-1', 'DGX 1', p2);

  // TokenStore conservation: total prompt === uncached + cached, output exact
  const summary = store.getSummary();
  assert.equal(summary.promptTokens, 371563701);
  assert.equal(summary.cachedTokens, 317514013);
  assert.equal(summary.uncachedPromptTokens, 54049688);
  assert.equal(summary.uncachedPromptTokens + summary.cachedTokens, summary.promptTokens);
  assert.equal(summary.outputTokens, 8817406);
  const rows = store.getRows();
  assert.equal(rows.length, 1);
  assert.equal(rows[0].backend, 'nemochonk');
  assert.equal(rows[0].model, 'NemoChonk-Nano');

  // If /metrics drops nemochonk_prompt_tokens_cached_total while vllm:prefix_cache_hits_total
  // is still emitted, NEVER fall back to request hit count (3756)!
  now += 2000;
  omitCachedMetric = true;
  const p3 = await poll();
  assert.equal(p3.backend, 'nemochonk');
  assert.equal(p3.cachedTokensTotal, null, 'must never fall back to vllm:prefix_cache_hits_total');
  assert.equal(p3.extra?.cachedMetricSource, undefined);

  // Warming state when nemochonk_up == 0
  now += 2000;
  omitCachedMetric = false;
  upGauge = 0;
  activeSessions = 0;
  const pWarm = await poll();
  assert.equal(pWarm.status, 'warming');
  assert.deepEqual(pWarm.residentModels, []);
});

test('NemoChonk-Engine /health-only fallback when /metrics returns 404/503', async (t) => {
  const probe = new EngineProbe();
  const node = {
    id: 'dgx-2',
    name: 'DGX 2',
    platform: 'dgx-spark',
    host: '192.0.2.11',
    connection: 'local',
    enabled: true,
    order: 1,
  } as const;

  let now = 1_750_000_010_000;
  t.mock.method(Date, 'now', () => now);
  let step = 0;
  let metricsStatus = 404;

  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const pathname = new URL(url).pathname;
    if (pathname === '/health') {
      return Response.json({
        status: 'ok',
        device: 'NVIDIA GB10',
        sm: '12.1',
        vision: true,
        max_slots: 8,
        active_sessions: 6,
        pending_requests: 1,
        max_seq_len: 524288,
        kv_used_tokens: 629760,
        kv_capacity_tokens: 4194304,
        kv_paged: true,
        kv_used_pages: 2460,
        kv_total_pages: 16384,
        prompt_tokens_total: 100000 + step * 12000,
        cached_tokens_total: 80000 + step * 10000,
        generation_tokens_total: 5000 + step * 160,
        prefix_cache_hits: 3756,
        prefix_cache_queries: 4407,
        mtp_drafted_total: 2040114 + step * 100,
        mtp_accepted_total: 1227709 + step * 80,
        copy_draft_accepted_total: 995875,
      });
    }
    if (pathname === '/v1/models') {
      return Response.json({
        object: 'list',
        data: [{ id: 'NemoChonk-Nano', owned_by: 'mistralai', max_model_len: 524288 }],
      });
    }
    if (pathname === '/metrics') {
      return new Response('', { status: metricsStatus });
    }
    return new Response('', { status: 404 });
  });

  const poll = async () => {
    const engines = await probe.probeNodeEngines(
      node,
      node.host,
      [{ port: 8888, process: 'python', bind: '0.0.0.0', pid: 5200 }],
      [],
    );
    assert.equal(engines.length, 1);
    return engines[0];
  };

  const f1 = await poll();
  assert.equal(f1.backend, 'nemochonk');
  assert.equal(f1.status, 'online');
  assert.equal(f1.model, 'NemoChonk-Nano');
  assert.equal(f1.contextLength, 524288);
  assert.equal(f1.kvCachePct, 15);
  assert.equal(f1.kvPagesTotal, 16384);
  assert.equal(f1.kvPagesFree, 13924);
  assert.equal(f1.slots.running, 6);
  assert.equal(f1.slots.total, 8);
  assert.equal(f1.slots.waiting, 1);
  assert.equal(f1.slots.idle, 2);
  assert.equal(f1.cachedTokensTotal, 80000);
  assert.equal(f1.extra?.cachedMetricSource, 'nemochonk_health_cached');
  assert.equal(f1.prefixCacheHitPct, 85.2);
  assert.equal(f1.mtpAcceptPct, 60.2);
  assert.equal(f1.extra?.copyDraftAcceptedTotal, 995875);
  assert.equal(f1.vision, true);

  // Poll 2 (+2s, /metrics 503): rates computed cleanly from /health counters
  now += 2000;
  step = 1;
  metricsStatus = 503;
  const f2 = await poll();
  assert.equal(f2.backend, 'nemochonk');
  assert.equal(f2.decodeTps, 80);
  assert.equal(f2.prefillTps, 1000);
  assert.equal(f2.cachedPrefillTps, 5000);
  assert.equal(f2.mtpAcceptPct, 80);
  assert.equal(f2.extra?.cachedMetricSource, 'nemochonk_health_cached');
});

test('NemoChonk-Engine detection does not interfere with plain vLLM or kaiLLM classification', async (t) => {
  const { models, responses, poll } = kaiProbe(t);

  // 1. Plain vLLM without nemochonk_ prefix or health markers stays "vllm"
  models('Qwen/Qwen3-32B', 'vllm');
  responses.set('/health', () => new Response('', { status: 200 }));
  responses.set(
    '/metrics',
    () =>
      new Response(
        [
          'vllm:num_requests_running{model_name="Qwen/Qwen3-32B"} 2',
          'vllm:num_requests_waiting{model_name="Qwen/Qwen3-32B"} 0',
          'vllm:gpu_cache_usage_perc{model_name="Qwen/Qwen3-32B"} 0.25',
          'vllm:prompt_tokens_total{model_name="Qwen/Qwen3-32B"} 5000',
          'vllm:prompt_tokens_cached_total{model_name="Qwen/Qwen3-32B"} 2000',
          'vllm:generation_tokens_total{model_name="Qwen/Qwen3-32B"} 800',
        ].join('\n'),
        { status: 200, headers: { 'content-type': 'text/plain; version=0.0.4' } },
      ),
  );
  const vllmSnap = await poll('python', 8000);
  assert.equal(vllmSnap.backend, 'vllm');

  // 2. kaiLLM with vLLM metrics stays "kaillm"
  models('kaillm', 'vllm');
  responses.set(
    '/metrics',
    () =>
      new Response(
        [
          'vllm:num_requests_running{model_name="kaillm"} 1',
          'vllm:prompt_tokens_total{model_name="kaillm"} 1000',
          'vllm:generation_tokens_total{model_name="kaillm"} 200',
        ].join('\n'),
        { status: 200, headers: { 'content-type': 'text/plain; version=0.0.4' } },
      ),
  );
  const kaiSnap = await poll('python', 8001);
  assert.equal(kaiSnap.backend, 'kaillm');

  // 3. NemoChonk-Engine takes strict precedence over vLLM even when vllm:* metrics are present
  models('NemoChonk-Nano', 'mistralai');
  responses.set(
    '/metrics',
    () =>
      new Response(
        [
          'nemochonk_up 1',
          'vllm:num_requests_running{model_name="NemoChonk-Nano"} 1',
          'vllm:prompt_tokens_total{model_name="NemoChonk-Nano"} 1000',
          'vllm:generation_tokens_total{model_name="NemoChonk-Nano"} 200',
        ].join('\n'),
        { status: 200, headers: { 'content-type': 'text/plain; version=0.0.4' } },
      ),
  );
  const nemoSnap = await poll('python', 8888);
  assert.equal(nemoSnap.backend, 'nemochonk');
});

test('Splash full telemetry via /health + /v1/models + /metrics + /status with strict token conservation & privacy hygiene', async (t) => {
  const probe = new EngineProbe();
  const node = {
    id: 'mac-studio-1',
    name: 'Mac Studio 1',
    platform: 'apple-silicon',
    host: '192.0.2.31',
    connection: 'local',
    enabled: true,
    order: 0,
  } as const;

  let now = 1_750_000_000_000;
  t.mock.method(Date, 'now', () => now);

  let step = 0;
  let readyFlag = 1;
  let metalHealthy = 1;
  let healthMode: 'ok' | 'exit_overdue' = 'ok';
  let weightsRestoring = false;

  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const pathname = new URL(url).pathname;
    if (pathname === '/health') {
      if (healthMode === 'exit_overdue') {
        return Response.json(
          { status: 'engine_exit_overdue' },
          { status: 503, headers: { server: 'Splash' } },
        );
      }
      return Response.json(
        { status: 'ok' },
        { status: 200, headers: { server: 'Splash' } },
      );
    }
    if (pathname === '/v1/models') {
      return Response.json(
        {
          object: 'list',
          data: [
            {
              id: 'unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M',
              object: 'model',
              created: 0,
              owned_by: 'splash',
              max_model_len: 102400,
              context_length: 102400,
              vision: true,
              input_modalities: ['text', 'image'],
              reasoning: true,
            },
            {
              id: 'qwen-alias',
              object: 'model',
              created: 0,
              owned_by: 'splash',
              max_model_len: 102400,
              context_length: 102400,
              vision: true,
              input_modalities: ['text', 'image'],
              reasoning: true,
              root: 'unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M',
            },
          ],
        },
        { status: 200, headers: { server: 'Splash' } },
      );
    }
    if (pathname === '/metrics') {
      const prefillUncached = 4000 + step * 2000;
      const cacheReused = 6000 + step * 8000;
      const cachePrompt = 10000 + step * 10000;
      const decodeOutput = 500 + step * 300;
      const drafted = 400 + step * 200;
      const accepted = 280 + step * 160;
      const lines = [
        '# HELP splash_info Splash runtime metrics.',
        '# TYPE splash_info gauge',
        'splash_info{runtime="native"} 1',
        `splash_ready ${readyFlag}`,
        `splash_metal_healthy ${metalHealthy}`,
        'splash_frontend_active 5',
        'splash_frontend_waiting 3',
        'splash_scheduler_prefilling 1',
        'splash_scheduler_decoding 2',
        'splash_scheduler_queued 1',
        'splash_scheduler_waiting_resources 1',
        'splash_scheduler_waiting_prefix 1',
        'splash_scheduler_waiting_mask 0',
        'splash_kv_pages_allocated 512',
        'splash_kv_pages_active 1715',
        'splash_kv_pages_cache 256',
        'splash_kv_free_allocated_pages 64',
        'splash_kv_active_bytes 1826619392',
        'splash_kv_allocated_bytes 2147483648',
        'splash_memory_current_bytes 17179869184',
        'splash_memory_peak_bytes 19327352832',
        'splash_disk_used_bytes 2147483648',
        'splash_disk_limit_bytes 8589934592',
        'splash_cache_hits_total 12',
        'splash_cache_cold_misses_total 4',
        `splash_cache_reused_tokens_total ${cacheReused}`,
        `splash_cache_prompt_tokens_total ${cachePrompt}`,
        'splash_cache_reused_disk_tokens_total 4096',
        'splash_cache_token_hit_ratio 0.7',
        'splash_gpu_share_percent 80',
        'splash_ttft_p50_milliseconds 245.5',
        'splash_ttft_p95_milliseconds 612.0',
        'splash_itl_p50_milliseconds 12.4',
        'splash_itl_p95_milliseconds 18.8',
        `splash_prefill_input_tokens_total ${prefillUncached}`,
        'splash_prefill_tokens_per_second 950.2',
        `splash_decode_output_tokens_total ${decodeOutput}`,
        'splash_decode_tokens_per_second 142.8',
        `splash_drafted_tokens_total ${drafted}`,
        `splash_accepted_draft_tokens_total ${accepted}`,
        'splash_draft_acceptance_ratio 0.7',
      ];
      return new Response(lines.join('\n'), {
        status: 200,
        headers: {
          'content-type': 'text/plain; version=0.0.4; charset=utf-8',
          server: 'Splash',
        },
      });
    }
    if (pathname === '/status') {
      return Response.json(
        {
          schema_version: 9,
          ready: readyFlag === 1,
          maximum_context_tokens: 102400,
          memory_pressure: 'normal',
          thermal_state: 'nominal',
          instance: {
            id: 'inst-secret-id',
            pid: 99123,
            model: 'unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M',
            started_at: Math.floor(now / 1000) - 3600,
          },
          memory_plan: {
            valid: true,
            maximum_context_tokens: 262144,
            model: {
              model_name: 'Qwen3.8-27B',
              kv_format: 'int8',
              memory: {
                target_weights_bytes: 16106127360,
                draft_weights_bytes: 1073741824,
                vision_weights_bytes: 536870912,
              },
            },
            budget: {
              maximum_batch_width: 4,
              concurrent_requests: 8,
              kv_capacity_pages: 17150,
              kv_capacity_bytes: 18266193920,
              kv_capacity_tokens: 548800,
            },
          },
          memory_actual: {
            current_bytes: 17179869184,
            peak_bytes: 19327352832,
          },
          weights: {
            idle_release_seconds: 600,
            released: false,
            restoring: weightsRestoring,
          },
          ane_ffn: {
            state: 'active',
            share: 0.35,
            evaluations: 1024,
          },
          kv_spill: {
            pages: {
              spilled: 128,
              spilled_bytes: 272629760,
            },
          },
          gpu_share: {
            percent: 80,
          },
          // Sensitive per-request array: MUST NEVER be copied into EngineSnapshot/extra!
          active_requests: [
            {
              id: 7771,
              phase: 'prefill',
              priority: 'foreground',
              prompt_tokens: 4096,
              prompt_processed: 2048,
              generated_tokens: 0,
              age_ms: 1500.5,
            },
            {
              id: 7772,
              phase: 'decode',
              priority: 'normal',
              prompt_tokens: 512,
              prompt_processed: 512,
              generated_tokens: 40,
              age_ms: 2250.25,
            },
          ],
          metal: {
            healthy: metalHealthy === 1,
            failure_reason: '',
          },
        },
        { status: 200, headers: { server: 'Splash' } },
      );
    }
    return new Response('', { status: 404 });
  });

  const poll = async () => {
    const engines = await probe.probeNodeEngines(
      node,
      node.host,
      [{ port: 8000, process: 'splash', bind: '0.0.0.0', pid: 4201 }],
      [],
    );
    assert.equal(engines.length, 1);
    return engines[0];
  };

  const store = new TokenStore({ readOnly: true });

  // Poll 1: baseline
  const p1 = await poll();
  assert.equal(p1.backend, 'splash');
  assert.equal(p1.status, 'online');
  assert.equal(p1.httpReachable, true);
  assert.equal(p1.model, 'unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M');
  assert.deepEqual(p1.models, ['unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M']);
  assert.deepEqual(p1.residentModels, ['unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M']);
  assert.deepEqual(p1.currentlyActiveModels, ['unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M']);
  assert.equal(p1.contextLength, 102400);
  assert.equal(p1.vision, true);
  assert.ok(p1.modalities.includes('vision'));
  assert.ok(p1.modalities.includes('reasoning'));
  assert.equal(p1.parallelSlots, 8);
  assert.equal(p1.activeRequests, 3);
  assert.equal(p1.queuedRequests, 3);
  assert.deepEqual(p1.slots, {
    total: 8,
    running: 3,
    waiting: 3,
    prefilling: 1,
    decoding: 2,
    idle: 5,
  });
  assert.equal(p1.kvPagesTotal, 17150);
  assert.equal(p1.kvPagesFree, 15435);
  assert.equal(p1.kvPagesCached, 256);
  assert.equal(p1.kvCachePct, 10);
  assert.equal(p1.kvCacheUsedBytes, 1826619392);
  assert.equal(p1.kvCacheTotalBytes, 18266193920);
  assert.equal(p1.prefixCacheHitPct, 70);
  assert.equal(p1.drafter, true);
  assert.equal(p1.mtpDraftedTotal, 400);
  assert.equal(p1.mtpAcceptedTotal, 280);
  assert.equal(p1.mtpAcceptPct, 70);
  assert.equal(p1.ttftMedianSec, 0.246);
  assert.equal(p1.ttftP95Sec, 0.612);
  assert.equal(p1.tpotMedianSec, 0.012);
  assert.equal(p1.extra?.tpotP95Sec, 0.019);
  assert.equal(p1.deviceMemBytes, 17179869184);
  assert.equal(p1.deviceMemPeakBytes, 19327352832);
  assert.equal(p1.uptimeSec, 3600);
  assert.equal(p1.promptTokensTotal, 10000);
  assert.equal(p1.cachedTokensTotal, 6000);
  assert.equal(p1.outputTokensTotal, 500);
  assert.equal(p1.promptIncludesCached, true);
  assert.equal(p1.extra?.speculativeMode, 'dflash2');
  assert.equal(p1.extra?.ssdCacheUsedBytes, 2147483648);
  assert.equal(p1.extra?.ssdCacheLimitBytes, 8589934592);
  assert.equal(p1.extra?.ssdReusedTokens, 4096);
  assert.equal(p1.extra?.kvSpillBytes, 272629760);
  assert.equal(p1.extra?.gpuSharePct, 80);
  assert.equal(p1.extra?.aneFfnState, 'active');
  assert.equal(p1.extra?.aneFfnShare, 0.35);
  assert.equal(p1.extra?.kvCacheDtype, 'int8');
  assert.equal(p1.extra?.avgDecodeTps, 142.8);
  assert.equal(p1.extra?.avgPrefillTps, 950.2);

  // Privacy hygiene: NEVER leak raw active_requests or per-request IDs
  const serialized = JSON.stringify(p1);
  assert.equal('active_requests' in (p1.extra ?? {}), false);
  assert.equal('activeRequestsList' in (p1.extra ?? {}), false);
  assert.ok(!serialized.includes('7771'), 'must not leak per-request IDs');
  assert.ok(!serialized.includes('inst-secret-id'), 'must not leak internal instance id');

  store.observeEngine('mac-studio-1', 'Mac Studio 1', p1);

  // Poll 2 (+2s): verify live decode, uncached prefill (WITHOUT double-subtracting reused_tokens!),
  // cached prefill, recent DFlash2 acceptance, and TokenStore conservation
  now += 2000;
  step = 1;
  const p2 = await poll();
  assert.equal(p2.backend, 'splash');
  assert.equal(p2.decodeTps, 150, 'output (+300) over 2s must yield 150 tok/s');
  assert.equal(
    p2.prefillTps,
    1000,
    'splash_prefill_input_tokens_total (+2000) over 2s must yield 1000 tok/s without double-subtracting reused_tokens',
  );
  assert.equal(p2.cachedPrefillTps, 4000, 'reused_tokens (+8000) over 2s must yield 4000 tok/s');
  assert.equal(p2.mtpAcceptPct, 80, 'recent DFlash2 delta (+160 / +200) must yield 80%');
  store.observeEngine('mac-studio-1', 'Mac Studio 1', p2);

  const summary = store.getSummary();
  assert.equal(summary.promptTokens, 20000);
  assert.equal(summary.cachedTokens, 14000);
  assert.equal(summary.uncachedPromptTokens, 6000);
  assert.equal(summary.uncachedPromptTokens + summary.cachedTokens, summary.promptTokens);
  assert.equal(summary.outputTokens, 800);
  const rows = store.getRows();
  assert.equal(rows.length, 1);
  assert.equal(rows[0].backend, 'splash');
  assert.equal(rows[0].model, 'unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M');

  // Warming state when splash_ready === 0 or weights.restoring === true
  now += 2000;
  readyFlag = 0;
  weightsRestoring = true;
  const pWarm = await poll();
  assert.equal(pWarm.status, 'warming');
  assert.deepEqual(pWarm.residentModels, []);

  // Degraded state when splash_metal_healthy === 0 or engine_exit_overdue
  now += 2000;
  readyFlag = 1;
  weightsRestoring = false;
  metalHealthy = 0;
  const pDegradedMetal = await poll();
  assert.equal(pDegradedMetal.status, 'degraded');

  now += 2000;
  metalHealthy = 1;
  healthMode = 'exit_overdue';
  const pDegradedExit = await poll();
  assert.equal(pDegradedExit.status, 'degraded');
});

test('Splash idle / weights-released state empties residentModels and reports 0 live TPS (not lifetime average)', async (t) => {
  const probe = new EngineProbe();
  const node = {
    id: 'mac-mini-1',
    name: 'Mac mini 1',
    platform: 'apple-silicon',
    host: '192.0.2.32',
    connection: 'local',
    enabled: true,
    order: 1,
  } as const;

  t.mock.method(Date, 'now', () => 1_750_000_020_000);
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const pathname = new URL(url).pathname;
    if (pathname === '/health') {
      return Response.json({ status: 'ok' }, { status: 200, headers: { server: 'Splash' } });
    }
    if (pathname === '/v1/models') {
      return Response.json(
        {
          object: 'list',
          data: [{ id: 'unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M', owned_by: 'splash', max_model_len: 131072 }],
        },
        { status: 200, headers: { server: 'Splash' } },
      );
    }
    if (pathname === '/metrics') {
      return new Response(
        [
          'splash_info{runtime="native"} 1',
          'splash_ready 1',
          'splash_metal_healthy 1',
          'splash_scheduler_prefilling 0',
          'splash_scheduler_decoding 0',
          'splash_scheduler_queued 0',
          'splash_decode_output_tokens_total 12500',
          'splash_prefill_input_tokens_total 45000',
          'splash_cache_reused_tokens_total 30000',
          'splash_cache_prompt_tokens_total 75000',
          'splash_decode_tokens_per_second 175.4',
          'splash_prefill_tokens_per_second 1420.0',
        ].join('\n'),
        { status: 200, headers: { 'content-type': 'text/plain; version=0.0.4' } },
      );
    }
    if (pathname === '/status') {
      return Response.json({
        schema_version: 9,
        ready: true,
        weights: { released: true, restoring: false },
        memory_plan: {
          model: { model_name: 'Qwen4-35B-A3B' },
          budget: { concurrent_requests: 4 },
        },
        metal: { healthy: true },
      });
    }
    return new Response('', { status: 404 });
  });

  const engines = await probe.probeNodeEngines(
    node,
    node.host,
    [{ port: 8000, process: 'Splash', bind: '127.0.0.1', pid: 5100 }],
    [],
  );
  assert.equal(engines.length, 1);
  const eng = engines[0];
  assert.equal(eng.backend, 'splash');
  assert.equal(eng.status, 'online');
  assert.equal(eng.model, 'unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M');
  assert.deepEqual(eng.residentModels, [], 'released weights must empty residentModels');
  assert.deepEqual(eng.currentlyActiveModels, []);
  assert.deepEqual(eng.activeModels, []);
  assert.equal(eng.decodeTps, 0, 'idle server must report 0 decodeTps, never lifetime average');
  assert.equal(eng.prefillTps, 0, 'idle server must report 0 prefillTps, never lifetime average');
  assert.equal(eng.extra?.avgDecodeTps, 175.4);
  assert.equal(eng.extra?.avgPrefillTps, 1420);
  assert.equal(eng.extra?.weightsReleased, true);
});

test('Splash auth-gated 401 on /metrics & /v1/models with public /health 200 degrades inference reachability with authRequired and skips /status; metrics-only 401 preserves online inference', async (t) => {
  const probe = new EngineProbe();
  const node = {
    id: 'mac-auth-1',
    name: 'Mac Auth 1',
    platform: 'apple-silicon',
    host: '192.0.2.33',
    connection: 'local',
    enabled: true,
    order: 2,
  } as const;

  let statusProbed = false;
  let modelsAuthorized = false;
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const pathname = new URL(url).pathname;
    if (pathname === '/health') {
      return Response.json({ status: 'ok' }, { status: 200, headers: { server: 'Splash' } });
    }
    if (pathname === '/v1/models') {
      if (modelsAuthorized) {
        return Response.json({ object: 'list', data: [{ id: 'splash-qwen3', owned_by: 'splash' }] });
      }
      return Response.json({ error: { message: 'unauthorized' } }, { status: 401 });
    }
    if (pathname === '/metrics') {
      return Response.json({ error: { message: 'unauthorized' } }, { status: 401 });
    }
    if (pathname === '/status') {
      statusProbed = true;
      return Response.json({ error: { message: 'unauthorized' } }, { status: 401 });
    }
    return new Response('', { status: 404 });
  });

  const engines = await probe.probeNodeEngines(
    node,
    node.host,
    [{ port: 8000, process: 'splash-server', bind: '0.0.0.0', pid: 6100 }],
    [],
  );
  assert.equal(engines.length, 1);
  const eng = engines[0];
  assert.equal(eng.backend, 'splash');
  assert.equal(eng.status, 'degraded');
  assert.equal(eng.httpReachable, true);
  assert.equal(eng.directHttpReachable, false);
  assert.equal(eng.extra?.authRequired, true);
  assert.equal(eng.extra?.authStatusCode, 401);
  assert.equal(eng.extra?.authScope, 'inference');
  assert.equal(eng.decodeTps, null);
  assert.equal(eng.prefillTps, null);
  assert.equal(eng.activeRequests, null);
  assert.equal(eng.promptTokensTotal, null);
  assert.equal(eng.outputTokensTotal, null);
  assert.equal(statusProbed, false, 'must skip /status probe when /metrics and /v1/models return 401');

  // Protected optional telemetry only (/v1/models 200, /metrics 401): preserve online inference
  modelsAuthorized = true;
  const telemetryOnly = await probe.probeNodeEngines(
    node,
    node.host,
    [{ port: 8001, process: 'splash-server', bind: '0.0.0.0', pid: 6101 }],
    [],
  );
  assert.equal(telemetryOnly.length, 1);
  assert.equal(telemetryOnly[0].status, 'online');
  assert.equal(telemetryOnly[0].directHttpReachable, true);
  assert.equal(telemetryOnly[0].extra?.authRequired, true);
  assert.equal(telemetryOnly[0].extra?.authStatusCode, 401);
  assert.equal(telemetryOnly[0].extra?.authScope, 'telemetry');
  assert.equal(telemetryOnly[0].decodeTps, null);
});

test('Splash detection does not misclassify plain vLLM or openai-compat servers and skips /status on them', async (t) => {
  const probe = new EngineProbe();
  const node = {
    id: 'mac-other-1',
    name: 'Mac Other 1',
    platform: 'apple-silicon',
    host: '192.0.2.34',
    connection: 'local',
    enabled: true,
    order: 3,
  } as const;

  let statusProbed = false;
  const responses = new Map<string, () => Response>();
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const pathname = new URL(url).pathname;
    if (pathname === '/status') {
      statusProbed = true;
    }
    return responses.get(pathname)?.() ?? new Response('', { status: 404 });
  });

  // 1. Plain vLLM stays "vllm" and does not probe /status
  responses.set('/health', () => Response.json({ status: 'ok' }));
  responses.set('/v1/models', () =>
    Response.json({ data: [{ id: 'Qwen/Qwen3-32B', owned_by: 'vllm' }] }),
  );
  responses.set(
    '/metrics',
    () =>
      new Response(
        [
          'vllm:num_requests_running{model_name="Qwen/Qwen3-32B"} 1',
          'vllm:prompt_tokens_total{model_name="Qwen/Qwen3-32B"} 2000',
          'vllm:generation_tokens_total{model_name="Qwen/Qwen3-32B"} 400',
        ].join('\n'),
        { status: 200, headers: { 'content-type': 'text/plain; version=0.0.4' } },
      ),
  );
  const vllmEngines = await probe.probeNodeEngines(
    node,
    node.host,
    [{ port: 8000, process: 'python', bind: '0.0.0.0', pid: 7100 }],
    [],
  );
  assert.equal(vllmEngines.length, 1);
  assert.equal(vllmEngines[0].backend, 'vllm');
  assert.equal(statusProbed, false, 'must not probe /status on plain vLLM port');

  // 2. Plain openai-compat stays "openai-compat" and does not probe /status
  responses.set('/v1/models', () =>
    Response.json({ data: [{ id: 'custom-model', owned_by: 'custom-org' }] }),
  );
  responses.delete('/metrics');
  const oaiEngines = await probe.probeNodeEngines(
    node,
    node.host,
    [{ port: 8001, process: 'python', bind: '0.0.0.0', pid: 7101 }],
    [],
  );
  assert.equal(oaiEngines.length, 1);
  assert.equal(oaiEngines[0].backend, 'openai-compat');
  assert.equal(statusProbed, false, 'must not probe /status on plain openai-compat port');
});

test('MTPLX probe extracts live in-flight decode/prefill TPS, TokenStore conservation, MTP/KV/SSD/TTFT/Metal stats, and enforces strict privacy hygiene', async (t) => {
  const probe = new EngineProbe();
  const node = {
    id: 'mac-mtplx-1',
    name: 'Mac Studio MTPLX 1',
    platform: 'apple-silicon',
    host: '192.0.2.41',
    connection: 'local',
    enabled: true,
    order: 0,
  } as const;

  let now = 1_750_000_100_000;
  let step = 0;
  let healthOk = true;
  let startupReady = true;
  let omitInFlightGauges = false;
  t.mock.method(Date, 'now', () => now);

  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const pathname = new URL(url).pathname;
    if (pathname === '/health') {
      return Response.json({
        ok: healthOk,
        chat_enabled: true,
        model: 'mtplx-qwen4-35b-a3b-optimized-quality',
        model_path: '/var/lib/models/private/Qwen4-35B-A3B-MTPLX',
        generation_mode: 'block-drafter',
        load_mtp: true,
        mtp_enabled: true,
        depth: 4,
        profile: { name: 'sustained' },
        context_window: 262144,
        execution_window: 131072,
        active_requests: 2,
        foreground_active: 2,
        requests_completed: step === 0 ? 12 : 14,
        lossless: true,
        runtime_mode: 'sustained',
        vision: { enabled: true, formats: ['png', 'jpeg', 'webp'] },
        warmup: { ran: true, ok: true },
        startup: { ready: startupReady },
        a3b_route_declines: {},
        verify_strategy: 'compiled',
        available_generation_modes: ['mtp', 'ar'],
        api_key_required: false,
      });
    }
    if (pathname === '/v1/models') {
      return Response.json({
        object: 'list',
        data: [
          {
            id: 'mtplx-qwen4-35b-a3b-optimized-quality',
            object: 'model',
            owned_by: 'mtplx',
            supports_vision: true,
            max_model_len: 131072,
          },
        ],
      });
    }
    if (pathname === '/metrics') {
      return Response.json({
        latest: {
          decode_tok_s: 214.6,
          prefill_tok_s: 4120.5,
          ttft_s: 0.24,
          drafted_tokens: 120,
          accepted_drafts: 96,
        },
        recent: [
          { ttft_s: 0.2, drafted_tokens: 100, accepted_drafts: 75 },
          { ttft_s: 0.4, drafted_tokens: 200, accepted_drafts: 165 },
        ],
        tool_parse_counters: { ok: 4, fallback: 0 },
      });
    }
    if (pathname === '/v1/mtplx/snapshot') {
      const lifetimePrompt = step === 0 ? 20000 : 28000;
      const lifetimeCached = step === 0 ? 15000 : 21000;
      const lifetimeOutput = step === 0 ? 2000 : 2400;
      const inFlightTokens = step === 0 ? 120 : 320;
      return Response.json({
        ts: now / 1000,
        model_id: 'mtplx-qwen4-35b-a3b-optimized-quality',
        profile: { name: 'sustained' },
        resolved_reasoning_effort: 'high',
        context_window: 131072,
        active_requests: 2,
        in_flight: [
          {
            request_id: 'req-secret-alpha-991',
            started_s: now / 1000 - 3,
            age_s: 3,
            session_id: 'sess-private-user-42',
            model: 'mtplx-qwen4-35b-a3b-optimized-quality',
            prompt_preview: 'SUPER SECRET USER PROMPT TEXT DO NOT LEAK',
            prompt_tokens: 4096,
            last_progress: omitInFlightGauges
              ? { completion_tokens: inFlightTokens }
              : { completion_tokens: inFlightTokens, decode_tok_s: 198.4 },
            prefill_state: { phase: 'completed', tokens_total: 4096 },
            cancelled: false,
          },
          {
            request_id: 'req-secret-beta-992',
            started_s: now / 1000 - 1,
            age_s: 1,
            session_id: 'sess-private-user-43',
            model: 'mtplx-qwen4-35b-a3b-optimized-quality',
            prompt_preview: 'ANOTHER PRIVATE PROMPT PREVIEW',
            prompt_tokens: 8192,
            last_progress: {},
            prefill_state: omitInFlightGauges
              ? { phase: 'chunk', tokens_done: 4096, tokens_total: 8192 }
              : {
                  phase: 'chunk',
                  tokens_done: 4096,
                  tokens_total: 8192,
                  prefill_tok_s: 3650.2,
                },
            cancelled: false,
          },
        ],
        latest: {
          decode_tok_s: 214.6,
          prefill_tok_s: 4120.5,
          ttft_s: 0.24,
          drafted_tokens: 120,
          accepted_drafts: 96,
          session_id: 'sess-private-latest-77',
          peak_memory_bytes: 46 * 1024 ** 3,
        },
        recent: [
          {
            ttft_s: 0.2,
            drafted_tokens: 100,
            accepted_drafts: 75,
            session_id: 'sess-private-recent-1',
          },
          {
            ttft_s: 0.4,
            drafted_tokens: 200,
            accepted_drafts: 165,
            session_id: 'sess-private-recent-2',
          },
          {
            ttft_s: 0.8,
            drafted_tokens: 100,
            accepted_drafts: 80,
            session_id: 'sess-private-recent-3',
          },
        ],
        lifetime: {
          started_at_s: now / 1000 - 5400,
          uptime_s: 5400.7,
          prompt_tokens_total: lifetimePrompt,
          completion_tokens_total: lifetimeOutput,
          cached_tokens_total: lifetimeCached,
          tokens_total: lifetimePrompt + lifetimeOutput,
          requests_total: step === 0 ? 12 : 14,
          cancelled_total: 1,
          joules_per_token: 0.4126,
        },
        sessions: {
          count: 2,
          sessions: [{ session_id: 'sess-private-row-88', prefix_len: 4096, bytes: 256 }],
        },
        session_bank: {
          max_entries: 32,
          max_bytes: 16 * 1024 ** 3,
          effective_max_bytes: 8 * 1024 ** 3,
          entries: 5,
          total_nbytes: 2 * 1024 ** 3,
          last_miss_reason: null,
          prefixes: [
            { session_id: 'sess-private-prefix-99', prefix_len: 2048, hits: 4, nbytes: 1024 },
          ],
          eviction_log: [{ session_id: 'sess-private-evicted-11', reason: 'lru', when_s: 100 }],
          cold_tier: {
            enabled: true,
            physical_bytes: 3 * 1024 ** 3,
            effective_max_bytes: 12 * 1024 ** 3,
          },
        },
        mem: {
          ok: true,
          active_memory_bytes: 30 * 1024 ** 3,
          cache_memory_bytes: 4 * 1024 ** 3,
          peak_memory_bytes: 42 * 1024 ** 3,
        },
        scheduler: {
          max_concurrent: 4,
          queued_requests: 1,
        },
        settings: { depth: 4, enable_thinking: true },
        uptime_s: 5400.7,
      });
    }
    return new Response('', { status: 404 });
  });

  const poll = async () => {
    const engines = await probe.probeNodeEngines(
      node,
      node.host,
      [{ port: 8000, process: 'mtplx', bind: '0.0.0.0', pid: 8101 }],
      [],
    );
    assert.equal(engines.length, 1);
    return engines[0];
  };

  const store = new TokenStore({ readOnly: true });

  // Poll 1: live generating with in-flight decode + prefill gauges
  const p1 = await poll();
  assert.equal(p1.backend, 'mtplx');
  assert.equal(p1.status, 'online');
  assert.equal(p1.httpReachable, true);
  assert.equal(p1.model, 'mtplx-qwen4-35b-a3b-optimized-quality');
  assert.deepEqual(p1.models, ['mtplx-qwen4-35b-a3b-optimized-quality']);
  assert.deepEqual(p1.residentModels, ['mtplx-qwen4-35b-a3b-optimized-quality']);
  assert.deepEqual(p1.currentlyActiveModels, ['mtplx-qwen4-35b-a3b-optimized-quality']);
  assert.equal(p1.contextLength, 131072);
  assert.equal(p1.vision, true);
  assert.ok(p1.modalities.includes('vision'));
  assert.equal(p1.activeRequests, 2);
  assert.equal(p1.queuedRequests, 1);
  assert.deepEqual(p1.slots, {
    total: 4,
    running: 2,
    waiting: 1,
    prefilling: 1,
    decoding: 1,
    idle: 2,
  });
  assert.equal(p1.decodeTps, 198.4);
  assert.equal(p1.prefillTps, 3650.2);
  assert.equal(p1.drafter, true);
  assert.equal(p1.mtpAcceptPct, 80, '(75+165+80)/(100+200+100) = 320/400 = 80%');
  assert.equal(p1.prefixCacheHitPct, 75, '15000 / 20000 = 75%');
  assert.equal(p1.kvCachePct, 25, '2 GiB / 8 GiB = 25%');
  assert.equal(p1.kvCacheUsedBytes, 2 * 1024 ** 3);
  assert.equal(p1.kvCacheTotalBytes, 8 * 1024 ** 3);
  assert.equal(p1.ttftMedianSec, 0.4);
  assert.equal(p1.ttftP95Sec, 0.76);
  assert.equal(p1.deviceMemBytes, 34 * 1024 ** 3);
  assert.equal(p1.deviceMemPeakBytes, 42 * 1024 ** 3);
  assert.equal(p1.uptimeSec, 5400);
  // Strict TokenStore baseline: strictly lifetime counters (NOT lifetime + in_flight 120!)
  assert.equal(p1.promptTokensTotal, 20000);
  assert.equal(p1.cachedTokensTotal, 15000);
  assert.equal(p1.outputTokensTotal, 2000);
  assert.equal(p1.promptIncludesCached, true);
  assert.equal(p1.extra?.cachedMetricSource, 'mtplx_lifetime_cached');
  assert.equal(p1.extra?.mtpDepth, 4);
  assert.equal(p1.extra?.generationMode, 'block-drafter');
  assert.equal(p1.extra?.lossless, true);
  assert.equal(p1.extra?.profile, 'sustained');
  assert.equal(p1.extra?.runtimeMode, 'sustained');
  assert.equal(p1.extra?.reasoningEffort, 'high');
  assert.equal(p1.extra?.sessionBankBytes, 2 * 1024 ** 3);
  assert.equal(p1.extra?.sessionBankEntries, 5);
  assert.equal(p1.extra?.ssdCacheUsedBytes, 3 * 1024 ** 3);
  assert.equal(p1.extra?.ssdCacheLimitBytes, 12 * 1024 ** 3);
  assert.equal(p1.extra?.joulesPerToken, 0.413);
  assert.equal(p1.extra?.lastDecodeTps, 214.6);
  assert.equal(p1.extra?.lastPrefillTps, 4120.5);

  // Strict privacy hygiene: NEVER leak raw in_flight, sessions, prefixes, eviction_log, recent, or model_path!
  const serialized = JSON.stringify(p1);
  assert.ok(!serialized.includes('req-secret-alpha-991'), 'must not leak in_flight request_id');
  assert.ok(!serialized.includes('req-secret-beta-992'), 'must not leak in_flight request_id');
  assert.ok(!serialized.includes('sess-private-'), 'must not leak session_id from any section');
  assert.ok(!serialized.includes('SUPER SECRET USER PROMPT'), 'must not leak prompt_preview');
  assert.ok(!serialized.includes('/var/lib/models/private'), 'must not leak local model_path');
  assert.equal('in_flight' in (p1.extra ?? {}), false);
  assert.equal('sessions' in (p1.extra ?? {}), false);
  assert.equal('prefixes' in (p1.extra ?? {}), false);
  assert.equal('eviction_log' in (p1.extra ?? {}), false);
  assert.equal('recent' in (p1.extra ?? {}), false);

  store.observeEngine('mac-mtplx-1', 'Mac Studio MTPLX 1', p1);

  // Poll 2 (+2s, omitting in-flight gauges to verify live delta rate calculation AND TokenStore conservation)
  now += 2000;
  step = 1;
  omitInFlightGauges = true;
  const p2 = await poll();
  assert.equal(p2.backend, 'mtplx');
  // Live decode rate tracks (lifetime + in_flight): (2400+320) - (2000+120) = +600 over 2s => 300 tok/s
  assert.equal(p2.decodeTps, 300, 'live decode delta must include in-flight progress');
  // Live uncached prefill rate: (28000-20000) - (21000-15000) = 2000 uncached over 2s => 1000 tok/s
  assert.equal(p2.prefillTps, 1000, 'live uncached prefill delta over 2s must be 1000 tok/s');
  // Meanwhile TokenStore counters stay strictly on monotonic lifetime totals (NO in-flight 320 mixed in!)
  assert.equal(p2.outputTokensTotal, 2400);
  assert.equal(p2.promptTokensTotal, 28000);
  assert.equal(p2.cachedTokensTotal, 21000);

  store.observeEngine('mac-mtplx-1', 'Mac Studio MTPLX 1', p2);
  const summary = store.getSummary();
  assert.equal(summary.promptTokens, 28000);
  assert.equal(summary.cachedTokens, 21000);
  assert.equal(summary.uncachedPromptTokens, 7000);
  assert.equal(summary.uncachedPromptTokens + summary.cachedTokens, summary.promptTokens);
  assert.equal(summary.outputTokens, 2400, 'TokenStore must never double-count transient in_flight tokens');
  const rows = store.getRows();
  assert.equal(rows.length, 1);
  assert.equal(rows[0].backend, 'mtplx');

  // Warming state when startup.ready === false
  now += 2000;
  startupReady = false;
  const pWarm = await poll();
  assert.equal(pWarm.status, 'warming');
  assert.deepEqual(pWarm.residentModels, []);

  // Degraded state when health.ok === false
  now += 2000;
  startupReady = true;
  healthOk = false;
  const pDegraded = await poll();
  assert.equal(pDegraded.status, 'degraded');
});

test('MTPLX idle state reports 0 live decode/prefill TPS and keeps latest turn speeds in extra only', async (t) => {
  const probe = new EngineProbe();
  const node = {
    id: 'mac-mtplx-idle',
    name: 'Mac MTPLX Idle',
    platform: 'apple-silicon',
    host: '192.0.2.42',
    connection: 'local',
    enabled: true,
    order: 1,
  } as const;

  t.mock.method(Date, 'now', () => 1_750_000_200_000);
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const pathname = new URL(url).pathname;
    if (pathname === '/health') {
      return Response.json({
        ok: true,
        model: 'mtplx-qwen38-27b-optimized-speed',
        generation_mode: 'mtp',
        load_mtp: true,
        mtp_enabled: true,
        depth: 3,
        active_requests: 0,
        foreground_active: 0,
        lossless: false,
        verify_strategy: 'compiled',
        available_generation_modes: ['mtp', 'ar'],
      });
    }
    if (pathname === '/v1/models') {
      return Response.json({
        object: 'list',
        data: [{ id: 'mtplx-qwen38-27b-optimized-speed', owned_by: 'mtplx' }],
      });
    }
    if (pathname === '/metrics') {
      return Response.json({
        latest: { decode_tok_s: 185.3, prefill_tok_s: 2890.7 },
        recent: [],
        tool_parse_counters: {},
      });
    }
    if (pathname === '/v1/mtplx/snapshot') {
      return Response.json({
        ts: 1_750_000_200,
        model_id: 'mtplx-qwen38-27b-optimized-speed',
        context_window: 65536,
        active_requests: 0,
        in_flight: [],
        latest: { decode_tok_s: 185.3, prefill_tok_s: 2890.7, ttft_s: 0.35 },
        recent: [],
        rolling: { window_s: 300, count: 4, mean: 179.5, p50: 180.1, p95: 190.2 },
        lifetime: {
          started_at_s: 1_749_999_000,
          uptime_s: 1200,
          prompt_tokens_total: 10000,
          completion_tokens_total: 1500,
          cached_tokens_total: 6000,
          tokens_total: 11500,
          requests_total: 4,
          cancelled_total: 0,
        },
        session_bank: { total_nbytes: 512 * 1024 ** 2, max_bytes: 4 * 1024 ** 3, entries: 1, prefixes: [], eviction_log: [] },
        mem: { ok: true, active_memory_bytes: 18 * 1024 ** 3, cache_memory_bytes: 1024 ** 3, peak_memory_bytes: 21 * 1024 ** 3 },
      });
    }
    return new Response('', { status: 404 });
  });

  const engines = await probe.probeNodeEngines(
    node,
    node.host,
    [{ port: 8000, process: 'MTPLXApp', bind: '127.0.0.1', pid: 8201 }],
    [],
  );
  assert.equal(engines.length, 1);
  const eng = engines[0];
  assert.equal(eng.backend, 'mtplx');
  assert.equal(eng.status, 'online');
  assert.equal(eng.activeRequests, 0);
  assert.equal(eng.decodeTps, 0, 'idle MTPLX must report 0 live decodeTps, never latest/rolling mean');
  assert.equal(eng.prefillTps, 0, 'idle MTPLX must report 0 live prefillTps, never latest.prefill_tok_s');
  assert.equal(eng.extra?.lastDecodeTps, 185.3);
  assert.equal(eng.extra?.lastPrefillTps, 2890.7);
  assert.equal(eng.extra?.lossless, false);
  assert.deepEqual(eng.residentModels, ['mtplx-qwen38-27b-optimized-speed']);
  assert.deepEqual(eng.currentlyActiveModels, []);
});

test('MTPLX auth-gated 401 on /metrics & /v1/models with mtplx process hint skips /v1/mtplx/snapshot and reports authRequired with honest nulls', async (t) => {
  const probe = new EngineProbe();
  const node = {
    id: 'mac-mtplx-auth',
    name: 'Mac MTPLX Auth',
    platform: 'apple-silicon',
    host: '192.0.2.43',
    connection: 'local',
    enabled: true,
    order: 2,
  } as const;

  let snapshotProbed = false;
  let healthReturns401 = false;
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const pathname = new URL(url).pathname;
    if (pathname === '/health') {
      if (healthReturns401) {
        return Response.json({ detail: 'unauthorized' }, { status: 401 });
      }
      return Response.json({
        ok: true,
        model: 'mtplx-qwen4-35b-a3b-bare-speed',
        generation_mode: 'block-drafter',
        load_mtp: true,
        mtp_enabled: true,
        depth: 4,
        api_key_required: true,
      });
    }
    if (pathname === '/v1/models' || pathname === '/metrics') {
      return Response.json({ detail: 'unauthorized' }, { status: 401 });
    }
    if (pathname === '/v1/mtplx/snapshot') {
      snapshotProbed = true;
      return Response.json({ detail: 'unauthorized' }, { status: 401 });
    }
    return new Response('', { status: 404 });
  });

  // Case 1: public /health 200 + 401 on /metrics & /v1/models -> degraded & non-reachable for inference
  const res1 = await probe.probeNodeEngines(
    node,
    node.host,
    [{ port: 8000, process: 'mtplx', bind: '0.0.0.0', pid: 8301 }],
    [],
  );
  assert.equal(res1.length, 1);
  assert.equal(res1[0].backend, 'mtplx');
  assert.equal(res1[0].status, 'degraded');
  assert.equal(res1[0].httpReachable, true);
  assert.equal(res1[0].directHttpReachable, false);
  assert.equal(res1[0].extra?.authRequired, true);
  assert.equal(res1[0].extra?.authStatusCode, 401);
  assert.equal(res1[0].extra?.authScope, 'inference');
  assert.equal(res1[0].decodeTps, null);
  assert.equal(res1[0].prefillTps, null);
  assert.equal(res1[0].promptTokensTotal, null);
  assert.equal(res1[0].outputTokensTotal, null);
  assert.equal(snapshotProbed, false, 'must skip /v1/mtplx/snapshot when /metrics returns 401');

  // Case 2: full API-key gate (401 on /health, /v1/models, and /metrics) with mtplx process hint
  healthReturns401 = true;
  const res2 = await probe.probeNodeEngines(
    node,
    node.host,
    [{ port: 8001, process: 'mtplx', bind: '0.0.0.0', pid: 8302 }],
    [],
  );
  assert.equal(res2.length, 1);
  assert.equal(res2[0].backend, 'mtplx');
  assert.equal(res2[0].status, 'degraded');
  assert.equal(res2[0].httpReachable, true);
  assert.equal(res2[0].directHttpReachable, false);
  assert.equal(res2[0].extra?.authRequired, true);
  assert.equal(res2[0].extra?.authStatusCode, 401);
  assert.equal(res2[0].extra?.authScope, 'inference');
  assert.equal(res2[0].decodeTps, null);
  assert.equal(res2[0].activeRequests, null);
  assert.equal(snapshotProbed, false, 'must skip /v1/mtplx/snapshot when all routes return 401');
});

test('MTPLX detection does not misclassify Nativ, Splash, MLX-Serve, or generic openai-compat and never probes /v1/mtplx/snapshot on them', async (t) => {
  const probe = new EngineProbe();
  const node = {
    id: 'mac-mtplx-noninterf',
    name: 'Mac Non-Interference',
    platform: 'apple-silicon',
    host: '192.0.2.44',
    connection: 'local',
    enabled: true,
    order: 3,
  } as const;

  let mtplxSnapshotProbed = false;
  const responses = new Map<string, () => Response>();
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const pathname = new URL(url).pathname;
    if (pathname === '/v1/mtplx/snapshot') {
      mtplxSnapshotProbed = true;
    }
    return responses.get(pathname)?.() ?? new Response('', { status: 404 });
  });

  // 1. Nativ (also returns JSON /metrics with recent[]!) must stay "nativ"
  responses.set('/health', () => Response.json({ status: 'ok', loaded_model: 'mlx-community/Qwen3-8B' }));
  responses.set('/v1/models', () =>
    Response.json({ data: [{ id: 'mlx-community/Qwen3-8B', owned_by: 'mlx-vlm' }] }),
  );
  responses.set('/metrics', () =>
    Response.json({
      summary: { in_flight: 0, generated_tokens_total: 500, prompt_tokens_total: 1000, uptime_s: 60 },
      server: {
        loaded_model: 'mlx-community/Qwen3-8B',
        request_queue_depth: 0,
        apc: { enabled: true, token_hit_rate: 0.5 },
        analytics_db_path: '/tmp/nativ.db',
      },
      models: [{ model: 'mlx-community/Qwen3-8B', prompt_tokens_total: 1000, generated_tokens_total: 500 }],
      recent: [{ model: 'mlx-community/Qwen3-8B', ttft_s: 0.25 }],
    }),
  );
  const nativEng = await probe.probeNodeEngines(
    node,
    node.host,
    [{ port: 8080, process: 'python3', bind: '127.0.0.1', pid: 8401 }],
    [],
  );
  assert.equal(nativEng.length, 1);
  assert.equal(nativEng[0].backend, 'nativ');
  assert.equal(mtplxSnapshotProbed, false, 'must never probe /v1/mtplx/snapshot on Nativ');

  // 2. Splash must stay "splash"
  responses.clear();
  responses.set('/health', () => Response.json({ status: 'ok' }, { headers: { server: 'Splash' } }));
  responses.set('/v1/models', () =>
    Response.json({ data: [{ id: 'Qwen4-35B-A3B', owned_by: 'splash' }] }),
  );
  responses.set('/metrics', () =>
    new Response('splash_ready 1\nsplash_metal_healthy 1\n', {
      headers: { 'content-type': 'text/plain; version=0.0.4' },
    }),
  );
  const splashEng = await probe.probeNodeEngines(
    node,
    node.host,
    [{ port: 8000, process: 'splash', bind: '0.0.0.0', pid: 8402 }],
    [],
  );
  assert.equal(splashEng.length, 1);
  assert.equal(splashEng[0].backend, 'splash');
  assert.equal(mtplxSnapshotProbed, false, 'must never probe /v1/mtplx/snapshot on Splash');

  // 3. MLX-Serve must stay "mlx-serve"
  responses.clear();
  responses.set('/health', () => Response.json({ status: 'ok' }));
  responses.set('/v1/models', () =>
    Response.json({ data: [{ id: 'mlx-community/Llama-3', owned_by: 'mlx-serve' }] }),
  );
  responses.set('/metrics', () =>
    new Response('mlx_serve:num_requests_running 0\n', {
      headers: { 'content-type': 'text/plain; version=0.0.4' },
    }),
  );
  const mlxEng = await probe.probeNodeEngines(
    node,
    node.host,
    [{ port: 8001, process: 'mlx-serve', bind: '0.0.0.0', pid: 8403 }],
    [],
  );
  assert.equal(mlxEng.length, 1);
  assert.equal(mlxEng[0].backend, 'mlx-serve');
  assert.equal(mtplxSnapshotProbed, false, 'must never probe /v1/mtplx/snapshot on MLX-Serve');

  // 4. Generic openai-compat must stay "openai-compat"
  responses.clear();
  responses.set('/health', () => Response.json({ ok: true }));
  responses.set('/v1/models', () =>
    Response.json({ data: [{ id: 'generic-model', owned_by: 'acme' }] }),
  );
  const oaiEng = await probe.probeNodeEngines(
    node,
    node.host,
    [{ port: 8081, process: 'python3', bind: '0.0.0.0', pid: 8404 }],
    [],
  );
  assert.equal(oaiEng.length, 1);
  assert.equal(oaiEng[0].backend, 'openai-compat');
  assert.equal(mtplxSnapshotProbed, false, 'must never probe /v1/mtplx/snapshot on openai-compat');
});

test('DgxCollector metadata-only updateConfig mid-flight does not wedge slowInFlight and preserves listeningPorts across subsequent slow refreshes', async (t) => {
  let now = 1_750_000_000_000;
  t.mock.method(Date, 'now', () => now);

  const probe = new EngineProbe();
  t.mock.method(probe, 'probeNodeEngines', async () => []);

  const baseCfg: import('../shared/types.ts').NodeConfig = {
    id: 'spark-node-1',
    name: 'Spark Node 1',
    platform: 'dgx-spark',
    host: '192.0.2.11',
    connection: 'ssh',
    sshUser: 'ops',
    enabled: true,
    order: 0,
    tags: ['dgx'],
  };

  const fastStdout = [
    '===GPU===',
    '0, GPU-1111, NVIDIA GB10, 12, 8, 44, 25.0, 24.5, 100.0, 1200, 2400, 1200, P0, 4, 4, 16, 16, 0x0, 131072, 16384, 114688',
    '===GPU_APPS===',
    '===GPU_PROC_ARGS===',
    '===AMD_GPU===',
    '===MEMINFO===',
    'MemTotal:       134217728 kB',
    'MemFree:        100000000 kB',
    'MemAvailable:   110000000 kB',
    'Buffers:          1000000 kB',
    'Cached:          10000000 kB',
    'SwapTotal:              0 kB',
    'SwapFree:               0 kB',
    '===STAT===',
    'cpu  100 0 50 1000 0 0 0 0 0 0',
    '===LOAD===',
    '0.50 0.40 0.30 1/200 1234',
    '===UPTIME===',
    '3600.00 7200.00',
    '===HWMON===',
    '===DF===',
    '===DISKSTATS===',
    '===NETDEV===',
    '===RDMA===',
  ].join('\n');

  const makeSlowStdout = (port: number, proc: string) =>
    [
      '===STATIC===',
      'HOSTNAME|spark-node-1',
      'OS|Ubuntu 24.04',
      'KERNEL|6.11.0',
      'ARCH|aarch64',
      'CORES|20',
      'CPU_MODEL|ARM Neoverse',
      '===IPADDR===',
      '2: eth0    inet 192.0.2.11/24 brd 192.0.2.255 scope global eth0',
      '===LINKS===',
      '===DOCKER_STATUS===',
      'ok|27.0.0',
      '===DOCKER===',
      '===PORTS===',
      `LISTEN 0 128 0.0.0.0:${port} 0.0.0.0:* users:(("${proc}",pid=4242,fd=7))`,
      '===PORT_PROC_ARGS===',
    ].join('\n');

  interface DeferredSlow {
    resolve: (res: import('../server/collectors/ssh.ts').SshExecResult) => void;
    signal?: AbortSignal;
  }
  const slowCalls: DeferredSlow[] = [];
  let slowCallCount = 0;

  const collector = new DgxCollector(baseCfg, probe);
  t.mock.method(
    collector as unknown as {
      execScript: (
        cfg: import('../shared/types.ts').NodeConfig,
        script: string,
        timeoutMs: number,
        kind: 'core' | 'slow',
        signal?: AbortSignal,
      ) => Promise<import('../server/collectors/ssh.ts').SshExecResult>;
    },
    'execScript',
    (_cfg: unknown, _script: unknown, _timeoutMs: unknown, kind: 'core' | 'slow', signal?: AbortSignal) => {
      if (kind === 'slow') {
        slowCallCount += 1;
        return new Promise<import('../server/collectors/ssh.ts').SshExecResult>((resolve) => {
          slowCalls.push({ resolve, signal });
        });
      }
      return Promise.resolve({
        stdout: fastStdout,
        stderr: '',
        durationMs: 5,
      });
    },
  );

  try {
    // Poll 1 kicks off slow refresh #1 while core poll resolves immediately
    const snap1 = await collector.poll();
    assert.equal(snap1.status, 'online');
    assert.equal(slowCallCount, 1);
    assert.equal(slowCalls.length, 1);

    // Metadata-only updateConfig (same target, updated name & tags) while slow refresh #1 is in flight
    collector.updateConfig({
      ...baseCfg,
      name: 'Spark Node 1 Renamed',
      tags: ['dgx', 'updated'],
    });
    assert.equal(slowCalls[0].signal?.aborted, false, 'same-target updateConfig must not abort in-flight slow poll');

    // Slow refresh #1 resolves after configGen incremented
    slowCalls[0].resolve({
      stdout: makeSlowStdout(8000, 'ds41-fast'),
      stderr: '',
      durationMs: 120,
    });
    await new Promise((r) => setImmediate(r));

    // Poll 2 reflects both the updated name and listeningPorts from slow refresh #1
    now += 2500;
    const snap2 = await collector.poll();
    assert.equal(snap2.name, 'Spark Node 1 Renamed');
    assert.deepEqual(
      snap2.listeningPorts.map((p) => p.port),
      [8000],
      'in-flight slow refresh must populate listeningPorts after same-target updateConfig',
    );

    // Advance past SLOW_POLL_INTERVAL_MS (10s): slow refresh #2 MUST trigger (not wedged!)
    now += 15_000;
    await collector.poll();
    assert.equal(slowCallCount, 2, 'slowInFlight must be released so subsequent slow refreshes execute');

    slowCalls[1].resolve({
      stdout: makeSlowStdout(8001, 'vllm'),
      stderr: '',
      durationMs: 95,
    });
    await new Promise((r) => setImmediate(r));

    now += 2500;
    const snap3 = await collector.poll();
    assert.deepEqual(
      snap3.listeningPorts.map((p) => p.port),
      [8001],
      'subsequent slow refresh must update listeningPorts',
    );

    // Verify target-change updateConfig aborts in-flight slow refresh and keeps slowInFlight unblocked
    now += 15_000;
    await collector.poll();
    assert.equal(slowCallCount, 3);
    collector.updateConfig({
      ...baseCfg,
      host: '192.0.2.12',
      name: 'Spark Node 1 Moved',
    });
    assert.equal(slowCalls[2].signal?.aborted, true, 'target-change updateConfig must abort old slow poll');
    // Resolve stale aborted call late; must NOT corrupt new target or wedge slowInFlight
    slowCalls[2].resolve({
      stdout: makeSlowStdout(9999, 'stale-proc'),
      stderr: '',
      durationMs: 50,
    });
    await new Promise((r) => setImmediate(r));

    now += 2500;
    await collector.poll();
    assert.equal(slowCallCount, 4, 'new target must launch its own slow refresh without wedging');
    slowCalls[3].resolve({
      stdout: makeSlowStdout(8080, 'hyperflare'),
      stderr: '',
      durationMs: 60,
    });
    await new Promise((r) => setImmediate(r));

    now += 2500;
    const snap4 = await collector.poll();
    assert.deepEqual(snap4.listeningPorts.map((p) => p.port), [8080]);
  } finally {
    collector.dispose();
  }
});

test('MacCollector metadata-only updateConfig mid-flight does not wedge slowInFlight or respawn persistent mactop stream', async (t) => {
  let now = 1_750_000_100_000;
  t.mock.method(Date, 'now', () => now);

  const probe = new EngineProbe();
  t.mock.method(probe, 'probeNodeEngines', async () => []);

  const baseCfg: import('../shared/types.ts').NodeConfig = {
    id: 'studio-node-1',
    name: 'Studio Node 1',
    platform: 'apple-silicon',
    host: '192.0.2.31',
    connection: 'ssh',
    sshUser: 'ops',
    enabled: true,
    order: 0,
    tags: ['apple-silicon'],
  };

  const coreStdout = [
    '===IOACCEL===',
    '===VMSTAT===',
    'Mach Virtual Memory Statistics: (page size of 16384 bytes)',
    'Pages free: 100000.',
    'Pages active: 200000.',
    'Pages inactive: 50000.',
    'Pages wired down: 300000.',
    '===SWAP===',
    'total = 0.00M  used = 0.00M  free = 0.00M',
    '===PRESSURE===',
    '1',
    '===MEMSIZE===',
    '549755813888',
    '===LOAD===',
    '{ 1.20 1.10 1.00 }',
    '===BOOTTIME===',
    '{ sec = 1700000000, usec = 0 }',
    '===PS===',
    '===PCPU===',
    '===TOPCPU===',
  ].join('\n');

  const makeSlowStdout = (port: number, proc: string) =>
    [
      '===STATIC===',
      'HOSTNAME|studio-node-1.local',
      'OS|macOS 15.4',
      'KERNEL|24.4.0',
      'ARCH|arm64',
      'CORES|32',
      'CPU_MODEL|Apple M3 Ultra',
      'MEMSIZE|549755813888',
      'GPU_CORES|80',
      '===PERFLEVELS===',
      '===IFCONFIG===',
      '===ARP===',
      '===LSOF===',
      `${proc} 5101 ops 8u IPv4 0x1 0t0 TCP *:${port} (LISTEN)`,
      '===NATIV_PIDS===',
      '===SPLASH_PIDS===',
      '===MTPLX_PIDS===',
      '===DF===',
      '===DOCKER_STATUS===',
      'missing',
      '===DOCKER===',
    ].join('\n');

  const makeMactopStdout = (gpuPowerW: number) =>
    JSON.stringify({
      soc_metrics: {
        total_power: gpuPowerW + 30,
        gpu_power: gpuPowerW,
        dram_power: 15,
        cpu_power: 15,
        ane_power: 0,
        gpu_freq_mhz: 1398,
        gpu_active: 55.0,
        gpu_temp: 58.0,
        cpu_temp: 56.0,
        soc_temp: 57.0,
      },
      cpu_usage: 18.0,
      gpu_usage: 55.0,
      memory: {
        total: 512 * 1024 ** 3,
        used: 200 * 1024 ** 3,
        available: 312 * 1024 ** 3,
        pressure_state: 'Nominal',
      },
      system_info: {
        name: 'Apple M3 Ultra',
        core_count: 32,
        e_core_count: 8,
        p_core_count: 24,
        gpu_core_count: 80,
      },
    });

  interface DeferredExec {
    resolve: (res: import('../server/collectors/ssh.ts').SshExecResult) => void;
    signal?: AbortSignal;
  }
  const slowCalls: DeferredExec[] = [];
  const streamInstances: Array<{
    emitStdout: (text: string) => void;
    stopped: boolean;
  }> = [];

  const execFn: MacExecFn = (_script, _timeoutMs, kind, signal) => {
    if (kind === 'slow') {
      return new Promise((resolve) => {
        slowCalls.push({ resolve, signal });
      });
    }
    return Promise.resolve({
      stdout: coreStdout,
      stderr: '',
      durationMs: 6,
    });
  };

  const streamFactory: import('../server/collectors/ssh.ts').MactopStreamFactory = (
    _node,
    callbacks,
  ) => {
    const inst = {
      emitStdout: (text: string) => callbacks.onStdout(Buffer.from(text, 'utf8')),
      stopped: false,
    };
    streamInstances.push(inst);
    return {
      stop: () => {
        inst.stopped = true;
      },
    };
  };

  const collector = new MacCollector(baseCfg, probe, execFn, streamFactory);
  try {
    // Poll 1 launches both persistent mactop stream #1 and slow #1 in background while core completes
    const snap1 = await collector.poll();
    assert.equal(snap1.status, 'online');
    assert.equal(slowCalls.length, 1);
    assert.equal(streamInstances.length, 1);

    // Same-target updateConfig (name + tags + sleepTolerant) while slow #1 & mactop stream #1 are active
    collector.updateConfig({
      ...baseCfg,
      name: 'Studio Node 1 Renamed',
      tags: ['apple-silicon', 'updated'],
      sleepTolerant: true,
    });
    assert.equal(slowCalls[0].signal?.aborted, false);
    assert.equal(streamInstances[0].stopped, false, 'metadata-only updateConfig must NOT stop persistent mactop stream');

    // Resolve slow #1 and emit sample #1 on stream #1 after configGen bumped
    slowCalls[0].resolve({
      stdout: makeSlowStdout(8080, 'mlx-serve'),
      stderr: '',
      durationMs: 110,
    });
    streamInstances[0].emitStdout(`${makeMactopStdout(42.5)}\n`);
    await new Promise((r) => setImmediate(r));

    // Poll 2 surfaces slow #1 ports + mactop sample #1 and reuses the SAME stream (0 extra spawns)
    now += 2500;
    const snap2 = await collector.poll();
    assert.equal(snap2.name, 'Studio Node 1 Renamed');
    assert.equal(snap2.metricsSource, 'mactop');
    assert.equal(snap2.gpu?.powerW, 42.5);
    assert.deepEqual(snap2.listeningPorts.map((p) => p.port), [8080]);
    assert.equal(streamInstances.length, 1, 'persistent mactop stream must not respawn across polls or metadata edits');

    // Emit sample #2 on the SAME stream
    now += 2000;
    streamInstances[0].emitStdout(`${makeMactopStdout(67.5)}\n`);
    await new Promise((r) => setImmediate(r));

    // Advance past SLOW_POLL_INTERVAL_MS (10s): slow #2 MUST trigger (proving slowInFlight is NOT wedged)
    now += 10_000;
    const snap3 = await collector.poll();
    assert.equal(snap3.gpu?.powerW, 67.5);
    assert.equal(slowCalls.length, 2, 'slowInFlight must be released so subsequent slow refreshes execute');
    assert.equal(streamInstances.length, 1, 'persistent mactop stream remains single-instance');

    slowCalls[1].resolve({
      stdout: makeSlowStdout(8081, 'sushi'),
      stderr: '',
      durationMs: 90,
    });
    await new Promise((r) => setImmediate(r));

    now += 2500;
    const snap4 = await collector.poll();
    assert.deepEqual(
      snap4.listeningPorts.map((p) => p.port),
      [8081],
      'subsequent slow refresh must update listeningPorts',
    );
    assert.equal(streamInstances.length, 1);
  } finally {
    collector.dispose();
  }
  assert.equal(streamInstances[0].stopped, true, 'dispose must stop persistent mactop stream');
});

test('ClusterManager.syncCollectors skips updateConfig on unchanged nodes when unrelated nodes or power meters mutate', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-sync-unchanged-'));
  try {
    const configPath = path.join(tmpDir, 'nodes.json');
    const nodeA: import('../shared/types.ts').NodeConfig = {
      id: 'node-a',
      name: 'Node A',
      platform: 'dgx-spark',
      host: '192.0.2.11',
      connection: 'ssh',
      sshUser: 'ops',
      enabled: true,
      order: 0,
      tags: ['dgx'],
    };
    const nodeB: import('../shared/types.ts').NodeConfig = {
      id: 'node-b',
      name: 'Node B',
      platform: 'apple-silicon',
      host: '192.0.2.31',
      connection: 'ssh',
      sshUser: 'ops',
      enabled: true,
      order: 1,
      tags: ['apple-silicon'],
    };
    fs.writeFileSync(
      configPath,
      JSON.stringify({ pollIntervalMs: 2500, nodes: [nodeA, nodeB], powerMeters: [] }),
    );

    const { ConfigStore } = await import('../server/config.ts');
    const { ClusterManager } = await import('../server/store/clusterManager.ts');
    const cfgStore = new ConfigStore({ filePath: configPath });
    const manager = new ClusterManager(cfgStore, {
      historyFilePath: path.join(tmpDir, 'history.json'),
      tokensFilePath: path.join(tmpDir, 'tokens.json'),
      activityFilePath: path.join(tmpDir, 'activity.json'),
      pricingFilePath: path.join(tmpDir, 'pricing-cache.json'),
    });

    try {
      const schedulers = (
        manager as unknown as {
          schedulers: Map<
            string,
            {
              collector: {
                updateConfig: (cfg: import('../shared/types.ts').NodeConfig) => void;
              };
            }
          >;
        }
      ).schedulers;

      let nodeAUpdates = 0;
      let nodeBUpdates = 0;
      const entryA = schedulers.get('node-a');
      const entryB = schedulers.get('node-b');
      assert.ok(entryA && entryB);

      const origUpdateA = entryA.collector.updateConfig.bind(entryA.collector);
      const origUpdateB = entryB.collector.updateConfig.bind(entryB.collector);
      entryA.collector.updateConfig = (cfg) => {
        nodeAUpdates += 1;
        origUpdateA(cfg);
      };
      entryB.collector.updateConfig = (cfg) => {
        nodeBUpdates += 1;
        origUpdateB(cfg);
      };

      // 1. Adding a power meter + calling syncCollectors must NOT call updateConfig on any node
      cfgStore.addPowerMeter({
        id: 'plug-1',
        name: 'Lab Wall Plug',
        type: 'meross-lan',
        host: '192.0.2.46',
        nodeIds: ['node-a'],
        enabled: true,
      });
      manager.syncCollectors();
      assert.equal(nodeAUpdates, 0, 'power meter mutation must not perturb unchanged node-a');
      assert.equal(nodeBUpdates, 0, 'power meter mutation must not perturb unchanged node-b');

      // 2. Editing node-b metadata must call updateConfig ONLY on node-b (never node-a)
      cfgStore.updateNode('node-b', { name: 'Node B Renamed', tags: ['apple-silicon', 'lab'] });
      manager.syncCollectors();
      assert.equal(nodeAUpdates, 0, 'editing unrelated node-b must not call updateConfig on node-a');
      assert.equal(nodeBUpdates, 1, 'editing node-b must call updateConfig once on node-b');
    } finally {
      await manager.dispose(1000);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('MacCollector tags STRATA_PIDS listeners so Python-wrapped Strata on custom ports is auto-discovered', async () => {
  const probe = new EngineProbe();
  const cfg = {
    id: 'studio-strata-1',
    name: 'Studio Strata 1',
    platform: 'apple-silicon' as const,
    host: '192.0.2.31',
    connection: 'ssh' as const,
    enabled: true,
    order: 0,
  };

  const collector = new MacCollector(cfg, probe);
  try {
    const slowStdout = [
      '===STATIC===',
      'HOSTNAME|studio-1.local',
      'OS|macOS 15.4',
      'KERNEL|24.4.0',
      'ARCH|arm64',
      'CORES|32',
      'CPU_MODEL|Apple M3 Ultra',
      'MEMSIZE|549755813888',
      'GPU_CORES|80',
      '===PERFLEVELS===',
      '===IFCONFIG===',
      '===ARP===',
      '===LSOF===',
      'COMMAND   PID USER FD TYPE DEVICE SIZE/OFF NODE NAME',
      'python3.12 14327 ops 10u IPv4 0x1 0t0 TCP 127.0.0.1:11500 (LISTEN)',
      'python3.12 14399 ops 11u IPv4 0x2 0t0 TCP 127.0.0.1:11501 (LISTEN)',
      '===NATIV_PIDS===',
      '===SPLASH_PIDS===',
      '===MTPLX_PIDS===',
      '===STRATA_PIDS===',
      '14327',
      '14330',
      '===DF===',
      '===DOCKER_STATUS===',
      'missing',
      '===DOCKER===',
    ].join('\n');

    (
      collector as unknown as {
        parseSlowPoll: (stdout: string, now: number) => void;
      }
    ).parseSlowPoll(slowStdout, Date.now());

    const lsofPorts = (
      collector as unknown as {
        slowCache: { lsofPorts: import('../shared/types.ts').ListeningPort[] };
      }
    ).slowCache.lsofPorts;

    const strataPort = lsofPorts.find((p) => p.port === 11500);
    const otherPort = lsofPorts.find((p) => p.port === 11501);
    assert.equal(strataPort?.process, 'strata');
    assert.equal(otherPort?.process, 'python3.12');

    const targets = probe.discoverTargets(cfg, lsofPorts);
    assert.deepEqual(
      targets.map((t) => ({ port: t.port, processHint: t.processHint, loopbackOnly: t.loopbackOnly })),
      [{ port: 11500, processHint: 'strata', loopbackOnly: true }],
    );
  } finally {
    collector.dispose();
  }
});

test('isStrataServerCmdline and DgxCollector detect Python-wrapped Strata on custom ports without lookalike false positives', async () => {
  // Positive cases
  assert.equal(
    isStrataServerCmdline(
      '/home/ops/.local/share/strata/terminal/0.1.96/python/bin/python3 -m serve.server --engine strata --host 127.0.0.1 --port 11500',
    ),
    true,
  );
  assert.equal(
    isStrataServerCmdline(
      '/home/ops/.local/share/strata/terminal/0.1.96/python/bin/python3 -m serve.server --port 11500',
    ),
    true,
  );
  assert.equal(
    isStrataServerCmdline('/usr/bin/python3 -m serve.server --engine=strata --port 11500'),
    true,
  );
  assert.equal(
    isStrataServerCmdline(
      '/Library/Frameworks/Python.framework/Versions/3.12/Resources/Python.app/Contents/MacOS/Python -m serve.server --engine strata --port 11500',
    ),
    true,
  );
  assert.equal(isStrataServerCmdline('/usr/local/bin/strata --serve --port 11500'), true);
  assert.equal(isStrataServerCmdline('/Applications/Strata.app/Contents/MacOS/StrataServer'), true);

  // Negative / lookalike cases
  assert.equal(
    isStrataServerCmdline(
      'python3 -u benchmark.py --base-url http://127.0.0.1:11500 --models qwen4-35b-a3b-ultra --labels Strata-Ultra',
    ),
    false,
  );
  assert.equal(
    isStrataServerCmdline(
      '/home/ops/.local/share/strata/terminal/0.1.96/python/bin/python3 -m strata_control.runtime --host launch-ultra',
    ),
    false,
  );
  assert.equal(
    isStrataServerCmdline(
      '/home/ops/.local/share/strata/terminal/0.1.96/python/bin/python3 -S -c import os',
    ),
    false,
  );
  assert.equal(
    isStrataServerCmdline('/usr/bin/python3 -m serve.server --engine vllm --port 11500'),
    false,
  );
  assert.equal(
    isStrataServerCmdline('bash -c "python3 -m serve.server --engine strata --port 11500"'),
    false,
  );

  const probe = new EngineProbe();
  const cfg = {
    id: 'spark-strata-1',
    name: 'Spark Strata 1',
    platform: 'dgx-spark' as const,
    host: '192.0.2.11',
    connection: 'ssh' as const,
    enabled: true,
    order: 0,
  };
  const collector = new DgxCollector(cfg, probe);
  try {
    const slowStdout = [
      '===STATIC===',
      'HOSTNAME|spark-1',
      '===IPADDR===',
      '===LINKS===',
      '===DOCKER_STATUS===',
      'missing',
      '===DOCKER===',
      '===PORTS===',
      'State  Recv-Q Send-Q Local Address:Port Peer Address:Port Process',
      'LISTEN 0 128 127.0.0.1:11500 0.0.0.0:* users:(("python3",pid=4101,fd=10))',
      'LISTEN 0 128 127.0.0.1:11501 0.0.0.0:* users:(("python3",pid=4102,fd=10))',
      '===PORT_PROC_ARGS===',
      'PPROC|4101|/home/ops/.local/share/strata/terminal/0.1.96/python/bin/python3 -m serve.server --engine strata --host 127.0.0.1 --port 11500',
      'PPROC|4102|/usr/bin/python3 -m http.server 11501',
    ].join('\n');

    (
      collector as unknown as {
        parseSlowPoll: (stdout: string, now: number) => void;
      }
    ).parseSlowPoll(slowStdout, Date.now());

    const listeningPorts = (
      collector as unknown as {
        slowCache: { listeningPorts: import('../shared/types.ts').ListeningPort[] };
      }
    ).slowCache.listeningPorts;

    assert.equal(listeningPorts.find((p) => p.port === 11500)?.process, 'strata');
    assert.equal(listeningPorts.find((p) => p.port === 11501)?.process, 'python3');

    const targets = probe.discoverTargets(cfg, listeningPorts);
    assert.deepEqual(
      targets.map((t) => ({ port: t.port, processHint: t.processHint, loopbackOnly: t.loopbackOnly })),
      [{ port: 11500, processHint: 'strata', loopbackOnly: true }],
    );
  } finally {
    collector.dispose();
  }
});

test('EngineProbe.parseTundra parses dual-format Prometheus/JSON metrics, /v1/status, INT8 KV, DFlash-2, idle/unloaded, and auth-gated fallbacks', () => {
  const probe = new EngineProbe();
  type ParseTundraFn = (
    engineId: string,
    nodeId: string,
    port: number,
    via: import('../shared/types.ts').EngineVia,
    health: Record<string, unknown> | null,
    modelsJson: Record<string, unknown> | null,
    prom: ReturnType<typeof parsePrometheusText> | null,
    metricsJson: Record<string, unknown> | null,
    statusJson: Record<string, unknown> | null,
    authBlocked: boolean,
    containerName: string | null,
    now: number,
  ) => import('../shared/types.ts').EngineSnapshot;
  const parseTundra = (probe as unknown as { parseTundra: ParseTundraFn }).parseTundra.bind(probe);

  // 1. Live generating Tundra with vllm:* + tundra:* Prometheus metrics and /v1/status
  const prom = parsePrometheusText(`
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="qwen4"} 1
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{model_name="qwen4"} 0
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{model_name="qwen4"} 0.125
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{model_name="qwen4"} 2937
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{model_name="qwen4"} 4375
# TYPE vllm:request_success_total counter
vllm:request_success_total{model_name="qwen4"} 2
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total{model_name="qwen4"} 2937
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{model_name="qwen4"} 2895
# TYPE vllm:spec_decode_num_draft_tokens_total counter
vllm:spec_decode_num_draft_tokens_total{model_name="qwen4"} 4258
# TYPE vllm:spec_decode_num_accepted_tokens_total counter
vllm:spec_decode_num_accepted_tokens_total{model_name="qwen4"} 2614
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{model_name="qwen4",le="0.06"} 0
vllm:time_to_first_token_seconds_bucket{model_name="qwen4",le="0.08"} 1
vllm:time_to_first_token_seconds_bucket{model_name="qwen4",le="0.1"} 1
vllm:time_to_first_token_seconds_bucket{model_name="qwen4",le="0.25"} 2
vllm:time_to_first_token_seconds_bucket{model_name="qwen4",le="+Inf"} 2
vllm:time_to_first_token_seconds_sum{model_name="qwen4"} 0.18
vllm:time_to_first_token_seconds_count{model_name="qwen4"} 2
# TYPE tundra:live_state gauge
tundra:live_state{model_name="qwen4",state="unloaded"} 0
tundra:live_state{model_name="qwen4",state="idle"} 0
tundra:live_state{model_name="qwen4",state="reading"} 0
tundra:live_state{model_name="qwen4",state="generating"} 1
# TYPE tundra:live_tok_s gauge
tundra:live_tok_s{model_name="qwen4"} 248.6
# TYPE tundra:live_prefill_tok_s_mean gauge
tundra:live_prefill_tok_s_mean{model_name="qwen4"} 5120.4
# TYPE tundra:engine_max_context gauge
tundra:engine_max_context{model_name="qwen4"} 262144
# TYPE tundra:last_decode_tok_s gauge
tundra:last_decode_tok_s{model_name="qwen4"} 294.0
# TYPE tundra:gpu_mem_used_bytes gauge
tundra:gpu_mem_used_bytes{model_name="qwen4",gpu="0"} 23511040000
`);

  const health = {
    status: 'ok',
    service: 'tundra',
    version: '0.3.1',
    model: 'qwen4',
    family: 'qwen4',
    max_context: 262144,
    images: true,
    image_generation: false,
    api_key: false,
    loaded: true,
  };
  const modelsJson = {
    object: 'list',
    data: [
      {
        id: 'qwen4',
        object: 'model',
        owned_by: 'tundra',
        max_model_len: 262144,
        architecture: { input_modalities: ['text', 'image'], output_modalities: ['text'] },
      },
    ],
  };
  const statusJson = {
    service: 'tundra',
    product: 'Tundra',
    product_version: '0.3.1',
    model: 'qwen4',
    loaded: true,
    engine: '0.1.95',
    uptime_s: 231,
    cache_max_tokens: 262144,
    concurrency: { serving: 1, requested: 1 },
    vision: { enabled: true, available: true, error: null },
    image_generation: { enabled: false },
    last_timings: {
      cache_n: 2895,
      prompt_n: 13,
      prompt_per_second: 196.7,
      predicted_n: 1508,
      predicted_per_second: 294.0,
      draft_n: 1423,
      draft_n_accepted: 928,
    },
    kv: { origin: 'default', engine: ['--kv', 'int8'], effective: 'q8', bits: 8 },
    machine: { gpu: { name: 'NVIDIA GeForce RTX 3090', used_mib: 22518.0, total_mib: 24576.0 } },
  };

  const live = parseTundra(
    'gpu-1:8080',
    'gpu-1',
    8080,
    'direct',
    health,
    modelsJson,
    prom,
    null,
    statusJson,
    false,
    null,
    Date.now(),
  );

  assert.equal(live.backend, 'tundra');
  assert.equal(live.version, '0.3.1');
  assert.equal(live.status, 'online');
  assert.equal(live.model, 'qwen4');
  assert.deepEqual(live.models, ['qwen4']);
  assert.deepEqual(live.residentModels, ['qwen4']);
  assert.deepEqual(live.currentlyActiveModels, ['qwen4']);
  assert.equal(live.contextLength, 262144);
  assert.equal(live.vision, true);
  assert.deepEqual(live.modalities, ['text', 'vision']);
  assert.equal(live.decodeTps, 248.6);
  assert.equal(live.prefillTps, 5120.4);
  assert.equal(live.kvCachePct, 12.5);
  assert.equal(live.prefixCacheHitPct, 98.6);
  assert.equal(live.promptTokensTotal, 2937);
  assert.equal(live.cachedTokensTotal, 2895);
  assert.equal(live.outputTokensTotal, 4375);
  assert.equal(live.promptIncludesCached, true);
  assert.equal(live.mtpDraftedTotal, 4258);
  assert.equal(live.mtpAcceptedTotal, 2614);
  assert.equal(live.mtpAcceptPct, 61.4);
  assert.equal(live.drafter, true);
  assert.equal(live.slots.total, 1);
  assert.equal(live.slots.running, 1);
  assert.equal(live.slots.decoding, 1);
  assert.equal(live.slots.idle, 0);
  assert.equal(live.activeRequests, 1);
  assert.equal(live.deviceMemBytes, 23511040000);
  assert.equal(live.uptimeSec, 231);
  assert.ok(live.ttftMedianSec !== null && live.ttftMedianSec > 0);
  assert.equal(live.extra?.kvCacheDtype, 'int8');
  assert.equal(live.extra?.engineBinary, '0.1.95');
  assert.equal(live.extra?.productVersion, '0.3.1');
  assert.equal(live.extra?.backendSummary, 'Tundra · qwen4');
  assert.equal(live.extra?.lastDecodeTps, 294);
  assert.equal(live.extra?.lastPrefillTps, 196.7);

  // 2. Idle state keeps last-turn TPS in extra while reporting 0 live TPS and empty currentlyActiveModels
  const idleProm = parsePrometheusText(`
vllm:num_requests_running{model_name="qwen4"} 0
vllm:num_requests_waiting{model_name="qwen4"} 0
vllm:kv_cache_usage_perc{model_name="qwen4"} 0.0
tundra:live_state{model_name="qwen4",state="idle"} 1
tundra:live_tok_s{model_name="qwen4"} 0
tundra:last_decode_tok_s{model_name="qwen4"} 294.0
`);
  const idle = parseTundra(
    'gpu-1:8081',
    'gpu-1',
    8081,
    'direct',
    health,
    modelsJson,
    idleProm,
    null,
    statusJson,
    false,
    null,
    Date.now(),
  );
  assert.equal(idle.backend, 'tundra');
  assert.equal(idle.decodeTps, 0);
  assert.equal(idle.prefillTps, 0);
  assert.deepEqual(idle.residentModels, ['qwen4']);
  assert.deepEqual(idle.currentlyActiveModels, []);
  assert.equal(idle.extra?.lastDecodeTps, 294);
  assert.equal(idle.extra?.lastPrefillTps, 196.7);

  // 3. JSON-only /metrics payload (ssh-tunnel without Accept: text/plain) parses observedContextTokens & dflash2
  const jsonOnly = parseTundra(
    'gpu-1:8082',
    'gpu-1',
    8082,
    'ssh-tunnel',
    health,
    modelsJson,
    null,
    {
      product: 'Tundra',
      product_version: '0.3.1',
      engine: { model: 'qwen4', max_context: 262144, version: '0.1.95', kv: 'int8', drafting: 'dflash2' },
      live: {
        state: 'generating',
        queued: 0,
        prompt_tokens: 2908,
        generated: 1508,
        tok_s: 239.8,
        prefill_tok_s_mean: 6140.9,
      },
      totals: {
        requests: 2,
        prompt_tokens: 2937,
        reused: 2895,
        output_tokens: 4375,
        drafts_offered: 4258,
        drafts_accepted: 2614,
      },
      hardware: { gpu_mem_used: 23611703296 },
    },
    null,
    false,
    null,
    Date.now(),
  );
  assert.equal(jsonOnly.backend, 'tundra');
  assert.equal(jsonOnly.version, '0.3.1');
  assert.equal(jsonOnly.decodeTps, 239.8);
  assert.equal(jsonOnly.prefillTps, 6140.9);
  assert.equal(jsonOnly.observedContextTokens, 4416);
  assert.equal(jsonOnly.extra?.speculativeMode, 'dflash2');
  assert.equal(jsonOnly.extra?.kvCacheDtype, 'int8');
  assert.equal(jsonOnly.drafter, true);
  assert.equal(jsonOnly.promptIncludesCached, true);

  // 4. Unloaded & auth-gated /health-only fallback preserves empty residentModels and honest nulls
  const authGated = parseTundra(
    'gpu-1:8083',
    'gpu-1',
    8083,
    'direct',
    { ...health, loaded: false, api_key: true },
    null,
    null,
    null,
    null,
    true,
    null,
    Date.now(),
  );
  assert.equal(authGated.backend, 'tundra');
  assert.equal(authGated.version, '0.3.1');
  assert.deepEqual(authGated.residentModels, []);
  assert.deepEqual(authGated.currentlyActiveModels, []);
  assert.equal(authGated.decodeTps, null);
  assert.equal(authGated.prefillTps, null);
  assert.equal(authGated.extra?.authRequired, true);
});

test('EngineProbe.probePort fingerprints Tundra ahead of vLLM and Strata without misclassifying lookalikes', async () => {
  const node: import('../shared/types.ts').NodeConfig = {
    id: 'gpu-1',
    name: 'Linux GPU 1',
    platform: 'linux-gpu',
    host: '192.0.2.42',
    connection: 'ssh',
    enabled: true,
    order: 0,
  };

  const runProbe = async (
    routes: Record<string, { status: number; body: string; server?: string; contentType?: string }>,
    processHint: string | null,
  ) => {
    const probe = new EngineProbe();
    (
      probe as unknown as {
        fetchEndpoint: (
          n: import('../shared/types.ts').NodeConfig,
          h: string | null,
          t: { port: number; processHint: string | null; loopbackOnly: boolean; pids: number[] },
          urlPath: string,
        ) => Promise<{
          res: { status: number; body: string; server?: string; contentType?: string } | null;
          via: import('../shared/types.ts').EngineVia;
          directHostProbed: string | null;
        }>;
      }
    ).fetchEndpoint = async (_n, _h, _t, urlPath) => ({
      res: routes[urlPath] ?? null,
      via: 'direct',
      directHostProbed: '192.0.2.42',
    });

    const out = await (
      probe as unknown as {
        probePort: (
          n: import('../shared/types.ts').NodeConfig,
          h: string | null,
          t: { port: number; processHint: string | null; loopbackOnly: boolean; pids: number[] },
          c: import('../shared/types.ts').ContainerInfo[],
          d: number,
        ) => Promise<{ engine: import('../shared/types.ts').EngineSnapshot } | null>;
      }
    ).probePort(
      node,
      '192.0.2.42',
      { port: 8080, processHint, loopbackOnly: false, pids: [100] },
      [],
      Date.now() + 5000,
    );
    return out?.engine ?? null;
  };

  // Positive: Tundra emitting vllm:* + tundra:* metrics must classify as tundra (not vllm or strata)
  const tundraEng = await runProbe(
    {
      '/health': {
        status: 200,
        server: 'tundra',
        contentType: 'application/json',
        body: JSON.stringify({
          status: 'ok',
          service: 'tundra',
          version: '0.3.1',
          model: 'qwen4',
          loaded: true,
          max_context: 262144,
        }),
      },
      '/v1/models': {
        status: 200,
        server: 'tundra',
        contentType: 'application/json',
        body: JSON.stringify({ data: [{ id: 'qwen4', owned_by: 'tundra', max_model_len: 262144 }] }),
      },
      '/metrics': {
        status: 200,
        server: 'tundra',
        contentType: 'text/plain; version=0.0.4',
        body: [
          'vllm:num_requests_running{model_name="qwen4"} 0',
          'vllm:prompt_tokens_total{model_name="qwen4"} 100',
          'vllm:generation_tokens_total{model_name="qwen4"} 200',
          'tundra:live_state{model_name="qwen4",state="idle"} 1',
          'tundra:last_decode_tok_s{model_name="qwen4"} 294.0',
        ].join('\n'),
      },
      '/v1/status': {
        status: 200,
        server: 'tundra',
        contentType: 'application/json',
        body: JSON.stringify({
          service: 'tundra',
          product: 'Tundra',
          product_version: '0.3.1',
          engine: '0.1.95',
          model: 'qwen4',
          loaded: true,
          uptime_s: 120,
          kv: { engine: ['--kv', 'int8'], effective: 'q8' },
        }),
      },
    },
    'python3',
  );
  assert.equal(tundraEng?.backend, 'tundra');
  assert.equal(tundraEng?.version, '0.3.1');
  assert.equal(tundraEng?.extra?.kvCacheDtype, 'int8');
  assert.equal(tundraEng?.uptimeSec, 120);

  // Negative lookalike 1: plain vLLM with vllm:* metrics must stay vllm
  const vllmEng = await runProbe(
    {
      '/health': { status: 200, body: '' },
      '/v1/models': {
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ data: [{ id: 'Qwen/Qwen3-32B', owned_by: 'vllm' }] }),
      },
      '/metrics': {
        status: 200,
        contentType: 'text/plain; version=0.0.4',
        body: [
          'vllm:num_requests_running{model_name="Qwen/Qwen3-32B"} 0',
          'vllm:prompt_tokens_total{model_name="Qwen/Qwen3-32B"} 50',
          'vllm:generation_tokens_total{model_name="Qwen/Qwen3-32B"} 80',
        ].join('\n'),
      },
    },
    'python3',
  );
  assert.equal(vllmEng?.backend, 'vllm');

  // Negative lookalike 2: Strata with strata:* + vllm:* metrics must stay strata
  const strataEng = await runProbe(
    {
      '/health': {
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ status: 'ok', service: 'strata', model: 'inkling', loaded: true }),
      },
      '/v1/models': {
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ data: [{ id: 'inkling', owned_by: 'strata' }] }),
      },
      '/metrics': {
        status: 200,
        contentType: 'text/plain; version=0.0.4',
        body: [
          'vllm:num_requests_running{model_name="inkling"} 0',
          'strata:live_state{model_name="inkling",state="idle"} 1',
        ].join('\n'),
      },
      '/v1/status': {
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ service: 'strata', model: 'inkling', loaded: true, uptime_s: 60 }),
      },
    },
    'python3',
  );
  assert.equal(strataEng?.backend, 'strata');
});

test('isTundraServerCmdline and DgxCollector detect Python-wrapped and native Tundra without lookalike false positives', () => {
  // Positive cases
  assert.equal(
    isTundraServerCmdline('python3 /opt/tundra/terminal/strata.py serve --config qwen4.json'),
    true,
  );
  assert.equal(
    isTundraServerCmdline('/opt/tundra/.venv/bin/python3 /opt/tundra/terminal/tundra.py serve --port 9080'),
    true,
  );
  assert.equal(
    isTundraServerCmdline('/usr/bin/python3 -m serve.server --engine tundra --port 9080'),
    true,
  );
  assert.equal(isTundraServerCmdline('/opt/tundra/tundra --serve --pack /opt/tundra/pack'), true);
  assert.equal(isTundraServerCmdline('/usr/local/bin/tundra-server --port 9080'), true);

  // Negative / lookalike cases
  assert.equal(
    isTundraServerCmdline('/opt/tundra/tundra-vision --mmproj /opt/tundra/mmproj.gguf'),
    false,
  );
  assert.equal(
    isTundraServerCmdline('/usr/bin/python3 -m serve.server --engine strata --port 11500'),
    false,
  );
  assert.equal(
    isTundraServerCmdline('bash -c "/opt/tundra/tundra --serve"'),
    false,
  );
  assert.equal(isTundraServerCmdline('/usr/bin/python3 -m http.server 9081'), false);

  const probe = new EngineProbe();
  const cfg = {
    id: 'gpu-tundra-1',
    name: 'GPU Tundra 1',
    platform: 'linux-gpu' as const,
    host: '192.0.2.42',
    connection: 'ssh' as const,
    enabled: true,
    order: 0,
  };
  const collector = new DgxCollector(cfg, probe);
  try {
    const slowStdout = [
      '===STATIC===',
      'HOSTNAME|gpu-1',
      '===IPADDR===',
      '===LINKS===',
      '===DOCKER_STATUS===',
      'missing',
      '===DOCKER===',
      '===PORTS===',
      'State  Recv-Q Send-Q Local Address:Port Peer Address:Port Process',
      'LISTEN 0 256 0.0.0.0:9080 0.0.0.0:* users:(("python3",pid=5101,fd=18))',
      'LISTEN 0 128 127.0.0.1:9081 0.0.0.0:* users:(("python3",pid=5102,fd=10))',
      '===PORT_PROC_ARGS===',
      'PPROC|5101|python3 /opt/tundra/terminal/strata.py serve --config qwen4.json',
      'PPROC|5102|/usr/bin/python3 -m http.server 9081',
    ].join('\n');

    (
      collector as unknown as {
        parseSlowPoll: (stdout: string, now: number) => void;
      }
    ).parseSlowPoll(slowStdout, Date.now());

    const listeningPorts = (
      collector as unknown as {
        slowCache: { listeningPorts: import('../shared/types.ts').ListeningPort[] };
      }
    ).slowCache.listeningPorts;

    assert.equal(listeningPorts.find((p) => p.port === 9080)?.process, 'tundra');
    assert.equal(listeningPorts.find((p) => p.port === 9081)?.process, 'python3');

    const targets = probe.discoverTargets(cfg, listeningPorts);
    assert.deepEqual(
      targets.map((t) => ({ port: t.port, processHint: t.processHint, loopbackOnly: t.loopbackOnly })),
      [{ port: 9080, processHint: 'tundra', loopbackOnly: false }],
    );
  } finally {
    collector.dispose();
  }
});

test('extractTundraGgufModelName and applyTundraGgufModelName upgrade short aliases while preserving servedModel and enforcing ambiguity guards', () => {
  const tundraCmd =
    '/opt/tundra/tundra --serve --pack /opt/tundra/models/qwen4/pack-frost3.5 --native /opt/tundra/models/qwen4/Qwen4-35B-A3B-FROST3.5-00001-of-00002.gguf --ple-gguf /opt/tundra/models/qwen4/Qwen4-35B-A3B-FROST3.5-00002-of-00002.gguf --mmproj /opt/tundra/models/qwen4/mmproj-F16.gguf';
  assert.equal(extractTundraGgufModelName(tundraCmd), 'Qwen4-35B-A3B-FROST3.5');
  assert.equal(
    extractTundraGgufModelName(
      '/opt/tundra/tundra-vision --mmproj /opt/tundra/mmproj-F16.gguf --draft-model /opt/tundra/dflash2.gguf',
    ),
    null,
  );

  const makeTundraSnap = (model: string, family: string | null = 'qwen4'): import('../shared/types.ts').EngineSnapshot => ({
    id: 'gpu-1:8080',
    nodeId: 'gpu-1',
    port: 8080,
    via: 'direct',
    backend: 'tundra',
    version: '0.3.1',
    role: 'standalone',
    peerNodeId: null,
    clusterGroup: null,
    tpSize: null,
    status: 'online',
    model,
    models: [model],
    activeModels: [model],
    currentlyActiveModels: [model],
    residentModels: [model],
    promptIncludesCached: true,
    contextLength: 262144,
    modalities: ['text', 'vision'],
    vision: true,
    drafter: true,
    parallelSlots: 1,
    slots: { total: 1, running: 0, waiting: 0, prefilling: 0, decoding: 0, idle: 1 },
    decodeTps: 0,
    prefillTps: 0,
    cachedPrefillTps: null,
    kvCachePct: 0,
    kvCacheUsedBytes: null,
    kvCacheTotalBytes: null,
    kvPagesTotal: null,
    kvPagesFree: null,
    kvPagesCached: null,
    prefixCacheHitPct: 98.6,
    mtpDraftedTotal: 100,
    mtpAcceptedTotal: 60,
    mtpAcceptPct: 60,
    ttftMedianSec: 0.08,
    ttftP95Sec: 0.24,
    tpotMedianSec: null,
    promptTokensTotal: 100,
    cachedTokensTotal: 90,
    outputTokensTotal: 200,
    activeRequests: 0,
    deviceMemBytes: 20_000_000_000,
    deviceMemPeakBytes: null,
    uptimeSec: 120,
    containerName: null,
    extra: { family },
  });

  // Positive: short alias 'qwen4' upgrades to GGUF display name while preserving servedModel='qwen4'
  const eng = makeTundraSnap('qwen4');
  assert.equal(applyTundraGgufModelName(eng, tundraCmd), true);
  assert.equal(eng.model, 'Qwen4-35B-A3B-FROST3.5');
  assert.deepEqual(eng.models, ['Qwen4-35B-A3B-FROST3.5']);
  assert.deepEqual(eng.residentModels, ['Qwen4-35B-A3B-FROST3.5']);
  assert.deepEqual(eng.activeModels, ['Qwen4-35B-A3B-FROST3.5']);
  assert.deepEqual(eng.currentlyActiveModels, ['Qwen4-35B-A3B-FROST3.5']);
  assert.equal(eng.servedModel, 'qwen4');
  assert.deepEqual(eng.servedModels, ['qwen4']);
  assert.equal(eng.extra?.servedModel, 'qwen4');

  // Negative: unrelated custom alias (not matching family or GGUF prefix) is NOT overridden
  const customEng = makeTundraSnap('custom-prod-alias', 'qwen4');
  assert.equal(applyTundraGgufModelName(customEng, tundraCmd), false);
  assert.equal(customEng.model, 'custom-prod-alias');
  assert.equal(customEng.servedModel, undefined);

  // DgxCollector integration: single Tundra engine + single GPU process upgrades; 2 GPU processes refuse to guess
  const probe = new EngineProbe();
  const cfg = {
    id: 'gpu-tundra-2',
    name: 'GPU Tundra 2',
    platform: 'linux-gpu' as const,
    host: '192.0.2.43',
    connection: 'ssh' as const,
    enabled: true,
    order: 0,
  };
  const collector = new DgxCollector(cfg, probe);
  try {
    const detect = (
      collector as unknown as {
        detectFollowerAndSidecars: (
          c: typeof cfg,
          engines: import('../shared/types.ts').EngineSnapshot[],
          containers: import('../shared/types.ts').ContainerInfo[],
          gpuProcs: import('../shared/types.ts').GpuProcess[],
          meta: Map<number, { etimesSec: number | null; cmdline: string }>,
          host: string | null,
        ) => { engines: import('../shared/types.ts').EngineSnapshot[] };
      }
    ).detectFollowerAndSidecars.bind(collector);

    const singleOut = detect(
      cfg,
      [makeTundraSnap('qwen4')],
      [],
      [{ pid: 243041, name: '/opt/tundra/tundra', gpuMemMiB: 20882 }],
      new Map([[243041, { etimesSec: 300, cmdline: tundraCmd }]]),
      '192.0.2.43',
    );
    assert.equal(singleOut.engines[0].model, 'Qwen4-35B-A3B-FROST3.5');
    assert.equal(singleOut.engines[0].servedModel, 'qwen4');

    const ambiguousOut = detect(
      cfg,
      [makeTundraSnap('qwen4')],
      [],
      [
        { pid: 243041, name: '/opt/tundra/tundra', gpuMemMiB: 10000 },
        { pid: 243042, name: '/opt/tundra/tundra', gpuMemMiB: 10000 },
      ],
      new Map([
        [243041, { etimesSec: 300, cmdline: tundraCmd }],
        [243042, { etimesSec: 300, cmdline: '/opt/tundra/tundra --serve --native /opt/tundra/Other-Model.gguf' }],
      ]),
      '192.0.2.43',
    );
    assert.equal(ambiguousOut.engines[0].model, 'qwen4');
    assert.equal(ambiguousOut.engines[0].servedModel, undefined);
  } finally {
    collector.dispose();
  }
});

test('PR #2 review regressions: Tundra process/container ownership, auxiliary GGUF exclusion, coherent activity/unload, and HTTP fingerprint precedence', async () => {
  // 1. Auxiliary GGUF exclusion (--cvec SteeringVector.gguf must never become model name)
  assert.equal(
    extractTundraGgufModelName('tundra serve --config qwen4.json --cvec /models/SteeringVector.gguf'),
    null,
  );
  assert.equal(
    extractTundraGgufModelName(
      'tundra --serve --native /models/Qwen4-35B-A3B-FROST3.5-00001-of-00002.gguf --cvec /models/SteeringVector.gguf',
    ),
    'Qwen4-35B-A3B-FROST3.5',
  );

  // 2. Incidental /tundra/ config path must not hijack Strata in isTundraServerCmdline
  assert.equal(
    isTundraServerCmdline(
      '/usr/bin/python3 -m serve.server --engine strata --config /home/ops/tundra/config.json',
    ),
    false,
  );
  assert.equal(
    isTundraServerCmdline(
      'llama-server --port 9999 --model /models/tundra/Unrelated-Llama.gguf',
    ),
    false,
  );

  // 3. Parse regressions: missing /metrics + /v1/status in_flight=1, mixed JSON-generating + Prom-idle,
  //    and /v1/models-only status.value="unloaded"
  const probe = new EngineProbe();
  type ParseTundraFn = (
    engineId: string,
    nodeId: string,
    port: number,
    via: import('../shared/types.ts').EngineVia,
    health: Record<string, unknown> | null,
    modelsJson: Record<string, unknown> | null,
    prom: ReturnType<typeof parsePrometheusText> | null,
    metricsJson: Record<string, unknown> | null,
    statusJson: Record<string, unknown> | null,
    authBlocked: boolean,
    containerName: string | null,
    now: number,
  ) => import('../shared/types.ts').EngineSnapshot;
  const parseTundra = (probe as unknown as { parseTundra: ParseTundraFn }).parseTundra.bind(probe);

  // 3a. Missing /metrics + /v1/status activity.in_flight=1 & concurrency.serving=1 -> active, idle=0, unknown phase/TPS=null
  const statusOnlyActive = parseTundra(
    'gpu-1:8080',
    'gpu-1',
    8080,
    'direct',
    { status: 'ok', service: 'tundra', version: '0.3.1', model: 'qwen4', loaded: true },
    { data: [{ id: 'qwen4', owned_by: 'tundra' }] },
    null,
    null,
    {
      service: 'tundra',
      product_version: '0.3.1',
      model: 'qwen4',
      loaded: true,
      concurrency: { serving: 1, requested: 1 },
      activity: { requests: 5, in_flight: 1 },
    },
    false,
    null,
    Date.now(),
  );
  assert.equal(statusOnlyActive.slots.running, 1);
  assert.equal(statusOnlyActive.slots.idle, 0);
  assert.equal(statusOnlyActive.slots.waiting, 0);
  assert.equal(statusOnlyActive.slots.prefilling, null);
  assert.equal(statusOnlyActive.slots.decoding, null);
  assert.equal(statusOnlyActive.decodeTps, null);
  assert.equal(statusOnlyActive.prefillTps, null);
  assert.equal(statusOnlyActive.activeRequests, 1);
  assert.deepEqual(statusOnlyActive.currentlyActiveModels, ['qwen4']);

  // 3b. Earlier JSON generating at 48 TPS followed by newer Prometheus idle -> coherent idle (never decoding=1 & idle=1)
  const idleProm = parsePrometheusText(`
vllm:num_requests_running{model_name="qwen4"} 0
vllm:num_requests_waiting{model_name="qwen4"} 0
tundra:live_state{model_name="qwen4",state="idle"} 1
tundra:live_tok_s{model_name="qwen4"} 0
`);
  const mixedIdle = parseTundra(
    'gpu-1:8081',
    'gpu-1',
    8081,
    'ssh-tunnel',
    { status: 'ok', service: 'tundra', version: '0.3.1', model: 'qwen4', loaded: true },
    { data: [{ id: 'qwen4', owned_by: 'tundra' }] },
    idleProm,
    {
      product: 'Tundra',
      live: {
        state: 'generating',
        running: 1,
        tok_s: 48.0,
        slots: [{ state: 'generating' }],
      },
    },
    { service: 'tundra', model: 'qwen4', loaded: true, concurrency: { serving: 1, requested: 1 } },
    false,
    null,
    Date.now(),
  );
  assert.equal(mixedIdle.slots.running, 0);
  assert.equal(mixedIdle.slots.decoding, 0);
  assert.equal(mixedIdle.slots.prefilling, 0);
  assert.equal(mixedIdle.slots.idle, 1);
  assert.equal(mixedIdle.decodeTps, 0);
  assert.equal(mixedIdle.prefillTps, 0);
  assert.deepEqual(mixedIdle.currentlyActiveModels, []);

  // 3c. /v1/models-only with status.value="unloaded" must report residentModels=[] and loaded=false
  const catalogUnloaded = parseTundra(
    'gpu-1:8082',
    'gpu-1',
    8082,
    'direct',
    null,
    { data: [{ id: 'qwen4', owned_by: 'tundra', status: { value: 'unloaded' } }] },
    null,
    null,
    null,
    false,
    null,
    Date.now(),
  );
  assert.deepEqual(catalogUnloaded.residentModels, []);
  assert.deepEqual(catalogUnloaded.currentlyActiveModels, []);
  assert.equal(catalogUnloaded.extra?.loaded, false);
  assert.equal(catalogUnloaded.extra?.liveState, 'unloaded');

  // 4. probePort fingerprinting precedence & Luce /props suppression
  const node: import('../shared/types.ts').NodeConfig = {
    id: 'gpu-1',
    name: 'Linux GPU 1',
    platform: 'linux-gpu',
    host: '192.0.2.44',
    connection: 'ssh',
    enabled: true,
    order: 0,
  };
  const runProbeWithLog = async (
    routes: Record<string, { status: number; body: string; server?: string; contentType?: string }>,
    processHint: string | null,
    containers: import('../shared/types.ts').ContainerInfo[] = [],
  ) => {
    const requestedPaths: string[] = [];
    const p = new EngineProbe();
    (
      p as unknown as {
        fetchEndpoint: (
          n: import('../shared/types.ts').NodeConfig,
          h: string | null,
          t: { port: number; processHint: string | null; loopbackOnly: boolean; pids: number[] },
          urlPath: string,
        ) => Promise<{
          res: { status: number; body: string; server?: string; contentType?: string } | null;
          via: import('../shared/types.ts').EngineVia;
          directHostProbed: string | null;
        }>;
      }
    ).fetchEndpoint = async (_n, _h, _t, urlPath) => {
      requestedPaths.push(urlPath);
      return { res: routes[urlPath] ?? null, via: 'direct', directHostProbed: '192.0.2.44' };
    };
    const out = await (
      p as unknown as {
        probePort: (
          n: import('../shared/types.ts').NodeConfig,
          h: string | null,
          t: { port: number; processHint: string | null; loopbackOnly: boolean; pids: number[] },
          c: import('../shared/types.ts').ContainerInfo[],
          d: number,
        ) => Promise<{ engine: import('../shared/types.ts').EngineSnapshot } | null>;
      }
    ).probePort(
      node,
      '192.0.2.44',
      { port: 8080, processHint, loopbackOnly: false, pids: [100] },
      containers,
      Date.now() + 5000,
    );
    return { engine: out?.engine ?? null, requestedPaths };
  };

  // 4a. Weak processHint='tundra' must NOT override explicit Strata HTTP identity
  const strataWithWeakTundraHint = await runProbeWithLog(
    {
      '/health': { status: 200, contentType: 'application/json', body: JSON.stringify({ status: 'ok', service: 'strata', model: 'inkling', loaded: true }) },
      '/v1/models': { status: 200, contentType: 'application/json', body: JSON.stringify({ data: [{ id: 'inkling', owned_by: 'strata' }] }) },
      '/metrics': { status: 200, contentType: 'text/plain', body: 'vllm:num_requests_running{model_name="inkling"} 0\nstrata:live_state{model_name="inkling",state="idle"} 1\n' },
      '/v1/status': { status: 200, contentType: 'application/json', body: JSON.stringify({ service: 'strata', model: 'inkling', loaded: true }) },
    },
    'tundra',
  );
  assert.equal(strataWithWeakTundraHint.engine?.backend, 'strata');

  // 4b. Tundra container running --config nemochonk.json must NOT be misclassified as nemochonk when Tundra HTTP identity is strong
  const tundraWithNemochonkConfig = await runProbeWithLog(
    {
      '/health': { status: 200, server: 'tundra', contentType: 'application/json', body: JSON.stringify({ status: 'ok', service: 'tundra', version: '0.3.1', model: 'qwen4', loaded: true }) },
      '/v1/models': { status: 200, server: 'tundra', contentType: 'application/json', body: JSON.stringify({ data: [{ id: 'qwen4', owned_by: 'tundra' }] }) },
      '/metrics': { status: 200, server: 'tundra', contentType: 'text/plain', body: 'vllm:num_requests_running{model_name="qwen4"} 0\ntundra:live_state{model_name="qwen4",state="idle"} 1\n' },
      '/v1/status': { status: 200, server: 'tundra', contentType: 'application/json', body: JSON.stringify({ service: 'tundra', product_version: '0.3.1', model: 'qwen4', loaded: true }) },
    },
    'python3',
    [{
      id: 'c-tundra-1',
      name: 'tundra-srv',
      image: 'tundra:0.3.1',
      status: 'Up 1h',
      state: 'running',
      ports: '0.0.0.0:8080->8080/tcp',
      command: 'tundra serve --config nemochonk.json',
    }],
  );
  assert.equal(tundraWithNemochonkConfig.engine?.backend, 'tundra');

  // 4c. JSON /metrics product="Tundra" alone suppresses Luce /props probing
  const jsonProductOnly = await runProbeWithLog(
    {
      '/health': { status: 200, contentType: 'application/json', body: JSON.stringify({ status: 'ok' }) },
      '/v1/models': { status: 200, contentType: 'application/json', body: JSON.stringify({ data: [{ id: 'qwen4' }] }) },
      '/metrics': {
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ product: 'Tundra', product_version: '0.3.1', engine: { model: 'qwen4' }, live: { state: 'idle' } }),
      },
      '/v1/status': { status: 200, contentType: 'application/json', body: JSON.stringify({ service: 'tundra', model: 'qwen4', loaded: true }) },
    },
    'python3',
  );
  assert.equal(jsonProductOnly.engine?.backend, 'tundra');
  assert.equal(jsonProductOnly.requestedPaths.includes('/props'), false);

  // 5. DgxCollector ownership regressions: order-invariance on ambiguous Tundra GPU procs,
  //    unrelated llama-server --model /models/tundra/... rejection, tundra-vision container exclusion,
  //    and no reuse of one unbound container across multiple endpoints.
  const makeBareTundra = (port: number): import('../shared/types.ts').EngineSnapshot => ({
    id: `gpu-1:${port}`,
    nodeId: 'gpu-1',
    port,
    via: 'direct',
    backend: 'tundra',
    version: '0.3.1',
    role: 'standalone',
    peerNodeId: null,
    clusterGroup: null,
    tpSize: null,
    status: 'online',
    model: 'qwen4',
    models: ['qwen4'],
    activeModels: [],
    currentlyActiveModels: [],
    residentModels: ['qwen4'],
    promptIncludesCached: true,
    contextLength: 262144,
    modalities: ['text'],
    vision: null,
    drafter: null,
    parallelSlots: null,
    slots: { total: null, running: 0, waiting: 0, prefilling: 0, decoding: 0, idle: null },
    decodeTps: 0,
    prefillTps: 0,
    cachedPrefillTps: null,
    kvCachePct: 0,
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
    promptTokensTotal: null,
    cachedTokensTotal: null,
    outputTokensTotal: null,
    activeRequests: 0,
    deviceMemBytes: null,
    deviceMemPeakBytes: null,
    uptimeSec: null,
    containerName: null,
    extra: { family: 'qwen4' },
  });

  const collector = new DgxCollector(node, probe);
  try {
    const detect = (
      collector as unknown as {
        detectFollowerAndSidecars: (
          c: typeof node,
          engines: import('../shared/types.ts').EngineSnapshot[],
          containers: import('../shared/types.ts').ContainerInfo[],
          gpuProcs: import('../shared/types.ts').GpuProcess[],
          meta: Map<number, { etimesSec: number | null; cmdline: string }>,
          host: string | null,
        ) => { engines: import('../shared/types.ts').EngineSnapshot[] };
      }
    ).detectFollowerAndSidecars.bind(collector);

    // 5a. Reversing two ambiguous Tundra GPU processes yields identical null VRAM/uptime/vision/slots/TP/model
    const pA = { pid: 1001, name: '/opt/tundra/tundra', gpuMemMiB: 12000 };
    const pB = { pid: 1002, name: '/opt/tundra/tundra', gpuMemMiB: 20000 };
    const metaAB = new Map([
      [1001, { etimesSec: 111, cmdline: '/opt/tundra/tundra --serve --native /models/Qwen4-35B-A3B-FROST3.5.gguf --vision --world-size 2' }],
      [1002, { etimesSec: 999, cmdline: '/opt/tundra/tundra --serve --native /models/Qwen4-35B-A3B-FROST4.gguf --max-slots 8' }],
    ]);
    const forward = detect(node, [makeBareTundra(8080)], [], [pA, pB], metaAB, '192.0.2.44').engines[0];
    const reversed = detect(node, [makeBareTundra(8080)], [], [pB, pA], metaAB, '192.0.2.44').engines[0];
    assert.equal(forward.deviceMemBytes, null);
    assert.equal(forward.uptimeSec, null);
    assert.equal(forward.vision, null);
    assert.equal(forward.parallelSlots, null);
    assert.equal(forward.tpSize, null);
    assert.equal(forward.model, 'qwen4');
    assert.deepEqual(forward, reversed);

    // 5b. Unrelated llama-server with /models/tundra/ path must NOT enrich or rename Tundra
    const llamaMeta = new Map([
      [2001, { etimesSec: 500, cmdline: 'llama-server --port 9999 --model /models/tundra/Unrelated-Llama.gguf --vision --world-size 2' }],
    ]);
    const unrelatedOut = detect(
      node,
      [makeBareTundra(8080)],
      [],
      [{ pid: 2001, name: 'llama-server', gpuMemMiB: 18000 }],
      llamaMeta,
      '192.0.2.44',
    ).engines[0];
    assert.equal(unrelatedOut.model, 'qwen4');
    assert.equal(unrelatedOut.deviceMemBytes, null);
    assert.equal(unrelatedOut.uptimeSec, null);
    assert.equal(unrelatedOut.vision, null);
    assert.equal(unrelatedOut.tpSize, null);

    // 5c. tundra-vision sidecar container must NOT match Tundra container binding (allowing host GGUF upgrade)
    const visionContainer: import('../shared/types.ts').ContainerInfo = {
      id: 'c-vis',
      name: 'tundra-vision',
      image: 'local/tundra-vision:0.3.1',
      status: 'Up 1h',
      state: 'running',
      ports: '',
      command: '/opt/tundra/tundra-vision --mmproj /models/mmproj-F16.gguf',
    };
    assert.equal(resolveUniquePortContainer([visionContainer], 8080, 'tundra'), null);
    const withVisionSidecar = detect(
      node,
      [makeBareTundra(8080)],
      [visionContainer],
      [{ pid: 3001, name: '/opt/tundra/tundra', gpuMemMiB: 20882 }],
      new Map([[3001, { etimesSec: 300, cmdline: '/opt/tundra/tundra --serve --native /models/Qwen4-35B-A3B-FROST3.5-00001-of-00002.gguf' }]]),
      '192.0.2.44',
    ).engines[0];
    assert.equal(withVisionSidecar.model, 'Qwen4-35B-A3B-FROST3.5');
    assert.equal(withVisionSidecar.servedModel, 'qwen4');

    // 5d. One unbound Tundra container (no port mapping/flag) must NOT be assigned to multiple endpoints
    const unboundContainer: import('../shared/types.ts').ContainerInfo = {
      id: 'c-unbound',
      name: 'tundra-node',
      image: 'tundra:0.3.1',
      status: 'Up 1h',
      state: 'running',
      ports: '',
      command: 'tundra --serve --native /models/Qwen4-35B-A3B-FROST3.5.gguf --world-size 2',
    };
    const twoEndpoints = detect(
      node,
      [makeBareTundra(8080), makeBareTundra(8081)],
      [unboundContainer],
      [],
      new Map(),
      '192.0.2.44',
    ).engines;
    assert.equal(twoEndpoints[0].model, 'qwen4');
    assert.equal(twoEndpoints[0].tpSize, null);
    assert.equal(twoEndpoints[1].model, 'qwen4');
    assert.equal(twoEndpoints[1].tpSize, null);

    // 5e. Container explicitly publishing BOTH 8080 and 9080 -> 8080 enriches BOTH deterministically in either order (5118404309)
    const multiPortContainer: import('../shared/types.ts').ContainerInfo = {
      id: 'c-multiport',
      name: 'tundra-multi',
      image: 'tundra:0.3.1',
      status: 'Up 1h',
      state: 'running',
      ports: '0.0.0.0:8080->8080/tcp, 0.0.0.0:9080->8080/tcp',
      command: 'tundra --serve --native /models/Qwen4-35B-A3B-FROST3.5.gguf --world-size 2',
    };
    const mpForward = detect(
      node,
      [makeBareTundra(8080), makeBareTundra(9080)],
      [multiPortContainer],
      [],
      new Map(),
      '192.0.2.44',
    ).engines;
    const mpReversed = detect(
      node,
      [makeBareTundra(9080), makeBareTundra(8080)],
      [multiPortContainer],
      [],
      new Map(),
      '192.0.2.44',
    ).engines;
    for (const ep of [...mpForward, ...mpReversed]) {
      assert.equal(ep.model, 'Qwen4-35B-A3B-FROST3.5');
      assert.equal(ep.servedModel, 'qwen4');
      assert.equal(ep.tpSize, 2);
      assert.equal(ep.role, 'head');
    }

    // 5f. Unbound llama-server container referencing /models/tundra/ must NOT claim or rename native Tundra qwen4
    const llamaPathContainer: import('../shared/types.ts').ContainerInfo = {
      id: 'c-llama-path',
      name: 'llama-1',
      image: 'llama.cpp:latest',
      status: 'Up 1h',
      state: 'running',
      ports: '',
      command: 'llama-server --model /models/tundra/Qwen4-Wrong.gguf',
    };
    assert.equal(resolveUniquePortContainer([llamaPathContainer], 8080, 'tundra'), null);
    const nativeWithLlamaContainer = detect(
      node,
      [makeBareTundra(8080)],
      [llamaPathContainer],
      [],
      new Map(),
      '192.0.2.44',
    ).engines[0];
    assert.equal(nativeWithLlamaContainer.model, 'qwen4');
    assert.equal(nativeWithLlamaContainer.servedModel, undefined);
  } finally {
    collector.dispose();
  }

  // 6. Partial Prom (num_requests_running=1 only) preserves compatible JSON generating state/slots/48 TPS (5118404270)
  const partialProm = parsePrometheusText('vllm:num_requests_running{model_name="qwen4"} 1\n');
  const partialCompatible = parseTundra(
    'gpu-1:8083',
    'gpu-1',
    8083,
    'ssh-tunnel',
    { status: 'ok', service: 'tundra', version: '0.3.1', model: 'qwen4', loaded: true },
    { data: [{ id: 'qwen4', owned_by: 'tundra' }] },
    partialProm,
    {
      product: 'Tundra',
      live: {
        state: 'generating',
        running: 1,
        tok_s: 48.0,
        slots: [{ state: 'generating' }],
      },
    },
    { service: 'tundra', model: 'qwen4', loaded: true, concurrency: { serving: 1, requested: 1 } },
    false,
    null,
    Date.now(),
  );
  assert.equal(partialCompatible.slots.running, 1);
  assert.equal(partialCompatible.slots.decoding, 1);
  assert.equal(partialCompatible.slots.prefilling, 0);
  assert.equal(partialCompatible.slots.idle, 0);
  assert.equal(partialCompatible.decodeTps, 48);
  assert.equal(partialCompatible.extra?.liveState, 'generating');

  // 7. JSON generating (1234+123 tokens) followed by Prom reading a new request must NOT leak 1357 context/KV
  const readingProm = parsePrometheusText(`
vllm:num_requests_running{model_name="qwen4"} 1
tundra:live_state{model_name="qwen4",state="reading"} 1
`);
  const phaseMismatch = parseTundra(
    'gpu-1:8084',
    'gpu-1',
    8084,
    'ssh-tunnel',
    { status: 'ok', service: 'tundra', version: '0.3.1', model: 'qwen4', loaded: true, max_context: 262144 },
    { data: [{ id: 'qwen4', owned_by: 'tundra' }] },
    readingProm,
    {
      product: 'Tundra',
      live: {
        state: 'generating',
        running: 1,
        tok_s: 48.0,
        prompt_tokens: 1234,
        generated: 123,
      },
    },
    null,
    false,
    null,
    Date.now(),
  );
  assert.equal(phaseMismatch.slots.running, 1);
  assert.equal(phaseMismatch.slots.prefilling, 1);
  assert.equal(phaseMismatch.slots.decoding, 0);
  assert.equal(phaseMismatch.decodeTps, null);
  assert.equal(phaseMismatch.observedContextTokens, null);
  assert.equal(phaseMismatch.kvCachePct, null);

  // 8. Per-model catalog unloaded/unknown/loaded tracking (5118404282)
  const unloadedPlusUnknown = parseTundra(
    'gpu-1:8085',
    'gpu-1',
    8085,
    'direct',
    null,
    {
      data: [
        { id: 'qwen4', owned_by: 'tundra', status: { value: 'unloaded' } },
        { id: 'model-b', owned_by: 'tundra' },
      ],
    },
    null,
    null,
    null,
    false,
    null,
    Date.now(),
  );
  assert.equal(unloadedPlusUnknown.extra?.loaded, true);
  assert.deepEqual(unloadedPlusUnknown.residentModels, ['model-b']);

  const unloadedPlusLoaded = parseTundra(
    'gpu-1:8086',
    'gpu-1',
    8086,
    'direct',
    null,
    {
      data: [
        { id: 'qwen4', owned_by: 'tundra', status: { value: 'unloaded' } },
        { id: 'image-model', owned_by: 'tundra', status: { value: 'loaded' } },
      ],
    },
    null,
    null,
    null,
    false,
    null,
    Date.now(),
  );
  assert.equal(unloadedPlusLoaded.extra?.loaded, true);
  assert.deepEqual(unloadedPlusLoaded.residentModels, ['image-model']);

  // 9. Short inner-substring alias 'ro' / 'ros' must NOT match inside 'FROST' (5118404295)
  const shortAliasSnap = makeBareTundra(8087);
  shortAliasSnap.model = 'ro';
  shortAliasSnap.models = ['ro'];
  shortAliasSnap.residentModels = ['ro'];
  shortAliasSnap.extra = { family: null };
  assert.equal(
    applyTundraGgufModelName(shortAliasSnap, 'tundra --serve --native /models/Qwen4-35B-FROST.gguf'),
    false,
  );
  assert.equal(shortAliasSnap.model, 'ro');
  assert.equal(shortAliasSnap.servedModel, undefined);

  const innerSubstrSnap = makeBareTundra(8088);
  innerSubstrSnap.model = 'ros';
  innerSubstrSnap.models = ['ros'];
  innerSubstrSnap.residentModels = ['ros'];
  innerSubstrSnap.extra = { family: null };
  assert.equal(
    applyTundraGgufModelName(innerSubstrSnap, 'tundra --serve --native /models/Qwen4-35B-FROST.gguf'),
    false,
  );
  assert.equal(innerSubstrSnap.model, 'ros');
  assert.equal(innerSubstrSnap.servedModel, undefined);

  // 10. Concurrency mismatch between JSON generating (running=2, 2 generating slots, 1234+123)
  //     and newer Prom generating (running=1) must NOT yield decoding=2 or observedContextTokens=1357
  const promRunning1 = parsePrometheusText(`
vllm:num_requests_running{model_name="qwen4"} 1
tundra:live_state{model_name="qwen4",state="generating"} 1
`);
  const concurrencyMismatch = parseTundra(
    'gpu-1:8089',
    'gpu-1',
    8089,
    'ssh-tunnel',
    { status: 'ok', service: 'tundra', version: '0.3.1', model: 'qwen4', loaded: true, max_context: 262144 },
    { data: [{ id: 'qwen4', owned_by: 'tundra' }] },
    promRunning1,
    {
      product: 'Tundra',
      live: {
        state: 'generating',
        running: 2,
        parallel: 2,
        tok_s: 48.0,
        prompt_tokens: 1234,
        generated: 123,
        slots: [{ state: 'generating' }, { state: 'generating' }],
      },
    },
    null,
    false,
    null,
    Date.now(),
  );
  assert.equal(concurrencyMismatch.slots.total, 2);
  assert.equal(concurrencyMismatch.slots.running, 1);
  assert.equal(concurrencyMismatch.slots.decoding, 1);
  assert.equal(concurrencyMismatch.slots.prefilling, 0);
  assert.equal(concurrencyMismatch.slots.idle, 1);
  assert.equal(concurrencyMismatch.decodeTps, null);
  assert.equal(concurrencyMismatch.observedContextTokens, null);
  assert.equal(concurrencyMismatch.kvCachePct, null);

  // 11. Primary chat LLM unloaded (/health loaded=false + Prom live_state=unloaded) while independent
  //     image-generation model is explicitly status.value="loaded" in /v1/models -> preserves residentModels=['image-model']
  const unloadedPrimaryProm = parsePrometheusText(`
vllm:num_requests_running{model_name="qwen4"} 0
tundra:live_state{model_name="qwen4",state="unloaded"} 1
`);
  const unloadedWithImageModel = parseTundra(
    'gpu-1:8090',
    'gpu-1',
    8090,
    'direct',
    {
      status: 'ok',
      service: 'tundra',
      version: '0.3.1',
      model: 'qwen4',
      loaded: false,
      image_generation: true,
    },
    {
      data: [
        { id: 'qwen4', owned_by: 'tundra', status: { value: 'unloaded' } },
        { id: 'image-model', owned_by: 'tundra', status: { value: 'loaded' } },
      ],
    },
    unloadedPrimaryProm,
    null,
    null,
    false,
    null,
    Date.now(),
  );
  assert.equal(unloadedWithImageModel.extra?.loaded, false);
  assert.equal(unloadedWithImageModel.extra?.liveState, 'unloaded');
  assert.deepEqual(unloadedWithImageModel.currentlyActiveModels, []);
  assert.deepEqual(unloadedWithImageModel.residentModels, ['image-model']);
  assert.equal(unloadedWithImageModel.decodeTps, 0);
});

test('P2 #4: parseTensorFold separates catalog, loaded (residentModels), and active (currentlyActiveModels) using explicit loading evidence', () => {
  const probe = new EngineProbe();
  const parseTensorFold = (
    probe as unknown as {
      parseTensorFold: (
        engineId: string,
        nodeId: string,
        port: number,
        via: 'direct' | 'ssh-tunnel',
        health: Record<string, unknown> | null,
        modelsJson: Record<string, unknown> | null,
        prom: ReturnType<typeof parsePrometheusText> | null,
        containerName: string | null,
        now: number,
      ) => import('../shared/types.ts').EngineSnapshot;
    }
  ).parseTensorFold.bind(probe);

  const now = 1_750_000_000_000;
  const multiCatalog = {
    data: [
      { id: 'catalog-a', owned_by: 'localfrontier' },
      { id: 'catalog-b', owned_by: 'localfrontier' },
      { id: 'catalog-c', owned_by: 'localfrontier' },
    ],
  };

  // 1. Multi-model catalog with single positive model_info -> only that model is resident & active (never catalog[0])
  const subsetLoaded = parseTensorFold(
    'phone-1:tensorfold:8080',
    'phone-1',
    8080,
    'direct',
    { status: 'ok' },
    multiCatalog,
    parsePrometheusText(`
tensorfold:model_loaded 1
tensorfold:model_info{model="catalog-a",backend="metal"} 0
tensorfold:model_info{model="catalog-b",backend="metal"} 1
tensorfold:requests_running 1
`),
    null,
    now,
  );
  assert.deepEqual(subsetLoaded.models, ['catalog-a', 'catalog-b', 'catalog-c']);
  assert.equal(subsetLoaded.model, 'catalog-b');
  assert.deepEqual(subsetLoaded.residentModels, ['catalog-b']);
  assert.deepEqual(subsetLoaded.currentlyActiveModels, ['catalog-b']);
  assert.deepEqual(subsetLoaded.activeModels, ['catalog-b']);

  // 2. Multi-model catalog with 2 positive model_info entries and no health.model ->
  //    marks only those 2 resident (not catalog-c) and avoids guessing active model
  const twoLoaded = parseTensorFold(
    'phone-1:tensorfold:8081',
    'phone-1',
    8081,
    'direct',
    { status: 'ok' },
    multiCatalog,
    parsePrometheusText(`
tensorfold:model_loaded 1
tensorfold:model_info{model="catalog-a",backend="metal"} 1
tensorfold:model_info{model="catalog-b",backend="metal"} 1
tensorfold:requests_running 1
`),
    null,
    now,
  );
  assert.deepEqual(twoLoaded.models, ['catalog-a', 'catalog-b', 'catalog-c']);
  assert.deepEqual(twoLoaded.residentModels, ['catalog-a', 'catalog-b']);
  assert.deepEqual(twoLoaded.currentlyActiveModels, []);
  assert.deepEqual(twoLoaded.activeModels, []);

  // 3. Multi-model catalog with zero loading evidence (no model_info, no health.model) ->
  //    never marks entire catalog resident or active
  const noEvidence = parseTensorFold(
    'phone-1:tensorfold:8082',
    'phone-1',
    8082,
    'direct',
    { status: 'ok' },
    multiCatalog,
    parsePrometheusText(`
tensorfold:up 1
tensorfold:requests_running 1
`),
    null,
    now,
  );
  assert.deepEqual(noEvidence.models, ['catalog-a', 'catalog-b', 'catalog-c']);
  assert.deepEqual(noEvidence.residentModels, []);
  assert.deepEqual(noEvidence.currentlyActiveModels, []);
  assert.deepEqual(noEvidence.activeModels, []);

  // 4. tensorfold:model_loaded === 0 -> BOTH residentModels AND currentlyActiveModels are empty
  //    even if requests_running / http_requests_active / live decode_tokens_per_second are non-zero
  const unloadedWithActivity = parseTensorFold(
    'phone-1:tensorfold:8083',
    'phone-1',
    8083,
    'direct',
    { status: 'ok', model: 'catalog-b', live: { decode_tokens_per_second: 18.5 } },
    multiCatalog,
    parsePrometheusText(`
tensorfold:model_loaded 0
tensorfold:model_info{model="catalog-b",backend="metal"} 1
tensorfold:requests_running 1
tensorfold:http_requests_active 2
`),
    null,
    now,
  );
  assert.deepEqual(unloadedWithActivity.models, ['catalog-a', 'catalog-b', 'catalog-c']);
  assert.deepEqual(unloadedWithActivity.residentModels, []);
  assert.deepEqual(unloadedWithActivity.currentlyActiveModels, []);
  assert.deepEqual(unloadedWithActivity.activeModels, []);
});

test('LiteLLM proxy is excluded from auto-discovery, explicit/dual-stack/Docker/HTTP paths, and EngineBackend validation (Issue #17)', async (t) => {
  const { isValidEngineBackend } = await import('../shared/comparisons.ts');
  const { HttpInferenceCollector } = await import('../server/collectors/httpInferenceCollector.ts');
  assert.equal(isValidEngineBackend('litellm'), false);

  const probedUrls: string[] = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = (async (input: string | URL | Request) => {
    const url = String(input);
    probedUrls.push(url);
    return new Response(
      JSON.stringify({
        object: 'list',
        data: [{ id: 'proxied-model', object: 'model' }],
      }),
      { status: 200, headers: { 'content-type': 'application/json' } },
    );
  }) as typeof fetch;
  t.after(() => {
    globalThis.fetch = origFetch;
  });

  const probe = new EngineProbe();
  const baseNode: import('../shared/types.ts').NodeConfig = {
    id: 'gpu-1',
    name: 'GPU 1',
    platform: 'linux-gpu',
    host: '192.0.2.21',
    connection: 'local',
    enabled: true,
    order: 0,
  };

  // 1. Default :4000 (generic python) and litellm process on :8000 -> skipped with 0 HTTP probes
  assert.deepEqual(
    await probe.probeNodeEngines(
      baseNode,
      '192.0.2.21',
      [
        { port: 4000, bind: '0.0.0.0', process: 'python3', pid: 4001 },
        { port: 8000, bind: '0.0.0.0', process: 'litellm', pid: 4002 },
      ],
      [],
      '192.0.2.21',
    ),
    [],
  );

  // 2. litellm on :8000 even when explicitly listed in llmPorts -> port-level exclusion, 0 probes
  assert.deepEqual(
    await probe.probeNodeEngines(
      { ...baseNode, llmPorts: [8000] },
      '192.0.2.21',
      [{ port: 8000, bind: '0.0.0.0', process: 'litellm', pid: 4002 }],
      [],
      '192.0.2.21',
    ),
    [],
  );

  // 3. Dual-stack listeners on :8000 where one row identifies litellm -> port-level exclusion, 0 probes
  assert.deepEqual(
    await probe.probeNodeEngines(
      baseNode,
      '192.0.2.21',
      [
        { port: 8000, bind: '0.0.0.0', process: null, pid: null },
        { port: 8000, bind: '::', process: 'litellm', pid: 4003 },
      ],
      [],
      '192.0.2.21',
    ),
    [],
  );

  // 4. Docker-published :8000 with uniquely matched LiteLLM container (standard image,
  //    registry:port image, and shell-wrapped exec / python -m commands) -> excluded with 0 HTTP probes
  for (const dockerCase of [
    {
      id: 'c-lite-ghcr',
      name: 'litellm-proxy',
      image: 'ghcr.io/berriai/litellm:main-stable',
      command: 'litellm --port 4000',
    },
    {
      id: 'c-lite-reg-port',
      name: 'api-gateway',
      image: 'registry.example:5000/team/litellm:stable',
      command: '/entrypoint.sh',
    },
    {
      id: 'c-lite-sh-exec',
      name: 'api-gateway',
      image: 'python:3.12-slim',
      command: "sh -c 'exec litellm --port 4000'",
    },
    {
      id: 'c-lite-sh-py',
      name: 'api-gateway',
      image: 'python:3.12-slim',
      command: "sh -c 'python -m litellm --port 4000'",
    },
  ]) {
    assert.deepEqual(
      await probe.probeNodeEngines(
        baseNode,
        '192.0.2.21',
        [{ port: 8000, bind: '0.0.0.0', process: 'docker-proxy', pid: 4004 }],
        [
          {
            ...dockerCase,
            state: 'running',
            status: 'Up 2 hours',
            ports: '0.0.0.0:8000->4000/tcp',
          },
        ],
        '192.0.2.21',
      ),
      [],
      `${dockerCase.id} must be excluded before probing`,
    );
  }
  assert.deepEqual(probedUrls, []);

  // 5. P1: Explicit HTTP-only LiteLLM targets on :4000 (including Bearer-authenticated)
  //    exclude minimal {"status":"healthy","db":"connected"}, 503 with litellm_version,
  //    and skip /health on inconclusive 403/timeout responses (never trigger billable /health)
  for (const scenario of [
    {
      name: 'minimal-200',
      readyRes: {
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ status: 'healthy', db: 'connected' }),
      },
      expectEngines: 0,
      expectPaths: ['/health/readiness'],
    },
    {
      name: 'unhealthy-503-with-version',
      readyRes: {
        status: 503,
        contentType: 'application/json',
        body: JSON.stringify({ status: 'unhealthy', litellm_version: '1.55.0' }),
      },
      expectEngines: 0,
      expectPaths: ['/health/readiness'],
    },
    {
      name: 'readiness-403-inconclusive',
      readyRes: {
        status: 403,
        contentType: 'application/json',
        body: JSON.stringify({ error: 'forbidden' }),
      },
      modelsRes: {
        status: 403,
        contentType: 'application/json',
        body: JSON.stringify({ error: 'forbidden' }),
      },
      expectNoHealth: true,
    },
    {
      name: 'readiness-timeout-inconclusive',
      readyRes: null,
      modelsRes: null,
      expectEngines: 0,
      expectNoHealth: true,
    },
  ]) {
    const seenPaths: string[] = [];
    const seenAuthHeaders: (string | undefined)[] = [];
    const collector = new HttpInferenceCollector(
      {
        id: `proxy-4000-${scenario.name}`,
        name: `Proxy ${scenario.name}`,
        platform: 'http-endpoint',
        host: '192.0.2.40',
        connection: 'http',
        apiPort: 4000,
        apiKey: 'sk-test-origin-scoped',
        enabled: true,
        order: 1,
      },
      new EngineProbe(),
      {
        httpGet: async (_h, _p, urlPath, _timeoutMs, headers) => {
          seenPaths.push(urlPath);
          seenAuthHeaders.push(headers?.Authorization);
          if (urlPath === '/health/readiness') {
            return scenario.readyRes;
          }
          if (urlPath === '/v1/models' && 'modelsRes' in scenario) {
            return scenario.modelsRes ?? null;
          }
          return null;
        },
      },
    );
    const snap = await collector.poll();
    assert.equal(seenPaths.includes('/health'), false, `${scenario.name} must NEVER call /health`);
    if (scenario.expectPaths) {
      assert.deepEqual(seenPaths, scenario.expectPaths, scenario.name);
    }
    if (scenario.expectEngines !== undefined) {
      assert.equal(snap.engines.length, scenario.expectEngines, scenario.name);
    }
    assert.equal(seenAuthHeaders[0], 'Bearer sk-test-origin-scoped');
    collector.dispose();
  }

  // 6. Negative controls:
  // (a) Legitimate OpenAI-compatible inference server explicitly configured on :4000
  const legitPaths: string[] = [];
  const legitHttpCollector = new HttpInferenceCollector(
    {
      id: 'legit-4000',
      name: 'Legit 4000',
      platform: 'http-endpoint',
      host: '192.0.2.41',
      connection: 'http',
      apiPort: 4000,
      enabled: true,
      order: 2,
    },
    new EngineProbe(),
    {
      httpGet: async (_h, _p, urlPath) => {
        legitPaths.push(urlPath);
        if (urlPath === '/health/readiness') {
          return { status: 404, contentType: 'text/plain', body: 'not found' };
        }
        if (urlPath === '/health') {
          return {
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({ status: 'ok' }),
          };
        }
        if (urlPath === '/v1/models') {
          return {
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
              object: 'list',
              data: [{ id: 'local-inference-model', object: 'model' }],
            }),
          };
        }
        return null;
      },
    },
  );
  const legitSnap = await legitHttpCollector.poll();
  assert.equal(legitSnap.status, 'online');
  assert.equal(legitSnap.engines.length, 1);
  assert.equal(legitSnap.engines[0].backend, 'openai-compat');
  assert.equal(legitSnap.engines[0].model, 'local-inference-model');
  assert.ok(legitPaths.includes('/health/readiness'));
  assert.ok(legitPaths.includes('/health'));
  assert.ok(legitPaths.includes('/v1/models'));
  legitHttpCollector.dispose();

  // (b) P2 negative control: legitimate vLLM container with "--served-model-name litellm-backend"
  //     or container named "vllm-for-litellm" MUST NOT be excluded as a LiteLLM proxy
  const vllmLookalike = await probe.probeNodeEngines(
    baseNode,
    '192.0.2.21',
    [{ port: 8000, bind: '0.0.0.0', process: 'docker-proxy', pid: 4010 }],
    [
      {
        id: 'c-vllm-lookalike',
        name: 'vllm-for-litellm',
        image: 'vllm/vllm-openai:latest',
        state: 'running',
        status: 'Up 1 hour',
        command: 'vllm serve /models/example --served-model-name litellm-backend --port 8000',
        ports: '0.0.0.0:8000->8000/tcp',
      },
    ],
    '192.0.2.21',
  );
  assert.equal(vllmLookalike.length, 1);
  assert.equal(vllmLookalike[0].model, 'proxied-model');
});
