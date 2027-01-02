import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { EngineSnapshot, NodeConfig, NodeSnapshot } from '../shared/types.ts';
import {
  ConfigPersistenceError,
  ConfigStore,
  ConfigValidationError,
} from '../server/config.ts';
import { ClusterManager } from '../server/store/clusterManager.ts';
import { ActivityStore } from '../server/store/activityStore.ts';
import { HistoryStore } from '../server/store/historyStore.ts';
import { TokenStore } from '../server/store/tokenStore.ts';
import {
  computeSwappedNodeOrders,
  createFleetMutationGuard,
  deleteFleetNode,
  fetchFleetConfig,
  reorderFleetNodes,
  swapFleetNodeOrder,
  toggleFleetNodeEnabled,
  type FleetActionFetcher,
  type FleetActionFetchInit,
  type FleetMutationGuard,
} from '../web/src/lib/fleetManageActions.ts';
import {
  createNodeSaveController,
  type NodeSaveController,
} from '../web/src/lib/nodeSaveSession.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');

function makeNodeConfig(overrides: Partial<NodeConfig> & { id: string }): NodeConfig {
  return {
    name: overrides.name ?? overrides.id,
    platform: overrides.platform ?? 'apple-silicon',
    host: overrides.host ?? `${overrides.id}.local`,
    connection: overrides.connection ?? 'ssh',
    enabled: overrides.enabled ?? true,
    order: overrides.order ?? 0,
    ...overrides,
  };
}

function makeJsonResponse(status: number, body: unknown) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
  };
}

function makeEngine(overrides: Partial<EngineSnapshot> = {}): EngineSnapshot {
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
    decodeTps: 65,
    prefillTps: 240,
    cachedPrefillTps: null,
    kvCachePct: 18,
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
    promptTokensTotal: overrides.promptTokensTotal ?? 12_000,
    cachedTokensTotal: overrides.cachedTokensTotal ?? 2_000,
    outputTokensTotal: overrides.outputTokensTotal ?? 4_500,
    activeRequests: 1,
    deviceMemBytes: null,
    deviceMemPeakBytes: null,
    uptimeSec: 600,
    containerName: null,
    extra: {},
    ...overrides,
  };
}

// ---------------------------------------------------------------------------
// 1. deleteFleetNode
// ---------------------------------------------------------------------------

test('deleteFleetNode succeeds on 200, sets same-origin credentials, and includes Bearer header only when token provided', async () => {
  const calls: Array<{ url: string; init?: FleetActionFetchInit }> = [];
  const fetchImpl: FleetActionFetcher = async (url, init) => {
    calls.push({ url, init });
    return makeJsonResponse(200, { ok: true, id: 'studio-1' });
  };

  // Without token: Authorization header must be omitted
  const resNoToken = await deleteFleetNode({
    nodeId: 'studio-1',
    fetchImpl,
  });
  assert.equal(resNoToken.status, 'ok');
  if (resNoToken.status === 'ok') {
    assert.equal(resNoToken.data.id, 'studio-1');
  }
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, '/api/nodes/studio-1');
  assert.equal(calls[0].init?.method, 'DELETE');
  assert.equal(calls[0].init?.credentials, 'same-origin');
  assert.equal(calls[0].init?.headers?.Authorization, undefined);

  // With whitespace-only token: Authorization header must still be omitted
  await deleteFleetNode({
    nodeId: 'studio-1',
    adminToken: '   ',
    fetchImpl,
  });
  assert.equal(calls[1].init?.headers?.Authorization, undefined);

  // With valid token: Bearer header passed trimmed, nodeId URL-encoded
  const resWithToken = await deleteFleetNode({
    nodeId: 'node.a/b',
    adminToken: '  secret-admin-token  ',
    fetchImpl,
  });
  assert.equal(resWithToken.status, 'ok');
  assert.equal(calls[2].url, '/api/nodes/node.a%2Fb');
  assert.equal(calls[2].init?.headers?.Authorization, 'Bearer secret-admin-token');
});

test('deleteFleetNode classifies 401, 403 read-only, and 403 LAN-disabled errors cleanly', async () => {
  // 401 Unauthorized
  const res401 = await deleteFleetNode({
    nodeId: 'studio-1',
    fetchImpl: async () => makeJsonResponse(401, { error: 'Invalid admin token' }),
  });
  assert.equal(res401.status, 'error');
  if (res401.status === 'error') {
    assert.equal(res401.error.kind, 'unauthorized');
    assert.equal(res401.error.status, 401);
    assert.equal(res401.error.requiresAdminToken, true);
    assert.equal(res401.error.lanMutationsDisabled, false);
    assert.match(res401.error.message, /Invalid admin token/);
  }

  // 403 Read-only session with adminEnabled: true
  const res403ReadOnly = await deleteFleetNode({
    nodeId: 'studio-1',
    adminEnabled: true,
    isReadOnlySession: true,
    fetchImpl: async () =>
      makeJsonResponse(403, { error: 'Forbidden: read-only session cannot mutate nodes' }),
  });
  assert.equal(res403ReadOnly.status, 'error');
  if (res403ReadOnly.status === 'error') {
    assert.equal(res403ReadOnly.error.kind, 'forbidden-readonly');
    assert.equal(res403ReadOnly.error.status, 403);
    assert.equal(res403ReadOnly.error.requiresAdminToken, true);
    assert.equal(res403ReadOnly.error.lanMutationsDisabled, false);
  }

  // 403 Non-loopback LAN bind without POLYDASH_TOKEN (adminEnabled: false)
  const res403Lan = await deleteFleetNode({
    nodeId: 'studio-1',
    adminEnabled: false,
    fetchImpl: async () =>
      makeJsonResponse(403, {
        error: 'Mutations are disabled on non-loopback binds unless POLYDASH_TOKEN is configured',
      }),
  });
  assert.equal(res403Lan.status, 'error');
  if (res403Lan.status === 'error') {
    assert.equal(res403Lan.error.kind, 'forbidden-lan-disabled');
    assert.equal(res403Lan.error.status, 403);
    assert.equal(res403Lan.error.requiresAdminToken, false);
    assert.equal(res403Lan.error.lanMutationsDisabled, true);
  }
});

test('deleteFleetNode ignores pre-aborted and mid-flight aborted signals cleanly', async () => {
  // Pre-aborted signal must not invoke fetchImpl at all
  let fetchCalled = false;
  const preAborted = new AbortController();
  preAborted.abort();
  const resPre = await deleteFleetNode({
    nodeId: 'studio-1',
    signal: preAborted.signal,
    fetchImpl: async () => {
      fetchCalled = true;
      return makeJsonResponse(200, { ok: true });
    },
  });
  assert.equal(resPre.status, 'aborted');
  assert.equal(fetchCalled, false);

  // Mid-flight abort returns aborted cleanly
  const midController = new AbortController();
  const resMid = await deleteFleetNode({
    nodeId: 'studio-1',
    signal: midController.signal,
    fetchImpl: async (_url, init) => {
      assert.equal(init?.signal, midController.signal);
      midController.abort();
      const abortErr = new Error('The operation was aborted');
      abortErr.name = 'AbortError';
      throw abortErr;
    },
  });
  assert.equal(resMid.status, 'aborted');
});

// ---------------------------------------------------------------------------
// 2. toggleFleetNodeEnabled
// ---------------------------------------------------------------------------

test('toggleFleetNodeEnabled enables and disables via PATCH /api/nodes/:id and handles errors', async () => {
  const calls: Array<{ url: string; init?: FleetActionFetchInit }> = [];
  const fetchImpl: FleetActionFetcher = async (url, init) => {
    calls.push({ url, init });
    const parsed = JSON.parse(init?.body ?? '{}') as { enabled: boolean };
    return makeJsonResponse(
      200,
      makeNodeConfig({ id: 'spark-1', name: 'DGX Spark 1', enabled: parsed.enabled }),
    );
  };

  // Disable without token
  const resDisable = await toggleFleetNodeEnabled({
    nodeId: 'spark-1',
    enabled: false,
    fetchImpl,
  });
  assert.equal(resDisable.status, 'ok');
  if (resDisable.status === 'ok') {
    assert.equal(resDisable.data.enabled, false);
  }
  assert.equal(calls[0].url, '/api/nodes/spark-1');
  assert.equal(calls[0].init?.method, 'PATCH');
  assert.equal(calls[0].init?.credentials, 'same-origin');
  assert.equal(calls[0].init?.headers?.['Content-Type'], 'application/json');
  assert.equal(calls[0].init?.headers?.Authorization, undefined);
  assert.deepEqual(JSON.parse(calls[0].init?.body ?? '{}'), { enabled: false });

  // Re-enable with admin token
  const resEnable = await toggleFleetNodeEnabled({
    nodeId: 'spark-1',
    enabled: true,
    adminToken: 'tok-123',
    fetchImpl,
  });
  assert.equal(resEnable.status, 'ok');
  if (resEnable.status === 'ok') {
    assert.equal(resEnable.data.enabled, true);
  }
  assert.equal(calls[1].init?.headers?.Authorization, 'Bearer tok-123');
  assert.deepEqual(JSON.parse(calls[1].init?.body ?? '{}'), { enabled: true });

  // Error handling: 404 & network failure
  const res404 = await toggleFleetNodeEnabled({
    nodeId: 'missing-node',
    enabled: true,
    fetchImpl: async () => makeJsonResponse(404, { error: "Node 'missing-node' not found" }),
  });
  assert.equal(res404.status, 'error');
  if (res404.status === 'error') {
    assert.equal(res404.error.kind, 'not-found');
    assert.equal(res404.error.status, 404);
  }

  const resNet = await toggleFleetNodeEnabled({
    nodeId: 'spark-1',
    enabled: true,
    fetchImpl: async () => {
      throw new Error('ECONNREFUSED');
    },
  });
  assert.equal(resNet.status, 'error');
  if (resNet.status === 'error') {
    assert.equal(resNet.error.kind, 'network');
    assert.match(resNet.error.message, /ECONNREFUSED/);
  }
});

// ---------------------------------------------------------------------------
// 3. swapFleetNodeOrder, reorderFleetNodes & computeSwappedNodeOrders (P2-4)
// ---------------------------------------------------------------------------

test('swapFleetNodeOrder sends a single atomic POST /api/nodes/reorder with the complete orderedIds permutation', async () => {
  const nodes = [
    makeNodeConfig({ id: 'spark-1', order: 10 }),
    makeNodeConfig({ id: 'studio-1', order: 20 }),
    makeNodeConfig({ id: 'lucebox-1', order: 30 }),
  ];

  const requests: Array<{
    url: string;
    method?: string;
    credentials?: string;
    body: Record<string, unknown>;
    auth?: string;
  }> = [];
  const fetchImpl: FleetActionFetcher = async (url, init) => {
    const body = JSON.parse(init?.body ?? '{}') as { orderedIds: string[] };
    requests.push({
      url,
      method: init?.method,
      credentials: init?.credentials,
      body,
      auth: init?.headers?.Authorization,
    });
    const byId = new Map(nodes.map((n) => [n.id, n]));
    return makeJsonResponse(200, {
      ok: true,
      config: {
        pollIntervalMs: 2500,
        nodes: body.orderedIds.map((id, idx) => ({ ...byId.get(id)!, order: idx })),
      },
    });
  };

  const res = await swapFleetNodeOrder({
    nodes,
    indexA: 0,
    indexB: 1,
    adminToken: 'order-token',
    fetchImpl,
  });

  assert.equal(res.status, 'ok');
  if (res.status === 'ok') {
    assert.deepEqual(res.data.orderedIds, ['studio-1', 'spark-1', 'lucebox-1']);
    assert.deepEqual(
      res.data.nodes.map((n) => ({ id: n.id, order: n.order })),
      [
        { id: 'studio-1', order: 0 },
        { id: 'spark-1', order: 1 },
        { id: 'lucebox-1', order: 2 },
      ],
    );
  }

  // Strictly ONE atomic POST /api/nodes/reorder call (never multiple sequential PATCHes)
  assert.equal(requests.length, 1);
  assert.deepEqual(requests[0], {
    url: '/api/nodes/reorder',
    method: 'POST',
    credentials: 'same-origin',
    body: { orderedIds: ['studio-1', 'spark-1', 'lucebox-1'] },
    auth: 'Bearer order-token',
  });
});

test('swapFleetNodeOrder normalizes duplicate and missing order values cleanly in one POST request', async () => {
  // Duplicate orders: all 0
  const dupNodes = [
    makeNodeConfig({ id: 'a', order: 0 }),
    makeNodeConfig({ id: 'b', order: 0 }),
    makeNodeConfig({ id: 'c', order: 0 }),
  ];

  const reorderCalls: Array<{ url: string; method?: string; orderedIds: string[] }> = [];
  const resDup = await swapFleetNodeOrder({
    nodes: dupNodes,
    indexA: 0,
    indexB: 1,
    fetchImpl: async (url, init) => {
      const body = JSON.parse(init?.body ?? '{}') as { orderedIds: string[] };
      reorderCalls.push({ url, method: init?.method, orderedIds: body.orderedIds });
      return makeJsonResponse(200, { ok: true });
    },
  });

  assert.equal(resDup.status, 'ok');
  if (resDup.status === 'ok') {
    assert.deepEqual(
      resDup.data.nodes.map((n) => ({ id: n.id, order: n.order })),
      [
        { id: 'b', order: 0 },
        { id: 'a', order: 1 },
        { id: 'c', order: 2 },
      ],
    );
  }
  assert.deepEqual(reorderCalls, [
    { url: '/api/nodes/reorder', method: 'POST', orderedIds: ['b', 'a', 'c'] },
  ]);

  // Missing / non-integer order values
  const missingOrderNodes = [
    { ...makeNodeConfig({ id: 'x', order: 0 }), order: undefined as unknown as number },
    { ...makeNodeConfig({ id: 'y', order: 0 }), order: Number.NaN },
  ];
  const plan = computeSwappedNodeOrders(missingOrderNodes, 0, 1);
  assert.ok(plan);
  assert.deepEqual(plan.orderedIds, ['y', 'x']);
  assert.deepEqual(
    plan.nodes.map((n) => ({ id: n.id, order: n.order })),
    [
      { id: 'y', order: 0 },
      { id: 'x', order: 1 },
    ],
  );
  assert.deepEqual(plan.updates, [
    { id: 'y', order: 0 },
    { id: 'x', order: 1 },
  ]);

  // reorderFleetNodes classifies 400 validation errors cleanly
  const res400 = await reorderFleetNodes({
    orderedIds: ['a'],
    fetchImpl: async () =>
      makeJsonResponse(400, { error: 'orderedIds must include every configured node id' }),
  });
  assert.equal(res400.status, 'error');
  if (res400.status === 'error') {
    assert.equal(res400.error.kind, 'validation');
    assert.equal(res400.error.status, 400);
  }
});

test('swapFleetNodeOrder rejects out-of-bounds or identical indices without fetching', async () => {
  const nodes = [
    makeNodeConfig({ id: 'a', order: 0 }),
    makeNodeConfig({ id: 'b', order: 1 }),
  ];
  let called = false;
  const fetchImpl: FleetActionFetcher = async () => {
    called = true;
    return makeJsonResponse(200, {});
  };

  for (const [indexA, indexB] of [
    [-1, 0],
    [0, 2],
    [1, 1],
    [0.5, 1],
  ]) {
    const res = await swapFleetNodeOrder({ nodes, indexA, indexB, fetchImpl });
    assert.equal(res.status, 'error');
    if (res.status === 'error') {
      assert.equal(res.error.kind, 'validation');
    }
  }
  assert.equal(called, false);
});

// ---------------------------------------------------------------------------
// 4. fetchFleetConfig & createFleetMutationGuard
// ---------------------------------------------------------------------------

test('fetchFleetConfig sorts nodes by order and createFleetMutationGuard drops stale completions', async () => {
  const res = await fetchFleetConfig({
    fetchImpl: async (url, init) => {
      assert.equal(url, '/api/config');
      assert.equal(init?.credentials, 'same-origin');
      assert.equal(init?.cache, 'no-store');
      assert.equal(init?.headers?.Authorization, undefined);
      return makeJsonResponse(200, {
        pollIntervalMs: 2500,
        nodes: [
          makeNodeConfig({ id: 'third', order: 20 }),
          makeNodeConfig({ id: 'first', order: 5 }),
          makeNodeConfig({ id: 'second', order: 10 }),
        ],
      });
    },
  });
  assert.equal(res.status, 'ok');
  if (res.status === 'ok') {
    assert.deepEqual(
      res.data.nodes.map((n) => n.id),
      ['first', 'second', 'third'],
    );
  }

  // Guard drops stale completion when invalidated before promise resolves
  const guard = createFleetMutationGuard();
  let resolveSlow!: () => void;
  const slowDone = new Promise<void>((resolve) => {
    resolveSlow = resolve;
  });

  const runPromise = guard.run(async (signal) => {
    await slowDone;
    if (signal.aborted) return { status: 'aborted' };
    return { status: 'ok', data: 'completed' };
  });

  assert.equal(guard.isInFlight(), true);
  guard.invalidate();
  assert.equal(guard.isInFlight(), false);
  resolveSlow();

  const guardedResult = await runPromise;
  assert.equal(guardedResult.status, 'stale');

  // After unmount, new runs immediately return stale
  guard.unmount();
  assert.equal(guard.isMounted(), false);
  const afterUnmount = await guard.run(async () => ({ status: 'ok', data: 123 }));
  assert.equal(afterUnmount.status, 'stale');
});

// ---------------------------------------------------------------------------
// 5. End-to-end ConfigStore + ClusterManager delete preserves archived tokens
// ---------------------------------------------------------------------------

test('ConfigStore + ClusterManager deleting a node removes it from config/snapshot while preserving archived token totals', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-fleet-manage-e2e-'));
  const nodesFile = path.join(tmpDir, 'nodes.json');
  const tokensFile = path.join(tmpDir, 'tokens.json');
  const historyFile = path.join(tmpDir, 'history.json');
  const activityFile = path.join(tmpDir, 'activity.json');

  const configStore = new ConfigStore({ filePath: nodesFile });
  configStore.addNode({
    id: 'studio-1',
    name: 'Mac Studio 1',
    platform: 'apple-silicon',
    host: '192.0.2.21',
    connection: 'ssh',
    enabled: true,
    order: 0,
  });
  configStore.addNode({
    id: 'spark-1',
    name: 'DGX Spark 1',
    platform: 'dgx-spark',
    host: '192.0.2.11',
    connection: 'ssh',
    enabled: true,
    order: 1,
  });
  configStore.addNode({
    id: 'disabled-box',
    name: 'Disabled Box',
    platform: 'lucebox',
    host: '192.0.2.50',
    connection: 'http',
    enabled: false,
    order: 2,
  });

  const manager = new ClusterManager(configStore);
  const internal = manager as unknown as {
    historyStore: HistoryStore;
    tokenStore: TokenStore;
    activityStore: ActivityStore;
  };

  // Replace default persistent stores with isolated temp-dir stores (never touch repo config/)
  await Promise.all([
    internal.historyStore.dispose(),
    internal.tokenStore.dispose(),
    internal.activityStore.dispose(),
  ]);
  internal.historyStore = new HistoryStore({ filePath: historyFile });
  internal.tokenStore = new TokenStore({ filePath: tokensFile });
  internal.activityStore = new ActivityStore({ filePath: activityFile });

  try {
    // Record real token usage on both studio-1 (enabled) and disabled-box (previously observed before disable)
    internal.tokenStore.observeEngine(
      'studio-1',
      'Mac Studio 1',
      makeEngine({
        id: 'studio-1:mlx-serve:8080',
        nodeId: 'studio-1',
        model: 'Qwen3-32B-MLX-4bit',
        promptTokensTotal: 12_000,
        cachedTokensTotal: 2_000,
        outputTokensTotal: 4_500,
      }),
    );
    internal.tokenStore.observeEngine(
      'disabled-box',
      'Disabled Box',
      makeEngine({
        id: 'disabled-box:lucebox:8081',
        nodeId: 'disabled-box',
        backend: 'lucebox',
        model: 'Qwen3-14B',
        promptTokensTotal: 5_000,
        cachedTokensTotal: 1_000,
        outputTokensTotal: 1_500,
      }),
    );

    const beforeSummary = manager.getTokenSummary();
    assert.equal(beforeSummary.archivedRowCount, 0);
    assert.equal(beforeSummary.outputTokens, 6_000);
    assert.equal(beforeSummary.promptTokens, 17_000);

    // Delete enabled node studio-1 (exact same sequence as DELETE /api/nodes/:id)
    const removedStudio = configStore.removeNode('studio-1');
    assert.equal(removedStudio, true);
    manager.syncCollectors();

    // Verify removed from ConfigStore and persisted nodes.json
    const remainingIds = configStore.getNodes().map((n) => n.id);
    assert.deepEqual(remainingIds, ['spark-1', 'disabled-box']);
    const persisted = JSON.parse(fs.readFileSync(nodesFile, 'utf8')) as {
      nodes: NodeConfig[];
    };
    assert.deepEqual(
      persisted.nodes.map((n) => n.id),
      ['spark-1', 'disabled-box'],
    );

    // Verify removed from live snapshot (only enabled spark-1 remains)
    const snapAfterStudioDelete = manager.getLastSnapshot();
    assert.deepEqual(
      snapAfterStudioDelete.nodes.map((n) => n.id),
      ['spark-1'],
    );

    // Verify studio-1 token totals are archived (not lost!)
    const midSummary = manager.getTokenSummary();
    assert.equal(midSummary.archivedRowCount, 1);
    assert.equal(midSummary.archivedOutputTokens, 4_500);
    assert.equal(midSummary.archivedPromptTokens, 12_000);
    assert.equal(midSummary.archivedCachedTokens, 2_000);
    assert.equal(midSummary.outputTokens, 6_000);
    assert.equal(midSummary.promptTokens, 17_000);

    // Also delete the disabled node disabled-box and confirm its tokens archive too
    const removedDisabled = configStore.removeNode('disabled-box');
    assert.equal(removedDisabled, true);
    manager.syncCollectors();

    assert.deepEqual(
      configStore.getNodes().map((n) => n.id),
      ['spark-1'],
    );
    const finalSummary = manager.getTokenSummary();
    assert.equal(finalSummary.archivedRowCount, 2);
    assert.equal(finalSummary.archivedOutputTokens, 6_000);
    assert.equal(finalSummary.archivedPromptTokens, 17_000);
    assert.equal(finalSummary.archivedCachedTokens, 3_000);
    assert.equal(finalSummary.outputTokens, 6_000);
    assert.equal(finalSummary.promptTokens, 17_000);
  } finally {
    await manager.dispose();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('every node edit shows in the snapshot at once and records no telemetry twice', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-instant-edits-'));
  const configStore = new ConfigStore({ filePath: path.join(tmpDir, 'nodes.json') });
  for (const id of ['spark-1', 'spark-2', 'spark-3']) {
    configStore.addNode(
      makeNodeConfig({ id, platform: 'dgx-spark', host: `192.0.2.1${id.at(-1)}`, order: Number(id.at(-1)) }),
    );
  }
  const manager = new ClusterManager(configStore);
  const internal = manager as unknown as {
    schedulers: Map<string, { collector: { lastSnapshot: NodeSnapshot } }>;
    historyStore: HistoryStore;
    safePublishSnapshot(broadcastToClients: boolean): void;
  };
  // Never started, so nothing is polled: samples are written into the real collectors
  const sample = (seq: number, observedAt: number) => {
    for (const [id, { collector }] of internal.schedulers) {
      const engine = makeEngine({
        id: `${id}:mlx-serve:8080`,
        nodeId: id,
        outputTokensTotal: 1_000 * seq,
      });
      collector.lastSnapshot = {
        ...collector.lastSnapshot,
        status: 'online',
        initializing: false,
        error: null,
        observedAt,
        lastSeenTs: observedAt,
        sampleSeq: seq,
        engines: [engine],
      };
    }
  };
  const recorded = () => {
    const { summary, activity, achievementsSummary } = manager.getLastSnapshot();
    return {
      nodePoints: manager.getNodeHistory('spark-1', '2h').length,
      fleetPoints: internal.historyStore.getFleetHistory().length,
      outputTokens: summary.totalOutputTokens,
      problems: activity.filter((event) => event.severity !== 'info').length,
      nodeEvents: activity.filter((event) => event.nodeId !== null).length,
      badges: achievementsSummary?.unlockedCount,
    };
  };
  const ids = () => manager.getLastSnapshot().nodes.map((node) => node.id);
  let broadcasts = 0;

  try {
    const now = Date.now();
    sample(1, now - 2_500);
    internal.safePublishSnapshot(true);
    sample(2, now);
    internal.safePublishSnapshot(true);
    manager.onSnapshot(() => {
      broadcasts += 1;
    });
    const before = recorded();

    for (let i = 0; i < 20; i++) {
      configStore.updateNode('spark-1', { name: `Renamed ${i}` });
      manager.syncCollectors();
      assert.equal(manager.getLastSnapshot().nodes[0].name, `Renamed ${i}`);
    }
    configStore.reorderNodes(['spark-3', 'spark-1', 'spark-2']);
    manager.syncCollectors();
    assert.deepEqual(ids(), ['spark-3', 'spark-1', 'spark-2']);
    assert.deepEqual(recorded(), before);

    configStore.updateNode('spark-2', { enabled: false });
    manager.syncCollectors();
    assert.deepEqual(ids(), ['spark-3', 'spark-1']);
    assert.equal(manager.getLastSnapshot().summary.nodesDisabled, 1);

    configStore.updateNode('spark-2', { enabled: true });
    configStore.addNode(
      makeNodeConfig({ id: 'spark-4', platform: 'dgx-spark', host: '192.0.2.14', order: 9 }),
    );
    manager.syncCollectors();
    const { nodes, alerts } = manager.getLastSnapshot();
    assert.deepEqual(nodes.map((node) => node.id), ['spark-3', 'spark-1', 'spark-2', 'spark-4']);
    for (const node of nodes.slice(2)) {
      assert.equal(node.initializing, true, 'a node awaiting its first poll is not offline');
      assert.equal(node.stale, false);
    }
    assert.deepEqual(alerts, []);
    // The fourth node may unlock a fleet-size badge; nothing else may move
    assert.deepEqual({ ...recorded(), badges: before.badges }, before);

    configStore.removeNode('spark-3');
    manager.syncCollectors();
    assert.deepEqual(ids(), ['spark-1', 'spark-2', 'spark-4']);
    assert.equal(broadcasts, 0, 'other tabs keep the regular broadcast cadence');
  } finally {
    await manager.dispose();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 6. P2-2: React StrictMode double-effect replay & lock-during-mutation reset
// ---------------------------------------------------------------------------

test('P2-2: React StrictMode setup -> cleanup -> setup replay keeps FleetMutationGuard and NodeSaveController active for load and save', async () => {
  // Part A: Effect-scoped instance lifecycle (exact pattern used in FleetManagePage & AddNodeModal)
  const loadGuardRef: { current: FleetMutationGuard | null } = { current: null };
  const saveControllerRef: { current: NodeSaveController | null } = { current: null };
  let loadFetchCalls = 0;
  let saveFetchCalls = 0;
  let submitting = false;

  const runFleetEffect = () => {
    const loadGuard = createFleetMutationGuard();
    loadGuardRef.current = loadGuard;
    return () => {
      loadGuard.unmount();
      if (loadGuardRef.current === loadGuard) loadGuardRef.current = null;
    };
  };

  const runModalEffect = () => {
    const saveController = createNodeSaveController({
      fetcher: async () => {
        saveFetchCalls += 1;
        return makeJsonResponse(200, { ok: true });
      },
      onSubmittingChange: (next) => {
        submitting = next;
      },
    });
    saveControllerRef.current = saveController;
    return () => {
      saveController.unmount();
      if (saveControllerRef.current === saveController) saveControllerRef.current = null;
    };
  };

  // StrictMode mount #1 (setup)
  const cleanupFleet1 = runFleetEffect();
  const cleanupModal1 = runModalEffect();

  // Start an in-flight load during mount #1 that will be interrupted by StrictMode cleanup
  let resolveFirstLoad!: () => void;
  const firstLoadDeferred = new Promise<void>((resolve) => {
    resolveFirstLoad = resolve;
  });
  let firstSignalAborted = false;
  const load1Promise = loadGuardRef.current!.run(async (signal) => {
    loadFetchCalls += 1;
    await firstLoadDeferred;
    firstSignalAborted = signal.aborted;
    return { status: 'ok', data: 'first' };
  });

  // StrictMode simulated unmount (cleanup #1)
  cleanupFleet1();
  cleanupModal1();
  assert.equal(loadGuardRef.current === null, true);
  assert.equal(saveControllerRef.current === null, true);

  // StrictMode simulated remount (setup #2)
  const cleanupFleet2 = runFleetEffect();
  const cleanupModal2 = runModalEffect();
  const activeLoadGuard = loadGuardRef.current;
  const activeSaveController = saveControllerRef.current;
  assert.ok(activeLoadGuard !== null && activeLoadGuard.isMounted());
  assert.ok(activeSaveController !== null && activeSaveController.isMounted());

  // Resolve the interrupted mount #1 load late — must be dropped as stale
  resolveFirstLoad();
  const load1Result = await load1Promise;
  assert.equal(load1Result.status, 'stale');
  assert.equal(firstSignalAborted, true);

  // Subsequent load after StrictMode replay MUST issue a real network request and succeed
  const load2Result = await activeLoadGuard.run((signal) =>
    fetchFleetConfig({
      signal,
      fetchImpl: async () => {
        loadFetchCalls += 1;
        return makeJsonResponse(200, {
          pollIntervalMs: 2500,
          nodes: [makeNodeConfig({ id: 'studio-1', order: 0 })],
        });
      },
    }),
  );
  assert.equal(loadFetchCalls, 2);
  assert.equal(load2Result.status, 'ok');
  if (load2Result.status === 'ok') {
    assert.deepEqual(
      load2Result.data.nodes.map((n) => n.id),
      ['studio-1'],
    );
  }

  // Subsequent save after StrictMode replay MUST issue a real network request and succeed
  let savedCount = 0;
  let closedCount = 0;
  const saveResult = await activeSaveController.save({
    url: '/api/nodes',
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ id: 'studio-1', name: 'Studio 1', host: '192.0.2.21', platform: 'apple-silicon' }),
    refreshNow: async () => {},
    onSaved: () => {
      savedCount += 1;
    },
    onClose: () => {
      closedCount += 1;
    },
  });
  assert.equal(saveResult.status, 'saved');
  assert.equal(saveFetchCalls, 1);
  assert.equal(savedCount, 1);
  assert.equal(closedCount, 1);
  assert.equal(submitting, false);

  // Final real unmount cleans up the active instances
  cleanupFleet2();
  cleanupModal2();

  // Part B: Direct controller/guard mount() re-arming also recovers cleanly after unmount()
  const reusableGuard = createFleetMutationGuard();
  reusableGuard.unmount();
  assert.equal(reusableGuard.isMounted(), false);
  reusableGuard.mount();
  assert.equal(reusableGuard.isMounted(), true);
  const rearmedRun = await reusableGuard.run(async () => ({ status: 'ok', data: 'live' }));
  assert.deepEqual(rearmedRun, { status: 'ok', data: 'live' });

  let reusableSaves = 0;
  const reusableSave = createNodeSaveController({
    fetcher: async () => {
      reusableSaves += 1;
      return makeJsonResponse(200, { ok: true });
    },
  });
  reusableSave.unmount();
  assert.equal(reusableSave.isMounted(), false);
  reusableSave.mount();
  assert.equal(reusableSave.isMounted(), true);
  const rearmedSave = await reusableSave.save({
    url: '/api/nodes/studio-1',
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name: 'Renamed' }),
    refreshNow: async () => {},
    onClose: () => {},
  });
  assert.equal(rearmedSave.status, 'saved');
  assert.equal(reusableSaves, 1);
});

test('P2-2: locking session during in-flight toggle/reorder/delete resets busy flags so UI is never wedged after re-unlock', async () => {
  let busyNodeId: string | null = null;
  let reordering = false;
  let deletingId: string | null = null;
  const anyMutationBusy = () =>
    busyNodeId !== null || reordering || deletingId !== null;

  const actionGuard = createFleetMutationGuard({
    onInvalidate: () => {
      busyNodeId = null;
      reordering = false;
      deletingId = null;
    },
  });

  // 1. Start an in-flight toggle mutation
  let resolveToggle!: () => void;
  const toggleDeferred = new Promise<void>((resolve) => {
    resolveToggle = resolve;
  });
  busyNodeId = 'studio-1';
  const togglePromise = actionGuard.run(async (signal) => {
    await toggleDeferred;
    if (signal.aborted) return { status: 'aborted' };
    return { status: 'ok', data: makeNodeConfig({ id: 'studio-1', enabled: false }) };
  });
  assert.equal(anyMutationBusy(), true);

  // User clicks Lock while toggle is in flight
  actionGuard.invalidate();
  assert.equal(busyNodeId, null);
  assert.equal(reordering, false);
  assert.equal(deletingId, null);
  assert.equal(anyMutationBusy(), false);

  resolveToggle();
  assert.equal((await togglePromise).status, 'stale');

  // 2. Re-unlocked: start an in-flight reorder mutation, then Lock again
  let resolveReorder!: () => void;
  const reorderDeferred = new Promise<void>((resolve) => {
    resolveReorder = resolve;
  });
  reordering = true;
  const reorderPromise = actionGuard.run(async (signal) => {
    await reorderDeferred;
    if (signal.aborted) return { status: 'aborted' };
    return { status: 'ok', data: true };
  });
  assert.equal(anyMutationBusy(), true);

  actionGuard.invalidate();
  assert.equal(reordering, false);
  assert.equal(anyMutationBusy(), false);
  resolveReorder();
  assert.equal((await reorderPromise).status, 'stale');

  // 3. Re-unlocked: start an in-flight delete mutation, then Lock again
  let resolveDelete!: () => void;
  const deleteDeferred = new Promise<void>((resolve) => {
    resolveDelete = resolve;
  });
  deletingId = 'spark-1';
  const deletePromise = actionGuard.run(async (signal) => {
    await deleteDeferred;
    if (signal.aborted) return { status: 'aborted' };
    return { status: 'ok', data: true };
  });
  assert.equal(anyMutationBusy(), true);

  actionGuard.invalidate();
  assert.equal(deletingId, null);
  assert.equal(anyMutationBusy(), false);
  resolveDelete();
  assert.equal((await deletePromise).status, 'stale');

  // 4. Subsequent mutation after re-unlock succeeds cleanly (not wedged)
  busyNodeId = 'spark-1';
  const nextRes = await actionGuard.run(async () => ({
    status: 'ok',
    data: makeNodeConfig({ id: 'spark-1', enabled: false }),
  }));
  busyNodeId = null;
  assert.equal(nextRes.status, 'ok');
  assert.equal(anyMutationBusy(), false);

  // 5. Unmount does NOT invoke onInvalidate (no setState after unmount)
  let postUnmountCalls = 0;
  const unmountGuard = createFleetMutationGuard({
    onInvalidate: () => {
      postUnmountCalls += 1;
    },
  });
  unmountGuard.unmount();
  unmountGuard.invalidate();
  assert.equal(postUnmountCalls, 0);
});

// ---------------------------------------------------------------------------
// 7. P2-4: ConfigStore.reorderNodes & POST /api/nodes/reorder HTTP + Auth
// ---------------------------------------------------------------------------

test('P2-4: ConfigStore.reorderNodes persists atomically, validates exact permutations, and honors inventory health guard', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-reorder-unit-'));
  const nodesFile = path.join(tmpDir, 'nodes.json');

  try {
    const store = new ConfigStore({ filePath: nodesFile });
    store.addNode({
      id: 'spark-1',
      name: 'Spark 1',
      platform: 'dgx-spark',
      host: '192.0.2.11',
      connection: 'ssh',
      order: 10,
    });
    store.addNode({
      id: 'studio-1',
      name: 'Studio 1',
      platform: 'apple-silicon',
      host: '192.0.2.21',
      connection: 'ssh',
      order: 20,
    });
    store.addNode({
      id: 'lucebox-1',
      name: 'LuceBox 1',
      platform: 'lucebox',
      host: '192.0.2.50',
      connection: 'http',
      apiKey: 'lb-secret-key',
      order: 30,
    });

    // Valid atomic reorder
    const reordered = store.reorderNodes(['lucebox-1', 'spark-1', 'studio-1']);
    assert.deepEqual(
      reordered.map((n) => ({ id: n.id, order: n.order })),
      [
        { id: 'lucebox-1', order: 0 },
        { id: 'spark-1', order: 1 },
        { id: 'studio-1', order: 2 },
      ],
    );

    // Persisted once on disk with stored apiKey intact, redacted via getRedacted()
    const onDisk = JSON.parse(fs.readFileSync(nodesFile, 'utf8')) as { nodes: NodeConfig[] };
    assert.deepEqual(
      onDisk.nodes.map((n) => ({ id: n.id, order: n.order })),
      [
        { id: 'lucebox-1', order: 0 },
        { id: 'spark-1', order: 1 },
        { id: 'studio-1', order: 2 },
      ],
    );
    assert.equal(onDisk.nodes[0].apiKey, 'lb-secret-key');
    const redacted = store.getRedacted();
    assert.equal(redacted.nodes[0].apiKey, undefined);
    assert.equal(redacted.nodes[0].hasApiKey, true);

    // Reject missing, unknown, duplicate, non-string, and non-array inputs without mutating order
    const invalidCases: unknown[] = [
      null,
      'lucebox-1',
      ['lucebox-1', 'spark-1'], // missing studio-1
      ['lucebox-1', 'spark-1', 'studio-1', 'extra-node'], // unknown
      ['lucebox-1', 'spark-1', 'ghost'], // unknown + missing
      ['lucebox-1', 'lucebox-1', 'studio-1'], // duplicate
      ['lucebox-1', '', 'studio-1'], // empty string
      ['lucebox-1', 123, 'studio-1'], // non-string
    ];
    for (const bad of invalidCases) {
      assert.throws(() => store.reorderNodes(bad), ConfigValidationError);
    }

    // Order must remain untouched after rejected calls
    assert.deepEqual(
      store.getNodes().map((n) => ({ id: n.id, order: n.order })),
      [
        { id: 'lucebox-1', order: 0 },
        { id: 'spark-1', order: 1 },
        { id: 'studio-1', order: 2 },
      ],
    );

    // Inventory health guard: duplicate/invalid entry on disk blocks reorderNodes with ConfigPersistenceError
    const brokenFile = path.join(tmpDir, 'broken-nodes.json');
    fs.writeFileSync(
      brokenFile,
      JSON.stringify({
        pollIntervalMs: 2500,
        nodes: [
          { id: 'n1', name: 'N1', platform: 'apple-silicon', host: '192.0.2.21', order: 0 },
          { id: 'n1', name: 'N1 Dup', platform: 'apple-silicon', host: '192.0.2.22', order: 1 },
        ],
      }),
      'utf8',
    );
    const brokenStore = new ConfigStore({ filePath: brokenFile });
    assert.ok(brokenStore.getLoadIssues().length > 0);
    assert.throws(() => brokenStore.reorderNodes(['n1']), ConfigPersistenceError);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

async function getFreePort(): Promise<number> {
  return await new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      if (!addr || typeof addr === 'string') {
        srv.close(() => reject(new Error('Could not determine ephemeral port')));
        return;
      }
      const { port } = addr;
      srv.close(() => resolve(port));
    });
  });
}

async function canLoopbackConnect(): Promise<boolean> {
  const srv = net.createServer();
  return await new Promise((resolve) => {
    let settled = false;
    const finish = (ok: boolean) => {
      if (settled) return;
      settled = true;
      resolve(ok);
    };
    srv.once('error', () => {
      try {
        srv.close();
      } catch {
        // ignore
      }
      finish(false);
    });
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      if (!addr || typeof addr === 'string') {
        srv.close(() => finish(false));
        return;
      }
      const sock = net.connect({ host: '127.0.0.1', port: addr.port });
      sock.once('connect', () => {
        sock.destroy();
        srv.close(() => finish(true));
      });
      sock.once('error', () => {
        sock.destroy();
        srv.close(() => finish(false));
      });
    });
  });
}

async function waitForHealth(child: ChildProcess, port: number): Promise<void> {
  const deadline = Date.now() + 10_000;
  let stderr = '';
  child.stderr?.on('data', (chunk) => {
    stderr += chunk.toString('utf8');
  });
  while (Date.now() < deadline) {
    if (child.exitCode !== null) {
      throw new Error(`Server exited early with code ${child.exitCode}: ${stderr}`);
    }
    try {
      const res = await fetch(`http://127.0.0.1:${port}/api/health`);
      if (res.ok) return;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error(`Timed out waiting for server on port ${port}: ${stderr}`);
}

async function stopChild(child: ChildProcess): Promise<void> {
  if (child.exitCode !== null) return;
  await new Promise<void>((resolve) => {
    const timer = setTimeout(() => {
      try {
        child.kill('SIGKILL');
      } catch {
        // ignore
      }
      resolve();
    }, 4_000);
    timer.unref();
    child.once('exit', () => {
      clearTimeout(timer);
      resolve();
    });
    child.kill('SIGTERM');
  });
}

test('P2-4: POST /api/nodes/reorder enforces auth & CSRF rules, rejects invalid permutations with 400, and atomically persists valid reorders', async (t) => {
  if (!(await canLoopbackConnect())) {
    t.skip('Loopback sockets unavailable in this sandbox');
    return;
  }

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-reorder-http-'));
  const configDir = path.join(tmpDir, 'config');
  fs.mkdirSync(configDir, { recursive: true, mode: 0o700 });
  const nodesPath = path.join(configDir, 'nodes.json');
  fs.writeFileSync(
    nodesPath,
    JSON.stringify(
      {
        pollIntervalMs: 60000,
        nodes: [
          {
            id: 'node-a',
            name: 'Node A',
            platform: 'apple-silicon',
            host: '192.0.2.10',
            connection: 'ssh',
            enabled: false,
            order: 0,
          },
          {
            id: 'node-b',
            name: 'Node B',
            platform: 'dgx-spark',
            host: '192.0.2.11',
            connection: 'ssh',
            enabled: false,
            order: 1,
          },
          {
            id: 'node-c',
            name: 'Node C',
            platform: 'lucebox',
            host: '192.0.2.50',
            connection: 'http',
            apiKey: 'secret-key-c',
            enabled: false,
            order: 2,
          },
        ],
      },
      null,
      2,
    ),
    { mode: 0o600 },
  );

  const port = await getFreePort();
  const adminToken = 'reorder-admin-secret';
  const readToken = 'reorder-read-secret';
  const child = spawn(process.execPath, [path.join(REPO_ROOT, 'server', 'index.ts')], {
    cwd: tmpDir,
    env: {
      ...process.env,
      PORT: String(port),
      BIND_HOST: '127.0.0.1',
      POLYDASH_TOKEN: adminToken,
      POLYDASH_READ_TOKEN: readToken,
      POLYDASH_OPENROUTER_PRICING: '0',
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  try {
    await waitForHealth(child, port);
    const base = `http://127.0.0.1:${port}`;

    // 1. Missing auth -> 401
    const res401 = await fetch(`${base}/api/nodes/reorder`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ orderedIds: ['node-c', 'node-b', 'node-a'] }),
    });
    assert.equal(res401.status, 401);

    // 2. Read-only token -> 403
    const resReadOnly = await fetch(`${base}/api/nodes/reorder`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${readToken}`,
      },
      body: JSON.stringify({ orderedIds: ['node-c', 'node-b', 'node-a'] }),
    });
    assert.equal(resReadOnly.status, 403);

    // 3. Disallowed Origin (CSRF) even with admin token -> 403
    const resCsrf = await fetch(`${base}/api/nodes/reorder`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${adminToken}`,
        Origin: 'https://evil.example',
      },
      body: JSON.stringify({ orderedIds: ['node-c', 'node-b', 'node-a'] }),
    });
    assert.equal(resCsrf.status, 403);

    // 4. Invalid/partial/duplicate permutations -> 400 without mutating persisted order
    for (const invalidBody of [
      {},
      { orderedIds: ['node-a', 'node-b'] },
      { orderedIds: ['node-a', 'node-b', 'node-unknown'] },
      { orderedIds: ['node-a', 'node-a', 'node-c'] },
    ]) {
      const resBad = await fetch(`${base}/api/nodes/reorder`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${adminToken}`,
        },
        body: JSON.stringify(invalidBody),
      });
      assert.equal(resBad.status, 400);
    }

    const diskBefore = JSON.parse(fs.readFileSync(nodesPath, 'utf8')) as { nodes: NodeConfig[] };
    assert.deepEqual(
      diskBefore.nodes.map((n) => n.id),
      ['node-a', 'node-b', 'node-c'],
    );

    // 5. Valid atomic reorder -> 200 { ok: true, config } with redacted apiKey and persisted order
    const resOk = await fetch(`${base}/api/nodes/reorder`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${adminToken}`,
      },
      body: JSON.stringify({ orderedIds: ['node-c', 'node-a', 'node-b'] }),
    });
    assert.equal(resOk.status, 200);
    const bodyOk = (await resOk.json()) as {
      ok: boolean;
      config: { nodes: NodeConfig[] };
    };
    assert.equal(bodyOk.ok, true);
    assert.deepEqual(
      bodyOk.config.nodes.map((n) => ({ id: n.id, order: n.order })),
      [
        { id: 'node-c', order: 0 },
        { id: 'node-a', order: 1 },
        { id: 'node-b', order: 2 },
      ],
    );
    assert.equal(bodyOk.config.nodes[0].apiKey, undefined);
    assert.equal(bodyOk.config.nodes[0].hasApiKey, true);

    const diskAfter = JSON.parse(fs.readFileSync(nodesPath, 'utf8')) as { nodes: NodeConfig[] };
    assert.deepEqual(
      diskAfter.nodes.map((n) => ({ id: n.id, order: n.order })),
      [
        { id: 'node-c', order: 0 },
        { id: 'node-a', order: 1 },
        { id: 'node-b', order: 2 },
      ],
    );
    assert.equal(diskAfter.nodes[0].apiKey, 'secret-key-c');
  } finally {
    await stopChild(child);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
