import test, { type TestContext } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { isDeepStrictEqual } from 'node:util';
import {
  NODE_HISTORY_CURSOR_HEADER,
  type HistoryPoint,
  type NodeHistoryResponse,
} from '../shared/types.ts';
import { createDemoCluster } from '../server/demoFixture.ts';
import { HistoryStore, historySince } from '../server/store/historyStore.ts';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const HOOK_PATH = path.join(REPO_ROOT, 'web/src/lib/useClusterData.tsx');
const BASE_TS = Date.UTC(2026, 6, 15, 12, 0, 0);
const REFRESH_MS = { '2h': 30_000, '24h': 60_000 };

type Range = keyof typeof REFRESH_MS;

interface HookProps {
  nodeId: string;
  range: Range;
  livePoints?: HistoryPoint[];
  authGeneration?: number;
}

interface HookView {
  points: HistoryPoint[];
  loading: boolean;
  error: string | null;
}

type Mount = (
  container: object,
  onCommit: (view: HookView) => void,
) => { render: (props: HookProps) => void; unmount: () => void };

/** Bundles the shipped hook with a small harness, so the tests never run a copy of its logic. */
async function loadMount(): Promise<Mount> {
  const esbuild = (await import(
    pathToFileURL(path.join(REPO_ROOT, 'web/node_modules/esbuild/lib/main.js')).href
  )) as { build: (opts: Record<string, unknown>) => Promise<unknown> };
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-node-history-'));
  const outfile = path.join(tmpDir, 'hook.cjs');
  try {
    await esbuild.build({
      stdin: {
        contents: `${fs.readFileSync(HOOK_PATH, 'utf8')}
          import { createRoot } from 'react-dom/client';
          function Probe({ nodeId, range, livePoints, onCommit }) {
            const view = useNodeHistory(nodeId, range, livePoints);
            React.useLayoutEffect(() => { onCommit(view); });
            return null;
          }
          function Harness({ authGeneration = 0, ...props }) {
            const base = useClusterData();
            const value = useMemo(() => ({ ...base, authGeneration }), [base, authGeneration]);
            return <ClusterContext.Provider value={value}><Probe {...props} /></ClusterContext.Provider>;
          }
          export function mount(container, onCommit) {
            const root = createRoot(container);
            return {
              render: (props) =>
                root.render(<React.StrictMode><Harness {...props} onCommit={onCommit} /></React.StrictMode>),
              unmount: () => root.unmount(),
            };
          }
        `,
        resolveDir: path.dirname(HOOK_PATH),
        loader: 'tsx',
      },
      outfile,
      bundle: true,
      platform: 'node',
      format: 'cjs',
      jsx: 'automatic',
      nodePaths: [path.join(REPO_ROOT, 'web/node_modules')],
      alias: { '@shared': path.join(REPO_ROOT, 'shared'), '@': path.join(REPO_ROOT, 'web/src') },
    });
    return (createRequire(import.meta.url)(outfile) as { mount: Mount }).mount;
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

const fakeDocument = Object.assign(new EventTarget(), {
  nodeType: 9,
  defaultView: globalThis,
  activeElement: null,
});
Object.assign(globalThis, {
  window: globalThis,
  document: fakeDocument,
  HTMLIFrameElement: class {},
});
const mountPromise = loadMount();

/** React schedules on setImmediate under Node, which stays real while Date and timers are mocked. */
async function settle(): Promise<void> {
  for (let i = 0; i < 12; i++) await new Promise((resolve) => setImmediate(resolve));
}

function seededRandom(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

function makePoint(ts: number, value: number): HistoryPoint {
  return {
    ts,
    gpuUtilPct: value,
    gpuTempC: 50,
    gpuPowerW: null,
    cpuUtilPct: 5,
    memUsedPct: 40,
    memAvailGiB: 64,
    decodeTps: value / 2,
    prefillTps: 0,
    roceRxMBps: null,
    roceTxMBps: null,
    kvCachePct: null,
  };
}

/** Like deepStrictEqual, without printing thousands of points on failure. */
function assertSamePoints(actual: HistoryPoint[], expected: HistoryPoint[], where: string): void {
  assert.ok(
    isDeepStrictEqual(actual, expected),
    `${where}: ${actual.length} points do not match the expected ${expected.length}`,
  );
}

function mockClock(t: TestContext): void {
  t.mock.timers.enable({ apis: ['Date', 'setInterval'], now: BASE_TS });
}

interface Source {
  getNodeHistory(nodeId: string, range: Range): HistoryPoint[];
}

async function startHook(t: TestContext, source: Source, props: HookProps) {
  const mount = await mountPromise;
  const server = {
    source,
    mode: 'ok' as 'ok' | 'down' | 'cut' | 'old' | 'hang',
    replies: [] as NodeHistoryResponse[],
  };
  t.mock.method(globalThis, 'fetch', async (input: string) => {
    if (server.mode === 'hang') return new Promise<Response>(() => {});
    if (server.mode === 'down') throw new TypeError('Failed to fetch');
    const url = new URL(input, 'http://192.0.2.10:5555');
    const nodeId = decodeURIComponent(url.pathname.split('/')[3]);
    const range = url.searchParams.get('range') as Range;
    const full = server.source.getNodeHistory(nodeId, range);
    const { cursor, ...history } =
      server.mode === 'old'
        ? { points: full }
        : historySince(full, url.searchParams.get('since') ?? undefined);
    const reply: NodeHistoryResponse = { nodeId, range, ...history };
    const body = JSON.stringify(reply);
    if (server.mode === 'cut') return new Response(body.slice(0, body.length / 2));
    server.replies.push(reply);
    return new Response(body, { headers: cursor ? { [NODE_HISTORY_CURSOR_HEADER]: cursor } : {} });
  });

  const views: HookView[] = [];
  const root = mount(
    {
      nodeType: 1,
      nodeName: 'DIV',
      tagName: 'DIV',
      namespaceURI: 'http://www.w3.org/1999/xhtml',
      ownerDocument: fakeDocument,
      addEventListener: () => {},
    },
    (view) => views.push(view),
  );
  t.after(async () => {
    root.unmount();
    await settle();
  });
  const render = async (next: HookProps) => {
    root.render(next);
    await settle();
  };
  await render(props);
  return {
    server,
    render,
    view: () => views[views.length - 1],
    refresh: async (range: Range) => {
      t.mock.timers.tick(REFRESH_MS[range]);
      await settle();
    },
  };
}

for (const range of ['2h', '24h'] as const) {
  test(`${range} history held by the page equals a full fetch through every kind of refresh`, async (t) => {
    const random = seededRandom(range === '2h' ? 7 : 11);
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-node-history-store-'));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    mockClock(t);
    const savedPath = path.join(dir, 'saved.json');
    let restarts = 0;
    let store = new HistoryStore({ filePath: path.join(dir, '0.json') });
    const save = async () => {
      await store.save();
      fs.copyFileSync(path.join(dir, `${restarts}.json`), savedPath);
    };
    let clock = BASE_TS;
    const push = (count: number, stepMs: number) => {
      for (let i = 0; i < count; i++) {
        clock += stepMs;
        store.pushNodePoint('n', makePoint(clock, Math.floor(random() * 1000) / 10));
      }
    };
    push(3100, 2500);
    push(1400, 60_000);
    push(2900, 2500);
    await save();

    const hook = await startHook(t, store, { nodeId: 'n', range });
    assertSamePoints(hook.view().points, store.getNodeHistory('n', range), 'first load');
    let partial = 0;
    for (let step = 0; step < 500; step++) {
      const event = random();
      if (event < 0.01) {
        store.removeNode('n');
      } else if (event < 0.02) {
        // Crash and restart: whatever came after the last save is lost.
        await store.dispose();
        const next = path.join(dir, `${++restarts}.json`);
        fs.copyFileSync(savedPath, next);
        store = new HistoryStore({ filePath: next });
        hook.server.source = store;
      } else if (event < 0.05) {
        await save();
      } else if (event < 0.07) {
        clock -= Math.floor(random() * 300_000);
      } else if (event < 0.08) {
        clock += Math.floor(random() * 26 * 3_600_000);
      } else if (event < 0.09) {
        push(3000, 2500);
      }
      push(Math.floor(random() * 30), random() < 0.05 ? 0 : 2500);

      const mode = random();
      hook.server.mode = mode < 0.03 ? 'down' : mode < 0.06 ? 'cut' : mode < 0.08 ? 'old' : 'ok';
      const before = hook.view().points;
      await hook.refresh(range);
      if (hook.server.mode === 'down' || hook.server.mode === 'cut') {
        assertSamePoints(hook.view().points, before, `step ${step}`);
        assert.ok(hook.view().error);
        continue;
      }
      assertSamePoints(hook.view().points, store.getNodeHistory('n', range), `step ${step}`);
      assert.equal(hook.view().error, null);
      if (hook.server.replies.at(-1)?.keep) partial++;
    }
    assert.ok(partial > 350, `only ${partial} refreshes were partial`);
    await store.dispose();
  });
}

test('24h demo history stays exact while its newest bucket is rewritten on every tick', async (t) => {
  mockClock(t);
  const { clusterManager } = createDemoCluster({ nowFn: () => Date.now() });
  const hook = await startHook(t, clusterManager, { nodeId: 'spark-1', range: '24h' });
  for (let i = 0; i < 20; i++) {
    clusterManager.stepTick(Date.now());
    await hook.refresh('24h');
    assertSamePoints(
      hook.view().points,
      clusterManager.getNodeHistory('spark-1', '24h'),
      `tick ${i}`,
    );
    assert.ok(hook.server.replies.at(-1)!.points.length <= 2);
  }
});

test('a history request without a known cursor gets the untouched full range', () => {
  const points = Array.from({ length: 5 }, (_, i) => makePoint(BASE_TS + i, i));
  const { cursor } = historySince(points, undefined);
  assert.ok(cursor);
  for (const since of [undefined, '', 'unknown', String(points[3].ts), [cursor], { a: cursor }]) {
    assert.deepStrictEqual(historySince(points, since), { cursor, points });
  }
  assert.deepStrictEqual(historySince([], cursor), { points: [] });
  assert.deepStrictEqual(historySince(points.slice(4), cursor), { points: points.slice(4) });
});

test('switching back shows kept points at once, and another node, target or session never does', async (t) => {
  mockClock(t);
  const store = new HistoryStore({ readOnly: true });
  const fill = (nodeId: string, value: number, count = 200) => {
    for (let i = 0; i < count; i++) {
      store.pushNodePoint(nodeId, makePoint(BASE_TS + i * 30_000, value));
    }
  };
  fill('a', 1);
  fill('b', 2);
  const live = (nodeId: string) => store.getRecentNodeHistory(nodeId, 60);
  const hook = await startHook(t, store, { nodeId: 'a', range: '2h', livePoints: live('a') });
  const show = (props: HookProps) => hook.render({ livePoints: live(props.nodeId), ...props });
  /** Renders while the server is silent, so only kept points can be on screen. */
  const showUnanswered = async (props: HookProps) => {
    hook.server.mode = 'hang';
    await show(props);
    hook.server.mode = 'ok';
    return hook.view();
  };
  const loadBothRanges = async (nodeId: string) => {
    await show({ nodeId, range: '2h' });
    await show({ nodeId, range: '24h' });
    await show({ nodeId, range: '2h' });
    assert.equal(hook.server.replies.at(-1)?.points.length, 1, 'switching back only catches up');
  };

  await loadBothRanges('a');
  const back = await showUnanswered({ nodeId: 'a', range: '24h' });
  assert.equal(back.loading, false);
  assertSamePoints(back.points.slice(0, 100), store.getNodeHistory('a', '24h'), 'kept range');

  const otherNode = await showUnanswered({ nodeId: 'b', range: '2h' });
  assert.equal(otherNode.loading, true);
  assert.ok(otherNode.points.every((p) => p.gpuUtilPct === 2));
  assert.equal((await showUnanswered({ nodeId: 'a', range: '24h' })).loading, true);

  await loadBothRanges('a');
  store.removeNode('a');
  fill('a', 3, 4);
  await show({ nodeId: 'a', range: '2h' });
  const retargeted = await showUnanswered({ nodeId: 'a', range: '24h' });
  assert.equal(retargeted.loading, true);
  assert.ok(retargeted.points.every((p) => p.gpuUtilPct === 3));

  await loadBothRanges('b');
  const session = await showUnanswered({ nodeId: 'b', range: '24h', authGeneration: 1 });
  assert.equal(session.loading, true);
});
