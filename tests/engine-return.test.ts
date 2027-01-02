import { test, type TestContext } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { setImmediate as nextTurn } from 'node:timers/promises';
import { EngineProbe } from '../server/collectors/engineProbe.ts';
import { directHttpGet } from '../server/collectors/ssh.ts';
import type { NodeConfig } from '../shared/types.ts';

// Everything here is synthetic: direct requests go to a loopback server (real socket
// errors), `ssh` is a stub on PATH, and the clock only moves when a test moves it.

type Direct = 'up' | 'refused' | 'reset' | 'closed' | 'late-refused' | 'timeout';

const POLL_MS = 2_500;
const MODELS = '{"object":"list","data":[{"id":"demo-model","object":"model"}]}';
const NODE: NodeConfig = {
  id: 'spark-1',
  name: 'Spark 1',
  platform: 'dgx-spark',
  host: '192.0.2.11',
  connection: 'ssh',
  sshUser: 'ops',
  enabled: true,
  order: 0,
  tags: [],
};

async function makeEngine(t: TestContext, { overSsh }: { overSsh: boolean }) {
  const state = { direct: 'up' as Direct, now: 1_750_000_000_000, requests: 0 };
  t.mock.timers.enable({ apis: ['Date'], now: state.now });

  const server = http.createServer((req, res) => {
    if (state.direct === 'reset') return void req.socket.resetAndDestroy();
    if (state.direct === 'closed') return void req.socket.destroy();
    res.setHeader('content-type', 'application/json');
    res.end(req.url === '/v1/models' ? MODELS : '{}');
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const unused = http.createServer();
  await new Promise<void>((resolve) => unused.listen(0, '127.0.0.1', resolve));
  const openPort = (server.address() as AddressInfo).port;
  const refusedPort = (unused.address() as AddressInfo).port;
  await new Promise((resolve) => unused.close(resolve));

  const realFetch = globalThis.fetch;
  t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    state.requests += 1;
    await nextTurn(); // Parallel requests all start before the clock moves
    if (state.direct === 'timeout') {
      t.mock.timers.setTime(state.now + 1_800);
      throw new DOMException('The operation was aborted due to timeout', 'TimeoutError');
    }
    if (state.direct === 'late-refused') t.mock.timers.setTime(state.now + 1_000);
    const port = state.direct.endsWith('refused') ? refusedPort : openPort;
    return realFetch(`http://127.0.0.1:${port}${new URL(url).pathname}`, init);
  });

  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pd-stub-'));
  const answer = `printf '%s\\n__POLYDASH_META__:200|application/json' '${MODELS}'`;
  fs.writeFileSync(path.join(dir, 'ssh'), `#!/bin/sh\n${overSsh ? answer : 'exit 7'}\n`, {
    mode: 0o755,
  });
  const previousPath = process.env.PATH;
  process.env.PATH = `${dir}:${previousPath}`;
  t.after(() => {
    process.env.PATH = previousPath;
    fs.rmSync(dir, { recursive: true, force: true });
    server.closeAllConnections();
    server.close();
  });

  const probe = new EngineProbe();
  return {
    /** Poll once, `afterMs` after the previous poll; returns the engine and its direct requests. */
    async poll(direct: Direct, afterMs = POLL_MS) {
      state.direct = direct;
      state.now += afterMs;
      state.requests = 0;
      t.mock.timers.setTime(state.now);
      const bind = overSsh ? '0.0.0.0' : NODE.host;
      const [engine] = await probe.probeNodeEngines(
        NODE,
        NODE.host,
        [{ port: 8000, bind, process: 'vllm', pid: 7 }],
        [],
      );
      return {
        online: engine?.status === 'online' && engine.model === 'demo-model',
        reachable: engine?.directHttpReachable,
        requests: state.requests,
      };
    },
  };
}

for (const down of ['refused', 'reset', 'closed'] as const) {
  test(`a LAN-only engine is back on the first poll after a restart (${down})`, async (t) => {
    const engine = await makeEngine(t, { overSsh: false });
    assert.equal((await engine.poll('up')).online, true);
    for (let i = 0; i < 5; i++) assert.equal((await engine.poll(down)).online, false);
    const back = await engine.poll('up');
    assert.equal(back.online, true);
    assert.equal(back.reachable, true);
  });
}

for (const slow of ['timeout', 'late-refused'] as const) {
  test(`slow failures still pause direct requests for 60 s (${slow})`, async (t) => {
    const engine = await makeEngine(t, { overSsh: false });
    await engine.poll('up');
    assert.equal((await engine.poll(slow)).requests, 3);
    assert.equal((await engine.poll(slow)).requests, 0);
    assert.equal((await engine.poll(slow, 50_000)).requests, 0);
    assert.equal((await engine.poll(slow, 10_000)).requests, 1, 'one trial request');
    assert.equal((await engine.poll(slow)).requests, 0, 'a slow trial starts a new pause');

    // The host answers again but the engine is not listening yet.
    assert.equal((await engine.poll('refused', 60_000)).requests, 1);
    assert.equal((await engine.poll('up')).online, true);
    assert.equal((await engine.poll(slow)).requests, 3);
    assert.equal((await engine.poll(slow)).requests, 0);
  });
}

test('an engine that answers over SSH but refuses direct requests keeps the 60 s pause', async (t) => {
  const engine = await makeEngine(t, { overSsh: true });
  await engine.poll('refused');
  await engine.poll('refused');
  const paused = await engine.poll('refused');
  assert.deepEqual(paused, { online: true, reachable: false, requests: 0 });
  assert.equal((await engine.poll('refused', 60_000)).requests, 1, 'one trial request');
  assert.equal((await engine.poll('refused')).requests, 0);
});

function makeFetchError(code: string): TypeError {
  return new TypeError('fetch failed', {
    cause: Object.assign(new Error(code), { code }),
  });
}

function makeStubSsh(t: TestContext, body: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pd-stub-'));
  fs.writeFileSync(path.join(dir, 'ssh'), `#!/bin/sh\n${body}\n`, { mode: 0o755 });
  const previousPath = process.env.PATH;
  process.env.PATH = `${dir}:${previousPath}`;
  t.after(() => {
    process.env.PATH = previousPath;
    fs.rmSync(dir, { recursive: true, force: true });
  });
  return dir;
}

test('half-open fast refusal resets failure count so a single subsequent slow failure does not re-pause', async (t) => {
  let now = 1_750_000_000_000;
  let mode: 'timeout' | 'refused' = 'timeout';
  let requests = 0;
  t.mock.timers.enable({ apis: ['Date'], now });
  makeStubSsh(t, 'exit 7');

  t.mock.method(globalThis, 'fetch', async () => {
    requests += 1;
    await nextTurn();
    if (mode === 'timeout') {
      t.mock.timers.setTime(now + 1_800);
      throw new DOMException('The operation was aborted due to timeout', 'TimeoutError');
    }
    throw makeFetchError('ECONNREFUSED');
  });

  const probe = new EngineProbe();
  const poll = async (nextMode: 'timeout' | 'refused', afterMs = POLL_MS) => {
    mode = nextMode;
    now += afterMs;
    requests = 0;
    t.mock.timers.setTime(now);
    // localcode fast path issues 1 fetchEndpoint (/v1/models) per poll
    await probe.probeNodeEngines(
      NODE,
      NODE.host,
      [{ port: 11435, bind: NODE.host, process: 'localcode', pid: 7 }],
      [],
    );
    return requests;
  };

  assert.equal(await poll('timeout'), 1);
  assert.equal(await poll('timeout'), 1);
  assert.equal(await poll('timeout'), 1);
  assert.equal(await poll('timeout'), 0, 'paused after 3 slow failures');

  // Half-open trial gets a fast refusal -> closes breaker AND resets failures to 0
  assert.equal(await poll('refused', 60_000), 1, 'single half-open trial');

  // Must take 3 fresh slow failures (not 1) to re-open the breaker
  assert.equal(await poll('timeout'), 1, '1st slow failure after reset');
  assert.equal(await poll('timeout'), 1, '2nd slow failure after reset must not be paused');
  assert.equal(await poll('timeout'), 1, '3rd slow failure trips breaker again');
  assert.equal(await poll('timeout'), 0, 'paused after 3rd fresh slow failure');
});

test('cold-start parallel refusals on an SSH-only engine pause direct probes after the first poll', async (t) => {
  let now = 1_750_000_000_000;
  let requests = 0;
  t.mock.timers.enable({ apis: ['Date'], now });
  makeStubSsh(t, `printf '%s\\n__POLYDASH_META__:200|application/json' '${MODELS}'`);

  t.mock.method(globalThis, 'fetch', async () => {
    requests += 1;
    await nextTurn();
    throw makeFetchError('ECONNREFUSED');
  });

  const probe = new EngineProbe();
  const poll = async (afterMs = POLL_MS) => {
    now += afterMs;
    requests = 0;
    t.mock.timers.setTime(now);
    const [engine] = await probe.probeNodeEngines(
      NODE,
      NODE.host,
      [{ port: 8000, bind: '0.0.0.0', process: 'vllm', pid: 7 }],
      [],
    );
    return {
      online: engine?.status === 'online' && engine.model === 'demo-model',
      reachable: engine?.directHttpReachable,
      requests,
    };
  };

  assert.deepEqual(await poll(), { online: true, reachable: false, requests: 3 });
  assert.deepEqual(await poll(), { online: true, reachable: false, requests: 0 });
});

test('half-open refusal keeps halfOpenInFlight held across SSH fallback so concurrent probes cannot bypass it', async (t) => {
  let now = 1_750_000_000_000;
  let requests = 0;
  let onHalfOpenRefused: (() => void) | null = null;
  t.mock.timers.enable({ apis: ['Date'], now });

  const stubDir = fs.mkdtempSync(path.join(os.tmpdir(), 'pd-gate-'));
  const gateFile = path.join(stubDir, 'go');
  fs.writeFileSync(gateFile, '1');
  t.after(() => fs.rmSync(stubDir, { recursive: true, force: true }));

  makeStubSsh(
    t,
    [
      'i=0',
      `while [ ! -f "${gateFile}" ] && [ "$i" -lt 200 ]; do`,
      '  sleep 0.01',
      '  i=$((i + 1))',
      'done',
      `printf '%s\\n__POLYDASH_META__:200|application/json' '${MODELS}'`,
    ].join('\n'),
  );

  t.mock.method(globalThis, 'fetch', async () => {
    requests += 1;
    await nextTurn();
    const cb = onHalfOpenRefused;
    onHalfOpenRefused = null;
    if (cb) queueMicrotask(cb);
    throw makeFetchError('ECONNREFUSED');
  });

  const probe = new EngineProbe();
  const runPoll = () =>
    probe.probeNodeEngines(
      NODE,
      NODE.host,
      [{ port: 8000, bind: '0.0.0.0', process: 'vllm', pid: 7 }],
      [],
    );

  // Poll 1 trips breaker immediately on cold start; Poll 2 confirms paused
  now += POLL_MS;
  t.mock.timers.setTime(now);
  await runPoll();
  assert.equal(requests, 3);

  now += POLL_MS;
  requests = 0;
  t.mock.timers.setTime(now);
  await runPoll();
  assert.equal(requests, 0);

  // Hold SSH open during half-open trial and launch a concurrent probe while SSH is in flight
  fs.rmSync(gateFile);
  now += 60_000;
  requests = 0;
  t.mock.timers.setTime(now);

  let concurrentPoll: Promise<unknown> | null = null;
  let concurrentSeen = false;
  onHalfOpenRefused = () => {
    // Runs right after the half-open direct refusal while sshHttpGet is pending
    concurrentPoll = runPoll();
    concurrentSeen = true;
    // Allow concurrent probe to enter fetchEndpoint and skip direct before releasing SSH
    setTimeout(() => {
      fs.writeFileSync(gateFile, '1');
    }, 30);
  };

  const [primaryEngine] = await runPoll();
  assert.equal(concurrentSeen, true);
  assert.ok(concurrentPoll);
  await concurrentPoll;
  assert.equal(primaryEngine?.status, 'online');
  assert.equal(requests, 1, 'concurrent probe must not bypass halfOpenInFlight during SSH fallback');

  // Breaker must remain re-opened after SSH succeeded
  now += POLL_MS;
  requests = 0;
  t.mock.timers.setTime(now);
  const [afterEngine] = await runPoll();
  assert.equal(afterEngine?.status, 'online');
  assert.equal(afterEngine?.directHttpReachable, false);
  assert.equal(requests, 0);
});

test('local node pauses direct LAN probes when LAN refuses but loopback answers, and clears half-open when both are down', async (t) => {
  let now = 1_750_000_000_000;
  let lanUp = false;
  let loopbackUp = true;
  let lanRequests = 0;
  let loopbackRequests = 0;
  t.mock.timers.enable({ apis: ['Date'], now });

  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const parsed = new URL(url);
    const isLoopback = parsed.hostname === '127.0.0.1';
    if (isLoopback) {
      loopbackRequests += 1;
      await nextTurn();
      if (!loopbackUp) throw makeFetchError('ECONNREFUSED');
    } else {
      lanRequests += 1;
      await nextTurn();
      if (!lanUp) throw makeFetchError('ECONNREFUSED');
    }
    return new Response(parsed.pathname === '/v1/models' ? MODELS : '{}', {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  });

  const localNode: NodeConfig = {
    ...NODE,
    connection: 'local',
    isLocal: true,
    llmPorts: [8000],
  };
  const probe = new EngineProbe();
  const poll = async (afterMs = POLL_MS) => {
    now += afterMs;
    lanRequests = 0;
    loopbackRequests = 0;
    t.mock.timers.setTime(now);
    const [engine] = await probe.probeNodeEngines(
      localNode,
      localNode.host,
      [{ port: 8000, bind: '0.0.0.0', process: 'vllm', pid: 7 }],
      [],
    );
    return {
      online: engine?.status === 'online' && engine.model === 'demo-model',
      reachable: engine?.directHttpReachable,
      lanRequests,
      loopbackRequests,
    };
  };

  // Poll 1: LAN refuses fast, loopback succeeds -> trips LAN direct breaker on Poll 1
  const p1 = await poll();
  assert.equal(p1.online, true);
  assert.equal(p1.reachable, false);
  assert.equal(p1.lanRequests, 3);
  assert.equal(p1.loopbackRequests, 3);

  // Poll 2: LAN direct probes paused while loopback continues serving
  const p2 = await poll();
  assert.equal(p2.online, true);
  assert.equal(p2.lanRequests, 0);
  assert.equal(p2.loopbackRequests, 3);

  // +60s half-open trial: LAN still refuses, loopback still answers -> re-opens breaker
  const p3 = await poll(60_000);
  assert.equal(p3.online, true);
  assert.equal(p3.lanRequests, 1);

  const p4 = await poll();
  assert.equal(p4.online, true);
  assert.equal(p4.lanRequests, 0);

  // +60s half-open trial when BOTH LAN and loopback are down -> clears breaker
  loopbackUp = false;
  const p5 = await poll(60_000);
  assert.equal(p5.online, false);
  assert.equal(p5.lanRequests, 1);

  // Engine restarts on LAN -> immediately picked up on next poll
  lanUp = true;
  loopbackUp = true;
  const p6 = await poll();
  assert.equal(p6.online, true);
  assert.equal(p6.reachable, true);
  assert.equal(p6.lanRequests, 3);
});

test('directHttpGet recognizes AggregateError and direct body-read socket codes without matching non-refused errors', async (t) => {
  let behavior: () => Promise<Response> = async () => {
    throw new Error('unset');
  };
  t.mock.method(globalThis, 'fetch', () => behavior());

  const runProbe = async (fn: () => Promise<Response>): Promise<boolean> => {
    behavior = fn;
    let refused = false;
    const res = await directHttpGet('192.0.2.11', 8000, '/health', 500, undefined, undefined, () => {
      refused = true;
    });
    assert.equal(res, null);
    return refused;
  };

  // Heterogeneous AggregateError (e.g., IPv6 ENETUNREACH + IPv4 ECONNREFUSED, wrapper code undefined)
  assert.equal(
    await runProbe(async () => {
      const agg = new AggregateError(
        [
          Object.assign(new Error('net unreachable'), { code: 'ENETUNREACH' }),
          Object.assign(new Error('connection refused'), { code: 'ECONNREFUSED' }),
        ],
        'AggregateError',
      );
      throw new TypeError('fetch failed', { cause: agg });
    }),
    true,
  );

  // AggregateError without any refusal/reset/close code must NOT match
  assert.equal(
    await runProbe(async () => {
      const agg = new AggregateError(
        [
          Object.assign(new Error('net unreachable'), { code: 'ENETUNREACH' }),
          Object.assign(new Error('host unreachable'), { code: 'EHOSTUNREACH' }),
        ],
        'AggregateError',
      );
      throw new TypeError('fetch failed', { cause: agg });
    }),
    false,
  );

  // Direct error.code thrown mid-body (no .cause wrapper)
  for (const code of ['ECONNRESET', 'UND_ERR_SOCKET'] as const) {
    assert.equal(
      await runProbe(async () => {
        const body = new ReadableStream<Uint8Array>({
          pull(controller) {
            controller.error(Object.assign(new Error(code), { code }));
          },
        });
        return new Response(body, { status: 200, headers: { 'content-type': 'application/json' } });
      }),
      true,
      `mid-body ${code} must trigger onRefused`,
    );
  }

  // Timeout / non-refused direct codes and cyclic cause must NOT match
  assert.equal(
    await runProbe(async () => {
      throw new DOMException('The operation was aborted due to timeout', 'TimeoutError');
    }),
    false,
  );
  assert.equal(
    await runProbe(async () => {
      throw Object.assign(new Error('timed out'), { code: 'ETIMEDOUT' });
    }),
    false,
  );
  assert.equal(
    await runProbe(async () => {
      const cyclic: Error & { cause?: unknown } = new Error('loop');
      cyclic.cause = cyclic;
      throw cyclic;
    }),
    false,
  );
});

test('P1 #1: superseded slow-failing probe after removeNode never reopens directBreaker for a replacement collector', async (t) => {
  let now = 1_750_000_000_000;
  t.mock.timers.enable({ apis: ['Date'], now });
  makeStubSsh(t, 'exit 7');

  const probe = new EngineProbe();
  const deferreds: Array<() => void> = [];
  let failSlow = true;
  let directRequests = 0;

  const customHttpGet: typeof directHttpGet = async (
    _host,
    _port,
    urlPath,
  ) => {
    directRequests += 1;
    if (failSlow) {
      await new Promise<void>((resolve) => {
        deferreds.push(resolve);
      });
      // Simulate slow failure well past DIRECT_REFUSAL_MAX_MS
      t.mock.timers.setTime(now + 1_800);
      return null;
    }
    if (urlPath === '/v1/models') {
      return { status: 200, contentType: 'application/json', body: MODELS };
    }
    return { status: 200, contentType: 'application/json', body: '{}' };
  };

  // Start Probe #1 (3 parallel slow-failing requests: /health, /v1/models, /metrics)
  const staleProbePromise = probe.probeNodeEngines(
    NODE,
    NODE.host,
    [{ port: 8000, bind: NODE.host, process: 'vllm', pid: 7 }],
    [],
    NODE.host,
    { directHttpGetFn: customHttpGet },
  );

  // Wait until all 3 slow requests are in flight
  for (let i = 0; i < 20 && deferreds.length < 3; i += 1) {
    await nextTurn();
  }
  assert.equal(deferreds.length, 3, 'all 3 slow requests should be in flight');

  // Remove node (incrementing probe generation) before the stale requests fail
  probe.removeNode(NODE.id);

  // Release stale probe's 3 slow failures AFTER removeNode
  const toRelease = deferreds.splice(0, deferreds.length);
  for (const fn of toRelease) fn();
  const staleResult = await staleProbePromise;
  assert.deepEqual(staleResult, [], 'superseded probe must discard its result');

  const breakerMap = (
    probe as unknown as {
      directBreaker: Map<string, { failures: number; openUntil: number }>;
    }
  ).directBreaker;
  assert.equal(
    breakerMap.has(`${NODE.id}:8000`),
    false,
    'superseded slow failures must NOT populate or reopen directBreaker for 60s',
  );

  // Replacement collector immediately polls: direct requests MUST NOT be paused
  failSlow = false;
  directRequests = 0;
  now += POLL_MS;
  t.mock.timers.setTime(now);
  const replacementResult = await probe.probeNodeEngines(
    NODE,
    NODE.host,
    [{ port: 8000, bind: NODE.host, process: 'vllm', pid: 8 }],
    [],
    NODE.host,
    { directHttpGetFn: customHttpGet },
  );
  assert.equal(replacementResult.length, 1);
  assert.equal(replacementResult[0].status, 'online');
  assert.equal(replacementResult[0].directHttpReachable, true);
  assert.equal(directRequests, 3, 'replacement collector must issue direct requests immediately');
});

test('P1 #1: superseded probe returning late token counters after removeNode never contaminates prevCounters rate cache', async (t) => {
  let now = 1_750_000_000_000;
  t.mock.timers.enable({ apis: ['Date'], now });

  const probe = new EngineProbe();
  let releaseStale!: () => void;
  const staleGate = new Promise<void>((resolve) => {
    releaseStale = resolve;
  });
  let staleStarted = 0;

  const staleHttpGet: typeof directHttpGet = async (_h, _p, urlPath) => {
    staleStarted += 1;
    await staleGate;
    if (urlPath === '/v1/models') {
      return { status: 200, contentType: 'application/json', body: MODELS };
    }
    if (urlPath === '/metrics') {
      return {
        status: 200,
        contentType: 'text/plain',
        body: [
          '# TYPE generation_tokens_total counter',
          'generation_tokens_total 500000',
        ].join('\n'),
      };
    }
    return { status: 200, contentType: 'application/json', body: '{}' };
  };

  let currentTokens = 100;
  const freshHttpGet: typeof directHttpGet = async (_h, _p, urlPath) => {
    if (urlPath === '/v1/models') {
      return { status: 200, contentType: 'application/json', body: MODELS };
    }
    if (urlPath === '/metrics') {
      return {
        status: 200,
        contentType: 'text/plain',
        body: [
          '# TYPE generation_tokens_total counter',
          `generation_tokens_total ${currentTokens}`,
        ].join('\n'),
      };
    }
    return { status: 200, contentType: 'application/json', body: '{}' };
  };

  const localNode: NodeConfig = {
    ...NODE,
    connection: 'local',
    isLocal: true,
    llmPorts: [8000],
  };

  // Start stale probe with huge 500,000 token counter
  const stalePromise = probe.probeNodeEngines(
    localNode,
    localNode.host,
    [{ port: 8000, bind: localNode.host, process: null, pid: 10 }],
    [],
    localNode.host,
    { directHttpGetFn: staleHttpGet },
  );
  for (let i = 0; i < 20 && staleStarted < 3; i += 1) {
    await nextTurn();
  }
  assert.equal(staleStarted, 3);

  // Remove node and run replacement collector baseline poll (100 tokens)
  probe.removeNode(localNode.id);
  const firstFresh = await probe.probeNodeEngines(
    localNode,
    localNode.host,
    [{ port: 8000, bind: localNode.host, process: null, pid: 11 }],
    [],
    localNode.host,
    { directHttpGetFn: freshHttpGet },
  );
  assert.equal(firstFresh.length, 1);
  assert.equal(firstFresh[0].outputTokensTotal, 100);

  // Now release the stale probe (500,000 tokens) AFTER replacement seeded prevCounters
  releaseStale();
  const staleOut = await stalePromise;
  assert.deepEqual(staleOut, []);

  // Second poll on replacement collector (+50 tokens over 2s -> 25 tok/s)
  currentTokens = 150;
  now += 2_000;
  t.mock.timers.setTime(now);
  const secondFresh = await probe.probeNodeEngines(
    localNode,
    localNode.host,
    [{ port: 8000, bind: localNode.host, process: null, pid: 11 }],
    [],
    localNode.host,
    { directHttpGetFn: freshHttpGet },
  );
  assert.equal(secondFresh.length, 1);
  assert.equal(
    secondFresh[0].decodeTps,
    25,
    'stale probe must NOT overwrite prevCounters with 500000 (which would cause a counter-reset null TPS)',
  );
});

test('P1 #1: aborted AbortSignal mid-probe never trips directBreaker or leaks halfOpenInFlight', async (t) => {
  let now = 1_750_000_000_000;
  t.mock.timers.enable({ apis: ['Date'], now });
  makeStubSsh(t, 'exit 7');

  const probe = new EngineProbe();
  const ac = new AbortController();
  let releasePending!: () => void;
  const pendingGate = new Promise<void>((resolve) => {
    releasePending = resolve;
  });

  let abortedMode = true;
  const customHttpGet: typeof directHttpGet = async (_h, _p, urlPath) => {
    if (abortedMode) {
      await pendingGate;
      return null;
    }
    if (urlPath === '/v1/models') {
      return { status: 200, contentType: 'application/json', body: MODELS };
    }
    return { status: 200, contentType: 'application/json', body: '{}' };
  };

  const p = probe.probeNodeEngines(
    NODE,
    NODE.host,
    [{ port: 8000, bind: NODE.host, process: 'vllm', pid: 7 }],
    [],
    NODE.host,
    { directHttpGetFn: customHttpGet, signal: ac.signal },
  );
  await nextTurn();
  ac.abort();
  releasePending();
  const abortedResult = await p;
  assert.deepEqual(abortedResult, []);

  const breakerMap = (
    probe as unknown as {
      directBreaker: Map<string, { failures: number; openUntil: number; halfOpenInFlight: boolean }>;
    }
  ).directBreaker;
  assert.equal(breakerMap.size, 0, 'aborted probe must not record breaker failures');

  abortedMode = false;
  now += POLL_MS;
  t.mock.timers.setTime(now);
  const ok = await probe.probeNodeEngines(
    NODE,
    NODE.host,
    [{ port: 8000, bind: NODE.host, process: 'vllm', pid: 7 }],
    [],
    NODE.host,
    { directHttpGetFn: customHttpGet },
  );
  assert.equal(ok.length, 1);
  assert.equal(ok[0].status, 'online');
  assert.equal(ok[0].directHttpReachable, true);
});
