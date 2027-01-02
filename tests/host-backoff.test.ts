import test, { type TestContext } from 'node:test';
import assert from 'node:assert/strict';
import { HostBackoff, isHostUnreachable } from '../server/collectors/ssh.ts';
import { DgxCollector } from '../server/collectors/dgxCollector.ts';
import { MacCollector } from '../server/collectors/macCollector.ts';
import { EngineProbe } from '../server/collectors/engineProbe.ts';
import type { NodeConfig } from '../shared/types.ts';

const POLL_MS = 2_500;
const REFUSED = 'ssh: connect to host 192.0.2.10 port 22: Connection refused';
const TIMED_OUT = 'ssh: connect to host 192.0.2.10 port 22: Operation timed out';
const AUTH = 'ops@192.0.2.10: Permission denied (publickey).';
const HUNG = 'SSH poll (192.0.2.10) timed out after 10s';

test('only failed connects count as unreachable', () => {
  for (const reason of [
    'Connection refused',
    'Connection timed out',
    'Operation timed out',
    'No route to host',
    'Host is down',
    'Network is unreachable',
  ]) {
    assert.equal(isHostUnreachable(`ssh: connect to host spark-1 port 2222: ${reason}`), true, reason);
  }
  assert.equal(isHostUnreachable(`some warning · ${REFUSED}`), true);
  assert.equal(isHostUnreachable('ssh: connect to host fe80::1%en0 port 22: No route to host'), true);

  for (const message of [
    AUTH,
    HUNG,
    'Host key verification failed.',
    'Connection timed out during banner exchange',
    'Connection closed by 192.0.2.10 port 22',
    'kex_exchange_identification: read: Connection reset by peer',
    'mux_client_request_session: read from master failed: Broken pipe',
    'Control socket connect(/tmp/s-1): Connection refused',
    'ssh: connect to host 192.0.2.10 port 22: failure',
    'ssh: connect to host 192.0.2.10 port 22: Permission denied',
    // ProxyJump: the jump host's failure is followed by the outer ssh's own error
    `${REFUSED} · Connection closed by UNKNOWN port 65535`,
    'curl: (7) Failed to connect to 192.0.2.10 port 22: Connection refused',
    '',
  ]) {
    assert.equal(isHostUnreachable(message), false, message);
  }
});

test('auth, hung and unknown failures keep the 3s to 30s backoff, also after an outage', (t) => {
  t.mock.method(Math, 'random', () => 0);
  const steps = [3_300, 6_600, 13_200, 26_400, 33_000, 33_000];
  const backoff = new HostBackoff();
  assert.deepEqual(steps.map(() => backoff.recordFailure(0)), steps);

  const afterOutage = new HostBackoff();
  for (let i = 0; i < 6; i++) afterOutage.recordFailure(i * 7_500, i * 7_500);
  assert.equal(afterOutage.isUnreachable(), true);
  assert.equal(afterOutage.recordFailure(60_000), 33_000);
  assert.equal(afterOutage.isUnreachable(), false);
});

test('quick retries end after 15 minutes and restart after a success', (t) => {
  t.mock.method(Math, 'random', () => 0);
  const backoff = new HostBackoff();
  for (let i = 0; i < 6; i++) backoff.recordFailure(0, 0);
  assert.equal(backoff.recordFailure(899_999, 899_999), 7_000);
  assert.equal(backoff.recordFailure(900_000, 900_000), 33_000);
  backoff.recordSuccess();
  for (let i = 0; i < 6; i++) backoff.recordFailure(1_000_000, 1_000_000);
  assert.equal(backoff.recordFailure(1_005_000, 1_000_000), 2_000);
});

interface Attempt {
  kind: string;
  at: number;
}

/** Poll on the scheduler's cadence on a fake clock; `fail` gives the ssh error, or null when up. */
function fleetOfOne(
  t: TestContext,
  platform: 'dgx-spark' | 'apple-silicon',
  fail: (now: number) => string | null,
) {
  let now = 1_750_000_000_000;
  const start = now;
  const clock = t.mock.method(Date, 'now', () => now);
  const random = t.mock.method(Math, 'random', () => 0);
  const attempts: Attempt[] = [];
  const exec = async (_script: string, _timeoutMs: number, kind: string) => {
    attempts.push({ kind, at: now - start });
    const error = fail(now - start);
    if (error) throw new Error(error);
    return { stdout: '', stderr: '', durationMs: 1 };
  };
  const probe = new EngineProbe();
  t.mock.method(probe, 'probeNodeEngines', async () => []);
  const config: NodeConfig = {
    id: 'node-1',
    name: 'node-1',
    platform,
    host: '192.0.2.10',
    connection: 'ssh',
    enabled: true,
    order: 0,
    tags: [],
  };
  const mactopStream: import('../server/collectors/ssh.ts').MactopStreamFactory = (
    _node,
    callbacks,
  ) => {
    attempts.push({ kind: 'mactop', at: now - start });
    const error = fail(now - start);
    if (error) {
      queueMicrotask(() => {
        callbacks.onExit({ code: 255, signal: null, stderr: error });
      });
    }
    return { stop: () => {} };
  };
  const collector =
    platform === 'dgx-spark'
      ? new DgxCollector(config, probe, exec)
      : new MacCollector(config, probe, exec, mactopStream);
  return {
    attempts,
    /** Returns the time of the first poll that reports `status`. */
    async until(status: string, limitMs: number): Promise<number> {
      while (now - start < limitMs) {
        const snapshot = await collector.poll();
        await new Promise((resolve) => setImmediate(resolve));
        const at = now - start;
        now += POLL_MS;
        if (snapshot.status === status) return at;
      }
      assert.fail(`never ${status}`);
    },
    close() {
      collector.dispose();
      clock.mock.restore();
      random.mock.restore();
    },
  };
}

for (const platform of ['dgx-spark', 'apple-silicon'] as const) {
  test(`${platform}: a refused host goes offline no sooner and comes back quickly`, async (t) => {
    const downAt = 10_000;
    const upAt = 200_000;
    const run = async (error: string) => {
      const node = fleetOfOne(t, platform, (at) => (at >= downAt && at < upAt ? error : null));
      await node.until('online', downAt);
      const offlineAt = await node.until('offline', upAt);
      const onlineAt = await node.until('online', upAt + 60_000);
      node.close();
      return { offlineAt, onlineAt, attempts: node.attempts };
    };

    const auth = await run(AUTH);
    for (const error of [REFUSED, TIMED_OUT]) {
      const down = await run(error);
      assert.equal(down.offlineAt, auth.offlineAt, 'time to offline must not depend on the error');
      assert.ok(down.onlineAt - upAt <= 7_500, `back after ${down.onlineAt - upAt} ms`);

      // One connection per attempt, and never the 6 in 30 s that trips `ufw limit`
      const retries = down.attempts.filter((a) => a.at > down.offlineAt && a.at < upAt);
      assert.ok(retries.length > 0);
      assert.deepEqual([...new Set(retries.map((a) => a.kind))], ['core']);
      for (const { at } of retries) {
        assert.ok(retries.filter((a) => a.at >= at && a.at < at + 30_000).length <= 5);
      }

      // The background refresh runs as soon as the host answers
      const back = down.attempts.filter((a) => a.at === down.onlineAt).map((a) => a.kind);
      assert.equal(back[0], 'core');
      assert.ok(back.includes('slow'));
    }

    // Login failures keep the full backoff and still try everything
    const authRetries = auth.attempts.filter(
      (a) => a.kind === 'core' && a.at > auth.offlineAt && a.at < upAt,
    );
    assert.deepEqual(
      authRetries.map((a) => a.at - auth.offlineAt),
      [7_500, 22_500, 50_000, 85_000, 120_000, 155_000],
    );
    assert.ok(auth.attempts.some((a) => a.kind === 'slow' && a.at === authRetries[0].at));
  });
}
