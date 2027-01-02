import test from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { EngineProbe } from "../server/collectors/engineProbe.ts";
import {
  MACTOP_MISSING_BACKOFF_MS,
  MACTOP_STREAM_INTERVAL_MS,
  MACTOP_STREAM_MAX_BACKOFF_MS,
  MACTOP_STREAM_MIN_RESPAWN_MS,
  MACTOP_STREAM_STABLE_MS,
  MACTOP_STREAM_STALL_MS,
  MACTOP_STALE_MAX_AGE_MS,
  MacCollector,
  MactopStreamParser,
  type MacExecFn,
} from "../server/collectors/macCollector.ts";
import {
  buildLocalMactopStreamScript,
  buildRemoteMactopStreamScript,
  buildSshMactopStreamArgs,
  getControlSocketPath,
  spawnLocalMactopStream,
  spawnSshMactopStream,
  type MactopStreamCallbacks,
  type MactopStreamExitInfo,
  type MactopStreamFactory,
} from "../server/collectors/ssh.ts";
import { collectorIdentityChanged } from "../server/store/clusterManager.ts";
import type { NodeConfig } from "../shared/types.ts";

const CORE_STDOUT = [
  "===IOACCEL===",
  '"PerformanceStatistics"={"Device Utilization %"=25,"In use system memory"=1073741824,"Alloc system memory"=2147483648}',
  "===VMSTAT===",
  "Mach Virtual Memory Statistics: (page size of 16384 bytes)",
  "Pages free: 100000.",
  "Pages active: 200000.",
  "Pages inactive: 50000.",
  "Pages wired down: 300000.",
  "Pages occupied by compressor: 25000.",
  "===SWAP===",
  "total = 0.00M  used = 0.00M  free = 0.00M",
  "===PRESSURE===",
  "1",
  "===MEMSIZE===",
  "549755813888",
  "===LOAD===",
  "{ 1.50 1.30 1.10 }",
  "===BOOTTIME===",
  "{ sec = 1700000000, usec = 0 }",
  "===PS===",
  "===PCPU===",
  "12.0",
  "===TOPCPU===",
].join("\n");

const SLOW_STDOUT = [
  "===STATIC===",
  "HOSTNAME|mac-1.local",
  "OS|macOS 15.4",
  "KERNEL|24.4.0",
  "ARCH|arm64",
  "CORES|32",
  "CPU_MODEL|Apple M3 Ultra",
  "MEMSIZE|549755813888",
  "GPU_CORES|80",
  "===PERFLEVELS===",
  "===IFCONFIG===",
  "===ARP===",
  "===LSOF===",
  "===NATIV_PIDS===",
  "===SPLASH_PIDS===",
  "===MTPLX_PIDS===",
  "===STRATA_PIDS===",
  "===DF===",
  "===DOCKER_STATUS===",
  "missing",
  "===DOCKER===",
].join("\n");

function makeSampleJson(gpuPowerW: number, cpuUsage = 20): string {
  return JSON.stringify({
    soc_metrics: {
      total_power: gpuPowerW + 25,
      gpu_power: gpuPowerW,
      cpu_power: 15,
      dram_power: 10,
      ane_power: 0,
      gpu_freq_mhz: 1398,
      gpu_active: 60,
      gpu_temp: 58,
      cpu_temp: 56,
      soc_temp: 57,
    },
    cpu_usage: cpuUsage,
    gpu_usage: 60,
    memory: {
      total: 512 * 1024 ** 3,
      used: 200 * 1024 ** 3,
      available: 312 * 1024 ** 3,
      pressure_state: "Nominal",
    },
    system_info: {
      name: "Apple M3 Ultra",
      core_count: 32,
      e_core_count: 8,
      p_core_count: 24,
      gpu_core_count: 80,
    },
  });
}

function makeBaseConfig(overrides: Partial<NodeConfig> = {}): NodeConfig {
  return {
    id: "mac-1",
    name: "Mac 1",
    platform: "apple-silicon",
    host: "192.0.2.31",
    connection: "ssh",
    sshUser: "ops",
    enabled: true,
    order: 0,
    tags: ["apple-silicon"],
    ...overrides,
  };
}

interface MockStreamRecord {
  node: Pick<NodeConfig, "host" | "sshUser" | "sshPort" | "connection" | "isLocal">;
  intervalMs?: number;
  stopped: boolean;
  stopCalls: number;
  emit: (text: string | Buffer) => void;
  exit: (info?: Partial<MactopStreamExitInfo>) => void;
}

function createMockStreamHarness() {
  const streams: MockStreamRecord[] = [];
  const factory: MactopStreamFactory = (node, callbacks: MactopStreamCallbacks, options) => {
    const rec: MockStreamRecord = {
      node: { ...node },
      intervalMs: options?.intervalMs,
      stopped: false,
      stopCalls: 0,
      emit: (text: string | Buffer) => {
        const buf = typeof text === "string" ? Buffer.from(text, "utf8") : text;
        callbacks.onStdout(buf);
      },
      exit: (info?: Partial<MactopStreamExitInfo>) => {
        callbacks.onExit({
          code: info?.code ?? 0,
          signal: info?.signal ?? null,
          stderr: info?.stderr ?? "",
          ...(info?.errorMessage ? { errorMessage: info.errorMessage } : {}),
        });
      },
    };
    streams.push(rec);
    return {
      stop: () => {
        rec.stopped = true;
        rec.stopCalls += 1;
      },
    };
  };
  return { streams, factory };
}

test("MactopStreamParser handles partial chunks, multi-byte UTF-8, multiple lines, CRLF, array-wrapped, and pretty-printed JSON", () => {
  const parser = new MactopStreamParser();

  // 1. Partial UTF-8 chunk split across multi-byte sequence inside a string
  const s1 = JSON.stringify({
    cpu_usage: 11.5,
    system_info: { name: "Apple M4 Max — Lab" },
  }) + "\n";
  const rawBuf = Buffer.from(s1, "utf8");
  const splitIdx = rawBuf.indexOf(0xe2) + 1; // split inside em-dash UTF-8 bytes
  assert.deepEqual(parser.push(rawBuf.subarray(0, splitIdx)), []);
  const parsed1 = parser.push(rawBuf.subarray(splitIdx));
  assert.equal(parsed1.length, 1);
  assert.equal(parsed1[0].cpu_usage, 11.5);
  assert.equal(parsed1[0].system_info?.name, "Apple M4 Max — Lab");

  // 2. Multiple NDJSON lines + CRLF + ANSI escapes in one chunk
  const multi = `\x1b[32m${makeSampleJson(31.5, 14)}\x1b[0m\r\n[${makeSampleJson(45.0, 22)}]\r\n`;
  const parsed2 = parser.push(Buffer.from(multi, "utf8"));
  assert.equal(parsed2.length, 2);
  assert.equal(parsed2[0].soc_metrics?.gpu_power, 31.5);
  assert.equal(parsed2[1].soc_metrics?.gpu_power, 45.0);

  // 3. Pretty-printed multi-line JSON object (older mactop format)
  const prettyObj = JSON.stringify(JSON.parse(makeSampleJson(52.2, 33)), null, 2) + "\n";
  const prettyLines = prettyObj.split("\n");
  const prettySamples = [];
  for (const line of prettyLines) {
    prettySamples.push(...parser.push(`${line}\n`));
  }
  assert.equal(prettySamples.length, 1);
  assert.equal(prettySamples[0].soc_metrics?.gpu_power, 52.2);

  // 4. Pretty-printed multi-line JSON array wrapper
  const prettyArr = JSON.stringify([JSON.parse(makeSampleJson(61.8, 44))], null, 2) + "\n";
  const arrSamples = parser.push(prettyArr);
  assert.equal(arrSamples.length, 1);
  assert.equal(arrSamples[0].soc_metrics?.gpu_power, 61.8);
});

test("MactopStreamParser recovers cleanly from warnings, malformed JSON, truncated frames, and oversized lines", () => {
  const parser = new MactopStreamParser(2048);

  // Stray warnings (including timestamped `[2027-...` unclosed brackets) + malformed lines do not wedge parser
  const noisy = [
    "[WARN] IOReport channel temporarily busy",
    "[ERROR: unclosed bracket warning",
    "[2027-01-02 unclosed timestamped warning",
    "{not valid json}",
    '{"broken": }',
    makeSampleJson(19.5, 12),
    "",
  ].join("\n");
  const res1 = parser.push(noisy);
  assert.equal(res1.length, 1);
  assert.equal(res1[0].soc_metrics?.gpu_power, 19.5);

  // Mid-string truncated JSON line recovers immediately on next valid NDJSON object AND pretty-printed object
  const midStringTrunc = `{"system_info":{"name":"Apple M4\n${makeSampleJson(22.5, 15)}\n`;
  const resMid = parser.push(midStringTrunc);
  assert.equal(resMid.length, 1);
  assert.equal(resMid[0].soc_metrics?.gpu_power, 22.5);

  // Unclosed `[` followed by array-wrapped sample recovers immediately
  const unclosedArr = `[\n[${makeSampleJson(24.5, 16)}]\n`;
  const resArr = parser.push(unclosedArr);
  assert.equal(resArr.length, 1);
  assert.equal(resArr[0].soc_metrics?.gpu_power, 24.5);

  // Truncated unclosed `{` followed by a fresh valid NDJSON object recovers immediately
  const truncated = `{"soc_metrics": {"gpu_power": 1\n${makeSampleJson(28.4, 18)}\n`;
  const res2 = parser.push(truncated);
  assert.equal(res2.length, 1);
  assert.equal(res2[0].soc_metrics?.gpu_power, 28.4);

  // Oversized single line (> 2048 bytes without newline) is dropped and next valid line parses cleanly
  const hugeNoise = "x".repeat(3000);
  assert.deepEqual(parser.push(hugeNoise), []);
  const res3 = parser.push(`tail\n${makeSampleJson(39.1, 25)}\n`);
  assert.equal(res3.length, 1);
  assert.equal(res3[0].soc_metrics?.gpu_power, 39.1);

  // Oversized unclosed multi-line frame resets cleanly and parses next sample
  parser.push("{\n");
  for (let i = 0; i < 40; i++) {
    parser.push(`  "k${i}": "${"a".repeat(80)}",\n`);
  }
  const res4 = parser.push(`${makeSampleJson(49.9, 30)}\n`);
  assert.equal(res4.length, 1);
  assert.equal(res4[0].soc_metrics?.gpu_power, 49.9);
});

test("MacCollector spawns exactly 1 persistent stream across many polls, updates metricsAgeMs, and survives metadata edits without respawn", async (t) => {
  let now = 1_750_000_000_000;
  t.mock.method(Date, "now", () => now);

  const probe = new EngineProbe();
  t.mock.method(probe, "probeNodeEngines", async () => []);

  const execFn: MacExecFn = async (_script, _timeoutMs, kind) => ({
    stdout: kind === "slow" ? SLOW_STDOUT : CORE_STDOUT,
    stderr: "",
    durationMs: 5,
  });

  const { streams, factory } = createMockStreamHarness();
  const cfg = makeBaseConfig();
  const collector = new MacCollector(cfg, probe, execFn, factory);

  try {
    // Poll 1 starts stream #1
    const snap1 = await collector.poll();
    assert.equal(snap1.status, "online");
    assert.equal(streams.length, 1);
    assert.equal(streams[0].intervalMs, MACTOP_STREAM_INTERVAL_MS);

    // Stream delivers sample #1
    now += 200;
    streams[0].emit(`${makeSampleJson(41.0, 20)}\n`);

    // 10 consecutive polls with periodic stream samples -> STILL exactly 1 stream spawn
    for (let i = 0; i < 10; i++) {
      now += 2_000;
      streams[0].emit(`${makeSampleJson(42.0 + i, 20 + i)}\n`);
      now += 500;
      const snap = await collector.poll();
      assert.equal(snap.metricsSource, "mactop");
      assert.equal(snap.collectorSource, "mactop");
      assert.equal(snap.gpu?.powerW, 42.0 + i);
      assert.equal(snap.metricsAgeMs, 500);
    }
    assert.equal(streams.length, 1, "must spawn exactly 1 persistent stream across polls");
    assert.equal(streams[0].stopped, false);

    // Metadata-only updateConfig (name, tags, sleepTolerant, llmPorts) must NOT restart stream
    collector.updateConfig({
      ...cfg,
      name: "Mac 1 Renamed",
      tags: ["studio"],
      sleepTolerant: true,
      llmPorts: [8080],
    });
    assert.equal(streams[0].stopped, false);
    assert.equal(streams.length, 1);

    now += 1_500;
    streams[0].emit(`${makeSampleJson(88.5, 45)}\n`);
    now += 300;
    const snapAfterMeta = await collector.poll();
    assert.equal(snapAfterMeta.name, "Mac 1 Renamed");
    assert.equal(snapAfterMeta.gpu?.powerW, 88.5);
    assert.equal(snapAfterMeta.metricsAgeMs, 300);
    assert.equal(streams.length, 1, "metadata-only updateConfig must cause 0 extra spawns");

    // Target swap MUST stop old stream, ignore stale old-stream events, and start a fresh stream
    collector.updateConfig({
      ...cfg,
      host: "192.0.2.32",
    });
    assert.equal(streams[0].stopped, true);
    assert.equal(streams[0].stopCalls, 1);

    // Late stdout/exit from stopped stream #1 must be completely ignored
    streams[0].emit(`${makeSampleJson(999.0, 99)}\n`);
    streams[0].exit({ code: 127 });

    now += 100;
    const snapAfterSwap = await collector.poll();
    assert.equal(streams.length, 2, "target swap must launch a fresh stream for new host");
    assert.equal(streams[1].node.host, "192.0.2.32");
    assert.equal(snapAfterSwap.metricsSource, "fallback", "stale sample from old host must be ignored");

    streams[1].emit(`${makeSampleJson(33.3, 15)}\n`);
    now += 2_500;
    const snapNewHost = await collector.poll();
    assert.equal(snapNewHost.metricsSource, "mactop");
    assert.equal(snapNewHost.gpu?.powerW, 33.3);
  } finally {
    collector.dispose();
  }

  assert.equal(streams[1].stopped, true, "dispose must stop active stream");
  // Late events after dispose must not throw or respawn
  streams[1].emit(`${makeSampleJson(123.0, 50)}\n`);
  streams[1].exit({ code: 1 });
  assert.equal(streams.length, 2);
});

test("MacCollector exit 127 triggers immediate macos-fallback and 5-minute backoff before retrying", async (t) => {
  let now = 1_750_000_000_000;
  t.mock.method(Date, "now", () => now);

  const probe = new EngineProbe();
  t.mock.method(probe, "probeNodeEngines", async () => []);
  const execFn: MacExecFn = async (_script, _timeoutMs, kind) => ({
    stdout: kind === "slow" ? SLOW_STDOUT : CORE_STDOUT,
    stderr: "",
    durationMs: 4,
  });

  const { streams, factory } = createMockStreamHarness();
  const collector = new MacCollector(makeBaseConfig(), probe, execFn, factory);

  try {
    await collector.poll();
    assert.equal(streams.length, 1);

    // Binary missing -> exit 127
    streams[0].exit({ code: 127 });

    now += 2_500;
    const snapFallback = await collector.poll();
    assert.equal(snapFallback.status, "online");
    assert.equal(snapFallback.metricsSource, "fallback");
    assert.equal(snapFallback.collectorSource, "macos-fallback");
    assert.ok(
      snapFallback.unavailable.some((u) => u.metric === "mactop"),
      "exit 127 must immediately surface mactop unavailable",
    );
    assert.equal(streams.length, 1, "must NOT respawn while inside 5-minute missing-binary backoff");

    // Still inside 5-minute window (at +299s) -> still 0 respawns
    now += MACTOP_MISSING_BACKOFF_MS - 3_500;
    await collector.poll();
    assert.equal(streams.length, 1);

    // Past 5-minute window -> retries once (e.g. user ran `brew install mactop`)
    now += 2_000;
    await collector.poll();
    assert.equal(streams.length, 2, "must probe again after 5-minute missing-binary backoff expires");

    // Installed now -> emits sample and transitions back to mactop
    streams[1].emit(`${makeSampleJson(55.0, 25)}\n`);
    now += 2_500;
    const snapRecovered = await collector.poll();
    assert.equal(snapRecovered.metricsSource, "mactop");
    assert.equal(snapRecovered.collectorSource, "mactop");
    assert.equal(snapRecovered.gpu?.powerW, 55.0);
  } finally {
    collector.dispose();
  }
});

test("MacCollector anti-tight-loop backs off exponentially on short-lived exit 0 (0 or 1 sample) and resets only after stabilizing", async (t) => {
  let now = 1_750_000_000_000;
  t.mock.method(Date, "now", () => now);

  const probe = new EngineProbe();
  t.mock.method(probe, "probeNodeEngines", async () => []);
  const execFn: MacExecFn = async (_script, _timeoutMs, kind) => ({
    stdout: kind === "slow" ? SLOW_STDOUT : CORE_STDOUT,
    stderr: "",
    durationMs: 4,
  });

  const { streams, factory } = createMockStreamHarness();
  const collector = new MacCollector(makeBaseConfig(), probe, execFn, factory);

  try {
    const expectedDelays = [
      MACTOP_STREAM_MIN_RESPAWN_MS, // 5s
      10_000,
      20_000,
      40_000,
      MACTOP_STREAM_MAX_BACKOFF_MS, // 60s cap
      MACTOP_STREAM_MAX_BACKOFF_MS, // stays capped at 60s
    ];

    await collector.poll();
    assert.equal(streams.length, 1);

    for (let i = 0; i < expectedDelays.length; i++) {
      const idx: number = streams.length - 1;
      // Simulate broken older mactop that prints 1 sample and exits 0 after 200ms
      now += 200;
      streams[idx].emit(`${makeSampleJson(30 + i, 10)}\n`);
      streams[idx].exit({ code: 0 });

      const delay = expectedDelays[i];
      // Just before backoff expires -> MUST NOT respawn
      now += delay - 100;
      await collector.poll();
      assert.equal(
        streams.length,
        idx + 1,
        `must not respawn before ${delay}ms backoff on failure #${i + 1}`,
      );

      // Right at backoff expiry -> respawns once
      now += 100;
      await collector.poll();
      assert.equal(
        streams.length,
        idx + 2,
        `must respawn after ${delay}ms backoff on failure #${i + 1}`,
      );
    }

    // Now stabilize the latest stream with BOTH >= 2 samples AND >= 10s uptime -> resets failure backoff to 5s
    const stableStream = streams[streams.length - 1];
    now += 2_000;
    stableStream.emit(`${makeSampleJson(44.0, 20)}\n`);
    now += MACTOP_STREAM_STABLE_MS;
    stableStream.emit(`${makeSampleJson(45.0, 21)}\n`);
    stableStream.exit({ code: 1 });

    // Backoff must be back at minimum 5s (not 60s)
    now += MACTOP_STREAM_MIN_RESPAWN_MS - 100;
    await collector.poll();
    assert.equal(streams.length, expectedDelays.length + 1);

    now += 100;
    await collector.poll();
    assert.equal(
      streams.length,
      expectedDelays.length + 2,
      "stabilized stream must reset exponential backoff back to 5s minimum cooldown",
    );
  } finally {
    collector.dispose();
  }
});

test("MactopStreamParser recovers immediately when a truncated JSON object is followed by 5 pretty-printed multi-line samples", () => {
  const parser = new MactopStreamParser();
  const makePretty = (gpuPowerW: number) =>
    JSON.stringify(JSON.parse(makeSampleJson(gpuPowerW, 25)), null, 2);

  // Case A: truncated pretty-printed multi-line object followed by 5 valid pretty-printed objects
  const truncatedPretty = '{\n  "soc_metrics": {\n    "gpu_power": 10\n';
  const fivePretty = [51, 52, 53, 54, 55].map((p) => `${makePretty(p)}\n`).join("");
  const outA = parser.push(truncatedPretty + fivePretty);
  assert.deepEqual(
    outA.map((s) => s.soc_metrics?.gpu_power),
    [51, 52, 53, 54, 55],
    "all 5 pretty-printed multi-line samples after a truncated pretty object must be emitted",
  );

  // Case B: truncated single-line object (including trailing colon/comma) followed by 5 valid pretty-printed objects
  const truncatedSingle = '{"soc_metrics": {"gpu_power":\n';
  const fivePretty2 = [61, 62, 63, 64, 65].map((p) => `${makePretty(p)}\n`).join("");
  const outB = parser.push(truncatedSingle + fivePretty2);
  assert.deepEqual(
    outB.map((s) => s.soc_metrics?.gpu_power),
    [61, 62, 63, 64, 65],
    "all 5 pretty-printed multi-line samples after a truncated single-line object must be emitted",
  );
});

test("MacCollector P1 #1: metricsAgeMs always matches the published sample timestamp across async engine probing and never publishes >30s stale samples", async (t) => {
  let now = 1_750_000_000_000;
  t.mock.method(Date, "now", () => now);

  const probe = new EngineProbe();
  let onProbeEnter: (() => void) | null = null;
  t.mock.method(probe, "probeNodeEngines", async () => {
    onProbeEnter?.();
    return [];
  });

  const execFn: MacExecFn = async (_script, _timeoutMs, kind) => ({
    stdout: kind === "slow" ? SLOW_STDOUT : CORE_STDOUT,
    stderr: "",
    durationMs: 4,
  });

  const { streams, factory } = createMockStreamHarness();
  const collector = new MacCollector(makeBaseConfig(), probe, execFn, factory);

  try {
    // Poll 1: start stream and emit sample #1 (gpu_power = 40W) at t = 0
    await collector.poll();
    assert.equal(streams.length, 1);
    streams[0].emit(`${makeSampleJson(40.0, 20)}\n`);

    // Poll 2 at t = 5_000: while engineProbe awaits, clock advances +500ms and stream delivers sample #2 (gpu_power = 88W)
    now += 5_000;
    onProbeEnter = () => {
      now += 400;
      streams[0].emit(`${makeSampleJson(88.0, 44)}\n`);
      now += 100;
    };
    const snap2 = await collector.poll();
    onProbeEnter = null;
    // Published metrics AND metricsAgeMs MUST both correspond to sample #2 (88W, age = 100ms), never 40W + 100ms!
    assert.equal(snap2.metricsSource, "mactop");
    assert.equal(snap2.gpu?.powerW, 88.0);
    assert.equal(snap2.metricsAgeMs, 100);

    // Poll 3: sample #2 is 29_500ms old when core completes, then engine probing takes 1_500ms -> 31_000ms (> 30s cutoff)
    now += 29_400; // sample #2 age is now 29_500ms
    onProbeEnter = () => {
      now += 1_500; // sample #2 age crosses 31_000ms (> MACTOP_STALE_MAX_AGE_MS = 30_000ms)
    };
    const snap3 = await collector.poll();
    onProbeEnter = null;
    assert.equal(snap3.metricsSource, "fallback", "sample aging past 30s during engine probe must NOT be published");
    assert.equal(snap3.collectorSource, "macos-fallback");
    assert.equal(snap3.metricsAgeMs, null);
  } finally {
    collector.dispose();
  }
});

test("MacCollector P1 #2: omitted sshPort (inherited) vs explicit sshPort: 22 is treated as a target change across collector, cluster identity, and mux path", async (t) => {
  let now = 1_750_000_000_000;
  t.mock.method(Date, "now", () => now);

  const probe = new EngineProbe();
  t.mock.method(probe, "probeNodeEngines", async () => []);
  const execFn: MacExecFn = async (_script, _timeoutMs, kind) => ({
    stdout: kind === "slow" ? SLOW_STDOUT : CORE_STDOUT,
    stderr: "",
    durationMs: 4,
  });

  const cfgInherited = makeBaseConfig(); // sshPort: undefined
  const cfgExplicit22 = makeBaseConfig({ sshPort: 22 });

  // Cluster identity and ControlMaster socket paths must distinguish undefined vs 22
  assert.equal(collectorIdentityChanged(cfgInherited, cfgExplicit22), true);
  assert.equal(collectorIdentityChanged(cfgExplicit22, cfgInherited), true);
  assert.notEqual(
    getControlSocketPath(cfgInherited),
    getControlSocketPath(cfgExplicit22),
    "inherited sshPort and explicit sshPort 22 must not collide on the same ControlMaster socket",
  );

  const { streams, factory } = createMockStreamHarness();
  const collector = new MacCollector(cfgInherited, probe, execFn, factory);

  try {
    await collector.poll();
    assert.equal(streams.length, 1);
    assert.equal(streams[0].node.sshPort, undefined);

    // Switch undefined -> 22: must stop old stream and spawn new stream with sshPort: 22
    collector.updateConfig(cfgExplicit22);
    assert.equal(streams[0].stopped, true);
    now += 100;
    await collector.poll();
    assert.equal(streams.length, 2);
    assert.equal(streams[1].node.sshPort, 22);

    // Switch 22 -> undefined: must stop stream #2 and spawn new stream with sshPort: undefined
    collector.updateConfig(cfgInherited);
    assert.equal(streams[1].stopped, true);
    now += 100;
    await collector.poll();
    assert.equal(streams.length, 3);
    assert.equal(streams[2].node.sshPort, undefined);
  } finally {
    collector.dispose();
  }
});

test("MacCollector P2 #3: short-lived 2-sample bursts still engage exponential backoff and rapid offline teardown still enforces 5s minimum spawn spacing", async (t) => {
  let now = 1_750_000_000_000;
  t.mock.method(Date, "now", () => now);
  t.mock.method(Math, "random", () => 0);

  const probe = new EngineProbe();
  t.mock.method(probe, "probeNodeEngines", async () => []);

  let failCore: string | null = null;
  const execFn: MacExecFn = async (_script, _timeoutMs, kind) => {
    if (failCore) throw new Error(failCore);
    return {
      stdout: kind === "slow" ? SLOW_STDOUT : CORE_STDOUT,
      stderr: "",
      durationMs: 4,
    };
  };

  const { streams, factory } = createMockStreamHarness();
  const collector = new MacCollector(makeBaseConfig(), probe, execFn, factory);

  try {
    // (a) Repeated streams emitting 2 samples in the same millisecond (< 10s uptime) and exiting 0 MUST still back off exponentially
    await collector.poll();
    assert.equal(streams.length, 1);

    const delays = [MACTOP_STREAM_MIN_RESPAWN_MS, 10_000, 20_000];
    for (let i = 0; i < delays.length; i++) {
      const idx: number = streams.length - 1;
      // 2 valid samples immediately at t + 0ms, then exit 0
      streams[idx].emit(`${makeSampleJson(30 + i, 10)}\n${makeSampleJson(31 + i, 11)}\n`);
      streams[idx].exit({ code: 0 });

      now += delays[i] - 100;
      await collector.poll();
      assert.equal(streams.length, idx + 1, `2-sample burst must NOT reset backoff (step ${i + 1})`);

      now += 100;
      await collector.poll();
      assert.equal(streams.length, idx + 2);
    }

    // (b) Rapid offline teardown before exit callback still enforces MACTOP_STREAM_MIN_RESPAWN_MS (5s) from lastStreamSpawnAt
    const collector3 = new MacCollector(makeBaseConfig({ host: "192.0.2.41" }), probe, execFn, factory);
    try {
      failCore = "SSH poll (192.0.2.41) failed";
      const countBefore = streams.length;
      const off1 = await collector3.poll(); // spawns stream at T0, core fails -> immediate offline -> stops stream (no onExit)
      assert.equal(off1.status, "offline");
      assert.equal(streams.length, countBefore + 1);
      assert.equal(streams[countBefore].stopped, true);

      // Host comes back at T0 + 3_500ms (past 3.3s HostBackoff, still < 5_000ms MACTOP_STREAM_MIN_RESPAWN_MS)
      failCore = null;
      now += 3_500;
      const recEarly = await collector3.poll();
      assert.equal(recEarly.status, "online");
      assert.equal(
        streams.length,
        countBefore + 1,
        "offline teardown before onExit must still enforce 5s minimum spawn spacing",
      );

      // Once T0 + 5_000ms is reached -> replacement stream spawns cleanly
      now += 1_500;
      await collector3.poll();
      assert.equal(streams.length, countBefore + 2);
    } finally {
      collector3.dispose();
    }
  } finally {
    collector.dispose();
  }
});

test("MacCollector P2 #4: synchronous exception from stream factory does not escape poll() and engages backoff", async (t) => {
  let now = 1_750_000_000_000;
  t.mock.method(Date, "now", () => now);

  const probe = new EngineProbe();
  t.mock.method(probe, "probeNodeEngines", async () => []);
  const execFn: MacExecFn = async (_script, _timeoutMs, kind) => ({
    stdout: kind === "slow" ? SLOW_STDOUT : CORE_STDOUT,
    stderr: "",
    durationMs: 4,
  });

  let factoryCalls = 0;
  const throwingFactory: MactopStreamFactory = () => {
    factoryCalls += 1;
    throw new Error("synthetic spawn EAGAIN");
  };

  const collector = new MacCollector(makeBaseConfig(), probe, execFn, throwingFactory);
  try {
    // Poll 1: factory throws synchronously -> caught cleanly, core snapshot still online
    const snap1 = await collector.poll();
    assert.equal(snap1.status, "online");
    assert.equal(snap1.collectorSource, "macos-fallback");
    assert.equal(factoryCalls, 1);

    // Within 5s backoff -> factory is NOT retried
    now += MACTOP_STREAM_MIN_RESPAWN_MS - 100;
    const snap2 = await collector.poll();
    assert.equal(snap2.status, "online");
    assert.equal(factoryCalls, 1);

    // After 5s backoff -> retries once
    now += 100;
    const snap3 = await collector.poll();
    assert.equal(snap3.status, "online");
    assert.equal(factoryCalls, 2);
  } finally {
    collector.dispose();
  }
});

test("MacCollector stall watchdog kills wedged stream after 20s, decays stale mactop after 30s, and recovers cleanly", async (t) => {
  let now = 1_750_000_000_000;
  t.mock.method(Date, "now", () => now);

  const probe = new EngineProbe();
  t.mock.method(probe, "probeNodeEngines", async () => []);
  const execFn: MacExecFn = async (_script, _timeoutMs, kind) => ({
    stdout: kind === "slow" ? SLOW_STDOUT : CORE_STDOUT,
    stderr: "",
    durationMs: 4,
  });

  const { streams, factory } = createMockStreamHarness();
  const collector = new MacCollector(makeBaseConfig(), probe, execFn, factory);

  try {
    await collector.poll();
    assert.equal(streams.length, 1);

    // Emit one valid sample at t = 0
    streams[0].emit(`${makeSampleJson(62.0, 25)}\n`);
    now += 2_500;
    const freshSnap = await collector.poll();
    assert.equal(freshSnap.metricsSource, "mactop");
    assert.equal(freshSnap.gpu?.powerW, 62.0);
    assert.equal(streams[0].stopped, false);

    // Stream goes silent until MACTOP_STREAM_STALL_MS (20s since last sample)
    now += MACTOP_STREAM_STALL_MS - 2_500;
    const stalledSnap = await collector.poll();
    assert.equal(streams[0].stopped, true, "stall watchdog must stop silent stream at 20s");
    assert.equal(streams.length, 1, "must wait minimum respawn cooldown before spawning replacement");
    // Still within MACTOP_STALE_MAX_AGE_MS (30s): power briefly retained while live ioreg/vm_stat takes over util
    assert.equal(stalledSnap.metricsSource, "mactop");
    assert.equal(stalledSnap.gpu?.utilPct, 25, "stale mactop window must prefer live ioreg GPU util");

    // Advance past 30s stale limit without new samples (and keep replacement silent too)
    now += MACTOP_STREAM_MIN_RESPAWN_MS;
    await collector.poll();
    assert.equal(streams.length, 2, "must respawn after 5s cooldown");

    now += MACTOP_STALE_MAX_AGE_MS - MACTOP_STREAM_STALL_MS - MACTOP_STREAM_MIN_RESPAWN_MS + 1_000;
    const expiredSnap = await collector.poll();
    assert.equal(expiredSnap.metricsSource, "fallback", "stale mactop must expire to native fallback after 30s");
    assert.equal(expiredSnap.collectorSource, "macos-fallback");
    assert.equal(expiredSnap.metricsAgeMs, null);

    // Replacement stream delivers fresh telemetry -> recovers immediately
    streams[1].emit(`${makeSampleJson(71.5, 35)}\n`);
    now += 1_000;
    const recoveredSnap = await collector.poll();
    assert.equal(recoveredSnap.metricsSource, "mactop");
    assert.equal(recoveredSnap.collectorSource, "mactop");
    assert.equal(recoveredSnap.gpu?.powerW, 71.5);
    assert.equal(recoveredSnap.metricsAgeMs, 1_000);
  } finally {
    collector.dispose();
  }
});

test("MacCollector honors HostBackoff unreachable state and stops stream on offline without poisoning backoff", async (t) => {
  let now = 1_750_000_000_000;
  t.mock.method(Date, "now", () => now);
  t.mock.method(Math, "random", () => 0);

  const probe = new EngineProbe();
  t.mock.method(probe, "probeNodeEngines", async () => []);

  let failCore: string | null = null;
  const execFn: MacExecFn = async (_script, _timeoutMs, kind) => {
    if (failCore) throw new Error(failCore);
    return {
      stdout: kind === "slow" ? SLOW_STDOUT : CORE_STDOUT,
      stderr: "",
      durationMs: 4,
    };
  };

  const { streams, factory } = createMockStreamHarness();
  const collector = new MacCollector(makeBaseConfig(), probe, execFn, factory);

  try {
    // Healthy online start -> stream #1 active
    await collector.poll();
    assert.equal(streams.length, 1);
    streams[0].emit(`${makeSampleJson(40.0, 20)}\n`);

    // Host becomes unreachable -> 3 core failures transition to offline & stop stream #1
    failCore = "ssh: connect to host 192.0.2.31 port 22: Connection refused";
    now += 2_500;
    await collector.poll(); // fail 1 (grace)
    assert.equal(streams[0].stopped, false);
    now += 2_500;
    await collector.poll(); // fail 2 (grace, sets 3.3s backoff)
    assert.equal(streams[0].stopped, false);
    now += 5_000;
    const offSnap = await collector.poll(); // fail 3 -> offline + unreachable
    assert.equal(offSnap.status, "offline");
    assert.equal(streams[0].stopped, true, "offline transition must stop active mactop stream");

    // While unreachable, retries MUST NOT spawn mactop stream
    for (let i = 0; i < 3; i++) {
      now += 8_000;
      await collector.poll();
    }
    assert.equal(streams.length, 1, "must NOT spawn mactop stream while HostBackoff is unreachable");

    // Host recovers -> core succeeds -> stream #2 spawns IMMEDIATELY on the same poll (backoff was not poisoned)
    failCore = null;
    now += 8_000;
    const recSnap = await collector.poll();
    assert.equal(recSnap.status, "online");
    assert.equal(streams.length, 2, "must immediately resume mactop stream once core poll succeeds");
  } finally {
    collector.dispose();
  }
});

test("MacCollector with customExec and no customMactopStream never spawns real OS processes", async () => {
  const probe = new EngineProbe();
  const origProbe = probe.probeNodeEngines.bind(probe);
  probe.probeNodeEngines = async () => [];
  const execFn: MacExecFn = async (_script, _timeoutMs, kind) => ({
    stdout: kind === "slow" ? SLOW_STDOUT : CORE_STDOUT,
    stderr: "",
    durationMs: 4,
  });

  const collector = new MacCollector(
    makeBaseConfig({ connection: "local", isLocal: true }),
    probe,
    execFn,
  );
  try {
    const snap = await collector.poll();
    assert.equal(snap.status, "online");
    assert.equal(snap.collectorSource, "macos-fallback");
  } finally {
    probe.probeNodeEngines = origProbe;
    collector.dispose();
  }
});

test("SSH and local mactop stream command builders enforce safe options, stdin-EOF watchdog, and target validation", () => {
  const localScript = buildLocalMactopStreamScript(2_000);
  assert.match(localScript, /\[ -n "\$mactop_bin" \] \|\| exit 127/);
  assert.match(localScript, /exec "\$mactop_bin" --headless --count 0 -i 2000/);

  const remoteScript = buildRemoteMactopStreamScript(2_000);
  assert.match(remoteScript, /exit 127/);
  assert.match(remoteScript, /exec 3<&0 <\/dev\/null/);
  assert.match(remoteScript, /--headless --count 0 -i 2000 <\/dev\/null 3<&- 2>\/dev\/null &/);
  assert.match(remoteScript, /while IFS= read -r _;/);
  assert.match(remoteScript, /<&3 3<&- >\/dev\/null 2>&1 &/);
  assert.match(remoteScript, /exec 3<&-/);
  assert.match(remoteScript, /kill -TERM "\$mpid"/);
  assert.match(remoteScript, /kill -KILL "\$mpid"/);
  assert.match(remoteScript, /trap /);

  const sshArgs = buildSshMactopStreamArgs({
    host: "192.0.2.31",
    sshUser: "ops",
    sshPort: 2222,
  });
  const sepIdx = sshArgs.indexOf("--");
  assert.ok(sepIdx > 0, "must include -- separator before target");
  const flagArgs = sshArgs.slice(0, sepIdx);
  assert.ok(flagArgs.includes("BatchMode=yes"));
  assert.ok(flagArgs.includes("ConnectTimeout=5"));
  assert.ok(flagArgs.includes("ServerAliveInterval=10"));
  assert.ok(flagArgs.includes("ServerAliveCountMax=2"));
  assert.ok(flagArgs.includes("ControlMaster=no"));
  assert.ok(flagArgs.includes("ControlPath=none"));
  assert.ok(flagArgs.includes("ClearAllForwardings=yes"));
  assert.ok(flagArgs.includes("RequestTTY=no"));
  assert.ok(flagArgs.includes("StdinNull=no"));
  assert.ok(flagArgs.includes("ForkAfterAuthentication=no"));
  assert.ok(flagArgs.includes("LogLevel=ERROR"));
  assert.equal(flagArgs[flagArgs.indexOf("-p") + 1], "2222");
  assert.equal(sshArgs[sepIdx + 1], "ops@192.0.2.31");
  assert.ok(sshArgs[sepIdx + 2].startsWith("sh -c '"));
  assert.match(sshArgs[sepIdx + 2], /--headless --count 0 -i 2000/);

  // Bracketed IPv6 host normalized safely without brackets
  const ipv6Args = buildSshMactopStreamArgs({ host: "[2001:db8::31]" });
  const ipv6Sep = ipv6Args.indexOf("--");
  assert.equal(ipv6Args[ipv6Sep + 1], "2001:db8::31");

  // Rejects flag-injectable host, unsafe user, and invalid port
  assert.throws(() => buildSshMactopStreamArgs({ host: "-oProxyCommand=id" }), /Invalid SSH host/);
  assert.throws(() => buildSshMactopStreamArgs({ host: "192.0.2.31;id" }), /Invalid SSH host/);
  assert.throws(
    () => buildSshMactopStreamArgs({ host: "192.0.2.31", sshUser: "-oFoo=bar" }),
    /Invalid SSH user/,
  );
  assert.throws(
    () => buildSshMactopStreamArgs({ host: "192.0.2.31", sshPort: 70000 }),
    /Invalid SSH port/,
  );
});

test("spawnSshMactopStream reports invalid target asynchronously via onExit without spawning ssh", async () => {
  const exitInfo = await new Promise<MactopStreamExitInfo>((resolve) => {
    spawnSshMactopStream(
      { host: "-oProxyCommand=id" },
      {
        onStdout: () => assert.fail("invalid target must not emit stdout"),
        onExit: (info) => resolve(info),
      },
    );
  });
  assert.equal(exitInfo.code, 1);
  assert.match(exitInfo.errorMessage ?? "", /Invalid SSH host/);
});

test("remote watchdog script and local process group escalate TERM->KILL on SIGTERM-ignoring long-lived stub, exit 127 when absent, and clean up exit listeners", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-mactop-stub-"));
  const pidFile = path.join(tmpDir, "stub.pid");
  const stubPath = path.join(tmpDir, "mactop");

  // Long-lived (exec sleep 30) POSIX shell stub that traps/ignores SIGTERM (zero real mactop/SSH).
  // Emits 3 samples quickly then enters `exec sleep 30` (preserving SIG_IGN for TERM and same PID)
  // so neither natural exit nor stdout SIGPIPE can terminate it — only SIGKILL escalation can.
  const stubScript = [
    "#!/bin/sh",
    "trap '' TERM",
    `printf '%s\\n' "$$" > "${pidFile}"`,
    "i=1",
    'while [ "$i" -le 3 ]; do',
    '  printf \'{"cpu_usage":%d,"soc_metrics":{"gpu_power":%d}}\\n\' "$i" "$i"',
    "  i=$((i + 1))",
    "  sleep 0.03",
    "done",
    "exec sleep 30",
  ].join("\n");
  fs.writeFileSync(stubPath, stubScript, { mode: 0o755 });

  let remoteStubPid: number | null = null;
  let localStubPgid: number | null = null;

  try {
    // (a) & (b): Remote watchdog script with open stdin emits multiple lines, then escalates TERM->KILL on stdin EOF (<4s) with zero orphan
    const remoteScript = buildRemoteMactopStreamScript(2_000);
    const child = spawn("/bin/sh", ["-c", remoteScript], {
      stdio: ["pipe", "pipe", "pipe"],
      env: { ...process.env, PATH: `${tmpDir}:/usr/bin:/bin`, HOME: tmpDir },
    });

    const parser = new MactopStreamParser();
    const received: number[] = [];
    await new Promise<void>((resolve, reject) => {
      const timeout = setTimeout(() => {
        child.kill("SIGKILL");
        reject(new Error(`Timed out waiting for >=3 samples from stub (got ${received.length})`));
      }, 4_000);

      child.stdout.on("data", (chunk: Buffer) => {
        for (const s of parser.push(chunk)) {
          if (typeof s.cpu_usage === "number") {
            received.push(s.cpu_usage);
          }
        }
        if (received.length >= 3) {
          clearTimeout(timeout);
          resolve();
        }
      });
      child.on("exit", (code, sig) => {
        if (received.length < 3) {
          clearTimeout(timeout);
          reject(new Error(`Remote script exited prematurely (code=${code}, sig=${sig}) after ${received.length} samples`));
        }
      });
    });

    assert.ok(received.length >= 3, "remote watchdog must keep stub alive across multiple samples while stdin is open");
    remoteStubPid = Number(fs.readFileSync(pidFile, "utf8").trim());
    assert.ok(Number.isInteger(remoteStubPid) && remoteStubPid > 0);

    // Close stdin (simulating SSH disconnect / local stop) -> watchdog must escalate TERM->KILL well before sleep 30 (<4s)
    const eofStart = Date.now();
    const closed = new Promise<{ code: number | null; signal: NodeJS.Signals | null }>((resolve, reject) => {
      const timeout = setTimeout(() => {
        child.kill("SIGKILL");
        reject(new Error("Remote script did not kill SIGTERM-ignoring stub after stdin EOF"));
      }, 4_000);
      child.on("close", (code, signal) => {
        clearTimeout(timeout);
        resolve({ code, signal });
      });
    });
    child.stdin.end();
    await closed;
    const eofElapsedMs = Date.now() - eofStart;
    assert.ok(
      eofElapsedMs < 4_000,
      `watchdog must escalate TERM->KILL well before 30s natural exit (took ${eofElapsedMs}ms)`,
    );

    // Verify zero orphan remote stub PID remains alive
    let stubAlive = false;
    try {
      process.kill(remoteStubPid, 0);
      stubAlive = true;
    } catch (err) {
      assert.equal((err as NodeJS.ErrnoException).code, "ESRCH");
    }
    assert.equal(stubAlive, false, "closing stdin must kill SIGTERM-ignoring remote stub with zero orphans");
    remoteStubPid = null;

    // (c): Absent mactop exits 127 (strip Homebrew paths in test copy so host installs never run real mactop)
    const absentScript = remoteScript.replace(
      /^export PATH=.*$/m,
      `export PATH="/usr/bin:/bin"`,
    );
    const absentCode = await new Promise<number | null>((resolve, reject) => {
      const c = spawn("/bin/sh", ["-c", absentScript], {
        stdio: ["pipe", "pipe", "pipe"],
        env: { PATH: "/usr/bin:/bin", HOME: tmpDir },
      });
      const timeout = setTimeout(() => {
        c.kill("SIGKILL");
        reject(new Error("Absent mactop test timed out"));
      }, 3_000);
      c.on("close", (code) => {
        clearTimeout(timeout);
        resolve(code);
      });
    });
    assert.equal(absentCode, 127, "absent mactop must exit 127");

    // (d): spawnLocalMactopStream escalates TERM->KILL on detached process group (-pgid -> ESRCH) and restores exit listener baseline
    fs.rmSync(pidFile, { force: true });
    const baselineExitListeners = process.listenerCount("exit");
    const prevPath = process.env.PATH;
    process.env.PATH = `${tmpDir}:/usr/bin:/bin`;
    const localSamples: number[] = [];
    const localParser = new MactopStreamParser();
    let resolveReady!: () => void;
    let rejectReady!: (err: Error) => void;
    const readyPromise = new Promise<void>((resolve, reject) => {
      resolveReady = resolve;
      rejectReady = reject;
    });
    const localTimeout = setTimeout(
      () => rejectReady(new Error("Local stub stream timed out")),
      4_000,
    );
    const localHandle = spawnLocalMactopStream({
      onStdout: (chunk) => {
        for (const s of localParser.push(chunk)) {
          if (typeof s.cpu_usage === "number") localSamples.push(s.cpu_usage);
        }
        if (localSamples.length >= 3) {
          clearTimeout(localTimeout);
          resolveReady();
        }
      },
      onExit: () => {
        if (localSamples.length < 3) {
          clearTimeout(localTimeout);
          rejectReady(new Error("Local stub stream exited before emitting 3 samples"));
        }
      },
    });
    try {
      assert.equal(
        process.listenerCount("exit"),
        baselineExitListeners + 1,
        "active stream registers single shared exit hook",
      );
      await readyPromise;
      await new Promise((r) => setTimeout(r, 80));
      assert.ok(localSamples.length >= 3);
      localStubPgid = Number(fs.readFileSync(pidFile, "utf8").trim());
      assert.ok(Number.isInteger(localStubPgid) && localStubPgid > 0);

      const stopStart = Date.now();
      localHandle.stop();

      // Wait for BOTH detached process group disappearance (-pgid -> ESRCH) AND exit listener unregistration (<4s)
      const deadline = Date.now() + 4_000;
      let pgidGone = false;
      while (Date.now() < deadline) {
        if (!pgidGone) {
          try {
            process.kill(-localStubPgid, 0);
          } catch (err) {
            if ((err as NodeJS.ErrnoException).code === "ESRCH") {
              pgidGone = true;
            }
          }
        }
        if (pgidGone && process.listenerCount("exit") === baselineExitListeners) {
          break;
        }
        await new Promise((r) => setTimeout(r, 25));
      }
      const stopElapsedMs = Date.now() - stopStart;
      assert.equal(
        pgidGone,
        true,
        `stop() must escalate TERM->KILL and terminate detached process group (-${localStubPgid} -> ESRCH)`,
      );
      assert.ok(
        stopElapsedMs < 4_000,
        `local detached process group kill must complete well before 30s sleep (took ${stopElapsedMs}ms)`,
      );
      assert.equal(
        process.listenerCount("exit"),
        baselineExitListeners,
        "process exit listener count must return to baseline after stream stop",
      );
      localStubPgid = null;
    } finally {
      clearTimeout(localTimeout);
      localHandle.stop();
      process.env.PATH = prevPath;
    }
  } finally {
    if (remoteStubPid !== null) {
      try {
        process.kill(remoteStubPid, "SIGKILL");
      } catch {
        // Already exited
      }
    }
    if (localStubPgid !== null) {
      try {
        process.kill(-localStubPgid, "SIGKILL");
      } catch {
        // Already exited
      }
    }
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
