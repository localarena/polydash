import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  MAX_PLAUSIBLE_DECODE_TPS,
  MAX_PLAUSIBLE_PREFILL_TPS,
  type EngineSnapshot,
  type FleetHistoryPoint,
  type HistoryPoint,
  type NodeSnapshot,
} from '../shared/types.ts';
import { ConfigStore } from '../server/config.ts';
import { EngineProbe } from '../server/collectors/engineProbe.ts';
import { MacCollector, type MacExecFn } from '../server/collectors/macCollector.ts';
import { createDemoCluster } from '../server/demoFixture.ts';
import { ClusterManager } from '../server/store/clusterManager.ts';
import { HistoryStore } from '../server/store/historyStore.ts';

function makeNodePoint(
  ts: number,
  overrides: Partial<HistoryPoint> = {},
): HistoryPoint {
  return {
    ts,
    gpuUtilPct: 62.5,
    gpuTempC: 58.0,
    gpuPowerW: 95.0,
    cpuUtilPct: 24.0,
    cpuPowerW: 18.5,
    anePowerW: null,
    aneUtilPct: null,
    memUsedPct: 71.2,
    memAvailGiB: 35.4,
    decodeTps: 120.0,
    prefillTps: 1_200.0,
    roceRxMBps: 450.0,
    roceTxMBps: 420.0,
    kvCachePct: 31.0,
    ...overrides,
  };
}

function makeFleetPoint(
  ts: number,
  overrides: Partial<FleetHistoryPoint> = {},
): FleetHistoryPoint {
  return {
    ts,
    decodeTps: 240.0,
    prefillTps: 2_400.0,
    powerW: 320.0,
    memUsedPct: 64.0,
    activeRequests: 3,
    ...overrides,
  };
}

test('HistoryStore.load sanitizes legacy per-node short/long spikes, recomputes contaminated fleet points, marks dirty, and persists clean history', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-hist-sanitize-'));
  const filePath = path.join(tmpDir, 'history.json');
  try {
    const now = Date.now();
    const tSpike = now - 60_000; // 1m ago: single-node 66k prefill spike on dgx4
    const tClean = now - 30_000; // 30s ago: clean 947.7 tok/s fleet decode peak
    const tMulti = now - 15_000; // 15s ago: legit multi-node 3,000 tok/s decode (1,500 + 1,500)
    const tOrphan = now - 5_000; // 5s ago: uncorroborated fleet spike with no nearby short points
    const tLongSpike = Math.floor((now - 120_000) / 60_000) * 60_000;

    const dirtyPayload = {
      savedAt: now,
      nodes: {
        dgx1: {
          short: [
            makeNodePoint(tSpike, { decodeTps: 140.0, prefillTps: 1_200.0, gpuUtilPct: 75 }),
            makeNodePoint(tClean, { decodeTps: 500.2, prefillTps: 3_100.0 }),
            makeNodePoint(tMulti, { decodeTps: 1_500.0, prefillTps: 4_000.0 }),
          ],
          long: [
            makeNodePoint(tLongSpike, { decodeTps: 140.0, prefillTps: 1_200.0 }),
          ],
        },
        dgx2: {
          short: [
            makeNodePoint(tSpike + 500, { decodeTps: 110.5, prefillTps: 800.0 }),
            makeNodePoint(tClean + 200, { decodeTps: 447.5, prefillTps: 2_100.0 }),
            makeNodePoint(tMulti + 300, { decodeTps: 1_500.0, prefillTps: 4_500.0 }),
          ],
          long: [],
        },
        dgx3: {
          short: [
            makeNodePoint(tSpike - 300, { decodeTps: -12, prefillTps: 0 }),
          ],
          long: [],
        },
        dgx4: {
          short: [
            // Single-node TensorFold / cached prefill burst: 66,000 prefill & 4,355.5 decode
            makeNodePoint(tSpike + 100, {
              decodeTps: 4_355.5,
              prefillTps: 66_000.0,
              gpuUtilPct: 88.4,
              gpuTempC: 69.2,
            }),
          ],
          long: [
            makeNodePoint(tLongSpike, {
              decodeTps: 5_100.0,
              prefillTps: 70_113.8,
              gpuUtilPct: 91.0,
            }),
          ],
        },
      },
      fleet: [
        // Contaminated by dgx4's 4,355.5 decode & 66,000 prefill burst (note: 68,000 <= 4 * 25,000!)
        makeFleetPoint(tSpike, { decodeTps: 4_606.0, prefillTps: 68_000.0 }),
        // Clean fleet peak (947.7 tok/s decode <= 2,500) -> must stay untouched
        makeFleetPoint(tClean, { decodeTps: 947.7, prefillTps: 5_200.0 }),
        // Legitimate corroborated multi-node decode (1,500 + 1,500 = 3,000 > 2,500) -> must stay untouched
        makeFleetPoint(tMulti, { decodeTps: 3_000.0, prefillTps: 8_500.0 }),
        // Uncorroborated fleet spike (> MAX_PLAUSIBLE_* with no nearby short points) -> zeroed
        makeFleetPoint(tOrphan + 30_000, { decodeTps: 4_900.0, prefillTps: 45_000.0 }),
      ],
    };

    fs.writeFileSync(filePath, JSON.stringify(dirtyPayload));

    const store = new HistoryStore({ filePath });
    assert.equal(store.isDirty(), true, 'sanitizing legacy spikes on load must mark HistoryStore dirty');

    // 1. Per-node short & long spikes nulled while preserving all other metrics
    const dgx4Short = store.getNodeHistory('dgx4', '2h');
    assert.equal(dgx4Short.length, 1);
    assert.equal(dgx4Short[0].decodeTps, null, 'dgx4 4,355.5 decode spike must be sanitized to null');
    assert.equal(dgx4Short[0].prefillTps, null, 'dgx4 66,000 prefill spike must be sanitized to null');
    assert.equal(dgx4Short[0].gpuUtilPct, 88.4, 'non-TPS metrics must be preserved');
    assert.equal(dgx4Short[0].gpuTempC, 69.2, 'temperature must be preserved');
    assert.equal(dgx4Short[0].ts, tSpike + 100, 'timestamp must be preserved');

    const dgx4Long = store.getNodeHistory('dgx4', '24h');
    assert.equal(dgx4Long.length, 1);
    assert.equal(dgx4Long[0].decodeTps, null, 'long series decode spike must be sanitized to null');
    assert.equal(dgx4Long[0].prefillTps, null, 'long series prefill spike must be sanitized to null');
    assert.equal(dgx4Long[0].gpuUtilPct, 91.0);

    const dgx3Short = store.getNodeHistory('dgx3', '2h');
    assert.equal(dgx3Short[0].decodeTps, null, 'negative decodeTps must be sanitized to null');
    assert.equal(dgx3Short[0].prefillTps, 0, 'zero prefillTps is valid and preserved');

    // 2. Fleet points sanitized / recomputed accurately
    const fleet = store.getFleetHistory();
    assert.equal(fleet.length, 4);
    assert.equal(
      fleet[0].decodeTps,
      250.5,
      'contaminated fleet decode must recompute from healthy dgx1 (140) + dgx2 (110.5)',
    );
    assert.equal(
      fleet[0].prefillTps,
      2_000.0,
      'contaminated fleet 68,000 prefill must recompute from healthy dgx1 (1,200) + dgx2 (800)',
    );
    assert.equal(fleet[1].decodeTps, 947.7, 'clean 947.7 fleet decode peak must be preserved');
    assert.equal(fleet[1].prefillTps, 5_200.0);
    assert.equal(
      fleet[2].decodeTps,
      3_000.0,
      'corroborated multi-node 3,000 tok/s decode must be preserved',
    );
    assert.equal(fleet[3].decodeTps, 0, 'uncorroborated >2,500 fleet decode spike must be zeroed');
    assert.equal(fleet[3].prefillTps, 0, 'uncorroborated >25,000 fleet prefill spike must be zeroed');

    // 3. Persist clean history and verify reload is clean (not dirty)
    assert.equal(await store.dispose(2000), true);
    const reloaded = new HistoryStore({ filePath });
    assert.equal(reloaded.isDirty(), false, 'reloading clean history.json must not mark dirty');
    assert.equal(reloaded.getFleetHistory()[0].prefillTps, 2_000.0);
    assert.equal(reloaded.getFleetHistory()[1].decodeTps, 947.7);
    assert.equal(reloaded.getNodeHistory('dgx4', '2h')[0].prefillTps, null);
    await reloaded.dispose(1000);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('HistoryStore.pushNodePoint and pushFleetPoint sanitize incoming implausible TPS values', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-hist-push-'));
  const filePath = path.join(tmpDir, 'history.json');
  const store = new HistoryStore({ filePath });
  try {
    // Align to a minute boundary so t0 and t0 + 2_500 deterministically share one 1m 24h bucket
    const t0 = Math.floor((Date.now() - 120_000) / 60_000) * 60_000;
    const t1 = t0 + 65_000;

    // Push implausible spikes -> must be nulled in both short and long series
    store.pushNodePoint(
      'dgx4',
      makeNodePoint(t0, {
        decodeTps: MAX_PLAUSIBLE_DECODE_TPS + 100,
        prefillTps: 66_000,
        gpuUtilPct: 79.0,
      }),
    );
    store.pushNodePoint(
      'dgx4',
      makeNodePoint(t0 + 2_500, {
        decodeTps: Number.NaN,
        prefillTps: -15,
      }),
    );
    // Push valid point at next minute bucket -> preserved intact
    store.pushNodePoint(
      'dgx4',
      makeNodePoint(t1, {
        decodeTps: MAX_PLAUSIBLE_DECODE_TPS,
        prefillTps: MAX_PLAUSIBLE_PREFILL_TPS,
      }),
    );

    const shortPts = store.getNodeHistory('dgx4', '2h');
    assert.equal(shortPts.length, 3);
    assert.equal(shortPts[0].decodeTps, null);
    assert.equal(shortPts[0].prefillTps, null);
    assert.equal(shortPts[0].gpuUtilPct, 79.0);
    assert.equal(shortPts[1].decodeTps, null);
    assert.equal(shortPts[1].prefillTps, null);
    assert.equal(shortPts[2].decodeTps, MAX_PLAUSIBLE_DECODE_TPS);
    assert.equal(shortPts[2].prefillTps, MAX_PLAUSIBLE_PREFILL_TPS);

    const longPts = store.getNodeHistory('dgx4', '24h');
    assert.equal(longPts.length, 2);
    assert.equal(longPts[0].decodeTps, null);
    assert.equal(longPts[0].prefillTps, null);
    assert.equal(longPts[1].decodeTps, MAX_PLAUSIBLE_DECODE_TPS);
    assert.equal(longPts[1].prefillTps, MAX_PLAUSIBLE_PREFILL_TPS);

    // Push fleet points: implausible > nodeCount * MAX_PLAUSIBLE_* or negative -> zeroed; valid multi-node accepted
    store.pushFleetPoint(makeFleetPoint(t0, { decodeTps: 3_000, prefillTps: 30_000 }), 1);
    store.pushFleetPoint(makeFleetPoint(t0 + 2_500, { decodeTps: 3_000, prefillTps: 30_000 }), 2);
    store.pushFleetPoint(makeFleetPoint(t1, { decodeTps: -5, prefillTps: Number.POSITIVE_INFINITY }), 2);

    const fleet = store.getFleetHistory();
    assert.equal(fleet.length, 3);
    assert.equal(fleet[0].decodeTps, 0, '3,000 decode on 1 node must be sanitized to 0');
    assert.equal(fleet[0].prefillTps, 0, '30,000 prefill on 1 node must be sanitized to 0');
    assert.equal(fleet[1].decodeTps, 3_000, '3,000 decode across 2 nodes is valid');
    assert.equal(fleet[1].prefillTps, 30_000, '30,000 prefill across 2 nodes is valid');
    assert.equal(fleet[2].decodeTps, 0);
    assert.equal(fleet[2].prefillTps, 0);
  } finally {
    await store.dispose(1000);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('ClusterManager seeds all-time fleet peaks from sanitized history on startup and guards live aggregation against per-engine spikes', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-cm-peaks-'));
  const nodesFile = path.join(tmpDir, 'nodes.json');
  const historyFile = path.join(tmpDir, 'history.json');
  const tokensFile = path.join(tmpDir, 'tokens.json');
  const activityFile = path.join(tmpDir, 'activity.json');
  try {
    const now = Date.now();
    const tClean = now - 30_000;
    const tSpike = now - 60_000;

    // Pre-populate history.json with a clean 947.7 tok/s fleet peak AND a contaminated 66k spike
    fs.writeFileSync(
      historyFile,
      JSON.stringify({
        savedAt: now,
        nodes: {
          dgx1: {
            short: [
              makeNodePoint(tSpike, { decodeTps: 120.0, prefillTps: 1_500.0 }),
              makeNodePoint(tClean, { decodeTps: 500.0, prefillTps: 4_200.0 }),
            ],
            long: [],
          },
          dgx4: {
            short: [
              makeNodePoint(tSpike, { decodeTps: 4_355.5, prefillTps: 66_000.0 }),
              makeNodePoint(tClean, { decodeTps: 447.7, prefillTps: 3_300.0 }),
            ],
            long: [],
          },
        },
        fleet: [
          makeFleetPoint(tSpike, { decodeTps: 4_475.5, prefillTps: 67_500.0 }),
          makeFleetPoint(tClean, { decodeTps: 947.7, prefillTps: 7_500.0 }),
        ],
      }),
    );

    const configStore = new ConfigStore({ filePath: nodesFile });
    configStore.addNode({
      id: 'dgx1',
      name: 'DGX 1',
      platform: 'dgx-spark',
      host: '192.0.2.11',
      connection: 'ssh',
      enabled: true,
      order: 0,
    });
    configStore.addNode({
      id: 'dgx4',
      name: 'DGX 4',
      platform: 'dgx-spark',
      host: '192.0.2.14',
      connection: 'ssh',
      enabled: true,
      order: 1,
    });

    const manager = new ClusterManager(configStore, {
      historyFilePath: historyFile,
      tokensFilePath: tokensFile,
      activityFilePath: activityFile,
    });

    try {
      // 1. Startup immediately seeds clean 947.7 / 7,500 fleet peaks from sanitized history (ignoring 67.5k spike!)
      const startupSummary = manager.getTokenSummary();
      assert.equal(startupSummary.peakFleetDecodeTps, 947.7);
      assert.equal(startupSummary.peakFleetPrefillTps, 7_500.0);
      assert.equal(startupSummary.peakFleetDecodeAt, tClean);

      // 2. Live assembleSnapshot guards per-engine spikes and updates fleet peak when a clean higher peak occurs
      const makeOnlineNode = (
        id: string,
        name: string,
        decodeTps: number,
        prefillTps: number,
      ): NodeSnapshot => {
        const eng: EngineSnapshot = {
          id: `${id}:vllm:8000`,
          nodeId: id,
          port: 8000,
          endpoint: `http://192.0.2.11:8000`,
          bindAddress: '0.0.0.0',
          via: 'direct',
          backend: 'vllm',
          version: null,
          role: 'standalone',
          peerNodeId: null,
          clusterGroup: null,
          tpSize: null,
          status: 'online',
          model: 'Qwen3-32B',
          models: ['Qwen3-32B'],
          contextLength: 32768,
          modalities: ['text'],
          vision: false,
          drafter: null,
          parallelSlots: 8,
          slots: { total: 8, running: 2, waiting: 0, prefilling: 0, decoding: 2, idle: 6 },
          decodeTps,
          prefillTps,
          cachedPrefillTps: null,
          kvCachePct: 25,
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
          promptTokensTotal: 1_000,
          cachedTokensTotal: 0,
          outputTokensTotal: 500,
          activeRequests: 2,
          deviceMemBytes: null,
          deviceMemPeakBytes: null,
          uptimeSec: 1_000,
        };
        return {
          id,
          name,
          platform: 'dgx-spark',
          host: '192.0.2.11',
          status: 'online',
          role: 'standalone',
          peerNodeId: null,
          clusterGroup: null,
          tpSize: null,
          lastSeenTs: now,
          observedAt: now,
          sampleSeq: 1,
          stale: false,
          initializing: false,
          pollLatencyMs: 25,
          error: null,
          uptimeSec: 10_000,
          staticInfo: {
            hostname: id,
            os: 'Ubuntu',
            kernel: '6.11',
            arch: 'aarch64',
            chipLabel: 'NVIDIA GB10',
            cpuModel: 'Grace',
            cpuCores: 20,
            gpuModel: 'GB10',
            driverVersion: '570',
            cudaVersion: '12.8',
            lanIp: '192.0.2.11',
            tailscaleIp: null,
            ringIp: null,
            totalMemoryBytes: 128 * 1024 ** 3,
          },
          gpu: null,
          memory: null,
          cpu: null,
          thermals: null,
          storage: [],
          diskIo: [],
          network: [],
          rdma: [],
          engines: [eng],
          containers: [],
          listeningPorts: [],
          alerts: [],
          unavailable: [],
          recentHistory: [],
        };
      };

      const assemble = (
        manager as unknown as {
          assembleSnapshot: (nodes: NodeSnapshot[], isBroadcast?: boolean) => {
            summary: { totalDecodeTps: number; totalPrefillTps: number };
            tokenSummary?: { peakFleetDecodeTps?: number | null; peakFleetPrefillTps?: number | null };
          };
        }
      ).assembleSnapshot.bind(manager);

      // dgx4 has a bogus 9,999 decode & 66,000 prefill spike; dgx1 has valid 1,100 decode & 12,000 prefill
      const snap = assemble(
        [
          makeOnlineNode('dgx1', 'DGX 1', 1_100.0, 12_000.0),
          makeOnlineNode('dgx4', 'DGX 4', 9_999.0, 66_000.0),
        ],
        true,
      );
      assert.equal(snap.summary.totalDecodeTps, 1_100.0, 'bogus 9,999 engine decode must be excluded');
      assert.equal(snap.summary.totalPrefillTps, 12_000.0, 'bogus 66,000 engine prefill must be excluded');
      assert.equal(snap.tokenSummary?.peakFleetDecodeTps, 1_100.0, 'clean live fleet peak updates tokenSummary');
      assert.equal(snap.tokenSummary?.peakFleetPrefillTps, 12_000.0);
    } finally {
      await manager.dispose(2000);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('DemoClusterManager populates consistent fleet peaks in tokenSummary and dailyHistory', async () => {
  const { clusterManager } = createDemoCluster();
  try {
    const snap = clusterManager.getLastSnapshot();
    const ts = snap.tokenSummary;
    assert.ok(ts, 'demo tokenSummary must exist');
    assert.ok(
      typeof ts.peakFleetDecodeTps === 'number' && ts.peakFleetDecodeTps > 0,
      'demo peakFleetDecodeTps must be populated',
    );
    assert.ok(
      typeof ts.peakFleetPrefillTps === 'number' && ts.peakFleetPrefillTps > 0,
      'demo peakFleetPrefillTps must be populated',
    );
    const maxRecentDecode = Math.max(
      snap.summary.totalDecodeTps,
      ...snap.summary.recentHistory.map((h) => h.decodeTps),
    );
    const maxModelDecode = Math.max(...snap.tokenTotals.map((r) => r.peakDecodeTps));
    assert.ok(
      ts.peakFleetDecodeTps >= maxRecentDecode,
      `demo peakFleetDecodeTps (${ts.peakFleetDecodeTps}) must be >= recent fleet decode (${maxRecentDecode})`,
    );
    assert.ok(
      ts.peakFleetDecodeTps >= maxModelDecode,
      `demo peakFleetDecodeTps (${ts.peakFleetDecodeTps}) must be >= single-model peak (${maxModelDecode})`,
    );
    assert.ok(Array.isArray(ts.dailyHistory) && ts.dailyHistory.length > 0);
    for (const day of ts.dailyHistory) {
      assert.ok(
        typeof day.peakFleetDecodeTps === 'number' && day.peakFleetDecodeTps > 0,
        `demo daily bucket ${day.date} must have peakFleetDecodeTps`,
      );
      assert.ok(
        typeof day.peakFleetPrefillTps === 'number' && day.peakFleetPrefillTps > 0,
        `demo daily bucket ${day.date} must have peakFleetPrefillTps`,
      );
    }

    // Verify Apple Silicon demo history populates systemPowerW distinct from gpuPowerW
    for (const appleId of ['studio-1', 'mini-ane']) {
      for (const range of ['2h', '24h'] as const) {
        const pts = clusterManager.getNodeHistory(appleId, range);
        assert.ok(pts.length > 0, `${appleId} ${range} history must be non-empty`);
        const latest = pts[pts.length - 1];
        assert.equal(
          typeof latest.systemPowerW,
          'number',
          `${appleId} ${range} history must populate numeric systemPowerW`,
        );
        assert.equal(
          typeof latest.gpuPowerW,
          'number',
          `${appleId} ${range} history must retain GPU-only gpuPowerW`,
        );
        assert.ok(
          latest.systemPowerW! > latest.gpuPowerW!,
          `${appleId} ${range} systemPowerW (${latest.systemPowerW}) must exceed GPU-only gpuPowerW (${latest.gpuPowerW})`,
        );
      }
    }

    // Step demo cluster and verify newly appended history points preserve systemPowerW
    const steppedSnap = await clusterManager.pollAll();
    const studioNode = steppedSnap.nodes.find((n) => n.id === 'studio-1');
    assert.ok(studioNode, 'studio-1 must exist in demo snapshot');
    const studio2h = clusterManager.getNodeHistory('studio-1', '2h');
    const studioLatest = studio2h[studio2h.length - 1];
    assert.equal(studioLatest.systemPowerW, studioNode.gpu?.systemPowerW);
    assert.equal(studioLatest.gpuPowerW, studioNode.gpu?.powerW);
    assert.ok((studioLatest.systemPowerW ?? 0) > (studioLatest.gpuPowerW ?? 0));

    const sparkNode = steppedSnap.nodes.find((n) => n.id === 'spark-1');
    assert.ok(sparkNode, 'spark-1 must exist in demo snapshot');
    const spark2h = clusterManager.getNodeHistory('spark-1', '2h');
    const sparkLatest = spark2h[spark2h.length - 1];
    assert.equal(sparkLatest.systemPowerW, null);
    assert.equal(sparkLatest.gpuPowerW, sparkNode.gpu?.powerW);
  } finally {
    await clusterManager.dispose(1000);
  }
});

test('ClusterManager records Apple Silicon HistoryPoint.systemPowerW distinct from gpuPowerW and persists across HistoryStore reload', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-apple-power-hist-'));
  const nodesFile = path.join(tmpDir, 'nodes.json');
  const historyFile = path.join(tmpDir, 'history.json');
  const tokensFile = path.join(tmpDir, 'tokens.json');
  const activityFile = path.join(tmpDir, 'activity.json');
  try {
    const configStore = new ConfigStore({ filePath: nodesFile });
    configStore.addNode({
      id: 'studio-1',
      name: 'Studio 1',
      platform: 'apple-silicon',
      host: '192.0.2.31',
      connection: 'ssh',
      enabled: true,
      order: 0,
    });
    configStore.addNode({
      id: 'studio-pkg-only',
      name: 'Studio Pkg Fallback',
      platform: 'apple-silicon',
      host: '192.0.2.32',
      connection: 'ssh',
      enabled: true,
      order: 1,
    });
    configStore.addNode({
      id: 'dgx-1',
      name: 'DGX 1',
      platform: 'dgx-spark',
      host: '192.0.2.11',
      connection: 'ssh',
      enabled: true,
      order: 2,
    });

    const manager = new ClusterManager(configStore, {
      historyFilePath: historyFile,
      tokensFilePath: tokensFile,
      activityFilePath: activityFile,
    });

    const now = Date.now();
    const makeBaseNode = (
      id: string,
      name: string,
      platform: NodeSnapshot['platform'],
      gpu: NodeSnapshot['gpu'],
      cpu: NodeSnapshot['cpu'],
    ): NodeSnapshot => ({
      id,
      name,
      platform,
      host: '192.0.2.31',
      status: 'online',
      role: 'standalone',
      peerNodeId: null,
      clusterGroup: null,
      tpSize: null,
      lastSeenTs: now,
      observedAt: now,
      sampleSeq: 1,
      stale: false,
      initializing: false,
      pollLatencyMs: 20,
      error: null,
      uptimeSec: 50_000,
      staticInfo: {
        hostname: id,
        os: platform === 'apple-silicon' ? 'macOS 15.4' : 'Ubuntu 24.04',
        kernel: platform === 'apple-silicon' ? '24.4.0' : '6.11',
        arch: platform === 'apple-silicon' ? 'arm64' : 'aarch64',
        chipLabel: platform === 'apple-silicon' ? 'Apple M3 Ultra' : 'NVIDIA GB10',
        cpuModel: null,
        cpuCores: 32,
        gpuModel: null,
        driverVersion: null,
        cudaVersion: null,
        lanIp: '192.0.2.31',
        tailscaleIp: null,
        ringIp: null,
        totalMemoryBytes: 512 * 1024 ** 3,
      },
      gpu,
      memory: null,
      cpu,
      ane: platform === 'apple-silicon' ? { utilPct: 0, powerW: 0, source: 'mactop' } : null,
      thermals: null,
      storage: [],
      diskIo: [],
      network: [],
      rdma: [],
      engines: [],
      containers: [],
      listeningPorts: [],
      alerts: [],
      unavailable: [],
      recentHistory: [],
    });

    try {
      const assemble = (
        manager as unknown as {
          assembleSnapshot: (nodes: NodeSnapshot[], isBroadcast?: boolean) => {
            summary: { totalPowerW: number | null };
          };
        }
      ).assembleSnapshot.bind(manager);

      const snap = assemble(
        [
          makeBaseNode(
            'studio-1',
            'Studio 1',
            'apple-silicon',
            {
              name: 'Apple M3 Ultra GPU',
              utilPct: 72,
              memUtilPct: null,
              tempC: 61,
              powerW: 49.97,
              powerAvgW: 49.97,
              powerLimitW: null,
              smClockMhz: 1398,
              maxSmClockMhz: null,
              graphicsClockMhz: 1398,
              pstate: null,
              throttleReasons: [],
              throttling: false,
              pcie: null,
              vramTotalBytes: null,
              vramUsedBytes: null,
              vramFreeBytes: null,
              dramPowerW: 35.04,
              anePowerW: 0,
              systemPowerW: 168.06,
              processes: [],
            },
            {
              utilPct: 22,
              cores: 32,
              model: 'Apple M3 Ultra',
              loadAvg: [2.1, 2.0, 1.9],
              tempC: 58,
              powerW: 13.56,
              cpuPowerW: 13.56,
              anePowerW: 0,
              dramPowerW: 35.04,
              packagePowerW: 168.06,
            },
          ),
          makeBaseNode(
            'studio-pkg-only',
            'Studio Pkg Fallback',
            'apple-silicon',
            {
              name: 'Apple M3 Ultra GPU',
              utilPct: 40,
              memUtilPct: null,
              tempC: 54,
              powerW: 25.0,
              powerAvgW: 25.0,
              powerLimitW: null,
              smClockMhz: 1200,
              maxSmClockMhz: null,
              graphicsClockMhz: 1200,
              pstate: null,
              throttleReasons: [],
              throttling: false,
              pcie: null,
              vramTotalBytes: null,
              vramUsedBytes: null,
              vramFreeBytes: null,
              systemPowerW: null,
              processes: [],
            },
            {
              utilPct: 18,
              cores: 32,
              model: 'Apple M3 Ultra',
              loadAvg: [1.5, 1.4, 1.3],
              tempC: 52,
              powerW: 10.0,
              cpuPowerW: 10.0,
              packagePowerW: 112.5,
            },
          ),
          makeBaseNode(
            'dgx-1',
            'DGX 1',
            'dgx-spark',
            {
              name: 'NVIDIA GB10',
              utilPct: 80,
              memUtilPct: 70,
              tempC: 65,
              powerW: 98.4,
              powerAvgW: 96.0,
              powerLimitW: 140,
              smClockMhz: 2415,
              maxSmClockMhz: 2520,
              graphicsClockMhz: 2415,
              pstate: 'P0',
              throttleReasons: [],
              throttling: false,
              pcie: null,
              vramTotalBytes: null,
              vramUsedBytes: null,
              vramFreeBytes: null,
              processes: [],
            },
            {
              utilPct: 24,
              cores: 20,
              model: 'Grace',
              loadAvg: [3.0, 2.8, 2.5],
              tempC: 55,
              powerW: 22.0,
              cpuPowerW: 22.0,
              packagePowerW: 120.4,
            },
          ),
        ],
        true,
      );

      // Fleet power sums Apple total system power + NVIDIA GPU power
      assert.equal(snap.summary.totalPowerW, 379.0); // 168.06 + 112.5 + 98.4 = 378.96 -> 379.0

      const macShort = manager.getNodeHistory('studio-1', '2h');
      const macLong = manager.getNodeHistory('studio-1', '24h');
      assert.equal(macShort.length, 1);
      assert.equal(macLong.length, 1);
      assert.equal(macShort[0].systemPowerW, 168.06, 'Apple Silicon HistoryPoint.systemPowerW must store total power');
      assert.equal(macShort[0].gpuPowerW, 49.97, 'Apple Silicon HistoryPoint.gpuPowerW must remain GPU-only rail');
      assert.equal(macShort[0].cpuPowerW, 13.56);
      assert.equal(macLong[0].systemPowerW, 168.06);
      assert.equal(macLong[0].gpuPowerW, 49.97);

      const pkgFallback = manager.getNodeHistory('studio-pkg-only', '2h');
      assert.equal(pkgFallback.length, 1);
      assert.equal(pkgFallback[0].systemPowerW, 112.5, 'Apple Silicon falls back to cpu.packagePowerW when gpu.systemPowerW is null');
      assert.equal(pkgFallback[0].gpuPowerW, 25.0);

      const dgxShort = manager.getNodeHistory('dgx-1', '2h');
      assert.equal(dgxShort.length, 1);
      assert.equal(dgxShort[0].systemPowerW, null, 'non-Apple nodes leave systemPowerW null when gpu.systemPowerW is absent');
      assert.equal(dgxShort[0].gpuPowerW, 98.4);
    } finally {
      await manager.dispose(2000);
    }

    // Verify systemPowerW survives persistence & reload from history.json
    const reloaded = new HistoryStore({ filePath: historyFile });
    try {
      const mac2h = reloaded.getNodeHistory('studio-1', '2h');
      const mac24h = reloaded.getNodeHistory('studio-1', '24h');
      assert.equal(mac2h[0]?.systemPowerW, 168.06);
      assert.equal(mac2h[0]?.gpuPowerW, 49.97);
      assert.equal(mac24h[0]?.systemPowerW, 168.06);
      assert.equal(mac24h[0]?.gpuPowerW, 49.97);
    } finally {
      await reloaded.dispose(1000);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('MacCollector prefers mactop soc_metrics.total_power for systemPowerW & packagePowerW while keeping gpu.powerW GPU-only', async () => {
  const mactopPayload = JSON.stringify({
    soc_metrics: {
      total_power: 168.06,
      chip_power: 112.8,
      system_power: 68.2,
      gpu_power: 49.97,
      dram_power: 35.04,
      cpu_power: 13.56,
      ane_power: 0,
      gpu_freq_mhz: 1398,
      gpu_active: 74.2,
      gpu_temp: 61.5,
      cpu_temp: 59.0,
      soc_temp: 60.2,
    },
    cpu_usage: 21.4,
    gpu_usage: 74.2,
    memory: {
      total: 512 * 1024 ** 3,
      used: 240 * 1024 ** 3,
      available: 272 * 1024 ** 3,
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

  const execFn: MacExecFn = async (_script, _timeoutMs, kind) => {
    if (kind === 'mactop') {
      return { ok: true, stdout: mactopPayload, stderr: '', exitCode: 0, durationMs: 12 };
    }
    if (kind === 'slow') {
      return {
        ok: true,
        stdout: [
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
          '===NATIV_PIDS===',
          '===DF===',
          '===DOCKER_STATUS===',
          'missing',
          '===DOCKER===',
        ].join('\n'),
        stderr: '',
        exitCode: 0,
        durationMs: 10,
      };
    }
    return {
      ok: true,
      stdout: [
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
        '{ 2.10 1.95 1.80 }',
        '===BOOTTIME===',
        '{ sec = 1700000000, usec = 0 }',
        '===PS===',
        '===PCPU===',
        '===TOPCPU===',
      ].join('\n'),
      stderr: '',
      exitCode: 0,
      durationMs: 8,
    };
  };

  const streamFactory: import('../server/collectors/ssh.ts').MactopStreamFactory = (
    _node,
    callbacks,
  ) => {
    callbacks.onStdout(Buffer.from(`${mactopPayload}\n`, 'utf8'));
    return { stop: () => {} };
  };

  const collector = new MacCollector(
    {
      id: 'studio-1',
      name: 'Studio 1',
      platform: 'apple-silicon',
      host: '192.0.2.31',
      connection: 'ssh',
      enabled: true,
      order: 0,
    },
    new EngineProbe(),
    execFn,
    streamFactory,
  );
  try {
    const snap = await collector.poll();
    assert.equal(snap.status, 'online');
    assert.equal(snap.gpu?.systemPowerW, 168.06, 'gpu.systemPowerW must equal mactop total_power (not chip_power + system_power)');
    assert.equal(snap.cpu?.packagePowerW, 168.06, 'cpu.packagePowerW must equal mactop total_power');
    assert.equal(snap.gpu?.powerW, 49.97, 'gpu.powerW must remain GPU-only watts');
    assert.equal(snap.gpu?.dramPowerW, 35.04);
    assert.equal(snap.cpu?.cpuPowerW, 13.56);
    assert.equal(snap.ane?.powerW, 0);
  } finally {
    collector.dispose();
  }
});
