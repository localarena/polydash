import test from "node:test";
import assert from "node:assert/strict";
import express from "express";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import {
  ConfigStore,
  ConfigValidationError,
} from "../server/config.ts";
import { createAgentApiRouter } from "../server/routes/agentApi.ts";
import { ClusterManager } from "../server/store/clusterManager.ts";
import { HealthEvaluator } from "../server/store/healthEvaluator.ts";
import { diagnoseNodeCollector } from "../shared/collectorDiagnostics.ts";
import type { NodeSnapshot } from "../shared/types.ts";

const FAKE_LAPTOP_IP = "192.0.2.71";
const FAKE_TABLET_IP = "198.51.100.72";
const FAKE_LUCEBOX_IP = "203.0.113.50";
const FAKE_LUCEBOX_KEY = "test-lucebox-secret-do-not-leak-98765";

function makeOfflineSnapshot(
  id: string,
  overrides: Partial<NodeSnapshot> = {},
): NodeSnapshot {
  return {
    id,
    name: overrides.name ?? id,
    platform: overrides.platform ?? "apple-silicon",
    host: overrides.host ?? FAKE_LAPTOP_IP,
    status: "offline",
    role: "standalone",
    peerNodeId: null,
    clusterGroup: null,
    tpSize: null,
    lastSeenTs: 1_700_000_000_000,
    sampleSeq: 3,
    observedAt: 1_700_000_000_000,
    stale: true,
    initializing: false,
    collectorSource: "unknown",
    pollLatencyMs: null,
    error: `SSH connection to ${overrides.host ?? FAKE_LAPTOP_IP} failed`,
    uptimeSec: null,
    staticInfo: {
      hostname: overrides.host ?? FAKE_LAPTOP_IP,
      os: "macOS",
      kernel: null,
      arch: "arm64",
      chipLabel: "Apple Silicon",
      cpuModel: null,
      cpuCores: null,
      gpuModel: null,
      gpuCoreCount: null,
      tflopsFp16: null,
      driverVersion: null,
      cudaVersion: null,
      lanIp: overrides.host ?? FAKE_LAPTOP_IP,
      tailscaleIp: null,
      ringIp: null,
      totalMemoryBytes: null,
    },
    gpu: null,
    memory: null,
    cpu: null,
    ane: null,
    thermals: null,
    storage: [],
    diskIo: [],
    network: [],
    rdma: [],
    engines: [],
    containers: [],
    dockerStatus: null,
    listeningPorts: [],
    alerts: [],
    unavailable: [],
    recentHistory: [],
    ...overrides,
  };
}

// ---------------------------------------------------------------------------
// 1. ConfigStore validation & secret preservation
// ---------------------------------------------------------------------------

test("ConfigStore: validates sleepTolerant boolean, omits when false, and preserves same-origin LuceBox apiKey with 0600 perms", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-sleep-cfg-"));
  const filePath = path.join(tmpDir, "nodes.json");
  try {
    const store = new ConfigStore({ filePath });

    const added = store.addNode({
      id: "laptop-1",
      name: "Laptop 1",
      platform: "apple-silicon",
      host: FAKE_LAPTOP_IP,
      connection: "ssh",
      sleepTolerant: true,
    });
    assert.equal(added.sleepTolerant, true);

    const defaulted = store.addNode({
      id: "tablet-1",
      name: "Tablet 1",
      platform: "apple-silicon",
      host: FAKE_TABLET_IP,
      connection: "ssh",
    });
    assert.equal(defaulted.sleepTolerant, undefined);

    // Rejects non-boolean sleepTolerant
    for (const badFlag of ["true", 1, null, {}]) {
      assert.throws(
        () =>
          store.addNode({
            id: "bad-sleep",
            name: "Bad Sleep",
            platform: "apple-silicon",
            host: FAKE_LAPTOP_IP,
            sleepTolerant: badFlag,
          }),
        ConfigValidationError,
      );
    }

    // Same-origin sleepTolerant toggle preserves LuceBox apiKey
    store.addNode({
      id: "lucebox-1",
      name: "LuceBox 1",
      platform: "lucebox",
      host: FAKE_LUCEBOX_IP,
      connection: "http",
      apiPort: 8081,
      apiKey: FAKE_LUCEBOX_KEY,
    });
    const stOn = store.updateNode("lucebox-1", { sleepTolerant: true });
    assert.equal(stOn.sleepTolerant, true);
    assert.equal(stOn.apiKey, FAKE_LUCEBOX_KEY);

    const stOff = store.updateNode("lucebox-1", { sleepTolerant: false });
    assert.equal(stOff.sleepTolerant, undefined);
    assert.equal(stOff.apiKey, FAKE_LUCEBOX_KEY);

    // Strict 0600 file permissions preserved
    const mode = fs.statSync(filePath).mode & 0o777;
    assert.equal(mode, 0o600);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 2. Sleep-tolerant HealthEvaluator hysteresis & toggle transitions
// ---------------------------------------------------------------------------

test("HealthEvaluator: sleepTolerant suppresses node-offline, re-evaluates immediately on toggle with unchanged obsKey, and preserves non-offline alerts", () => {
  const evaluator = new HealthEvaluator();

  // Default: offline raises critical Node unreachable alert
  const normalOff = makeOfflineSnapshot("tablet-1", { sleepTolerant: false });
  const a1 = evaluator.evaluate(normalOff);
  assert.equal(a1.length, 1);
  assert.equal(a1[0].id, "tablet-1:node-offline");
  assert.equal(a1[0].severity, "critical");

  // Toggle sleepTolerant -> true while STILL offline with IDENTICAL sampleSeq/lastSeenTs
  const sleepOff = makeOfflineSnapshot("tablet-1", { sleepTolerant: true });
  const a2 = evaluator.evaluate(sleepOff);
  assert.deepEqual(a2, []);

  // Toggle sleepTolerant -> false while STILL offline with IDENTICAL sampleSeq/lastSeenTs
  const a3 = evaluator.evaluate(normalOff);
  assert.equal(a3.length, 1);
  assert.equal(a3[0].id, "tablet-1:node-offline");
  assert.equal(a3[0].severity, "critical");

  // removeNode clears all tracked state cleanly
  evaluator.removeNode("tablet-1");
  const a4 = evaluator.evaluate(sleepOff);
  assert.deepEqual(a4, []);

  // Collector diagnostics honestly stays "offline" with sleep-tolerant summaryReason
  const diag = diagnoseNodeCollector(sleepOff, 1_700_000_060_000, 2500);
  assert.equal(diag.primaryState, "offline");
  assert.match(diag.summaryReason, /sleep-tolerant/i);

  // Non-offline alerts still fire when a sleep-tolerant node IS online
  const hotLaptop: NodeSnapshot = makeOfflineSnapshot("laptop-1", {
    platform: "dgx-spark",
    status: "online",
    stale: false,
    sleepTolerant: true,
    error: null,
    sampleSeq: 10,
    gpu: {
      name: "NVIDIA GB10",
      utilPct: 90,
      memUtilPct: 50,
      tempC: 91,
      powerW: 90,
      powerAvgW: 90,
      powerLimitW: 140,
      smClockMhz: 2000,
      maxSmClockMhz: 2400,
      graphicsClockMhz: 2000,
      pstate: "P0",
      throttleReasons: [],
      throttling: false,
      pcie: null,
      vramTotalBytes: null,
      vramUsedBytes: null,
      vramFreeBytes: null,
      processes: [],
    },
  });
  const hotAlerts = evaluator.evaluate(hotLaptop);
  assert.ok(hotAlerts.some((a) => a.id === "laptop-1:gpu-thermal" && a.severity === "critical"));
});

// ---------------------------------------------------------------------------
// 3. ClusterManager + ActivityStore + Agent API integration
// ---------------------------------------------------------------------------

test("ClusterManager & Agent API: sleep-tolerant node avoids critical activity spam and updates alerts immediately on toggle", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-sleep-cm-"));
  const filePath = path.join(tmpDir, "nodes.json");
  const configStore = new ConfigStore({ filePath });
  configStore.addNode({
    id: "laptop-1",
    name: "Laptop 1",
    platform: "apple-silicon",
    host: FAKE_LAPTOP_IP,
    connection: "ssh",
    sleepTolerant: true,
  });

  const cm = new ClusterManager(configStore);
  try {
    const sched = (cm as unknown as {
      schedulers: Map<string, { collector: { getLastSnapshot: () => NodeSnapshot } }>;
    }).schedulers.get("laptop-1")!;
    const now = Date.now();
    let currentSnap: NodeSnapshot = makeOfflineSnapshot("laptop-1", {
      status: "online",
      stale: false,
      initializing: false,
      error: null,
      lastSeenTs: now,
      observedAt: now,
      sampleSeq: 1,
    });
    sched.collector.getLastSnapshot = () => currentSnap;

    const publish = () =>
      (cm as unknown as { publishSnapshot: (b: boolean) => ReturnType<ClusterManager["getLastSnapshot"]> }).publishSnapshot(false);
    const snapOnline = publish();
    assert.equal(snapOnline.nodes[0].status, "online");
    assert.equal(snapOnline.nodes[0].sleepTolerant, true);

    const app = express();
    app.use("/api/agent", createAgentApiRouter(cm, configStore));
    const server = http.createServer(app);
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const addr = server.address() as { port: number };
    const base = `http://127.0.0.1:${addr.port}`;

    try {
      const nodesRes = await fetch(`${base}/api/agent/nodes`);
      assert.equal(nodesRes.status, 200);
      const nodesJson = (await nodesRes.json()) as { count: number; nodes: Array<{ id: string; sleepTolerant?: boolean }> };
      assert.equal(nodesJson.count, 1);
      assert.equal(nodesJson.nodes[0].id, "laptop-1");
      assert.equal(nodesJson.nodes[0].sleepTolerant, true);

      // Transition online -> offline while sleepTolerant=true:
      // - status stays honestly "offline" & stale: true
      // - 0 critical alerts
      // - 0 critical activity events (info event logged instead)
      currentSnap = makeOfflineSnapshot("laptop-1", {
        lastSeenTs: now,
        observedAt: now,
        sampleSeq: 1,
        stale: true,
        sleepTolerant: true,
      });
      const snapOff = publish();
      assert.equal(snapOff.nodes[0].status, "offline");
      assert.equal(snapOff.nodes[0].stale, true);
      assert.equal(snapOff.alerts.length, 0);
      assert.equal(snapOff.summary.nodesOnline, 0);
      const criticalEvents = snapOff.activity.filter(
        (e) => e.nodeId === "laptop-1" && e.severity === "critical",
      );
      assert.equal(criticalEvents.length, 0);
      const sleepEvents = snapOff.activity.filter(
        (e) => e.nodeId === "laptop-1" && e.severity === "info" && /sleep-tolerant/i.test(e.message),
      );
      assert.equal(sleepEvents.length, 1);

      // Toggling sleepTolerant off while offline immediately raises critical alert
      configStore.updateNode("laptop-1", { sleepTolerant: false });
      const snapNotTolerant = publish();
      assert.equal(snapNotTolerant.nodes[0].sleepTolerant, undefined);
      assert.equal(snapNotTolerant.alerts.length, 1);
      assert.equal(snapNotTolerant.alerts[0].severity, "critical");
      assert.equal(snapNotTolerant.alerts[0].id, "laptop-1:node-offline");

      // Toggling sleepTolerant back on immediately clears it
      configStore.updateNode("laptop-1", { sleepTolerant: true });
      const snapCleared = publish();
      assert.equal(snapCleared.alerts.length, 0);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  } finally {
    await cm.dispose();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
