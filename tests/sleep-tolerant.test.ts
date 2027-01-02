import test from "node:test";
import assert from "node:assert/strict";
import express from "express";
import fs from "node:fs";
import http from "node:http";
import type { Socket } from "node:net";
import os from "node:os";
import path from "node:path";
import { PassThrough } from "node:stream";
import {
  ConfigStore,
  ConfigValidationError,
  redactNodeConfig,
} from "../server/config.ts";
import { createAgentApiRouter } from "../server/routes/agentApi.ts";
import { ClusterManager } from "../server/store/clusterManager.ts";
import { HealthEvaluator } from "../server/store/healthEvaluator.ts";
import { diagnoseNodeCollector } from "../shared/collectorDiagnostics.ts";
import type { EngineSnapshot, NodeSnapshot } from "../shared/types.ts";

const FAKE_LAPTOP_IP = "192.0.2.71";
const FAKE_TABLET_IP = "198.51.100.72";
const FAKE_LUCEBOX_IP = "203.0.113.50";
const FAKE_HTTP_ENDPOINT_IP = "203.0.113.51";
const FAKE_LUCEBOX_KEY = "test-lucebox-secret-do-not-leak-98765";
const FAKE_HTTP_ENDPOINT_KEY = "test-http-endpoint-secret-do-not-leak-54321";

async function invokeExpress(
  app: express.Express,
  opts: {
    method?: string;
    url: string;
    headers?: Record<string, string>;
    body?: string;
  },
): Promise<{ status: number; text: string; json: () => unknown }> {
  return await new Promise((resolve, reject) => {
    const method = opts.method ?? "GET";
    const rawBody = opts.body ?? "";
    const buf = Buffer.from(rawBody, "utf8");
    const headers: Record<string, string> = {
      host: "127.0.0.1:5555",
      ...(opts.headers ?? {}),
    };
    if (rawBody.length > 0 && !headers["content-length"]) {
      headers["content-length"] = String(buf.length);
    }

    const reqStream = new PassThrough();
    const req = new http.IncomingMessage(reqStream as unknown as Socket);
    req.method = method;
    req.url = opts.url;
    req.headers = Object.fromEntries(
      Object.entries(headers).map(([k, v]) => [k.toLowerCase(), v]),
    );
    if (rawBody.length > 0) {
      req.push(buf);
    }
    req.push(null);

    const resSink = new PassThrough();
    const rawChunks: Buffer[] = [];
    resSink.on("data", (chunk: Buffer) =>
      rawChunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)),
    );

    const res = new http.ServerResponse(req);
    res.assignSocket(resSink as unknown as Socket);

    res.on("finish", () => {
      const raw = Buffer.concat(rawChunks).toString("utf8");
      const sep = raw.indexOf("\r\n\r\n");
      const text = sep >= 0 ? raw.slice(sep + 4) : raw;
      resolve({
        status: res.statusCode,
        text,
        json: () => JSON.parse(text),
      });
    });

    (
      app as unknown as (
        req: http.IncomingMessage,
        res: http.ServerResponse,
        next: (err?: unknown) => void,
      ) => void
    )(req, res, (err) => {
      if (err) reject(err);
    });
  });
}

function makeReachableEngine(nodeId: string, host: string): EngineSnapshot {
  return {
    id: `${nodeId}-vllm-8000`,
    nodeId,
    port: 8000,
    endpoint: `http://${host}:8000`,
    bindAddress: "0.0.0.0",
    via: "direct",
    backend: "vllm",
    version: null,
    role: "standalone",
    peerNodeId: null,
    clusterGroup: null,
    tpSize: null,
    status: "online",
    model: "Qwen3-32B",
    models: ["Qwen3-32B"],
    servedModel: "Qwen3-32B",
    servedModels: ["Qwen3-32B"],
    activeModels: [],
    currentlyActiveModels: [],
    residentModels: ["Qwen3-32B"],
    contextLength: 32768,
    modalities: ["text"],
    vision: false,
    drafter: null,
    parallelSlots: 4,
    slots: { running: 0, idle: 4, waiting: 0, total: 4, prefilling: 0, decoding: 0 },
    decodeTps: 0,
    prefillTps: 0,
    cachedPrefillTps: null,
    kvCachePct: 5,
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
    queuedRequests: 0,
    vramUsedGiB: null,
    deviceMemBytes: null,
    deviceMemPeakBytes: null,
    uptimeSec: 120,
    httpReachable: true,
    directHttpReachable: true,
  };
}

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

test("ConfigStore: validates sleepTolerant boolean, omits when false, and preserves same-origin LuceBox & http-endpoint apiKey with 0600 perms", () => {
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

    // Same-origin sleepTolerant toggle preserves http-endpoint apiKey
    store.addNode({
      id: "phone-1",
      name: "Phone 1",
      platform: "http-endpoint",
      host: FAKE_HTTP_ENDPOINT_IP,
      connection: "http",
      apiPort: 8080,
      apiKey: FAKE_HTTP_ENDPOINT_KEY,
      sleepTolerant: true,
    });
    const httpOff = store.updateNode("phone-1", { sleepTolerant: false });
    assert.equal(httpOff.sleepTolerant, undefined);
    assert.equal(httpOff.apiKey, FAKE_HTTP_ENDPOINT_KEY);

    const httpOn = store.updateNode("phone-1", { sleepTolerant: true });
    assert.equal(httpOn.sleepTolerant, true);
    assert.equal(httpOn.apiKey, FAKE_HTTP_ENDPOINT_KEY);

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

test("HealthEvaluator: sleepTolerant suppresses node-offline, re-evaluates immediately on offline toggle, and preserves M8 online hysteresis", () => {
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
  const makeOnlineGpuNode = (
    sampleSeq: number,
    tempC: number,
    sleepTolerant: boolean,
  ): NodeSnapshot =>
    makeOfflineSnapshot("laptop-1", {
      platform: "dgx-spark",
      status: "online",
      stale: false,
      sleepTolerant,
      error: null,
      sampleSeq,
      gpu: {
        name: "NVIDIA GB10",
        utilPct: 90,
        memUtilPct: 50,
        tempC,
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

  const hotAlerts = evaluator.evaluate(makeOnlineGpuNode(10, 91, true));
  assert.ok(
    hotAlerts.some(
      (a) => a.id === "laptop-1:gpu-thermal" && a.severity === "critical",
    ),
  );

  // M8 hysteresis invariant: toggling sleepTolerant while ONLINE with unchanged
  // sampleSeq must NOT advance clearStreak (gpu-thermal requires 6 distinct cool samples).
  const firstCool = evaluator.evaluate(makeOnlineGpuNode(11, 60, true));
  assert.ok(
    firstCool.some((a) => a.id === "laptop-1:gpu-thermal"),
    "Thermal alert should remain held after 1 cool sample",
  );
  for (let i = 0; i < 6; i++) {
    const toggled = evaluator.evaluate(makeOnlineGpuNode(11, 60, i % 2 === 1));
    assert.ok(
      toggled.some((a) => a.id === "laptop-1:gpu-thermal"),
      `Toggling sleepTolerant online (#${i + 1}) must not advance hysteresis on unchanged sampleSeq`,
    );
  }
  // 4 more distinct cool samples (total 5 of 6) still hold the alert
  for (let seq = 12; seq <= 15; seq++) {
    const held = evaluator.evaluate(makeOnlineGpuNode(seq, 60, false));
    assert.ok(held.some((a) => a.id === "laptop-1:gpu-thermal"));
  }
  // 6th distinct cool sample finally clears the alert
  const cleared = evaluator.evaluate(makeOnlineGpuNode(16, 60, false));
  assert.equal(
    cleared.some((a) => a.id === "laptop-1:gpu-thermal"),
    false,
  );
});

// ---------------------------------------------------------------------------
// 3. Boot-offline (initializing -> offline) produces zero critical spam
// ---------------------------------------------------------------------------

test("ClusterManager: boot-offline sleep-tolerant node emits zero critical alerts or activity events", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-sleep-boot-"));
  const filePath = path.join(tmpDir, "nodes.json");
  const configStore = new ConfigStore({ filePath });
  configStore.addNode({
    id: "tablet-1",
    name: "Tablet 1",
    platform: "apple-silicon",
    host: FAKE_TABLET_IP,
    connection: "ssh",
    sleepTolerant: true,
  });

  const cm = new ClusterManager(configStore);
  try {
    const sched = (
      cm as unknown as {
        schedulers: Map<
          string,
          { collector: { getLastSnapshot: () => NodeSnapshot } }
        >;
      }
    ).schedulers.get("tablet-1")!;

    let currentSnap = makeOfflineSnapshot("tablet-1", {
      name: "Tablet 1",
      host: FAKE_TABLET_IP,
      status: "offline",
      initializing: true,
      stale: false,
      lastSeenTs: null,
      observedAt: null,
      sampleSeq: undefined,
      error: "Initializing...",
    });
    sched.collector.getLastSnapshot = () => currentSnap;

    const initSnap = cm.getLastSnapshot();
    assert.equal(initSnap.nodes[0].initializing, true);
    assert.equal(initSnap.alerts.length, 0);

    // First poll fails directly into offline (never seen online)
    currentSnap = makeOfflineSnapshot("tablet-1", {
      name: "Tablet 1",
      host: FAKE_TABLET_IP,
      status: "offline",
      initializing: false,
      stale: true,
      lastSeenTs: null,
      observedAt: null,
      sampleSeq: 1,
      error: `SSH connection to ${FAKE_TABLET_IP} timed out`,
    });
    // syncCollectors() republishes the snapshot via PR #4's instant refresh path
    cm.syncCollectors();
    const bootOffSnap = cm.getLastSnapshot();
    assert.equal(bootOffSnap.nodes[0].status, "offline");
    assert.equal(bootOffSnap.nodes[0].stale, true);
    assert.equal(bootOffSnap.nodes[0].sleepTolerant, true);
    assert.equal(bootOffSnap.summary.nodesOnline, 0);
    assert.equal(bootOffSnap.alerts.length, 0);
    assert.equal(
      bootOffSnap.activity.filter(
        (e) => e.nodeId === "tablet-1" && e.severity === "critical",
      ).length,
      0,
    );
  } finally {
    await cm.dispose();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 4. ClusterManager + PATCH /api/nodes/:id + Agent API + OpenAPI integration
// ---------------------------------------------------------------------------

test("ClusterManager, PATCH /api/nodes/:id, & Agent API: honest offline placement/endpoints, OpenAPI schema, and instant syncCollectors toggle", async () => {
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
    const sched = (
      cm as unknown as {
        schedulers: Map<
          string,
          { collector: { getLastSnapshot: () => NodeSnapshot } }
        >;
      }
    ).schedulers.get("laptop-1")!;
    const now = Date.now();
    const engine = makeReachableEngine("laptop-1", FAKE_LAPTOP_IP);
    let currentSnap: NodeSnapshot = makeOfflineSnapshot("laptop-1", {
      name: "Laptop 1",
      status: "online",
      stale: false,
      initializing: false,
      error: null,
      lastSeenTs: now,
      observedAt: now,
      sampleSeq: 1,
      gpu: {
        name: "Apple M4 Max",
        utilPct: 2,
        memUtilPct: 10,
        tempC: 42,
        powerW: 8,
        powerAvgW: 8,
        powerLimitW: null,
        smClockMhz: null,
        maxSmClockMhz: null,
        graphicsClockMhz: null,
        pstate: null,
        throttleReasons: [],
        throttling: false,
        pcie: null,
        vramTotalBytes: null,
        vramUsedBytes: null,
        vramFreeBytes: null,
        processes: [],
      },
      engines: [engine],
    });
    sched.collector.getLastSnapshot = () => currentSnap;

    const app = express();
    app.get("/api/snapshot", (_req, res) => {
      res.json(cm.getLastSnapshot());
    });
    app.patch("/api/nodes/:id", express.json(), (req, res) => {
      const updated = configStore.updateNode(req.params.id, req.body);
      cm.syncCollectors();
      res.json(redactNodeConfig(updated));
    });
    app.use("/api/agent", createAgentApiRouter(cm, configStore));

    // Initial online snapshot via public getLastSnapshot()
    const initRes = await invokeExpress(app, { url: "/api/snapshot" });
    assert.equal(initRes.status, 200);
    const snapOnline = initRes.json() as ReturnType<
      ClusterManager["getLastSnapshot"]
    >;
    assert.equal(snapOnline.nodes[0].status, "online");
    assert.equal(snapOnline.nodes[0].sleepTolerant, true);

    // OpenAPI schema exposes sleepTolerant on AgentNodeSummary
    const openApiRes = await invokeExpress(app, {
      url: "/api/agent/openapi.json",
    });
    assert.equal(openApiRes.status, 200);
    const openApi = openApiRes.json() as {
      components: {
        schemas: {
          AgentNodeSummary: {
            properties: Record<string, { type?: string }>;
          };
        };
      };
    };
    assert.equal(
      openApi.components.schemas.AgentNodeSummary.properties.sleepTolerant
        ?.type,
      "boolean",
    );

    // While online: node is present with sleepTolerant: true and endpoint is reachable
    const onlineNodesRes = await invokeExpress(app, { url: "/api/agent/nodes" });
    assert.equal(onlineNodesRes.status, 200);
    const onlineNodesJson = onlineNodesRes.json() as {
      count: number;
      nodes: Array<{
        id: string;
        status: string;
        availability: string;
        sleepTolerant?: boolean;
      }>;
    };
    assert.equal(onlineNodesJson.count, 1);
    assert.equal(onlineNodesJson.nodes[0].id, "laptop-1");
    assert.equal(onlineNodesJson.nodes[0].sleepTolerant, true);

    const onlineEpRes = await invokeExpress(app, {
      url: "/api/agent/endpoints?reachableOnly=true",
    });
    assert.equal(onlineEpRes.status, 200);
    assert.equal((onlineEpRes.json() as { count: number }).count, 1);

    // Transition online -> offline while sleepTolerant=true (retaining cached engine):
    currentSnap = makeOfflineSnapshot("laptop-1", {
      name: "Laptop 1",
      lastSeenTs: now,
      observedAt: now,
      sampleSeq: 1,
      stale: true,
      engines: [engine],
    });
    cm.syncCollectors();

    const snapOffRes = await invokeExpress(app, { url: "/api/snapshot" });
    const snapOff = snapOffRes.json() as ReturnType<
      ClusterManager["getLastSnapshot"]
    >;
    assert.equal(snapOff.nodes[0].status, "offline");
    assert.equal(snapOff.nodes[0].stale, true);
    assert.equal(snapOff.nodes[0].sleepTolerant, true);
    assert.equal(snapOff.alerts.length, 0);
    assert.equal(snapOff.summary.nodesOnline, 0);
    const criticalEvents = snapOff.activity.filter(
      (e) => e.nodeId === "laptop-1" && e.severity === "critical",
    );
    assert.equal(criticalEvents.length, 0);
    const sleepEvents = snapOff.activity.filter(
      (e) =>
        e.nodeId === "laptop-1" &&
        e.severity === "info" &&
        /sleep-tolerant/i.test(e.message),
    );
    assert.equal(sleepEvents.length, 1);

    // Offline Agent API honesty checks:
    // 1. /api/agent/nodes keeps status="offline", stale=true, availability="offline", sleepTolerant=true, 0 critical alerts
    const offNodesRes = await invokeExpress(app, { url: "/api/agent/nodes" });
    assert.equal(offNodesRes.status, 200);
    const offNodes = offNodesRes.json() as {
      count: number;
      nodes: Array<{
        id: string;
        status: string;
        stale: boolean;
        availability: string;
        sleepTolerant?: boolean;
        health: { criticalCount: number };
      }>;
    };
    assert.equal(offNodes.count, 1);
    assert.equal(offNodes.nodes[0].status, "offline");
    assert.equal(offNodes.nodes[0].stale, true);
    assert.equal(offNodes.nodes[0].availability, "offline");
    assert.equal(offNodes.nodes[0].sleepTolerant, true);
    assert.equal(offNodes.nodes[0].health.criticalCount, 0);

    // 2. /api/agent/nodes?freeOnly=true excludes offline sleep-tolerant node
    const freeRes = await invokeExpress(app, {
      url: "/api/agent/nodes?freeOnly=true",
    });
    assert.equal(freeRes.status, 200);
    assert.equal((freeRes.json() as { count: number }).count, 0);

    // 3. POST /api/agent/placement excludes offline sleep-tolerant node
    const placeRes = await invokeExpress(app, {
      method: "POST",
      url: "/api/agent/placement",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ requireFree: true }),
    });
    assert.equal(placeRes.status, 200);
    const placeJson = placeRes.json() as {
      ok: boolean;
      eligible: unknown[];
      ineligible: Array<{ id: string }>;
    };
    assert.equal(placeJson.ok, false);
    assert.equal(placeJson.eligible.length, 0);
    assert.ok(placeJson.ineligible.some((n) => n.id === "laptop-1"));

    // 4. GET /api/agent/endpoints?reachableOnly=true strictly excludes offline parent node
    const offEpRes = await invokeExpress(app, {
      url: "/api/agent/endpoints?reachableOnly=true",
    });
    assert.equal(offEpRes.status, 200);
    assert.equal((offEpRes.json() as { count: number }).count, 0);

    // Real PATCH /api/nodes/:id (syncCollectors, no private publishSnapshot) immediately
    // raises critical node-offline alert when sleepTolerant is toggled off
    const patchOffRes = await invokeExpress(app, {
      method: "PATCH",
      url: "/api/nodes/laptop-1",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ sleepTolerant: false }),
    });
    assert.equal(patchOffRes.status, 200);
    assert.equal(
      (patchOffRes.json() as { sleepTolerant?: boolean }).sleepTolerant,
      undefined,
    );

    const snapNotTolerant = (
      await invokeExpress(app, { url: "/api/snapshot" })
    ).json() as ReturnType<ClusterManager["getLastSnapshot"]>;
    assert.equal(snapNotTolerant.nodes[0].sleepTolerant, undefined);
    assert.equal(snapNotTolerant.alerts.length, 1);
    assert.equal(snapNotTolerant.alerts[0].severity, "critical");
    assert.equal(snapNotTolerant.alerts[0].id, "laptop-1:node-offline");

    const agentAfterOff = (
      await invokeExpress(app, { url: "/api/agent/nodes" })
    ).json() as {
      nodes: Array<{
        sleepTolerant?: boolean;
        health: { criticalCount: number };
      }>;
    };
    assert.equal(agentAfterOff.nodes[0].sleepTolerant, undefined);
    assert.equal(agentAfterOff.nodes[0].health.criticalCount, 1);

    // Real PATCH /api/nodes/:id toggling sleepTolerant back on immediately clears the alert
    const patchOnRes = await invokeExpress(app, {
      method: "PATCH",
      url: "/api/nodes/laptop-1",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ sleepTolerant: true }),
    });
    assert.equal(patchOnRes.status, 200);
    assert.equal(
      (patchOnRes.json() as { sleepTolerant?: boolean }).sleepTolerant,
      true,
    );

    const snapCleared = (
      await invokeExpress(app, { url: "/api/snapshot" })
    ).json() as ReturnType<ClusterManager["getLastSnapshot"]>;
    assert.equal(snapCleared.nodes[0].sleepTolerant, true);
    assert.equal(snapCleared.alerts.length, 0);
  } finally {
    await cm.dispose();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
