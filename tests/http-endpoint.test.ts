import test from "node:test";
import assert from "node:assert/strict";
import express from "express";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import {
  DEFAULT_HTTP_ENDPOINT_API_PORT,
  HttpInferenceCollector,
  resolveHttpEndpointPorts,
} from "../server/collectors/httpInferenceCollector.ts";
import { EngineProbe } from "../server/collectors/engineProbe.ts";
import type { HttpProbeResponse, directHttpGet } from "../server/collectors/ssh.ts";
import {
  ConfigStore,
  ConfigValidationError,
} from "../server/config.ts";
import { createAgentApiRouter } from "../server/routes/agentApi.ts";
import { ClusterManager } from "../server/store/clusterManager.ts";
import { diagnoseNodeCollector } from "../shared/collectorDiagnostics.ts";
import { detectNodeGpuVendor } from "../web/src/lib/vendorFilter.ts";
import type { NodeConfig, NodeSnapshot } from "../shared/types.ts";

const FAKE_PHONE_IP = "192.0.2.60";
const FAKE_TABLET_IP = "198.51.100.61";
const FAKE_LUCEBOX_KEY = "test-lucebox-secret-do-not-leak-98765";

function makeHttpNodeConfig(overrides: Partial<NodeConfig> = {}): NodeConfig {
  return {
    id: "phone-1",
    name: "Phone 1",
    platform: "http-endpoint",
    host: FAKE_PHONE_IP,
    connection: "http",
    apiPort: DEFAULT_HTTP_ENDPOINT_API_PORT,
    enabled: true,
    order: 0,
    ...overrides,
  };
}

function makeModelsBody(modelId = "qwen3-4b-instruct"): string {
  return JSON.stringify({
    object: "list",
    data: [
      {
        id: modelId,
        object: "model",
        created: 1700000000,
        owned_by: "localfrontier",
        context_length: 32768,
      },
    ],
  });
}

function makeOfflineSnapshot(
  id: string,
  overrides: Partial<NodeSnapshot> = {},
): NodeSnapshot {
  return {
    id,
    name: overrides.name ?? id,
    platform: overrides.platform ?? "http-endpoint",
    host: overrides.host ?? FAKE_PHONE_IP,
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
    collectorSource: "http-inference",
    pollLatencyMs: null,
    error: "Unable to reach HTTP inference endpoint (:8080)",
    uptimeSec: null,
    staticInfo: {
      hostname: FAKE_PHONE_IP,
      os: "HTTP Inference Endpoint",
      kernel: null,
      arch: null,
      chipLabel: "HTTP API",
      cpuModel: null,
      cpuCores: null,
      gpuModel: null,
      gpuCoreCount: null,
      tflopsFp16: null,
      driverVersion: null,
      cudaVersion: null,
      lanIp: FAKE_PHONE_IP,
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
    unavailable: [{ metric: "gpu", reason: "Not exposed" }],
    recentHistory: [],
    ...overrides,
  };
}

// ---------------------------------------------------------------------------
// 1. ConfigStore validation & secret/transport invariants
// ---------------------------------------------------------------------------

test("ConfigStore: http-endpoint transport pairing, wildcard rejection, apiKey scoping, and 0600 atomic clear on lucebox -> http-endpoint", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-http-cfg-"));
  const filePath = path.join(tmpDir, "nodes.json");
  try {
    const store = new ConfigStore({ filePath });

    // Defaults connection to "http" when platform === "http-endpoint"
    const added = store.addNode({
      id: "phone-1",
      name: "Phone 1",
      platform: "http-endpoint",
      host: FAKE_PHONE_IP,
      apiPort: 8080,
    });
    assert.equal(added.platform, "http-endpoint");
    assert.equal(added.connection, "http");
    assert.equal(added.apiKey, undefined);

    // Rejects ssh, local, and isLocal=true on http-endpoint
    for (const bad of [
      { id: "bad-ssh", connection: "ssh" },
      { id: "bad-local", connection: "local" },
      { id: "bad-islocal", isLocal: true },
    ]) {
      assert.throws(
        () =>
          store.addNode({
            ...bad,
            name: "Bad",
            platform: "http-endpoint",
            host: FAKE_PHONE_IP,
          }),
        ConfigValidationError,
      );
    }

    // Preserves strict pairing: SSH/local platforms still reject connection: "http"
    for (const platform of ["dgx-spark", "apple-silicon", "linux-gpu"] as const) {
      assert.throws(
        () =>
          store.addNode({
            id: `bad-${platform}-http`,
            name: "Bad",
            platform,
            host: FAKE_PHONE_IP,
            connection: "http",
          }),
        ConfigValidationError,
      );
    }

    // Rejects wildcard destinations (IPv4, IPv6, IPv4-mapped IPv6, bracketed)
    for (const wildcard of [
      "0.0.0.0",
      "::",
      "[::]",
      "::ffff:0.0.0.0",
      "::ffff:0:0",
    ]) {
      assert.throws(
        () =>
          store.addNode({
            id: "bad-wild",
            name: "Bad Wild",
            platform: "http-endpoint",
            host: wildcard,
          }),
        ConfigValidationError,
      );
    }

    // Rejects apiKey on http-endpoint (apiKey remains strictly lucebox+http only)
    assert.throws(
      () =>
        store.addNode({
          id: "bad-http-key",
          name: "Bad Key",
          platform: "http-endpoint",
          host: FAKE_PHONE_IP,
          apiKey: FAKE_LUCEBOX_KEY,
        }),
      ConfigValidationError,
    );

    // Switching lucebox -> http-endpoint automatically clears apiKey with 0600 file perms.
    store.addNode({
      id: "lucebox-1",
      name: "LuceBox 1",
      platform: "lucebox",
      host: "203.0.113.50",
      connection: "http",
      apiPort: 8081,
      apiKey: FAKE_LUCEBOX_KEY,
    });
    const migrated = store.updateNode("lucebox-1", {
      platform: "http-endpoint",
      apiPort: 8080,
    });
    assert.equal(migrated.platform, "http-endpoint");
    assert.equal(migrated.connection, "http");
    assert.equal(migrated.apiKey, undefined);

    const rawDisk = fs.readFileSync(filePath, "utf8");
    assert.equal(rawDisk.includes(FAKE_LUCEBOX_KEY), false);
    const mode = fs.statSync(filePath).mode & 0o777;
    assert.equal(mode, 0o600);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("resolveHttpEndpointPorts prioritizes apiPort/llmPorts/extraPorts, honors ignoredPorts, and defaults to 8080", () => {
  assert.deepEqual(resolveHttpEndpointPorts(makeHttpNodeConfig({ apiPort: undefined })), [8080]);
  assert.deepEqual(
    resolveHttpEndpointPorts(
      makeHttpNodeConfig({
        apiPort: 9000,
        llmPorts: [8000, 9000],
        extraPorts: [11434, 8000],
        ignoredPorts: [11434],
      }),
    ),
    [9000, 8000],
  );
  assert.deepEqual(
    resolveHttpEndpointPorts(
      makeHttpNodeConfig({ apiPort: undefined, ignoredPorts: [8080] }),
    ),
    [],
  );
});

// ---------------------------------------------------------------------------
// 2. HttpInferenceCollector polling (success, empty catalog, auth, timeout, malformed, wildcard, concurrency)
// ---------------------------------------------------------------------------

test("HttpInferenceCollector: online OpenAI-compat response yields honest null hardware and never sends headers/apiKey", async () => {
  const seenHeaders: Array<Record<string, string> | undefined> = [];
  const mockHttpGet: typeof directHttpGet = async (
    host,
    port,
    urlPath,
    _timeoutMs,
    headers,
  ): Promise<HttpProbeResponse | null> => {
    seenHeaders.push(headers);
    if (host === FAKE_PHONE_IP && port === 8080 && urlPath === "/health") {
      return {
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ status: "ok" }),
      };
    }
    if (host === FAKE_PHONE_IP && port === 8080 && urlPath === "/v1/models") {
      return {
        status: 200,
        contentType: "application/json",
        body: makeModelsBody("localfrontier-qwen3-4b"),
      };
    }
    return null;
  };

  // Even if someone bypassed ConfigStore and stuffed apiKey on the object, never forward it.
  const collector = new HttpInferenceCollector(
    makeHttpNodeConfig({ apiKey: FAKE_LUCEBOX_KEY }),
    new EngineProbe(),
    { httpGet: mockHttpGet },
  );

  const snap = await collector.poll();
  assert.equal(snap.status, "online");
  assert.equal(snap.collectorSource, "http-inference");
  assert.equal(snap.gpu, null);
  assert.equal(snap.memory, null);
  assert.equal(snap.cpu, null);
  assert.equal(snap.ane, null);
  assert.equal(snap.thermals, null);
  assert.equal(snap.uptimeSec, null);
  assert.equal(snap.dockerStatus, null);
  assert.deepEqual(snap.storage, []);
  assert.deepEqual(snap.rdma, []);
  assert.equal(snap.webUiUrl, null);
  assert.equal(snap.engines.length, 1);
  assert.equal(snap.engines[0].backend, "openai-compat");
  assert.equal(snap.engines[0].model, "localfrontier-qwen3-4b");
  assert.equal(snap.engines[0].httpReachable, true);
  assert.equal(snap.engines[0].directHttpReachable, true);
  assert.ok(seenHeaders.length >= 3);
  for (const h of seenHeaders) {
    assert.equal(h, undefined);
  }
  assert.equal(JSON.stringify(snap).includes(FAKE_LUCEBOX_KEY), false);

  // Collector diagnostics classifies healthy http-inference node with null gpu as healthy (not unknown!)
  const diag = diagnoseNodeCollector(snap, snap.observedAt! + 1000, 2500);
  assert.equal(diag.primaryState, "healthy");
  assert.equal(diag.affected, false);
  assert.equal(diag.source, "http-inference");
  assert.equal(diag.sourceLabel, "HTTP inference API");

  // Vendor filter returns honest "other" (no false NVIDIA/Apple/AMD attribution)
  assert.equal(detectNodeGpuVendor(snap), "other");

  collector.dispose();
});

test("HttpInferenceCollector: empty OpenAI catalog list reports online with null model", async () => {
  const mockHttpGet: typeof directHttpGet = async (_h, _p, urlPath) => {
    if (urlPath === "/v1/models") {
      return {
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ object: "list", data: [] }),
      };
    }
    return null;
  };
  const collector = new HttpInferenceCollector(
    makeHttpNodeConfig(),
    new EngineProbe(),
    { httpGet: mockHttpGet },
  );
  const snap = await collector.poll();
  assert.equal(snap.status, "online");
  assert.equal(snap.engines.length, 1);
  assert.equal(snap.engines[0].backend, "openai-compat");
  assert.equal(snap.engines[0].model, null);
  assert.deepEqual(snap.engines[0].models, []);
  collector.dispose();
});

test("HttpInferenceCollector: 401/403 auth-gated endpoints report degraded with authRequired and directHttpReachable=false", async () => {
  for (const code of [401, 403] as const) {
    // Case A: all endpoints return 401/403
    const c1 = new HttpInferenceCollector(
      makeHttpNodeConfig(),
      new EngineProbe(),
      {
        httpGet: async () => ({
          status: code,
          contentType: "application/json",
          body: JSON.stringify({ error: "auth required" }),
        }),
      },
    );
    const s1 = await c1.poll();
    assert.equal(s1.status, "degraded");
    assert.equal(s1.engines.length, 1);
    assert.equal(s1.engines[0].status, "degraded");
    assert.equal(s1.engines[0].httpReachable, false);
    assert.equal(s1.engines[0].directHttpReachable, false);
    assert.equal(s1.engines[0].extra?.authRequired, true);
    assert.equal(s1.engines[0].extra?.authStatusCode, code);
    assert.match(s1.error ?? "", new RegExp(String(code)));
    c1.dispose();

    // Case B: public /health 200 + auth-gated /v1/models 401/403
    const c2 = new HttpInferenceCollector(
      makeHttpNodeConfig(),
      new EngineProbe(),
      {
        httpGet: async (_h, _p, urlPath) => {
          if (urlPath === "/health") {
            return {
              status: 200,
              contentType: "application/json",
              body: JSON.stringify({ status: "ok" }),
            };
          }
          if (urlPath === "/v1/models") {
            return {
              status: code,
              contentType: "application/json",
              body: JSON.stringify({ error: "unauthorized" }),
            };
          }
          return null;
        },
      },
    );
    const s2 = await c2.poll();
    assert.equal(s2.status, "degraded");
    assert.equal(s2.engines.length, 1);
    assert.equal(s2.engines[0].extra?.authRequired, true);
    assert.equal(s2.engines[0].extra?.authStatusCode, code);
    assert.equal(s2.engines[0].directHttpReachable, false);
    c2.dispose();
  }

  // Case C: public /v1/models 200 + auth-gated /metrics 401 -> online with authRequired annotation
  const c3 = new HttpInferenceCollector(
    makeHttpNodeConfig(),
    new EngineProbe(),
    {
      httpGet: async (_h, _p, urlPath) => {
        if (urlPath === "/v1/models") {
          return {
            status: 200,
            contentType: "application/json",
            body: makeModelsBody(),
          };
        }
        if (urlPath === "/metrics") {
          return { status: 401, contentType: "text/plain", body: "unauthorized" };
        }
        return null;
      },
    },
  );
  const s3 = await c3.poll();
  assert.equal(s3.status, "online");
  assert.equal(s3.engines[0].extra?.authRequired, true);
  assert.equal(s3.engines[0].extra?.authStatusCode, 401);
  c3.dispose();
});

test("HttpInferenceCollector: malformed HTML/JSON and timeouts yield offline while preserving lastSeenTs", async () => {
  let mode: "ok" | "html" | "broken" | "timeout" = "ok";
  const collector = new HttpInferenceCollector(
    makeHttpNodeConfig(),
    new EngineProbe(),
    {
      httpGet: async (_h, _p, urlPath) => {
        if (mode === "timeout") return null;
        if (mode === "html") {
          return {
            status: 200,
            contentType: "text/html",
            body: "<!doctype html><html><body>Login</body></html>",
          };
        }
        if (mode === "broken") {
          return {
            status: 200,
            contentType: "application/json",
            body: "{not-valid-json",
          };
        }
        if (urlPath === "/v1/models") {
          return { status: 200, contentType: "application/json", body: makeModelsBody() };
        }
        return null;
      },
    },
  );

  const okSnap = await collector.poll();
  assert.equal(okSnap.status, "online");
  const prevSeen = okSnap.lastSeenTs;
  const prevSeq = okSnap.sampleSeq;
  assert.ok(prevSeen !== null);

  for (const nextMode of ["html", "broken", "timeout"] as const) {
    mode = nextMode;
    const snap = await collector.poll();
    assert.equal(snap.status, "offline", `Expected offline for mode=${nextMode}`);
    assert.equal(snap.stale, true);
    assert.deepEqual(snap.engines, []);
    assert.equal(snap.lastSeenTs, prevSeen);
    assert.equal(snap.sampleSeq, prevSeq);
  }

  collector.dispose();
});

test("HttpInferenceCollector: rejects wildcard hosts without issuing HTTP calls", async () => {
  let calls = 0;
  const collector = new HttpInferenceCollector(
    makeHttpNodeConfig({ host: "::ffff:0.0.0.0" }),
    new EngineProbe(),
    {
      httpGet: async () => {
        calls += 1;
        return null;
      },
    },
  );
  const snap = await collector.poll();
  assert.equal(snap.status, "offline");
  assert.equal(calls, 0);
  assert.match(snap.error ?? "", /Wildcard/i);
  collector.dispose();
});

test("HttpInferenceCollector: live loopback server rejects 302 redirects and marks loopback directHttpReachable=false", async () => {
  let targetHits = 0;
  const targetServer = http.createServer((req, res) => {
    targetHits += 1;
    res.writeHead(200, { "content-type": "application/json" });
    res.end(req.url === "/v1/models" ? makeModelsBody() : JSON.stringify({ status: "ok" }));
  });
  await new Promise<void>((resolve) => targetServer.listen(0, "127.0.0.1", resolve));
  const targetAddr = targetServer.address() as { port: number };

  const redirectServer = http.createServer((req, res) => {
    res.writeHead(302, {
      location: `http://127.0.0.1:${targetAddr.port}${req.url ?? "/v1/models"}`,
    });
    res.end();
  });
  await new Promise<void>((resolve) => redirectServer.listen(0, "127.0.0.1", resolve));
  const redirectAddr = redirectServer.address() as { port: number };

  try {
    // 1. Redirect MUST be rejected (`redirect: "error"`) with 0 hits on redirect target
    const redirectCollector = new HttpInferenceCollector(
      makeHttpNodeConfig({ id: "redir-1", host: "127.0.0.1", apiPort: redirectAddr.port }),
      new EngineProbe(),
    );
    const redirSnap = await redirectCollector.poll();
    assert.equal(redirSnap.status, "offline");
    assert.equal(targetHits, 0, "Redirect target must NEVER be contacted");
    redirectCollector.dispose();

    // 2. Direct loopback HTTP works (zero SSH) while directHttpReachable stays strictly FALSE
    const loopbackCollector = new HttpInferenceCollector(
      makeHttpNodeConfig({ id: "loop-1", host: "127.0.0.1", apiPort: targetAddr.port }),
      new EngineProbe(),
    );
    const loopSnap = await loopbackCollector.poll();
    assert.equal(loopSnap.status, "online");
    assert.equal(loopSnap.engines.length, 1);
    assert.equal(loopSnap.engines[0].httpReachable, true);
    assert.equal(loopSnap.engines[0].directHttpReachable, false);
    assert.ok(targetHits >= 1);
    loopbackCollector.dispose();
  } finally {
    await new Promise<void>((resolve) => targetServer.close(() => resolve()));
    await new Promise<void>((resolve) => redirectServer.close(() => resolve()));
  }
});

test("HttpInferenceCollector: metadata-only updateConfig preserves in-flight poll; target swap aborts and discards", async () => {
  let resolveFirst!: () => void;
  const firstStarted = new Promise<void>((resolve) => {
    resolveFirst = resolve;
  });
  let aborted = false;
  let releaseFirst!: () => void;
  const firstGate = new Promise<void>((resolve) => {
    releaseFirst = resolve;
  });

  const collector = new HttpInferenceCollector(
    makeHttpNodeConfig(),
    new EngineProbe(),
    {
      httpGet: async (_h, _p, urlPath, _t, _hdr, signal) => {
        if (urlPath === "/v1/models") {
          resolveFirst();
          signal?.addEventListener("abort", () => {
            aborted = true;
          });
          await firstGate;
          if (signal?.aborted) return null;
          return { status: 200, contentType: "application/json", body: makeModelsBody() };
        }
        return null;
      },
    },
  );

  // Mid-poll metadata-only edit keeps the result and applies new name
  const p1 = collector.poll();
  await firstStarted;
  collector.updateConfig(
    makeHttpNodeConfig({ name: "Phone Renamed", tags: ["mobile"] }),
  );
  releaseFirst();
  const s1 = await p1;
  assert.equal(s1.status, "online");
  assert.equal(s1.name, "Phone Renamed");
  assert.equal(aborted, false);

  // Target swap aborts the in-flight poll cleanly
  let resolveSecond!: () => void;
  const secondStarted = new Promise<void>((resolve) => {
    resolveSecond = resolve;
  });
  let releaseSecond!: () => void;
  const secondGate = new Promise<void>((resolve) => {
    releaseSecond = resolve;
  });
  const swapCollector = new HttpInferenceCollector(
    makeHttpNodeConfig(),
    new EngineProbe(),
    {
      httpGet: async (_h, _p, urlPath, _t, _hdr, signal) => {
        if (urlPath === "/v1/models") {
          resolveSecond();
          signal?.addEventListener("abort", () => {
            aborted = true;
          });
          await secondGate;
          return { status: 200, contentType: "application/json", body: makeModelsBody() };
        }
        return null;
      },
    },
  );
  const p2 = swapCollector.poll();
  await secondStarted;
  swapCollector.updateConfig(makeHttpNodeConfig({ host: FAKE_TABLET_IP }));
  releaseSecond();
  await p2;
  assert.equal(aborted, true);
  assert.equal(swapCollector.getLastSnapshot().initializing, true);
  assert.equal(swapCollector.getLastSnapshot().host, FAKE_TABLET_IP);

  collector.dispose();
  swapCollector.dispose();
});

// ---------------------------------------------------------------------------
// 3. ClusterManager + Agent API integration
// ---------------------------------------------------------------------------

test("ClusterManager & Agent API: http-endpoint supports ?platform=http-endpoint and preserves strict reachableOnly semantics", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-http-cm-"));
  const filePath = path.join(tmpDir, "nodes.json");
  const configStore = new ConfigStore({ filePath });
  configStore.addNode({
    id: "phone-1",
    name: "Phone 1",
    platform: "http-endpoint",
    host: FAKE_PHONE_IP,
    apiPort: 8080,
  });

  const cm = new ClusterManager(configStore);
  try {
    const sched = (cm as unknown as {
      schedulers: Map<string, { collector: { getLastSnapshot: () => NodeSnapshot } }>;
    }).schedulers.get("phone-1")!;
    const now = Date.now();
    let currentSnap: NodeSnapshot = makeOfflineSnapshot("phone-1", {
      status: "online",
      stale: false,
      initializing: false,
      error: null,
      lastSeenTs: now,
      observedAt: now,
      sampleSeq: 1,
      collectorSource: "http-inference",
      engines: [
        {
          id: "phone-1:8080",
          nodeId: "phone-1",
          port: 8080,
          endpoint: `http://${FAKE_PHONE_IP}:8080`,
          bindAddress: FAKE_PHONE_IP,
          via: "direct",
          backend: "openai-compat",
          version: null,
          role: "standalone",
          peerNodeId: null,
          clusterGroup: null,
          tpSize: null,
          status: "online",
          model: "qwen3-4b",
          models: ["qwen3-4b"],
          activeModels: [],
          currentlyActiveModels: [],
          residentModels: ["qwen3-4b"],
          contextLength: 32768,
          modalities: ["text"],
          vision: null,
          drafter: null,
          parallelSlots: null,
          slots: { total: null, running: null, waiting: null, prefilling: null, decoding: null, idle: null },
          decodeTps: null,
          prefillTps: null,
          cachedPrefillTps: null,
          kvCachePct: null,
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
          httpReachable: true,
          directHttpReachable: true,
          extra: {},
        },
      ],
    });
    sched.collector.getLastSnapshot = () => currentSnap;

    const publish = () =>
      (cm as unknown as { publishSnapshot: (b: boolean) => ReturnType<ClusterManager["getLastSnapshot"]> }).publishSnapshot(false);
    const snapOnline = publish();
    assert.equal(snapOnline.nodes[0].status, "online");

    const app = express();
    app.use("/api/agent", createAgentApiRouter(cm, configStore));
    const server = http.createServer(app);
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const addr = server.address() as { port: number };
    const base = `http://127.0.0.1:${addr.port}`;

    try {
      const nodesRes = await fetch(`${base}/api/agent/nodes?platform=http-endpoint`);
      assert.equal(nodesRes.status, 200);
      const nodesJson = (await nodesRes.json()) as { count: number; nodes: Array<{ id: string }> };
      assert.equal(nodesJson.count, 1);
      assert.equal(nodesJson.nodes[0].id, "phone-1");

      const epOnlineRes = await fetch(`${base}/api/agent/endpoints?reachableOnly=true`);
      const epOnline = (await epOnlineRes.json()) as { count: number };
      assert.equal(epOnline.count, 1);

      // Transition online -> offline: excluded from reachableOnly=true
      currentSnap = makeOfflineSnapshot("phone-1", {
        lastSeenTs: now,
        observedAt: now,
        sampleSeq: 1,
        stale: true,
      });
      const snapOff = publish();
      assert.equal(snapOff.nodes[0].status, "offline");
      assert.equal(snapOff.summary.nodesOnline, 0);

      const epOffRes = await fetch(`${base}/api/agent/endpoints?reachableOnly=true`);
      const epOff = (await epOffRes.json()) as { count: number };
      assert.equal(epOff.count, 0);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  } finally {
    await cm.dispose();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
