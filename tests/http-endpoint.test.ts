import test from "node:test";
import assert from "node:assert/strict";
import express from "express";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { PassThrough } from "node:stream";
import type { Socket } from "node:net";
import {
  DEFAULT_HTTP_ENDPOINT_API_PORT,
  HttpInferenceCollector,
  resolveHttpEndpointPorts,
} from "../server/collectors/httpInferenceCollector.ts";
import {
  canonicalizeReachableHost,
  EngineProbe,
} from "../server/collectors/engineProbe.ts";
import type { HttpProbeResponse, directHttpGet } from "../server/collectors/ssh.ts";
import {
  ConfigStore,
  ConfigValidationError,
} from "../server/config.ts";
import {
  createAgentApiRouter,
  createAgentDiscoveryRouter,
  type AgentClusterSource,
} from "../server/routes/agentApi.ts";
import {
  ClusterManager,
  collectorIdentityChanged,
} from "../server/store/clusterManager.ts";
import { computeMeterBindingHash } from "../server/store/powerCalibrationStore.ts";
import { diagnoseNodeCollector } from "../shared/collectorDiagnostics.ts";
import { detectNodeGpuVendor } from "../web/src/lib/vendorFilter.ts";
import type {
  NodeConfig,
  NodeSnapshot,
  PowerMeterConfig,
} from "../shared/types.ts";

const FAKE_PHONE_IP = "192.0.2.60";
const FAKE_TABLET_IP = "198.51.100.61";
const FAKE_LUCEBOX_KEY = "test-lucebox-secret-do-not-leak-98765";
const FAKE_HTTP_KEY = "test-http-endpoint-bearer-do-not-leak-43210";
const FAKE_HTTP_KEY_ROTATED = "test-http-endpoint-bearer-rotated-55555";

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

    // Accepts optional apiKey on http-endpoint + http (trimmed, 0600 persisted, redacted)
    const keyed = store.addNode({
      id: "phone-keyed",
      name: "Phone Keyed",
      platform: "http-endpoint",
      host: FAKE_PHONE_IP,
      apiKey: `  ${FAKE_HTTP_KEY}  `,
    });
    assert.equal(keyed.platform, "http-endpoint");
    assert.equal(keyed.connection, "http");
    assert.equal(keyed.apiKey, FAKE_HTTP_KEY);
    assert.equal(fs.statSync(filePath).mode & 0o777, 0o600);

    const redactedKeyed = store
      .getRedacted()
      .nodes.find((n) => n.id === "phone-keyed");
    assert.ok(redactedKeyed);
    assert.equal("apiKey" in redactedKeyed, false);
    assert.equal(redactedKeyed.hasApiKey, true);

    // Rejects non-string, control chars/newlines, and >512 char apiKey on http-endpoint
    for (const badKey of [
      12345 as unknown as string,
      "abc\r\nX-Injected: 1",
      "abc\n",
      "abc\x00def",
      "k".repeat(513),
    ]) {
      assert.throws(
        () =>
          store.addNode({
            id: "bad-http-key",
            name: "Bad Key",
            platform: "http-endpoint",
            host: FAKE_PHONE_IP,
            apiKey: badKey,
          }),
        ConfigValidationError,
      );
    }

    // Same-origin metadata updates preserve stored apiKey when omitted/undefined
    const renamed = store.updateNode("phone-keyed", {
      name: "Phone Keyed Renamed",
      notes: "local mobile node",
      webUiPort: 8099,
      apiKey: undefined,
    });
    assert.equal(renamed.apiKey, FAKE_HTTP_KEY);

    // Default apiPort (8080) equivalence: undefined -> 8080 is same-origin
    const explicitDefaultPort = store.updateNode("phone-keyed", {
      apiPort: DEFAULT_HTTP_ENDPOINT_API_PORT,
    });
    assert.equal(explicitDefaultPort.apiKey, FAKE_HTTP_KEY);

    // Changing host or effective apiPort without re-entering/clearing apiKey throws
    assert.throws(
      () => store.updateNode("phone-keyed", { host: FAKE_TABLET_IP }),
      ConfigValidationError,
    );
    assert.throws(
      () => store.updateNode("phone-keyed", { apiPort: 9090 }),
      ConfigValidationError,
    );

    // Explicit undefined -> non-default port also throws
    store.updateNode("phone-keyed", { apiPort: undefined });
    assert.throws(
      () => store.updateNode("phone-keyed", { apiPort: 9090 }),
      ConfigValidationError,
    );

    // Re-entering or clearing allows origin change
    const rotated = store.updateNode("phone-keyed", {
      apiPort: 9090,
      apiKey: FAKE_HTTP_KEY_ROTATED,
    });
    assert.equal(rotated.apiKey, FAKE_HTTP_KEY_ROTATED);
    const clearedOnMove = store.updateNode("phone-keyed", {
      host: FAKE_TABLET_IP,
      apiKey: null,
    });
    assert.equal(clearedOnMove.apiKey, undefined);
    assert.equal(
      fs.readFileSync(filePath, "utf8").includes(FAKE_HTTP_KEY_ROTATED),
      false,
    );

    // Explicit "" and null clear stored apiKey with 0600 perms
    store.updateNode("phone-keyed", { apiKey: FAKE_HTTP_KEY });
    assert.equal(
      store.updateNode("phone-keyed", { apiKey: "" }).apiKey,
      undefined,
    );
    store.updateNode("phone-keyed", { apiKey: FAKE_HTTP_KEY });
    assert.equal(
      store.updateNode("phone-keyed", { apiKey: null }).apiKey,
      undefined,
    );
    assert.equal(fs.statSync(filePath).mode & 0o777, 0o600);
    assert.equal(fs.readFileSync(filePath, "utf8").includes(FAKE_HTTP_KEY), false);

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

    // Switching http-endpoint -> lucebox and http-endpoint -> linux-gpu auto-clears apiKey
    store.updateNode("phone-keyed", {
      host: FAKE_PHONE_IP,
      apiPort: 8080,
      apiKey: FAKE_HTTP_KEY,
    });
    const toLucebox = store.updateNode("phone-keyed", {
      platform: "lucebox",
      connection: "http",
      apiPort: 8081,
    });
    assert.equal(toLucebox.platform, "lucebox");
    assert.equal(toLucebox.apiKey, undefined);
    assert.equal(fs.readFileSync(filePath, "utf8").includes(FAKE_HTTP_KEY), false);

    store.updateNode("lucebox-1", { apiKey: FAKE_HTTP_KEY });
    const toLinux = store.updateNode("lucebox-1", {
      platform: "linux-gpu",
      connection: "ssh",
    });
    assert.equal(toLinux.platform, "linux-gpu");
    assert.equal(toLinux.apiKey, undefined);
    assert.equal(fs.readFileSync(filePath, "utf8").includes(FAKE_HTTP_KEY), false);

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

test("HttpInferenceCollector: online OpenAI-compat response without apiKey yields honest null hardware and sends no headers", async () => {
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

  const collector = new HttpInferenceCollector(
    makeHttpNodeConfig(),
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

test("HttpInferenceCollector: apiKey sends Bearer auth strictly to effective apiPort, never extraPorts/llmPorts, and never leaks secret", async () => {
  const seenRequests: Array<{
    host: string;
    port: number;
    urlPath: string;
    auth: string | undefined;
  }> = [];

  const mockHttpGet: typeof directHttpGet = async (
    host,
    port,
    urlPath,
    _timeoutMs,
    headers,
  ): Promise<HttpProbeResponse | null> => {
    seenRequests.push({
      host,
      port,
      urlPath,
      auth: headers?.Authorization,
    });
    if (port === 8080) {
      if (headers?.Authorization !== `Bearer ${FAKE_HTTP_KEY}`) {
        return {
          status: 401,
          contentType: "application/json",
          body: JSON.stringify({ error: "unauthorized" }),
        };
      }
      if (urlPath === "/health") {
        return {
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({ status: "ok" }),
        };
      }
      if (urlPath === "/v1/models") {
        return {
          status: 200,
          contentType: "application/json",
          body: makeModelsBody("localfrontier-qwen3-4b"),
        };
      }
      if (urlPath === "/metrics") {
        return {
          status: 200,
          contentType: "text/plain; version=0.0.4",
          body: [
            "# TYPE generation_tokens_total counter",
            "generation_tokens_total 120",
            "# TYPE prompt_tokens_total counter",
            "prompt_tokens_total 480",
          ].join("\n"),
        };
      }
    }
    if (port === 9001 || port === 9002) {
      return {
        status: 401,
        contentType: "application/json",
        body: JSON.stringify({ error: "unauthorized" }),
      };
    }
    return null;
  };

  // Default apiPort (undefined -> 8080) with no extra ports sends Bearer auth to 8080
  const defaultPortCollector = new HttpInferenceCollector(
    makeHttpNodeConfig({
      apiPort: undefined,
      apiKey: FAKE_HTTP_KEY,
    }),
    new EngineProbe(),
    { httpGet: mockHttpGet },
  );
  const defaultSnap = await defaultPortCollector.poll();
  assert.equal(defaultSnap.status, "online");
  assert.equal(defaultSnap.engines[0].port, 8080);
  for (const r of seenRequests) {
    assert.equal(r.port, 8080);
    assert.equal(r.auth, `Bearer ${FAKE_HTTP_KEY}`);
  }
  defaultPortCollector.dispose();
  seenRequests.length = 0;

  // Explicit extraPorts & llmPorts alongside apiPort 8080: send auth strictly to 8080
  const collector = new HttpInferenceCollector(
    makeHttpNodeConfig({
      apiPort: 8080,
      llmPorts: [9002],
      extraPorts: [9001],
      apiKey: FAKE_HTTP_KEY,
    }),
    new EngineProbe(),
    { httpGet: mockHttpGet },
  );

  const snap = await collector.poll();
  assert.equal(snap.status, "online");
  assert.equal(snap.engines.length >= 1, true);
  const primary = snap.engines.find((e) => e.port === 8080);
  assert.ok(primary);
  assert.equal(primary.status, "online");
  assert.equal(primary.model, "localfrontier-qwen3-4b");
  assert.equal(primary.outputTokensTotal, 120);
  assert.equal(primary.promptTokensTotal, 480);

  const primaryReqs = seenRequests.filter((r) => r.port === 8080);
  assert.ok(primaryReqs.length >= 3);
  for (const r of primaryReqs) {
    assert.equal(
      r.auth,
      `Bearer ${FAKE_HTTP_KEY}`,
      `Expected Bearer auth on effective apiPort 8080 for ${r.urlPath}`,
    );
  }
  const otherReqs = seenRequests.filter((r) => r.port !== 8080);
  assert.ok(otherReqs.length > 0, "Expected probes against extra/llm ports");
  for (const r of otherReqs) {
    assert.equal(
      r.auth,
      undefined,
      `Must NEVER forward apiKey to non-apiPort ${r.port} (${r.urlPath})`,
    );
  }
  assert.equal(JSON.stringify(snap).includes(FAKE_HTTP_KEY), false);

  // If effective apiPort is in ignoredPorts, never send apiKey to remaining ports
  seenRequests.length = 0;
  const ignoredCollector = new HttpInferenceCollector(
    makeHttpNodeConfig({
      apiPort: 8080,
      ignoredPorts: [8080],
      extraPorts: [9001],
      apiKey: FAKE_HTTP_KEY,
    }),
    new EngineProbe(),
    { httpGet: mockHttpGet },
  );
  await ignoredCollector.poll();
  assert.ok(seenRequests.length > 0);
  for (const r of seenRequests) {
    assert.equal(r.auth, undefined);
  }

  // Wrong apiKey surfaces degraded 401 with zero plaintext leak
  const wrongKeyCollector = new HttpInferenceCollector(
    makeHttpNodeConfig({
      apiPort: 8080,
      apiKey: "wrong-key-value-never-leak",
    }),
    new EngineProbe(),
    { httpGet: mockHttpGet },
  );
  const badSnap = await wrongKeyCollector.poll();
  assert.equal(badSnap.status, "degraded");
  assert.equal(badSnap.engines[0].extra?.authRequired, true);
  assert.equal(badSnap.engines[0].extra?.authStatusCode, 401);
  assert.equal(
    JSON.stringify(badSnap).includes("wrong-key-value-never-leak"),
    false,
  );

  collector.dispose();
  ignoredCollector.dispose();
  wrongKeyCollector.dispose();
});

test("HttpInferenceCollector: live loopback auth-gated server returns degraded without/wrong key and online with valid Bearer key", async () => {
  const token = "live-loopback-bearer-secret-777";
  let outputCounter = 100;
  const server = http.createServer((req, res) => {
    if (req.headers.authorization !== `Bearer ${token}`) {
      res.writeHead(401, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: "unauthorized" }));
      return;
    }
    if (req.url === "/health") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ status: "ok" }));
      return;
    }
    if (req.url === "/v1/models") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(makeModelsBody("localfrontier-live-model"));
      return;
    }
    if (req.url === "/metrics") {
      outputCounter += 50;
      res.writeHead(200, { "content-type": "text/plain; version=0.0.4" });
      res.end(
        [
          "# TYPE generation_tokens_total counter",
          `generation_tokens_total ${outputCounter}`,
          "# TYPE prompt_tokens_total counter",
          "prompt_tokens_total 500",
        ].join("\n"),
      );
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const port = (server.address() as { port: number }).port;

  try {
    const noKey = new HttpInferenceCollector(
      makeHttpNodeConfig({ host: "127.0.0.1", apiPort: port }),
      new EngineProbe(),
    );
    const sNoKey = await noKey.poll();
    assert.equal(sNoKey.status, "degraded");
    assert.equal(sNoKey.engines[0].extra?.authRequired, true);
    assert.equal(sNoKey.engines[0].extra?.authStatusCode, 401);
    noKey.dispose();

    const wrongKey = new HttpInferenceCollector(
      makeHttpNodeConfig({
        host: "127.0.0.1",
        apiPort: port,
        apiKey: "incorrect-token",
      }),
      new EngineProbe(),
    );
    const sWrong = await wrongKey.poll();
    assert.equal(sWrong.status, "degraded");
    assert.equal(sWrong.engines[0].extra?.authStatusCode, 401);
    assert.equal(JSON.stringify(sWrong).includes("incorrect-token"), false);
    wrongKey.dispose();

    const validKey = new HttpInferenceCollector(
      makeHttpNodeConfig({
        host: "127.0.0.1",
        apiPort: port,
        apiKey: token,
      }),
      new EngineProbe(),
    );
    const s1 = await validKey.poll();
    assert.equal(s1.status, "online");
    assert.equal(s1.engines.length, 1);
    assert.equal(s1.engines[0].model, "localfrontier-live-model");
    assert.equal(s1.engines[0].outputTokensTotal, 150);
    assert.equal(s1.engines[0].promptTokensTotal, 500);
    assert.equal(s1.engines[0].directHttpReachable, false);
    assert.equal(JSON.stringify(s1).includes(token), false);
    validKey.dispose();
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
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

  // Changing or clearing apiKey also aborts in-flight poll and resets snapshot
  let keyAborted = false;
  let resolveThird!: () => void;
  const thirdStarted = new Promise<void>((resolve) => {
    resolveThird = resolve;
  });
  let releaseThird!: () => void;
  const thirdGate = new Promise<void>((resolve) => {
    releaseThird = resolve;
  });
  const keyCollector = new HttpInferenceCollector(
    makeHttpNodeConfig({ apiKey: FAKE_HTTP_KEY }),
    new EngineProbe(),
    {
      httpGet: async (_h, _p, urlPath, _t, _hdr, signal) => {
        if (urlPath === "/v1/models") {
          resolveThird();
          signal?.addEventListener("abort", () => {
            keyAborted = true;
          });
          await thirdGate;
          return { status: 200, contentType: "application/json", body: makeModelsBody() };
        }
        return null;
      },
    },
  );
  const p3 = keyCollector.poll();
  await thirdStarted;
  keyCollector.updateConfig(makeHttpNodeConfig({ apiKey: FAKE_HTTP_KEY_ROTATED }));
  releaseThird();
  await p3;
  assert.equal(keyAborted, true);
  assert.equal(keyCollector.getLastSnapshot().initializing, true);

  collector.dispose();
  swapCollector.dispose();
  keyCollector.dispose();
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

// ---------------------------------------------------------------------------
// 4. Regression tests for review findings (directBreaker bypass, IGNORED_PORTS,
//    /metrics-only 401/403, and default apiPort/webUiPort normalization)
// ---------------------------------------------------------------------------

test("HttpInferenceCollector: bypasses EngineProbe directBreaker so offline polls never cause 60s blackouts or half-open starvation", async () => {
  let online = false;
  const requestedPaths: string[] = [];

  const mockHttpGet: typeof directHttpGet = async (
    _host,
    _port,
    urlPath,
  ): Promise<HttpProbeResponse | null> => {
    requestedPaths.push(urlPath);
    if (!online) return null;
    if (urlPath === "/health") {
      return {
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ status: "ok" }),
      };
    }
    if (urlPath === "/v1/models") {
      return {
        status: 200,
        contentType: "application/json",
        body: makeModelsBody("recovered-qwen3-4b"),
      };
    }
    if (urlPath === "/metrics") {
      return {
        status: 200,
        contentType: "text/plain; version=0.0.4",
        body: [
          "# TYPE generation_tokens_total counter",
          "generation_tokens_total 77",
          "# TYPE prompt_tokens_total counter",
          "prompt_tokens_total 210",
        ].join("\n"),
      };
    }
    return null;
  };

  const probe = new EngineProbe();
  const collector = new HttpInferenceCollector(
    makeHttpNodeConfig({ id: "phone-breaker" }),
    probe,
    { httpGet: mockHttpGet },
  );

  // Two consecutive failed polls produce 6 failures (well past DIRECT_BREAKER_THRESHOLD=3).
  const off1 = await collector.poll();
  assert.equal(off1.status, "offline");
  const off2 = await collector.poll();
  assert.equal(off2.status, "offline");
  assert.equal(
    (probe as unknown as { directBreaker: Map<string, unknown> }).directBreaker
      .size,
    0,
    "HTTP-only nodes must never populate or trip EngineProbe.directBreaker",
  );

  // Immediately recover on the very next poll: /health, /v1/models, and /metrics MUST all run.
  requestedPaths.length = 0;
  online = true;
  const recovered = await collector.poll();
  assert.equal(recovered.status, "online");
  assert.equal(recovered.engines.length, 1);
  assert.equal(recovered.engines[0].model, "recovered-qwen3-4b");
  assert.equal(recovered.engines[0].outputTokensTotal, 77);
  assert.equal(recovered.engines[0].promptTokensTotal, 210);
  assert.ok(requestedPaths.includes("/health"));
  assert.ok(requestedPaths.includes("/v1/models"));
  assert.ok(requestedPaths.includes("/metrics"));

  collector.dispose();
});

test("HttpInferenceCollector: explicit apiPort in static IGNORED_PORTS (e.g. 3000, 5000, 80) is discovered and probed unless in node.ignoredPorts", async () => {
  for (const port of [80, 3000, 5000] as const) {
    const seenPorts = new Set<number>();
    const collector = new HttpInferenceCollector(
      makeHttpNodeConfig({ id: `phone-port-${port}`, apiPort: port }),
      new EngineProbe(),
      {
        httpGet: async (_host, reqPort, urlPath) => {
          seenPorts.add(reqPort);
          if (reqPort === port && urlPath === "/v1/models") {
            return {
              status: 200,
              contentType: "application/json",
              body: makeModelsBody(`model-on-${port}`),
            };
          }
          return null;
        },
      },
    );
    const snap = await collector.poll();
    assert.equal(snap.status, "online", `Expected port ${port} to be probed`);
    assert.equal(snap.engines.length, 1);
    assert.equal(snap.engines[0].port, port);
    assert.equal(snap.engines[0].model, `model-on-${port}`);
    assert.equal(seenPorts.has(port), true);
    collector.dispose();
  }

  // User-configured node.ignoredPorts MUST still be honored even on http-endpoint.
  let called = false;
  const ignoredCollector = new HttpInferenceCollector(
    makeHttpNodeConfig({
      id: "phone-port-ignored",
      apiPort: 3000,
      ignoredPorts: [3000],
    }),
    new EngineProbe(),
    {
      httpGet: async () => {
        called = true;
        return null;
      },
    },
  );
  const ignoredSnap = await ignoredCollector.poll();
  assert.equal(ignoredSnap.status, "offline");
  assert.equal(called, false);
  ignoredCollector.dispose();
});

test("HttpInferenceCollector: /health 200 + /v1/models 404 + /metrics 401/403 reports auth-degraded rather than offline", async () => {
  for (const code of [401, 403] as const) {
    const collector = new HttpInferenceCollector(
      makeHttpNodeConfig({ id: `phone-metrics-auth-${code}` }),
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
              status: 404,
              contentType: "application/json",
              body: JSON.stringify({ error: "not found" }),
            };
          }
          if (urlPath === "/metrics") {
            return {
              status: code,
              contentType: "text/plain",
              body: "auth required",
            };
          }
          return null;
        },
      },
    );

    const snap = await collector.poll();
    assert.equal(snap.status, "degraded");
    assert.equal(snap.engines.length, 1);
    assert.equal(snap.engines[0].status, "degraded");
    assert.equal(snap.engines[0].extra?.authRequired, true);
    assert.equal(snap.engines[0].extra?.authStatusCode, code);
    assert.equal(snap.engines[0].directHttpReachable, false);
    collector.dispose();
  }
});

test("http-endpoint identity normalization: apiPort undefined === 8080 and webUiPort is not defaulted to 7744", async () => {
  const baseImplicit = makeHttpNodeConfig({
    apiPort: undefined,
    webUiPort: undefined,
  });
  const explicitDefaultApi = makeHttpNodeConfig({
    apiPort: DEFAULT_HTTP_ENDPOINT_API_PORT,
    webUiPort: undefined,
  });
  const explicitWebUi7744 = makeHttpNodeConfig({
    apiPort: undefined,
    webUiPort: 7744,
  });

  // collectorIdentityChanged treats undefined apiPort === 8080 on http-endpoint,
  // and does NOT treat undefined webUiPort as 7744.
  assert.equal(collectorIdentityChanged(baseImplicit, explicitDefaultApi), false);
  assert.equal(collectorIdentityChanged(baseImplicit, explicitWebUi7744), true);

  // LuceBox retains its default 7744 webUiPort equivalence.
  const luceImplicit: NodeConfig = {
    id: "lucebox-1",
    name: "LuceBox 1",
    platform: "lucebox",
    host: "203.0.113.50",
    connection: "http",
    enabled: true,
    order: 0,
  };
  const luceExplicit7744: NodeConfig = { ...luceImplicit, webUiPort: 7744 };
  assert.equal(collectorIdentityChanged(luceImplicit, luceExplicit7744), false);

  // computeMeterBindingHash matches the same normalization rules.
  const meter: PowerMeterConfig = {
    id: "meter-1",
    name: "Meter 1",
    type: "http-json",
    host: "192.0.2.80",
    nodeIds: ["phone-1"],
    enabled: true,
  };
  assert.equal(
    computeMeterBindingHash(meter, [baseImplicit]),
    computeMeterBindingHash(meter, [explicitDefaultApi]),
  );
  assert.notEqual(
    computeMeterBindingHash(meter, [baseImplicit]),
    computeMeterBindingHash(meter, [explicitWebUi7744]),
  );

  // HttpInferenceCollector.updateConfig treats apiPort undefined -> 8080 mid-poll
  // as non-target-changing (does NOT abort or reset snapshot).
  let started!: () => void;
  const startedPromise = new Promise<void>((resolve) => {
    started = resolve;
  });
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let aborted = false;

  const collector = new HttpInferenceCollector(baseImplicit, new EngineProbe(), {
    httpGet: async (_h, _p, urlPath, _t, _hdr, signal) => {
      if (urlPath === "/v1/models") {
        started();
        signal?.addEventListener("abort", () => {
          aborted = true;
        });
        await gate;
        return {
          status: 200,
          contentType: "application/json",
          body: makeModelsBody(),
        };
      }
      return null;
    },
  });

  const pollPromise = collector.poll();
  await startedPromise;
  collector.updateConfig({ ...explicitDefaultApi, name: "Phone Updated" });
  release();
  const snap = await pollPromise;
  assert.equal(aborted, false);
  assert.equal(snap.status, "online");
  assert.equal(snap.name, "Phone Updated");
  collector.dispose();
});

// ---------------------------------------------------------------------------
// 5. Hardening regression tests (P1 #1, P1 #2, P2 #2, P2 #5, Lower #1, Lower #3)
// ---------------------------------------------------------------------------

function makeFakeClusterSource(nodes: NodeSnapshot[]): AgentClusterSource {
  const now = Date.now();
  return {
    getLastSnapshot: () => ({
      version: "0.1.0",
      generatedAt: now,
      pollIntervalMs: 2500,
      nodes,
      powerMeters: [],
      summary: {
        nodesOnline: nodes.filter((n) => n.status === "online").length,
        nodesTotal: nodes.length,
        enginesOnline: nodes.reduce(
          (acc, n) => acc + n.engines.filter((e) => e.status === "online").length,
          0,
        ),
        totalDecodeTps: 0,
        totalPrefillTps: 0,
        totalPowerW: null,
        totalMemoryBytes: 0,
        usedMemoryBytes: 0,
        availableMemoryBytes: 0,
        activeRequests: 0,
        waitingRequests: 0,
        totalOutputTokens: 0,
        totalPromptTokens: 0,
        totalRoceThroughputMBps: 0,
        alertCounts: { critical: 0, warning: 0, info: 0 },
        recentHistory: [],
      },
      topology: { nodes: [], links: [], tpGroups: [] },
      alerts: [],
      tokenTotals: [],
      activity: [],
    }),
  };
}

async function invokeExpressInMemory(
  app: express.Express,
  url: string,
): Promise<{ status: number; text: string; json: () => unknown }> {
  return await new Promise((resolve, reject) => {
    const reqStream = new PassThrough();
    const req = new http.IncomingMessage(reqStream as unknown as Socket);
    req.method = "GET";
    req.url = url;
    req.headers = { host: "192.0.2.10:5555" };
    req.push(null);

    const resSink = new PassThrough();
    const chunks: Buffer[] = [];
    resSink.on("data", (c: Buffer) => chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c)));
    const res = new http.ServerResponse(req);
    res.assignSocket(resSink as unknown as Socket);
    res.on("finish", () => {
      const raw = Buffer.concat(chunks).toString("utf8");
      const sep = raw.indexOf("\r\n\r\n");
      const text = sep >= 0 ? raw.slice(sep + 4) : raw;
      resolve({
        status: res.statusCode,
        text,
        json: () => JSON.parse(text),
      });
    });
    res.on("error", reject);
    app(req, res);
  });
}

test("P2 #2: resolveHttpEndpointPorts includes effective apiPort (8080) with omitted apiPort + extraPorts/llmPorts unless 8080 is ignored", async () => {
  // Matches collectorIdentityChanged / isTargetChanged equivalence with explicit apiPort: 8080
  assert.deepEqual(
    resolveHttpEndpointPorts(
      makeHttpNodeConfig({ apiPort: undefined, extraPorts: [9000] }),
    ),
    [8080, 9000],
  );
  assert.deepEqual(
    resolveHttpEndpointPorts(
      makeHttpNodeConfig({ apiPort: 8080, extraPorts: [9000] }),
    ),
    [8080, 9000],
  );
  assert.deepEqual(
    resolveHttpEndpointPorts(
      makeHttpNodeConfig({ apiPort: undefined, llmPorts: [9001] }),
    ),
    [8080, 9001],
  );
  assert.deepEqual(
    resolveHttpEndpointPorts(
      makeHttpNodeConfig({
        apiPort: undefined,
        extraPorts: [9000],
        ignoredPorts: [8080],
      }),
    ),
    [9000],
  );

  // Verify HttpInferenceCollector probes BOTH 8080 (with Bearer key) and 9000 (without Bearer key)
  const seen = new Map<number, string | undefined>();
  const collector = new HttpInferenceCollector(
    makeHttpNodeConfig({
      apiPort: undefined,
      extraPorts: [9000],
      apiKey: FAKE_HTTP_KEY,
    }),
    new EngineProbe(),
    {
      httpGet: async (_h, port, urlPath, _t, headers) => {
        if (urlPath === "/v1/models") {
          seen.set(port, headers?.Authorization);
          return {
            status: 200,
            contentType: "application/json",
            body: makeModelsBody(`model-${port}`),
          };
        }
        return null;
      },
    },
  );
  const snap = await collector.poll();
  assert.equal(snap.status, "online");
  assert.deepEqual(
    snap.engines.map((e) => e.port).sort((a, b) => (a ?? 0) - (b ?? 0)),
    [8080, 9000],
  );
  assert.equal(seen.get(8080), `Bearer ${FAKE_HTTP_KEY}`);
  assert.equal(seen.get(9000), undefined);
  collector.dispose();
});

test("P1 #1: HttpInferenceCollector dispose/updateConfig invalidates EngineProbe generation so late responses cannot poison replacement rate cache", async (t) => {
  let now = 1_750_000_000_000;
  t.mock.timers.enable({ apis: ["Date"], now });

  const sharedProbe = new EngineProbe();
  let releaseOld!: () => void;
  const oldGate = new Promise<void>((resolve) => {
    releaseOld = resolve;
  });
  let oldCalls = 0;

  const oldCollector = new HttpInferenceCollector(
    makeHttpNodeConfig({ id: "phone-gen" }),
    sharedProbe,
    {
      // Intentionally ignore AbortSignal to verify EngineProbe generation isolation
      httpGet: async (_h, _p, urlPath) => {
        oldCalls += 1;
        await oldGate;
        if (urlPath === "/v1/models") {
          return { status: 200, contentType: "application/json", body: makeModelsBody() };
        }
        if (urlPath === "/metrics") {
          return {
            status: 200,
            contentType: "text/plain",
            body: "generation_tokens_total 900000\n",
          };
        }
        return null;
      },
    },
  );

  const oldPoll = oldCollector.poll();
  for (let i = 0; i < 20 && oldCalls < 3; i += 1) {
    await new Promise((r) => setImmediate(r));
  }
  assert.equal(oldCalls, 3);

  // Dispose old collector (increments EngineProbe generation)
  oldCollector.dispose();

  let freshTokens = 100;
  const newCollector = new HttpInferenceCollector(
    makeHttpNodeConfig({ id: "phone-gen", host: FAKE_TABLET_IP }),
    sharedProbe,
    {
      httpGet: async (_h, _p, urlPath) => {
        if (urlPath === "/v1/models") {
          return { status: 200, contentType: "application/json", body: makeModelsBody() };
        }
        if (urlPath === "/metrics") {
          return {
            status: 200,
            contentType: "text/plain",
            body: `generation_tokens_total ${freshTokens}\n`,
          };
        }
        return null;
      },
    },
  );

  const s1 = await newCollector.poll();
  assert.equal(s1.status, "online");
  assert.equal(s1.engines[0].outputTokensTotal, 100);

  // Late response from disposed collector completes with 900,000 tokens
  releaseOld();
  await oldPoll;

  // Replacement collector next poll (+60 tokens over 2s -> 30 tok/s) must be uncontaminated
  freshTokens = 160;
  now += 2_000;
  t.mock.timers.setTime(now);
  const s2 = await newCollector.poll();
  assert.equal(s2.engines[0].decodeTps, 30);
  newCollector.dispose();
});

test("P1 #2: partial auth failures (TensorFold public /metrics + 401/403 /v1/models, LiteLLM fast path) degrade inference & block reachableOnly, while metrics-only 401 preserves inference availability", async () => {
  // 1. Public TensorFold /metrics (200) + /v1/models (401 and 403)
  for (const code of [401, 403] as const) {
    const tfCollector = new HttpInferenceCollector(
      makeHttpNodeConfig({ id: `tf-auth-${code}` }),
      new EngineProbe(),
      {
        httpGet: async (_h, _p, urlPath) => {
          if (urlPath === "/metrics") {
            return {
              status: 200,
              contentType: "text/plain; version=0.0.4",
              body: [
                'tensorfold:model_info{model="qwen4-35b",backend="metal"} 1',
                "tensorfold:model_loaded 1",
                "tensorfold:requests_running 0",
              ].join("\n"),
            };
          }
          if (urlPath === "/v1/models") {
            return {
              status: code,
              contentType: "application/json",
              body: JSON.stringify({ error: "auth required" }),
            };
          }
          if (urlPath === "/health") {
            return {
              status: 200,
              contentType: "application/json",
              body: JSON.stringify({ status: "ok", backend: "tensorfold" }),
            };
          }
          return null;
        },
      },
    );
    const snap = await tfCollector.poll();
    assert.equal(snap.status, "degraded");
    assert.equal(snap.engines.length, 1);
    assert.equal(snap.engines[0].backend, "tensorfold");
    assert.equal(snap.engines[0].status, "degraded");
    assert.equal(snap.engines[0].directHttpReachable, false);
    assert.equal(snap.engines[0].extra?.authRequired, true);
    assert.equal(snap.engines[0].extra?.authStatusCode, code);
    assert.equal(snap.engines[0].extra?.authScope, "inference");
    tfCollector.dispose();
  }

  // 2. LiteLLM fast path (:4000): /health/readiness 200 + /v1/models 401/403
  for (const code of [401, 403] as const) {
    const liteCollector = new HttpInferenceCollector(
      makeHttpNodeConfig({ id: `litellm-auth-${code}`, apiPort: 4000 }),
      new EngineProbe(),
      {
        httpGet: async (_h, _p, urlPath) => {
          if (urlPath === "/health/readiness") {
            return {
              status: 200,
              contentType: "application/json",
              body: JSON.stringify({
                status: "healthy",
                litellm_version: "1.55.0",
                db: "connected",
              }),
            };
          }
          if (urlPath === "/v1/models") {
            return {
              status: code,
              contentType: "application/json",
              body: JSON.stringify({ error: "invalid api key" }),
            };
          }
          return null;
        },
      },
    );
    const snap = await liteCollector.poll();
    assert.equal(snap.status, "degraded");
    assert.equal(snap.engines.length, 1);
    assert.equal(snap.engines[0].backend, "litellm");
    assert.equal(snap.engines[0].status, "degraded");
    assert.equal(snap.engines[0].directHttpReachable, false);
    assert.equal(snap.engines[0].extra?.authRequired, true);
    assert.equal(snap.engines[0].extra?.authStatusCode, code);
    assert.equal(snap.engines[0].extra?.authScope, "inference");
    assert.equal(snap.engines[0].extra?.authProtected, true);
    liteCollector.dispose();
  }

  // 3. Protected optional telemetry only: /v1/models 200 + /metrics 401 ->
  //    preserves online status & directHttpReachable while surfacing authRequired & honest null metrics
  const telemetryCollector = new HttpInferenceCollector(
    makeHttpNodeConfig({ id: "phone-metrics-401" }),
    new EngineProbe(),
    {
      httpGet: async (_h, _p, urlPath) => {
        if (urlPath === "/v1/models") {
          return {
            status: 200,
            contentType: "application/json",
            body: makeModelsBody("public-inference-model"),
          };
        }
        if (urlPath === "/metrics") {
          return { status: 401, contentType: "text/plain", body: "unauthorized" };
        }
        return null;
      },
    },
  );
  const telSnap = await telemetryCollector.poll();
  assert.equal(telSnap.status, "online");
  assert.equal(telSnap.engines.length, 1);
  assert.equal(telSnap.engines[0].status, "online");
  assert.equal(telSnap.engines[0].directHttpReachable, true);
  assert.equal(telSnap.engines[0].extra?.authRequired, true);
  assert.equal(telSnap.engines[0].extra?.authStatusCode, 401);
  assert.equal(telSnap.engines[0].extra?.authScope, "telemetry");
  assert.equal(telSnap.engines[0].outputTokensTotal, null);
  assert.equal(telSnap.engines[0].decodeTps, null);
  telemetryCollector.dispose();

  // 4. Agent API /api/agent/endpoints?reachableOnly=true filtering (in-memory Express)
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-auth-api-"));
  try {
    const configStore = new ConfigStore({ filePath: path.join(tmpDir, "nodes.json") });
    configStore.addNode({
      id: "phone-metrics-401",
      name: "Phone Metrics 401",
      platform: "http-endpoint",
      host: FAKE_PHONE_IP,
      apiPort: 8080,
    });
    configStore.addNode({
      id: "phone-inf-401",
      name: "Phone Inf 401",
      platform: "http-endpoint",
      host: FAKE_TABLET_IP,
      apiPort: 8080,
    });

    const now = Date.now();
    // Defense-in-depth: even if a synthetic online engine claims directHttpReachable: true
    // with authRequired: true (non-telemetry), reachableOnly=true MUST exclude it.
    const syntheticInfAuthNode: NodeSnapshot = makeOfflineSnapshot("phone-inf-401", {
      host: FAKE_TABLET_IP,
      status: "online",
      stale: false,
      initializing: false,
      error: null,
      lastSeenTs: now,
      observedAt: now,
      engines: [
        {
          ...telSnap.engines[0],
          id: "phone-inf-401:8080",
          nodeId: "phone-inf-401",
          endpoint: `http://${FAKE_TABLET_IP}:8080`,
          bindAddress: FAKE_TABLET_IP,
          status: "online",
          directHttpReachable: true,
          extra: { authRequired: true, authStatusCode: 401 },
        },
      ],
    });

    const fakeCluster = makeFakeClusterSource([telSnap, syntheticInfAuthNode]);

    const app = express();
    app.use("/api/agent", createAgentApiRouter(fakeCluster, configStore));
    const res = await invokeExpressInMemory(app, "/api/agent/endpoints?reachableOnly=true");
    assert.equal(res.status, 200);
    const body = res.json() as { count: number; endpoints: Array<{ nodeId: string }> };
    assert.equal(body.count, 1);
    assert.equal(body.endpoints[0].nodeId, "phone-metrics-401");
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("P2 #5: explicit port 8188 falls through to OpenAI/engine discovery when ComfyUI fingerprint is absent while preserving ComfyUI fast path", async () => {
  // 1. Non-ComfyUI OpenAI server on explicit port 8188 (via HttpInferenceCollector)
  const pathsSeen: string[] = [];
  const oai8188 = new HttpInferenceCollector(
    makeHttpNodeConfig({ id: "phone-8188", apiPort: 8188 }),
    new EngineProbe(),
    {
      httpGet: async (_h, port, urlPath) => {
        pathsSeen.push(`${port}${urlPath}`);
        if (urlPath === "/system_stats" || urlPath === "/queue") {
          return { status: 404, contentType: "application/json", body: '{"error":"not found"}' };
        }
        if (urlPath === "/v1/models") {
          return {
            status: 200,
            contentType: "application/json",
            body: makeModelsBody("model-on-8188"),
          };
        }
        return null;
      },
    },
  );
  const snap = await oai8188.poll();
  assert.equal(snap.status, "online");
  assert.equal(snap.engines.length, 1);
  assert.equal(snap.engines[0].port, 8188);
  assert.equal(snap.engines[0].backend, "openai-compat");
  assert.equal(snap.engines[0].model, "model-on-8188");
  assert.equal(snap.engines[0].directHttpReachable, true);
  assert.ok(pathsSeen.includes("8188/v1/models"));
  oai8188.dispose();

  // 2. Real ComfyUI on port 8188 still matches ComfyUI and skips /v1/models
  const comfyPaths: string[] = [];
  const comfyProbe = new EngineProbe();
  const comfyEngines = await comfyProbe.probeNodeEngines(
    makeHttpNodeConfig({ id: "comfy-8188", apiPort: 8188, llmPorts: [8188] }),
    FAKE_PHONE_IP,
    [{ port: 8188, bind: FAKE_PHONE_IP, process: "comfyui", pid: 42 }],
    [],
    FAKE_PHONE_IP,
    {
      directHttpGetFn: async (_h, _p, urlPath) => {
        comfyPaths.push(urlPath);
        if (urlPath === "/system_stats") {
          return {
            status: 200,
            contentType: "application/json",
            body: JSON.stringify({ system: { comfyui_version: "0.3.10" }, devices: [] }),
          };
        }
        if (urlPath === "/queue") {
          return {
            status: 200,
            contentType: "application/json",
            body: JSON.stringify({ queue_running: [], queue_pending: [] }),
          };
        }
        return null;
      },
    },
  );
  assert.equal(comfyEngines.length, 1);
  assert.equal(comfyEngines[0].backend, "comfyui");
  assert.equal(comfyPaths.includes("/v1/models"), false);
});

test("Lower #1: IPv6 expanded vs compressed normalization preserves directHttpReachable while rejecting expanded IPv6 loopback", async () => {
  assert.equal(
    canonicalizeReachableHost("2001:0db8:0000:0000:0000:0000:0000:0001"),
    "2001:db8::1",
  );
  assert.equal(
    canonicalizeReachableHost("[2001:DB8::0001]"),
    "2001:db8::1",
  );
  assert.equal(
    canonicalizeReachableHost("0000:0000:0000:0000:0000:0000:0000:0001"),
    "::1",
  );

  // Expanded IPv6 host probed directly against compressed/WHATWG-normalized endpoint URL
  const expandedIpv6 = "2001:0db8:0000:0000:0000:0000:0000:0001";
  const collector = new HttpInferenceCollector(
    makeHttpNodeConfig({ id: "phone-v6", host: expandedIpv6, apiPort: 8080 }),
    new EngineProbe(),
    {
      httpGet: async (_h, _p, urlPath) => {
        if (urlPath === "/v1/models") {
          return { status: 200, contentType: "application/json", body: makeModelsBody("v6-model") };
        }
        return null;
      },
    },
  );
  const v6Snap = await collector.poll();
  assert.equal(v6Snap.status, "online");
  assert.equal(v6Snap.engines.length, 1);
  assert.equal(
    v6Snap.engines[0].directHttpReachable,
    true,
    "Expanded IPv6 directHost must match WHATWG-compressed IPv6 endpoint hostname",
  );
  collector.dispose();

  // Expanded IPv6 loopback MUST remain directHttpReachable: false
  const loopbackV6 = new HttpInferenceCollector(
    makeHttpNodeConfig({
      id: "phone-v6-loopback",
      host: "0000:0000:0000:0000:0000:0000:0000:0001",
      apiPort: 8080,
    }),
    new EngineProbe(),
    {
      httpGet: async (_h, _p, urlPath) => {
        if (urlPath === "/v1/models") {
          return { status: 200, contentType: "application/json", body: makeModelsBody("v6-loop") };
        }
        return null;
      },
    },
  );
  const loopSnap = await loopbackV6.poll();
  assert.equal(loopSnap.status, "online");
  assert.equal(loopSnap.engines[0].directHttpReachable, false);
  loopbackV6.dispose();

  // Mismatched IPv6 endpoint host MUST stay directHttpReachable: false
  const probe = new EngineProbe();
  const mismatch = await probe.probeNodeEngines(
    makeHttpNodeConfig({ id: "v6-mismatch", host: "2001:db8::1", llmPorts: [8080] }),
    "2001:0db8::0001",
    [{ port: 8080, bind: "2001:db8::2", process: null, pid: null }],
    [],
    "2001:db8::2",
    {
      directHttpGetFn: async (_h, _p, urlPath) => {
        if (urlPath === "/v1/models") {
          return { status: 200, contentType: "application/json", body: makeModelsBody("v6-m") };
        }
        return null;
      },
    },
  );
  assert.equal(mismatch.length, 1);
  assert.equal(mismatch[0].directHttpReachable, false);
});

test("Lower #3: runtime GET /AGENTS.md, /llms.txt, and /llms-full.txt document sleepTolerant cleanly", async () => {
  const fakeCluster = makeFakeClusterSource([]);

  const app = express();
  app.use("/", createAgentDiscoveryRouter(fakeCluster, { readAuthRequired: false }));

  for (const route of ["/AGENTS.md", "/llms.txt", "/llms-full.txt"] as const) {
    const res = await invokeExpressInMemory(app, route);
    assert.equal(res.status, 200);
    assert.match(
      res.text,
      /sleepTolerant/,
      `Expected runtime ${route} to document sleepTolerant`,
    );
  }
});
