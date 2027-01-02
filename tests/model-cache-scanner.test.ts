import test from "node:test";
import assert from "node:assert/strict";
import { spawn, type ChildProcess } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import net, { type Socket } from "node:net";
import os from "node:os";
import path from "node:path";
import { PassThrough } from "node:stream";
import { fileURLToPath } from "node:url";
import express from "express";
import type {
  ClusterSnapshot,
  NodeConfig,
  NodeModelInventory,
  NodeSnapshot,
  StorageOverviewResponse,
} from "../shared/types.ts";
import { buildStorageOverview } from "../shared/storage.ts";
import {
  buildAgentModelsResponse,
  buildModelInventoryOverview,
  computeDuplicateCandidates,
  sanitizeAllowedQuantization,
  sanitizePublicServedModel,
} from "../shared/modelInventory.ts";
import {
  buildModelScanScript,
  MODEL_SCAN_MAX_OUTPUT_BYTES,
  ModelCacheScanner,
  parseModelScanIntervalMs,
  parseModelScanOutput,
  wrapPosixShCommand,
  type ModelScanExecFn,
} from "../server/collectors/modelCacheScanner.ts";
import { localExec } from "../server/collectors/ssh.ts";
import {
  ConfigStore,
  ConfigValidationError,
  redactNodeConfig,
} from "../server/config.ts";
import {
  ClusterManager,
  collectorIdentityChanged,
} from "../server/store/clusterManager.ts";
import { DgxCollector, type DgxExecFn } from "../server/collectors/dgxCollector.ts";
import { EngineProbe } from "../server/collectors/engineProbe.ts";
import { createDemoCluster } from "../server/demoFixture.ts";
import {
  createStorageApiHandler,
  createStorageRefreshHandler,
} from "../server/routes/storageApi.ts";
import {
  createAgentApiRouter,
  createAgentDiscoveryRouter,
} from "../server/routes/agentApi.ts";

const GiB = 1024 ** 3;

async function invokeExpress(
  app: express.Express,
  opts: {
    method?: string;
    url: string;
    headers?: Record<string, string>;
    body?: string;
  },
): Promise<{
  status: number;
  headers: Record<string, string>;
  text: string;
  json: () => unknown;
}> {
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
    if (rawBody.length > 0) req.push(buf);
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
      const resHeaders: Record<string, string> = {};
      for (const [k, v] of Object.entries(res.getHeaders())) {
        if (v !== undefined) {
          resHeaders[k.toLowerCase()] = Array.isArray(v)
            ? v.join(", ")
            : String(v);
        }
      }
      resolve({
        status: res.statusCode,
        headers: resHeaders,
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
    )(req, res, (err?: unknown) => {
      if (err) reject(err);
      else {
        res.statusCode = 404;
        res.end("Not Found");
      }
    });
  });
}

function makeNodeConfig(overrides: Partial<NodeConfig> = {}): NodeConfig {
  return {
    id: "spark-1",
    name: "Spark 1",
    platform: "dgx-spark",
    host: "192.0.2.11",
    connection: "ssh",
    enabled: true,
    order: 0,
    ...overrides,
  };
}

function makeNodeSnapshot(overrides: Partial<NodeSnapshot> = {}): NodeSnapshot {
  const now = overrides.observedAt ?? 1_750_000_000_000;
  return {
    id: "spark-1",
    name: "Spark 1",
    platform: "dgx-spark",
    host: "192.0.2.11",
    status: "online",
    role: "standalone",
    peerNodeId: null,
    clusterGroup: null,
    tpSize: null,
    lastSeenTs: now,
    sampleSeq: 1,
    observedAt: now,
    stale: false,
    initializing: false,
    collectorSource: "nvidia-smi",
    pollLatencyMs: 25,
    error: null,
    uptimeSec: 3600,
    staticInfo: {
      hostname: "spark-1",
      os: "Ubuntu 24.04",
      kernel: "6.11.0",
      arch: "aarch64",
      chipLabel: "NVIDIA GB10",
      cpuModel: "Grace",
      cpuCores: 20,
      gpuModel: "NVIDIA GB10",
      driverVersion: "570.0",
      cudaVersion: "12.8",
      lanIp: "192.0.2.11",
      tailscaleIp: null,
      ringIp: null,
      totalMemoryBytes: 128 * GiB,
    },
    gpu: {
      name: "NVIDIA GB10",
      utilPct: 10,
      memUtilPct: 20,
      tempC: 48,
      powerW: 35,
      powerAvgW: 35,
      powerLimitW: 140,
      smClockMhz: 1500,
      maxSmClockMhz: 2400,
      graphicsClockMhz: 1500,
      pstate: "P0",
      throttleReasons: [],
      throttling: false,
      pcie: null,
      vramTotalBytes: 128 * GiB,
      vramUsedBytes: 24 * GiB,
      vramFreeBytes: 104 * GiB,
      processes: [],
    },
    memory: {
      unified: true,
      totalBytes: 128 * GiB,
      availableBytes: 96 * GiB,
      freeBytes: 80 * GiB,
      usedBytes: 32 * GiB,
      gpuUsedBytes: 24 * GiB,
      cpuUsedBytes: 8 * GiB,
      cachedBytes: 4 * GiB,
      buffersBytes: 1 * GiB,
      wiredBytes: null,
      compressedBytes: null,
      swapUsedBytes: 0,
      swapTotalBytes: 8 * GiB,
      pressureLevel: "normal",
    },
    cpu: {
      utilPct: 12,
      cores: 20,
      model: "Grace",
      loadAvg: [0.5, 0.4, 0.3],
      tempC: 45,
      powerW: 15,
    },
    thermals: {
      fans: [],
      sensors: [],
      maxSocTempC: 48,
      maxNicTempC: null,
      maxNvmeTempC: 40,
    },
    storage: [
      {
        mount: "/",
        device: "/dev/nvme0n1p2",
        fsType: "ext4",
        totalBytes: 2000 * GiB,
        usedBytes: 500 * GiB,
        availBytes: 1500 * GiB,
        usedPct: 25,
        scope: "local",
        fsId: "fs-abc123456789",
        poolLabel: null,
      },
    ],
    storageObservation: {
      localObservedAt: now,
      localSeq: 1,
      localStatus: "ok",
      networkObservedAt: now,
      networkSeq: 0,
      networkStatus: "none",
    },
    diskIo: [],
    network: [],
    rdma: [],
    engines: [],
    containers: [],
    listeningPorts: [],
    alerts: [],
    unavailable: [],
    recentHistory: [],
    ...overrides,
  };
}

function makeClusterSnapshot(nodes: NodeSnapshot[], now = 1_750_000_000_000): ClusterSnapshot {
  return {
    version: "0.1.2",
    generatedAt: now,
    pollIntervalMs: 2500,
    summary: {
      nodesOnline: nodes.filter((n) => n.status === "online").length,
      nodesTotal: nodes.length,
      enginesOnline: 0,
      totalDecodeTps: 0,
      totalPrefillTps: 0,
      totalPowerW: 0,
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
    nodes,
    topology: { links: [], tpGroups: [] },
    alerts: [],
    tokenTotals: [],
    activity: [],
  };
}

// ---------------------------------------------------------------------------
// 1. Strict opt-in (scanModelCaches default false) & HTTP-only unsupported
// ---------------------------------------------------------------------------

test("ModelCacheScanner strictly skips nodes with scanModelCaches !== true and marks HTTP-only nodes unsupported with zero commands", async () => {
  let execCalls = 0;
  const execFn: ModelScanExecFn = async () => {
    execCalls += 1;
    return { stdout: "", stderr: "", durationMs: 5 };
  };

  const scanner = new ModelCacheScanner({ execFn });
  const nodes: NodeConfig[] = [
    makeNodeConfig({ id: "spark-default" }),
    makeNodeConfig({ id: "spark-false", scanModelCaches: false }),
    makeNodeConfig({
      id: "luce-http",
      platform: "lucebox",
      host: "192.0.2.50",
      connection: "http",
      scanModelCaches: true,
    }),
    makeNodeConfig({
      id: "http-ep",
      platform: "http-endpoint",
      host: "192.0.2.51",
      connection: "http",
      scanModelCaches: true,
    }),
  ];

  scanner.syncNodes(nodes);
  assert.equal((await scanner.scanNodeNow("spark-default"))?.status, "disabled");
  assert.equal((await scanner.scanNodeNow("spark-false"))?.status, "disabled");
  assert.equal((await scanner.scanNodeNow("luce-http"))?.status, "unsupported");
  assert.equal((await scanner.scanNodeNow("http-ep"))?.status, "unsupported");

  const refresh = scanner.triggerManualRefresh({
    onlineNodeIds: new Set(nodes.map((n) => n.id)),
  });
  assert.deepEqual(refresh.triggeredNodes, []);
  assert.equal(execCalls, 0);

  scanner.dispose();
});

// ---------------------------------------------------------------------------
// 2. Whole-node budgets, truncation, concurrency cap, and orphan-only-on-complete
// ---------------------------------------------------------------------------

test("ModelCacheScanner enforces whole-node output budget (<4 MiB), global concurrency cap (2), and nulls orphanBlobCandidateBytes on truncation", async () => {
  const validShaA = "a".repeat(64);
  const validShaB = "b".repeat(64);
  const manifestJson = JSON.stringify({
    layers: [
      {
        mediaType: "application/vnd.ollama.image.model",
        digest: `sha256:${validShaA}`,
        size: 1000,
      },
    ],
  });

  // 2a. Script-reported truncation forces truncated=true & orphanBlobCandidateBytes=null
  const truncOut = [
    "ROOT_SCANNED\tr1\tollama\tollama",
    `OLLAMA_BLOB\tr1\tollama\tsha256-${validShaA}\t1:10\t1000\t1024`,
    `OLLAMA_BLOB\tr1\tollama\tsha256-${validShaB}\t1:11\t5000\t5120`,
    `OLLAMA_MANIFEST\tr1\tollama\tregistry.ollama.ai/library/qwen3/8b\t${manifestJson}`,
    "BUDGET_TRUNCATED\tentries",
  ].join("\n");

  const parsedTrunc = parseModelScanOutput(truncOut, makeNodeConfig(), {
    scannedAt: 1_750_000_000_000,
  });
  assert.equal(parsedTrunc.truncated, true);
  assert.equal(parsedTrunc.status, "truncated");
  assert.equal(parsedTrunc.orphanBlobCandidateBytes, null);

  // Same output WITHOUT truncation reports exact orphanBlobCandidateBytes = 5000
  const okOut = truncOut.replace("\nBUDGET_TRUNCATED\tentries", "");
  const parsedOk = parseModelScanOutput(okOut, makeNodeConfig(), {
    scannedAt: 1_750_000_000_000,
  });
  assert.equal(parsedOk.truncated, false);
  assert.equal(parsedOk.status, "ok");
  assert.equal(parsedOk.orphanBlobCandidateBytes, 5000);

  // 2b. Output exceeding MODEL_SCAN_MAX_OUTPUT_BYTES (< 4 MiB) is truncated in scanner
  assert.ok(MODEL_SCAN_MAX_OUTPUT_BYTES < 4 * 1024 * 1024);
  const oversized =
    okOut + "\n" + "DIR_FILE\tr2\tcustom\tcustom-1\tpad.gguf\t1:99\t10\t512\n".repeat(40_000);
  assert.ok(Buffer.byteLength(oversized, "utf8") > MODEL_SCAN_MAX_OUTPUT_BYTES);

  let inFlight = 0;
  let maxObservedConcurrent = 0;
  let sawOptionalChannel = true;

  const execFn: ModelScanExecFn = async (node, _script, _timeoutMs, opts) => {
    if (opts.channel !== "optional") sawOptionalChannel = false;
    inFlight += 1;
    maxObservedConcurrent = Math.max(maxObservedConcurrent, inFlight);
    await new Promise((r) => setTimeout(r, 25));
    inFlight -= 1;
    return {
      stdout: node.id === "spark-1" ? oversized : okOut,
      stderr: "",
      durationMs: 25,
    };
  };

  const scanner = new ModelCacheScanner({ execFn, maxConcurrent: 2 });
  scanner.syncNodes([
    makeNodeConfig({ id: "spark-1", scanModelCaches: true }),
    makeNodeConfig({ id: "spark-2", scanModelCaches: true }),
    makeNodeConfig({ id: "spark-3", scanModelCaches: true }),
    makeNodeConfig({ id: "spark-4", scanModelCaches: true }),
  ]);

  const results = await Promise.all([
    scanner.scanNodeNow("spark-1"),
    scanner.scanNodeNow("spark-2"),
    scanner.scanNodeNow("spark-3"),
    scanner.scanNodeNow("spark-4"),
  ]);

  assert.equal(sawOptionalChannel, true);
  assert.ok(
    maxObservedConcurrent <= 2,
    `Expected <= 2 concurrent scans, observed ${maxObservedConcurrent}`,
  );
  assert.equal(results[0]?.truncated, true);
  assert.equal(results[0]?.status, "truncated");
  assert.equal(results[0]?.orphanBlobCandidateBytes, null);
  assert.equal(results[1]?.status, "ok");
  assert.equal(results[1]?.orphanBlobCandidateBytes, 5000);

  // Interval parser clamping (2m..15m)
  assert.equal(parseModelScanIntervalMs(undefined), 300_000);
  assert.equal(parseModelScanIntervalMs("1000"), 120_000);
  assert.equal(parseModelScanIntervalMs("99999999"), 900_000);
  assert.equal(parseModelScanIntervalMs("420000"), 420_000);

  scanner.dispose();
});

// ---------------------------------------------------------------------------
// 3. Immediate invalidation (mid-scan opt-out, modelDirs edit, target swap, dispose)
// ---------------------------------------------------------------------------

test("Mid-scan opt-out, modelDirs edit, target swap, and dispose immediately abort and block late publication", async () => {
  const resolvers: Array<{
    nodeId: string;
    signal: AbortSignal;
    resolve: (v: { stdout: string; stderr: string; durationMs: number }) => void;
  }> = [];

  const execFn: ModelScanExecFn = (node, _script, _timeoutMs, opts) =>
    new Promise((resolve) => {
      resolvers.push({ nodeId: node.id, signal: opts.signal, resolve });
    });

  const scanner = new ModelCacheScanner({ execFn });
  const baseNode = makeNodeConfig({
    id: "spark-1",
    host: "192.0.2.11",
    scanModelCaches: true,
    modelDirs: ["/mnt/models"],
  });
  scanner.syncNodes([baseNode]);

  // 3a. Mid-scan opt-out (`scanModelCaches: false`)
  const p1 = scanner.scanNodeNow("spark-1");
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(resolvers.length, 1);
  assert.equal(resolvers[0].signal.aborted, false);

  scanner.syncNodes([{ ...baseNode, scanModelCaches: false }]);
  assert.equal(resolvers[0].signal.aborted, true);
  assert.equal(scanner.getNodeInventory("spark-1")?.status, "disabled");

  // Even if late callback resolves with model data, it MUST NOT publish!
  resolvers[0].resolve({
    stdout:
      "ROOT_SCANNED\tcustom\tcustom-1\nDIR_FILE\tcustom\tcustom-1\tsecret.gguf\t1:5\t1000\t1024\n",
    stderr: "",
    durationMs: 50,
  });
  await p1;
  assert.equal(scanner.getNodeInventory("spark-1")?.status, "disabled");
  assert.equal(scanner.getNodeInventory("spark-1")?.models, null);

  // 3b. Mid-scan modelDirs edit discards old scan and blocks late publication
  scanner.syncNodes([baseNode]);
  const p2 = scanner.scanNodeNow("spark-1");
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(resolvers.length, 2);
  scanner.syncNodes([{ ...baseNode, modelDirs: ["/mnt/other-models"] }]);
  assert.equal(resolvers[1].signal.aborted, true);
  resolvers[1].resolve({
    stdout:
      "ROOT_SCANNED\tcustom\tcustom-1\nDIR_FILE\tcustom\tcustom-1\tstale.gguf\t1:6\t1000\t1024\n",
    stderr: "",
    durationMs: 50,
  });
  await p2;
  assert.equal(scanner.getNodeInventory("spark-1"), null);

  // 3c. Mid-scan target swap (`host` changed) immediately aborts & discards
  const p3 = scanner.scanNodeNow("spark-1");
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(resolvers.length, 3);
  scanner.syncNodes([
    { ...baseNode, host: "192.0.2.99", modelDirs: ["/mnt/other-models"] },
  ]);
  assert.equal(resolvers[2].signal.aborted, true);
  resolvers[2].resolve({
    stdout:
      "ROOT_SCANNED\tcustom\tcustom-1\nDIR_FILE\tcustom\tcustom-1\toldhost.gguf\t1:7\t1000\t1024\n",
    stderr: "",
    durationMs: 50,
  });
  await p3;
  assert.equal(scanner.getNodeInventory("spark-1"), null);

  // 3d. dispose() aborts in-flight and prevents late publication
  const p4 = scanner.scanNodeNow("spark-1");
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(resolvers.length, 4);
  scanner.dispose();
  assert.equal(resolvers[3].signal.aborted, true);
  resolvers[3].resolve({
    stdout:
      "ROOT_SCANNED\tcustom\tcustom-1\nDIR_FILE\tcustom\tcustom-1\tpostdispose.gguf\t1:8\t1000\t1024\n",
    stderr: "",
    durationMs: 50,
  });
  await p4;
  assert.equal(scanner.getNodeInventory("spark-1"), null);

  // 3e. collectorIdentityChanged does NOT reset hardware collectors on scanModelCaches / modelDirs edits
  assert.equal(
    collectorIdentityChanged(
      baseNode,
      { ...baseNode, scanModelCaches: false, modelDirs: ["/mnt/new"] },
    ),
    false,
  );
});

// ---------------------------------------------------------------------------
// 4. AppConfig persistence (0600), validation, and preservation across mutations
// ---------------------------------------------------------------------------

test("ConfigStore validates modelDirs/scanModelCaches, persists 0600, and preserves them across all node & power-meter mutations", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-modelcfg-"));
  const nodesFile = path.join(tmpDir, "nodes.json");
  try {
    const store = new ConfigStore({ filePath: nodesFile });

    // Add node with scanModelCaches + modelDirs (dedupes & trims trailing slash)
    const added = store.addNode({
      id: "spark-1",
      name: "Spark 1",
      platform: "dgx-spark",
      host: "192.0.2.11",
      connection: "ssh",
      scanModelCaches: true,
      modelDirs: ["/mnt/models/", "/mnt/models", "/var/cache/llm"],
    });
    assert.equal(added.scanModelCaches, true);
    assert.deepEqual(added.modelDirs, ["/mnt/models", "/var/cache/llm"]);

    const added2 = store.addNode({
      id: "spark-2",
      name: "Spark 2",
      platform: "dgx-spark",
      host: "192.0.2.12",
      connection: "ssh",
    });
    assert.equal(added2.scanModelCaches, undefined);
    assert.equal(added2.modelDirs, undefined);

    // File permissions must be 0600
    const mode = fs.statSync(nodesFile).mode & 0o777;
    assert.equal(mode, 0o600);

    // Unrelated updateNode preserves scanModelCaches & modelDirs
    const updated = store.updateNode("spark-1", {
      name: "Spark 1 Renamed",
      tags: ["gpu"],
    });
    assert.equal(updated.scanModelCaches, true);
    assert.deepEqual(updated.modelDirs, ["/mnt/models", "/var/cache/llm"]);

    // reorderNodes preserves scanModelCaches & modelDirs
    store.reorderNodes(["spark-2", "spark-1"]);
    const afterReorder = store.getNodes().find((n) => n.id === "spark-1")!;
    assert.equal(afterReorder.scanModelCaches, true);
    assert.deepEqual(afterReorder.modelDirs, ["/mnt/models", "/var/cache/llm"]);

    // Power meter add / update / delete preserve scanModelCaches & modelDirs
    store.addPowerMeter({
      id: "plug-1",
      name: "Lab Plug",
      type: "shelly-gen2",
      host: "192.0.2.40",
      nodeIds: ["spark-1"],
      enabled: true,
    });
    store.updatePowerMeter("plug-1", { name: "Lab Plug Updated" });
    store.deletePowerMeter("plug-1");

    // Reload from disk preserves everything cleanly
    const reloaded = new ConfigStore({ filePath: nodesFile });
    const reloadedNode = reloaded.getNodes().find((n) => n.id === "spark-1")!;
    assert.equal(reloadedNode.scanModelCaches, true);
    assert.deepEqual(reloadedNode.modelDirs, ["/mnt/models", "/var/cache/llm"]);

    // Admin redacted config preserves scanModelCaches boolean while stripping apiKey
    const redacted = redactNodeConfig(reloadedNode);
    assert.equal(redacted.scanModelCaches, true);
    assert.equal(redacted.hasApiKey, false);

    // Explicit opt-out removes scanModelCaches cleanly
    const optedOut = reloaded.updateNode("spark-1", {
      scanModelCaches: false,
      modelDirs: [],
    });
    assert.equal(optedOut.scanModelCaches, undefined);
    assert.equal(optedOut.modelDirs, undefined);

    // Validation rejections
    const badInputs: Array<{ label: string; patch: Record<string, unknown> }> = [
      { label: "non-boolean scanModelCaches", patch: { scanModelCaches: "yes" } },
      { label: "relative path", patch: { modelDirs: ["models/gguf"] } },
      { label: "traversal ..", patch: { modelDirs: ["/mnt/models/../etc"] } },
      { label: "dot segment /./", patch: { modelDirs: ["/mnt/./models"] } },
      { label: "trailing dot /.", patch: { modelDirs: ["/mnt/models/."] } },
      { label: "shell backtick", patch: { modelDirs: ["/mnt/`id`"] } },
      { label: "shell dollar", patch: { modelDirs: ["/mnt/$HOME"] } },
      { label: "shell semicolon", patch: { modelDirs: ["/mnt/a;rm -rf /"] } },
      { label: "shell pipe", patch: { modelDirs: ["/mnt/a|cat"] } },
      { label: "shell ampersand", patch: { modelDirs: ["/mnt/a&id"] } },
      { label: "shell redirect", patch: { modelDirs: ["/mnt/a>out"] } },
      { label: "newline", patch: { modelDirs: ["/mnt/a\nb"] } },
      { label: "NUL char", patch: { modelDirs: ["/mnt/a\x00b"] } },
      { label: "whitespace-only", patch: { modelDirs: ["   "] } },
      { label: "root slash /", patch: { modelDirs: ["/"] } },
      { label: "glob star *", patch: { modelDirs: ["/mnt/models/*"] } },
      { label: "glob question ?", patch: { modelDirs: ["/mnt/models/?"] } },
      { label: "glob brackets []", patch: { modelDirs: ["/mnt/models/[a]"] } },
      { label: "tilde ~", patch: { modelDirs: ["/~models"] } },
      { label: "too long > 256", patch: { modelDirs: ["/" + "a".repeat(260)] } },
      {
        label: "exceeds 16 paths",
        patch: {
          modelDirs: Array.from({ length: 17 }, (_, i) => `/mnt/dir-${i}`),
        },
      },
    ];
    for (const tc of badInputs) {
      assert.throws(
        () => reloaded.updateNode("spark-1", tc.patch),
        ConfigValidationError,
        `Expected ConfigValidationError for ${tc.label}`,
      );
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 5. Cache-accurate scanning: HF symlink dedup, .incomplete, Ollama system path,
//    LM Studio / MLX non-double-counting, arbitrary safetensors != MLX,
//    and real POSIX sh script execution on a temp local fixture!
// ---------------------------------------------------------------------------

test("parseModelScanOutput handles HF symlink dedup + escape rejection + .incomplete, Ollama /usr/share + orphans, arbitrary safetensors vs MLX, and network root skips", () => {
  const blobSha1 = "1".repeat(64);
  const blobSha2 = "2".repeat(64);
  const blobSha3 = "3".repeat(64);
  const revHex = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2";
  const olShaModel = "4".repeat(64);
  const olShaCfg = "5".repeat(64);
  const olShaOrphan = "6".repeat(64);

  const olManifest = JSON.stringify({
    config: { digest: `sha256:${olShaCfg}`, size: 512 },
    layers: [
      {
        mediaType: "application/vnd.ollama.image.model",
        digest: `sha256:${olShaModel}`,
        size: 18_000,
      },
    ],
  });

  const stdout = [
    // Network root skipped safely
    "ROOT_SKIP_UNSAFE\tcustom\tcustom-1\tnon-local-fs",
    // HF cache with symlink dedup, escaping symlink rejected, .incomplete tracked separately, MLX config.json
    "ROOT_SCANNED\tr1\thf-cache\thf-cache",
    `HF_BLOB\tr1\thf-cache\tmodels--mlx-community--Qwen3-32B-4bit\t${blobSha1}\t10:1\t10000\t12288\t0`,
    `HF_BLOB\tr1\thf-cache\tmodels--mlx-community--Qwen3-32B-4bit\t${blobSha2}\t10:2\t8000\t8192\t0`,
    `HF_BLOB\tr1\thf-cache\tmodels--mlx-community--Qwen3-32B-4bit\t${blobSha3}.incomplete\t10:3\t2500\t4096\t1`,
    `HF_REF\tr1\thf-cache\tmodels--mlx-community--Qwen3-32B-4bit\t${revHex}`,
    // Two snapshot symlinks pointing to same blob + malicious escaping symlink
    `HF_SNAP_FILE\tr1\thf-cache\tmodels--mlx-community--Qwen3-32B-4bit\t${revHex}\tmodel-00001-of-00002.safetensors\tlink\t../../blobs/${blobSha1}\t0:0\t0\t-1`,
    `HF_SNAP_FILE\tr1\thf-cache\tmodels--mlx-community--Qwen3-32B-4bit\t${revHex}\tmodel-00002-of-00002.safetensors\tlink\t../../blobs/${blobSha2}\t0:0\t0\t-1`,
    `HF_SNAP_FILE\tr1\thf-cache\tmodels--mlx-community--Qwen3-32B-4bit\t${revHex}\talias.safetensors\tlink\t../../blobs/${blobSha1}\t0:0\t0\t-1`,
    `HF_SNAP_FILE\tr1\thf-cache\tmodels--mlx-community--Qwen3-32B-4bit\t${revHex}\tevil.gguf\tlink\t../../../../etc/passwd\t0:0\t0\t-1`,
    `HF_CONFIG\tr1\thf-cache\tmodels--mlx-community--Qwen3-32B-4bit\t{"model_type":"qwen3","quantization":{"group_size":64,"bits":4}}`,
    // Ollama system root (/usr/share/ollama/.ollama/models)
    "ROOT_SCANNED\tr2\tollama\tollama-system",
    `OLLAMA_BLOB\tr2\tollama-system\tsha256-${olShaCfg}\t10:20\t512\t4096`,
    `OLLAMA_BLOB\tr2\tollama-system\tsha256-${olShaModel}\t10:21\t18000\t20480`,
    `OLLAMA_BLOB\tr2\tollama-system\tsha256-${olShaOrphan}\t10:22\t7777\t8192`,
    `OLLAMA_MANIFEST\tr2\tollama-system\tregistry.ollama.ai/library/llama3.3/70b\t${olManifest}`,
    // Custom directory: arbitrary *.safetensors WITHOUT MLX evidence MUST stay "safetensors" AND emit opaque custom-model ID!
    "ROOT_SCANNED\tr3\tcustom\tcustom-2",
    "DIR_FILE\tr3\tcustom\tcustom-2\tplain-hf-weights/model-00001-of-00002.safetensors\t10:30\t5000\t8192",
    "DIR_FILE\tr3\tcustom\tcustom-2\tplain-hf-weights/model-00002-of-00002.safetensors\t10:31\t5000\t8192",
    `DIR_CONFIG\tr3\tcustom\tcustom-2\tplain-hf-weights\t{"model_type":"llama","architectures":["LlamaForCausalLM"]}`,
  ].join("\n");

  const inv = parseModelScanOutput(stdout, makeNodeConfig({ id: "spark-1" }), {
    scannedAt: 1_750_000_000_000,
  });

  assert.equal(inv.status, "ok");
  assert.equal(inv.rootsScanned, 3);
  assert.equal(inv.rootsSkippedUnsafe, 1);
  assert.equal(inv.incompleteBytes, 2500);
  assert.equal(inv.orphanBlobCandidateBytes, 7777);
  assert.ok(inv.models);
  assert.equal(inv.models.length, 3);

  const hfEntry = inv.models.find(
    (m) => m.modelId === "mlx-community/Qwen3-32B-4bit",
  );
  assert.ok(hfEntry);
  assert.equal(hfEntry.format, "mlx");
  assert.equal(hfEntry.quantization, "4bit");
  assert.equal(hfEntry.logicalBytes, 18_000); // 10000 + 8000, ZERO symlink double-counting!
  assert.equal(hfEntry.incompleteBytes, 2500);
  assert.equal(hfEntry.complete, false); // has incomplete blob
  assert.equal(hfEntry.revision, revHex);

  const olEntry = inv.models.find((m) => m.modelId === "llama3.3:70b");
  assert.ok(olEntry);
  assert.equal(olEntry.format, "ollama");
  assert.equal(olEntry.rootLabel, "ollama-system");
  assert.equal(olEntry.logicalBytes, 18_512);
  assert.equal(olEntry.contentDigest, `sha256:${olShaModel}`);
  assert.equal(olEntry.complete, true);

  const plainSf = inv.models.find((m) => m.rootLabel === "custom-2");
  assert.ok(plainSf);
  assert.equal(plainSf.format, "safetensors"); // NOT assumed MLX!
  assert.equal(plainSf.shardCount, 2);
  assert.equal(plainSf.logicalBytes, 10_000);
  assert.match(plainSf.modelId, /^custom-model:[0-9a-f]{12}$/); // P0 #3 opaque custom ID!
  assert.equal(plainSf.displayName.includes("plain-hf-weights"), false);
});

test("Generated POSIX sh script runs cleanly under /bin/sh on a local fixture without Python/jq/GNU assumptions or raw home path leaks", async () => {
  const tmpHome = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-scan-home-"));
  const customDir = path.join(tmpHome, "custom-models");
  try {
    // 1. Build HF cache fixture with blob + snapshot symlink + .incomplete + config.json
    const hfRepo = path.join(
      tmpHome,
      ".cache",
      "huggingface",
      "hub",
      "models--mlx-community--Test-4B-4bit",
    );
    const rev = "1234567890abcdef1234567890abcdef12345678";
    const blobHash = "a".repeat(64);
    fs.mkdirSync(path.join(hfRepo, "blobs"), { recursive: true });
    fs.mkdirSync(path.join(hfRepo, "refs"), { recursive: true });
    fs.mkdirSync(path.join(hfRepo, "snapshots", rev), { recursive: true });
    fs.writeFileSync(path.join(hfRepo, "blobs", blobHash), Buffer.alloc(4096, 1));
    fs.writeFileSync(
      path.join(hfRepo, "blobs", `${"b".repeat(64)}.incomplete`),
      Buffer.alloc(512, 2),
    );
    const cfgBlob = "c".repeat(64);
    fs.writeFileSync(
      path.join(hfRepo, "blobs", cfgBlob),
      JSON.stringify({ model_type: "qwen3", quantization: { bits: 4, group_size: 64 } }),
    );
    fs.writeFileSync(path.join(hfRepo, "refs", "main"), `${rev}\n`);
    fs.symlinkSync(
      `../../blobs/${blobHash}`,
      path.join(hfRepo, "snapshots", rev, "model.safetensors"),
    );
    fs.symlinkSync(
      `../../blobs/${cfgBlob}`,
      path.join(hfRepo, "snapshots", rev, "config.json"),
    );

    // 2. Build custom GGUF dir with sharded GGUF + mmproj
    fs.mkdirSync(customDir, { recursive: true });
    fs.writeFileSync(
      path.join(customDir, "Qwen3-8B-Q4_K_M-00001-of-00002.gguf"),
      Buffer.alloc(2048, 3),
    );
    fs.writeFileSync(
      path.join(customDir, "Qwen3-8B-Q4_K_M-00002-of-00002.gguf"),
      Buffer.alloc(1024, 4),
    );
    fs.writeFileSync(
      path.join(customDir, "mmproj-Qwen3-VL-F16.gguf"),
      Buffer.alloc(512, 5),
    );

    const scriptBody = buildModelScanScript({
      platform: process.platform === "darwin" ? "apple-silicon" : "dgx-spark",
      modelDirs: [customDir],
    });
    // Ensure script contains zero Python/jq/GNU-timeout assumptions
    assert.equal(/\bpython3?\b|\bjq\b|\btimeout\b/.test(scriptBody), false);

    // Run inside isolated HOME so we never touch the host user's real home dir!
    const wrappedScript = `export HOME='${tmpHome.replace(/'/g, `'\\''`)}'\nunset HF_HOME HF_HUB_CACHE OLLAMA_MODELS\n${scriptBody}`;
    const res = await localExec(wrappedScript, 10_000, "Local fixture model scan");

    // Raw tmpHome / customDir absolute path MUST NOT appear anywhere in stdout!
    assert.equal(res.stdout.includes(tmpHome), false);
    assert.equal(res.stdout.includes(customDir), false);

    const inv = parseModelScanOutput(res.stdout, makeNodeConfig({ id: "local-test" }));
    assert.equal(inv.status, "ok");
    assert.ok(inv.rootsScanned >= 2);
    assert.ok(inv.models && inv.models.length >= 3);

    const hf = inv.models.find((m) => m.modelId === "mlx-community/Test-4B-4bit");
    assert.ok(hf);
    assert.equal(hf.format, "mlx");
    assert.equal(hf.quantization, "4bit");
    assert.equal(hf.incompleteBytes, 512);

    // Custom dir GGUFs emit opaque IDs (`custom-gguf:<hash>`) while preserving shardCount, quant, aux, bytes
    const gguf = inv.models.find(
      (m) => m.rootLabel === "custom-1" && m.format === "gguf" && !m.auxiliary,
    );
    assert.ok(gguf);
    assert.match(gguf.modelId, /^custom-gguf:[0-9a-f]{12}$/);
    assert.equal(gguf.quantization, "Q4_K_M");
    assert.equal(gguf.shardCount, 2);
    assert.equal(gguf.complete, true);
    assert.equal(gguf.logicalBytes, 3072);

    const aux = inv.models.find(
      (m) => m.rootLabel === "custom-1" && m.auxiliary === true,
    );
    assert.ok(aux);
    assert.match(aux.modelId, /^custom-gguf:[0-9a-f]{12}$/);
    assert.equal(aux.auxiliary, true);

    // 3. Verify symlink-to-NAS root rejection in real POSIX sh script via shadowed df
    const fakeBinDir = path.join(tmpHome, "fakebin");
    const fakeNasTarget = path.join(tmpHome, "nas-export");
    const symlinkToNas = path.join(tmpHome, "symlink-to-nas");
    fs.mkdirSync(fakeBinDir, { recursive: true });
    fs.mkdirSync(fakeNasTarget, { recursive: true });
    fs.writeFileSync(
      path.join(fakeNasTarget, "should-never-be-scanned.gguf"),
      Buffer.alloc(1024, 9),
    );
    fs.symlinkSync(fakeNasTarget, symlinkToNas);
    fs.writeFileSync(
      path.join(fakeBinDir, "df"),
      [
        "#!/bin/sh",
        'case "$*" in',
        `  *"${fakeNasTarget}"*)`,
        '    printf "Filesystem Type 1024-blocks Used Available Capacity Mounted on\\n"',
        '    printf "192.0.2.50:/export nfs4 1000000 100000 900000 10%% /mnt/nas\\n"',
        "    exit 0 ;;",
        "esac",
        'exec /bin/df "$@"',
      ].join("\n"),
      { mode: 0o755 },
    );

    const nasScriptBody = buildModelScanScript({
      platform: "dgx-spark",
      modelDirs: [symlinkToNas, customDir],
    });
    const nasWrapped = `export PATH='${fakeBinDir.replace(/'/g, `'\\''`)}':"$PATH"\nexport HOME='${tmpHome.replace(/'/g, `'\\''`)}'\nunset HF_HOME HF_HUB_CACHE OLLAMA_MODELS\n${nasScriptBody}`;
    const nasRes = await localExec(nasWrapped, 10_000, "NAS symlink rejection test");
    assert.equal(nasRes.stdout.includes("should-never-be-scanned"), false);
    const nasInv = parseModelScanOutput(nasRes.stdout, makeNodeConfig({ id: "nas-test" }));
    assert.equal(nasInv.rootsSkippedUnsafe, 1);
    assert.ok(nasInv.rootsScanned >= 1);
  } finally {
    fs.rmSync(tmpHome, { recursive: true, force: true });
  }
});

test("ClusterManager wires ModelCacheScanner cleanly and invalidates on opt-out without resetting hardware collectors", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-cm-model-"));
  const nodesFile = path.join(tmpDir, "nodes.json");
  try {
    const configStore = new ConfigStore({ filePath: nodesFile });
    configStore.addNode({
      id: "spark-1",
      name: "Spark 1",
      platform: "dgx-spark",
      host: "192.0.2.11",
      connection: "ssh",
      scanModelCaches: true,
    });

    const cm = new ClusterManager(configStore, {
      modelScanExecFn: async () => ({
        stdout: [
          "ROOT_SCANNED\tr1\tlmstudio\tlmstudio",
          "DIR_FILE\tr1\tlmstudio\tlmstudio\tQwen3-14B-Q4_K_M.gguf\t1:77\t8000000000\t8000000000",
        ].join("\n"),
        stderr: "",
        durationMs: 5,
      }),
    });

    try {
      const scanned = await cm.scanNodeModelCachesNow("spark-1");
      assert.equal(scanned?.status, "ok");
      assert.equal(scanned?.models?.length, 1);
      assert.equal(cm.getModelInventories().get("spark-1")?.models?.length, 1);

      // Opt-out via ConfigStore + syncCollectors immediately clears inventory
      configStore.updateNode("spark-1", { scanModelCaches: false });
      cm.syncCollectors();
      assert.equal(cm.getModelInventories().get("spark-1")?.status, "disabled");
      assert.equal(cm.getModelInventories().get("spark-1")?.models, null);
    } finally {
      await cm.dispose();
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 9. Verifier P0/P1 regression tests (all 8 findings from #106)
// ---------------------------------------------------------------------------

test("P0-1: In-flight DgxCollector hardware poll completes & publishes across mid-poll scanModelCaches/modelDirs updateConfig()", async () => {
  let resolveFast!: (v: { stdout: string; stderr: string; durationMs: number }) => void;
  const execFn: DgxExecFn = (script) => {
    if (script.includes("===MEMINFO===")) {
      return new Promise((resolve) => {
        resolveFast = resolve;
      });
    }
    return Promise.resolve({ stdout: "", stderr: "", durationMs: 1 });
  };

  const baseCfg = makeNodeConfig({ id: "spark-hw", scanModelCaches: false });
  const probe = new EngineProbe();
  const collector = new DgxCollector(baseCfg, probe, execFn);
  try {
    const pollPromise = collector.poll();
    await new Promise((r) => setTimeout(r, 10));
    assert.ok(resolveFast, "Expected in-flight hardware fast poll");

    // Toggle scanModelCaches + modelDirs mid-poll: MUST NOT bump configGen or drop the poll!
    collector.updateConfig({
      ...baseCfg,
      scanModelCaches: true,
      modelDirs: ["/mnt/models"],
    });

    resolveFast({
      stdout: [
        "===HOSTNAME===",
        "spark-hw",
        "===MEMINFO===",
        "MemTotal:       134217728 kB",
        "MemAvailable:   100000000 kB",
        "MemFree:        90000000 kB",
      ].join("\n"),
      stderr: "",
      durationMs: 12,
    });

    const snap = await pollPromise;
    assert.equal(snap.status, "online");
    assert.equal(snap.sampleSeq, 1);
    assert.equal(snap.memory?.totalBytes, 134_217_728 * 1024);
  } finally {
    collector.dispose();
  }
});

test("P0-2..P0-5 & P1-6..P1-8: verifier regressions (glob-safe filenames, fail-closed df, nested roots, Ollama partial, HF regular files, truncated non-verified, empty online set, sidecars)", async () => {
  // 1. Real /bin/sh tests: glob-like filename Model-[Q4_K_M].gguf, unrelated.bin filtered out,
  //    nested overlapping root not double-counted, and fail-closed df -> ROOT_SKIP_UNSAFE
  const tmpHome = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-verif-"));
  const customDir = path.join(tmpHome, "custom-models");
  const deepDir = path.join(customDir, "a", "b", "c");
  const fakeBinDir = path.join(tmpHome, "faildf-bin");
  try {
    fs.mkdirSync(deepDir, { recursive: true });
    fs.writeFileSync(
      path.join(deepDir, "Model-[Q4_K_M].gguf"),
      Buffer.alloc(2048, 1),
    );
    // Unrelated arbitrary .bin/.pt files must be ignored
    fs.writeFileSync(path.join(customDir, "random_firmware.bin"), Buffer.alloc(1024, 2));
    fs.writeFileSync(path.join(customDir, "scratch.pt"), Buffer.alloc(1024, 2));

    // HF cache inside tmpHome/.cache/huggingface/hub + overlapping parent tmpHome/.cache/huggingface
    const hfHub = path.join(tmpHome, ".cache", "huggingface", "hub");
    const hfRepo = path.join(hfHub, "models--org--RegularSnap");
    const rev = "abcdef1234567890abcdef1234567890abcdef12";
    fs.mkdirSync(path.join(hfRepo, "refs"), { recursive: true });
    fs.mkdirSync(path.join(hfRepo, "snapshots", rev), { recursive: true });
    fs.writeFileSync(path.join(hfRepo, "refs", "main"), `${rev}\n`);
    // Regular non-symlink snapshot file (HF_HUB_DISABLE_SYMLINKS=1)
    fs.writeFileSync(
      path.join(hfRepo, "snapshots", rev, "model.safetensors"),
      Buffer.alloc(4096, 3),
    );

    // Ollama root with symlinked manifest -> MUST emit OLLAMA_PARTIAL and force orphan=null
    const olRoot = path.join(tmpHome, ".ollama", "models");
    const olSha = "a".repeat(64);
    fs.mkdirSync(path.join(olRoot, "blobs"), { recursive: true });
    fs.mkdirSync(path.join(olRoot, "manifests", "registry.ollama.ai", "library", "m"), {
      recursive: true,
    });
    fs.writeFileSync(path.join(olRoot, "blobs", `sha256-${olSha}`), Buffer.alloc(2048, 4));
    fs.symlinkSync(
      "/nonexistent/target",
      path.join(olRoot, "manifests", "registry.ollama.ai", "library", "m", "latest"),
    );

    const script = buildModelScanScript({
      platform: process.platform === "darwin" ? "apple-silicon" : "dgx-spark",
      modelDirs: [customDir, path.join(tmpHome, ".cache", "huggingface")],
    });
    const wrapped = `export HOME='${tmpHome.replace(/'/g, `'\\''`)}'\nunset HF_HOME HF_HUB_CACHE OLLAMA_MODELS\n${script}`;
    const res = await localExec(wrapped, 10_000, "Verifier regression local scan");
    const inv = parseModelScanOutput(res.stdout, makeNodeConfig({ id: "verif-1" }));

    assert.equal(inv.status, "partial"); // Ollama symlinked manifest -> partial!
    assert.equal(inv.orphanBlobCandidateBytes, null); // Strictly null on partial Ollama scan!
    assert.ok(inv.models);

    // Glob-bracket filename parsed intact without glob crash, emitting opaque custom-gguf ID
    const bracketModel = inv.models.find(
      (m) => m.rootLabel === "custom-1" && m.format === "gguf",
    );
    assert.ok(bracketModel, "Expected Model-[Q4_K_M].gguf parsed without glob expansion");
    assert.match(bracketModel.modelId, /^custom-gguf:[0-9a-f]{12}$/);
    assert.equal(bracketModel.shardCount, 1);
    assert.equal(bracketModel.logicalBytes, 2048);

    // Unrelated .bin/.pt ignored
    assert.equal(
      inv.models.some((m) => m.modelId.includes("random_firmware") || m.modelId.includes("scratch")),
      false,
    );

    // Regular non-symlink HF snapshot file (HF_HUB_DISABLE_SYMLINKS=1) is preserved and NOT double-counted by overlapping parent dir
    const regHf = inv.models.filter((m) => m.modelId === "org/RegularSnap");
    assert.equal(regHf.length, 1);
    assert.equal(regHf[0].logicalBytes, 4096);
    assert.equal(regHf[0].format, "safetensors");

    // Fail-closed df check: when df exits non-zero / outputs nothing -> ROOT_SKIP_UNSAFE
    fs.mkdirSync(fakeBinDir, { recursive: true });
    fs.writeFileSync(path.join(fakeBinDir, "df"), "#!/bin/sh\nexit 1\n", {
      mode: 0o755,
    });
    const failDfWrapped = `export PATH='${fakeBinDir.replace(/'/g, `'\\''`)}':"$PATH"\nexport HOME='${tmpHome.replace(/'/g, `'\\''`)}'\nunset HF_HOME HF_HUB_CACHE OLLAMA_MODELS\n${buildModelScanScript({ platform: "dgx-spark", modelDirs: [customDir] })}`;
    const failDfRes = await localExec(failDfWrapped, 10_000, "Fail-closed df check");
    const failDfInv = parseModelScanOutput(failDfRes.stdout, makeNodeConfig({ id: "fail-df" }));
    assert.equal(failDfInv.rootsScanned, 0);
    assert.ok(failDfInv.rootsSkippedUnsafe >= 1);
  } finally {
    fs.rmSync(tmpHome, { recursive: true, force: true });
  }

  // 2. HF GGUF repo excludes unreferenced blobs from totalAllocatedBytes
  const blobUsed = "1".repeat(64);
  const blobUnused = "2".repeat(64);
  const rev = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2";
  const hfGgufOut = [
    "ROOT_SCANNED\tr1\thf-cache\thf-cache",
    `HF_BLOB\tr1\thf-cache\tmodels--org--GgufRepo\t${blobUsed}\t2:1\t5000\t8192\t0`,
    `HF_BLOB\tr1\thf-cache\tmodels--org--GgufRepo\t${blobUnused}\t2:2\t99000\t102400\t0`,
    `HF_SNAP_FILE\tr1\thf-cache\tmodels--org--GgufRepo\t${rev}\tModel-Q4_K_M.gguf\tlink\t../../blobs/${blobUsed}\t0:0\t0\t-1`,
  ].join("\n");
  const hfGgufInv = parseModelScanOutput(hfGgufOut, makeNodeConfig());
  assert.equal(hfGgufInv.totalAllocatedBytes, 8192);

  // 3. Truncated scan NEVER promoted to "verified" duplicate candidate
  const digest = "sha256:" + "e".repeat(64);
  const truncNode: NodeModelInventory = {
    nodeId: "spark-1",
    nodeName: "Spark 1",
    platform: "dgx-spark",
    status: "truncated",
    scannedAt: 1_750_000_000_000,
    truncated: true,
    rootsScanned: 1,
    rootsSkippedUnsafe: 0,
    totalLogicalBytes: 10 * GiB,
    totalAllocatedBytes: 10 * GiB,
    incompleteBytes: 0,
    orphanBlobCandidateBytes: null,
    models: [
      {
        id: "mdl-t1",
        modelId: "Qwen3-14B-Q4_K_M",
        displayName: "Qwen3-14B-Q4_K_M",
        format: "gguf",
        quantization: "Q4_K_M",
        rootKind: "custom",
        rootLabel: "custom-1",
        logicalBytes: 10 * GiB,
        allocatedBytes: 10 * GiB,
        incompleteBytes: 0,
        complete: true,
        auxiliary: false,
        contentDigest: digest,
        revision: null,
        shardCount: 1,
        states: { cached: true, catalog: false, loaded: false, active: false },
      },
    ],
  };
  const okNode: NodeModelInventory = {
    ...truncNode,
    nodeId: "spark-2",
    nodeName: "Spark 2",
    status: "ok",
    truncated: false,
    models: [{ ...truncNode.models![0], id: "mdl-t2" }],
  };
  const dups = computeDuplicateCandidates([truncNode, okNode]);
  assert.equal(dups.some((d) => d.confidence === "verified"), false);

  // 4. Empty online node set skips ALL offline nodes (P1-7)
  let execCalls = 0;
  const scanner = new ModelCacheScanner({
    execFn: async () => {
      execCalls += 1;
      return { stdout: "", stderr: "", durationMs: 1 };
    },
  });
  scanner.syncNodes([makeNodeConfig({ id: "spark-1", scanModelCaches: true })]);
  const rEmpty = scanner.triggerManualRefresh({ onlineNodeIds: new Set() });
  assert.deepEqual(rEmpty.triggeredNodes, []);
  assert.deepEqual(rEmpty.skippedNodes, ["spark-1"]);
  assert.equal(execCalls, 0);
  scanner.dispose();

  // 5. buildAgentModelsResponse excludes offline opted-in nodes from scannedNodes and matchLiveEngineStates skips sidecars (P1-8)
  const now = 1_750_000_000_000;
  const offlineNode = makeNodeSnapshot({
    id: "spark-off",
    status: "offline",
    observedAt: now - 60_000,
  });
  const sidecarNode = makeNodeSnapshot({
    id: "spark-sc",
    status: "online",
    observedAt: now,
    engines: [
      {
        id: "spark-sc:9000:sidecar",
        nodeId: "spark-sc",
        port: 9000,
        endpoint: "http://192.0.2.11:9000",
        bindAddress: "0.0.0.0",
        via: "direct",
        backend: "llama.cpp",
        version: null,
        role: "sidecar",
        peerNodeId: null,
        clusterGroup: null,
        tpSize: 1,
        status: "online",
        model: "Qwen3-14B-Q4_K_M",
        models: ["Qwen3-14B-Q4_K_M"],
        residentModels: ["Qwen3-14B-Q4_K_M"],
        currentlyActiveModels: ["Qwen3-14B-Q4_K_M"],
        contextLength: 4096,
        modalities: ["text"],
        vision: false,
        drafter: false,
        parallelSlots: 1,
        slots: { total: 1, running: 1, waiting: 0, prefilling: 0, decoding: 1, idle: 0 },
        decodeTps: 100,
        prefillTps: 500,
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
        activeRequests: 1,
        deviceMemBytes: null,
        deviceMemPeakBytes: null,
        uptimeSec: 10,
      },
    ],
  });
  const invMap = new Map<string, NodeModelInventory>([
    ["spark-off", { ...okNode, nodeId: "spark-off" }],
    ["spark-sc", { ...okNode, nodeId: "spark-sc" }],
  ]);
  const agentResp = buildAgentModelsResponse(
    makeClusterSnapshot([offlineNode, sidecarNode], now),
    invMap,
    [
      makeNodeConfig({ id: "spark-off", scanModelCaches: true }),
      makeNodeConfig({ id: "spark-sc", scanModelCaches: true }),
    ],
    { nowMs: now },
  );
  assert.equal(agentResp.scannedNodes, 1);
  assert.equal(agentResp.models.length, 1);
  assert.deepEqual(agentResp.models[0].states, {
    cached: true,
    catalog: false,
    loaded: false,
    active: false,
  });
});

// ---------------------------------------------------------------------------
// 6. Duplicate confidence tiers (Verified / Probable / Possible) + 4 independent states
// ---------------------------------------------------------------------------

test("computeDuplicateCandidates emits Verified, Probable, and Possible tiers and buildModelInventoryOverview keeps 4 states independent", () => {
  const now = 1_750_000_000_000;
  const sharedDigest = "sha256:" + "d".repeat(64);

  const spark1 = makeNodeSnapshot({
    id: "spark-1",
    name: "Spark 1",
    observedAt: now,
    engines: [
      {
        id: "spark-1:8000:vllm",
        nodeId: "spark-1",
        port: 8000,
        endpoint: "http://192.0.2.11:8000",
        bindAddress: "0.0.0.0",
        via: "direct",
        backend: "vllm",
        version: "0.8.0",
        role: "standalone",
        peerNodeId: null,
        clusterGroup: null,
        tpSize: 1,
        status: "online",
        model: "Qwen3-32B-Q4_K_M",
        models: ["Qwen3-32B-Q4_K_M", "Llama-3.3-70B-Q4_K_M"],
        // Explicitly empty residentModels for Llama-3.3 -> catalog=true, loaded=false!
        residentModels: ["Qwen3-32B-Q4_K_M"],
        currentlyActiveModels: ["Qwen3-32B-Q4_K_M"],
        contextLength: 65536,
        modalities: ["text"],
        vision: false,
        drafter: false,
        parallelSlots: 8,
        slots: { total: 8, running: 1, waiting: 0, prefilling: 0, decoding: 1, idle: 7 },
        decodeTps: 60,
        prefillTps: 1200,
        cachedPrefillTps: null,
        kvCachePct: 20,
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
        activeRequests: 1,
        deviceMemBytes: null,
        deviceMemPeakBytes: null,
        uptimeSec: 100,
        httpReachable: true,
        directHttpReachable: true,
      },
    ],
  });

  const studio1 = makeNodeSnapshot({
    id: "studio-1",
    name: "Mac Studio 1",
    platform: "apple-silicon",
    collectorSource: "mactop",
    observedAt: now,
    staticInfo: {
      hostname: "studio-1",
      os: "macOS 15",
      kernel: "Darwin 24",
      arch: "arm64",
      chipLabel: "Apple M3 Ultra",
      cpuModel: "Apple M3 Ultra",
      cpuCores: 32,
      gpuModel: "Apple M3 Ultra",
      driverVersion: "Metal",
      cudaVersion: null,
      lanIp: "192.0.2.21",
      tailscaleIp: null,
      ringIp: null,
      totalMemoryBytes: 512 * GiB,
    },
    engines: [],
  });

  const rawInventories = new Map<string, NodeModelInventory>([
    [
      "spark-1",
      {
        nodeId: "spark-1",
        nodeName: "Spark 1",
        platform: "dgx-spark",
        status: "ok",
        scannedAt: now,
        truncated: false,
        rootsScanned: 2,
        rootsSkippedUnsafe: 0,
        totalLogicalBytes: 80 * GiB,
        totalAllocatedBytes: 80 * GiB,
        incompleteBytes: 0,
        orphanBlobCandidateBytes: null,
        models: [
          {
            id: "mdl-s1-qwen",
            modelId: "Qwen3-32B-Q4_K_M",
            displayName: "Qwen3-32B-Q4_K_M",
            format: "gguf",
            quantization: "Q4_K_M",
            rootKind: "custom",
            rootLabel: "custom-1",
            logicalBytes: 20 * GiB,
            allocatedBytes: 20 * GiB,
            incompleteBytes: 0,
            complete: true,
            auxiliary: false,
            contentDigest: sharedDigest,
            revision: null,
            shardCount: 1,
            states: { cached: true, catalog: false, loaded: false, active: false },
          },
          {
            id: "mdl-s1-llama",
            modelId: "Llama-3.3-70B-Q4_K_M",
            displayName: "Llama-3.3-70B-Q4_K_M",
            format: "gguf",
            quantization: "Q4_K_M",
            rootKind: "lmstudio",
            rootLabel: "lmstudio",
            logicalBytes: 40 * GiB,
            allocatedBytes: 40 * GiB,
            incompleteBytes: 0,
            complete: true,
            auxiliary: false,
            contentDigest: null,
            revision: null,
            shardCount: 2,
            states: { cached: true, catalog: false, loaded: false, active: false },
          },
          {
            id: "mdl-s1-gemma",
            modelId: "Gemma-4-26B-Q4_K_M",
            displayName: "Gemma-4-26B-Q4_K_M",
            format: "gguf",
            quantization: "Q4_K_M",
            rootKind: "custom",
            rootLabel: "custom-1",
            logicalBytes: 20 * GiB,
            allocatedBytes: 20 * GiB,
            incompleteBytes: 0,
            complete: true,
            auxiliary: false,
            contentDigest: null,
            revision: null,
            shardCount: 1,
            states: { cached: true, catalog: false, loaded: false, active: false },
          },
        ],
      },
    ],
    [
      "studio-1",
      {
        nodeId: "studio-1",
        nodeName: "Mac Studio 1",
        platform: "apple-silicon",
        status: "ok",
        scannedAt: now,
        truncated: false,
        rootsScanned: 2,
        rootsSkippedUnsafe: 0,
        totalLogicalBytes: 76 * GiB,
        totalAllocatedBytes: 76 * GiB,
        incompleteBytes: 0,
        orphanBlobCandidateBytes: null,
        models: [
          {
            id: "mdl-st-qwen",
            modelId: "Qwen3-32B-Q4_K_M",
            displayName: "Qwen3-32B-Q4_K_M",
            format: "gguf",
            quantization: "Q4_K_M",
            rootKind: "lmstudio",
            rootLabel: "lmstudio",
            logicalBytes: 20 * GiB,
            allocatedBytes: 20 * GiB,
            incompleteBytes: 0,
            complete: true,
            auxiliary: false,
            contentDigest: sharedDigest,
            revision: null,
            shardCount: 1,
            states: { cached: true, catalog: false, loaded: false, active: false },
          },
          {
            id: "mdl-st-llama",
            modelId: "Llama-3.3-70B-Q4_K_M",
            displayName: "Llama-3.3-70B-Q4_K_M",
            format: "gguf",
            quantization: "Q4_K_M",
            rootKind: "lmstudio",
            rootLabel: "lmstudio",
            logicalBytes: Math.round(40.3 * GiB), // within 2% -> probable!
            allocatedBytes: Math.round(40.3 * GiB),
            incompleteBytes: 0,
            complete: true,
            auxiliary: false,
            contentDigest: null,
            revision: null,
            shardCount: 2,
            states: { cached: true, catalog: false, loaded: false, active: false },
          },
          {
            id: "mdl-st-gemma-mlx",
            modelId: "mlx-community/Gemma-4-26B-4bit",
            displayName: "Gemma-4-26B-4bit",
            format: "mlx",
            quantization: "4bit",
            rootKind: "mlx-cache",
            rootLabel: "mlx-cache",
            logicalBytes: 16 * GiB, // different format/quant -> possible!
            allocatedBytes: 16 * GiB,
            incompleteBytes: 0,
            complete: true,
            auxiliary: false,
            contentDigest: null,
            revision: null,
            shardCount: 4,
            states: { cached: true, catalog: false, loaded: false, active: false },
          },
        ],
      },
    ],
  ]);

  const snap = makeClusterSnapshot([spark1, studio1], now);
  const configs = [
    makeNodeConfig({ id: "spark-1", scanModelCaches: true }),
    makeNodeConfig({ id: "studio-1", platform: "apple-silicon", scanModelCaches: true }),
  ];

  const overview = buildModelInventoryOverview(snap, rawInventories, {
    vendor: "all",
    nowMs: now,
    nodeConfigs: configs,
  });

  // Verify 4 independent overlapping states on spark-1
  const s1Inv = overview.nodes.find((n) => n.nodeId === "spark-1")!;
  const s1Qwen = s1Inv.models!.find((m) => m.id === "mdl-s1-qwen")!;
  assert.deepEqual(s1Qwen.states, {
    cached: true,
    catalog: true,
    loaded: true,
    active: true,
  });
  const s1Llama = s1Inv.models!.find((m) => m.id === "mdl-s1-llama")!;
  assert.deepEqual(s1Llama.states, {
    cached: true,
    catalog: true,
    loaded: false,
    active: false,
  });
  const s1Gemma = s1Inv.models!.find((m) => m.id === "mdl-s1-gemma")!;
  assert.deepEqual(s1Gemma.states, {
    cached: true,
    catalog: false,
    loaded: false,
    active: false,
  });

  // Verify all 3 duplicate candidate tiers
  const verified = overview.duplicateCandidates.find(
    (d) => d.confidence === "verified",
  );
  const probable = overview.duplicateCandidates.find(
    (d) => d.confidence === "probable",
  );
  const possible = overview.duplicateCandidates.find(
    (d) => d.confidence === "possible",
  );
  assert.ok(verified, "Expected a verified duplicate candidate");
  assert.ok(probable, "Expected a probable duplicate candidate");
  assert.ok(possible, "Expected a possible duplicate candidate");
  assert.equal(verified.copyCount, 2);
  assert.equal(verified.excessLogicalBytes, 20 * GiB);
  assert.equal(probable.copyCount, 2);
  assert.equal(possible.copyCount, 2);
  assert.equal(possible.excessLogicalBytes, 16 * GiB);

  // Verify vendor filter scopes modelInventory cleanly
  const nvidiaOnly = buildStorageOverview(snap, {
    vendor: "nvidia",
    nowMs: now,
    modelInventories: rawInventories,
    nodeConfigs: configs,
  });
  assert.equal(nvidiaOnly.modelInventory?.nodes.length, 1);
  assert.equal(nvidiaOnly.modelInventory?.duplicateCandidates.length, 0);

  // Standalone computeDuplicateCandidates check ignores auxiliary/incomplete
  const noAuxDup = computeDuplicateCandidates([
    {
      ...rawInventories.get("spark-1")!,
      models: [
        {
          ...rawInventories.get("spark-1")!.models![0],
          auxiliary: true,
        },
      ],
    },
    {
      ...rawInventories.get("studio-1")!,
      models: [
        {
          ...rawInventories.get("studio-1")!.models![0],
          auxiliary: true,
        },
      ],
    },
  ]);
  assert.equal(noAuxDup.length, 0);
});

// ---------------------------------------------------------------------------
// 7. Privacy: zero /Users/<name>, /home/<name>, raw modelDirs, or raw stderr in APIs
// ---------------------------------------------------------------------------

test("GET /api/storage and GET /api/agent/models never expose raw /Users/<name>, /home/<name>, configured modelDirs, or scanner stderr", async () => {
  const now = 1_750_000_000_000;
  const secretUserDir = ["", "Users", "alice_private", "secret-weights"].join("/");
  const secretLinuxDir = ["", "home", "bob_private", "my-private-models"].join("/");
  const secretOptOutDir = ["", "home", "charlie_private", "hidden"].join("/");
  const secretStderr = `Permission denied on ${["", "home", "bob_private", "secret-key.pem"].join("/")}`;

  const execFn: ModelScanExecFn = async (node) => {
    if (node.id === "spark-err") {
      throw new Error(secretStderr);
    }
    return {
      stdout: [
        "ROOT_SCANNED\tr1\tcustom\tcustom-1",
        "DIR_FILE\tr1\tcustom\tcustom-1\tPrivateProject/SecretInvoice-Q4_K_M.gguf\t1:100\t5000000000\t5000000000",
      ].join("\n"),
      stderr: secretStderr,
      durationMs: 10,
    };
  };

  const configs: NodeConfig[] = [
    makeNodeConfig({
      id: "spark-1",
      name: "Spark 1",
      scanModelCaches: true,
      modelDirs: [secretUserDir],
    }),
    makeNodeConfig({
      id: "spark-err",
      name: "Spark Err",
      host: "192.0.2.12",
      scanModelCaches: true,
      modelDirs: [secretLinuxDir],
    }),
    makeNodeConfig({
      id: "spark-optout",
      name: "Spark OptOut",
      host: "192.0.2.13",
      scanModelCaches: false,
      modelDirs: [secretOptOutDir],
    }),
  ];

  const scanner = new ModelCacheScanner({ execFn });
  scanner.syncNodes(configs);
  await scanner.scanNodeNow("spark-1");
  await scanner.scanNodeNow("spark-err");

  const snap = makeClusterSnapshot(
    configs.map((c) => makeNodeSnapshot({ id: c.id, name: c.name, host: c.host, observedAt: now })),
    now,
  );

  const app = express();
  app.get(
    "/api/storage",
    createStorageApiHandler(() => snap, {
      getNowMs: () => now,
      getModelInventories: () => scanner.getAllInventories(),
      getConfigs: () => configs,
    }),
  );
  app.use(
    "/api/agent",
    createAgentApiRouter(
      {
        getLastSnapshot: () => snap,
        getModelInventories: () => scanner.getAllInventories(),
      },
      { getNodes: () => configs },
    ),
  );

  const storageRes = await invokeExpress(app, { url: "/api/storage" });
  const modelsRes = await invokeExpress(app, { url: "/api/agent/models" });
  assert.equal(storageRes.status, 200);
  assert.equal(modelsRes.status, 200);

  for (const payload of [storageRes.text, modelsRes.text]) {
    assert.equal(payload.includes("alice_private"), false);
    assert.equal(payload.includes("bob_private"), false);
    assert.equal(payload.includes("charlie_private"), false);
    assert.equal(payload.includes(secretUserDir), false);
    assert.equal(payload.includes(secretLinuxDir), false);
    assert.equal(payload.includes("secret-key.pem"), false);
    assert.equal(payload.includes("PrivateProject"), false);
    assert.equal(payload.includes("SecretInvoice"), false);
  }

  const storageBody = storageRes.json() as StorageOverviewResponse;
  const errNode = storageBody.modelInventory?.nodes.find((n) => n.nodeId === "spark-err");
  assert.equal(errNode?.status, "error");
  assert.equal(errNode?.models, null);

  scanner.dispose();
});

// ---------------------------------------------------------------------------
// 8. Demo mode (0 FS scans), GET /api/agent/models filters + discovery sync,
//    and POST /api/storage/refresh rate-limit + cooldown
// ---------------------------------------------------------------------------

test("Demo mode performs zero FS scans, surfaces Verified/Probable/Possible duplicates, and /api/agent/models + discovery docs + POST /api/storage/refresh work end-to-end", async (t) => {
  const readdirOrig = fs.readdirSync;
  const statOrig = fs.statSync;
  let fsScanCalls = 0;
  t.mock.method(fs, "readdirSync", (...args: Parameters<typeof readdirOrig>) => {
    fsScanCalls += 1;
    return readdirOrig(...args);
  });
  t.mock.method(fs, "statSync", (...args: Parameters<typeof statOrig>) => {
    fsScanCalls += 1;
    return statOrig(...args);
  });

  const { configStore, clusterManager } = createDemoCluster();
  try {
    const snap = clusterManager.getLastSnapshot();
    const inventories = clusterManager.getModelInventories();
    assert.equal(fsScanCalls, 0, "Demo mode must perform zero filesystem scans");

    const storage = buildStorageOverview(snap, {
      vendor: "all",
      nowMs: snap.generatedAt,
      modelInventories: inventories,
      nodeConfigs: configStore.getNodes(),
    });
    assert.ok(storage.modelInventory);
    assert.equal(storage.modelInventory.scannedNodes, 6);
    assert.ok(
      storage.modelInventory.duplicateCandidates.some(
        (d) => d.confidence === "verified",
      ),
    );
    assert.ok(
      storage.modelInventory.duplicateCandidates.some(
        (d) => d.confidence === "probable",
      ),
    );
    assert.ok(
      storage.modelInventory.duplicateCandidates.some(
        (d) => d.confidence === "possible",
      ),
    );

    // Mount full Agent API + Discovery + Refresh handler
    let clockMs = 1_750_000_000_000;
    const scanner = new ModelCacheScanner({
      execFn: async () => ({ stdout: "ROOT_SCANNED\tr1\tcustom\tcustom-1\n", stderr: "", durationMs: 5 }),
      refreshCooldownMs: 10_000,
      nowMs: () => clockMs,
    });
    scanner.syncNodes(configStore.getNodes());

    const app = express();
    app.use("/api/agent", createAgentApiRouter(clusterManager, configStore));
    app.use("/", createAgentDiscoveryRouter(clusterManager));
    app.post(
      "/api/storage/refresh",
      createStorageRefreshHandler(
        (nowMs) =>
          scanner.triggerManualRefresh({
            onlineNodeIds: new Set(["spark-1", "studio-1"]),
            nowMs,
          }),
        () => clockMs,
      ),
    );

    // GET /api/agent/models unfiltered + filters
    const allModels = await invokeExpress(app, { url: "/api/agent/models" });
    assert.equal(allModels.status, 200);
    assert.equal(allModels.headers["cache-control"], "no-store");
    const allBody = allModels.json() as ReturnType<typeof buildAgentModelsResponse>;
    assert.ok(allBody.count >= 10);
    assert.equal(allBody.scannedNodes, 6);

    const mlxOnly = await invokeExpress(app, {
      url: "/api/agent/models?format=mlx&state=active",
    });
    assert.equal(mlxOnly.status, 200);
    const mlxBody = mlxOnly.json() as ReturnType<typeof buildAgentModelsResponse>;
    assert.ok(mlxBody.models.length >= 1);
    assert.ok(mlxBody.models.every((m) => m.format === "mlx" && m.states.active));

    const studioQwen = await invokeExpress(app, {
      url: "/api/agent/models?node=studio-1&model=qwen3-235b",
    });
    assert.equal(studioQwen.status, 200);
    const sqBody = studioQwen.json() as ReturnType<typeof buildAgentModelsResponse>;
    assert.equal(sqBody.count, 1);
    assert.equal(sqBody.models[0].states.cached, true);
    assert.equal(sqBody.models[0].states.loaded, true);

    // Invalid params -> 400
    assert.equal(
      (await invokeExpress(app, { url: "/api/agent/models?format=invalid" })).status,
      400,
    );
    assert.equal(
      (await invokeExpress(app, { url: "/api/agent/models?state=bogus" })).status,
      400,
    );
    assert.equal(
      (await invokeExpress(app, { url: "/api/agent/models?unknownParam=1" })).status,
      400,
    );

    // Synced across OpenAPI, /api/agent, /.well-known/agent.json, /llms.txt, /llms-full.txt, /AGENTS.md
    const openApiRes = await invokeExpress(app, { url: "/api/agent/openapi.json" });
    const openApi = openApiRes.json() as { paths: Record<string, unknown> };
    assert.ok(openApi.paths["/api/agent/models"]);

    const agentIndex = (await invokeExpress(app, { url: "/api/agent" })).text;
    const wellKnown = (await invokeExpress(app, { url: "/.well-known/agent.json" })).text;
    const llmsTxt = (await invokeExpress(app, { url: "/llms.txt" })).text;
    const llmsFull = (await invokeExpress(app, { url: "/llms-full.txt" })).text;
    const agentsMd = (await invokeExpress(app, { url: "/AGENTS.md" })).text;
    for (const doc of [agentIndex, wellKnown, llmsTxt, llmsFull, agentsMd]) {
      assert.ok(doc.includes("/api/agent/models"));
    }

    // POST /api/storage/refresh cooldown rate limiting
    const r1 = await invokeExpress(app, { method: "POST", url: "/api/storage/refresh" });
    assert.equal(r1.status, 202);
    assert.equal(r1.headers["cache-control"], "no-store");
    const r1Body = r1.json() as { ok: boolean; triggeredNodes: string[] };
    assert.equal(r1Body.ok, true);
    assert.deepEqual(r1Body.triggeredNodes, ["spark-1", "studio-1"]);

    clockMs += 3_000;
    const r2 = await invokeExpress(app, { method: "POST", url: "/api/storage/refresh" });
    assert.equal(r2.status, 429);
    assert.equal(r2.headers["retry-after"], "7");

    clockMs += 8_000;
    const r3 = await invokeExpress(app, { method: "POST", url: "/api/storage/refresh" });
    assert.equal(r3.status, 202);

    scanner.dispose();
  } finally {
    await clusterManager.dispose();
  }
});

// ---------------------------------------------------------------------------
// 10. t56 PR #21 Adversarial Review Regression Suite (P0 #1-#3, P1 #4-#9/#11, P2 #12-#14)
// ---------------------------------------------------------------------------

const __dirnameModelTests = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT_MODEL_TESTS = path.resolve(__dirnameModelTests, "..");

async function canLoopbackConnect(): Promise<boolean> {
  return await new Promise<boolean>((resolve) => {
    const srv = net.createServer();
    srv.once("error", () => resolve(false));
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      if (!addr || typeof addr === "string") {
        srv.close(() => resolve(false));
        return;
      }
      const sock = net.createConnection({ host: "127.0.0.1", port: addr.port });
      sock.once("connect", () => {
        sock.destroy();
        srv.close(() => resolve(true));
      });
      sock.once("error", () => {
        sock.destroy();
        srv.close(() => resolve(false));
      });
    });
  });
}

async function getFreePort(): Promise<number> {
  return await new Promise<number>((resolve, reject) => {
    const srv = net.createServer();
    srv.once("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      if (!addr || typeof addr === "string") {
        srv.close(() => reject(new Error("Could not allocate port")));
        return;
      }
      const { port } = addr;
      srv.close(() => resolve(port));
    });
  });
}

async function waitForHealth(child: ChildProcess, port: number): Promise<void> {
  const deadline = Date.now() + 10_000;
  let stderrBuf = "";
  child.stderr?.on("data", (d) => {
    stderrBuf += d.toString();
  });
  while (Date.now() < deadline) {
    if (child.exitCode !== null) {
      throw new Error(`Server exited early (${child.exitCode}): ${stderrBuf}`);
    }
    try {
      const res = await fetch(`http://127.0.0.1:${port}/api/health`);
      if (res.ok) return;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 80));
  }
  throw new Error(`Server did not become healthy in time: ${stderrBuf}`);
}

test("t56 P0 #1 & P1 #4: wrapPosixShCommand runs cleanly under /bin/zsh with empty subdirs, and HF missing-ref & stale-ref fallback scan regular snapshot files", async () => {
  const tmpHome = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-zsh-"));
  const lmDir = path.join(tmpHome, ".lmstudio", "models");
  try {
    // Empty subdirs that would trigger zsh NOMATCH if not wrapped in POSIX sh -c '...'
    fs.mkdirSync(path.join(lmDir, "empty-subdir"), { recursive: true });
    fs.mkdirSync(path.join(tmpHome, ".cache", "mlx"), { recursive: true });
    fs.writeFileSync(
      path.join(lmDir, "Qwen3-14B-Q4_K_M.gguf"),
      Buffer.alloc(2048, 1),
    );

    // P1 #4a: HF repo with MISSING refs/main and regular snapshot file
    const hfMissingRef = path.join(
      tmpHome,
      ".cache",
      "huggingface",
      "hub",
      "models--org--MissingRefModel",
    );
    const revA = "1111111111111111111111111111111111111111";
    fs.mkdirSync(path.join(hfMissingRef, "blobs"), { recursive: true });
    fs.mkdirSync(path.join(hfMissingRef, "snapshots", revA), { recursive: true });
    fs.writeFileSync(
      path.join(hfMissingRef, "snapshots", revA, "model.safetensors"),
      Buffer.alloc(4096, 2),
    );

    // P1 #4b: HF repo with STALE refs/main pointing to nonexistent rev, falling back to real snapshot
    const hfStaleRef = path.join(
      tmpHome,
      ".cache",
      "huggingface",
      "hub",
      "models--org--StaleRefModel",
    );
    const revB = "2222222222222222222222222222222222222222";
    fs.mkdirSync(path.join(hfStaleRef, "refs"), { recursive: true });
    fs.mkdirSync(path.join(hfStaleRef, "snapshots", revB), { recursive: true });
    fs.writeFileSync(
      path.join(hfStaleRef, "refs", "main"),
      "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef\n",
    );
    fs.writeFileSync(
      path.join(hfStaleRef, "snapshots", revB, "model.safetensors"),
      Buffer.alloc(8192, 3),
    );

    const script = buildModelScanScript({ platform: "apple-silicon" });
    const wrappedRemoteCmd = wrapPosixShCommand(script);
    assert.ok(wrappedRemoteCmd.startsWith("sh -c '"));

    // Execute via /bin/zsh when available (macOS default login shell), otherwise /bin/sh
    const shellBin = fs.existsSync("/bin/zsh") ? "/bin/zsh" : "/bin/sh";
    const stdout = await new Promise<string>((resolve, reject) => {
      const child = spawn(shellBin, ["-c", wrappedRemoteCmd], {
        env: {
          ...process.env,
          HOME: tmpHome,
          HF_HOME: "",
          HF_HUB_CACHE: "",
          OLLAMA_MODELS: "",
        },
        stdio: ["ignore", "pipe", "pipe"],
      });
      const out: Buffer[] = [];
      const err: Buffer[] = [];
      child.stdout.on("data", (d: Buffer) => out.push(d));
      child.stderr.on("data", (d: Buffer) => err.push(d));
      child.on("close", (code) => {
        if (code !== 0) {
          reject(
            new Error(
              `${shellBin} exited ${code}: ${Buffer.concat(err).toString("utf8")}`,
            ),
          );
        } else {
          resolve(Buffer.concat(out).toString("utf8"));
        }
      });
    });

    const inv = parseModelScanOutput(
      stdout,
      makeNodeConfig({ id: "mac-zsh", platform: "apple-silicon" }),
    );
    assert.equal(inv.status, "ok");
    assert.ok(inv.models);
    const missingRefEntry = inv.models.find(
      (m) => m.modelId === "org/MissingRefModel",
    );
    assert.ok(missingRefEntry, "Expected HF missing-ref fallback model");
    assert.equal(missingRefEntry.logicalBytes, 4096);
    assert.equal(missingRefEntry.revision, revA);

    const staleRefEntry = inv.models.find(
      (m) => m.modelId === "org/StaleRefModel",
    );
    assert.ok(staleRefEntry, "Expected HF stale-ref fallback model");
    assert.equal(staleRefEntry.logicalBytes, 8192);

    const lmEntry = inv.models.find((m) => m.displayName === "Qwen3-14B-Q4_K_M");
    assert.ok(lmEntry);
  } finally {
    fs.rmSync(tmpHome, { recursive: true, force: true });
  }
});

test("t56 P0 #2 & P1 #5: positive local FS allowlist rejects fuse.s3fs, bad HF ref/symlink depth rejected, and VISITED_ENTRIES truncates >2500 unrelated files", async () => {
  const tmpHome = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-p02-"));
  const s3Dir = path.join(tmpHome, "s3-mount");
  const fakeBinDir = path.join(tmpHome, "fakebin");
  const noisyDir = path.join(tmpHome, "noisy-dir");
  try {
    // 1. Positive local FS allowlist rejects fuse.s3fs
    fs.mkdirSync(s3Dir, { recursive: true });
    fs.writeFileSync(path.join(s3Dir, "secret.gguf"), Buffer.alloc(1024, 1));
    fs.mkdirSync(fakeBinDir, { recursive: true });
    fs.writeFileSync(
      path.join(fakeBinDir, "df"),
      [
        "#!/bin/sh",
        'case "$*" in',
        `  *"${s3Dir}"*)`,
        '    printf "Filesystem Type 1024-blocks Used Available Capacity Mounted on\\n"',
        '    printf "s3fs fuse.s3fs 1000000 100000 900000 10%% /mnt/s3\\n"',
        "    exit 0 ;;",
        "esac",
        'exec /bin/df "$@"',
      ].join("\n"),
      { mode: 0o755 },
    );

    const s3Script = buildModelScanScript({
      platform: "dgx-spark",
      modelDirs: [s3Dir],
    });
    const s3Wrapped = `export PATH='${fakeBinDir.replace(/'/g, `'\\''`)}':"$PATH"\nexport HOME='${tmpHome.replace(/'/g, `'\\''`)}'\nunset HF_HOME HF_HUB_CACHE OLLAMA_MODELS\n${s3Script}`;
    const s3Res = await localExec(s3Wrapped, 10_000, "Allowlist fuse.s3fs check");
    const s3Inv = parseModelScanOutput(s3Res.stdout, makeNodeConfig({ id: "s3" }));
    assert.equal(s3Inv.rootsScanned, 0);
    assert.equal(s3Inv.rootsSkippedUnsafe, 1);
    assert.deepEqual(s3Inv.models, []);

    // 2. HF bad symlink relative depth (`../../../../blobs/<sha>`) rejected in parser
    const sha = "a".repeat(64);
    const badDepthOut = [
      "ROOT_SCANNED\tr1\thf-cache\thf-cache",
      `HF_BLOB\tr1\thf-cache\tmodels--org--BadLink\t${sha}\t1:1\t5000\t8192\t0`,
      `HF_SNAP_FILE\tr1\thf-cache\tmodels--org--BadLink\t12345678\tmodel.safetensors\tlink\t../../../../blobs/${sha}\t0:0\t0\t-1`,
    ].join("\n");
    const badDepthInv = parseModelScanOutput(badDepthOut, makeNodeConfig());
    assert.equal(badDepthInv.models?.length, 0);

    // 3. P1 #5: >2500 unrelated files trigger VISITED_ENTRIES truncation cleanly
    fs.mkdirSync(noisyDir, { recursive: true });
    for (let i = 0; i < 2_600; i += 1) {
      fs.writeFileSync(path.join(noisyDir, `unrelated-${i}.txt`), "");
    }
    const noisyScript = buildModelScanScript({
      platform: process.platform === "darwin" ? "apple-silicon" : "dgx-spark",
      modelDirs: [noisyDir],
    });
    const noisyWrapped = `export HOME='${tmpHome.replace(/'/g, `'\\''`)}'\nunset HF_HOME HF_HUB_CACHE OLLAMA_MODELS\n${noisyScript}`;
    const noisyRes = await localExec(noisyWrapped, 10_000, "VISITED_ENTRIES budget check");
    const noisyInv = parseModelScanOutput(
      noisyRes.stdout,
      makeNodeConfig({ id: "noisy" }),
    );
    assert.equal(noisyInv.truncated, true);
    assert.equal(noisyInv.status, "truncated");
  } finally {
    fs.rmSync(tmpHome, { recursive: true, force: true });
  }
});

test("t56 P0 #3, P1 #6, P1 #7, P1 #8: public boundary allowlists, rootKey isolation, Ollama size/partial/orphan rules, and HF mixed-format repos", () => {
  // P0 #3: quantization allowlist & servedModel path filter
  assert.equal(sanitizeAllowedQuantization("Q4_K_M"), "Q4_K_M");
  assert.equal(sanitizeAllowedQuantization("4bit"), "4bit");
  assert.equal(sanitizeAllowedQuantization("/secret/private/quant"), null);
  assert.equal(sanitizeAllowedQuantization("arbitrary-string"), null);
  assert.equal(sanitizePublicServedModel("kaillm"), "kaillm");
  assert.equal(sanitizePublicServedModel("org/Qwen3-32B"), "org/Qwen3-32B");
  assert.equal(sanitizePublicServedModel("/mnt/private/secret.gguf"), null);
  assert.equal(sanitizePublicServedModel("a/b/c/model"), null);

  // P0 #3 + P1 #6 + P1 #7:
  // - Poisoned quant_method in HF config discarded to null
  // - Two distinct physical Ollama roots sharing label "ollama" (`r1` vs `r2`) stay isolated
  // - Ollama size mismatch (declared 1000 vs actual 500) -> complete: false
  // - Ollama `sha256-*-partial` -> incompleteBytes, NEVER orphan!
  // - Malformed Ollama digest (`sha256:../etc/passwd`) -> rejected & forces orphanBlobCandidateBytes: null
  const shaA = "a".repeat(64);
  const shaB = "b".repeat(64);
  const shaC = "c".repeat(64);
  const shaD = "d".repeat(64);

  const mfSizeMismatch = JSON.stringify({
    config: { digest: `sha256:${shaA}`, size: 100 },
    layers: [
      {
        mediaType: "application/vnd.ollama.image.model",
        digest: `sha256:${shaB}`,
        size: 1000, // actual blob is 500 -> mismatch!
      },
    ],
  });
  const mfOkR2 = JSON.stringify({
    config: { digest: `sha256:${shaC}`, size: 100 },
    layers: [
      {
        mediaType: "application/vnd.ollama.image.model",
        digest: `sha256:${shaD}`,
        size: 4000,
      },
    ],
  });

  const out1 = [
    "ROOT_SCANNED\tr1\tollama\tollama",
    `OLLAMA_BLOB\tr1\tollama\tsha256-${shaA}\t1:1\t100\t4096`,
    `OLLAMA_BLOB\tr1\tollama\tsha256-${shaB}\t1:2\t500\t4096`,
    "OLLAMA_INCOMPLETE\tr1\tollama\t1:3\t9999\t12288",
    `OLLAMA_MANIFEST\tr1\tollama\tregistry.ollama.ai/library/mismatch/7b\t${mfSizeMismatch}`,
    "ROOT_SCANNED\tr2\tollama\tollama",
    `OLLAMA_BLOB\tr2\tollama\tsha256-${shaC}\t2:1\t100\t4096`,
    `OLLAMA_BLOB\tr2\tollama\tsha256-${shaD}\t2:2\t4000\t4096`,
    `OLLAMA_MANIFEST\tr2\tollama\tregistry.ollama.ai/library/clean/7b\t${mfOkR2}`,
  ].join("\n");

  const inv1 = parseModelScanOutput(out1, makeNodeConfig());
  assert.equal(inv1.status, "ok");
  assert.equal(inv1.incompleteBytes, 9999);
  assert.equal(inv1.orphanBlobCandidateBytes, 0); // partial download was NOT counted as orphan!
  const mmEntry = inv1.models?.find((m) => m.modelId === "mismatch:7b");
  assert.ok(mmEntry);
  assert.equal(mmEntry.complete, false); // declared 1000 vs actual 500!
  assert.equal(mmEntry.contentDigest, null);
  const cleanEntry = inv1.models?.find((m) => m.modelId === "clean:7b");
  assert.ok(cleanEntry);
  assert.equal(cleanEntry.complete, true);

  // If ANY Ollama root is skipped unsafe -> orphanBlobCandidateBytes MUST be null!
  const outSkippedOl = `${out1}\nROOT_SKIP_UNSAFE\tollama\tollama-system\tnon-local-fs`;
  const invSkippedOl = parseModelScanOutput(outSkippedOl, makeNodeConfig());
  assert.equal(invSkippedOl.orphanBlobCandidateBytes, null);

  // Malformed Ollama digest rejected cleanly
  const badDigestMf = JSON.stringify({
    config: { digest: "sha256:../../etc/passwd", size: 10 },
    layers: [{ digest: `sha256:${shaA}`, size: 100 }],
  });
  const badDigestInv = parseModelScanOutput(
    [
      "ROOT_SCANNED\tr1\tollama\tollama",
      `OLLAMA_BLOB\tr1\tollama\tsha256-${shaA}\t1:1\t100\t4096`,
      `OLLAMA_MANIFEST\tr1\tollama\tregistry.ollama.ai/library/evil/1b\t${badDigestMf}`,
    ].join("\n"),
    makeNodeConfig(),
  );
  assert.equal(badDigestInv.status, "partial");
  assert.equal(badDigestInv.orphanBlobCandidateBytes, null);
  assert.equal(badDigestInv.models?.length, 0);

  // P1 #8: HF mixed-format repo (mmproj.gguf + 2 safetensors), config-only repo omitted,
  // missing safetensors shard -> complete: false, partial digest coverage -> contentDigest: null,
  // poisoned quant_method -> null
  const rev = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2";
  const mixedOut = [
    "ROOT_SCANNED\tr1\thf-cache\thf-cache",
    // Mixed repo: mmproj.gguf + sharded safetensors (complete 2/2) + poisoned quant_method
    `HF_BLOB\tr1\thf-cache\tmodels--org--MixedVL\t${shaA}\t3:1\t1000\t4096\t0`,
    `HF_BLOB\tr1\thf-cache\tmodels--org--MixedVL\t${shaB}\t3:2\t5000\t8192\t0`,
    `HF_BLOB\tr1\thf-cache\tmodels--org--MixedVL\t${shaC}\t3:3\t5000\t8192\t0`,
    `HF_SNAP_FILE\tr1\thf-cache\tmodels--org--MixedVL\t${rev}\tmmproj-MixedVL-F16.gguf\tlink\t../../blobs/${shaA}\t0:0\t0\t-1`,
    `HF_SNAP_FILE\tr1\thf-cache\tmodels--org--MixedVL\t${rev}\tmodel-00001-of-00002.safetensors\tlink\t../../blobs/${shaB}\t0:0\t0\t-1`,
    `HF_SNAP_FILE\tr1\thf-cache\tmodels--org--MixedVL\t${rev}\tmodel-00002-of-00002.safetensors\tlink\t../../blobs/${shaC}\t0:0\t0\t-1`,
    `HF_CONFIG\tr1\thf-cache\tmodels--org--MixedVL\t{"model_type":"qwen3","quantization_config":{"quant_method":"/private/secret"}}`,
    // Config-only repo (0 weights) -> MUST NOT be emitted as a complete cached model!
    `HF_BLOB\tr1\thf-cache\tmodels--org--ConfigOnly\t${shaD}\t3:4\t200\t4096\t0`,
    `HF_SNAP_FILE\tr1\thf-cache\tmodels--org--ConfigOnly\t${rev}\tconfig.json\tlink\t../../blobs/${shaD}\t0:0\t0\t-1`,
    // Incomplete safetensors shards (1 of 2) + regular file without sha256 -> complete: false, contentDigest: null
    `HF_SNAP_FILE\tr1\thf-cache\tmodels--org--PartialSf\t${rev}\tmodel-00001-of-00002.safetensors\tfile\t\t3:5\t5000\t8192`,
  ].join("\n");

  const mixedInv = parseModelScanOutput(mixedOut, makeNodeConfig());
  assert.ok(mixedInv.models);
  assert.equal(
    mixedInv.models.some((m) => m.modelId === "org/ConfigOnly"),
    false,
    "Config-only repo must not be emitted as a cached model",
  );
  const mmprojEntry = mixedInv.models.find((m) => m.auxiliary === true);
  assert.ok(mmprojEntry, "Mixed repo must emit mmproj.gguf");
  const sfEntry = mixedInv.models.find(
    (m) => m.modelId === "org/MixedVL" && m.format === "safetensors",
  );
  assert.ok(sfEntry, "Mixed repo must ALSO emit safetensors weights");
  assert.equal(sfEntry.logicalBytes, 10_000);
  assert.equal(sfEntry.quantization, null); // Poisoned quant_method discarded!
  assert.equal(sfEntry.complete, true);
  assert.ok(sfEntry.contentDigest?.startsWith("sha256-set:"));

  const partialSf = mixedInv.models.find((m) => m.modelId === "org/PartialSf");
  assert.ok(partialSf);
  assert.equal(partialSf.complete, false);
  assert.equal(partialSf.contentDigest, null);
});

test("t56 P1 #9, P1 #11, P2 #12, P2 #13: explicit residency, org namespace isolation, multi-endpoint active preservation, drainQueue online revalidation, shared backingKey aliases, and enqueue outcome", async () => {
  const now = 1_750_000_000_000;

  // P1 #9:
  // - Catalog-only engine (`model: null, models: ["cat1", "cat2"], residentModels: undefined`) -> catalog=true, loaded=false!
  // - Conflicting org namespace (`other-org/Qwen3-32B` on engine vs `org/Qwen3-32B` on disk) -> NEVER merge!
  // - Endpoint #1 idle + Endpoint #2 active for same model -> active state preserved!
  const node = makeNodeSnapshot({
    id: "spark-1",
    observedAt: now,
    engines: [
      {
        id: "spark-1:11434:ollama",
        nodeId: "spark-1",
        port: 11434,
        endpoint: "http://192.0.2.11:11434",
        bindAddress: "0.0.0.0",
        via: "direct",
        backend: "ollama",
        version: "0.5.0",
        role: "standalone",
        peerNodeId: null,
        clusterGroup: null,
        tpSize: 1,
        status: "online",
        model: null,
        models: ["cat1", "cat2"],
        contextLength: 8192,
        modalities: ["text"],
        vision: false,
        drafter: false,
        parallelSlots: 1,
        slots: { total: 1, running: 0, waiting: 0, prefilling: 0, decoding: 0, idle: 1 },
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
        uptimeSec: 10,
      },
      {
        id: "spark-1:8000:vllm",
        nodeId: "spark-1",
        port: 8000,
        endpoint: "http://192.0.2.11:8000",
        bindAddress: "0.0.0.0",
        via: "direct",
        backend: "vllm",
        version: "0.8.0",
        role: "standalone",
        peerNodeId: null,
        clusterGroup: null,
        tpSize: 1,
        status: "online",
        model: "other-org/Qwen3-32B",
        models: ["other-org/Qwen3-32B"],
        servedModel: "/unsafe/path/to/model",
        residentModels: ["other-org/Qwen3-32B"],
        currentlyActiveModels: [],
        contextLength: 32768,
        modalities: ["text"],
        vision: false,
        drafter: false,
        parallelSlots: 4,
        slots: { total: 4, running: 0, waiting: 0, prefilling: 0, decoding: 0, idle: 4 },
        decodeTps: 0,
        prefillTps: 0,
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
        uptimeSec: 10,
      },
      {
        id: "spark-1:8001:vllm",
        nodeId: "spark-1",
        port: 8001,
        endpoint: "http://192.0.2.11:8001",
        bindAddress: "0.0.0.0",
        via: "direct",
        backend: "vllm",
        version: "0.8.0",
        role: "standalone",
        peerNodeId: null,
        clusterGroup: null,
        tpSize: 1,
        status: "online",
        model: "other-org/Qwen3-32B",
        models: ["other-org/Qwen3-32B"],
        residentModels: ["other-org/Qwen3-32B"],
        currentlyActiveModels: ["other-org/Qwen3-32B"],
        contextLength: 32768,
        modalities: ["text"],
        vision: false,
        drafter: false,
        parallelSlots: 4,
        slots: { total: 4, running: 2, waiting: 0, prefilling: 0, decoding: 2, idle: 2 },
        decodeTps: 90,
        prefillTps: 1500,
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
        activeRequests: 2,
        deviceMemBytes: null,
        deviceMemPeakBytes: null,
        uptimeSec: 10,
      },
    ],
  });

  const cachedInv: NodeModelInventory = {
    nodeId: "spark-1",
    nodeName: "Spark 1",
    platform: "dgx-spark",
    status: "ok",
    scannedAt: now,
    truncated: false,
    rootsScanned: 1,
    rootsSkippedUnsafe: 0,
    totalLogicalBytes: 20 * GiB,
    totalAllocatedBytes: 20 * GiB,
    incompleteBytes: 0,
    orphanBlobCandidateBytes: null,
    models: [
      {
        id: "mdl-org-qwen",
        modelId: "org/Qwen3-32B",
        displayName: "org/Qwen3-32B",
        format: "safetensors",
        quantization: null,
        rootKind: "hf-cache",
        rootLabel: "hf-cache",
        logicalBytes: 20 * GiB,
        allocatedBytes: 20 * GiB,
        incompleteBytes: 0,
        complete: true,
        auxiliary: false,
        contentDigest: null,
        revision: null,
        shardCount: 4,
        states: { cached: true, catalog: false, loaded: false, active: false },
      },
    ],
  };

  const agentResp = buildAgentModelsResponse(
    makeClusterSnapshot([node], now),
    new Map([["spark-1", cachedInv]]),
    [makeNodeConfig({ id: "spark-1", scanModelCaches: true })],
    { nowMs: now },
  );

  // Catalog-only models must NOT be marked loaded
  const cat1 = agentResp.models.find((m) => m.modelId === "cat1");
  assert.ok(cat1);
  assert.deepEqual(cat1.states, {
    cached: false,
    catalog: true,
    loaded: false,
    active: false,
  });

  // Conflicting org namespace (`org/Qwen3-32B` vs `other-org/Qwen3-32B`) did NOT merge
  const cachedOrg = agentResp.models.find((m) => m.modelId === "org/Qwen3-32B");
  assert.ok(cachedOrg);
  assert.deepEqual(cachedOrg.states, {
    cached: true,
    catalog: false,
    loaded: false,
    active: false,
  });

  // Active state on endpoint #2 (:8001) preserved and unsafe servedModel omitted!
  const activeServed = agentResp.models.find(
    (m) => m.modelId === "other-org/Qwen3-32B" && m.states.active,
  );
  assert.ok(activeServed);
  assert.equal(activeServed.endpoint, "http://192.0.2.11:8001");
  assert.equal(
    agentResp.models.some((m) => m.servedModel?.includes("/unsafe/path")),
    false,
  );

  // P2 #12: Two Ollama tags sharing exact same `backingKey` on one node report distinctPhysicalCopies=1, excessLogicalBytes=0, sharedBacking=true
  const sharedSha = "sha256:" + "f".repeat(64);
  const sharedBackingInv: NodeModelInventory = {
    nodeId: "spark-1",
    nodeName: "Spark 1",
    platform: "dgx-spark",
    status: "ok",
    scannedAt: now,
    truncated: false,
    rootsScanned: 1,
    rootsSkippedUnsafe: 0,
    totalLogicalBytes: 10 * GiB,
    totalAllocatedBytes: 5 * GiB,
    incompleteBytes: 0,
    orphanBlobCandidateBytes: 0,
    models: [
      {
        id: "mdl-ol-latest",
        modelId: "llama3:latest",
        displayName: "llama3:latest",
        format: "ollama",
        quantization: null,
        rootKind: "ollama",
        rootLabel: "ollama",
        logicalBytes: 5 * GiB,
        allocatedBytes: 5 * GiB,
        incompleteBytes: 0,
        complete: true,
        auxiliary: false,
        contentDigest: sharedSha,
        revision: null,
        shardCount: null,
        backingKey: "bk-112233445566",
        states: { cached: true, catalog: false, loaded: false, active: false },
      },
      {
        id: "mdl-ol-8b",
        modelId: "llama3:8b",
        displayName: "llama3:8b",
        format: "ollama",
        quantization: null,
        rootKind: "ollama",
        rootLabel: "ollama",
        logicalBytes: 5 * GiB,
        allocatedBytes: 5 * GiB,
        incompleteBytes: 0,
        complete: true,
        auxiliary: false,
        contentDigest: sharedSha,
        revision: null,
        shardCount: null,
        backingKey: "bk-112233445566",
        states: { cached: true, catalog: false, loaded: false, active: false },
      },
    ],
  };
  const sharedDups = computeDuplicateCandidates([sharedBackingInv]);
  assert.equal(sharedDups.length, 1);
  assert.equal(sharedDups[0].distinctPhysicalCopies, 1);
  assert.equal(sharedDups[0].excessLogicalBytes, 0);
  assert.equal(sharedDups[0].copies.every((c) => c.sharedBacking === true), true);

  // P1 #11 + P2 #13: drainQueue revalidates online before launching AND already-in-flight node lands in skippedNodes
  const pendingResolvers: Array<() => void> = [];
  const launchedIds: string[] = [];
  const onlineSet = new Set(["spark-1", "spark-2", "spark-3"]);
  let clock = 1_750_000_000_000;
  const scanner = new ModelCacheScanner({
    maxConcurrent: 1,
    refreshCooldownMs: 1_000,
    nowMs: () => clock,
    execFn: (n) =>
      new Promise((resolve) => {
        launchedIds.push(n.id);
        pendingResolvers.push(() =>
          resolve({ stdout: "", stderr: "", durationMs: 5 }),
        );
      }),
  });
  scanner.syncNodes([
    makeNodeConfig({ id: "spark-1", scanModelCaches: true }),
    makeNodeConfig({ id: "spark-2", scanModelCaches: true }),
    makeNodeConfig({ id: "spark-3", scanModelCaches: true }),
  ]);
  scanner.start(() => onlineSet);

  const firstRefresh = scanner.triggerManualRefresh({
    onlineNodeIds: onlineSet,
    nowMs: clock,
  });
  assert.deepEqual(firstRefresh.triggeredNodes, ["spark-1", "spark-2", "spark-3"]);
  assert.deepEqual(firstRefresh.skippedNodes, []);
  assert.deepEqual(launchedIds, ["spark-1"]);

  // Second refresh after cooldown while spark-1 is in-flight & spark-2/3 are queued -> ALL skipped!
  clock += 2_000;
  const secondRefresh = scanner.triggerManualRefresh({
    onlineNodeIds: onlineSet,
    nowMs: clock,
  });
  assert.deepEqual(secondRefresh.triggeredNodes, []);
  assert.deepEqual(secondRefresh.skippedNodes, ["spark-1", "spark-2", "spark-3"]);

  // Node spark-2 goes offline BEFORE drainQueue gets to it -> must NOT launch!
  onlineSet.delete("spark-2");
  pendingResolvers.shift()!(); // Finish spark-1 -> drainQueue should skip spark-2 and launch spark-3!
  await new Promise((r) => setTimeout(r, 15));
  assert.deepEqual(launchedIds, ["spark-1", "spark-3"]);

  for (const r of pendingResolvers) r();
  scanner.dispose();
});

test("t56 P2 #14: Live POST /api/storage/refresh enforces production verifyMutationAuth (401/403/Origin/demo/202/429 cooldown)", async (t) => {
  if (!(await canLoopbackConnect())) {
    t.skip(
      "Loopback TCP connect blocked by sandbox; re-run outside sandbox to execute live POST /api/storage/refresh auth test",
    );
    return;
  }

  const adminToken = "storage-refresh-admin-123";
  const readToken = "storage-refresh-read-456";

  // 1. Non-demo production server (empty temp config dir)
  const tmpCwd = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-refresh-live-"));
  const port = await getFreePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  const child = spawn(
    process.execPath,
    [path.join(REPO_ROOT_MODEL_TESTS, "server/index.ts")],
    {
      cwd: tmpCwd,
      env: {
        ...process.env,
        PORT: String(port),
        BIND_HOST: "127.0.0.1",
        POLYDASH_DEMO: "0",
        POLYDASH_OPENROUTER_PRICING: "0",
        POLYDASH_TOKEN: adminToken,
        POLYDASH_READ_TOKEN: readToken,
        POLYDASH_AUTH_READ: "1",
      },
      stdio: ["ignore", "pipe", "pipe"],
    },
  );

  try {
    await waitForHealth(child, port);

    // Unauthenticated -> 401
    const unauth = await fetch(`${baseUrl}/api/storage/refresh`, {
      method: "POST",
    });
    assert.equal(unauth.status, 401);

    // Read-only token -> 403
    const readRes = await fetch(`${baseUrl}/api/storage/refresh`, {
      method: "POST",
      headers: { Authorization: `Bearer ${readToken}` },
    });
    assert.equal(readRes.status, 403);

    // Admin token with cross-site Origin -> 403
    const badOrigin = await fetch(`${baseUrl}/api/storage/refresh`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${adminToken}`,
        Origin: "https://evil.example",
      },
    });
    assert.equal(badOrigin.status, 403);

    // Valid admin -> 202 + Cache-Control: no-store
    const okRes = await fetch(`${baseUrl}/api/storage/refresh`, {
      method: "POST",
      headers: { Authorization: `Bearer ${adminToken}` },
    });
    assert.equal(okRes.status, 202);
    assert.match(okRes.headers.get("cache-control") ?? "", /no-store/i);
    const okBody = (await okRes.json()) as {
      ok: boolean;
      triggeredNodes: string[];
      skippedNodes: string[];
    };
    assert.equal(okBody.ok, true);
    assert.ok(Array.isArray(okBody.triggeredNodes));
    assert.ok(Array.isArray(okBody.skippedNodes));

    // Immediate second admin call -> 429 cooldown with Retry-After
    const cooldownRes = await fetch(`${baseUrl}/api/storage/refresh`, {
      method: "POST",
      headers: { Authorization: `Bearer ${adminToken}` },
    });
    assert.equal(cooldownRes.status, 429);
    assert.ok(Number(cooldownRes.headers.get("retry-after")) >= 1);
  } finally {
    child.kill("SIGTERM");
    await new Promise<void>((resolve) => {
      if (child.exitCode !== null) resolve();
      else child.once("exit", () => resolve());
    });
    fs.rmSync(tmpCwd, { recursive: true, force: true });
  }

  // 2. Demo mode server rejects POST /api/storage/refresh with 403
  const demoPort = await getFreePort();
  const demoChild = spawn(process.execPath, ["server/index.ts"], {
    cwd: REPO_ROOT_MODEL_TESTS,
    env: {
      ...process.env,
      PORT: String(demoPort),
      BIND_HOST: "127.0.0.1",
      POLYDASH_DEMO: "1",
      POLYDASH_OPENROUTER_PRICING: "0",
      POLYDASH_TOKEN: adminToken,
    },
    stdio: ["ignore", "pipe", "pipe"],
  });
  try {
    await waitForHealth(demoChild, demoPort);
    const demoRes = await fetch(
      `http://127.0.0.1:${demoPort}/api/storage/refresh`,
      {
        method: "POST",
        headers: { Authorization: `Bearer ${adminToken}` },
      },
    );
    assert.equal(demoRes.status, 403);
  } finally {
    demoChild.kill("SIGTERM");
    await new Promise<void>((resolve) => {
      if (demoChild.exitCode !== null) resolve();
      else demoChild.once("exit", () => resolve());
    });
  }
});
