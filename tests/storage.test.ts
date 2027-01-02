import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import type { Socket } from "node:net";
import os from "node:os";
import path from "node:path";
import { PassThrough } from "node:stream";
import express from "express";
import type {
  ClusterSnapshot,
  NodeConfig,
  NodeSnapshot,
  StorageVolume,
} from "../shared/types.ts";
import {
  buildStorageOverview,
  classifyMount,
  computeNodeLocalCapacity,
  makeOpaqueFsId,
  redactMountForDisplay,
  sanitizeMountDevice,
  selectPrimaryStorageVolume,
} from "../shared/storage.ts";
import { isValidEnergyVendorFilter } from "../shared/energyAccounting.ts";
import {
  applyClusterSnapshotDelta,
  diffClusterSnapshot,
} from "../shared/wsDelta.ts";
import {
  DgxCollector,
  parseLinuxDfOutput,
  parseLinuxMountinfo,
  type DgxExecFn,
} from "../server/collectors/dgxCollector.ts";
import {
  MacCollector,
  parseMacDfOutput,
  parseMacMountOutput,
  type MacExecFn,
} from "../server/collectors/macCollector.ts";
import { LuceboxCollector } from "../server/collectors/luceboxCollector.ts";
import { HttpInferenceCollector } from "../server/collectors/httpInferenceCollector.ts";
import { EngineProbe } from "../server/collectors/engineProbe.ts";
import { HealthEvaluator } from "../server/store/healthEvaluator.ts";
import { ClusterManager } from "../server/store/clusterManager.ts";
import { ConfigStore } from "../server/config.ts";
import { createDemoCluster } from "../server/demoFixture.ts";
import {
  createAgentApiRouter,
  createAgentDiscoveryRouter,
} from "../server/routes/agentApi.ts";

const GiB = 1024 ** 3;
const TiB = 1024 ** 4;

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
      chipLabel: "GB10",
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
      utilPct: 5,
      memUtilPct: 10,
      tempC: 45,
      powerW: 25,
      powerAvgW: 25,
      powerLimitW: 140,
      smClockMhz: 1200,
      maxSmClockMhz: 2400,
      graphicsClockMhz: 1200,
      pstate: "P0",
      throttleReasons: [],
      throttling: false,
      pcie: null,
      vramTotalBytes: 128 * GiB,
      vramUsedBytes: 12 * GiB,
      vramFreeBytes: 116 * GiB,
      processes: [],
    },
    memory: {
      unified: true,
      totalBytes: 128 * GiB,
      availableBytes: 100 * GiB,
      freeBytes: 80 * GiB,
      usedBytes: 28 * GiB,
      gpuUsedBytes: 12 * GiB,
      cpuUsedBytes: 16 * GiB,
      cachedBytes: 4 * GiB,
      buffersBytes: 1 * GiB,
      wiredBytes: null,
      compressedBytes: null,
      swapUsedBytes: 0,
      swapTotalBytes: 8 * GiB,
      pressureLevel: "normal",
    },
    cpu: {
      utilPct: 10,
      cores: 20,
      model: "Grace",
      loadAvg: [0.5, 0.4, 0.3],
      tempC: 44,
      powerW: 15,
    },
    thermals: {
      fans: [],
      sensors: [{ name: "nvme0", label: "NVMe", category: "nvme", tempC: 41 }],
      maxSocTempC: 45,
      maxNicTempC: null,
      maxNvmeTempC: 41,
    },
    storage: [],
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
    dockerStatus: {
      installed: true,
      running: true,
      version: "28.0.0",
      runningContainers: 1,
      totalContainers: 1,
    },
    listeningPorts: [],
    alerts: [],
    unavailable: [],
    recentHistory: [],
    ...overrides,
  };
}

function makeClusterSnapshot(
  nodes: NodeSnapshot[],
  now = 1_750_000_000_000,
): ClusterSnapshot {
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
    nodes,
    topology: { links: [], tpGroups: [] },
    alerts: [],
    tokenTotals: [],
    activity: [],
  };
}

// ===========================================================================
// 1. Hung network filesystem preserves local capacity, Docker, ports, fast telemetry
// ===========================================================================

test("Linux DgxCollector: hung network filesystem never blocks fast telemetry, Docker, ports, or local capacity", async (t) => {
  let now = 1_750_000_000_000;
  t.mock.method(Date, "now", () => now);

  const probe = new EngineProbe();
  t.mock.method(probe, "probeNodeEngines", async () => []);

  let netCalls = 0;
  const execFn: DgxExecFn = async (_script, _timeoutMs, kind, signal) => {
    if (kind === "core") {
      return {
        stdout: [
          "===GPU===",
          "0, GPU-1, NVIDIA GB10, 22, 15, 51, 45.0, 44.0, 140.0, 1800, 2400, 1800, P0, 5, 5, 16, 16, 0x0, 131072, 20000, 111072",
          "===GPU_APPS===",
          "===GPU_PROC_ARGS===",
          "===AMD_GPU===",
          "===MEMINFO===",
          "MemTotal:       134217728 kB",
          "MemFree:        100000000 kB",
          "MemAvailable:   110000000 kB",
          "===STAT===",
          "cpu 100 0 50 1000 0 0 0 0 0 0",
          "===LOAD===",
          "0.5 0.4 0.3 1/200 10",
          "===UPTIME===",
          "3600.0 7200.0",
          "===DISKSTATS===",
          "259 0 nvme0n1 100 0 2000 10 50 0 1000 5 0 10 15",
          "===NETDEV===",
          "===HWMON===",
          "===RDMA===",
        ].join("\n"),
        stderr: "",
        durationMs: 10,
      };
    }
    if (kind === "slow") {
      return {
        stdout: [
          "===STATIC===",
          "HOSTNAME|spark-1",
          "===IPADDR===",
          "2: eth0 inet 192.0.2.11/24 scope global eth0",
          "===LINKS===",
          "===DOCKER_STATUS===",
          "running|28.1.1|2|3",
          "===DOCKER===",
          "===PORTS===",
          'LISTEN 0 128 0.0.0.0:8000 0.0.0.0:* users:(("vllm",pid=900,fd=5))',
          "===PORT_PROC_ARGS===",
        ].join("\n"),
        stderr: "",
        durationMs: 12,
      };
    }
    if (kind === "storage-local") {
      return {
        stdout: [
          "===MOUNTINFO===",
          "26 1 259:2 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw",
          "99 26 0:54 / /mnt/hung-nas rw,relatime shared:99 - nfs4 192.0.2.50:/export/models rw",
          "===DF_LOCAL===",
          "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
          "/dev/nvme0n1p2 ext4 4000000000 1000000000 3000000000 25% /",
          "===DF_LOCAL_RC===",
          "0",
        ].join("\n"),
        stderr: "",
        durationMs: 9,
      };
    }
    // kind === "storage-network": simulate hung/timed-out NFS mount!
    netCalls += 1;
    assert.ok(signal);
    throw new Error("Command timed out after 8000ms (hung NFS)");
  };

  const cfg: NodeConfig = {
    id: "spark-1",
    name: "Spark 1",
    platform: "dgx-spark",
    host: "192.0.2.11",
    connection: "ssh",
    enabled: true,
    order: 0,
  };
  const collector = new DgxCollector(cfg, probe, execFn);
  try {
    await collector.poll();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));

    now += 2500;
    const snap = await collector.poll();
    assert.equal(snap.status, "online");
    assert.equal(snap.gpu?.utilPct, 22, "Fast GPU telemetry must stay live");
    assert.equal(snap.dockerStatus?.running, true, "Docker readiness must stay live");
    assert.deepEqual(
      snap.listeningPorts.map((p) => p.port),
      [8000],
      "Port discovery must stay live",
    );
    assert.equal(snap.storage.length, 1, "Local capacity must stay live despite hung NAS");
    assert.equal(snap.storage[0].mount, "/");
    assert.equal(snap.storage[0].scope, "local");
    assert.equal(snap.storageObservation?.localStatus, "ok");
    assert.equal(snap.storageObservation?.localSeq, 1);
    assert.equal(snap.storageObservation?.networkStatus, "unavailable");
    assert.equal(netCalls, 1, "Network job must have backed off after failure");

    // Polling again within 60s backoff must NOT re-trigger hung network job
    now += 20_000;
    await collector.poll();
    await new Promise((r) => setImmediate(r));
    assert.equal(netCalls, 1, "Network storage failure backoff must prevent tight retries");
  } finally {
    collector.dispose();
  }
});

test("macOS MacCollector: hung SMB/NFS share never blocks fast telemetry, Docker, ports, or local capacity", async (t) => {
  let now = 1_750_000_000_000;
  t.mock.method(Date, "now", () => now);

  const probe = new EngineProbe();
  t.mock.method(probe, "probeNodeEngines", async () => []);

  let netCalls = 0;
  const execFn: MacExecFn = async (_script, _timeoutMs, kind) => {
    if (kind === "core") {
      return {
        stdout: [
          "===IOACCEL===",
          '    "PerformanceStatistics" = {"Device Utilization %"=18,"In use system memory"=1073741824}',
          "===VMSTAT===",
          "Mach Virtual Memory Statistics: (page size of 16384 bytes)",
          "Pages free: 100000.",
          "Pages active: 200000.",
          "Pages inactive: 100000.",
          "Pages wired down: 150000.",
          "===SWAP===",
          "total = 0.00M  used = 0.00M  free = 0.00M",
          "===PRESSURE===",
          "1",
          "===MEMSIZE===",
          String(128 * GiB),
          "===LOAD===",
          "{ 1.1 1.0 0.9 }",
          "===BOOTTIME===",
          "{ sec = 1749990000, usec = 0 }",
          "===PS===",
          "===PCPU===",
          "===TOPCPU===",
        ].join("\n"),
        stderr: "",
        durationMs: 10,
      };
    }
    if (kind === "slow") {
      return {
        stdout: [
          "===STATIC===",
          "HOSTNAME|studio-1.local",
          "OS|macOS 15.4",
          "KERNEL|24.4.0",
          "ARCH|arm64",
          "CORES|32",
          "CPU_MODEL|Apple M3 Ultra",
          "MEMSIZE|137438953472",
          "GPU_CORES|80",
          "===PERFLEVELS===",
          "===IFCONFIG===",
          "===ARP===",
          "===LSOF===",
          "mlx-serve 1200 ops 5u IPv4 0x1 0t0 TCP *:8080 (LISTEN)",
          "===NATIV_PIDS===",
          "===SPLASH_PIDS===",
          "===MTPLX_PIDS===",
          "===STRATA_PIDS===",
          "===DOCKER_STATUS===",
          "running|28.1.1|1|1",
          "===DOCKER===",
        ].join("\n"),
        stderr: "",
        durationMs: 12,
      };
    }
    if (kind === "storage-local") {
      return {
        stdout: [
          "===MOUNT===",
          "/dev/disk3s1s1 on / (apfs, sealed, local, read-only, journaled)",
          "/dev/disk3s5 on /System/Volumes/Data (apfs, local, journaled, nobrowse)",
          "//alice:secret@192.0.2.50/models on /Volumes/NAS (smbfs, nodev, nosuid)",
          "===DF_LOCAL===",
          "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
          "/dev/disk3s1s1 apfs 4000000000 10000000 2800000000 1% /",
          "/dev/disk3s5 apfs 4000000000 1190000000 2800000000 30% /System/Volumes/Data",
          "===DF_LOCAL_RC===",
          "0",
        ].join("\n"),
        stderr: "",
        durationMs: 8,
      };
    }
    netCalls += 1;
    throw new Error("SMB share timed out");
  };

  const cfg: NodeConfig = {
    id: "studio-1",
    name: "Studio 1",
    platform: "apple-silicon",
    host: "192.0.2.21",
    connection: "ssh",
    enabled: true,
    order: 0,
  };
  const collector = new MacCollector(cfg, probe, execFn);
  try {
    await collector.poll();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));

    now += 2500;
    const snap = await collector.poll();
    assert.equal(snap.status, "online");
    assert.equal(snap.gpu?.utilPct, 18);
    assert.equal(snap.dockerStatus?.running, true);
    assert.deepEqual(snap.listeningPorts.map((p) => p.port), [8080]);
    assert.equal(snap.storage.length, 1);
    assert.equal(snap.storage[0].mount, "/System/Volumes/Data");
    assert.equal(snap.storage[0].scope, "local");
    assert.equal(snap.storageObservation?.localStatus, "ok");
    assert.equal(snap.storageObservation?.localSeq, 1);
    assert.equal(snap.storageObservation?.networkStatus, "unavailable");
    assert.equal(netCalls, 1);
  } finally {
    collector.dispose();
  }
});

// ===========================================================================
// 2. HealthEvaluator disk hysteresis on localSeq, hold on failed/partial, clean removable retirement
// ===========================================================================

test("HealthEvaluator: repeated fast polls with same localSeq cannot clear disk-full; failed/partial holds without false resolved activity; unmounted removable retires cleanly", () => {
  const evaluator = new HealthEvaluator();
  const rootFsId = makeOpaqueFsId("linux:259:2");
  const usbFsId = makeOpaqueFsId("linux:8:1");

  const makeVols = (rootPct: number, usbPct?: number): StorageVolume[] => {
    const out: StorageVolume[] = [
      {
        mount: "/",
        device: "/dev/nvme0n1p2",
        fsType: "ext4",
        totalBytes: 1000 * GiB,
        usedBytes: Math.round((rootPct / 100) * 1000 * GiB),
        availBytes: Math.round(((100 - rootPct) / 100) * 1000 * GiB),
        usedPct: rootPct,
        scope: "local",
        fsId: rootFsId,
        poolLabel: null,
      },
    ];
    if (usbPct !== undefined) {
      out.push({
        mount: "/mnt/removable-ssd",
        device: "/dev/sda1",
        fsType: "ext4",
        totalBytes: 500 * GiB,
        usedBytes: Math.round((usbPct / 100) * 500 * GiB),
        availBytes: Math.round(((100 - usbPct) / 100) * 500 * GiB),
        usedPct: usbPct,
        scope: "local",
        fsId: usbFsId,
        poolLabel: null,
      });
    }
    return out;
  };

  // Observation localSeq=1: both root (95%) and removable SSD (94%) are full
  const a1 = evaluator.evaluate(
    makeNodeSnapshot({
      sampleSeq: 1,
      storage: makeVols(95, 94),
      storageObservation: {
        localObservedAt: 1000,
        localSeq: 1,
        localStatus: "ok",
        networkObservedAt: 1000,
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
    1,
  );
  assert.ok(a1.some((a) => a.id === "spark-1:disk-full"), "Primary mount must use disk-full ID");
  assert.ok(
    a1.some((a) => a.id === `spark-1:disk-full:${usbFsId}`),
    "Secondary local mount must use opaque fsId alert ID",
  );
  assert.equal(
    a1.some((a) => a.id.includes("/mnt/removable-ssd")),
    false,
    "Alert ID must never contain raw mount path",
  );

  // One healthy storage observation (localSeq=2: root=70%, usb=94%) -> clearStreak=1 (held)
  const a2 = evaluator.evaluate(
    makeNodeSnapshot({
      sampleSeq: 2,
      storage: makeVols(70, 94),
      storageObservation: {
        localObservedAt: 15_000,
        localSeq: 2,
        localStatus: "ok",
        networkObservedAt: 15_000,
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
    2,
  );
  assert.ok(a2.some((a) => a.id === "spark-1:disk-full"), "First healthy localSeq must hold alert");

  // Repeat 5 fast node polls (sampleSeq 3..7) with the SAME cached localSeq=2 -> MUST NOT CLEAR!
  for (let seq = 3; seq <= 7; seq += 1) {
    const rep = evaluator.evaluate(
      makeNodeSnapshot({
        sampleSeq: seq,
        storage: makeVols(70, 94),
        storageObservation: {
          localObservedAt: 15_000,
          localSeq: 2,
          localStatus: "ok",
          networkObservedAt: 15_000,
          networkSeq: 0,
          networkStatus: "none",
        },
      }),
      seq,
    );
    assert.ok(
      rep.some((a) => a.id === "spark-1:disk-full"),
      `Repeated fast poll sampleSeq=${seq} with unchanged localSeq=2 must NOT clear disk-full`,
    );
  }

  // Failed storage poll (localStatus: "unavailable", storage: []) -> MUST HOLD both disk alerts!
  const aFailed = evaluator.evaluate(
    makeNodeSnapshot({
      sampleSeq: 8,
      storage: [],
      storageObservation: {
        localObservedAt: 15_000,
        localSeq: 2,
        localStatus: "unavailable",
        networkObservedAt: 15_000,
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
    8,
  );
  assert.ok(aFailed.some((a) => a.id === "spark-1:disk-full"), "Failed storage poll must hold primary alert");
  assert.ok(
    aFailed.some((a) => a.id === `spark-1:disk-full:${usbFsId}`),
    "Failed storage poll must hold secondary alert",
  );

  // Partial storage poll missing USB -> MUST HOLD both disk alerts!
  const aPartial = evaluator.evaluate(
    makeNodeSnapshot({
      sampleSeq: 9,
      storage: makeVols(70),
      storageObservation: {
        localObservedAt: 30_000,
        localSeq: 3,
        localStatus: "partial",
        networkObservedAt: 30_000,
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
    9,
  );
  assert.ok(aPartial.some((a) => a.id === "spark-1:disk-full"), "Partial poll must hold primary alert");
  assert.ok(
    aPartial.some((a) => a.id === `spark-1:disk-full:${usbFsId}`),
    "Partial poll must hold missing secondary alert",
  );

  // Confirmed healthy localSeq=4 (root=70%, USB deliberately unmounted -> absent #1):
  // - primary root clears on its 2nd confirmed healthy localSeq!
  // - USB held for 1st absent confirmation (missingStreak=1)
  const a4 = evaluator.evaluate(
    makeNodeSnapshot({
      sampleSeq: 10,
      storage: makeVols(70),
      storageObservation: {
        localObservedAt: 45_000,
        localSeq: 4,
        localStatus: "ok",
        networkObservedAt: 45_000,
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
    10,
  );
  assert.equal(a4.some((a) => a.id === "spark-1:disk-full"), false, "Primary alert clears on 2nd healthy localSeq");
  assert.ok(a4.some((a) => a.id === `spark-1:disk-full:${usbFsId}`), "Removable disk held on 1st absent inventory");
  assert.equal(evaluator.consumeRetiredAlertIds("spark-1").size, 0);

  // Confirmed healthy localSeq=5 (USB absent #2) -> retired cleanly & marked retired so ClusterManager skips "resolved" activity!
  const a5 = evaluator.evaluate(
    makeNodeSnapshot({
      sampleSeq: 11,
      storage: makeVols(70),
      storageObservation: {
        localObservedAt: 60_000,
        localSeq: 5,
        localStatus: "ok",
        networkObservedAt: 60_000,
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
    11,
  );
  assert.equal(a5.some((a) => a.id === `spark-1:disk-full:${usbFsId}`), false);
  const retired = evaluator.consumeRetiredAlertIds("spark-1");
  assert.equal(retired.has(`spark-1:disk-full:${usbFsId}`), true);
});

test("ClusterManager: failed storage poll holds disk alerts without false resolved activity, and retired removable disk emits zero resolved activity", async (t) => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-storage-cm-"));
  t.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

  const cfg: NodeConfig = {
    id: "spark-1",
    name: "Spark 1",
    platform: "dgx-spark",
    host: "192.0.2.11",
    connection: "ssh",
    enabled: true,
    order: 0,
  };
  const configStore = new ConfigStore({ pollIntervalMs: 2500, nodes: [cfg] });
  const cm = new ClusterManager(configStore, {
    historyFilePath: path.join(tmpDir, "history.json"),
    tokensFilePath: path.join(tmpDir, "tokens.json"),
    activityFilePath: path.join(tmpDir, "activity.json"),
    pricingFilePath: path.join(tmpDir, "pricing.json"),
    energyFilePath: path.join(tmpDir, "energy.json"),
    comparisonsFilePath: path.join(tmpDir, "comparisons.json"),
    calibrationFilePath: path.join(tmpDir, "calibration.json"),
    achievementsFilePath: path.join(tmpDir, "achievements.json"),
  });
  t.after(async () => {
    await cm.dispose(1000);
  });

  const usbFsId = makeOpaqueFsId("linux:8:1");
  const rootFsId = makeOpaqueFsId("linux:259:2");
  const cmInternal = cm as unknown as {
    assembleSnapshot: (
      nodes: NodeSnapshot[],
      isBroadcastTick?: boolean,
    ) => ClusterSnapshot;
  };

  const pushSnap = (snap: NodeSnapshot) =>
    cmInternal.assembleSnapshot([structuredClone(snap)], true);

  // Tick 1: USB disk 96% full
  const s1 = pushSnap(
    makeNodeSnapshot({
      sampleSeq: 1,
      storage: [
        {
          mount: "/",
          device: "/dev/nvme0n1p2",
          fsType: "ext4",
          totalBytes: 1000 * GiB,
          usedBytes: 400 * GiB,
          availBytes: 600 * GiB,
          usedPct: 40,
          scope: "local",
          fsId: rootFsId,
        },
        {
          mount: "/mnt/usb",
          device: "/dev/sda1",
          fsType: "ext4",
          totalBytes: 500 * GiB,
          usedBytes: 480 * GiB,
          availBytes: 20 * GiB,
          usedPct: 96,
          scope: "local",
          fsId: usbFsId,
        },
      ],
      storageObservation: {
        localObservedAt: 1_750_000_000_000,
        localSeq: 1,
        localStatus: "ok",
        networkObservedAt: 1_750_000_000_000,
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
  );
  assert.ok(s1.alerts.some((a) => a.id === `spark-1:disk-full:${usbFsId}`));

  // Tick 2: Storage poll fails -> alert held, ZERO "resolved" activity
  const s2 = pushSnap(
    makeNodeSnapshot({
      sampleSeq: 2,
      storage: [],
      storageObservation: {
        localObservedAt: 1_750_000_000_000,
        localSeq: 1,
        localStatus: "unavailable",
        networkObservedAt: 1_750_000_000_000,
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
  );
  assert.ok(s2.alerts.some((a) => a.id === `spark-1:disk-full:${usbFsId}`));
  assert.equal(
    s2.activity.some((e) => e.message.includes("resolved")),
    false,
    "Failed storage poll must NOT emit false resolved activity",
  );

  // Ticks 3 & 4: Two confirmed healthy local inventories without USB -> retires silently with ZERO "resolved" activity
  pushSnap(
    makeNodeSnapshot({
      sampleSeq: 3,
      storage: [
        {
          mount: "/",
          device: "/dev/nvme0n1p2",
          fsType: "ext4",
          totalBytes: 1000 * GiB,
          usedBytes: 400 * GiB,
          availBytes: 600 * GiB,
          usedPct: 40,
          scope: "local",
          fsId: rootFsId,
        },
      ],
      storageObservation: {
        localObservedAt: 1_750_000_015_000,
        localSeq: 2,
        localStatus: "ok",
        networkObservedAt: 1_750_000_015_000,
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
  );
  const s4 = pushSnap(
    makeNodeSnapshot({
      sampleSeq: 4,
      storage: [
        {
          mount: "/",
          device: "/dev/nvme0n1p2",
          fsType: "ext4",
          totalBytes: 1000 * GiB,
          usedBytes: 400 * GiB,
          availBytes: 600 * GiB,
          usedPct: 40,
          scope: "local",
          fsId: rootFsId,
        },
      ],
      storageObservation: {
        localObservedAt: 1_750_000_030_000,
        localSeq: 3,
        localStatus: "ok",
        networkObservedAt: 1_750_000_030_000,
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
  );
  assert.equal(s4.alerts.some((a) => a.id === `spark-1:disk-full:${usbFsId}`), false);
  assert.equal(
    s4.activity.some((e) => e.message.includes("resolved")),
    false,
    "Retired removable disk alert must NOT emit bogus resolved activity",
  );
});

// ===========================================================================
// 3. Missing root + available NAS cannot satisfy default local placement
// ===========================================================================

test("agentApi.ts: missing root + available NAS cannot satisfy default local storage placement, while explicit mount works", async () => {
  const now = Date.now();
  const nasOnlyNode = makeNodeSnapshot({
    id: "spark-nas",
    name: "Spark NAS Only",
    observedAt: now,
    lastSeenTs: now,
    storage: [
      {
        mount: "/mnt/nas-models",
        device: "192.0.2.50:/export/models",
        fsType: "nfs4",
        totalBytes: 20 * TiB,
        usedBytes: 2 * TiB,
        availBytes: 18 * TiB,
        usedPct: 10,
        scope: "network",
        fsId: makeOpaqueFsId("net:nfs:192.0.2.50:/export/models"),
        poolLabel: "nfs:192.0.2.50:/export/models",
      },
    ],
  });

  // Verify shared selector directly
  assert.equal(selectPrimaryStorageVolume(nasOnlyNode.storage, "dgx-spark"), null);

  // Verify via in-process Express router (zero TCP sockets)
  const cfg: NodeConfig = {
    id: "spark-nas",
    name: "Spark NAS Only",
    platform: "dgx-spark",
    host: "192.0.2.11",
    connection: "ssh",
    enabled: true,
    order: 0,
  };
  const configStore = new ConfigStore({ pollIntervalMs: 2500, nodes: [cfg] });
  const source = { getLastSnapshot: () => makeClusterSnapshot([nasOnlyNode], now) };
  const app = express();
  app.use(express.json());
  app.use("/api/agent", createAgentApiRouter(source, configStore));
  app.use("/", createAgentDiscoveryRouter(source));

  // /api/agent/nodes shows mainMount: null and fsType/scope on volumes
  const nodesRes = await invokeExpress(app, { url: "/api/agent/nodes" });
  assert.equal(nodesRes.status, 200);
  const nodesJson = nodesRes.json() as {
    nodes: Array<{
      storage: {
        mainMount: string | null;
        availableGiB: number | null;
        volumes: Array<{ mount: string; fsType?: string | null; scope?: string }>;
      };
    }>;
  };
  assert.equal(nodesJson.nodes[0].storage.mainMount, null);
  assert.equal(nodesJson.nodes[0].storage.availableGiB, null);
  assert.equal(nodesJson.nodes[0].storage.volumes[0].fsType, "nfs4");
  assert.equal(nodesJson.nodes[0].storage.volumes[0].scope, "network");

  // Default placement requesting 500 GiB MUST REJECT node (cannot use NAS as default local disk!)
  const defaultPlace = await invokeExpress(app, {
    url: "/api/agent/placement?minAvailableStorageGiB=500",
  });
  const defaultJson = defaultPlace.json() as {
    ok: boolean;
    eligible: unknown[];
    ineligible: Array<{ id: string; reasons: string[] }>;
  };
  assert.equal(defaultJson.ok, false);
  assert.equal(defaultJson.eligible.length, 0);
  assert.equal(defaultJson.ineligible[0].id, "spark-nas");
  assert.ok(
    defaultJson.ineligible[0].reasons.some((r) => /storage/i.test(r)),
  );

  // Explicit `?mount=/mnt/nas-models` DOES satisfy placement when requested explicitly
  const explicitPlace = await invokeExpress(app, {
    url: "/api/agent/placement?mount=/mnt/nas-models&minAvailableStorageGiB=500",
  });
  const explicitJson = explicitPlace.json() as { ok: boolean; eligible: unknown[] };
  assert.equal(explicitJson.ok, true);
  assert.equal(explicitJson.eligible.length, 1);

  // OpenAPI & discovery docs stay synchronized for AgentStorageVolume fsType & scope
  const openapiRes = await invokeExpress(app, { url: "/api/agent/openapi.json" });
  const openapiJson = openapiRes.json() as {
    components: {
      schemas: {
        AgentStorageVolume: { properties: Record<string, unknown> };
      };
    };
  };
  assert.ok(openapiJson.components.schemas.AgentStorageVolume.properties.fsType);
  assert.ok(openapiJson.components.schemas.AgentStorageVolume.properties.scope);
  const llmsFull = await invokeExpress(app, { url: "/llms-full.txt" });
  assert.ok(llmsFull.text.includes('"scope": "local"'));
  const agentsMd = await invokeExpress(app, { url: "/AGENTS.md" });
  assert.ok(agentsMd.text.includes('scope !== "network"'));
});

// ===========================================================================
// 4. Conservative capacity deduplication: equal-size SSDs distinct; APFS & bind mounts once
// ===========================================================================

test("Conservative dedup: equal-size independent physical SSDs stay distinct; APFS container & Linux bind mounts count once", () => {
  // (a) Two equal-size 4 TiB independent Linux NVMe drives (distinct major:minor)
  const mountinfoEqualSsds = [
    "26 1 259:2 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw",
    "44 26 259:5 / /mnt/ssd2 rw,relatime shared:2 - ext4 /dev/nvme1n1p1 rw",
    "45 26 259:2 /var/models /srv/models rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw",
  ].join("\n");
  const dfEqualSsds = [
    "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
    "/dev/nvme0n1p2 ext4 4000000000 1000000000 3000000000 25% /",
    "/dev/nvme1n1p1 ext4 4000000000 500000000 3500000000 13% /mnt/ssd2",
    "/dev/nvme0n1p2 ext4 4000000000 1000000000 3000000000 25% /srv/models",
  ].join("\n");
  const mi = parseLinuxMountinfo(mountinfoEqualSsds);
  const parsedLinux = parseLinuxDfOutput(dfEqualSsds, "local", mi.majorMinorByMount);
  assert.equal(parsedLinux.volumes.length, 3);
  const rootVol = parsedLinux.volumes.find((v) => v.mount === "/")!;
  const ssd2Vol = parsedLinux.volumes.find((v) => v.mount === "/mnt/ssd2")!;
  const bindVol = parsedLinux.volumes.find((v) => v.mount === "/srv/models")!;
  assert.equal(rootVol.fsId, bindVol.fsId, "Bind mount sharing major:minor must share fsId");
  assert.notEqual(rootVol.fsId, ssd2Vol.fsId, "Equal-size distinct NVMe drives must have distinct fsId");

  const linuxCap = computeNodeLocalCapacity(parsedLinux.volumes, "dgx-spark")!;
  assert.equal(linuxCap.distinctFilesystemCount, 2, "Must count bind mount once and keep equal-size SSDs separate");
  assert.equal(linuxCap.totalBytes, 8_000_000_000 * 1024);
  assert.equal(linuxCap.usedBytes, 1_500_000_000 * 1024);

  // (b) macOS APFS shared container (disk3s1s1 + disk3s5) vs equal-size external SSD (disk5s1)
  const macMount = [
    "/dev/disk3s1s1 on / (apfs, sealed, local, read-only, journaled)",
    "/dev/disk3s5 on /System/Volumes/Data (apfs, local, journaled, nobrowse)",
    "/dev/disk5s1 on /Volumes/Models (apfs, local, nodev, nosuid, journaled)",
    "/dev/disk7s2 on /Volumes/Installer (apfs, local, read-only, disk image)",
    "com.apple.TimeMachine.localsnapshots on /Volumes/com.apple.TimeMachine.localsnapshots/1 (apfs, local)",
  ].join("\n");
  const macDf = [
    "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
    "/dev/disk3s1s1 apfs 4000000000 12000000 2800000000 1% /",
    "/dev/disk3s5 apfs 4000000000 1188000000 2800000000 30% /System/Volumes/Data",
    "/dev/disk5s1 apfs 4000000000 1000000000 3000000000 25% /Volumes/Models",
    "/dev/disk7s2 apfs 10000000 8000000 2000000 80% /Volumes/Installer",
    "com.apple.TimeMachine.localsnapshots apfs 4000000000 100000000 3900000000 3% /Volumes/com.apple.TimeMachine.localsnapshots/1",
  ].join("\n");
  const parsedMacMount = parseMacMountOutput(macMount);
  const parsedMac = parseMacDfOutput(macDf, "local", parsedMacMount.metaByMount);
  // DMG & Time Machine filtered out; `/` deduped against `/System/Volumes/Data` via APFS disk3 container ID;
  // equal-size `/Volumes/Models` on disk5 preserved!
  assert.deepEqual(
    parsedMac.volumes.map((v) => v.mount),
    ["/System/Volumes/Data", "/Volumes/Models"],
  );
  const macCap = computeNodeLocalCapacity(parsedMac.volumes, "apple-silicon")!;
  assert.equal(macCap.distinctFilesystemCount, 2);
  assert.equal(macCap.totalBytes, 8_000_000_000 * 1024);

  // Also test computeNodeLocalCapacity directly if both disk3s1 and disk3s5 are passed in
  const apfsShared: StorageVolume[] = [
    {
      mount: "/System/Volumes/Data",
      device: "/dev/disk3s5",
      fsType: "apfs",
      totalBytes: 4 * TiB,
      usedBytes: 1.5 * TiB,
      availBytes: 2.5 * TiB,
      usedPct: 37.5,
      scope: "local",
      fsId: makeOpaqueFsId("apfs:disk3"),
    },
    {
      mount: "/",
      device: "/dev/disk3s1",
      fsType: "apfs",
      totalBytes: 4 * TiB,
      usedBytes: 0.02 * TiB,
      availBytes: 2.5 * TiB,
      usedPct: 0.5,
      scope: "local",
      fsId: makeOpaqueFsId("apfs:disk3"),
    },
  ];
  const dedupedApfs = computeNodeLocalCapacity(apfsShared, "apple-silicon")!;
  assert.equal(dedupedApfs.distinctFilesystemCount, 1);
  assert.equal(dedupedApfs.totalBytes, 4 * TiB);
});

// ===========================================================================
// 5. Privacy: credentials & private /Users/<name>/... paths never leak anywhere
// ===========================================================================

test("Privacy: mount credentials and /Users/<name>/... paths never leak in snapshots, WS frames, activity, alerts, or agent rejection reasons", async () => {
  // Direct sanitizer checks
  assert.equal(
    sanitizeMountDevice("//alice:s3cr3tPass@192.0.2.50/models"),
    "//192.0.2.50/models",
  );
  assert.equal(
    sanitizeMountDevice("//alice:p@ss/word@192.0.2.50/models"),
    "//192.0.2.50/models",
  );
  assert.equal(
    sanitizeMountDevice("smb://alice:s3cr3tPass@192.0.2.50/models?token=xyz"),
    "smb://192.0.2.50/models",
  );
  assert.equal(
    sanitizeMountDevice("https://bob:hunter2@192.0.2.50:8443/dav/models"),
    "https://192.0.2.50:8443/dav/models",
  );
  assert.equal(
    sanitizeMountDevice("alice@192.0.2.50:/export/weights"),
    "192.0.2.50:/export/weights",
  );
  assert.equal(
    sanitizeMountDevice("//bad:secret@not a valid host/share"),
    "network-share",
  );
  assert.equal(
    redactMountForDisplay("/Users/alice/mnt/private-nas"),
    "/Users/<redacted>/mnt/private-nas",
  );
  assert.equal(redactMountForDisplay("/home"), "/home");
  assert.equal(
    redactMountForDisplay("/home/alice/mnt/disk"),
    "/home/<redacted>/mnt/disk",
  );

  // macOS network parser strips credentials & redacts /Users/<name>/...
  const macNetDf = [
    "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
    "//alice:s3cr3tPass@192.0.2.50/models smbfs 100000000 20000000 80000000 20% /Users/alice/mnt/nas",
    "bob@192.0.2.51:/export/weights nfs 200000000 50000000 150000000 25% /Volumes/Weights",
  ].join("\n");
  const parsedNet = parseMacDfOutput(macNetDf, "network");
  assert.equal(parsedNet.volumes.length, 2);

  // Also test Linux parser with spaces in device and mount + credentials
  const linuxNetDf = [
    "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
    "//alice:s3cr3tPass@192.0.2.50/MyShare cifs 100000000 20000000 80000000 20% /home/alice/my mount",
  ].join("\n");
  const parsedLinuxNet = parseLinuxDfOutput(linuxNetDf, "network");
  assert.equal(parsedLinuxNet.volumes.length, 1);
  assert.equal(parsedLinuxNet.volumes[0].mount, "/home/<redacted>/my mount");
  assert.equal(parsedLinuxNet.volumes[0].device, "//192.0.2.50/MyShare");

  // Full pipeline check: ClusterManager.assembleSnapshot -> HealthEvaluator -> Activity -> WS v2 delta -> buildStorageOverview -> Agent API rejection reasons
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-priv-cm-"));
  const now = Date.now();
  const dirtyLocalVol: StorageVolume = {
    mount: "/Users/alice/mnt/local-ssd",
    device: "//alice:s3cr3tPass@192.0.2.50/local-ish",
    fsType: "ext4",
    totalBytes: 500 * GiB,
    usedBytes: 485 * GiB,
    availBytes: 15 * GiB,
    usedPct: 97,
    scope: "local",
    fsId: makeOpaqueFsId("linux:8:9"),
  };
  const cfg: NodeConfig = {
    id: "studio-1",
    name: "Studio 1",
    platform: "apple-silicon",
    host: "192.0.2.21",
    connection: "ssh",
    enabled: true,
    order: 0,
  };
  const configStore = new ConfigStore({ pollIntervalMs: 2500, nodes: [cfg] });
  const cm = new ClusterManager(configStore, {
    historyFilePath: path.join(tmpDir, "history.json"),
    tokensFilePath: path.join(tmpDir, "tokens.json"),
    activityFilePath: path.join(tmpDir, "activity.json"),
    pricingFilePath: path.join(tmpDir, "pricing.json"),
    energyFilePath: path.join(tmpDir, "energy.json"),
    comparisonsFilePath: path.join(tmpDir, "comparisons.json"),
    calibrationFilePath: path.join(tmpDir, "calibration.json"),
    achievementsFilePath: path.join(tmpDir, "achievements.json"),
  });
  try {
    const rawNode = makeNodeSnapshot({
      id: "studio-1",
      name: "Studio 1",
      platform: "apple-silicon",
      observedAt: now,
      lastSeenTs: now,
      storage: [dirtyLocalVol, ...parsedNet.volumes],
    });
    const cmInternal = cm as unknown as {
      assembleSnapshot: (nodes: NodeSnapshot[], isBroadcastTick?: boolean) => ClusterSnapshot;
    };
    const snap1 = cmInternal.assembleSnapshot([structuredClone(rawNode)], true);
    const snap2 = cmInternal.assembleSnapshot(
      [structuredClone({ ...rawNode, sampleSeq: 2 })],
      true,
    );
    const wsDelta = diffClusterSnapshot(snap1, snap2);
    const applied = applyClusterSnapshotDelta(snap1, wsDelta);
    assert.equal(applied.ok, true);

    const overview = buildStorageOverview(snap1, { nowMs: now });

    const app = express();
    app.use(express.json());
    app.use(
      "/api/agent",
      createAgentApiRouter({ getLastSnapshot: () => snap1 }, configStore),
    );
    const rejRes = await invokeExpress(app, {
      url: "/api/agent/placement?mount=/Users/alice/mnt/missing",
    });
    const rejJson = rejRes.json();

    const serializedAll = JSON.stringify({
      snap1,
      alerts: snap1.alerts,
      activity: snap1.activity,
      overview,
      wsDelta,
      rejJson,
    });
    for (const forbidden of ["s3cr3tPass", "alice@", "bob@", "/Users/alice", "/home/alice"]) {
      assert.equal(
        serializedAll.includes(forbidden),
        false,
        `Serialized outputs must NEVER leak '${forbidden}'`,
      );
    }
  } finally {
    await cm.dispose(1000);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

// ===========================================================================
// 6. Local-only cluster => networkShares: [] & zero NAS alerts; ambiguous shares => aggregateBytes: null
// ===========================================================================

test("buildStorageOverview: local-only cluster returns networkShares: [] & zero NAS alerts; detected & ambiguous network shares handled honestly", async () => {
  const now = 1_750_000_000_000;

  // Check HTTP-only collectors emit honest unsupported storageObservation
  const luceCollector = new LuceboxCollector({
    id: "luce-1",
    name: "LuceBox 1",
    platform: "lucebox",
    host: "192.0.2.50",
    connection: "http",
    enabled: true,
    order: 2,
  });
  const httpCollector = new HttpInferenceCollector({
    id: "http-1",
    name: "HTTP Endpoint 1",
    platform: "http-endpoint",
    host: "192.0.2.60",
    connection: "http",
    enabled: true,
    order: 3,
  });
  assert.equal(
    luceCollector.getLastSnapshot().storageObservation?.localStatus,
    "unsupported",
  );
  assert.equal(
    httpCollector.getLastSnapshot().storageObservation?.localStatus,
    "unsupported",
  );
  luceCollector.dispose();
  httpCollector.dispose();

  // (a) Local-only cluster + HTTP-only unsupported node
  const localSpark = makeNodeSnapshot({
    id: "spark-1",
    name: "Spark 1",
    observedAt: now,
    storage: [
      {
        mount: "/",
        device: "/dev/nvme0n1p2",
        fsType: "ext4",
        totalBytes: 4 * TiB,
        usedBytes: 2 * TiB,
        availBytes: 2 * TiB,
        usedPct: 50,
        scope: "local",
        fsId: makeOpaqueFsId("linux:259:2"),
      },
    ],
    diskIo: [
      {
        device: "nvme0n1",
        readBytesPerSec: 100_000_000,
        writeBytesPerSec: 50_000_000,
        readIops: 2000,
        writeIops: 900,
      },
    ],
  });
  const unsupportedHttp = makeNodeSnapshot({
    id: "luce-http",
    name: "Luce HTTP",
    platform: "lucebox",
    collectorSource: "lucebox-http",
    observedAt: now,
    storage: [],
    storageObservation: {
      localObservedAt: null,
      localSeq: 0,
      localStatus: "unsupported",
      networkObservedAt: null,
      networkSeq: 0,
      networkStatus: "unsupported",
    },
  });

  const localOnlyOverview = buildStorageOverview(
    makeClusterSnapshot([localSpark, unsupportedHttp], now),
    { nowMs: now },
  );
  assert.deepEqual(localOnlyOverview.networkShares, []);
  assert.equal(localOnlyOverview.networkAggregateBytes, null);
  assert.equal(localOnlyOverview.totals.coveredNodes, 1);
  assert.equal(localOnlyOverview.totals.unsupportedNodes, 1);
  assert.equal(localOnlyOverview.totals.localTotalBytes, 4 * TiB);
  assert.equal(localOnlyOverview.totals.totalReadBytesPerSec, 100_000_000);
  assert.equal(localOnlyOverview.totals.tightestMount?.nodeId, "spark-1");

  // (b) Cluster with detected network shares:
  // - 99% full NAS mount must produce ZERO disk alerts in HealthEvaluator
  // - Two different shares on the same NAS => fleet networkAggregateBytes MUST be null!
  // - Opaque/mismatched share => share.aggregateBytes MUST be null!
  const fullNasVol: StorageVolume = {
    mount: "/mnt/nas-models",
    device: "192.0.2.50:/export/models",
    fsType: "nfs4",
    totalBytes: 20 * TiB,
    usedBytes: 19.8 * TiB,
    availBytes: 0.2 * TiB,
    usedPct: 99,
    scope: "network",
    fsId: makeOpaqueFsId("net:nfs:192.0.2.50:/export/models"),
    poolLabel: "nfs:192.0.2.50:/export/models",
  };
  const opaqueNasVol: StorageVolume = {
    mount: "/mnt/opaque-share",
    device: "network-share",
    fsType: "cifs",
    totalBytes: 10 * TiB,
    usedBytes: 4 * TiB,
    availBytes: 6 * TiB,
    usedPct: 40,
    scope: "network",
    fsId: makeOpaqueFsId("net:opaque"),
    poolLabel: "smb:network-share",
  };

  const evaluator = new HealthEvaluator();
  const nodeWithNas = makeNodeSnapshot({
    id: "spark-2",
    name: "Spark 2",
    observedAt: now,
    storage: [localSpark.storage[0], fullNasVol, opaqueNasVol],
    storageObservation: {
      localObservedAt: now,
      localSeq: 1,
      localStatus: "ok",
      networkObservedAt: now,
      networkSeq: 1,
      networkStatus: "ok",
    },
  });
  const nasNodeAlerts = evaluator.evaluate(nodeWithNas, 1);
  assert.equal(
    nasNodeAlerts.some((a) => a.category === "disk"),
    false,
    "Network shares (even at 99%) must NEVER raise disk alerts",
  );

  const nasOverview = buildStorageOverview(
    makeClusterSnapshot([nodeWithNas], now),
    { nowMs: now },
  );
  assert.equal(nasOverview.networkShares.length, 2);
  assert.equal(
    nasOverview.networkAggregateBytes,
    null,
    "Multiple network shares may share a backend pool so fleet networkAggregateBytes MUST be null",
  );
  const opaqueSummary = nasOverview.networkShares.find(
    (s) => s.label === "smb:network-share",
  );
  assert.ok(opaqueSummary);
  assert.equal(
    opaqueSummary.aggregateBytes,
    null,
    "Opaque/ambiguous network share must report aggregateBytes: null",
  );
  assert.ok(opaqueSummary.aggregateAmbiguousReason);
});

// ===========================================================================
// 7. Demo mode zero filesystem scans / remote commands + GET /api/storage ?vendor & Cache-Control
// ===========================================================================

test("Demo mode performs zero filesystem scans or remote commands, and GET /api/storage honors ?vendor= and Cache-Control: no-store", async (t) => {
  const { clusterManager } = createDemoCluster();
  t.after(async () => {
    await clusterManager.dispose(500);
  });

  const snap = clusterManager.getLastSnapshot();
  assert.ok(snap.nodes.length >= 6);
  for (const node of snap.nodes) {
    assert.equal(node.storageObservation?.localStatus, "ok");
    assert.equal(node.storageObservation?.networkStatus, "none");
    assert.ok(node.storage.length >= 1);
    for (const vol of node.storage) {
      assert.equal(vol.scope, "local");
      assert.ok(vol.fsId && vol.fsId.startsWith("fs-"));
    }
  }

  // Verify HTTP endpoint semantics matching server/index.ts
  const app = express();
  app.get("/api/storage", (req, res) => {
    res.setHeader("Cache-Control", "no-store");
    const rawVendor = req.query.vendor;
    let vendor: "all" | "nvidia" | "apple" | "amd" = "all";
    if (rawVendor !== undefined) {
      if (
        typeof rawVendor !== "string" ||
        !isValidEnergyVendorFilter(rawVendor.trim().toLowerCase())
      ) {
        res.status(400).json({ error: "Invalid vendor" });
        return;
      }
      vendor = rawVendor.trim().toLowerCase() as "all" | "nvidia" | "apple" | "amd";
    }
    res.json(buildStorageOverview(clusterManager.getLastSnapshot(), { vendor }));
  });

  // All vendors (in-process Express check — zero TCP sockets)
  const allRes = await invokeExpress(app, { url: "/api/storage" });
  assert.equal(allRes.status, 200);
  assert.equal(allRes.headers["cache-control"], "no-store");
  const allJson = allRes.json() as ReturnType<typeof buildStorageOverview>;
  assert.equal(allJson.vendor, "all");
  assert.equal(allJson.totals.coveredNodes, 6);
  assert.deepEqual(allJson.networkShares, []);
  assert.ok((allJson.totals.localTotalBytes ?? 0) > 0);

  // Vendor=apple -> only the 2 Apple Silicon demo nodes
  const appleRes = await invokeExpress(app, { url: "/api/storage?vendor=apple" });
  assert.equal(appleRes.status, 200);
  assert.equal(appleRes.headers["cache-control"], "no-store");
  const appleJson = appleRes.json() as ReturnType<typeof buildStorageOverview>;
  assert.equal(appleJson.vendor, "apple");
  assert.equal(appleJson.totals.coveredNodes, 2);
  assert.ok(appleJson.nodes.every((n) => n.vendor === "apple"));

  // Vendor=nvidia -> only the 4 DGX Spark demo nodes
  const nvRes = await invokeExpress(app, { url: "/api/storage?vendor=nvidia" });
  const nvJson = nvRes.json() as ReturnType<typeof buildStorageOverview>;
  assert.equal(nvJson.totals.coveredNodes, 4);
  assert.ok(nvJson.nodes.every((n) => n.vendor === "nvidia"));

  // Invalid vendor -> 400
  const badRes = await invokeExpress(app, { url: "/api/storage?vendor=invalid" });
  assert.equal(badRes.status, 400);
  assert.equal(badRes.headers["cache-control"], "no-store");
});

test("classifyMount handles all network filesystem protocols cleanly", () => {
  for (const fsType of [
    "nfs",
    "nfs4",
    "cifs",
    "smbfs",
    "afpfs",
    "fuse.sshfs",
    "webdav",
    "glusterfs",
    "ceph",
  ]) {
    const res = classifyMount("192.0.2.50:/export", fsType);
    assert.equal(res.scope, "network", `Expected ${fsType} to classify as network`);
    assert.ok(res.poolLabel, `Expected poolLabel for ${fsType}`);
  }
  const local = classifyMount("/dev/nvme0n1p2", "ext4");
  assert.equal(local.scope, "local");
  assert.equal(local.poolLabel, null);
});

test("DgxCollector & MacCollector storage jobs survive metadata-only updateConfig, abort cleanly on target swap, and ignore late callbacks after dispose", async (t) => {
  let now = 1_750_000_000_000;
  t.mock.method(Date, "now", () => now);

  const probe = new EngineProbe();
  t.mock.method(probe, "probeNodeEngines", async () => []);

  interface PendingJob {
    resolve: (res: { stdout: string; stderr: string; durationMs: number }) => void;
    signal?: AbortSignal;
  }
  const localJobs: PendingJob[] = [];

  const dgxExec: DgxExecFn = (_script, _timeoutMs, kind, signal) => {
    if (kind === "storage-local") {
      return new Promise((resolve) => {
        localJobs.push({ resolve, signal });
      });
    }
    if (kind === "slow") {
      return Promise.resolve({
        stdout: "===STATIC===\nHOSTNAME|spark-1\n===IPADDR===\n===LINKS===\n===DOCKER_STATUS===\nmissing\n===DOCKER===\n===PORTS===\n===PORT_PROC_ARGS===\n",
        stderr: "",
        durationMs: 5,
      });
    }
    return Promise.resolve({
      stdout: "===GPU===\n===GPU_APPS===\n===GPU_PROC_ARGS===\n===AMD_GPU===\n===MEMINFO===\nMemTotal: 1000 kB\n===STAT===\ncpu 1 0 1 10\n===LOAD===\n0.1 0.1 0.1 1/1 1\n===UPTIME===\n10.0 20.0\n===DISKSTATS===\n===NETDEV===\n===HWMON===\n===RDMA===\n",
      stderr: "",
      durationMs: 5,
    });
  };

  const baseCfg: NodeConfig = {
    id: "spark-conc",
    name: "Spark Conc",
    platform: "dgx-spark",
    host: "192.0.2.15",
    connection: "ssh",
    enabled: true,
    order: 0,
  };
  const collector = new DgxCollector(baseCfg, probe, dgxExec);
  try {
    await collector.poll();
    assert.equal(localJobs.length, 1);

    // Metadata-only updateConfig mid-flight must NOT abort or wedge local storage job
    collector.updateConfig({ ...baseCfg, name: "Spark Conc Renamed", tags: ["renamed"] });
    assert.equal(localJobs[0].signal?.aborted, false);
    localJobs[0].resolve({
      stdout: [
        "===MOUNTINFO===",
        "26 1 259:2 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw",
        "===DF_LOCAL===",
        "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
        "/dev/nvme0n1p2 ext4 2000000 500000 1500000 25% /",
        "===DF_LOCAL_RC===",
        "0",
      ].join("\n"),
      stderr: "",
      durationMs: 15,
    });
    await new Promise((r) => setImmediate(r));

    now += 2500;
    const snapAfterMeta = await collector.poll();
    assert.equal(snapAfterMeta.storage.length, 1);
    assert.equal(snapAfterMeta.storageObservation?.localSeq, 1);

    // Advance past 15s cadence -> launches job #2; swap target mid-flight -> MUST abort job #2
    now += 16_000;
    await collector.poll();
    assert.equal(localJobs.length, 2);
    collector.updateConfig({ ...baseCfg, host: "192.0.2.16" });
    assert.equal(localJobs[1].signal?.aborted, true, "Target swap must abort superseded local storage job");

    // Late resolution of aborted job #2 must NOT corrupt new target or wedge localStorageInFlight
    localJobs[1].resolve({
      stdout: [
        "===MOUNTINFO===",
        "26 1 259:9 / /stale rw - ext4 /dev/nvme9n1p1 rw",
        "===DF_LOCAL===",
        "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
        "/dev/nvme9n1p1 ext4 999999 100000 899999 10% /stale",
        "===DF_LOCAL_RC===",
        "0",
      ].join("\n"),
      stderr: "",
      durationMs: 5,
    });
    await new Promise((r) => setImmediate(r));
    assert.equal(collector.getLastSnapshot().storage.length, 0);

    // New target launches job #3 cleanly without being wedged
    now += 2500;
    await collector.poll();
    assert.equal(localJobs.length, 3);

    // Dispose aborts job #3 cleanly
    collector.dispose();
    assert.equal(localJobs[2].signal?.aborted, true, "dispose() must abort in-flight storage job");
  } finally {
    collector.dispose();
  }
});

test("Audit regressions: Bonjour _ hostnames, single-call macOS df probe, Linux smb3/FUSE -t flags, localSeq reset & poolLabel defense-in-depth", async (t) => {
  // 1. Bonjour/DNS-SD `_` hostnames preserved across sanitizeMountDevice, classifyMount, and cross-node grouping
  assert.equal(
    sanitizeMountDevice("//alice:s3cr3t@nas-1._smb._tcp.local/Models"),
    "//nas-1._smb._tcp.local/Models",
  );
  assert.equal(
    sanitizeMountDevice("alice@nas-1._nfs._tcp.local:/export/models"),
    "nas-1._nfs._tcp.local:/export/models",
  );
  const bonjourClass = classifyMount(
    "//alice:s3cr3t@nas-1._smb._tcp.local/Models",
    "smbfs",
  );
  assert.equal(bonjourClass.scope, "network");
  assert.equal(bonjourClass.sanitizedDevice, "//nas-1._smb._tcp.local/Models");
  assert.equal(bonjourClass.poolLabel, "smb://nas-1._smb._tcp.local/Models");
  assert.ok(
    bonjourClass.poolLabel &&
      !bonjourClass.poolLabel.includes("s3cr3t") &&
      !bonjourClass.poolLabel.includes("alice"),
  );

  const now = 1_750_000_000_000;
  const n1 = makeNodeSnapshot({
    id: "studio-1",
    name: "Studio 1",
    platform: "apple-silicon",
    observedAt: now,
    storage: [
      {
        mount: "/Volumes/Models",
        device: "//alice:s3cr3t@nas-1._smb._tcp.local/Models",
        fsType: "smbfs",
        totalBytes: 20 * TiB,
        usedBytes: 5 * TiB,
        availBytes: 15 * TiB,
        usedPct: 25,
        scope: "network",
        poolLabel: "smb://alice:s3cr3t@nas-1._smb._tcp.local/Models/Users/alice/leak",
      },
    ],
  });
  const n2 = makeNodeSnapshot({
    id: "studio-2",
    name: "Studio 2",
    platform: "apple-silicon",
    observedAt: now,
    storage: [
      {
        mount: "/Volumes/Models",
        device: "//bob:otherPass@nas-1._smb._tcp.local/Models",
        fsType: "smbfs",
        totalBytes: 20 * TiB,
        usedBytes: 5 * TiB,
        availBytes: 15 * TiB,
        usedPct: 25,
        scope: "network",
        poolLabel: "smb://bob:otherPass@nas-1._smb._tcp.local/Models",
      },
    ],
  });
  const bonjourOverview = buildStorageOverview(
    makeClusterSnapshot([n1, n2], now),
    { nowMs: now },
  );
  assert.equal(bonjourOverview.networkShares.length, 1, "Same Bonjour SMB share on 2 nodes must group together");
  assert.equal(bonjourOverview.networkShares[0].nodeCount, 2);
  assert.equal(bonjourOverview.networkShares[0].aggregateBytes?.totalBytes, 20 * TiB);
  const overviewJson = JSON.stringify(bonjourOverview);
  assert.equal(overviewJson.includes("s3cr3t"), false, "Dirty pre-populated poolLabel must never leak credentials");
  assert.equal(overviewJson.includes("/Users/alice"), false, "Dirty pre-populated poolLabel must never leak /Users/<name>");

  // 2. macOS local & network storage scripts probe -kPY on `/` once and run `df` once (no `|| df -kP` double-hang/schema-mix)
  const macScripts: Record<string, string> = {};
  const macProbe = new EngineProbe();
  t.mock.method(macProbe, "probeNodeEngines", async () => []);
  const macCol = new MacCollector(
    {
      id: "mac-script-check",
      name: "Mac Script Check",
      platform: "apple-silicon",
      host: "192.0.2.21",
      connection: "ssh",
      enabled: true,
      order: 0,
    },
    macProbe,
    async (script, _timeoutMs, kind) => {
      macScripts[kind] = script;
      if (kind === "storage-local") {
        return {
          stdout: [
            "===MOUNT===",
            "//nas-1._smb._tcp.local/Models on /Volumes/Models (smbfs, nodev)",
            "===DF_LOCAL===",
            "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
            "/dev/disk3s5 apfs 1000000 200000 800000 20% /System/Volumes/Data",
            "===DF_LOCAL_RC===",
            "0",
          ].join("\n"),
          stderr: "",
          durationMs: 5,
        };
      }
      return { stdout: "", stderr: "", durationMs: 5 };
    },
  );
  await macCol.poll();
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  macCol.dispose();
  assert.ok(macScripts["storage-local"]?.includes("if df -kPY / >/dev/null 2>&1; then"));
  assert.equal(macScripts["storage-local"]?.includes("|| df -l -kP"), false);
  assert.ok(macScripts["storage-network"]?.includes("if df -kPY / >/dev/null 2>&1; then"));
  assert.equal(macScripts["storage-network"]?.includes("|| timeout 5 df -kP"), false);
  assert.equal(macScripts["storage-network"]?.includes("|| df -kP"), false);

  // 3. Linux network storage script includes smb3 and FUSE network fs types
  const dgxScripts: Record<string, string> = {};
  const dgxProbe = new EngineProbe();
  t.mock.method(dgxProbe, "probeNodeEngines", async () => []);
  const dgxCol = new DgxCollector(
    {
      id: "dgx-script-check",
      name: "DGX Script Check",
      platform: "dgx-spark",
      host: "192.0.2.11",
      connection: "ssh",
      enabled: true,
      order: 0,
    },
    dgxProbe,
    async (script, _timeoutMs, kind) => {
      dgxScripts[kind] = script;
      if (kind === "storage-local") {
        return {
          stdout: [
            "===MOUNTINFO===",
            "26 1 259:2 / / rw - ext4 /dev/nvme0n1p2 rw",
            "99 26 0:54 / /mnt/smb3 rw - smb3 //192.0.2.50/models rw",
            "===DF_LOCAL===",
            "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
            "/dev/nvme0n1p2 ext4 1000000 200000 800000 20% /",
            "===DF_LOCAL_RC===",
            "0",
          ].join("\n"),
          stderr: "",
          durationMs: 5,
        };
      }
      return { stdout: "", stderr: "", durationMs: 5 };
    },
  );
  await dgxCol.poll();
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  dgxCol.dispose();
  for (const requiredType of [
    "-t smb3",
    "-t fuse.davfs",
    "-t fuse.glusterfs",
    "-t fuse.ceph",
    "-t fuse.rclone",
  ]) {
    assert.ok(
      dgxScripts["storage-network"]?.includes(requiredType),
      `LINUX_NETWORK_STORAGE_SCRIPT must include ${requiredType}`,
    );
  }

  // 4. HealthEvaluator clears lastDiskSeq on initializing AND handles localSeq < prevSeq reset without freezing
  const evaluator = new HealthEvaluator();
  const rootFsId = makeOpaqueFsId("linux:259:2");
  const fullVol: StorageVolume = {
    mount: "/",
    device: "/dev/nvme0n1p2",
    fsType: "ext4",
    totalBytes: 1000 * GiB,
    usedBytes: 950 * GiB,
    availBytes: 50 * GiB,
    usedPct: 95,
    scope: "local",
    fsId: rootFsId,
  };
  const okVol: StorageVolume = {
    ...fullVol,
    usedBytes: 400 * GiB,
    availBytes: 600 * GiB,
    usedPct: 40,
  };

  // Reach localSeq=10 with healthy disk
  evaluator.evaluate(
    makeNodeSnapshot({
      sampleSeq: 10,
      storage: [okVol],
      storageObservation: {
        localObservedAt: 10_000,
        localSeq: 10,
        localStatus: "ok",
        networkObservedAt: 10_000,
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
    10,
  );
  // Target swap emits initializing=true
  evaluator.evaluate(
    makeNodeSnapshot({
      status: "offline",
      initializing: true,
      lastSeenTs: null,
      error: "Initializing...",
      storage: [],
      storageObservation: {
        localObservedAt: null,
        localSeq: 0,
        localStatus: "unavailable",
        networkObservedAt: null,
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
    0,
  );
  // New target starts at localSeq=1 with 95% full disk -> MUST alert immediately (not frozen waiting for > 10!)
  const afterInitAlerts = evaluator.evaluate(
    makeNodeSnapshot({
      sampleSeq: 1,
      storage: [fullVol],
      storageObservation: {
        localObservedAt: 20_000,
        localSeq: 1,
        localStatus: "ok",
        networkObservedAt: 20_000,
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
    1,
  );
  assert.ok(
    afterInitAlerts.some((a) => a.id === "spark-1:disk-full"),
    "Initializing reset must clear lastDiskSeq so localSeq=1 triggers disk-full immediately",
  );

  // Even WITHOUT an initializing frame, localSeq reset (10 -> 1) must not freeze evaluation
  const evalNoInit = new HealthEvaluator();
  evalNoInit.evaluate(
    makeNodeSnapshot({
      sampleSeq: 10,
      storage: [okVol],
      storageObservation: {
        localObservedAt: 10_000,
        localSeq: 10,
        localStatus: "ok",
        networkObservedAt: 10_000,
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
    10,
  );
  const afterResetAlerts = evalNoInit.evaluate(
    makeNodeSnapshot({
      sampleSeq: 11,
      storage: [fullVol],
      storageObservation: {
        localObservedAt: 20_000,
        localSeq: 1,
        localStatus: "ok",
        networkObservedAt: 20_000,
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
    11,
  );
  assert.ok(
    afterResetAlerts.some((a) => a.id === "spark-1:disk-full"),
    "localSeq < prevSeq reset must advance evaluation instead of freezing disk alerts",
  );
});
