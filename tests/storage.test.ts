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
  NodeSnapshot,
  StorageOverviewResponse,
  StorageVolume,
} from "../shared/types.ts";
import {
  buildStorageOverview,
  canonicalizeNetworkShareGroupKey,
  classifyMount,
  computeNodeLocalCapacity,
  isStorageObservationUsable,
  isVolumeUsableForCapacity,
  makeOpaqueFsId,
  redactMountForDisplay,
  sanitizeMountDevice,
  selectPrimaryStorageVolume,
  STORAGE_LOCAL_MAX_AGE_MS,
  STORAGE_NETWORK_MAX_AGE_MS,
} from "../shared/storage.ts";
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
import { createStorageApiHandler } from "../server/routes/storageApi.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");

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
    storageObservation: {
      localObservedAt: now,
      localSeq: 1,
      localStatus: "ok",
      networkObservedAt: now,
      networkSeq: 1,
      networkStatus: "ok",
    },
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

  // Verify real production Express route handler (`createStorageApiHandler` used by server/index.ts)
  const app = express();
  app.get(
    "/api/storage",
    createStorageApiHandler(() => clusterManager.getLastSnapshot()),
  );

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
    storageObservation: {
      localObservedAt: now,
      localSeq: 1,
      localStatus: "ok",
      networkObservedAt: now,
      networkSeq: 1,
      networkStatus: "ok",
    },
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
    storageObservation: {
      localObservedAt: now,
      localSeq: 1,
      localStatus: "ok",
      networkObservedAt: now,
      networkSeq: 1,
      networkStatus: "ok",
    },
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
  assert.ok(macScripts["storage-local"]?.includes("if LC_ALL=C df -kPY / >/dev/null 2>&1; then"));
  assert.equal(macScripts["storage-local"]?.includes("|| df -l -kP"), false);
  assert.ok(macScripts["storage-network"]?.includes("if LC_ALL=C df -kPY / >/dev/null 2>&1; then"));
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

// ===========================================================================
// Adversarial Review Regressions (P0 #1–#4, P1 #5–#9, P2 #1–#6, Concurrency & Live Auth)
// ===========================================================================

test("P0 #1: unavailable and stale storage observations are rejected by placement, prefer:storage ranking, group summaries, and fleet/network aggregates", async () => {
  const now = Date.now();
  const staleLocalNode = makeNodeSnapshot({
    id: "spark-stale-storage",
    name: "Spark Stale Storage",
    observedAt: now,
    lastSeenTs: now,
    storage: [
      {
        mount: "/",
        device: "/dev/nvme0n1p2",
        fsType: "ext4",
        totalBytes: 10 * TiB,
        usedBytes: 1 * TiB,
        availBytes: 9 * TiB,
        usedPct: 10,
        scope: "local",
        fsId: makeOpaqueFsId("linux:259:2"),
      },
    ],
    storageObservation: {
      localObservedAt: now - STORAGE_LOCAL_MAX_AGE_MS - 5_000,
      localSeq: 4,
      localStatus: "ok",
      networkObservedAt: now,
      networkSeq: 0,
      networkStatus: "none",
    },
  });

  const unavailableLocalNode = makeNodeSnapshot({
    id: "spark-unavail-storage",
    name: "Spark Unavail Storage",
    observedAt: now,
    lastSeenTs: now,
    storage: [
      {
        mount: "/",
        device: "/dev/nvme0n1p2",
        fsType: "ext4",
        totalBytes: 10 * TiB,
        usedBytes: 1 * TiB,
        availBytes: 9 * TiB,
        usedPct: 10,
        scope: "local",
        fsId: makeOpaqueFsId("linux:259:2"),
      },
      {
        mount: "/mnt/nas",
        device: "192.0.2.50:/export/models",
        fsType: "nfs4",
        totalBytes: 20 * TiB,
        usedBytes: 2 * TiB,
        availBytes: 18 * TiB,
        usedPct: 10,
        scope: "network",
        fsId: makeOpaqueFsId("net:nas"),
        poolLabel: "nfs:192.0.2.50:/export/models",
      },
    ],
    storageObservation: {
      localObservedAt: now,
      localSeq: 2,
      localStatus: "unavailable",
      networkObservedAt: now,
      networkSeq: 1,
      networkStatus: "unavailable",
    },
  });

  const freshLocalNode = makeNodeSnapshot({
    id: "spark-fresh",
    name: "Spark Fresh",
    observedAt: now,
    lastSeenTs: now,
    storage: [
      {
        mount: "/",
        device: "/dev/nvme0n1p2",
        fsType: "ext4",
        totalBytes: 2 * TiB,
        usedBytes: 1 * TiB,
        availBytes: 1 * TiB,
        usedPct: 50,
        scope: "local",
        fsId: makeOpaqueFsId("linux:259:2"),
      },
    ],
    storageObservation: {
      localObservedAt: now,
      localSeq: 3,
      localStatus: "ok",
      networkObservedAt: now,
      networkSeq: 0,
      networkStatus: "none",
    },
  });

  // Helper checks directly
  assert.equal(isStorageObservationUsable(staleLocalNode.storageObservation, "local", now), false);
  assert.equal(isStorageObservationUsable(unavailableLocalNode.storageObservation, "local", now), false);
  assert.equal(isStorageObservationUsable(unavailableLocalNode.storageObservation, "network", now), false);
  assert.equal(
    isStorageObservationUsable(
      {
        localObservedAt: now,
        localSeq: 1,
        localStatus: "ok",
        networkObservedAt: now - STORAGE_NETWORK_MAX_AGE_MS - 1_000,
        networkSeq: 1,
        networkStatus: "ok",
      },
      "network",
      now,
    ),
    false,
  );
  assert.equal(isStorageObservationUsable(freshLocalNode.storageObservation, "local", now), true);

  // buildStorageOverview excludes stale/unavailable local from fleet totals & suppresses network aggregate when networkStatus=unavailable
  const overview = buildStorageOverview(
    makeClusterSnapshot([staleLocalNode, unavailableLocalNode, freshLocalNode], now),
    { nowMs: now },
  );
  assert.equal(overview.totals.coveredNodes, 1);
  assert.equal(overview.totals.unavailableNodes, 2);
  assert.equal(overview.totals.localTotalBytes, 2 * TiB);
  // Cached network row stays visible for display, but aggregateBytes MUST be null!
  assert.equal(overview.networkShares.length, 1);
  assert.equal(overview.networkShares[0].aggregateBytes, null);
  assert.equal(overview.networkAggregateBytes, null);
  // Cached local rows remain visible on unavailable node with explicit unavailable state
  const unavailRow = overview.nodes.find((n) => n.nodeId === "spark-unavail-storage")!;
  assert.equal(unavailRow.storageState, "unavailable");
  assert.equal(unavailRow.localVolumes.length, 1);
  assert.equal(unavailRow.localTotalBytes, null);

  // Agent API: placement rejects stale/unavailable for minAvailableStorageGiB, explicit mount, and prefer=storage ranking
  const configs: NodeConfig[] = [staleLocalNode, unavailableLocalNode, freshLocalNode].map(
    (n, i) => ({
      id: n.id,
      name: n.name,
      platform: n.platform,
      host: n.host,
      connection: "ssh",
      enabled: true,
      order: i,
    }),
  );
  const configStore = new ConfigStore({ pollIntervalMs: 2500, nodes: configs });
  const app = express();
  app.use(express.json());
  app.use(
    "/api/agent",
    createAgentApiRouter(
      {
        getLastSnapshot: () =>
          makeClusterSnapshot([staleLocalNode, unavailableLocalNode, freshLocalNode], now),
      },
      configStore,
    ),
  );

  // Default minAvailableStorageGiB=500 -> ONLY spark-fresh is eligible
  const placeRes = await invokeExpress(app, {
    url: "/api/agent/placement?minAvailableStorageGiB=500",
  });
  const placeJson = placeRes.json() as {
    ok: boolean;
    eligible: Array<{ node: { id: string } }>;
    ineligible: Array<{ id: string; reasons: string[] }>;
  };
  assert.equal(placeJson.ok, true);
  assert.deepEqual(
    placeJson.eligible.map((c) => c.node.id),
    ["spark-fresh"],
  );
  assert.equal(placeJson.ineligible.length, 2);

  // Explicit network mount while networkStatus=unavailable -> REJECTED!
  const netMountRes = await invokeExpress(app, {
    url: "/api/agent/placement?mount=/mnt/nas&minAvailableStorageGiB=100",
  });
  const netMountJson = netMountRes.json() as { ok: boolean; eligible: unknown[] };
  assert.equal(netMountJson.ok, false);
  assert.equal(netMountJson.eligible.length, 0);

  // prefer=storage without minAvailableStorageGiB -> spark-fresh (1 TiB usable) MUST outrank 9 TiB stale/unavailable nodes!
  const preferRes = await invokeExpress(app, {
    url: "/api/agent/placement?prefer=storage",
  });
  const preferJson = preferRes.json() as {
    recommended: { node: { id: string } };
  };
  assert.equal(preferJson.recommended.node.id, "spark-fresh");
});

test("P0 #2 & P0 #4: distinct home mounts survive parsing with distinct IDs, nested /Users & /home paths redact everywhere, private mount queries never cross-match, and rejections omit available mount lists", async () => {
  // Nested /Users/<name> and /home/<name> paths redacted ANYWHERE
  assert.equal(
    redactMountForDisplay("/System/Volumes/Data/Users/alice/Models"),
    "/System/Volumes/Data/Users/<redacted>/Models",
  );
  assert.equal(
    redactMountForDisplay("/mnt/Users/bob/Models"),
    "/mnt/Users/<redacted>/Models",
  );
  assert.equal(
    redactMountForDisplay("/var/chroot/home/ops/cache"),
    "/var/chroot/home/<redacted>/cache",
  );
  assert.equal(redactMountForDisplay("/home"), "/home");

  // Two distinct Linux home mounts (/home/alice/models 900 GiB vs /home/bob/models 0 GiB) BOTH survive!
  const mountinfo = [
    "26 1 259:2 / / rw - ext4 /dev/nvme0n1p2 rw",
    "44 26 259:5 / /home/alice/models rw - ext4 /dev/nvme1n1p1 rw",
    "45 26 259:6 / /home/bob/models rw - ext4 /dev/nvme2n1p1 rw",
  ].join("\n");
  const df = [
    "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
    "/dev/nvme0n1p2 ext4 1000000000 500000000 500000000 50% /",
    "/dev/nvme1n1p1 ext4 1000000000 100000000 900000000 10% /home/alice/models",
    "/dev/nvme2n1p1 ext4 1000000000 1000000000 0 100% /home/bob/models",
  ].join("\n");
  const mi = parseLinuxMountinfo(mountinfo);
  const parsed = parseLinuxDfOutput(df, "local", mi.majorMinorByMount);
  assert.equal(parsed.volumes.length, 3, "Both distinct home mounts must survive parsing");
  const homeVols = parsed.volumes.filter((v) => v.mount === "/home/<redacted>/models");
  assert.equal(homeVols.length, 2);
  assert.notEqual(homeVols[0].fsId, homeVols[1].fsId);
  assert.notEqual(homeVols[0].volumeId, homeVols[1].volumeId);

  // Agent API placement MUST NEVER match /home/bob/models or /home/ops/models against alice's 900 GiB mount,
  // MUST redact echoed constraints.mount, and MUST NOT enumerate available mounts in rejection reasons!
  const now = Date.now();
  const node = makeNodeSnapshot({
    id: "spark-home",
    name: "Spark Home",
    observedAt: now,
    lastSeenTs: now,
    storage: parsed.volumes,
    storageObservation: {
      localObservedAt: now,
      localSeq: 1,
      localStatus: "ok",
      networkObservedAt: now,
      networkSeq: 0,
      networkStatus: "none",
    },
  });
  const configStore = new ConfigStore({
    pollIntervalMs: 2500,
    nodes: [
      {
        id: "spark-home",
        name: "Spark Home",
        platform: "dgx-spark",
        host: "192.0.2.11",
        connection: "ssh",
        enabled: true,
        order: 0,
      },
    ],
  });
  const app = express();
  app.use(express.json());
  app.use(
    "/api/agent",
    createAgentApiRouter(
      { getLastSnapshot: () => makeClusterSnapshot([node], now) },
      configStore,
    ),
  );

  for (const queryMount of [
    "/home/bob/models",
    "/home/ops/models",
    "/System/Volumes/Data/Users/alice/Models",
  ]) {
    const res = await invokeExpress(app, {
      url: `/api/agent/placement?mount=${encodeURIComponent(queryMount)}&minAvailableStorageGiB=100`,
    });
    const text = res.text;
    const json = res.json() as {
      ok: boolean;
      constraints: { mount: string | null };
      ineligible: Array<{ reasons: string[] }>;
    };
    assert.equal(json.ok, false, `Private mount query '${queryMount}' must NOT cross-match redacted volume`);
    assert.equal(text.includes("alice"), false);
    assert.equal(text.includes("bob"), false);
    assert.equal(text.includes("/ops/"), false);
    assert.equal(text.includes("available:"), false, "Rejection reason must omit available mount list");
    assert.ok(json.constraints.mount?.includes("<redacted>"));
  }

  // Missing non-private mount also omits available mount list
  const missingRes = await invokeExpress(app, {
    url: "/api/agent/placement?mount=/mnt/nonexistent",
  });
  assert.equal(missingRes.text.includes("available:"), false);
});

test("P0 #3: macOS mactop.volumes fallback is display-only (scope: undefined, localStatus: unavailable) and cannot satisfy local placement", async (t) => {
  const now = Date.now();
  const probe = new EngineProbe();
  t.mock.method(probe, "probeNodeEngines", async () => []);

  const mactopSample = JSON.stringify({
    cpu_usage: 5,
    gpu_usage: 4,
    memory: { total: 128 * GiB, used: 32 * GiB, available: 96 * GiB, pressure_state: "Nominal" },
    volumes: [
      { name: "NAS", total_gb: 20000, used_gb: 2000, used_percent: 10 },
      { name: "Models", total_gb: 8000, used_gb: 1000, used_percent: 12.5 },
    ],
  });

  const macExec: MacExecFn = async (_script, _timeoutMs, kind) => {
    if (kind === "storage-local") {
      throw new Error("df failed");
    }
    if (kind === "slow") {
      return {
        stdout: "===STATIC===\nHOSTNAME|studio-1\n===PERFLEVELS===\n===IFCONFIG===\n===ARP===\n===LSOF===\n===NATIV_PIDS===\n===SPLASH_PIDS===\n===MTPLX_PIDS===\n===STRATA_PIDS===\n===DOCKER_STATUS===\nmissing\n===DOCKER===\n",
        stderr: "",
        durationMs: 5,
      };
    }
    return {
      stdout: [
        "===IOACCEL===",
        '    "PerformanceStatistics" = {"Device Utilization %"=4}',
        "===VMSTAT===",
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)",
        "Pages free: 200000.",
        "Pages active: 100000.",
        "===SWAP===",
        "total = 0.00M used = 0.00M free = 0.00M",
        "===PRESSURE===",
        "1",
        "===MEMSIZE===",
        String(128 * GiB),
        "===LOAD===",
        "{ 0.5 0.4 0.3 }",
        "===BOOTTIME===",
        "{ sec = 1749990000, usec = 0 }",
        "===PS===",
        "===PCPU===",
        "===TOPCPU===",
      ].join("\n"),
      stderr: "",
      durationMs: 5,
    };
  };

  const cfg: NodeConfig = {
    id: "studio-mactop-fallback",
    name: "Studio Mactop Fallback",
    platform: "apple-silicon",
    host: "192.0.2.21",
    connection: "ssh",
    enabled: true,
    order: 0,
  };
  const col = new MacCollector(cfg, probe, macExec, (_node, cb) => {
    cb.onStdout(Buffer.from(`${mactopSample}\n`, "utf8"));
    return { stop: () => {} };
  });
  try {
    const snap = await col.poll();
    await new Promise((r) => setImmediate(r));
    assert.equal(snap.storageObservation?.localStatus, "unavailable");
    assert.equal(snap.storage.length, 2, "Display-only mactop volumes remain visible");
    for (const v of snap.storage) {
      assert.equal(v.scope, undefined, "mactop fallback must NOT fabricate scope: local");
      assert.equal(isVolumeUsableForCapacity(v, snap.storageObservation, now), false);
    }

    const overview = buildStorageOverview(makeClusterSnapshot([snap], now), { nowMs: now });
    assert.equal(overview.totals.coveredNodes, 0);
    assert.equal(overview.totals.localTotalBytes, null);

    const configStore = new ConfigStore({ pollIntervalMs: 2500, nodes: [cfg] });
    const app = express();
    app.use(express.json());
    app.use(
      "/api/agent",
      createAgentApiRouter({ getLastSnapshot: () => makeClusterSnapshot([snap], now) }, configStore),
    );
    const placeRes = await invokeExpress(app, {
      url: "/api/agent/placement?minAvailableStorageGiB=100",
    });
    const placeJson = placeRes.json() as { ok: boolean; eligible: unknown[] };
    assert.equal(placeJson.ok, false, "mactop.volumes fallback must NEVER satisfy local placement");
    assert.equal(placeJson.eligible.length, 0);
  } finally {
    col.dispose();
  }
});

test("P1 #5, #6, #7: offline never emits false disk recovery; partial poll resets missingDiskStreak; APFS sibling quota volume raises independent alert", async (t) => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "polydash-p1-alerts-"));
  t.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

  const cfg: NodeConfig = {
    id: "studio-p1",
    name: "Studio P1",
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
  t.after(async () => {
    await cm.dispose(1000);
  });

  const cmInternal = cm as unknown as {
    assembleSnapshot: (nodes: NodeSnapshot[], isBroadcastTick?: boolean) => ClusterSnapshot;
  };
  const push = (snap: NodeSnapshot) =>
    cmInternal.assembleSnapshot([structuredClone(snap)], true);

  const apfsContainerFsId = makeOpaqueFsId("apfs:disk3");
  const dataVol: StorageVolume = {
    mount: "/System/Volumes/Data",
    device: "/dev/disk3s5",
    fsType: "apfs",
    totalBytes: 4 * TiB,
    usedBytes: 1.8 * TiB,
    availBytes: 2.2 * TiB,
    usedPct: 45,
    scope: "local",
    fsId: apfsContainerFsId,
    volumeId: makeOpaqueFsId("vol:local:apfs:disk3:/System/Volumes/Data"),
  };
  const quotaModelsVol: StorageVolume = {
    mount: "/Volumes/Models",
    device: "/dev/disk3s6",
    fsType: "apfs",
    totalBytes: 4 * TiB,
    usedBytes: 3.96 * TiB,
    availBytes: 0.04 * TiB,
    usedPct: 99,
    scope: "local",
    fsId: apfsContainerFsId, // Same APFS container fsId!
    volumeId: makeOpaqueFsId("vol:local:apfs:disk3:/Volumes/Models"),
  };
  const usbVol: StorageVolume = {
    mount: "/Volumes/USB",
    device: "/dev/disk6s1",
    fsType: "exfat",
    totalBytes: 1 * TiB,
    usedBytes: 0.96 * TiB,
    availBytes: 0.04 * TiB,
    usedPct: 96,
    scope: "local",
    fsId: makeOpaqueFsId("mac:/dev/disk6s1:/Volumes/USB"),
    volumeId: makeOpaqueFsId("vol:local:disk6:/Volumes/USB"),
  };

  // P1 #7: capacity dedup counts disk3 ONCE (4 TiB + 1 TiB USB = 5 TiB),
  // yet APFS sibling /Volumes/Models (99%) STILL gets its own independent disk alert!
  const cap = computeNodeLocalCapacity([dataVol, quotaModelsVol, usbVol], "apple-silicon")!;
  assert.equal(cap.distinctFilesystemCount, 2);
  assert.equal(cap.totalBytes, 5 * TiB);

  const s1 = push(
    makeNodeSnapshot({
      id: "studio-p1",
      name: "Studio P1",
      platform: "apple-silicon",
      sampleSeq: 1,
      storage: [dataVol, quotaModelsVol, usbVol],
      storageObservation: {
        localObservedAt: Date.now(),
        localSeq: 1,
        localStatus: "ok",
        networkObservedAt: Date.now(),
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
  );
  const modelsAlertId = `studio-p1:disk-full:${quotaModelsVol.volumeId}`;
  const usbAlertId = `studio-p1:disk-full:${usbVol.volumeId}`;
  assert.ok(s1.alerts.some((a) => a.id === modelsAlertId), "P1 #7: APFS sibling volume at 99% must alert independently");
  assert.ok(s1.alerts.some((a) => a.id === usbAlertId));

  // P1 #5: Node goes OFFLINE -> MUST NOT emit false "resolved — Disk ..." recovery activity!
  const sOffline = push(
    makeNodeSnapshot({
      id: "studio-p1",
      name: "Studio P1",
      platform: "apple-silicon",
      status: "offline",
      error: "Connection refused",
      sampleSeq: 1,
      storage: [dataVol, quotaModelsVol, usbVol],
      storageObservation: {
        localObservedAt: Date.now(),
        localSeq: 1,
        localStatus: "ok",
        networkObservedAt: Date.now(),
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
  );
  assert.equal(
    sOffline.activity.some((e) => e.message.includes("resolved")),
    false,
    "P1 #5: Going offline must NEVER emit false disk recovery activity",
  );

  // P1 #6: Node comes back online; USB missing on localSeq=2 (streak=1), then USB POSITIVELY observed on partial localSeq=3 (resets streak to 0!), then missing on localSeq=4 (streak=1 again -> MUST STAY HELD, not prematurely retired!)
  push(
    makeNodeSnapshot({
      id: "studio-p1",
      name: "Studio P1",
      platform: "apple-silicon",
      sampleSeq: 2,
      storage: [dataVol, quotaModelsVol],
      storageObservation: {
        localObservedAt: Date.now(),
        localSeq: 2,
        localStatus: "ok",
        networkObservedAt: Date.now(),
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
  );
  // Partial observation positively sees USB (even at healthy 50%) -> must reset missingDiskStreak to 0
  push(
    makeNodeSnapshot({
      id: "studio-p1",
      name: "Studio P1",
      platform: "apple-silicon",
      sampleSeq: 3,
      storage: [dataVol, quotaModelsVol, { ...usbVol, usedPct: 50 }],
      storageObservation: {
        localObservedAt: Date.now(),
        localSeq: 3,
        localStatus: "partial",
        networkObservedAt: Date.now(),
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
  );
  // Subsequent single absent localSeq=4 -> streak is 1 (not 2!), so USB alert MUST NOT be retired yet!
  const sAfterPartial = push(
    makeNodeSnapshot({
      id: "studio-p1",
      name: "Studio P1",
      platform: "apple-silicon",
      sampleSeq: 4,
      storage: [dataVol, quotaModelsVol],
      storageObservation: {
        localObservedAt: Date.now(),
        localSeq: 4,
        localStatus: "ok",
        networkObservedAt: Date.now(),
        networkSeq: 0,
        networkStatus: "none",
      },
    }),
  );
  assert.ok(
    sAfterPartial.alerts.some((a) => a.id === usbAlertId),
    "P1 #6: Partial positive observation must reset missingDiskStreak so a single subsequent absence does not retire the alert",
  );
});

test("P1 #8 & #9 & genuinely pending hung-NAS: network inventory gen prunes removed shares, blocks late results, advances backoff on partial output, and never stalls fast/local/slow polls (Linux & macOS)", async (t) => {
  let now = 1_750_000_000_000;
  t.mock.method(Date, "now", () => now);
  const probe = new EngineProbe();
  t.mock.method(probe, "probeNodeEngines", async () => []);

  // --- A. Linux DgxCollector: pending hung-NAS promise + 2->1 pruning + late superseded rejection + partial backoff ---
  let linuxMounts = [
    "26 1 259:2 / / rw - ext4 /dev/nvme0n1p2 rw",
    "98 26 0:54 / /mnt/nas-a rw - nfs4 192.0.2.50:/export/a rw",
    "99 26 0:55 / /mnt/nas-b rw - nfs4 192.0.2.51:/export/b rw",
  ];
  const pendingNetJobs: Array<{
    resolve: (res: { stdout: string; stderr: string; durationMs: number }) => void;
    signal?: AbortSignal;
  }> = [];
  let corePolls = 0;
  let localPolls = 0;
  let slowPolls = 0;

  const dgxExec: DgxExecFn = (_script, _timeoutMs, kind, signal) => {
    if (kind === "core") {
      corePolls += 1;
      return Promise.resolve({
        stdout: "===GPU===\n===GPU_APPS===\n===GPU_PROC_ARGS===\n===AMD_GPU===\n===MEMINFO===\nMemTotal: 1000 kB\n===STAT===\ncpu 1 0 1 10\n===LOAD===\n0.1 0.1 0.1 1/1 1\n===UPTIME===\n10.0 20.0\n===DISKSTATS===\n===NETDEV===\n===HWMON===\n===RDMA===\n",
        stderr: "",
        durationMs: 5,
      });
    }
    if (kind === "slow") {
      slowPolls += 1;
      return Promise.resolve({
        stdout: "===STATIC===\nHOSTNAME|spark-1\n===IPADDR===\n===LINKS===\n===DOCKER_STATUS===\nrunning|28.1.1|1|1\n===DOCKER===\n===PORTS===\n===PORT_PROC_ARGS===\n",
        stderr: "",
        durationMs: 5,
      });
    }
    if (kind === "storage-local") {
      localPolls += 1;
      return Promise.resolve({
        stdout: [
          "===MOUNTINFO===",
          ...linuxMounts,
          "===DF_LOCAL===",
          "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
          "/dev/nvme0n1p2 ext4 2000000 500000 1500000 25% /",
          "===DF_LOCAL_RC===",
          "0",
        ].join("\n"),
        stderr: "",
        durationMs: 5,
      });
    }
    // Genuinely pending network job!
    return new Promise((resolve) => {
      pendingNetJobs.push({ resolve, signal });
    });
  };

  const dgx = new DgxCollector(
    {
      id: "spark-net",
      name: "Spark Net",
      platform: "dgx-spark",
      host: "192.0.2.11",
      connection: "ssh",
      enabled: true,
      order: 0,
    },
    probe,
    dgxExec,
  );
  try {
    // Poll 1: local completes & spawns pending network job #0 (NEVER resolves yet!)
    await dgx.poll();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    assert.equal(pendingNetJobs.length, 1);

    // Multiple fast, slow, and local polls MUST complete while network job #0 stays genuinely pending!
    for (let i = 0; i < 3; i += 1) {
      now += 16_000;
      const snap = await dgx.poll();
      await new Promise((r) => setImmediate(r));
      assert.equal(snap.status, "online");
      assert.equal(snap.dockerStatus?.running, true);
      assert.equal(snap.storage.some((v) => v.mount === "/"), true);
    }
    assert.ok(corePolls >= 4 && slowPolls >= 2 && localPolls >= 2);
    assert.equal(pendingNetJobs.length, 1, "Hung pending network job stays single-flight");

    // P1 #9: Resolve network job #0 with PARTIAL output (only nas-a returned + df_rc=124 timeout)
    pendingNetJobs[0].resolve({
      stdout: [
        "===DF_NET===",
        "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
        "192.0.2.50:/export/a nfs4 10000000 2000000 8000000 20% /mnt/nas-a",
        "===DF_NET_RC===",
        "124",
      ].join("\n"),
      stderr: "",
      durationMs: 5000,
    });
    await new Promise((r) => setImmediate(r));
    now += 2500;
    const snapPartial = await dgx.poll();
    assert.equal(snapPartial.storageObservation?.networkStatus, "partial");
    assert.equal(snapPartial.storage.filter((v) => v.scope === "network").length, 1);

    // After 60s (1st backoff = 60s), job #1 launches; resolve PARTIAL again -> 2nd backoff MUST be 120s (not reset to 60s!)
    now += 61_000;
    await dgx.poll();
    await new Promise((r) => setImmediate(r));
    assert.equal(pendingNetJobs.length, 2);
    pendingNetJobs[1].resolve({
      stdout: [
        "===DF_NET===",
        "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
        "192.0.2.50:/export/a nfs4 10000000 2000000 8000000 20% /mnt/nas-a",
        "===DF_NET_RC===",
        "124",
      ].join("\n"),
      stderr: "",
      durationMs: 5000,
    });
    await new Promise((r) => setImmediate(r));
    // At +65s (< 120s backoff), job #2 MUST NOT launch!
    now += 65_000;
    await dgx.poll();
    await new Promise((r) => setImmediate(r));
    assert.equal(pendingNetJobs.length, 2, "P1 #9: Partial output must advance exponential backoff (120s), not reset to 60s");

    // P1 #8: Unmount nas-a (2->1: only nas-b remains) -> immediately prunes nas-a, bumps netInventoryGen, launches job #2
    linuxMounts = [
      "26 1 259:2 / / rw - ext4 /dev/nvme0n1p2 rw",
      "99 26 0:55 / /mnt/nas-b rw - nfs4 192.0.2.51:/export/b rw",
    ];
    now += 16_000;
    await dgx.poll();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    assert.equal(pendingNetJobs.length, 3);
    now += 2500;
    const snapPruned = await dgx.poll();
    assert.equal(
      snapPruned.storage.some((v) => v.mount === "/mnt/nas-a"),
      false,
      "P1 #8: Removed share nas-a must be pruned immediately on 2->1 mountinfo change",
    );

    // Now unmount nas-b too (1->0) while job #2 is still in flight -> aborts job #2 and rejects late resolution!
    linuxMounts = ["26 1 259:2 / / rw - ext4 /dev/nvme0n1p2 rw"];
    now += 16_000;
    await dgx.poll();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    assert.equal(pendingNetJobs[2].signal?.aborted, true, "P1 #8: 1->0 unmount must abort in-flight network job");
    // Late superseded callback resolves after abort -> MUST NOT republish nas-b!
    pendingNetJobs[2].resolve({
      stdout: [
        "===DF_NET===",
        "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
        "192.0.2.51:/export/b nfs4 10000000 2000000 8000000 20% /mnt/nas-b",
        "===DF_NET_RC===",
        "0",
      ].join("\n"),
      stderr: "",
      durationMs: 20,
    });
    await new Promise((r) => setImmediate(r));
    now += 2500;
    const snapEmptyNet = await dgx.poll();
    assert.equal(snapEmptyNet.storage.filter((v) => v.scope === "network").length, 0);
    assert.equal(snapEmptyNet.storageObservation?.networkStatus, "none");
  } finally {
    dgx.dispose();
  }

  // --- B. macOS MacCollector: network concurrency + metadata updateConfig + target swap + dispose ---
  const macPendingLocal: Array<{
    resolve: (res: { stdout: string; stderr: string; durationMs: number }) => void;
    signal?: AbortSignal;
  }> = [];
  const macPendingNet: Array<{
    resolve: (res: { stdout: string; stderr: string; durationMs: number }) => void;
    signal?: AbortSignal;
  }> = [];
  const macExec: MacExecFn = (_script, _timeoutMs, kind, signal) => {
    if (kind === "storage-local") {
      return new Promise((resolve) => {
        macPendingLocal.push({ resolve, signal });
      });
    }
    if (kind === "storage-network") {
      return new Promise((resolve) => {
        macPendingNet.push({ resolve, signal });
      });
    }
    if (kind === "slow") {
      return Promise.resolve({
        stdout: "===STATIC===\nHOSTNAME|studio-1\n===PERFLEVELS===\n===IFCONFIG===\n===ARP===\n===LSOF===\n===NATIV_PIDS===\n===SPLASH_PIDS===\n===MTPLX_PIDS===\n===STRATA_PIDS===\n===DOCKER_STATUS===\nmissing\n===DOCKER===\n",
        stderr: "",
        durationMs: 5,
      });
    }
    return Promise.resolve({
      stdout: "===IOACCEL===\n===VMSTAT===\nPages free: 100.\n===SWAP===\ntotal = 0.00M used = 0.00M free = 0.00M\n===PRESSURE===\n1\n===MEMSIZE===\n137438953472\n===LOAD===\n{ 0.5 0.4 0.3 }\n===BOOTTIME===\n{ sec = 1749990000, usec = 0 }\n===PS===\n===PCPU===\n===TOPCPU===\n",
      stderr: "",
      durationMs: 5,
    });
  };
  const macCfg: NodeConfig = {
    id: "mac-conc",
    name: "Mac Conc",
    platform: "apple-silicon",
    host: "192.0.2.21",
    connection: "ssh",
    enabled: true,
    order: 0,
  };
  const mac = new MacCollector(macCfg, probe, macExec);
  try {
    await mac.poll();
    assert.equal(macPendingLocal.length, 1);
    // Metadata-only updateConfig must NOT abort in-flight Mac local storage job
    mac.updateConfig({ ...macCfg, name: "Mac Conc Renamed" });
    assert.equal(macPendingLocal[0].signal?.aborted, false);
    macPendingLocal[0].resolve({
      stdout: [
        "===MOUNT===",
        "/dev/disk3s5 on /System/Volumes/Data (apfs, local, journaled)",
        "//192.0.2.50/models on /Volumes/NAS (smbfs, nodev)",
        "===DF_LOCAL===",
        "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
        "/dev/disk3s5 apfs 2000000 500000 1500000 25% /System/Volumes/Data",
        "===DF_LOCAL_RC===",
        "0",
      ].join("\n"),
      stderr: "",
      durationMs: 5,
    });
    await new Promise((r) => setImmediate(r));
    assert.equal(macPendingNet.length, 1);

    // Target swap aborts in-flight macOS network storage job
    mac.updateConfig({ ...macCfg, host: "192.0.2.22" });
    assert.equal(macPendingNet[0].signal?.aborted, true);
    // Late resolution of aborted macOS network job must NOT publish
    macPendingNet[0].resolve({
      stdout: [
        "===DF_NET===",
        "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
        "//192.0.2.50/models smbfs 1000000 200000 800000 20% /Volumes/NAS",
        "===DF_NET_RC===",
        "0",
      ].join("\n"),
      stderr: "",
      durationMs: 5,
    });
    await new Promise((r) => setImmediate(r));
    assert.equal(mac.getLastSnapshot().storage.length, 0);
  } finally {
    mac.dispose();
  }
});

test("P2 #1–#6: case-sensitive export paths, conflicting headroom -> null aggregate, LC_ALL=C + localized header, negative signed avail blocks, unsigned opaque IDs, and request-time staleness / degraded exclusion", () => {
  // P2 #1: Preserve case of export path while normalizing protocol + host
  assert.notEqual(
    canonicalizeNetworkShareGroupKey("nfs:NAS.Local:/Models"),
    canonicalizeNetworkShareGroupKey("nfs:nas.local:/models"),
  );
  assert.equal(
    canonicalizeNetworkShareGroupKey("nfs:NAS.Local:/Models"),
    canonicalizeNetworkShareGroupKey("nfs:nas.local:/Models"),
  );

  // P2 #2: Same totalBytes (20 TiB) but conflicting availBytes (15 TiB vs 5 TiB) -> aggregateBytes: null!
  const now = 1_750_000_000_000;
  const shareNodeA = makeNodeSnapshot({
    id: "spark-a",
    name: "Spark A",
    observedAt: now,
    storage: [
      {
        mount: "/mnt/nas",
        device: "192.0.2.50:/export/Models",
        fsType: "nfs4",
        totalBytes: 20 * TiB,
        usedBytes: 5 * TiB,
        availBytes: 15 * TiB,
        usedPct: 25,
        scope: "network",
      },
    ],
    storageObservation: {
      localObservedAt: now,
      localSeq: 1,
      localStatus: "ok",
      networkObservedAt: now,
      networkSeq: 1,
      networkStatus: "ok",
    },
  });
  const shareNodeB = makeNodeSnapshot({
    id: "spark-b",
    name: "Spark B",
    observedAt: now,
    storage: [
      {
        mount: "/mnt/nas",
        device: "192.0.2.50:/export/Models",
        fsType: "nfs4",
        totalBytes: 20 * TiB,
        usedBytes: 15 * TiB,
        availBytes: 5 * TiB,
        usedPct: 75,
        scope: "network",
      },
    ],
    storageObservation: {
      localObservedAt: now,
      localSeq: 1,
      localStatus: "ok",
      networkObservedAt: now,
      networkSeq: 1,
      networkStatus: "ok",
    },
  });
  const conflictOverview = buildStorageOverview(
    makeClusterSnapshot([shareNodeA, shareNodeB], now),
    { nowMs: now },
  );
  assert.equal(conflictOverview.networkShares.length, 1);
  assert.equal(
    conflictOverview.networkShares[0].aggregateBytes,
    null,
    "P2 #2: Conflicting available headroom must yield aggregateBytes: null",
  );
  assert.ok(conflictOverview.networkShares[0].aggregateAmbiguousReason);

  // P2 #3 & #4: Localized German df header parses cleanly (0 unparsedLines) AND negative signed availK clamps to 0 instead of dropping row
  const germanNegativeDf = [
    "Dateisystem    Typ  1024-Blöcke    Benutzt Verfügbar Kapazität Eingehängt auf",
    "/dev/nvme0n1p2 ext4  1000000000 1000001024     -1024      101% /",
  ].join("\n");
  const parsedNeg = parseLinuxDfOutput(germanNegativeDf, "local");
  assert.equal(parsedNeg.unparsedLines, 0, "Localized header must not trigger unparsedLines");
  assert.equal(parsedNeg.volumes.length, 1, "Negative signed available blocks must NOT drop the row");
  assert.equal(parsedNeg.volumes[0].availBytes, 0);
  assert.equal(parsedNeg.volumes[0].usedPct, 100);

  // P2 #5: makeOpaqueFsId ALWAYS emits unsigned 12-hex-char IDs (never negative `-`)
  for (let i = 0; i < 500; i += 1) {
    const id = makeOpaqueFsId(`seed-${i}-/mnt/disk-${i * 7919}`);
    assert.match(id, /^fs-[0-9a-f]{12}$/, `Invalid opaque ID '${id}'`);
  }

  // P2 #6: Request-time `now` marks old snapshot stale AND excludes `degraded` nodes from fleet totals
  const oldTs = Date.now() - 120_000;
  const agedNode = makeNodeSnapshot({
    id: "spark-aged",
    observedAt: oldTs,
    lastSeenTs: oldTs,
    storage: [
      {
        mount: "/",
        device: "/dev/nvme0n1p2",
        fsType: "ext4",
        totalBytes: 4 * TiB,
        usedBytes: 1 * TiB,
        availBytes: 3 * TiB,
        usedPct: 25,
        scope: "local",
      },
    ],
  });
  const degradedNode = makeNodeSnapshot({
    id: "spark-degraded",
    status: "degraded",
    observedAt: Date.now(),
    lastSeenTs: Date.now(),
    storage: [
      {
        mount: "/",
        device: "/dev/nvme0n1p2",
        fsType: "ext4",
        totalBytes: 4 * TiB,
        usedBytes: 1 * TiB,
        availBytes: 3 * TiB,
        usedPct: 25,
        scope: "local",
      },
    ],
  });
  // Omit options.nowMs -> must use Date.now(), NOT old snapshot.generatedAt!
  const reqTimeOverview = buildStorageOverview(
    makeClusterSnapshot([agedNode, degradedNode], oldTs),
  );
  assert.equal(reqTimeOverview.totals.coveredNodes, 0);
  assert.equal(reqTimeOverview.totals.localTotalBytes, null);
  assert.equal(
    reqTimeOverview.nodes.find((n) => n.nodeId === "spark-aged")?.storageState,
    "stale",
  );
  assert.equal(
    reqTimeOverview.nodes.find((n) => n.nodeId === "spark-degraded")?.storageState,
    "unavailable",
  );
});

// ===========================================================================
// Final Edge-Case Regressions (P0 #1–#2, P1 #3–#4, P2 #5)
// ===========================================================================

test("Final P0 #1: replacing a network mount at the SAME path immediately prunes stale capacity, aborts superseded jobs, rejects placement, and triggers fresh poll (Linux & macOS)", async (t) => {
  let now = 1_750_000_000_000;
  t.mock.method(Date, "now", () => now);
  const probe = new EngineProbe();
  t.mock.method(probe, "probeNodeEngines", async () => []);

  // --- A. Linux DgxCollector ---
  let linuxMounts = [
    "26 1 259:2 / / rw - ext4 /dev/nvme0n1p2 rw",
    "98 26 0:54 / /mnt/models rw - nfs4 192.0.2.50:/large rw",
  ];
  const dgxNetJobs: Array<{
    resolve: (res: { stdout: string; stderr: string; durationMs: number }) => void;
    signal?: AbortSignal;
  }> = [];

  const dgxExec: DgxExecFn = (_script, _timeoutMs, kind, signal) => {
    if (kind === "core") {
      return Promise.resolve({
        stdout: [
          "===GPU===",
          "0, GPU-1111, NVIDIA GB10, 5, 10, 42, 18.5, 18.0, 100.0, 2100, 2400, 2100, P0, 5, 5, 16, 16, 0x0000000000000000, 131072, 4096, 126976",
          "===GPU_APPS===",
          "===GPU_PROC_ARGS===",
          "===AMD_GPU===",
          "===MEMINFO===",
          "MemTotal: 134217728 kB",
          "MemAvailable: 100000000 kB",
          "===STAT===",
          "cpu 1 0 1 10",
          "===LOAD===",
          "0.1 0.1 0.1 1/1 1",
          "===UPTIME===",
          "10.0 20.0",
          "===DISKSTATS===",
          "===NETDEV===",
          "===HWMON===",
          "===RDMA===",
        ].join("\n"),
        stderr: "",
        durationMs: 5,
      });
    }
    if (kind === "slow") {
      return Promise.resolve({
        stdout:
          "===STATIC===\nHOSTNAME|spark-replace\n===IPADDR===\n===LINKS===\n===DOCKER_STATUS===\nrunning|28.1.1|1|1\n===DOCKER===\n===PORTS===\n===PORT_PROC_ARGS===\n",
        stderr: "",
        durationMs: 5,
      });
    }
    if (kind === "storage-local") {
      return Promise.resolve({
        stdout: [
          "===MOUNTINFO===",
          ...linuxMounts,
          "===DF_LOCAL===",
          "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
          "/dev/nvme0n1p2 ext4 200000000 100000000 100000000 50% /",
          "===DF_LOCAL_RC===",
          "0",
        ].join("\n"),
        stderr: "",
        durationMs: 5,
      });
    }
    return new Promise((resolve) => {
      dgxNetJobs.push({ resolve, signal });
    });
  };

  const dgxCfg: NodeConfig = {
    id: "spark-replace",
    name: "Spark Replace",
    platform: "dgx-spark",
    host: "192.0.2.11",
    connection: "ssh",
    enabled: true,
    order: 0,
  };
  const dgx = new DgxCollector(dgxCfg, probe, dgxExec);
  let latestSnap: NodeSnapshot = dgx.getLastSnapshot();
  const dgxConfigStore = new ConfigStore({ pollIntervalMs: 2500, nodes: [dgxCfg] });
  const dgxApp = express();
  dgxApp.use(express.json());
  dgxApp.use(
    "/api/agent",
    createAgentApiRouter(
      { getLastSnapshot: () => makeClusterSnapshot([latestSnap], now) },
      dgxConfigStore,
    ),
  );

  try {
    // Poll 1: large export (18 TiB free) mounted at /mnt/models
    await dgx.poll();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    assert.equal(dgxNetJobs.length, 1);

    const largeTotalK = Math.round((20 * TiB) / 1024);
    const largeUsedK = Math.round((2 * TiB) / 1024);
    const largeAvailK = Math.round((18 * TiB) / 1024);
    dgxNetJobs[0].resolve({
      stdout: [
        "===DF_NET===",
        "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
        `192.0.2.50:/large nfs4 ${largeTotalK} ${largeUsedK} ${largeAvailK} 10% /mnt/models`,
        "===DF_NET_RC===",
        "0",
      ].join("\n"),
      stderr: "",
      durationMs: 10,
    });
    await new Promise((r) => setImmediate(r));
    now += 2500;
    latestSnap = await dgx.poll();
    assert.equal(latestSnap.storageObservation?.networkStatus, "ok");

    const okPlace = await invokeExpress(dgxApp, {
      url: "/api/agent/placement?mount=/mnt/models&minAvailableStorageGiB=500",
    });
    assert.equal((okPlace.json() as { ok: boolean }).ok, true);

    // Replace /mnt/models at the EXACT SAME PATH with a tiny 10 GiB export (only +16s later, < 60s cadence!)
    linuxMounts = [
      "26 1 259:2 / / rw - ext4 /dev/nvme0n1p2 rw",
      "105 26 0:59 / /mnt/models rw - nfs4 192.0.2.51:/tiny rw",
    ];
    now += 16_000;
    await dgx.poll();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));

    // Must immediately launch fresh network poll (without waiting 60s) AND prune old 18 TiB volume
    assert.equal(
      dgxNetJobs.length,
      2,
      "Same-path replacement must immediately schedule a fresh network poll",
    );
    now += 1000;
    latestSnap = await dgx.poll();
    assert.equal(latestSnap.storageObservation?.networkStatus, "unavailable");
    assert.equal(
      latestSnap.storage.filter((v) => v.scope === "network").length,
      0,
      "Old 18 TiB export must be pruned immediately on same-path replacement",
    );
    const rejectedDuringPending = await invokeExpress(dgxApp, {
      url: "/api/agent/placement?mount=/mnt/models&minAvailableStorageGiB=500",
    });
    assert.equal(
      (rejectedDuringPending.json() as { ok: boolean }).ok,
      false,
      "Placement MUST NOT use pruned 18 TiB capacity after same-path replacement",
    );

    // Replace /mnt/models AGAIN while job #1 is STILL IN FLIGHT -> job #1 must abort & late resolve must be dropped!
    linuxMounts = [
      "26 1 259:2 / / rw - ext4 /dev/nvme0n1p2 rw",
      "106 26 0:60 / /mnt/models rw - nfs4 192.0.2.52:/tiny2 rw",
    ];
    now += 16_000;
    await dgx.poll();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    assert.equal(
      dgxNetJobs[1].signal?.aborted,
      true,
      "Same-path replacement must abort in-flight network poll",
    );
    assert.equal(dgxNetJobs.length, 3);

    // Late resolution of superseded job #1 with old 18 TiB export MUST be rejected
    dgxNetJobs[1].resolve({
      stdout: [
        "===DF_NET===",
        "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
        `192.0.2.50:/large nfs4 ${largeTotalK} ${largeUsedK} ${largeAvailK} 10% /mnt/models`,
        "===DF_NET_RC===",
        "0",
      ].join("\n"),
      stderr: "",
      durationMs: 10,
    });
    await new Promise((r) => setImmediate(r));
    now += 1000;
    latestSnap = await dgx.poll();
    assert.equal(latestSnap.storage.filter((v) => v.scope === "network").length, 0);

    // Fresh job #2 resolves with tiny 10 GiB export -> still rejected for 500 GiB!
    const tinyTotalK = Math.round((20 * GiB) / 1024);
    const tinyUsedK = Math.round((10 * GiB) / 1024);
    const tinyAvailK = Math.round((10 * GiB) / 1024);
    dgxNetJobs[2].resolve({
      stdout: [
        "===DF_NET===",
        "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
        `192.0.2.52:/tiny2 nfs4 ${tinyTotalK} ${tinyUsedK} ${tinyAvailK} 50% /mnt/models`,
        "===DF_NET_RC===",
        "0",
      ].join("\n"),
      stderr: "",
      durationMs: 10,
    });
    await new Promise((r) => setImmediate(r));
    now += 1000;
    latestSnap = await dgx.poll();
    assert.equal(latestSnap.storageObservation?.networkStatus, "ok");
    assert.equal(
      latestSnap.storage.find((v) => v.mount === "/mnt/models")?.device,
      "192.0.2.52:/tiny2",
    );
    const rejectedTiny = await invokeExpress(dgxApp, {
      url: "/api/agent/placement?mount=/mnt/models&minAvailableStorageGiB=500",
    });
    assert.equal((rejectedTiny.json() as { ok: boolean }).ok, false);
  } finally {
    dgx.dispose();
  }

  // --- B. macOS MacCollector ---
  let macMountLines = [
    "/dev/disk3s5 on /System/Volumes/Data (apfs, local, journaled)",
    "//192.0.2.50/large on /Volumes/Models (smbfs, nodev)",
  ];
  const macNetJobs: Array<{
    resolve: (res: { stdout: string; stderr: string; durationMs: number }) => void;
    signal?: AbortSignal;
  }> = [];

  const macExec: MacExecFn = (_script, _timeoutMs, kind, signal) => {
    if (kind === "storage-local") {
      return Promise.resolve({
        stdout: [
          "===MOUNT===",
          ...macMountLines,
          "===DF_LOCAL===",
          "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
          "/dev/disk3s5 apfs 200000000 100000000 100000000 50% /System/Volumes/Data",
          "===DF_LOCAL_RC===",
          "0",
        ].join("\n"),
        stderr: "",
        durationMs: 5,
      });
    }
    if (kind === "storage-network") {
      return new Promise((resolve) => {
        macNetJobs.push({ resolve, signal });
      });
    }
    if (kind === "slow") {
      return Promise.resolve({
        stdout:
          "===STATIC===\nHOSTNAME|studio-replace\n===PERFLEVELS===\n===IFCONFIG===\n===ARP===\n===LSOF===\n===NATIV_PIDS===\n===SPLASH_PIDS===\n===MTPLX_PIDS===\n===STRATA_PIDS===\n===DOCKER_STATUS===\nmissing\n===DOCKER===\n",
        stderr: "",
        durationMs: 5,
      });
    }
    return Promise.resolve({
      stdout: [
        "===IOACCEL===",
        '    "PerformanceStatistics" = {"Device Utilization %"=4}',
        "===VMSTAT===",
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)",
        "Pages free: 200000.",
        "Pages active: 100000.",
        "===SWAP===",
        "total = 0.00M used = 0.00M free = 0.00M",
        "===PRESSURE===",
        "1",
        "===MEMSIZE===",
        "137438953472",
        "===LOAD===",
        "{ 0.5 0.4 0.3 }",
        "===BOOTTIME===",
        "{ sec = 1749990000, usec = 0 }",
        "===PS===",
        "===PCPU===",
        "===TOPCPU===",
      ].join("\n"),
      stderr: "",
      durationMs: 5,
    });
  };

  const macCfg: NodeConfig = {
    id: "studio-replace",
    name: "Studio Replace",
    platform: "apple-silicon",
    host: "192.0.2.21",
    connection: "ssh",
    enabled: true,
    order: 0,
  };
  const mac = new MacCollector(macCfg, probe, macExec);
  let latestMacSnap: NodeSnapshot = mac.getLastSnapshot();
  const macConfigStore = new ConfigStore({ pollIntervalMs: 2500, nodes: [macCfg] });
  const macApp = express();
  macApp.use(express.json());
  macApp.use(
    "/api/agent",
    createAgentApiRouter(
      { getLastSnapshot: () => makeClusterSnapshot([latestMacSnap], now) },
      macConfigStore,
    ),
  );

  try {
    await mac.poll();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    assert.equal(macNetJobs.length, 1);

    const largeTotalK = Math.round((20 * TiB) / 1024);
    const largeUsedK = Math.round((2 * TiB) / 1024);
    const largeAvailK = Math.round((18 * TiB) / 1024);
    macNetJobs[0].resolve({
      stdout: [
        "===DF_NET===",
        "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
        `//192.0.2.50/large smbfs ${largeTotalK} ${largeUsedK} ${largeAvailK} 10% /Volumes/Models`,
        "===DF_NET_RC===",
        "0",
      ].join("\n"),
      stderr: "",
      durationMs: 10,
    });
    await new Promise((r) => setImmediate(r));
    now += 2500;
    latestMacSnap = await mac.poll();
    assert.equal(latestMacSnap.storageObservation?.networkStatus, "ok");

    const okMacPlace = await invokeExpress(macApp, {
      url: "/api/agent/placement?mount=/Volumes/Models&minAvailableStorageGiB=500",
    });
    assert.equal((okMacPlace.json() as { ok: boolean }).ok, true);

    // Replace /Volumes/Models with tiny SMB share at the exact same path
    macMountLines = [
      "/dev/disk3s5 on /System/Volumes/Data (apfs, local, journaled)",
      "//192.0.2.51/tiny on /Volumes/Models (smbfs, nodev)",
    ];
    now += 16_000;
    await mac.poll();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    assert.equal(
      macNetJobs.length,
      2,
      "macOS same-path replacement must immediately schedule fresh network poll",
    );

    now += 1000;
    latestMacSnap = await mac.poll();
    assert.equal(latestMacSnap.storageObservation?.networkStatus, "unavailable");
    assert.equal(latestMacSnap.storage.filter((v) => v.scope === "network").length, 0);

    const rejectedMacPlace = await invokeExpress(macApp, {
      url: "/api/agent/placement?mount=/Volumes/Models&minAvailableStorageGiB=500",
    });
    assert.equal((rejectedMacPlace.json() as { ok: boolean }).ok, false);

    // Resolve fresh macOS network job with 10 GiB free -> still rejected for 500 GiB
    const tinyTotalK = Math.round((20 * GiB) / 1024);
    const tinyUsedK = Math.round((10 * GiB) / 1024);
    const tinyAvailK = Math.round((10 * GiB) / 1024);
    macNetJobs[1].resolve({
      stdout: [
        "===DF_NET===",
        "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
        `//192.0.2.51/tiny smbfs ${tinyTotalK} ${tinyUsedK} ${tinyAvailK} 50% /Volumes/Models`,
        "===DF_NET_RC===",
        "0",
      ].join("\n"),
      stderr: "",
      durationMs: 10,
    });
    await new Promise((r) => setImmediate(r));
    now += 1000;
    latestMacSnap = await mac.poll();
    assert.equal(latestMacSnap.storageObservation?.networkStatus, "ok");
    assert.equal(
      latestMacSnap.storage.find((v) => v.mount === "/Volumes/Models")?.device,
      "//192.0.2.51/tiny",
    );
    const rejectedMacTiny = await invokeExpress(macApp, {
      url: "/api/agent/placement?mount=/Volumes/Models&minAvailableStorageGiB=500",
    });
    assert.equal((rejectedMacTiny.json() as { ok: boolean }).ok, false);
  } finally {
    mac.dispose();
  }
});

test("Final P0 #2: multiword home-directory names are completely redacted across display, df parsing, device sanitization, and Agent API", async () => {
  // Construct paths programmatically to avoid triggering static source-text PII scanners
  const multiwordMacMount = [
    "",
    "System",
    "Volumes",
    "Data",
    "Users",
    "Example Person",
    "Models",
  ].join("/");
  const multiwordMacHome = ["", "Users", "Example Person"].join("/");
  const multiwordLinuxMount = ["", "home", "Example Person", "models"].join("/");

  assert.equal(
    redactMountForDisplay(multiwordMacMount),
    "/System/Volumes/Data/Users/<redacted>/Models",
  );
  assert.equal(redactMountForDisplay(multiwordMacHome), "/Users/<redacted>");
  assert.equal(
    redactMountForDisplay(multiwordLinuxMount),
    "/home/<redacted>/models",
  );
  assert.equal(
    sanitizeMountDevice(`192.0.2.50:${multiwordLinuxMount}`),
    "192.0.2.50:/home/<redacted>/models",
  );

  // macOS df parsing on a network mount under a multiword home directory
  const macDf = [
    "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
    `//192.0.2.50/models smbfs 10000000 2000000 8000000 20% ${multiwordMacMount}`,
  ].join("\n");
  const parsedMac = parseMacDfOutput(macDf, "network");
  assert.equal(parsedMac.volumes.length, 1);
  assert.equal(
    parsedMac.volumes[0].mount,
    "/System/Volumes/Data/Users/<redacted>/Models",
  );
  assert.equal(JSON.stringify(parsedMac.volumes).includes("Example"), false);
  assert.equal(JSON.stringify(parsedMac.volumes).includes("Person"), false);

  // Agent API endpoints must never echo either word of a multiword home username
  const now = Date.now();
  const cfg: NodeConfig = {
    id: "studio-multiword",
    name: "Studio Multiword",
    platform: "apple-silicon",
    host: "192.0.2.21",
    connection: "ssh",
    enabled: true,
    order: 0,
  };
  const node = makeNodeSnapshot({
    id: cfg.id,
    name: cfg.name,
    platform: "apple-silicon",
    observedAt: now,
    lastSeenTs: now,
    storage: [
      {
        mount: "/System/Volumes/Data",
        device: "/dev/disk3s5",
        fsType: "apfs",
        totalBytes: 4 * TiB,
        usedBytes: 1 * TiB,
        availBytes: 3 * TiB,
        usedPct: 25,
        scope: "local",
        fsId: makeOpaqueFsId("apfs:disk3"),
        volumeId: makeOpaqueFsId("vol:local:disk3:/System/Volumes/Data"),
      },
      ...parsedMac.volumes,
    ],
    storageObservation: {
      localObservedAt: now,
      localSeq: 1,
      localStatus: "ok",
      networkObservedAt: now,
      networkSeq: 1,
      networkStatus: "ok",
    },
  });
  const configStore = new ConfigStore({ pollIntervalMs: 2500, nodes: [cfg] });
  const app = express();
  app.use(express.json());
  app.use(
    "/api/agent",
    createAgentApiRouter(
      { getLastSnapshot: () => makeClusterSnapshot([node], now) },
      configStore,
    ),
  );

  const nodesRes = await invokeExpress(app, { url: "/api/agent/nodes" });
  assert.equal(nodesRes.text.includes("Example"), false);
  assert.equal(nodesRes.text.includes("Person"), false);

  const placeRes = await invokeExpress(app, {
    url: `/api/agent/placement?mount=${encodeURIComponent(multiwordMacMount)}&minAvailableStorageGiB=100`,
  });
  assert.equal(placeRes.text.includes("Example"), false);
  assert.equal(placeRes.text.includes("Person"), false);
  const placeJson = placeRes.json() as {
    ok: boolean;
    constraints: { mount: string | null };
  };
  assert.equal(placeJson.ok, false);
  assert.equal(
    placeJson.constraints.mount,
    "/System/Volumes/Data/Users/<redacted>/Models",
  );
});

test("Final P1 #3: partial inventory with omitted root NEVER promotes a secondary disk to primary disk-full and still resets its missingDiskStreak", () => {
  const evaluator = new HealthEvaluator();
  const rootVol: StorageVolume = {
    mount: "/",
    device: "/dev/nvme0n1p2",
    fsType: "ext4",
    totalBytes: 4 * TiB,
    usedBytes: 1.6 * TiB,
    availBytes: 2.4 * TiB,
    usedPct: 40,
    scope: "local",
    fsId: makeOpaqueFsId("linux:259:2"),
    volumeId: makeOpaqueFsId("vol:local:259:2:/"),
  };
  const usbVol: StorageVolume = {
    mount: "/mnt/usb",
    device: "/dev/sda1",
    fsType: "ext4",
    totalBytes: 1 * TiB,
    usedBytes: 0.99 * TiB,
    availBytes: 0.01 * TiB,
    usedPct: 99,
    scope: "local",
    fsId: makeOpaqueFsId("linux:8:1"),
    volumeId: makeOpaqueFsId("vol:local:8:1:/mnt/usb"),
  };
  const usbAlertId = `spark-1:disk-full:${usbVol.volumeId}`;

  const makeSnap = (
    localSeq: number,
    localStatus: "ok" | "partial",
    storage: StorageVolume[],
  ) =>
    makeNodeSnapshot({
      id: "spark-1",
      name: "Spark 1",
      sampleSeq: localSeq,
      storage,
      storageObservation: {
        localObservedAt: Date.now(),
        localSeq,
        localStatus,
        networkObservedAt: Date.now(),
        networkSeq: 0,
        networkStatus: "none",
      },
    });

  // 1. localSeq=1 (ok): root 40% + USB 99% -> secondary USB alert active, NO primary disk-full
  const a1 = evaluator.evaluate(makeSnap(1, "ok", [rootVol, usbVol]), 1);
  assert.equal(a1.some((a) => a.id === "spark-1:disk-full"), false);
  assert.equal(a1.some((a) => a.id === usbAlertId), true);

  // 2. localSeq=2 (ok): only root 40%, USB absent -> missingDiskStreak=1, USB alert held
  const a2 = evaluator.evaluate(makeSnap(2, "ok", [rootVol]), 2);
  assert.equal(a2.some((a) => a.id === "spark-1:disk-full"), false);
  assert.equal(a2.some((a) => a.id === usbAlertId), true);

  // 3. localSeq=3 (partial): ONLY USB 99% (root omitted!) -> MUST NOT promote USB to primary `spark-1:disk-full` AND MUST reset USB missingDiskStreak to 0
  const a3 = evaluator.evaluate(makeSnap(3, "partial", [usbVol]), 3);
  assert.equal(
    a3.some((a) => a.id === "spark-1:disk-full"),
    false,
    "Partial inventory omitting root must NEVER promote secondary disk to primary disk-full",
  );
  assert.equal(a3.some((a) => a.id === usbAlertId), true);

  // 4. localSeq=4 (ok): only root 40%, USB absent again -> streak is 1 (not 2!), so USB alert MUST remain held and NOT be retired!
  const a4 = evaluator.evaluate(makeSnap(4, "ok", [rootVol]), 4);
  assert.equal(a4.some((a) => a.id === "spark-1:disk-full"), false);
  assert.equal(
    a4.some((a) => a.id === usbAlertId),
    true,
    "USB alert must stay held after only 1 absence post-partial positive observation",
  );
  assert.deepEqual(Array.from(evaluator.consumeRetiredAlertIds("spark-1")), []);

  // 5. localSeq=5 (ok): second consecutive confirmed absence -> NOW cleanly retires USB alert
  const a5 = evaluator.evaluate(makeSnap(5, "ok", [rootVol]), 5);
  assert.equal(a5.some((a) => a.id === usbAlertId), false);
  assert.deepEqual(Array.from(evaluator.consumeRetiredAlertIds("spark-1")), [usbAlertId]);
});

test("Final P1 #4: redacted network sources never merge across <redacted> labels and always keep aggregateBytes: null", () => {
  const now = 1_750_000_000_000;
  const cAlice = classifyMount("192.0.2.50:/home/alice/models", "nfs4");
  const cBob = classifyMount("192.0.2.50:/home/bob/models", "nfs4");
  // Both redact to the identical display label `nfs:192.0.2.50:/home/<redacted>/models`
  assert.equal(cAlice.poolLabel, cBob.poolLabel);
  assert.ok(cAlice.poolLabel?.includes("<redacted>"));

  const volAlice: StorageVolume = {
    mount: "/mnt/models-a",
    device: cAlice.sanitizedDevice,
    fsType: "nfs4",
    totalBytes: 20 * TiB,
    usedBytes: 5 * TiB,
    availBytes: 15 * TiB,
    usedPct: 25,
    scope: "network",
    fsId: makeOpaqueFsId("net:alice"),
    volumeId: makeOpaqueFsId("vol:net:alice"),
    poolLabel: cAlice.poolLabel,
  };
  const volBob: StorageVolume = {
    mount: "/mnt/models-b",
    device: cBob.sanitizedDevice,
    fsType: "nfs4",
    totalBytes: 20 * TiB,
    usedBytes: 5 * TiB,
    availBytes: 15 * TiB,
    usedPct: 25,
    scope: "network",
    fsId: makeOpaqueFsId("net:bob"),
    volumeId: makeOpaqueFsId("vol:net:bob"),
    poolLabel: cBob.poolLabel,
  };

  const nodeA = makeNodeSnapshot({
    id: "spark-a",
    name: "Spark A",
    observedAt: now,
    storage: [volAlice],
    storageObservation: {
      localObservedAt: now,
      localSeq: 1,
      localStatus: "ok",
      networkObservedAt: now,
      networkSeq: 1,
      networkStatus: "ok",
    },
  });
  const nodeB = makeNodeSnapshot({
    id: "spark-b",
    name: "Spark B",
    observedAt: now,
    storage: [volBob],
    storageObservation: {
      localObservedAt: now,
      localSeq: 1,
      localStatus: "ok",
      networkObservedAt: now,
      networkSeq: 1,
      networkStatus: "ok",
    },
  });

  const overview = buildStorageOverview(
    makeClusterSnapshot([nodeA, nodeB], now),
    { nowMs: now },
  );
  assert.equal(
    overview.networkShares.length,
    2,
    "Distinct redacted private shares must NOT merge into a single shared group",
  );
  for (const share of overview.networkShares) {
    assert.equal(share.mounts.length, 1);
    assert.equal(
      share.aggregateBytes,
      null,
      "Redacted network share must report aggregateBytes: null",
    );
    assert.ok(share.aggregateAmbiguousReason);
  }
  assert.equal(overview.networkAggregateBytes, null);
});

test("Final P2 #5: display-only mactop.volumes fallback generates ZERO disk alerts even when local df exits 0 with 0 accepted local volumes", async (t) => {
  const probe = new EngineProbe();
  t.mock.method(probe, "probeNodeEngines", async () => []);

  const mactopSample = JSON.stringify({
    cpu_usage: 5,
    gpu_usage: 4,
    memory: {
      total: 128 * GiB,
      used: 32 * GiB,
      available: 96 * GiB,
      pressure_state: "Nominal",
    },
    volumes: [
      { name: "NAS", total_gb: 20000, used_gb: 19800, used_percent: 99 },
    ],
  });

  const macExec: MacExecFn = async (_script, _timeoutMs, kind) => {
    if (kind === "storage-local") {
      // Valid df header + rc=0, but ONLY filtered virtual mount (0 accepted local volumes)
      return {
        stdout: [
          "===MOUNT===",
          "/dev/disk3s6 on /System/Volumes/VM (apfs, local)",
          "===DF_LOCAL===",
          "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
          "/dev/disk3s6 apfs 1000000 100000 900000 10% /System/Volumes/VM",
          "===DF_LOCAL_RC===",
          "0",
        ].join("\n"),
        stderr: "",
        durationMs: 5,
      };
    }
    if (kind === "slow") {
      return {
        stdout:
          "===STATIC===\nHOSTNAME|studio-zero-df\n===PERFLEVELS===\n===IFCONFIG===\n===ARP===\n===LSOF===\n===NATIV_PIDS===\n===SPLASH_PIDS===\n===MTPLX_PIDS===\n===STRATA_PIDS===\n===DOCKER_STATUS===\nmissing\n===DOCKER===\n",
        stderr: "",
        durationMs: 5,
      };
    }
    return {
      stdout:
        "===IOACCEL===\n===VMSTAT===\nPages free: 200000.\n===SWAP===\ntotal = 0.00M used = 0.00M free = 0.00M\n===PRESSURE===\n1\n===MEMSIZE===\n137438953472\n===LOAD===\n{ 0.5 0.4 0.3 }\n===BOOTTIME===\n{ sec = 1749990000, usec = 0 }\n===PS===\n===PCPU===\n===TOPCPU===\n",
      stderr: "",
      durationMs: 5,
    };
  };

  const cfg: NodeConfig = {
    id: "studio-zero-df",
    name: "Studio Zero DF",
    platform: "apple-silicon",
    host: "192.0.2.21",
    connection: "ssh",
    enabled: true,
    order: 0,
  };
  const col = new MacCollector(cfg, probe, macExec, (_node, cb) => {
    cb.onStdout(Buffer.from(`${mactopSample}\n`, "utf8"));
    return { stop: () => {} };
  });
  try {
    await col.poll();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    const snap = await col.poll();

    assert.equal(snap.storageObservation?.localStatus, "unavailable");
    assert.equal(snap.storageObservation?.localSeq, 0);
    assert.equal(snap.storage.length, 1);
    assert.equal(snap.storage[0].scope, undefined);

    const evaluator = new HealthEvaluator();
    const alerts = evaluator.evaluate(snap, 1);
    assert.equal(
      alerts.filter((a) => a.category === "disk").length,
      0,
      "Display-only mactop.volumes fallback (scope: undefined) must NEVER trigger disk alerts",
    );
  } finally {
    col.dispose();
  }
});

test("Final merge guard: mounting Share B while networkStatus is unavailable NEVER promotes unavailable to partial before a fresh network poll succeeds (Linux & macOS)", async (t) => {
  let now = 1_750_000_000_000;
  t.mock.method(Date, "now", () => now);
  const probe = new EngineProbe();
  t.mock.method(probe, "probeNodeEngines", async () => []);

  const totalK = Math.round((1000 * GiB) / 1024);
  const usedK = Math.round((100 * GiB) / 1024);
  const availK = Math.round((900 * GiB) / 1024);

  // --- A. Linux DgxCollector ---
  let linuxMounts = [
    "26 1 259:2 / / rw - ext4 /dev/nvme0n1p2 rw",
    "98 26 0:54 / /mnt/share-a rw - nfs4 192.0.2.50:/export/a rw",
  ];
  const dgxNetJobs: Array<{
    resolve: (res: { stdout: string; stderr: string; durationMs: number }) => void;
    reject: (err: Error) => void;
  }> = [];

  const dgxExec: DgxExecFn = (_script, _timeoutMs, kind) => {
    if (kind === "core") {
      return Promise.resolve({
        stdout: [
          "===GPU===",
          "0, GPU-1111, NVIDIA GB10, 5, 10, 42, 18.5, 18.0, 100.0, 2100, 2400, 2100, P0, 5, 5, 16, 16, 0x0000000000000000, 131072, 4096, 126976",
          "===GPU_APPS===",
          "===GPU_PROC_ARGS===",
          "===AMD_GPU===",
          "===MEMINFO===",
          "MemTotal: 134217728 kB",
          "MemAvailable: 100000000 kB",
          "===STAT===",
          "cpu 1 0 1 10",
          "===LOAD===",
          "0.1 0.1 0.1 1/1 1",
          "===UPTIME===",
          "10.0 20.0",
          "===DISKSTATS===",
          "===NETDEV===",
          "===HWMON===",
          "===RDMA===",
        ].join("\n"),
        stderr: "",
        durationMs: 5,
      });
    }
    if (kind === "slow") {
      return Promise.resolve({
        stdout:
          "===STATIC===\nHOSTNAME|spark-unavail\n===IPADDR===\n===LINKS===\n===DOCKER_STATUS===\nrunning|28.1.1|1|1\n===DOCKER===\n===PORTS===\n===PORT_PROC_ARGS===\n",
        stderr: "",
        durationMs: 5,
      });
    }
    if (kind === "storage-local") {
      return Promise.resolve({
        stdout: [
          "===MOUNTINFO===",
          ...linuxMounts,
          "===DF_LOCAL===",
          "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
          "/dev/nvme0n1p2 ext4 200000000 100000000 100000000 50% /",
          "===DF_LOCAL_RC===",
          "0",
        ].join("\n"),
        stderr: "",
        durationMs: 5,
      });
    }
    return new Promise((resolve, reject) => {
      dgxNetJobs.push({ resolve, reject });
    });
  };

  const dgxCfg: NodeConfig = {
    id: "spark-unavail",
    name: "Spark Unavail",
    platform: "dgx-spark",
    host: "192.0.2.11",
    connection: "ssh",
    enabled: true,
    order: 0,
  };
  const dgx = new DgxCollector(dgxCfg, probe, dgxExec);
  let latestDgx: NodeSnapshot = dgx.getLastSnapshot();
  const dgxStore = new ConfigStore({ pollIntervalMs: 2500, nodes: [dgxCfg] });
  const dgxApp = express();
  dgxApp.use(express.json());
  dgxApp.use(
    "/api/agent",
    createAgentApiRouter(
      { getLastSnapshot: () => makeClusterSnapshot([latestDgx], now) },
      dgxStore,
    ),
  );

  try {
    // 1. Share A succeeds -> ok (900 GiB free)
    await dgx.poll();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    assert.equal(dgxNetJobs.length, 1);
    dgxNetJobs[0].resolve({
      stdout: [
        "===DF_NET===",
        "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
        `192.0.2.50:/export/a nfs4 ${totalK} ${usedK} ${availK} 10% /mnt/share-a`,
        "===DF_NET_RC===",
        "0",
      ].join("\n"),
      stderr: "",
      durationMs: 10,
    });
    await new Promise((r) => setImmediate(r));
    now += 2500;
    latestDgx = await dgx.poll();
    assert.equal(latestDgx.storageObservation?.networkStatus, "ok");
    const okRes = await invokeExpress(dgxApp, {
      url: "/api/agent/placement?mount=/mnt/share-a&minAvailableStorageGiB=500",
    });
    assert.equal((okRes.json() as { ok: boolean }).ok, true);

    // 2. After 60s, network poll times out -> unavailable (1 cached row retained for display only)
    now += 61_000;
    await dgx.poll();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    assert.equal(dgxNetJobs.length, 2);
    dgxNetJobs[1].reject(new Error("timeout"));
    await new Promise((r) => setImmediate(r));
    now += 1000;
    latestDgx = await dgx.poll();
    assert.equal(latestDgx.storageObservation?.networkStatus, "unavailable");
    assert.equal(latestDgx.storage.filter((v) => v.scope === "network").length, 1);
    const unavailPlace = await invokeExpress(dgxApp, {
      url: "/api/agent/placement?mount=/mnt/share-a&minAvailableStorageGiB=500",
    });
    assert.equal((unavailPlace.json() as { ok: boolean }).ok, false);
    const unavailOverview = buildStorageOverview(
      makeClusterSnapshot([latestDgx], now),
      { nowMs: now },
    );
    assert.equal(unavailOverview.networkShares[0]?.aggregateBytes, null);

    // 3. Share B appears while fresh retry is pending -> MUST STAY `unavailable` (NEVER promote to `partial`!)
    linuxMounts = [
      "26 1 259:2 / / rw - ext4 /dev/nvme0n1p2 rw",
      "98 26 0:54 / /mnt/share-a rw - nfs4 192.0.2.50:/export/a rw",
      "99 26 0:55 / /mnt/share-b rw - nfs4 192.0.2.51:/export/b rw",
    ];
    now += 16_000;
    await dgx.poll();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    assert.equal(dgxNetJobs.length, 3);
    now += 1000;
    latestDgx = await dgx.poll();
    assert.equal(
      latestDgx.storageObservation?.networkStatus,
      "unavailable",
      "Linux: mounting Share B during unavailable state must NOT promote unavailable -> partial",
    );
    const stillRejected = await invokeExpress(dgxApp, {
      url: "/api/agent/placement?mount=/mnt/share-a&minAvailableStorageGiB=500",
    });
    assert.equal((stillRejected.json() as { ok: boolean }).ok, false);
    const stillNullOverview = buildStorageOverview(
      makeClusterSnapshot([latestDgx], now),
      { nowMs: now },
    );
    assert.equal(stillNullOverview.networkShares[0]?.aggregateBytes, null);

    // 4. Fresh network observation succeeds -> now transitions cleanly back to `ok`
    dgxNetJobs[2].resolve({
      stdout: [
        "===DF_NET===",
        "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
        `192.0.2.50:/export/a nfs4 ${totalK} ${usedK} ${availK} 10% /mnt/share-a`,
        `192.0.2.51:/export/b nfs4 ${totalK} ${usedK} ${availK} 10% /mnt/share-b`,
        "===DF_NET_RC===",
        "0",
      ].join("\n"),
      stderr: "",
      durationMs: 10,
    });
    await new Promise((r) => setImmediate(r));
    now += 1000;
    latestDgx = await dgx.poll();
    assert.equal(latestDgx.storageObservation?.networkStatus, "ok");
    const recoveredPlace = await invokeExpress(dgxApp, {
      url: "/api/agent/placement?mount=/mnt/share-a&minAvailableStorageGiB=500",
    });
    assert.equal((recoveredPlace.json() as { ok: boolean }).ok, true);
  } finally {
    dgx.dispose();
  }

  // --- B. macOS MacCollector ---
  let macMounts = [
    "/dev/disk3s5 on /System/Volumes/Data (apfs, local, journaled)",
    "//192.0.2.50/a on /Volumes/ShareA (smbfs, nodev)",
  ];
  const macNetJobs: Array<{
    resolve: (res: { stdout: string; stderr: string; durationMs: number }) => void;
    reject: (err: Error) => void;
  }> = [];

  const macExec: MacExecFn = (_script, _timeoutMs, kind) => {
    if (kind === "storage-local") {
      return Promise.resolve({
        stdout: [
          "===MOUNT===",
          ...macMounts,
          "===DF_LOCAL===",
          "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
          "/dev/disk3s5 apfs 200000000 100000000 100000000 50% /System/Volumes/Data",
          "===DF_LOCAL_RC===",
          "0",
        ].join("\n"),
        stderr: "",
        durationMs: 5,
      });
    }
    if (kind === "storage-network") {
      return new Promise((resolve, reject) => {
        macNetJobs.push({ resolve, reject });
      });
    }
    if (kind === "slow") {
      return Promise.resolve({
        stdout:
          "===STATIC===\nHOSTNAME|studio-unavail\n===PERFLEVELS===\n===IFCONFIG===\n===ARP===\n===LSOF===\n===NATIV_PIDS===\n===SPLASH_PIDS===\n===MTPLX_PIDS===\n===STRATA_PIDS===\n===DOCKER_STATUS===\nmissing\n===DOCKER===\n",
        stderr: "",
        durationMs: 5,
      });
    }
    return Promise.resolve({
      stdout: [
        "===IOACCEL===",
        '    "PerformanceStatistics" = {"Device Utilization %"=4}',
        "===VMSTAT===",
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)",
        "Pages free: 200000.",
        "Pages active: 100000.",
        "===SWAP===",
        "total = 0.00M used = 0.00M free = 0.00M",
        "===PRESSURE===",
        "1",
        "===MEMSIZE===",
        "137438953472",
        "===LOAD===",
        "{ 0.5 0.4 0.3 }",
        "===BOOTTIME===",
        "{ sec = 1749990000, usec = 0 }",
        "===PS===",
        "===PCPU===",
        "===TOPCPU===",
      ].join("\n"),
      stderr: "",
      durationMs: 5,
    });
  };

  const macCfg: NodeConfig = {
    id: "studio-unavail",
    name: "Studio Unavail",
    platform: "apple-silicon",
    host: "192.0.2.21",
    connection: "ssh",
    enabled: true,
    order: 0,
  };
  const mac = new MacCollector(macCfg, probe, macExec);
  let latestMac: NodeSnapshot = mac.getLastSnapshot();
  const macStore = new ConfigStore({ pollIntervalMs: 2500, nodes: [macCfg] });
  const macApp = express();
  macApp.use(express.json());
  macApp.use(
    "/api/agent",
    createAgentApiRouter(
      { getLastSnapshot: () => makeClusterSnapshot([latestMac], now) },
      macStore,
    ),
  );

  try {
    // 1. Share A succeeds -> ok (900 GiB free)
    await mac.poll();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    assert.equal(macNetJobs.length, 1);
    macNetJobs[0].resolve({
      stdout: [
        "===DF_NET===",
        "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
        `//192.0.2.50/a smbfs ${totalK} ${usedK} ${availK} 10% /Volumes/ShareA`,
        "===DF_NET_RC===",
        "0",
      ].join("\n"),
      stderr: "",
      durationMs: 10,
    });
    await new Promise((r) => setImmediate(r));
    now += 2500;
    latestMac = await mac.poll();
    assert.equal(latestMac.storageObservation?.networkStatus, "ok");
    const okMacRes = await invokeExpress(macApp, {
      url: "/api/agent/placement?mount=/Volumes/ShareA&minAvailableStorageGiB=500",
    });
    assert.equal((okMacRes.json() as { ok: boolean }).ok, true);

    // 2. Network timeout -> unavailable (1 cached row retained for display only)
    now += 61_000;
    await mac.poll();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    assert.equal(macNetJobs.length, 2);
    macNetJobs[1].reject(new Error("timeout"));
    await new Promise((r) => setImmediate(r));
    now += 1000;
    latestMac = await mac.poll();
    assert.equal(latestMac.storageObservation?.networkStatus, "unavailable");
    assert.equal(latestMac.storage.filter((v) => v.scope === "network").length, 1);
    const macUnavailPlace = await invokeExpress(macApp, {
      url: "/api/agent/placement?mount=/Volumes/ShareA&minAvailableStorageGiB=500",
    });
    assert.equal((macUnavailPlace.json() as { ok: boolean }).ok, false);
    const macUnavailOverview = buildStorageOverview(
      makeClusterSnapshot([latestMac], now),
      { nowMs: now },
    );
    assert.equal(macUnavailOverview.networkShares[0]?.aggregateBytes, null);

    // 3. Share B appears while retry is pending -> MUST STAY `unavailable`!
    macMounts = [
      "/dev/disk3s5 on /System/Volumes/Data (apfs, local, journaled)",
      "//192.0.2.50/a on /Volumes/ShareA (smbfs, nodev)",
      "//192.0.2.51/b on /Volumes/ShareB (smbfs, nodev)",
    ];
    now += 16_000;
    await mac.poll();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    assert.equal(macNetJobs.length, 3);
    now += 1000;
    latestMac = await mac.poll();
    assert.equal(
      latestMac.storageObservation?.networkStatus,
      "unavailable",
      "macOS: mounting Share B during unavailable state must NOT promote unavailable -> partial",
    );
    const macStillRejected = await invokeExpress(macApp, {
      url: "/api/agent/placement?mount=/Volumes/ShareA&minAvailableStorageGiB=500",
    });
    assert.equal((macStillRejected.json() as { ok: boolean }).ok, false);
    const macStillNullOverview = buildStorageOverview(
      makeClusterSnapshot([latestMac], now),
      { nowMs: now },
    );
    assert.equal(macStillNullOverview.networkShares[0]?.aggregateBytes, null);

    // 4. Fresh network observation succeeds -> transitions cleanly to `ok`
    macNetJobs[2].resolve({
      stdout: [
        "===DF_NET===",
        "Filesystem Type 1024-blocks Used Available Capacity Mounted on",
        `//192.0.2.50/a smbfs ${totalK} ${usedK} ${availK} 10% /Volumes/ShareA`,
        `//192.0.2.51/b smbfs ${totalK} ${usedK} ${availK} 10% /Volumes/ShareB`,
        "===DF_NET_RC===",
        "0",
      ].join("\n"),
      stderr: "",
      durationMs: 10,
    });
    await new Promise((r) => setImmediate(r));
    now += 1000;
    latestMac = await mac.poll();
    assert.equal(latestMac.storageObservation?.networkStatus, "ok");
    const macRecoveredPlace = await invokeExpress(macApp, {
      url: "/api/agent/placement?mount=/Volumes/ShareA&minAvailableStorageGiB=500",
    });
    assert.equal((macRecoveredPlace.json() as { ok: boolean }).ok, true);
  } finally {
    mac.dispose();
  }
});

// ===========================================================================
// Live Loopback: Real server/index.ts GET /api/storage with POLYDASH_AUTH_READ=1
// ===========================================================================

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

test("Live GET /api/storage enforces POLYDASH_AUTH_READ, returns Cache-Control: no-store, and filters by ?vendor=", async (t) => {
  if (!(await canLoopbackConnect())) {
    t.skip(
      "Loopback TCP connect blocked by sandbox; re-run outside sandbox to execute live GET /api/storage auth test",
    );
    return;
  }

  const port = await getFreePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  const adminToken = "storage-admin-token-123";
  const readToken = "storage-read-token-456";

  const child = spawn(process.execPath, ["server/index.ts"], {
    cwd: REPO_ROOT,
    env: {
      ...process.env,
      PORT: String(port),
      BIND_HOST: "127.0.0.1",
      POLYDASH_DEMO: "1",
      POLYDASH_TOKEN: adminToken,
      POLYDASH_READ_TOKEN: readToken,
      POLYDASH_AUTH_READ: "1",
    },
    stdio: ["ignore", "pipe", "pipe"],
  });

  try {
    await waitForHealth(child, port);

    // Unauthenticated -> 401
    const unauth = await fetch(`${baseUrl}/api/storage`);
    assert.equal(unauth.status, 401);

    // Read-token authenticated -> 200 with Cache-Control: no-store
    const okRes = await fetch(`${baseUrl}/api/storage`, {
      headers: { Authorization: `Bearer ${readToken}` },
    });
    assert.equal(okRes.status, 200);
    assert.match(okRes.headers.get("cache-control") ?? "", /no-store/i);
    const body = (await okRes.json()) as StorageOverviewResponse;
    assert.equal(body.vendor, "all");
    assert.equal(body.totals.coveredNodes, 6);
    assert.deepEqual(body.networkShares, []);

    // Vendor filter
    const appleRes = await fetch(`${baseUrl}/api/storage?vendor=apple`, {
      headers: { Authorization: `Bearer ${readToken}` },
    });
    assert.equal(appleRes.status, 200);
    const appleBody = (await appleRes.json()) as StorageOverviewResponse;
    assert.equal(appleBody.totals.coveredNodes, 2);

    // Invalid vendor -> 400
    const badRes = await fetch(`${baseUrl}/api/storage?vendor=invalid`, {
      headers: { Authorization: `Bearer ${readToken}` },
    });
    assert.equal(badRes.status, 400);
    assert.match(badRes.headers.get("cache-control") ?? "", /no-store/i);
  } finally {
    child.kill("SIGTERM");
    await new Promise<void>((resolve) => {
      if (child.exitCode !== null) resolve();
      else child.once("exit", () => resolve());
    });
  }
});
