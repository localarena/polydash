import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createDemoCluster } from "../server/demoFixture.ts";
import { buildStorageOverview } from "../shared/storage.ts";
import type {
  NodeConfig,
  NodeModelInventory,
  NodeSnapshot,
  StorageOverviewResponse,
} from "../shared/types.ts";
import {
  buildStorageApiUrl,
  createInitialModelCacheRefreshState,
  createInitialStorageFetchState,
  createModelCacheRefreshController,
  createStorageFetchController,
  startStoragePollingSession,
  type ModelCacheRefreshState,
  type StorageFetchInit,
  type StorageFetchResponse,
  type StorageFetchState,
} from "../web/src/lib/storageFetchController.ts";
import {
  computeTotalOrphanBlobCandidateBytes,
  evaluateModelFitPerNode,
  filterModelInventoryRows,
  flattenModelInventoryRows,
  parseAndValidateModelDirsText,
} from "../web/src/lib/modelLibraryView.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");

function makeTempDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function makeBaseNode(overrides: Partial<NodeSnapshot> = {}): NodeSnapshot {
  const now = 1_770_000_000_000;
  return {
    id: "spark-1",
    name: "spark-1",
    platform: "dgx-spark",
    host: "192.0.2.10",
    status: "online",
    role: "standalone",
    peerNodeId: null,
    clusterGroup: null,
    tpSize: null,
    lastSeenTs: now,
    sampleSeq: 10,
    observedAt: now,
    stale: false,
    initializing: false,
    pollLatencyMs: 12,
    error: null,
    uptimeSec: 3600,
    staticInfo: {
      hostname: "spark-1",
      os: "Ubuntu 24.04",
      kernel: "6.8.0",
      arch: "arm64",
      chipLabel: "GB10",
      cpuModel: "Grace",
      cpuCores: 20,
      gpuModel: "NVIDIA GB10",
      driverVersion: "580.0",
      cudaVersion: "13.0",
      lanIp: "192.0.2.10",
      tailscaleIp: null,
      ringIp: null,
      totalMemoryBytes: 128 * 1024 ** 3,
    },
    gpu: {
      name: "NVIDIA GB10",
      utilPct: 12,
      memUtilPct: 20,
      tempC: 45,
      powerW: 35,
      powerAvgW: 35,
      powerLimitW: 120,
      smClockMhz: 1500,
      maxSmClockMhz: 2400,
      graphicsClockMhz: 1500,
      pstate: "P0",
      throttleReasons: [],
      throttling: false,
      pcie: null,
      vramTotalBytes: 128 * 1024 ** 3,
      vramUsedBytes: 24 * 1024 ** 3,
      vramFreeBytes: 104 * 1024 ** 3,
      processes: [],
    },
    memory: {
      unified: true,
      totalBytes: 128 * 1024 ** 3,
      availableBytes: 100 * 1024 ** 3,
      freeBytes: 96 * 1024 ** 3,
      usedBytes: 28 * 1024 ** 3,
      gpuUsedBytes: 24 * 1024 ** 3,
      cpuUsedBytes: 4 * 1024 ** 3,
      cachedBytes: 4 * 1024 ** 3,
      buffersBytes: 0,
      wiredBytes: null,
      compressedBytes: null,
      swapUsedBytes: 0,
      swapTotalBytes: 0,
      pressureLevel: "normal",
    },
    cpu: {
      utilPct: 10,
      cores: 20,
      model: "Grace",
      loadAvg: [0.5, 0.4, 0.3],
      tempC: 44,
      powerW: 12,
    },
    thermals: {
      fans: [],
      sensors: [],
      maxSocTempC: 45,
      maxNicTempC: 40,
      maxNvmeTempC: 48,
    },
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
    ...overrides,
  };
}

test("StoragePage & NodeCard React SSR + StrictMode: local-only progressive disclosure, network shares, honest states, and primary local volume selection", async () => {
  const esbuildUrl = pathToFileURL(
    path.join(REPO_ROOT, "web/node_modules/esbuild/lib/main.js"),
  ).href;
  const esbuild = (await import(esbuildUrl)) as {
    build: (opts: Record<string, unknown>) => Promise<unknown>;
  };

  const tmpDir = makeTempDir("polydash-storage-ui-ssr-");
  const outFile = path.join(tmpDir, "StorageUi.ssr.cjs");

  try {
    await esbuild.build({
      stdin: {
        contents: `
          import React from 'react';
          import { renderToStaticMarkup } from 'react-dom/server';
          import { StoragePage } from './src/pages/StoragePage.tsx';
          import { NodeCard } from './src/components/NodeCard.tsx';
          export function renderStoragePage(initialOverview) {
            return renderToStaticMarkup(
              React.createElement(
                React.StrictMode,
                null,
                React.createElement(StoragePage, { initialOverview }),
              ),
            );
          }
          export function renderNodeCard(node) {
            return renderToStaticMarkup(
              React.createElement(
                React.StrictMode,
                null,
                React.createElement(NodeCard, { node }),
              ),
            );
          }
        `,
        resolveDir: path.join(REPO_ROOT, "web"),
        loader: "tsx",
      },
      outfile: outFile,
      bundle: true,
      platform: "node",
      format: "cjs",
      jsx: "automatic",
      nodePaths: [path.join(REPO_ROOT, "web/node_modules")],
      alias: {
        "@shared": path.join(REPO_ROOT, "shared"),
        "@": path.join(REPO_ROOT, "web/src"),
      },
    });

    const requireFromHere = createRequire(import.meta.url);
    const { renderStoragePage, renderNodeCard } = requireFromHere(outFile) as {
      renderStoragePage: (overview: StorageOverviewResponse) => string;
      renderNodeCard: (node: NodeSnapshot) => string;
    };

    // 1. Local-only demo cluster: ZERO NAS tile, card, or boilerplate
    const demo = createDemoCluster({ nowFn: () => 1_770_000_000_000 });
    const demoSnap = demo.clusterManager.getLastSnapshot();
    const localOverview = buildStorageOverview(demoSnap, {
      vendor: "all",
      nowMs: demoSnap.generatedAt,
    });
    assert.equal(localOverview.networkShares.length, 0);

    const localHtml = renderStoragePage(localOverview);
    assert.match(localHtml, /Fleet Local Free \/ Total/);
    assert.match(localHtml, /Tightest Local Mount/);
    assert.match(localHtml, /Aggregate Disk I\/O/);
    assert.doesNotMatch(localHtml, /Detected Network Shares/i);
    assert.doesNotMatch(localHtml, /\bNAS\b/);
    assert.match(localHtml, /\/node\//);

    // 2. Mixed cluster with HTTP-only unsupported, offline, stale, and detected network shares
    const now = 1_770_000_000_000;
    const mixedOverview: StorageOverviewResponse = {
      generatedAt: now,
      vendor: "all",
      totals: {
        localTotalBytes: 4 * 1024 ** 4,
        localUsedBytes: 2 * 1024 ** 4,
        localAvailBytes: 2 * 1024 ** 4,
        localUsedPct: 50,
        totalNodes: 4,
        coveredNodes: 1,
        unsupportedNodes: 1,
        unavailableNodes: 0,
        offlineOrStaleNodes: 2,
        totalReadBytesPerSec: 120 * 1024 ** 2,
        totalWriteBytesPerSec: 45 * 1024 ** 2,
        tightestMount: {
          nodeId: "spark-1",
          nodeName: "spark-1",
          mount: "/data",
          fsType: "ext4",
          totalBytes: 2 * 1024 ** 4,
          usedBytes: Math.round(1.7 * 1024 ** 4),
          availBytes: Math.round(0.3 * 1024 ** 4),
          usedPct: 85,
        },
        detectedNetworkShareCount: 2,
      },
      nodes: [
        {
          nodeId: "spark-1",
          nodeName: "spark-1",
          platform: "dgx-spark",
          vendor: "nvidia",
          status: "online",
          stale: false,
          storageState: "ok",
          localObservedAt: now - 5_000,
          localSeq: 4,
          networkObservedAt: now - 5_000,
          networkStatus: "ok",
          localTotalBytes: 4 * 1024 ** 4,
          localUsedBytes: 2 * 1024 ** 4,
          localAvailBytes: 2 * 1024 ** 4,
          localUsedPct: 50,
          primaryMount: "/",
          localVolumes: [
            {
              mount: "/",
              device: "/dev/nvme0n1p2",
              fsType: "ext4",
              totalBytes: 2 * 1024 ** 4,
              usedBytes: Math.round(0.3 * 1024 ** 4),
              availBytes: Math.round(1.7 * 1024 ** 4),
              usedPct: 15,
              scope: "local",
              fsId: "fs-111111111111",
              poolLabel: null,
            },
            {
              mount: "/data",
              device: "/dev/nvme1n1p1",
              fsType: "ext4",
              totalBytes: 2 * 1024 ** 4,
              usedBytes: Math.round(1.7 * 1024 ** 4),
              availBytes: Math.round(0.3 * 1024 ** 4),
              usedPct: 85,
              scope: "local",
              fsId: "fs-222222222222",
              poolLabel: null,
            },
          ],
          networkVolumes: [],
          maxNvmeTempC: 52,
          readBytesPerSec: 120 * 1024 ** 2,
          writeBytesPerSec: 45 * 1024 ** 2,
          readIops: 400,
          writeIops: 150,
          diskAlerts: [],
        },
        {
          nodeId: "luce-1",
          nodeName: "luce-1",
          platform: "lucebox",
          vendor: "amd",
          status: "online",
          stale: false,
          storageState: "unsupported",
          localObservedAt: null,
          localSeq: 0,
          networkObservedAt: null,
          networkStatus: "unsupported",
          localTotalBytes: null,
          localUsedBytes: null,
          localAvailBytes: null,
          localUsedPct: null,
          primaryMount: null,
          localVolumes: [],
          networkVolumes: [],
          maxNvmeTempC: null,
          readBytesPerSec: null,
          writeBytesPerSec: null,
          readIops: null,
          writeIops: null,
          diskAlerts: [],
        },
        {
          nodeId: "studio-1",
          nodeName: "studio-1",
          platform: "apple-silicon",
          vendor: "apple",
          status: "offline",
          stale: false,
          storageState: "offline",
          localObservedAt: null,
          localSeq: 0,
          networkObservedAt: null,
          networkStatus: "none",
          localTotalBytes: null,
          localUsedBytes: null,
          localAvailBytes: null,
          localUsedPct: null,
          primaryMount: null,
          localVolumes: [],
          networkVolumes: [],
          maxNvmeTempC: null,
          readBytesPerSec: null,
          writeBytesPerSec: null,
          readIops: null,
          writeIops: null,
          diskAlerts: [],
        },
        {
          nodeId: "mac-1",
          nodeName: "mac-1",
          platform: "apple-silicon",
          vendor: "apple",
          status: "online",
          stale: true,
          storageState: "stale",
          localObservedAt: null,
          localSeq: 0,
          networkObservedAt: null,
          networkStatus: "none",
          localTotalBytes: null,
          localUsedBytes: null,
          localAvailBytes: null,
          localUsedPct: null,
          primaryMount: null,
          localVolumes: [],
          networkVolumes: [],
          maxNvmeTempC: null,
          readBytesPerSec: null,
          writeBytesPerSec: null,
          readIops: null,
          writeIops: null,
          diskAlerts: [],
        },
      ],
      networkShares: [
        {
          id: "fs-aaaaaaaaaaaa",
          label: "nfs:192.0.2.50:/models",
          fsType: "nfs4",
          nodeCount: 1,
          aggregateBytes: {
            totalBytes: 20 * 1024 ** 4,
            usedBytes: 8 * 1024 ** 4,
            availBytes: 12 * 1024 ** 4,
            usedPct: 40,
          },
          aggregateAmbiguousReason: null,
          mounts: [
            {
              nodeId: "spark-1",
              nodeName: "spark-1",
              mount: "/mnt/models",
              device: "192.0.2.50:/models",
              fsType: "nfs4",
              totalBytes: 20 * 1024 ** 4,
              usedBytes: 8 * 1024 ** 4,
              availBytes: 12 * 1024 ** 4,
              usedPct: 40,
            },
          ],
        },
        {
          id: "fs-bbbbbbbbbbbb",
          label: "smb:network-share",
          fsType: "smbfs",
          nodeCount: 1,
          aggregateBytes: null,
          aggregateAmbiguousReason:
            "Share source was redacted or ambiguous; pooled capacity cannot be verified.",
          mounts: [
            {
              nodeId: "spark-1",
              nodeName: "spark-1",
              mount: "/mnt/share",
              device: "network-share",
              fsType: "smbfs",
              totalBytes: 10 * 1024 ** 4,
              usedBytes: 5 * 1024 ** 4,
              availBytes: 5 * 1024 ** 4,
              usedPct: 50,
            },
          ],
        },
      ],
      networkAggregateBytes: null,
    };

    const mixedHtml = renderStoragePage(mixedOverview);
    assert.match(mixedHtml, /Detected Network Shares/);
    assert.match(mixedHtml, /nfs:192\.0\.2\.50:\/models/);
    assert.match(mixedHtml, /pooled capacity cannot be verified/);
    assert.match(mixedHtml, /Unsupported \(HTTP-only\)/);
    assert.match(mixedHtml, /Offline/);
    assert.match(mixedHtml, /Stale/);
    assert.match(mixedHtml, /NVMe 52°C/);
    assert.match(mixedHtml, /1\/4 nodes covered/);
    assert.match(mixedHtml, /1 unsupported/);
    assert.match(mixedHtml, /2 offline\/stale/);

    // 3. NodeCard must NEVER show a network share as primary storage when local mounts are absent
    const nasOnlyNode = makeBaseNode({
      storage: [
        {
          mount: "/mnt/models",
          device: "192.0.2.50:/models",
          fsType: "nfs4",
          totalBytes: 20 * 1024 ** 4,
          usedBytes: 10 * 1024 ** 4,
          availBytes: 10 * 1024 ** 4,
          usedPct: 50,
          scope: "network",
          poolLabel: "nfs:192.0.2.50:/models",
        },
      ],
    });
    const nasOnlyCardHtml = renderNodeCard(nasOnlyNode);
    assert.doesNotMatch(nasOnlyCardHtml, /20\.0 TiB/);

    // Apple Silicon NodeCard selects /System/Volumes/Data over / and ignores NAS
    const macNode = makeBaseNode({
      id: "studio-1",
      name: "studio-1",
      platform: "apple-silicon",
      storage: [
        {
          mount: "/mnt/nas",
          device: "//192.0.2.50/models",
          fsType: "smbfs",
          totalBytes: 40 * 1024 ** 4,
          usedBytes: 20 * 1024 ** 4,
          availBytes: 20 * 1024 ** 4,
          usedPct: 50,
          scope: "network",
          poolLabel: "smb://192.0.2.50/models",
        },
        {
          mount: "/",
          device: "/dev/disk3s1s1",
          fsType: "apfs",
          totalBytes: 2 * 1024 ** 4,
          usedBytes: 20 * 1024 ** 3,
          availBytes: 1 * 1024 ** 4,
          usedPct: 1,
          scope: "local",
          fsId: "fs-mac1",
        },
        {
          mount: "/System/Volumes/Data",
          device: "/dev/disk3s5",
          fsType: "apfs",
          totalBytes: 4 * 1024 ** 4,
          usedBytes: 2 * 1024 ** 4,
          availBytes: 2 * 1024 ** 4,
          usedPct: 50,
          scope: "local",
          fsId: "fs-mac1",
        },
      ],
    });
    const macCardHtml = renderNodeCard(macNode);
    assert.match(macCardHtml, /2\.0 TiB\/4\.0 TiB/);
    assert.doesNotMatch(macCardHtml, /40\.0 TiB/);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("AppShell has /storage nav item with zero background /api/storage polling, and NodeDetailPage scopes NAS pill strictly to network mounts", () => {
  const appShellSrc = fs.readFileSync(
    path.join(REPO_ROOT, "web/src/components/AppShell.tsx"),
    "utf8",
  );
  assert.match(appShellSrc, /to:\s*'\/storage'/);
  assert.doesNotMatch(appShellSrc, /\/api\/storage/);

  const nodeDetailSrc = fs.readFileSync(
    path.join(REPO_ROOT, "web/src/pages/NodeDetailPage.tsx"),
    "utf8",
  );
  assert.match(nodeDetailSrc, /vol\.scope === ['"]network['"]/);
  assert.match(nodeDetailSrc, /All Storage →/);
  assert.match(nodeDetailSrc, /to="\/storage"/);
});

// ---------------------------------------------------------------------------
// Client-side fetch/polling lifecycle tests (abort, 401 guard, vendor switch,
// out-of-order delayed responses, unmount cleanup, StrictMode double-mount)
// ---------------------------------------------------------------------------

interface DeferredResponse {
  url: string;
  init: StorageFetchInit;
  resolve: (res: StorageFetchResponse) => void;
  reject: (err: unknown) => void;
}

function makeDeferredFetcher(): {
  calls: DeferredResponse[];
  fetcher: (url: string, init: StorageFetchInit) => Promise<StorageFetchResponse>;
} {
  const calls: DeferredResponse[] = [];
  const fetcher = (url: string, init: StorageFetchInit) =>
    new Promise<StorageFetchResponse>((resolve, reject) => {
      calls.push({ url, init, resolve, reject });
    });
  return { calls, fetcher };
}

function makeMinimalOverview(
  vendor: StorageOverviewResponse["vendor"],
  generatedAt: number,
  nodeId = "spark-1",
): StorageOverviewResponse {
  return {
    generatedAt,
    vendor,
    totals: {
      localTotalBytes: 2 * 1024 ** 4,
      localUsedBytes: 1 * 1024 ** 4,
      localAvailBytes: 1 * 1024 ** 4,
      localUsedPct: 50,
      totalNodes: 1,
      coveredNodes: 1,
      unsupportedNodes: 0,
      unavailableNodes: 0,
      offlineOrStaleNodes: 0,
      totalReadBytesPerSec: 10 * 1024 ** 2,
      totalWriteBytesPerSec: 5 * 1024 ** 2,
      tightestMount: null,
      detectedNetworkShareCount: 0,
    },
    nodes: [
      {
        nodeId,
        nodeName: nodeId,
        platform: "dgx-spark",
        vendor: vendor === "all" ? "nvidia" : vendor,
        status: "online",
        stale: false,
        storageState: "ok",
        localObservedAt: generatedAt,
        localSeq: 1,
        networkObservedAt: null,
        networkStatus: "none",
        localTotalBytes: 2 * 1024 ** 4,
        localUsedBytes: 1 * 1024 ** 4,
        localAvailBytes: 1 * 1024 ** 4,
        localUsedPct: 50,
        primaryMount: "/",
        localVolumes: [],
        networkVolumes: [],
        maxNvmeTempC: null,
        readBytesPerSec: 10 * 1024 ** 2,
        writeBytesPerSec: 5 * 1024 ** 2,
        readIops: null,
        writeIops: null,
        diskAlerts: [],
      },
    ],
    networkShares: [],
    networkAggregateBytes: null,
  };
}

function makeJsonRes(status: number, body: unknown): StorageFetchResponse {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
  };
}

test("Storage fetch controller: superseded/aborted 401 never triggers onUnauthorized or corrupts active state, while live 401 does", async () => {
  const { calls, fetcher } = makeDeferredFetcher();
  let state: StorageFetchState = createInitialStorageFetchState(null);
  let unauthorizedCount = 0;

  const ctrl = createStorageFetchController({
    fetcher,
    onStateChange: (updater) => {
      state = updater(state);
    },
    onUnauthorized: () => {
      unauthorizedCount += 1;
    },
  });

  // Request #1 starts and stays pending
  const p1 = ctrl.load(buildStorageApiUrl("all"));
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, "/api/storage");
  assert.equal(calls[0].init.signal.aborted, false);
  assert.equal(state.loading, true);

  // Request #2 supersedes Request #1 (aborting #1's AbortSignal)
  const p2 = ctrl.load(buildStorageApiUrl("nvidia"));
  assert.equal(calls.length, 2);
  assert.equal(calls[0].init.signal.aborted, true);
  assert.equal(calls[1].url, "/api/storage?vendor=nvidia");
  assert.equal(calls[1].init.signal.aborted, false);

  // Request #1 resolves LATE with 401 (ignoring AbortSignal) -> MUST be ignored!
  calls[0].resolve(makeJsonRes(401, { error: "Unauthorized" }));
  const r1 = await p1;
  assert.deepEqual(r1, { status: "aborted" });
  assert.equal(unauthorizedCount, 0);
  assert.equal(state.loading, true);

  // Request #2 resolves with valid NVIDIA payload
  const nvData = makeMinimalOverview("nvidia", 1_770_000_001_000, "spark-1");
  calls[1].resolve(makeJsonRes(200, nvData));
  const r2 = await p2;
  assert.equal(r2.status, "ok");
  assert.equal(state.url, "/api/storage?vendor=nvidia");
  assert.equal(state.data?.vendor, "nvidia");
  assert.equal(state.loading, false);
  assert.equal(unauthorizedCount, 0);

  // Live non-aborted Request #3 receives 401 -> MUST call onUnauthorized and clear busy flags
  const p3 = ctrl.load(buildStorageApiUrl("nvidia"), { background: true });
  assert.equal(state.refreshing, true);
  calls[2].resolve(makeJsonRes(401, { error: "Session expired" }));
  const r3 = await p3;
  assert.deepEqual(r3, { status: "unauthorized" });
  assert.equal(unauthorizedCount, 1);
  assert.equal(state.loading, false);
  assert.equal(state.refreshing, false);
});

test("Storage polling session: vendor switch, out-of-order responses, unmount cancellation, and StrictMode double-mount replay", async () => {
  const { calls, fetcher } = makeDeferredFetcher();
  let state: StorageFetchState = createInitialStorageFetchState(null);
  const getState = (): StorageFetchState => state;
  let unauthorizedCount = 0;

  const timers = new Map<number, { cb: () => void; ms: number; cleared: boolean }>();
  let nextTimerId = 1;
  const setIntervalFn = (cb: () => void, ms: number) => {
    const id = nextTimerId++;
    timers.set(id, { cb, ms, cleared: false });
    return id;
  };
  const clearIntervalFn = (handle: unknown) => {
    const entry = timers.get(handle as number);
    if (entry) entry.cleared = true;
  };

  // --- StrictMode Mount #1 -> Immediate Cleanup #1 -> Mount #2 ---
  const session1 = startStoragePollingSession({
    url: buildStorageApiUrl("all"),
    intervalMs: 10_000,
    fetcher,
    setIntervalFn,
    clearIntervalFn,
    onStateChange: (updater) => {
      state = updater(state);
    },
    onUnauthorized: () => {
      unauthorizedCount += 1;
    },
  });
  assert.equal(calls.length, 1);
  assert.equal(timers.get(1)?.cleared, false);

  // StrictMode cleanup disposes session1 before response #1 arrives
  session1.dispose();
  assert.equal(timers.get(1)?.cleared, true);
  assert.equal(calls[0].init.signal.aborted, true);
  assert.equal(session1.isActive(), false);

  // StrictMode Mount #2 starts session2
  const session2 = startStoragePollingSession({
    url: buildStorageApiUrl("all"),
    intervalMs: 10_000,
    fetcher,
    setIntervalFn,
    clearIntervalFn,
    onStateChange: (updater) => {
      state = updater(state);
    },
    onUnauthorized: () => {
      unauthorizedCount += 1;
    },
  });
  assert.equal(calls.length, 2);
  assert.equal(timers.get(2)?.cleared, false);

  // Disposed session1's request resolves late with 401 -> MUST NOT trigger auth or mutate state
  calls[0].resolve(makeJsonRes(401, { error: "Unauthorized" }));
  assert.deepEqual(await session1.initialLoad, { status: "aborted" });
  assert.equal(unauthorizedCount, 0);

  // Session2's request resolves with initial data
  const allData = makeMinimalOverview("all", 1_770_000_010_000, "spark-1");
  calls[1].resolve(makeJsonRes(200, allData));
  assert.equal((await session2.initialLoad).status, "ok");
  assert.equal(getState().url, "/api/storage");
  assert.equal(getState().data?.generatedAt, 1_770_000_010_000);
  assert.equal(getState().loading, false);

  // Periodic polling tick triggers background refresh without flickering loading=true
  timers.get(2)!.cb();
  assert.equal(calls.length, 3);
  assert.equal(getState().loading, false);
  assert.equal(getState().refreshing, true);
  assert.equal(getState().data?.generatedAt, 1_770_000_010_000);

  // Background refresh fails with 503 -> preserves existing data and records error
  calls[2].resolve(makeJsonRes(503, { error: "Backend busy" }));
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(getState().data?.generatedAt, 1_770_000_010_000);
  assert.equal(getState().error, "Backend busy");
  assert.equal(getState().refreshing, false);

  // --- Vendor switch: all -> apple (session2 disposed, session3 started) ---
  timers.get(2)!.cb(); // start another slow all-vendor request (#4)
  assert.equal(calls.length, 4);
  session2.dispose();
  assert.equal(timers.get(2)?.cleared, true);
  assert.equal(calls[3].init.signal.aborted, true);

  const session3 = startStoragePollingSession({
    url: buildStorageApiUrl("apple"),
    intervalMs: 10_000,
    fetcher,
    setIntervalFn,
    clearIntervalFn,
    onStateChange: (updater) => {
      state = updater(state);
    },
    onUnauthorized: () => {
      unauthorizedCount += 1;
    },
  });
  assert.equal(calls.length, 5);
  assert.equal(calls[4].url, "/api/storage?vendor=apple");
  // Switching URLs immediately clears cross-vendor stale data
  assert.equal(getState().data, null);
  assert.equal(getState().loading, true);

  // Resolve apple (#5) FIRST, then resolve superseded all (#4) OUT OF ORDER
  const appleData = makeMinimalOverview("apple", 1_770_000_020_000, "studio-1");
  calls[4].resolve(makeJsonRes(200, appleData));
  assert.equal((await session3.initialLoad).status, "ok");
  assert.equal(getState().url, "/api/storage?vendor=apple");
  assert.equal(getState().data?.vendor, "apple");

  calls[3].resolve(makeJsonRes(200, makeMinimalOverview("all", 1_770_000_025_000, "spark-1")));
  await new Promise((r) => setTimeout(r, 0));
  // Stale out-of-order all response MUST NOT overwrite apple state
  assert.equal(getState().url, "/api/storage?vendor=apple");
  assert.equal(getState().data?.vendor, "apple");
  assert.equal(getState().data?.generatedAt, 1_770_000_020_000);

  // Unmount cleanup cancels in-flight JSON body parse & timer
  let resolveSlowJson!: (v: unknown) => void;
  const pSlowRefresh = session3.refreshNow();
  assert.equal(calls.length, 6);
  calls[5].resolve({
    ok: true,
    status: 200,
    json: () =>
      new Promise((resolve) => {
        resolveSlowJson = resolve;
      }),
  });
  await new Promise((r) => setTimeout(r, 0));

  session3.dispose();
  assert.equal(timers.get(3)?.cleared, true);
  assert.equal(calls[5].init.signal.aborted, true);

  // Resolving json() AFTER unmount must be ignored cleanly
  resolveSlowJson(makeMinimalOverview("apple", 1_770_000_099_000, "studio-1"));
  assert.deepEqual(await pSlowRefresh, { status: "aborted" });
  assert.equal(getState().data?.generatedAt, 1_770_000_020_000);
  assert.equal(unauthorizedCount, 0);
});

// ---------------------------------------------------------------------------
// PR 2 Stage 2: Model Library, Duplicate Candidates, Honest Fit Indicators,
// Privacy checks, Rescan Caches (POST /api/storage/refresh), & AddNodeModal
// ---------------------------------------------------------------------------

test("StoragePage & AddNodeModal SSR + StrictMode: disabled opt-in empty state, populated Model Library, Duplicate Candidates, Honest Fit Indicators, and zero raw path leaks", async () => {
  const esbuildUrl = pathToFileURL(
    path.join(REPO_ROOT, "web/node_modules/esbuild/lib/main.js"),
  ).href;
  const esbuild = (await import(esbuildUrl)) as {
    build: (opts: Record<string, unknown>) => Promise<unknown>;
  };

  const tmpDir = makeTempDir("polydash-model-lib-ui-ssr-");
  const outFile = path.join(tmpDir, "ModelLibUi.ssr.cjs");

  try {
    await esbuild.build({
      stdin: {
        contents: `
          import React from 'react';
          import { renderToStaticMarkup } from 'react-dom/server';
          import { StoragePage } from './src/pages/StoragePage.tsx';
          import { AddNodeModal } from './src/components/AddNodeModal.tsx';
          export function renderStoragePage(props) {
            return renderToStaticMarkup(
              React.createElement(
                React.StrictMode,
                null,
                React.createElement(StoragePage, props),
              ),
            );
          }
          export function renderAddNodeModal(props) {
            return renderToStaticMarkup(
              React.createElement(
                React.StrictMode,
                null,
                React.createElement(AddNodeModal, props),
              ),
            );
          }
        `,
        resolveDir: path.join(REPO_ROOT, "web"),
        loader: "tsx",
      },
      outfile: outFile,
      bundle: true,
      platform: "node",
      format: "cjs",
      jsx: "automatic",
      nodePaths: [path.join(REPO_ROOT, "web/node_modules")],
      alias: {
        "@shared": path.join(REPO_ROOT, "shared"),
        "@": path.join(REPO_ROOT, "web/src"),
      },
    });

    const requireFromHere = createRequire(import.meta.url);
    const { renderStoragePage, renderAddNodeModal } = requireFromHere(outFile) as {
      renderStoragePage: (props: {
        initialOverview: StorageOverviewResponse;
        initialFitGiB?: number | null;
        initialLiveNodes?: NodeSnapshot[] | null;
      }) => string;
      renderAddNodeModal: (props: {
        open: boolean;
        onClose: () => void;
        editingNode?: NodeConfig | null;
      }) => string;
    };

    // 1. Opt-in disabled empty state (zero nodes opted in -> compact empty state, zero clutter)
    const now = 1_770_000_000_000;
    const disabledOverview = makeMinimalOverview("all", now, "spark-1");
    disabledOverview.modelInventory = {
      enabledNodes: 0,
      scannedNodes: 0,
      disabledNodes: 1,
      unsupportedNodes: 0,
      totalLogicalBytes: 0,
      totalAllocatedBytes: null,
      totalIncompleteBytes: 0,
      duplicateCandidates: [],
      nodes: [
        {
          nodeId: "spark-1",
          nodeName: "spark-1",
          platform: "dgx-spark",
          status: "disabled",
          scannedAt: null,
          truncated: false,
          rootsScanned: 0,
          rootsSkippedUnsafe: 0,
          totalLogicalBytes: null,
          totalAllocatedBytes: null,
          incompleteBytes: 0,
          orphanBlobCandidateBytes: null,
          models: null,
        },
      ],
    };

    const emptyHtml = renderStoragePage({ initialOverview: disabledOverview });
    assert.match(emptyHtml, /Model Library/);
    assert.match(emptyHtml, /Opt-in/);
    assert.match(emptyHtml, /Scan local model caches/);
    assert.match(emptyHtml, /Fleet Manage/);
    assert.doesNotMatch(emptyHtml, /Duplicate Candidates/);
    assert.doesNotMatch(emptyHtml, /Rescan Caches/);
    assert.doesNotMatch(emptyHtml, /Orphan Blob Candidates/);
    assert.doesNotMatch(emptyHtml, /\bNAS\b/);

    // 2. Populated Demo cluster + injected truncated node & raw-path leak probe
    const demo = createDemoCluster({ nowFn: () => now });
    const demoSnap = demo.clusterManager.getLastSnapshot();
    const demoInventories = new Map<string, NodeModelInventory>(
      demo.clusterManager.getModelInventories(),
    );

    // Inject a truncated node AND attempt a raw user-home path to verify sanitization
    const spark2Inv = demoInventories.get("spark-2")!;
    const syntheticRawModelPath = [
      "/Users",
      "exampleuser",
      "private-models",
      "Qwen3-32B-Q4_K_M.gguf",
    ].join("/");
    demoInventories.set("spark-2", {
      ...spark2Inv,
      status: "truncated",
      truncated: true,
      orphanBlobCandidateBytes: 999 * 1024 ** 2, // Must be suppressed to null for truncated scans!
      models: [
        ...(spark2Inv.models ?? []),
        {
          id: "mdl-leak-probe",
          modelId: syntheticRawModelPath,
          displayName: syntheticRawModelPath,
          format: "gguf",
          quantization: "Q4_K_M",
          rootKind: "custom",
          rootLabel: "custom-1",
          logicalBytes: Math.round(19.5 * 1024 ** 3),
          allocatedBytes: Math.round(19.5 * 1024 ** 3),
          incompleteBytes: Math.round(1.2 * 1024 ** 3),
          complete: false,
          auxiliary: false,
          contentDigest: null,
          revision: null,
          shardCount: 4,
          states: {
            cached: true,
            catalog: true,
            loaded: true,
            active: true,
          },
        },
      ],
    });

    const populatedOverview = buildStorageOverview(demoSnap, {
      vendor: "all",
      nowMs: now,
      modelInventories: demoInventories,
      nodeConfigs: demo.configStore.getNodes(),
    });

    assert.ok(populatedOverview.modelInventory);
    assert.ok(populatedOverview.modelInventory.duplicateCandidates.length >= 3);

    const populatedHtml = renderStoragePage({
      initialOverview: populatedOverview,
      initialFitGiB: 24,
      initialLiveNodes: demoSnap.nodes,
    });

    // Model Library header, summary stats, Rescan Caches button, Truncated warning
    assert.match(populatedHtml, /Model Library/);
    assert.match(populatedHtml, /Rescan Caches/);
    assert.match(populatedHtml, /Logical Footprint/);
    assert.match(populatedHtml, /Incomplete Downloads/);
    assert.match(populatedHtml, /Orphan Blob Candidates/);
    assert.match(populatedHtml, /Truncated/);
    assert.match(populatedHtml, /4 shards/);

    // 4 independent overlapping state pills rendered simultaneously
    assert.match(populatedHtml, />Cached</);
    assert.match(populatedHtml, />Catalog</);
    assert.match(populatedHtml, />Loaded</);
    assert.match(populatedHtml, />Active</);

    // Logical root labels only — zero raw user home paths or private dirs leaked!
    assert.match(populatedHtml, /root: hf-cache/);
    assert.match(populatedHtml, /root: ollama/);
    assert.match(populatedHtml, /root: custom-1/);
    assert.doesNotMatch(populatedHtml, /exampleuser/i);
    assert.doesNotMatch(populatedHtml, /\/Users\/[a-z]/i);
    assert.doesNotMatch(populatedHtml, /\/home\/[a-z]/i);

    // Duplicate Candidates: all 3 confidence tiers + logical vs allocated + NO false "reclaimable" promise
    assert.match(populatedHtml, /Duplicate Candidates/);
    assert.match(populatedHtml, />Verified</);
    assert.match(populatedHtml, />Probable</);
    assert.match(populatedHtml, />Possible</);
    assert.match(populatedHtml, /Total logical:/);
    assert.match(populatedHtml, /Excess logical:/);
    assert.match(populatedHtml, /reclaimable bytes unverified/i);
    assert.doesNotMatch(
      populatedHtml,
      /reclaimable:\s*\d|will reclaim|guaranteed reclaimable/i,
    );

    // Incomplete artifact row MUST disable automatic "Check fit" prefill
    assert.match(
      populatedHtml,
      /<button[^>]*disabled=""[^>]*title="Unavailable for incomplete artifacts[^"]*"[^>]*>Check fit<\/button>/,
    );

    // P2 #12: Shared backing-object aliases rendered distinctly from redundant physical copies
    const sharedBackingOverview = structuredClone(populatedOverview);
    sharedBackingOverview.modelInventory!.duplicateCandidates.push({
      id: "dup-shared-alias-1",
      canonicalModel: "qwen3:32b",
      format: "ollama",
      quantization: "Q4_K_M",
      confidence: "verified",
      evidence: "Matching content digest; shared physical backing on same node",
      copyCount: 2,
      distinctPhysicalCopies: 1,
      totalLogicalBytes: 40 * 1024 ** 3,
      excessLogicalBytes: 0,
      copies: [
        {
          nodeId: "studio-1",
          nodeName: "Mac Studio 1",
          rootLabel: "ollama",
          logicalBytes: 20 * 1024 ** 3,
          allocatedBytes: 20 * 1024 ** 3,
          sharedBacking: true,
          states: { cached: true, catalog: true, loaded: false, active: false },
        },
        {
          nodeId: "studio-1",
          nodeName: "Mac Studio 1",
          rootLabel: "ollama",
          logicalBytes: 20 * 1024 ** 3,
          allocatedBytes: 20 * 1024 ** 3,
          sharedBacking: true,
          states: { cached: true, catalog: true, loaded: false, active: false },
        },
      ],
    });
    const sharedBackingHtml = renderStoragePage({
      initialOverview: sharedBackingOverview,
    });
    assert.match(sharedBackingHtml, /2 shared-backing aliases \(1 physical copy\)/);
    assert.match(sharedBackingHtml, />Shared backing</);
    assert.match(
      sharedBackingHtml,
      /Shared physical backing \(alias\/hardlink\) — no extra physical copy/,
    );

    // Honest Multi-Factor Fit Indicators: separate disk, memory, cached + unknown overhead disclaimer, ZERO "will run" badge
    assert.match(populatedHtml, /Multi-Factor Fit Check/);
    assert.match(populatedHtml, /Local Disk Headroom/);
    assert.match(populatedHtml, /Estimated Memory Headroom/);
    assert.match(populatedHtml, /Cached Status/);
    assert.match(
      populatedHtml,
      /KV cache, context length, and runtime overhead are unknown and not included/i,
    );
    assert.doesNotMatch(populatedHtml, /will run/i);

    // 3. AddNodeModal SSR: SSH/local node shows opt-in checkbox + privacy disclosure + custom modelDirs textarea when enabled
    const sshEditingNode: NodeConfig = {
      id: "spark-1",
      name: "DGX Spark 1",
      platform: "dgx-spark",
      host: "192.0.2.11",
      connection: "ssh",
      enabled: true,
      order: 0,
      scanModelCaches: true,
      modelDirs: ["/data/models", "/mnt/gguf"],
    };
    const sshModalHtml = renderAddNodeModal({
      open: true,
      onClose: () => {},
      editingNode: sshEditingNode,
    });
    assert.match(sshModalHtml, /Scan local model caches/);
    assert.match(sshModalHtml, /Opt-in privacy disclosure/);
    assert.match(sshModalHtml, /\/api\/agent\/models/);
    assert.match(sshModalHtml, /Custom local model directories/);
    assert.match(sshModalHtml, /\/data\/models/);
    assert.match(sshModalHtml, /\/mnt\/gguf/);

    // HTTP-only node (http-endpoint) hides Scan local model caches
    const httpEditingNode: NodeConfig = {
      id: "phone-1",
      name: "Phone 1",
      platform: "http-endpoint",
      host: "192.0.2.60",
      connection: "http",
      apiPort: 8080,
      enabled: true,
      order: 1,
    };
    const httpModalHtml = renderAddNodeModal({
      open: true,
      onClose: () => {},
      editingNode: httpEditingNode,
    });
    assert.doesNotMatch(httpModalHtml, /Scan local model caches/);

    // LuceBox HTTP mode also hides Scan local model caches
    const luceHttpNode: NodeConfig = {
      id: "luce-1",
      name: "LuceBox 1",
      platform: "lucebox",
      host: "192.0.2.50",
      connection: "http",
      apiPort: 8081,
      webUiPort: 7744,
      enabled: true,
      order: 2,
    };
    const luceHttpHtml = renderAddNodeModal({
      open: true,
      onClose: () => {},
      editingNode: luceHttpNode,
    });
    assert.doesNotMatch(luceHttpHtml, /Scan local model caches/);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("Rescan Caches controller (POST /api/storage/refresh): handles 200/202, 401, 403, 429, and StrictMode abort/dispose safely without wiping data", async () => {
  const { calls, fetcher } = makeDeferredFetcher();
  let state: ModelCacheRefreshState = createInitialModelCacheRefreshState();
  let triggeredCount = 0;

  const ctrl = createModelCacheRefreshController({
    fetcher,
    onStateChange: (updater) => {
      state = updater(state);
    },
    onTriggered: () => {
      triggeredCount += 1;
    },
  });

  // 1. 202 / 200 success with real server string[] contract triggers callback and shows accurate node counts
  const pOk = ctrl.trigger();
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, "/api/storage/refresh");
  assert.equal(calls[0].init.method, "POST");
  assert.equal(state.refreshing, true);

  calls[0].resolve(
    makeJsonRes(202, {
      ok: true,
      triggeredNodes: ["spark-1", "spark-2", "studio-1"],
      skippedNodes: ["mac-1"],
    }),
  );
  const rOk = await pOk;
  assert.equal(rOk.status, "ok");
  if (rOk.status === "ok") {
    assert.equal(rOk.triggeredNodes, 3);
    assert.equal(rOk.skippedNodes, 1);
  }
  assert.equal(triggeredCount, 1);
  assert.equal(state.refreshing, false);
  assert.equal(state.notice?.tone, "success");
  assert.match(state.notice?.message ?? "", /3 nodes/);
  assert.match(state.notice?.message ?? "", /1 skipped/);

  // 2. 401 Unauthorized -> graceful non-blocking warning notice (does NOT crash or trigger reload)
  const p401 = ctrl.trigger();
  assert.equal(calls.length, 2);
  calls[1].resolve(makeJsonRes(401, { error: "Admin token required" }));
  const r401 = await p401;
  assert.equal(r401.status, "unauthorized");
  assert.equal(triggeredCount, 1);
  assert.equal(state.refreshing, false);
  assert.equal(state.notice?.tone, "warning");
  assert.match(state.notice?.message ?? "", /Admin token required/);

  // 3. 429 Rate-limited with Retry-After header -> calm cooldown notice
  const p429 = ctrl.trigger();
  assert.equal(calls.length, 3);
  calls[2].resolve({
    ok: false,
    status: 429,
    headers: {
      get: (name: string) => (name.toLowerCase() === "retry-after" ? "7" : null),
    },
    json: async () => ({
      error: "Model cache refresh rate-limited; retry in 7s",
      retryAfterMs: 7000,
    }),
  });
  const r429 = await p429;
  assert.equal(r429.status, "rate-limited");
  if (r429.status === "rate-limited") {
    assert.equal(r429.retryAfterSec, 7);
  }
  assert.equal(state.refreshing, false);
  assert.equal(state.notice?.tone, "warning");
  assert.equal(state.notice?.retryAfterSec, 7);

  // 4. Unmount / StrictMode dispose aborts in-flight POST and ignores late 200
  const pAborted = ctrl.trigger();
  assert.equal(calls.length, 4);
  ctrl.dispose();
  assert.equal(calls[3].init.signal.aborted, true);
  assert.equal(ctrl.isActive(), false);
  calls[3].resolve(
    makeJsonRes(202, {
      ok: true,
      triggeredNodes: ["spark-1", "spark-2"],
      skippedNodes: [],
    }),
  );
  assert.deepEqual(await pAborted, { status: "aborted" });
  assert.equal(triggeredCount, 1);
});

test("modelLibraryView pure helpers: client modelDirs validation, orphan suppression on truncated nodes, filtering, and Honest Fit evaluation", () => {
  // 1. modelDirs validation matches server rules
  assert.deepEqual(
    parseAndValidateModelDirsText("  /data/models/ \n\n /mnt/gguf \n /data/models "),
    { ok: true, dirs: ["/data/models", "/mnt/gguf"], error: null },
  );
  assert.equal(parseAndValidateModelDirsText("relative/path").ok, false);
  assert.equal(parseAndValidateModelDirsText("/").ok, false);
  assert.equal(parseAndValidateModelDirsText("/data/../etc").ok, false);
  assert.equal(parseAndValidateModelDirsText("/data/./models").ok, false);
  assert.equal(parseAndValidateModelDirsText("/data/.").ok, false);
  assert.equal(parseAndValidateModelDirsText("/data/$(whoami)").ok, false);
  assert.equal(parseAndValidateModelDirsText("/data/models/*").ok, false);
  assert.equal(
    parseAndValidateModelDirsText(
      Array.from({ length: 17 }, (_, i) => `/data/dir-${i}`).join("\n"),
    ).ok,
    false,
  );

  // 2. Orphan blob candidates strictly exclude truncated/partial nodes
  const truncatedOnly = computeTotalOrphanBlobCandidateBytes({
    enabledNodes: 1,
    scannedNodes: 1,
    disabledNodes: 0,
    unsupportedNodes: 0,
    totalLogicalBytes: 1024,
    totalAllocatedBytes: 1024,
    totalIncompleteBytes: 0,
    duplicateCandidates: [],
    nodes: [
      {
        nodeId: "spark-1",
        nodeName: "spark-1",
        platform: "dgx-spark",
        status: "truncated",
        scannedAt: 1_770_000_000_000,
        truncated: true,
        rootsScanned: 1,
        rootsSkippedUnsafe: 0,
        totalLogicalBytes: 1024,
        totalAllocatedBytes: 1024,
        incompleteBytes: 0,
        orphanBlobCandidateBytes: 5000,
        models: [],
      },
    ],
  });
  assert.equal(truncatedOnly, null);

  // 3. Honest Fit evaluation separates disk (+10% headroom), RAM/VRAM, and cached status
  const demo = createDemoCluster({ nowFn: () => 1_770_000_000_000 });
  const snap = demo.clusterManager.getLastSnapshot();
  const overview = buildStorageOverview(snap, {
    vendor: "all",
    nowMs: snap.generatedAt,
    modelInventories: demo.clusterManager.getModelInventories(),
    nodeConfigs: demo.configStore.getNodes(),
  });
  const rows = flattenModelInventoryRows(overview.modelInventory);
  assert.ok(rows.length > 0);

  const activeOnly = filterModelInventoryRows(rows, {
    search: "",
    format: "all",
    state: "active",
    nodeId: "all",
  });
  assert.ok(activeOnly.every((r) => r.entry.states.active === true));

  const fit = evaluateModelFitPerNode(
    {
      weightGiB: 75,
      modelId: "deepseek-ai/DeepSeek-V4.1-Flash",
      displayName: "deepseek-ai/DeepSeek-V4.1-Flash",
    },
    overview.nodes,
    overview.modelInventory,
    snap.nodes,
  );
  assert.equal(fit.length, overview.nodes.length);
  assert.ok(fit.some((f) => f.cached.status === "cached"));
  assert.ok(fit.some((f) => f.cached.status === "not-cached"));
  assert.ok(fit.every((f) => !/will run/i.test(`${f.disk.label} ${f.memory.label} ${f.cached.label}`)));

  // 4. Pending (scannedAt === null) and partial scans NEVER falsely claim "Not cached"
  const pendingAndPartialFit = evaluateModelFitPerNode(
    {
      weightGiB: 20,
      modelId: "meta-llama/Llama-3.3-70B",
      displayName: "meta-llama/Llama-3.3-70B",
    },
    overview.nodes.slice(0, 2),
    {
      enabledNodes: 2,
      scannedNodes: 1,
      disabledNodes: 0,
      unsupportedNodes: 0,
      totalLogicalBytes: 0,
      totalAllocatedBytes: null,
      totalIncompleteBytes: 0,
      duplicateCandidates: [],
      nodes: [
        {
          nodeId: overview.nodes[0]!.nodeId,
          nodeName: overview.nodes[0]!.nodeName,
          platform: overview.nodes[0]!.platform,
          status: "partial",
          scannedAt: null,
          truncated: false,
          rootsScanned: 0,
          rootsSkippedUnsafe: 0,
          totalLogicalBytes: null,
          totalAllocatedBytes: null,
          incompleteBytes: 0,
          orphanBlobCandidateBytes: null,
          models: null,
        },
        {
          nodeId: overview.nodes[1]!.nodeId,
          nodeName: overview.nodes[1]!.nodeName,
          platform: overview.nodes[1]!.platform,
          status: "partial",
          scannedAt: snap.generatedAt,
          truncated: false,
          rootsScanned: 1,
          rootsSkippedUnsafe: 1,
          totalLogicalBytes: 0,
          totalAllocatedBytes: null,
          incompleteBytes: 0,
          orphanBlobCandidateBytes: null,
          models: [],
        },
      ],
    },
    snap.nodes,
  );
  assert.equal(pendingAndPartialFit[0]!.cached.status, "unknown");
  assert.equal(pendingAndPartialFit[0]!.cached.label, "Scan pending");
  assert.equal(pendingAndPartialFit[1]!.cached.status, "unknown");
  assert.equal(pendingAndPartialFit[1]!.cached.label, "Not seen (partial)");
  assert.match(pendingAndPartialFit[1]!.cached.detail ?? "", /inaccessible/i);

  // 5. P1 #10 regression: two 6 GiB local filesystems (12 GiB summed) + 10 GiB target
  //    MUST report disk insufficient, incomplete 1-of-2 shard MUST report Incomplete (not cached),
  //    and complete match on truncated inventory MUST report Unknown (truncated) (not Already cached).
  const GiB = 1024 ** 3;
  const twoSmallDrivesNode: StorageOverviewResponse["nodes"][number] = {
    nodeId: "dual-ssd-1",
    nodeName: "dual-ssd-1",
    platform: "linux-gpu",
    vendor: "nvidia",
    status: "online",
    stale: false,
    storageState: "ok",
    localObservedAt: snap.generatedAt,
    localSeq: 5,
    networkObservedAt: null,
    networkStatus: "none",
    localTotalBytes: 20 * GiB,
    localUsedBytes: 8 * GiB,
    localAvailBytes: 12 * GiB, // Summed across 2 drives — must NOT satisfy 10 GiB single-model fit!
    localUsedPct: 40,
    primaryMount: "/",
    localVolumes: [
      {
        mount: "/",
        device: "/dev/nvme0n1p1",
        fsType: "ext4",
        totalBytes: 10 * GiB,
        usedBytes: 4 * GiB,
        availBytes: 6 * GiB,
        usedPct: 40,
        scope: "local",
        fsId: "fs-drive-a",
        poolLabel: null,
      },
      {
        mount: "/data2",
        device: "/dev/nvme1n1p1",
        fsType: "ext4",
        totalBytes: 10 * GiB,
        usedBytes: 4 * GiB,
        availBytes: 6 * GiB,
        usedPct: 40,
        scope: "local",
        fsId: "fs-drive-b",
        poolLabel: null,
      },
    ],
    networkVolumes: [],
    maxNvmeTempC: null,
    readBytesPerSec: null,
    writeBytesPerSec: null,
    readIops: null,
    writeIops: null,
    diskAlerts: [],
  };
  const truncatedMatchNode: StorageOverviewResponse["nodes"][number] = {
    ...twoSmallDrivesNode,
    nodeId: "trunc-node-1",
    nodeName: "trunc-node-1",
    localTotalBytes: 100 * GiB,
    localUsedBytes: 20 * GiB,
    localAvailBytes: 80 * GiB,
    localVolumes: [
      {
        mount: "/",
        device: "/dev/nvme0n1p1",
        fsType: "ext4",
        totalBytes: 100 * GiB,
        usedBytes: 20 * GiB,
        availBytes: 80 * GiB,
        usedPct: 20,
        scope: "local",
        fsId: "fs-drive-c",
        poolLabel: null,
      },
    ],
  };

  const p10Fit = evaluateModelFitPerNode(
    {
      weightGiB: 10,
      modelId: "org/TestModel-10G",
      displayName: "org/TestModel-10G",
      quantization: "Q4_K_M",
    },
    [twoSmallDrivesNode, truncatedMatchNode],
    {
      enabledNodes: 2,
      scannedNodes: 2,
      disabledNodes: 0,
      unsupportedNodes: 0,
      totalLogicalBytes: 15 * GiB,
      totalAllocatedBytes: 15 * GiB,
      totalIncompleteBytes: 5 * GiB,
      duplicateCandidates: [],
      nodes: [
        {
          nodeId: "dual-ssd-1",
          nodeName: "dual-ssd-1",
          platform: "linux-gpu",
          status: "ok",
          scannedAt: snap.generatedAt,
          truncated: false,
          rootsScanned: 1,
          rootsSkippedUnsafe: 0,
          totalLogicalBytes: 5 * GiB,
          totalAllocatedBytes: 5 * GiB,
          incompleteBytes: 5 * GiB,
          orphanBlobCandidateBytes: null,
          models: [
            {
              id: "mdl-incomplete-shard",
              modelId: "org/TestModel-10G",
              displayName: "org/TestModel-10G",
              format: "gguf",
              quantization: "Q4_K_M",
              rootKind: "hf-cache",
              rootLabel: "hf-cache",
              logicalBytes: 5 * GiB,
              allocatedBytes: 5 * GiB,
              incompleteBytes: 5 * GiB,
              complete: false,
              auxiliary: false,
              contentDigest: null,
              revision: null,
              shardCount: 2,
              states: { cached: true, catalog: false, loaded: false, active: false },
            },
          ],
        },
        {
          nodeId: "trunc-node-1",
          nodeName: "trunc-node-1",
          platform: "linux-gpu",
          status: "truncated",
          scannedAt: snap.generatedAt,
          truncated: true,
          rootsScanned: 1,
          rootsSkippedUnsafe: 0,
          totalLogicalBytes: 10 * GiB,
          totalAllocatedBytes: 10 * GiB,
          incompleteBytes: 0,
          orphanBlobCandidateBytes: null,
          models: [
            {
              id: "mdl-trunc-complete",
              modelId: "org/TestModel-10G",
              displayName: "org/TestModel-10G",
              format: "gguf",
              quantization: "Q4_K_M",
              rootKind: "hf-cache",
              rootLabel: "hf-cache",
              logicalBytes: 10 * GiB,
              allocatedBytes: 10 * GiB,
              incompleteBytes: 0,
              complete: true,
              auxiliary: false,
              contentDigest: null,
              revision: null,
              shardCount: null,
              states: { cached: true, catalog: false, loaded: false, active: false },
            },
          ],
        },
      ],
    },
    [],
  );

  // Two 6 GiB drives MUST report insufficient (6.0 GiB free), NOT ok (12 GiB free)
  assert.equal(p10Fit[0]!.disk.status, "insufficient");
  assert.match(p10Fit[0]!.disk.label, /6\.0 GiB free/);
  assert.doesNotMatch(p10Fit[0]!.disk.label, /12/);
  // Incomplete 1-of-2 shard MUST report Incomplete (unknown), NOT Already cached
  assert.equal(p10Fit[0]!.cached.status, "unknown");
  assert.equal(p10Fit[0]!.cached.label, "Incomplete");

  // Truncated scan with matching entry MUST NOT claim Already cached
  assert.equal(p10Fit[1]!.disk.status, "ok");
  assert.equal(p10Fit[1]!.cached.status, "unknown");
  assert.equal(p10Fit[1]!.cached.label, "Unknown (truncated)");
});
