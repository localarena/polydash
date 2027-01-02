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
  NodeSnapshot,
  StorageOverviewResponse,
} from "../shared/types.ts";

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
