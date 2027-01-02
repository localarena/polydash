import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import type {
  NodeConfig,
  NodeSnapshot,
  PowerMeterConfig,
  PowerMeterSnapshot,
} from "../shared/types.ts";
import {
  buildMerossRequest,
  computeMeterOverhead,
  pollPowerMeter,
} from "../server/collectors/powerMeterCollector.ts";
import {
  ConfigNotFoundError,
  ConfigStore,
  ConfigValidationError,
  redactPowerMeterConfig,
  validatePowerMeterConfig,
} from "../server/config.ts";
import { createDemoCluster } from "../server/demoFixture.ts";
import { ClusterManager } from "../server/store/clusterManager.ts";

function makeTempDir(prefix = "polydash-power-meters-"): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function md5Hex(s: string): string {
  return crypto.createHash("md5").update(s, "utf8").digest("hex");
}

function makeFakeNodeSnapshot(
  id: string,
  platform: NodeConfig["platform"],
  opts: { powerW?: number | null; systemPowerW?: number | null; now?: number } = {},
): NodeSnapshot {
  const now = opts.now ?? Date.now();
  return {
    id,
    name: id,
    platform,
    host: `192.0.2.10`,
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
    pollLatencyMs: 20,
    error: null,
    uptimeSec: 3600,
    staticInfo: {
      hostname: id,
      os: platform === "apple-silicon" ? "macOS 15" : "Ubuntu 24.04",
      kernel: "6.11",
      arch: "arm64",
      chipLabel: platform === "apple-silicon" ? "Apple M3 Ultra" : "NVIDIA GB10",
      cpuModel: "CPU",
      cpuCores: 20,
      gpuModel: "GPU",
      driverVersion: null,
      cudaVersion: null,
      lanIp: "192.0.2.10",
      tailscaleIp: null,
      ringIp: null,
      totalMemoryBytes: 128 * 1024 ** 3,
    },
    gpu: {
      name: "GPU",
      utilPct: 50,
      memUtilPct: 40,
      tempC: 55,
      powerW: opts.powerW ?? null,
      powerAvgW: opts.powerW ?? null,
      powerLimitW: 140,
      smClockMhz: 2000,
      maxSmClockMhz: 2400,
      graphicsClockMhz: 2000,
      pstate: "P0",
      throttleReasons: [],
      throttling: false,
      pcie: null,
      vramTotalBytes: 128 * 1024 ** 3,
      vramUsedBytes: 40 * 1024 ** 3,
      vramFreeBytes: 88 * 1024 ** 3,
      systemPowerW: opts.systemPowerW ?? null,
      processes: [],
    },
    memory: {
      unified: true,
      totalBytes: 128 * 1024 ** 3,
      availableBytes: 88 * 1024 ** 3,
      freeBytes: 80 * 1024 ** 3,
      usedBytes: 40 * 1024 ** 3,
      gpuUsedBytes: 30 * 1024 ** 3,
      cpuUsedBytes: 10 * 1024 ** 3,
      cachedBytes: 5 * 1024 ** 3,
      buffersBytes: null,
      wiredBytes: null,
      compressedBytes: null,
      swapUsedBytes: 0,
      swapTotalBytes: 0,
      pressureLevel: "normal",
    },
    cpu: {
      utilPct: 20,
      cores: 20,
      model: "CPU",
      loadAvg: [1, 1, 1],
      tempC: 50,
      powerW: null,
      packagePowerW: opts.systemPowerW ?? null,
    },
    thermals: {
      fans: [],
      sensors: [],
      maxSocTempC: 55,
      maxNicTempC: null,
      maxNvmeTempC: null,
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
  };
}

test("ConfigStore validates powerMeters, rejects wildcard hosts & overlapping enabled nodeIds, enforces 0600 permissions, redacts secrets, and enforces origin-scoped secrets", () => {
  const tmpRoot = makeTempDir();
  const nestedDir = path.join(tmpRoot, "nested-cfg");
  const filePath = path.join(nestedDir, "nodes.json");
  const FAKE_SECRET = "test-meross-local-key-abcdef123456";
  const ROTATED_SECRET = "test-rotated-key-9876543210fedcba";

  try {
    const store = new ConfigStore({ filePath });

    // Valid Meross meter
    const added = store.addPowerMeter({
      id: "plug-dgx",
      name: "DGX Rack Plug",
      type: "meross-lan",
      host: "192.0.2.46",
      nodeIds: ["spark-1", "spark-2"],
      enabled: true,
      secret: FAKE_SECRET,
      notes: "RFC 5737 test meter",
    });
    assert.equal(added.id, "plug-dgx");
    assert.equal(added.secret, FAKE_SECRET);

    // Permissions: 0700 on newly created dir, 0600 on nodes.json
    const dirMode = fs.statSync(nestedDir).mode & 0o777;
    const fileMode = fs.statSync(filePath).mode & 0o777;
    assert.equal(dirMode, 0o700);
    assert.equal(fileMode, 0o600);

    // Redaction strips secret and sets hasSecret=true
    const redactedSingle = redactPowerMeterConfig(added);
    assert.equal("secret" in redactedSingle, false);
    assert.equal(redactedSingle.hasSecret, true);

    const redactedCfg = store.getRedacted();
    assert.equal(redactedCfg.powerMeters?.length, 1);
    assert.equal(redactedCfg.powerMeters?.[0].hasSecret, true);
    assert.equal(JSON.stringify(redactedCfg).includes(FAKE_SECRET), false);

    // Reject wildcard hosts & malformed hosts
    for (const badHost of [
      "0.0.0.0",
      "::",
      "::ffff:0.0.0.0",
      "http://192.0.2.46",
      "192.0.2.46/config",
      "192.0.2.46 extra",
    ]) {
      assert.throws(
        () =>
          validatePowerMeterConfig({
            id: "bad-host",
            name: "Bad Host",
            type: "meross-lan",
            host: badHost,
            nodeIds: ["spark-3"],
            enabled: true,
          }),
        ConfigValidationError,
        `expected wildcard/malformed host '${badHost}' to be rejected`,
      );
    }

    // Reject home-assistant without entityId or with path-traversal entityId (".", "..", "..")
    assert.throws(
      () =>
        validatePowerMeterConfig({
          id: "ha-missing-entity",
          name: "HA Plug",
          type: "home-assistant",
          host: "192.0.2.50",
          nodeIds: ["spark-3"],
          enabled: true,
        }),
      ConfigValidationError,
    );
    for (const badEntity of [".", "..", "sensor..power", "../config"]) {
      assert.throws(
        () =>
          validatePowerMeterConfig({
            id: "ha-bad-entity",
            name: "HA Plug",
            type: "home-assistant",
            host: "192.0.2.50",
            entityId: badEntity,
            nodeIds: ["spark-3"],
            enabled: true,
          }),
        ConfigValidationError,
        `expected entityId '${badEntity}' to be rejected`,
      );
    }

    // Reject prototype-pollution jsonPath
    for (const badPath of ["__proto__.watts", "a.constructor.b", "prototype.x", "a..b"]) {
      assert.throws(
        () =>
          validatePowerMeterConfig({
            id: "bad-jsonpath",
            name: "Bad JSON",
            type: "http-json",
            host: "192.0.2.51",
            jsonPath: badPath,
            nodeIds: ["spark-3"],
            enabled: true,
          }),
        ConfigValidationError,
      );
    }

    // Reject overlapping enabled nodeIds across two different meters
    assert.throws(
      () =>
        store.addPowerMeter({
          id: "plug-overlap",
          name: "Overlapping Plug",
          type: "shelly-gen2",
          host: "192.0.2.47",
          nodeIds: ["spark-2", "spark-3"],
          enabled: true,
        }),
      ConfigValidationError,
    );

    // Overlapping is allowed if the second meter is disabled
    const disabledBackup = store.addPowerMeter({
      id: "plug-backup",
      name: "Backup Plug",
      type: "shelly-gen2",
      host: "192.0.2.47",
      nodeIds: ["spark-2"],
      enabled: false,
    });
    assert.equal(disabledBackup.enabled, false);

    // Enabling the overlapping backup meter while plug-dgx is still enabled must fail
    assert.throws(
      () => store.updatePowerMeter("plug-backup", { enabled: true }),
      ConfigValidationError,
    );

    // Same-origin metadata edit preserves secret
    const renamed = store.updatePowerMeter("plug-dgx", {
      name: "DGX Rack Wall Plug",
      nodeIds: ["spark-1", "spark-2", "spark-4"],
    });
    assert.equal(renamed.name, "DGX Rack Wall Plug");
    assert.equal(renamed.secret, FAKE_SECRET);

    // Origin change (host, port, scheme, or type) while secret is stored MUST fail without re-entry or explicit clear
    assert.throws(
      () => store.updatePowerMeter("plug-dgx", { host: "192.0.2.99" }),
      ConfigValidationError,
    );
    assert.throws(
      () => store.updatePowerMeter("plug-dgx", { port: 8080 }),
      ConfigValidationError,
    );
    assert.throws(
      () => store.updatePowerMeter("plug-dgx", { scheme: "https" }),
      ConfigValidationError,
    );
    assert.throws(
      () => store.updatePowerMeter("plug-dgx", { type: "shelly-gen2" }),
      ConfigValidationError,
    );

    // Origin change WITH newly supplied secret succeeds
    const rotated = store.updatePowerMeter("plug-dgx", {
      host: "192.0.2.99",
      secret: ROTATED_SECRET,
    });
    assert.equal(rotated.host, "192.0.2.99");
    assert.equal(rotated.secret, ROTATED_SECRET);

    // Origin change WITH explicit secret clear ("") succeeds
    const cleared = store.updatePowerMeter("plug-dgx", {
      host: "192.0.2.100",
      secret: "",
    });
    assert.equal(cleared.host, "192.0.2.100");
    assert.equal(cleared.secret, undefined);
    assert.equal(
      store.getRedacted().powerMeters?.find((m) => m.id === "plug-dgx")?.hasSecret,
      false,
    );

    // Node CRUD preserves powerMeters
    store.addNode({
      id: "spark-1",
      name: "Spark 1",
      platform: "dgx-spark",
      host: "192.0.2.11",
      connection: "ssh",
      enabled: true,
    });
    assert.equal(store.getPowerMeters().length, 2);

    // Reload from disk preserves powerMeters and rejects missing meter on update
    const reloaded = new ConfigStore({ filePath });
    assert.equal(reloaded.getPowerMeters().length, 2);
    assert.equal(reloaded.getLoadIssues().length, 0);
    assert.throws(
      () => reloaded.updatePowerMeter("nonexistent", { name: "X" }),
      ConfigNotFoundError,
    );

    // Delete meter
    assert.equal(reloaded.deletePowerMeter("plug-backup"), true);
    assert.equal(reloaded.deletePowerMeter("plug-backup"), false);
    assert.equal(reloaded.getPowerMeters().length, 1);
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test("Meross LAN collector builds valid MD5 signature, parses Electricity & ElectricityX, handles 5001 sign error, and retries once on transient socket reset", async () => {
  const secret = "meross-fake-key-0123456789abcdef";
  const meter: PowerMeterConfig = {
    id: "meross-1",
    name: "Meross Plug",
    type: "meross-lan",
    host: "192.0.2.46",
    nodeIds: ["spark-1"],
    enabled: true,
    secret,
  };

  // 1. Deterministic signature verification
  const reqObj = buildMerossRequest(meter, "Appliance.Control.Electricity", {
    nowSec: 1700000000,
    messageId: "0123456789abcdef0123456789abcdef",
  });
  assert.equal(reqObj.header.from, "http://192.0.2.46/config");
  assert.equal(
    reqObj.header.sign,
    md5Hex(`0123456789abcdef0123456789abcdef${secret}1700000000`),
  );
  assert.equal(reqObj.header.triggerSrc, "polydash");

  // 2. Standard Appliance.Control.Electricity + mV voltage (> 10000) normalization
  let capturedInit: RequestInit | undefined;
  let capturedUrl = "";
  const snap1 = await pollPowerMeter(meter, {
    fetchImpl: async (input, init) => {
      capturedUrl = String(input);
      capturedInit = init;
      const body = JSON.parse(String(init?.body)) as {
        header: { messageId: string; timestamp: number; sign: string; namespace: string };
      };
      assert.equal(body.header.namespace, "Appliance.Control.Electricity");
      assert.equal(
        body.header.sign,
        md5Hex(`${body.header.messageId}${secret}${body.header.timestamp}`),
      );
      return new Response(
        JSON.stringify({
          payload: {
            electricity: {
              channel: 0,
              current: 1520, // 1.52 A
              voltage: 231400, // 231.4 V (mV format)
              power: 351700, // 351.7 W
            },
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    },
    retryDelayMs: 0,
  });
  assert.equal(capturedUrl, "http://192.0.2.46/config");
  assert.equal(capturedInit?.redirect, "error");
  assert.equal(snap1.status, "online");
  assert.equal(snap1.watts, 351.7);
  assert.equal(snap1.voltageV, 231.4);
  assert.equal(snap1.currentA, 1.52);
  assert.equal(snap1.error, null);

  // 3. Fallback to Appliance.Control.ElectricityX array with channel matching
  const seenNamespaces: string[] = [];
  const snapX = await pollPowerMeter(
    { ...meter, channel: 2 },
    {
      fetchImpl: async (_input, init) => {
        const body = JSON.parse(String(init?.body)) as {
          header: { namespace: string };
          payload: { channel?: number };
        };
        seenNamespaces.push(body.header.namespace);
        assert.equal(body.payload.channel, 2);
        if (body.header.namespace === "Appliance.Control.Electricity") {
          return new Response(JSON.stringify({ payload: {} }), { status: 200 });
        }
        return new Response(
          JSON.stringify({
            payload: {
              electricity: [
                { channel: 1, power: 10000, voltage: 2300, current: 50 },
                { channel: 2, power: 124500, voltage: 2305, current: 540 },
              ],
            },
          }),
          { status: 200 },
        );
      },
      retryDelayMs: 0,
    },
  );
  assert.deepEqual(seenNamespaces, [
    "Appliance.Control.Electricity",
    "Appliance.Control.ElectricityX",
  ]);
  assert.equal(snapX.status, "online");
  assert.equal(snapX.watts, 124.5);
  assert.equal(snapX.voltageV, 230.5);
  assert.equal(snapX.currentA, 0.54);

  // 4. Sign error 5001 -> degraded, does NOT leak secret
  const snap5001 = await pollPowerMeter(meter, {
    fetchImpl: async () =>
      new Response(
        JSON.stringify({ payload: { error: { code: 5001, detail: "sign error" } } }),
        { status: 200 },
      ),
    retryDelayMs: 0,
  });
  assert.equal(snap5001.status, "degraded");
  assert.equal(snap5001.watts, null);
  assert.match(snap5001.error ?? "", /5001/);
  assert.equal(JSON.stringify(snap5001).includes(secret), false);

  // 5. Transient ECONNRESET retries once and succeeds
  let attempts = 0;
  const snapRetry = await pollPowerMeter(meter, {
    fetchImpl: async () => {
      attempts += 1;
      if (attempts === 1) {
        const err = new TypeError("fetch failed") as TypeError & {
          cause?: { code: string };
        };
        err.cause = { code: "ECONNRESET" };
        throw err;
      }
      return new Response(
        JSON.stringify({
          payload: { electricity: { power: 98200, voltage: 2301, current: 427 } },
        }),
        { status: 200 },
      );
    },
    retryDelayMs: 0,
  });
  assert.equal(attempts, 2);
  assert.equal(snapRetry.status, "online");
  assert.equal(snapRetry.watts, 98.2);
  assert.equal(snapRetry.voltageV, 230.1);
  assert.equal(snapRetry.currentA, 0.427);

  // 6. Error redacts secret if ever present in thrown message
  const snapSecretErr = await pollPowerMeter(meter, {
    fetchImpl: async () => {
      throw new Error(`boom with ${secret}`);
    },
    retryDelayMs: 0,
  });
  assert.equal(snapSecretErr.status, "offline");
  assert.equal(JSON.stringify(snapSecretErr).includes(secret), false);

  // 7. Generic fetch TypeError surfaces symbolic err.cause.code without leaking host/secret
  const snapCauseErr = await pollPowerMeter(meter, {
    fetchImpl: async () => {
      const cause = Object.assign(
        new Error(`connect EHOSTUNREACH 192.0.2.46:80 ${secret}`),
        { code: "EHOSTUNREACH" },
      );
      throw new TypeError("fetch failed", { cause });
    },
    retryDelayMs: 0,
  });
  assert.equal(snapCauseErr.status, "offline");
  assert.equal(snapCauseErr.error, "fetch failed (EHOSTUNREACH)");
  assert.equal(JSON.stringify(snapCauseErr).includes(secret), false);

  // 8. Nested AggregateError cause extracts first symbolic error code safely
  const snapAggErr = await pollPowerMeter(meter, {
    fetchImpl: async () => {
      const inner = Object.assign(new Error("connect ECONNREFUSED"), {
        code: "ECONNREFUSED",
      });
      const agg = new AggregateError([inner], "all attempts failed");
      throw new TypeError("fetch failed", { cause: agg });
    },
    retryDelayMs: 0,
  });
  assert.equal(snapAggErr.status, "offline");
  assert.equal(snapAggErr.error, "fetch failed (ECONNREFUSED)");

  // 9. Cyclic or deeply nested cause chains terminate cleanly under traversal budget
  const snapDeepCycleErr = await pollPowerMeter(meter, {
    fetchImpl: async () => {
      const deepLeaf = Object.assign(new Error("too deep"), {
        code: "ETIMEDOUT",
      });
      let chain: Error = deepLeaf;
      for (let i = 0; i < 20; i += 1) {
        chain = new Error(`layer-${i}`, { cause: chain });
      }
      const cyclic: { cause?: unknown } = {};
      cyclic.cause = cyclic;
      const agg = new AggregateError([cyclic, chain], "bounded walk");
      throw new TypeError("fetch failed", { cause: agg });
    },
    retryDelayMs: 0,
  });
  assert.equal(snapDeepCycleErr.status, "offline");
  assert.equal(snapDeepCycleErr.error, "fetch failed");
});

test("Shelly Gen2, Tasmota, Home Assistant, and HTTP-JSON collectors parse readings and enforce security checks", async () => {
  // 1. Shelly Gen2 Switch.GetStatus + Bearer auth + aenergy.total Wh -> kWh
  let shellyUrl = "";
  let shellyAuth: string | null = null;
  const shellySnap = await pollPowerMeter(
    {
      id: "shelly-1",
      name: "Shelly Plug",
      type: "shelly-gen2",
      host: "192.0.2.60",
      channel: 1,
      nodeIds: ["spark-1"],
      enabled: true,
      secret: "shelly-token",
    },
    {
      fetchImpl: async (input, init) => {
        shellyUrl = String(input);
        shellyAuth = new Headers(init?.headers).get("authorization");
        return new Response(
          JSON.stringify({
            apower: 214.6,
            voltage: 232.1,
            current: 0.924,
            aenergy: { total: 14560 },
          }),
          { status: 200 },
        );
      },
    },
  );
  assert.equal(shellyUrl, "http://192.0.2.60/rpc/Switch.GetStatus?id=1");
  assert.equal(shellyAuth, "Bearer shelly-token");
  assert.equal(shellySnap.status, "online");
  assert.equal(shellySnap.watts, 214.6);
  assert.equal(shellySnap.voltageV, 232.1);
  assert.equal(shellySnap.currentA, 0.924);
  assert.equal(shellySnap.energyKwh, 14.56);

  // Shelly PM1 act_power support
  const shellyPm = await pollPowerMeter(
    {
      id: "shelly-pm1",
      name: "Shelly PM1",
      type: "shelly-gen2",
      host: "192.0.2.61",
      path: "/rpc/EM1.GetStatus?id=0",
      nodeIds: ["spark-1"],
      enabled: true,
    },
    {
      fetchImpl: async () =>
        new Response(JSON.stringify({ act_power: 410.2, voltage: 229.8, current: 1.79 }), {
          status: 200,
        }),
    },
  );
  assert.equal(shellyPm.status, "online");
  assert.equal(shellyPm.watts, 410.2);

  // 2. Tasmota StatusSNS.ENERGY
  let tasmotaUrl = "";
  const tasmotaSnap = await pollPowerMeter(
    {
      id: "tasmota-1",
      name: "Tasmota Plug",
      type: "tasmota",
      host: "192.0.2.62",
      nodeIds: ["spark-1"],
      enabled: true,
    },
    {
      fetchImpl: async (input) => {
        tasmotaUrl = String(input);
        return new Response(
          JSON.stringify({
            StatusSNS: {
              ENERGY: { Power: 168.4, Voltage: 230, Current: 0.732, Total: 42.125 },
            },
          }),
          { status: 200 },
        );
      },
    },
  );
  assert.equal(tasmotaUrl, "http://192.0.2.62/cm?cmnd=Status%208");
  assert.equal(tasmotaSnap.status, "online");
  assert.equal(tasmotaSnap.watts, 168.4);
  assert.equal(tasmotaSnap.voltageV, 230);
  assert.equal(tasmotaSnap.currentA, 0.732);
  assert.equal(tasmotaSnap.energyKwh, 42.125);

  // 3. Home Assistant default port 8123, Bearer header, kW auto-scale
  let haUrl = "";
  let haAuth: string | null = null;
  const haSnap = await pollPowerMeter(
    {
      id: "ha-1",
      name: "HA Rack Sensor",
      type: "home-assistant",
      host: "192.0.2.63",
      entityId: "sensor.rack_power",
      nodeIds: ["spark-1"],
      enabled: true,
      secret: "ha-long-lived-token",
    },
    {
      fetchImpl: async (input, init) => {
        haUrl = String(input);
        haAuth = new Headers(init?.headers).get("authorization");
        return new Response(
          JSON.stringify({
            entity_id: "sensor.rack_power",
            state: "0.485",
            attributes: { unit_of_measurement: "kW" },
          }),
          { status: 200 },
        );
      },
    },
  );
  assert.equal(haUrl, "http://192.0.2.63:8123/api/states/sensor.rack_power");
  assert.equal(haAuth, "Bearer ha-long-lived-token");
  assert.equal(haSnap.status, "online");
  assert.equal(haSnap.watts, 485);

  // Defense-in-depth: Home Assistant collector refuses path-traversal entityId without fetching
  let haBadFetchCalled = false;
  const haBadSnap = await pollPowerMeter(
    {
      id: "ha-bad",
      name: "HA Traversal",
      type: "home-assistant",
      host: "192.0.2.63",
      entityId: "..",
      nodeIds: ["spark-1"],
      enabled: true,
    },
    {
      fetchImpl: async () => {
        haBadFetchCalled = true;
        return new Response("{}", { status: 200 });
      },
    },
  );
  assert.equal(haBadFetchCalled, false);
  assert.equal(haBadSnap.status, "degraded");
  assert.match(haBadSnap.error ?? "", /entityId/i);

  // 4. HTTP-JSON nested path + wattsScale + prototype-pollution rejection
  const httpSnap = await pollPowerMeter(
    {
      id: "http-1",
      name: "Custom PDU",
      type: "http-json",
      host: "192.0.2.64",
      port: 9090,
      path: "/metrics.json",
      jsonPath: "pdu.outlets.0.milliwatts",
      wattsScale: 0.001,
      nodeIds: ["spark-1"],
      enabled: true,
    },
    {
      fetchImpl: async (input) => {
        assert.equal(String(input), "http://192.0.2.64:9090/metrics.json");
        return new Response(
          JSON.stringify({ pdu: { outlets: [{ milliwatts: 312500 }] } }),
          { status: 200 },
        );
      },
    },
  );
  assert.equal(httpSnap.status, "online");
  assert.equal(httpSnap.watts, 312.5);

  let protoFetchCalled = false;
  const protoSnap = await pollPowerMeter(
    {
      id: "http-proto",
      name: "Proto Test",
      type: "http-json",
      host: "192.0.2.64",
      jsonPath: "__proto__.polluted",
      nodeIds: ["spark-1"],
      enabled: true,
    },
    {
      fetchImpl: async () => {
        protoFetchCalled = true;
        return new Response(JSON.stringify({ power: 100 }), { status: 200 });
      },
    },
  );
  assert.equal(protoFetchCalled, false);
  assert.equal(protoSnap.status, "degraded");
  assert.match(protoSnap.error ?? "", /forbidden/i);

  // Inherited property (e.g. toString) must not resolve via prototype chain
  const inheritedSnap = await pollPowerMeter(
    {
      id: "http-inherited",
      name: "Inherited Test",
      type: "http-json",
      host: "192.0.2.64",
      jsonPath: "toString",
      nodeIds: ["spark-1"],
      enabled: true,
    },
    {
      fetchImpl: async () => new Response(JSON.stringify({ power: 100 }), { status: 200 }),
    },
  );
  assert.equal(inheritedSnap.status, "degraded");
  assert.equal(inheritedSnap.watts, null);

  // computeMeterOverhead helper
  assert.equal(computeMeterOverhead(250, 180.3), 69.7);
  assert.equal(computeMeterOverhead(100, 120), 0);
  assert.equal(computeMeterOverhead(null, 120), null);
  assert.equal(computeMeterOverhead(250, null), null);
});

test("ClusterManager aggregates wall meters with zero double-counting, calculates overheadW, and falls back to sensor power when a meter goes offline", async () => {
  const tmpDir = makeTempDir();
  const nodesFile = path.join(tmpDir, "nodes.json");
  let meterOnline = true;
  let meterWatts = 340.5;

  try {
    const configStore = new ConfigStore({
      inMemoryConfig: {
        pollIntervalMs: 2500,
        nodes: [
          {
            id: "spark-1",
            name: "DGX Spark 1",
            platform: "dgx-spark",
            host: "192.0.2.11",
            connection: "ssh",
            enabled: true,
            order: 0,
          },
          {
            id: "spark-2",
            name: "DGX Spark 2",
            platform: "dgx-spark",
            host: "192.0.2.12",
            connection: "ssh",
            enabled: true,
            order: 1,
          },
          {
            id: "studio-1",
            name: "Mac Studio 1",
            platform: "apple-silicon",
            host: "192.0.2.21",
            connection: "ssh",
            enabled: true,
            order: 2,
          },
        ],
        powerMeters: [
          {
            id: "dgx-plug",
            name: "DGX Wall Plug",
            type: "meross-lan",
            host: "192.0.2.46",
            nodeIds: ["spark-1", "spark-2"],
            enabled: true,
          },
        ],
      },
    });

    const mgr = new ClusterManager(configStore, {
      historyFilePath: path.join(tmpDir, "history.json"),
      tokensFilePath: path.join(tmpDir, "tokens.json"),
      activityFilePath: path.join(tmpDir, "activity.json"),
      pricingFilePath: path.join(tmpDir, "pricing.json"),
      pollPowerMeterFn: async (meter): Promise<PowerMeterSnapshot> => {
        const now = Date.now();
        if (!meterOnline) {
          return {
            id: meter.id,
            name: meter.name,
            type: meter.type,
            host: meter.host,
            nodeIds: meter.nodeIds.slice(),
            status: "offline",
            scope: "wall-ac",
            watts: null,
            voltageV: null,
            currentA: null,
            sensorPowerW: null,
            overheadW: null,
            observedAt: null,
            pollLatencyMs: 12,
            error: "Connection refused",
          };
        }
        return {
          id: meter.id,
          name: meter.name,
          type: meter.type,
          host: meter.host,
          nodeIds: meter.nodeIds.slice(),
          status: "online",
          scope: "wall-ac",
          watts: meterWatts,
          voltageV: 231.0,
          currentA: 1.474,
          sensorPowerW: null,
          overheadW: null,
          observedAt: now,
          pollLatencyMs: 18,
          error: null,
        };
      },
    });

    // Inject deterministic node snapshots on collectors (avoiding real SSH)
    const now = Date.now();
    const fakeSnaps: Record<string, NodeSnapshot> = {
      "spark-1": makeFakeNodeSnapshot("spark-1", "dgx-spark", { powerW: 100, now }),
      "spark-2": makeFakeNodeSnapshot("spark-2", "dgx-spark", { powerW: 110, now }),
      "studio-1": makeFakeNodeSnapshot("studio-1", "apple-silicon", {
        powerW: 25,
        systemPowerW: 45,
        now,
      }),
    };
    const schedulers = (
      mgr as unknown as {
        schedulers: Map<
          string,
          {
            collector: {
              poll: () => Promise<void>;
              getLastSnapshot: () => NodeSnapshot;
              updateConfig: () => void;
              dispose: () => void;
            };
          }
        >;
      }
    ).schedulers;
    for (const [id, entry] of schedulers.entries()) {
      entry.collector = {
        poll: async () => {},
        getLastSnapshot: () => fakeSnaps[id],
        updateConfig: () => {},
        dispose: () => {},
      };
    }

    // 1. Meter ONLINE: totalPowerW = 340.5 (wall) + 45 (studio-1) = 385.5 (NO double-counting spark-1/2!)
    const snapOnline = await mgr.pollAll();
    assert.equal(snapOnline.powerMeters?.length, 1);
    const mOnline = snapOnline.powerMeters![0];
    assert.equal(mOnline.status, "online");
    assert.equal(mOnline.watts, 340.5);
    assert.equal(mOnline.sensorPowerW, 210);
    assert.equal(mOnline.overheadW, 130.5);
    assert.equal(snapOnline.summary.totalSensorPowerW, 255);
    assert.equal(snapOnline.summary.totalWallMeterPowerW, 340.5);
    assert.equal(snapOnline.summary.wallMeteredNodeCount, 2);
    assert.equal(snapOnline.summary.totalPowerW, 385.5);

    // 2. Meter OFFLINE: graceful fallback to on-board sensor power (100 + 110 + 45 = 255)
    meterOnline = false;
    const snapOffline = await mgr.pollAll();
    const mOffline = snapOffline.powerMeters![0];
    assert.equal(mOffline.status, "offline");
    assert.equal(mOffline.watts, null);
    assert.equal(mOffline.sensorPowerW, 210);
    assert.equal(mOffline.overheadW, null);
    assert.equal(snapOffline.summary.totalSensorPowerW, 255);
    assert.equal(snapOffline.summary.totalWallMeterPowerW, null);
    assert.equal(snapOffline.summary.wallMeteredNodeCount, 0);
    assert.equal(snapOffline.summary.totalPowerW, 255);

    // 3. Removing meter cleans up snapshot
    configStore.deletePowerMeter("dgx-plug");
    mgr.syncCollectors();
    const snapRemoved = await mgr.pollAll();
    assert.equal(snapRemoved.powerMeters?.length, 0);

    await mgr.dispose();
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
    void nodesFile;
  }
});

test("DemoCluster includes RFC 5737 meross-lan dgx-cluster-plug meter with realistic overhead and zero double-counting", () => {
  const { configStore, clusterManager } = createDemoCluster();
  assert.equal(configStore.getPowerMeters().length, 1);
  assert.equal(configStore.getPowerMeters()[0].host, "192.0.2.46");

  const snap = clusterManager.getLastSnapshot();
  assert.equal(snap.powerMeters?.length, 1);
  const meter = snap.powerMeters![0];
  assert.equal(meter.id, "dgx-cluster-plug");
  assert.equal(meter.type, "meross-lan");
  assert.equal(meter.host, "192.0.2.46");
  assert.equal(meter.status, "online");
  assert.ok(meter.watts !== null && meter.watts > (meter.sensorPowerW ?? 0));
  assert.ok(meter.overheadW !== null && meter.overheadW > 0);
  assert.ok(meter.voltageV !== null && meter.voltageV > 220 && meter.voltageV < 245);
  assert.ok(meter.currentA !== null && meter.currentA > 1);
  assert.equal(snap.summary.wallMeteredNodeCount, 4);
  assert.equal(snap.summary.totalWallMeterPowerW, meter.watts);
  assert.ok(
    snap.summary.totalPowerW !== null &&
      snap.summary.totalPowerW > meter.watts &&
      snap.summary.totalPowerW < meter.watts + (snap.summary.totalSensorPowerW ?? 0),
  );
  // Seeded fleetHistory baseline aligns closely with live wall-metered totalPowerW (no ~250W step jump)
  const firstHistPower = snap.summary.recentHistory[0]?.powerW ?? 0;
  assert.ok(
    Math.abs(firstHistPower - (snap.summary.totalPowerW ?? 0)) < 100,
    `expected seeded fleetHistory powerW (${firstHistPower}) to align with wall-metered totalPowerW (${snap.summary.totalPowerW})`,
  );
});
