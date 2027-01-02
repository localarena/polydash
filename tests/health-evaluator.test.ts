import assert from "node:assert/strict";
import test from "node:test";
import type { NodeSnapshot } from "../shared/types.ts";
import { HealthEvaluator } from "../server/store/healthEvaluator.ts";

const GiB = 1024 ** 3;

function makeLinuxGpuNode(overrides: Partial<NodeSnapshot> = {}): NodeSnapshot {
  const now = Date.UTC(2026, 6, 20, 12, 0, 0);
  return {
    id: "gpu-1",
    name: "GPU Node 1",
    platform: "linux-gpu",
    host: "192.0.2.21",
    status: "online",
    role: "standalone",
    peerNodeId: null,
    clusterGroup: null,
    tpSize: null,
    lastSeenTs: now,
    observedAt: now,
    stale: false,
    initializing: false,
    pollLatencyMs: 85,
    error: null,
    uptimeSec: 3600,
    staticInfo: {
      hostname: "gpu-1",
      os: "Linux",
      kernel: "6.12.0",
      arch: "x86_64",
      chipLabel: "RTX 3090",
      cpuModel: "Generic x86_64",
      cpuCores: 16,
      gpuModel: "NVIDIA GeForce RTX 3090",
      driverVersion: "570.00",
      cudaVersion: "12.8",
      lanIp: "192.0.2.21",
      tailscaleIp: null,
      ringIp: null,
      totalMemoryBytes: 64 * GiB,
    },
    gpu: {
      name: "NVIDIA GeForce RTX 3090",
      utilPct: 74,
      memUtilPct: 40,
      tempC: 72,
      powerW: 338,
      powerAvgW: 333,
      powerLimitW: 370,
      smClockMhz: 1710,
      maxSmClockMhz: 2100,
      graphicsClockMhz: 1710,
      pstate: "P0",
      throttleReasons: [],
      throttling: false,
      pcie: { gen: 4, maxGen: 4, width: 16, maxWidth: 16 },
      vramTotalBytes: 24 * GiB,
      vramUsedBytes: 18 * GiB,
      vramFreeBytes: 6 * GiB,
      processes: [],
      devices: [],
    },
    cpu: {
      utilPct: 12,
      cores: 16,
      model: "Generic x86_64",
      loadAvg: [0.8, 0.7, 0.6],
      tempC: 55,
      powerW: null,
      packagePowerW: null,
      cpuPowerW: null,
      dramPowerW: null,
      anePowerW: null,
    },
    memory: {
      unified: false,
      totalBytes: 64 * GiB,
      availableBytes: 32 * GiB,
      freeBytes: 28 * GiB,
      usedBytes: 32 * GiB,
      gpuUsedBytes: null,
      cpuUsedBytes: null,
      cachedBytes: 4 * GiB,
      buffersBytes: 0,
      wiredBytes: null,
      compressedBytes: null,
      swapUsedBytes: 0,
      swapTotalBytes: 0,
      pressureLevel: "normal",
    },
    thermals: {
      fans: [],
      sensors: [],
      maxSocTempC: null,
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
    ...overrides,
  };
}

test("HealthEvaluator ignores normal GPU Boost sw_power_cap even while GPU is active", () => {
  const evaluator = new HealthEvaluator();

  const activePowerCap = makeLinuxGpuNode({
    gpu: {
      ...makeLinuxGpuNode().gpu!,
      utilPct: 75,
      pstate: "P0",
      throttling: true,
      throttleReasons: ["sw_power_cap"],
    },
  });
  const alertsActive = evaluator.evaluate(activePowerCap, "obs-1");
  assert.equal(
    alertsActive.some((a) => a.metric === "gpu.throttleReasons"),
    false,
    "Active GPU hitting sw_power_cap must not raise GPU clock throttling warning",
  );

  const idlePowerCap = makeLinuxGpuNode({
    gpu: {
      ...makeLinuxGpuNode().gpu!,
      utilPct: 2,
      pstate: "P8",
      throttling: true,
      throttleReasons: [
        "gpu_idle",
        "applications_clocks_setting",
        "sw_power_cap",
      ],
    },
  });
  const alertsIdle = evaluator.evaluate(idlePowerCap, "obs-2");
  assert.equal(
    alertsIdle.some((a) => a.metric === "gpu.throttleReasons"),
    false,
  );
});

test("HealthEvaluator still alerts on thermal and hardware GPU throttling and filters sw_power_cap from detail", () => {
  const evaluator = new HealthEvaluator();
  const baseGpu = makeLinuxGpuNode().gpu!;

  const thermalNode = makeLinuxGpuNode({
    gpu: {
      ...baseGpu,
      throttling: true,
      throttleReasons: ["sw_power_cap", "hw_thermal_slowdown"],
    },
  });
  const alerts = evaluator.evaluate(thermalNode, "obs-1");
  const throttleAlert = alerts.find((a) => a.metric === "gpu.throttleReasons");
  assert.ok(
    throttleAlert,
    "hw_thermal_slowdown must trigger gpu-throttle alert",
  );
  assert.equal(throttleAlert.severity, "warning");
  assert.equal(throttleAlert.title, "GPU clock throttling active");
  assert.equal(
    throttleAlert.detail,
    "Active throttle reasons: hw_thermal_slowdown",
  );
  assert.equal(throttleAlert.value, "hw_thermal_slowdown");

  // Unknown/null throttleReasons holds the active alert rather than clearing it
  const missingGpuNode = makeLinuxGpuNode({ gpu: null });
  const heldAlerts = evaluator.evaluate(missingGpuNode, "obs-2");
  assert.ok(
    heldAlerts.some((a) => a.metric === "gpu.throttleReasons"),
    "Missing GPU telemetry must hold active throttle alert",
  );

  // Returning to sw_power_cap-only clears the alert after default hysteresis (2 distinct observations)
  const powerCapOnlyNode = makeLinuxGpuNode({
    gpu: {
      ...baseGpu,
      throttling: true,
      throttleReasons: ["sw_power_cap"],
    },
  });
  assert.ok(
    evaluator
      .evaluate(powerCapOnlyNode, "obs-3")
      .some((a) => a.metric === "gpu.throttleReasons"),
  );
  assert.equal(
    evaluator
      .evaluate(powerCapOnlyNode, "obs-4")
      .some((a) => a.metric === "gpu.throttleReasons"),
    false,
    "Returning to sw_power_cap-only should clear the previous thermal throttle alert after hysteresis",
  );
});

test("HealthEvaluator alerts on sw_thermal_slowdown, hw_slowdown, and hw_power_brake_slowdown", () => {
  for (const reason of [
    "sw_thermal_slowdown",
    "hw_slowdown",
    "hw_power_brake_slowdown",
  ]) {
    const evaluator = new HealthEvaluator();
    const node = makeLinuxGpuNode({
      gpu: {
        ...makeLinuxGpuNode().gpu!,
        throttling: true,
        throttleReasons: [reason],
      },
    });
    const alerts = evaluator.evaluate(node, "obs-1");
    const alert = alerts.find((a) => a.metric === "gpu.throttleReasons");
    assert.ok(alert, `${reason} must trigger gpu-throttle warning`);
    assert.equal(alert.value, reason);
  }
});
