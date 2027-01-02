import type {
  AlertSeverity,
  HealthAlert,
  NodeSnapshot,
} from "../../shared/types.ts";

interface ActiveAlertState {
  severity: AlertSeverity;
  sinceTs: number;
  clearStreak: number;
  lastAlert: HealthAlert;
}

type RuleCondition = {
  severity: AlertSeverity;
  category: HealthAlert["category"];
  title: string;
  detail: string;
  metric?: string;
  value?: number | string | null;
};

const GiB = 1024 ** 3;

function isFiniteNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

/**
 * Per-platform health evaluator with hysteresis so transient spikes don't flap alerts.
 * - Advances hysteresis ONLY on distinct observations per node (M8).
 * - Treats missing/null/unknown readings as unknown (holds active alerts instead of clearing).
 * - Guards all external telemetry fields defensively (H6).
 */
export class HealthEvaluator {
  private states = new Map<string, ActiveAlertState>();
  private lastObsKey = new Map<string, string>();
  private lastAlerts = new Map<string, HealthAlert[]>();

  removeNode(nodeId: string): void {
    const prefix = `${nodeId}:`;
    for (const key of Array.from(this.states.keys())) {
      if (key.startsWith(prefix)) {
        this.states.delete(key);
      }
    }
    this.lastObsKey.delete(nodeId);
    this.lastAlerts.delete(nodeId);
  }

  private refreshAlertMetadata(node: NodeSnapshot): void {
    const prefix = `${node.id}:`;
    for (const [key, state] of this.states.entries()) {
      if (key.startsWith(prefix) && state.lastAlert.nodeName !== node.name) {
        state.lastAlert = { ...state.lastAlert, nodeName: node.name };
      }
    }
    const cached = this.lastAlerts.get(node.id);
    if (cached && cached.some((a) => a.nodeName !== node.name)) {
      this.lastAlerts.set(
        node.id,
        cached.map((a) =>
          a.nodeName === node.name ? a : { ...a, nodeName: node.name },
        ),
      );
    }
  }

  evaluate(
    node: NodeSnapshot,
    observationKey?: string | number | null,
  ): HealthAlert[] {
    const now = Date.now();

    // Skip boot-time initializing state cleanly (no false offline alerts)
    // and invalidate cached obsFingerprint so reinitialized offline nodes
    // re-evaluate instead of keeping stale empty alerts.
    if (
      node.initializing ||
      (node.status === "offline" &&
        node.lastSeenTs === null &&
        node.error === "Initializing...")
    ) {
      this.lastObsKey.delete(node.id);
      this.lastAlerts.set(node.id, []);
      return [];
    }

    // Refresh mutable display metadata (e.g. nodeName on rename) independently
    // of hysteresis without resetting or advancing alert/clear streaks (M8).
    this.refreshAlertMetadata(node);

    // Build an observation fingerprint so hysteresis ONLY advances on distinct
    // observations (and re-evaluates offline status immediately when sleepTolerant toggles).
    const rawObs =
      observationKey !== undefined
        ? observationKey
        : (node.sampleSeq ?? node.observedAt ?? node.lastSeenTs);
    const obsFingerprint =
      node.status === "offline"
        ? `offline|${node.sleepTolerant === true ? "st1" : "st0"}|${rawObs ?? "none"}|${typeof node.error === "string" ? node.error : ""}`
        : `${node.status}|${rawObs ?? "none"}`;

    if (
      rawObs !== null &&
      rawObs !== undefined &&
      this.lastObsKey.get(node.id) === obsFingerprint
    ) {
      return (this.lastAlerts.get(node.id) ?? []).map((a) => ({ ...a }));
    }
    this.lastObsKey.set(node.id, obsFingerprint);

    const alerts: HealthAlert[] = [];

    const holdUnknown = (ruleKey: string) => {
      const fullKey = `${node.id}:${ruleKey}`;
      const existing = this.states.get(fullKey);
      if (existing) {
        // Sensor reading momentarily missing/unknown: retain active alert without clearing
        alerts.push(existing.lastAlert);
      }
    };

    const checkRule = (
      ruleKey: string,
      condition: RuleCondition | null,
      clearThreshold = 2,
    ) => {
      const fullKey = `${node.id}:${ruleKey}`;
      const existing = this.states.get(fullKey);

      if (condition) {
        const sinceTs = existing ? existing.sinceTs : now;
        const alertObj: HealthAlert = {
          id: fullKey,
          nodeId: node.id,
          nodeName: node.name,
          severity: condition.severity,
          category: condition.category,
          title: condition.title,
          detail: condition.detail,
          metric: condition.metric,
          value: condition.value,
          sinceTs,
        };
        this.states.set(fullKey, {
          severity: condition.severity,
          sinceTs,
          clearStreak: 0,
          lastAlert: alertObj,
        });
        alerts.push(alertObj);
      } else if (existing) {
        existing.clearStreak += 1;
        if (existing.clearStreak >= clearThreshold) {
          this.states.delete(fullKey);
        } else {
          // Hold active alert during hysteresis clear window so UI & ActivityStore don't flap
          alerts.push(existing.lastAlert);
        }
      }
    };

    // 1. Node offline / unreachable
    if (node.status === "offline") {
      if (node.sleepTolerant === true) {
        // Sleep-tolerant nodes stay honestly `offline` / `stale: true` without
        // raising a critical "Node unreachable" alert (clear any prior alert immediately).
        checkRule("node-offline", null, 1);
      } else {
        checkRule(
          "node-offline",
          {
            severity: "critical",
            category: "node",
            title: "Node unreachable",
            detail:
              typeof node.error === "string" && node.error.trim()
                ? node.error.trim()
                : `Connection to ${node.host} failed`,
            metric: "status",
            value: "offline",
          },
          1,
        );
      }
      this.lastAlerts.set(node.id, alerts);
      return alerts.map((a) => ({ ...a }));
    } else {
      checkRule("node-offline", null, 1);
    }

    // 2. Platform-specific thermal & GPU checks
    if (node.platform === "dgx-spark" || node.platform === "linux-gpu") {
      const gpuTemp = isFiniteNum(node.gpu?.tempC) ? node.gpu!.tempC : null;
      const warnTemp = node.platform === "dgx-spark" ? 82 : 80;
      const critTemp = node.platform === "dgx-spark" ? 88 : 88;
      const prevTherm = this.states.get(`${node.id}:gpu-thermal`);
      const critThreshold =
        prevTherm?.severity === "critical" ? critTemp - 3 : critTemp;
      const warnThreshold = prevTherm ? warnTemp - 3 : warnTemp;

      if (gpuTemp === null) {
        holdUnknown("gpu-thermal");
      } else if (gpuTemp >= critThreshold) {
        checkRule(
          "gpu-thermal",
          {
            severity: "critical",
            category: "thermal",
            title: `GPU critical temperature (${gpuTemp.toFixed(0)}°C)`,
            detail: `GB10 GPU temperature exceeded ${critTemp}°C critical threshold`,
            metric: "gpu.tempC",
            value: gpuTemp,
          },
          6,
        );
      } else if (gpuTemp >= warnThreshold) {
        checkRule(
          "gpu-thermal",
          {
            severity: "warning",
            category: "thermal",
            title: `GPU elevated temperature (${gpuTemp.toFixed(0)}°C)`,
            detail: `GPU temperature above ${warnTemp}°C warning threshold (clears below ${warnTemp - 3}°C)`,
            metric: "gpu.tempC",
            value: gpuTemp,
          },
          6,
        );
      } else {
        checkRule("gpu-thermal", null, 6);
      }

      // GPU throttling check (ignore idle/app-clock bits and idle P8 sw_power_cap)
      if (!node.gpu || !Array.isArray(node.gpu.throttleReasons)) {
        holdUnknown("gpu-throttle");
      } else {
        const gpuUtil = isFiniteNum(node.gpu.utilPct) ? node.gpu.utilPct : 0;
        const isGpuActive = gpuUtil >= 20 || node.gpu.pstate === "P0";
        const activeThrottle = node.gpu.throttleReasons.filter((r) => {
          if (typeof r !== "string") return false;
          const low = r.toLowerCase();
          if (
            low.includes("idle") ||
            low.includes("applications_clocks") ||
            low.includes("none")
          ) {
            return false;
          }
          if (low.includes("sw_power_cap") && !isGpuActive) {
            return false;
          }
          return true;
        });
        if (activeThrottle.length > 0) {
          checkRule("gpu-throttle", {
            severity: "warning",
            category: "gpu",
            title: "GPU clock throttling active",
            detail: `Active throttle reasons: ${activeThrottle.join(", ")}`,
            metric: "gpu.throttleReasons",
            value: activeThrottle.join(", "),
          });
        } else {
          checkRule("gpu-throttle", null);
        }
      }

      // Available unified memory checks (GB10 rules: <3 GiB warn, <1.5 GiB crit)
      const availBytes = isFiniteNum(node.memory?.availableBytes)
        ? node.memory!.availableBytes
        : null;
      if (availBytes === null) {
        holdUnknown("mem-low");
      } else {
        const availGiB = availBytes / GiB;
        if (availGiB < 1.5) {
          checkRule("mem-low", {
            severity: "critical",
            category: "memory",
            title: `Critical low memory (${availGiB.toFixed(2)} GiB free)`,
            detail: `Available unified memory dropped below 1.5 GiB — OOM risk`,
            metric: "memory.availableBytes",
            value: Number(availGiB.toFixed(2)),
          });
        } else if (availGiB < 3.0) {
          checkRule("mem-low", {
            severity: "warning",
            category: "memory",
            title: `Low memory headroom (${availGiB.toFixed(2)} GiB avail)`,
            detail: `Available unified memory is below 3.0 GiB`,
            metric: "memory.availableBytes",
            value: Number(availGiB.toFixed(2)),
          });
        } else {
          checkRule("mem-low", null);
        }
      }

      // RoCEv2 link down or error deltas
      const rdmaList = Array.isArray(node.rdma) ? node.rdma : [];
      if (rdmaList.length > 0) {
        const downPorts = rdmaList.filter(
          (p) => typeof p.state !== "string" || p.state.toUpperCase() !== "ACTIVE",
        );
        if (downPorts.length > 0) {
          checkRule("roce-down", {
            severity: "warning",
            category: "roce",
            title: `RoCE link down (${downPorts.map((p) => p.hca).join(", ")})`,
            detail: `${downPorts.length}/${rdmaList.length} ConnectX-7 RoCEv2 ports are not ACTIVE`,
            metric: "rdma.state",
            value: downPorts.length,
          });
        } else {
          checkRule("roce-down", null);
        }

        const errPorts = rdmaList.filter(
          (p) => isFiniteNum(p.errorDelta) && p.errorDelta > 0,
        );
        if (errPorts.length > 0) {
          const totalDelta = errPorts.reduce((s, p) => s + p.errorDelta, 0);
          checkRule("roce-errors", {
            severity: "warning",
            category: "roce",
            title: `RoCE counter errors (+${totalDelta})`,
            detail: `Port errors incremented on ${errPorts.map((p) => p.hca).join(", ")}`,
            metric: "rdma.errorDelta",
            value: totalDelta,
          });
        } else {
          checkRule("roce-errors", null);
        }
      } else {
        holdUnknown("roce-down");
        holdUnknown("roce-errors");
      }
    } else if (node.platform === "apple-silicon") {
      // Apple Silicon health rules
      const pressure =
        typeof node.memory?.pressureLevel === "string"
          ? node.memory.pressureLevel
          : null;
      if (!pressure || pressure === "unknown") {
        holdUnknown("mac-mem-pressure");
      } else if (pressure === "critical" || pressure === "warning") {
        checkRule("mac-mem-pressure", {
          severity: pressure === "critical" ? "critical" : "warning",
          category: "memory",
          title: `macOS memory pressure: ${pressure}`,
          detail: `Apple Silicon unified memory pressure reported as ${pressure}`,
          metric: "memory.pressureLevel",
          value: pressure,
        });
      } else {
        checkRule("mac-mem-pressure", null);
      }

      const swapBytes = isFiniteNum(node.memory?.swapUsedBytes)
        ? node.memory!.swapUsedBytes
        : null;
      if (swapBytes === null) {
        holdUnknown("mac-swap-heavy");
      } else {
        const swapGiB = swapBytes / GiB;
        if (swapGiB >= 24) {
          checkRule("mac-swap-heavy", {
            severity: "critical",
            category: "memory",
            title: `Heavy swap usage (${swapGiB.toFixed(1)} GiB)`,
            detail: `macOS swap usage exceeded 24 GiB — inference throughput may degrade`,
            metric: "memory.swapUsedBytes",
            value: Number(swapGiB.toFixed(1)),
          });
        } else if (swapGiB >= 8) {
          checkRule("mac-swap-heavy", {
            severity: "warning",
            category: "memory",
            title: `Elevated swap usage (${swapGiB.toFixed(1)} GiB)`,
            detail: `macOS swap usage above 8 GiB`,
            metric: "memory.swapUsedBytes",
            value: Number(swapGiB.toFixed(1)),
          });
        } else {
          checkRule("mac-swap-heavy", null);
        }
      }

      const rawTherm =
        typeof node.thermalState === "string" && node.thermalState.trim()
          ? node.thermalState.trim()
          : typeof node.thermals?.thermalPressure === "string" &&
              node.thermals.thermalPressure.trim()
            ? node.thermals.thermalPressure.trim()
            : null;

      if (rawTherm === null || rawTherm.toLowerCase() === "unknown") {
        holdUnknown("mac-thermal-pressure");
      } else {
        const thermState = rawTherm.toLowerCase();
        if (thermState.includes("critical")) {
          checkRule("mac-thermal-pressure", {
            severity: "critical",
            category: "thermal",
            title: `Thermal state: ${rawTherm}`,
            detail: `Apple Silicon reported Critical thermal throttling`,
            metric: "thermalState",
            value: rawTherm,
          });
        } else if (
          thermState.includes("serious") ||
          thermState.includes("heavy") ||
          thermState.includes("trapping")
        ) {
          checkRule("mac-thermal-pressure", {
            severity: "warning",
            category: "thermal",
            title: `Thermal state: ${rawTherm}`,
            detail: `Apple Silicon reported elevated thermal pressure`,
            metric: "thermalState",
            value: rawTherm,
          });
        } else {
          checkRule("mac-thermal-pressure", null);
        }
      }
    }

    // 3. Storage usage > 92%
    const storageList = Array.isArray(node.storage) ? node.storage : [];
    const rootVol =
      storageList.find((v) => v.mount === "/") ?? storageList[0] ?? null;
    if (!rootVol || !isFiniteNum(rootVol.usedPct)) {
      holdUnknown("disk-full");
    } else if (rootVol.usedPct >= 92) {
      checkRule("disk-full", {
        severity: rootVol.usedPct >= 97 ? "critical" : "warning",
        category: "disk",
        title: `Disk ${rootVol.mount} ${rootVol.usedPct.toFixed(0)}% full`,
        detail: `${(rootVol.availBytes / GiB).toFixed(1)} GiB remaining on ${rootVol.device}`,
        metric: "storage.usedPct",
        value: rootVol.usedPct,
      });
    } else {
      checkRule("disk-full", null);
    }

    // 4. Engine degraded / offline
    const enginesList = Array.isArray(node.engines) ? node.engines : [];
    const degradedEngines = enginesList.filter(
      (e) => e.status === "degraded" || e.status === "offline",
    );
    if (degradedEngines.length > 0) {
      checkRule("engine-health", {
        severity: "warning",
        category: "engine",
        title: `Engine ${degradedEngines[0].status} (${degradedEngines[0].backend})`,
        detail: degradedEngines
          .map((e) => `${e.backend}:${e.port ?? "proc"} (${e.status})`)
          .join(", "),
        metric: "engines.status",
        value: degradedEngines[0].status,
      });
    } else {
      checkRule("engine-health", null);
    }

    this.lastAlerts.set(node.id, alerts);
    return alerts.map((a) => ({ ...a }));
  }
}
