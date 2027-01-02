import { randomUUID } from "node:crypto";
import fs from "node:fs";
import fsp from "node:fs/promises";
import path from "node:path";
import {
  MAX_PLAUSIBLE_DECODE_TPS,
  MAX_PLAUSIBLE_PREFILL_TPS,
  type FleetHistoryPoint,
  type HistoryPoint,
} from "../../shared/types.ts";
import { getConfigDir } from "../config.ts";

const SHORT_WINDOW_MS = 2 * 60 * 60 * 1000; // 2 hours
const SHORT_MAX_POINTS = 3000; // ~2h @ 2.5s = 2880 points
const LONG_WINDOW_MS = 24 * 60 * 60 * 1000; // 24 hours
const LONG_BUCKET_MS = 60 * 1000; // 1 minute
const LONG_MAX_POINTS = 1440;
const FLEET_MAX_POINTS = 180; // ~7.5m @ 2.5s
const SPIKE_MATCH_WINDOW_MS = 10_000; // ±10s window for spike correlation & recomputation
const MAX_FLEET_NODE_MULTIPLIER = 64;

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

function sanitizeSingleNodeTps(
  v: unknown,
  maxPlausible: number,
): { value: number | null; modified: boolean; wasSpike: boolean } {
  if (v === null || v === undefined) {
    return { value: null, modified: false, wasSpike: false };
  }
  if (
    typeof v === "number" &&
    Number.isFinite(v) &&
    v >= 0 &&
    v <= maxPlausible
  ) {
    return { value: v, modified: false, wasSpike: false };
  }
  return { value: null, modified: true, wasSpike: true };
}

function sanitizeIncomingNodePoint(point: HistoryPoint): HistoryPoint {
  const dec = sanitizeSingleNodeTps(point.decodeTps, MAX_PLAUSIBLE_DECODE_TPS);
  const pre = sanitizeSingleNodeTps(point.prefillTps, MAX_PLAUSIBLE_PREFILL_TPS);
  if (!dec.modified && !pre.modified) {
    return { ...point };
  }
  return {
    ...point,
    decodeTps: dec.value,
    prefillTps: pre.value,
  };
}

function sanitizeFleetTpsScalar(
  v: unknown,
  nodeCount: number,
  singleNodeMax: number,
): number {
  const mult = Math.max(
    1,
    Math.min(
      Number.isFinite(nodeCount) ? Math.floor(nodeCount) : 1,
      MAX_FLEET_NODE_MULTIPLIER,
    ),
  );
  const cap = mult * singleNodeMax;
  if (typeof v === "number" && Number.isFinite(v) && v >= 0 && v <= cap) {
    return v;
  }
  return 0;
}

const historyCursors = new WeakMap<HistoryPoint, string>();

/**
 * Limits a node's history to what a client holding it up to cursor `since` lacks.
 *
 * A cursor stands for one stored point object, the second newest, because the
 * newest may still be replaced. Older points are never edited and only leave from
 * the front, so finding that object proves everything before it is unchanged.
 * Trimming, node removal, retargeting or a restart drops the object, and the
 * client gets the full range.
 */
export function historySince(
  points: HistoryPoint[],
  since: unknown,
): { cursor?: string; keep?: number; points: HistoryPoint[] } {
  const settled = points.at(-2);
  if (!settled) return { points };
  let cursor = historyCursors.get(settled);
  if (!cursor) {
    cursor = randomUUID();
    historyCursors.set(settled, cursor);
  }
  const keep =
    typeof since === "string"
      ? points.findLastIndex((p) => historyCursors.get(p) === since) + 1
      : 0;
  return keep > 0 ? { cursor, keep, points: points.slice(keep) } : { cursor, points };
}

interface PersistedHistory {
  savedAt: number;
  nodes: Record<
    string,
    {
      short: HistoryPoint[];
      long: HistoryPoint[];
    }
  >;
  fleet: FleetHistoryPoint[];
}

interface NodeHistorySeries {
  short: HistoryPoint[];
  long: HistoryPoint[];
  lastLongBucketTs: number;
}

export interface HistoryStoreOptions {
  filePath?: string;
  readOnly?: boolean;
}

export class HistoryStore {
  private nodes = new Map<string, NodeHistorySeries>();
  private fleet: FleetHistoryPoint[] = [];
  private filePath: string;
  private readOnly: boolean;
  private persistTimer: NodeJS.Timeout | null = null;
  private dirty = false;
  private saveVersion = 0;
  private savedVersion = 0;
  private writeQueue: Promise<void> = Promise.resolve();
  private saveSeq = 0;

  constructor(opts?: HistoryStoreOptions | string) {
    if (typeof opts === "string") {
      this.filePath = opts;
      this.readOnly = false;
    } else {
      this.filePath = opts?.filePath ?? path.join(getConfigDir(), "history.json");
      this.readOnly = Boolean(opts?.readOnly);
    }

    if (!this.readOnly) {
      this.load();
      this.persistTimer = setInterval(() => {
        if (this.dirty) {
          void this.save();
        }
      }, 30_000);
      this.persistTimer.unref();
    }
  }

  private markDirty(): void {
    this.saveVersion += 1;
    this.dirty = true;
  }

  private collectNearbyShortStats(
    targetTs: number,
    field: "decodeTps" | "prefillTps",
  ): { sum: number; positiveNodeCount: number; hasNearbyPoints: boolean } {
    let sum = 0;
    let positiveNodeCount = 0;
    let hasNearbyPoints = false;

    for (const series of this.nodes.values()) {
      let bestPoint: HistoryPoint | null = null;
      let bestDist = Infinity;
      for (const pt of series.short) {
        const dist = Math.abs(pt.ts - targetTs);
        if (dist <= SPIKE_MATCH_WINDOW_MS && dist < bestDist) {
          bestDist = dist;
          bestPoint = pt;
        }
      }
      if (!bestPoint) continue;
      hasNearbyPoints = true;
      const val = bestPoint[field];
      if (typeof val === "number" && Number.isFinite(val) && val > 0) {
        sum += val;
        positiveNodeCount += 1;
      }
    }

    return {
      sum: round1(sum),
      positiveNodeCount,
      hasNearbyPoints,
    };
  }

  private load(): void {
    try {
      if (!fs.existsSync(this.filePath)) return;
      const raw = fs.readFileSync(this.filePath, "utf8");
      const parsed = JSON.parse(raw) as Partial<PersistedHistory>;
      const now = Date.now();
      let modified = false;
      const decodeSpikeTs: number[] = [];
      const prefillSpikeTs: number[] = [];

      const sanitizePointList = (points: HistoryPoint[]): HistoryPoint[] =>
        points.map((p) => {
          const dec = sanitizeSingleNodeTps(p.decodeTps, MAX_PLAUSIBLE_DECODE_TPS);
          const pre = sanitizeSingleNodeTps(p.prefillTps, MAX_PLAUSIBLE_PREFILL_TPS);
          if (dec.wasSpike) decodeSpikeTs.push(p.ts);
          if (pre.wasSpike) prefillSpikeTs.push(p.ts);
          if (dec.modified || pre.modified) {
            modified = true;
            return {
              ...p,
              decodeTps: dec.value,
              prefillTps: pre.value,
            };
          }
          return p;
        });

      if (parsed.nodes && typeof parsed.nodes === "object") {
        for (const [nodeId, data] of Object.entries(parsed.nodes)) {
          if (!data || typeof data !== "object") continue;
          const shortRaw = Array.isArray(data.short)
            ? data.short.filter(
                (p) => p && typeof p.ts === "number" && now - p.ts <= SHORT_WINDOW_MS,
              )
            : [];
          const longRaw = Array.isArray(data.long)
            ? data.long.filter(
                (p) => p && typeof p.ts === "number" && now - p.ts <= LONG_WINDOW_MS,
              )
            : [];
          const short = sanitizePointList(shortRaw);
          const long = sanitizePointList(longRaw);
          const lastLongBucketTs =
            long.length > 0 ? long[long.length - 1].ts : 0;
          this.nodes.set(nodeId, { short, long, lastLongBucketTs });
        }
      }

      if (Array.isArray(parsed.fleet)) {
        const nodeCount = Math.max(
          1,
          Math.min(this.nodes.size, MAX_FLEET_NODE_MULTIPLIER),
        );
        const maxFleetDecode = nodeCount * MAX_PLAUSIBLE_DECODE_TPS;
        const maxFleetPrefill = nodeCount * MAX_PLAUSIBLE_PREFILL_TPS;

        const hasNearbySpike = (ts: number, spikes: number[]): boolean =>
          spikes.some((st) => Math.abs(st - ts) <= SPIKE_MATCH_WINDOW_MS);

        const sanitizeFleetMetric = (
          fp: FleetHistoryPoint,
          field: "decodeTps" | "prefillTps",
          singleNodeMax: number,
          fleetMax: number,
          spikes: number[],
        ): { value: number; changed: boolean } => {
          const rawVal = fp[field];
          const isValidScalar =
            typeof rawVal === "number" && Number.isFinite(rawVal) && rawVal >= 0;

          let implausible = false;
          if (!isValidScalar || rawVal > fleetMax) {
            implausible = true;
          } else if (rawVal > singleNodeMax) {
            if (hasNearbySpike(fp.ts, spikes)) {
              implausible = true;
            } else {
              const nearby = this.collectNearbyShortStats(fp.ts, field);
              const corroborated =
                nearby.positiveNodeCount >= 2 && nearby.sum >= rawVal * 0.75;
              if (!corroborated) {
                implausible = true;
              }
            }
          }

          if (!implausible) {
            return { value: rawVal, changed: false };
          }

          const nearby = this.collectNearbyShortStats(fp.ts, field);
          const recomputed = nearby.hasNearbyPoints ? nearby.sum : 0;
          return { value: recomputed, changed: true };
        };

        this.fleet = parsed.fleet
          .filter((p) => p && typeof p.ts === "number")
          .slice(-FLEET_MAX_POINTS)
          .map((fp) => {
            const dec = sanitizeFleetMetric(
              fp,
              "decodeTps",
              MAX_PLAUSIBLE_DECODE_TPS,
              maxFleetDecode,
              decodeSpikeTs,
            );
            const pre = sanitizeFleetMetric(
              fp,
              "prefillTps",
              MAX_PLAUSIBLE_PREFILL_TPS,
              maxFleetPrefill,
              prefillSpikeTs,
            );
            if (dec.changed || pre.changed) {
              modified = true;
              return {
                ...fp,
                decodeTps: dec.value,
                prefillTps: pre.value,
              };
            }
            return fp;
          });
      }

      if (modified) {
        this.markDirty();
      }
    } catch (err) {
      console.error("[historyStore] Failed to load history.json:", err);
    }
  }

  private buildSerializedPayload(): string {
    const nodesObj: PersistedHistory["nodes"] = {};
    for (const [nodeId, series] of this.nodes.entries()) {
      // Persist last 600 short points (~25m) + full 24h long points to keep disk file light
      nodesObj[nodeId] = {
        short: series.short.slice(-600),
        long: series.long.slice(),
      };
    }
    const payload: PersistedHistory = {
      savedAt: Date.now(),
      nodes: nodesObj,
      fleet: this.fleet.slice(-FLEET_MAX_POINTS),
    };
    return JSON.stringify(payload);
  }

  /**
   * Async atomic write serialized through a promise queue (zero sync disk I/O blocking the event loop).
   * Preserves `dirty = true` on write failure so subsequent flushes retry cleanly.
   */
  save(): Promise<void> {
    if (this.readOnly) return Promise.resolve();
    const targetVersion = this.saveVersion;
    const serialized = this.buildSerializedPayload();
    const seq = ++this.saveSeq;
    const tmp = `${this.filePath}.tmp.${process.pid}.${seq}`;

    this.writeQueue = this.writeQueue
      .catch(() => undefined)
      .then(async () => {
        try {
          await fsp.mkdir(path.dirname(this.filePath), { recursive: true });
          await fsp.writeFile(tmp, serialized, "utf8");
          await fsp.rename(tmp, this.filePath);
          if (targetVersion > this.savedVersion) {
            this.savedVersion = targetVersion;
          }
          if (this.savedVersion >= this.saveVersion) {
            this.dirty = false;
          }
        } catch (err) {
          this.dirty = true;
          await fsp.unlink(tmp).catch(() => undefined);
          console.error("[historyStore] Failed to save history.json:", err);
        }
      });

    return this.writeQueue;
  }

  removeNode(nodeId: string): void {
    if (this.nodes.delete(nodeId)) {
      this.markDirty();
    }
  }

  pushNodePoint(nodeId: string, point: HistoryPoint): void {
    const sanitized = sanitizeIncomingNodePoint(point);
    let series = this.nodes.get(nodeId);
    if (!series) {
      series = { short: [], long: [], lastLongBucketTs: 0 };
      this.nodes.set(nodeId, series);
    }

    series.short.push(sanitized);
    const shortCutoff = sanitized.ts - SHORT_WINDOW_MS;
    while (
      series.short.length > SHORT_MAX_POINTS ||
      (series.short.length > 0 && series.short[0].ts < shortCutoff)
    ) {
      series.short.shift();
    }

    const bucketTs = Math.floor(sanitized.ts / LONG_BUCKET_MS) * LONG_BUCKET_MS;
    if (bucketTs > series.lastLongBucketTs) {
      series.long.push({ ...sanitized, ts: bucketTs });
      series.lastLongBucketTs = bucketTs;
      const longCutoff = sanitized.ts - LONG_WINDOW_MS;
      while (
        series.long.length > LONG_MAX_POINTS ||
        (series.long.length > 0 && series.long[0].ts < longCutoff)
      ) {
        series.long.shift();
      }
    }

    this.markDirty();
  }

  pushFleetPoint(point: FleetHistoryPoint, activeNodeCount?: number): void {
    const effectiveNodes =
      typeof activeNodeCount === "number" && Number.isFinite(activeNodeCount)
        ? activeNodeCount
        : Math.max(1, this.nodes.size);
    const sanitized: FleetHistoryPoint = {
      ...point,
      decodeTps: sanitizeFleetTpsScalar(
        point.decodeTps,
        effectiveNodes,
        MAX_PLAUSIBLE_DECODE_TPS,
      ),
      prefillTps: sanitizeFleetTpsScalar(
        point.prefillTps,
        effectiveNodes,
        MAX_PLAUSIBLE_PREFILL_TPS,
      ),
    };
    this.fleet.push(sanitized);
    if (this.fleet.length > FLEET_MAX_POINTS) {
      this.fleet.shift();
    }
    this.markDirty();
  }

  getRecentNodeHistory(nodeId: string, count = 60): HistoryPoint[] {
    const series = this.nodes.get(nodeId);
    if (!series) return [];
    return series.short.slice(-count);
  }

  getNodeHistory(nodeId: string, range: "2h" | "24h"): HistoryPoint[] {
    const series = this.nodes.get(nodeId);
    if (!series) return [];
    return range === "24h" ? series.long.slice() : series.short.slice();
  }

  getFleetHistory(): FleetHistoryPoint[] {
    return this.fleet.slice();
  }

  getRecentFleetHistory(count = 60): FleetHistoryPoint[] {
    return this.fleet.slice(-count);
  }

  getTrackedNodeCount(): number {
    return this.nodes.size;
  }

  isDirty(): boolean {
    return this.dirty;
  }

  async dispose(timeoutMs = 3000): Promise<boolean> {
    if (this.persistTimer) {
      clearInterval(this.persistTimer);
      this.persistTimer = null;
    }
    if (this.readOnly) return true;
    const pending = this.dirty ? this.save() : this.writeQueue;
    let timer: NodeJS.Timeout | undefined;
    await Promise.race([
      pending.catch(() => undefined),
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, timeoutMs);
        timer.unref();
      }),
    ]);
    if (timer) clearTimeout(timer);
    return !this.dirty;
  }
}
