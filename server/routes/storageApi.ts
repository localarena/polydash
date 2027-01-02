import type express from "express";
import type {
  ClusterSnapshot,
  NodeConfig,
  NodeModelInventory,
  StorageVendorFilter,
} from "../../shared/types.ts";
import { isValidEnergyVendorFilter } from "../../shared/energyAccounting.ts";
import { buildStorageOverview } from "../../shared/storage.ts";
import type { ModelRefreshResult } from "../collectors/modelCacheScanner.ts";

export interface StorageApiHandlerOptions {
  getNowMs?: () => number;
  getModelInventories?: () => ReadonlyMap<string, NodeModelInventory>;
  getConfigs?: () => NodeConfig[];
}

/**
 * Production Express route handler for `GET /api/storage`.
 * Always sets `Cache-Control: no-store`, validates optional `?vendor=all|nvidia|apple|amd`,
 * and derives `StorageOverviewResponse` live from the current `ClusterSnapshot` using request-time `now`.
 */
export function createStorageApiHandler(
  getSnapshot: () => ClusterSnapshot,
  optionsOrGetNowMs?: (() => number) | StorageApiHandlerOptions,
): express.RequestHandler {
  const opts: StorageApiHandlerOptions =
    typeof optionsOrGetNowMs === "function"
      ? { getNowMs: optionsOrGetNowMs }
      : (optionsOrGetNowMs ?? {});
  const getNowMs = opts.getNowMs ?? (() => Date.now());

  return (req, res) => {
    res.setHeader("Cache-Control", "no-store");
    const rawVendor = req.query.vendor;
    let vendor: StorageVendorFilter = "all";
    if (rawVendor !== undefined) {
      if (
        typeof rawVendor !== "string" ||
        !isValidEnergyVendorFilter(rawVendor.trim().toLowerCase())
      ) {
        res.status(400).json({
          error:
            "Invalid 'vendor' query parameter (expected all, nvidia, apple, or amd)",
        });
        return;
      }
      vendor = rawVendor.trim().toLowerCase() as StorageVendorFilter;
    }
    const snap = getSnapshot();
    res.json(
      buildStorageOverview(snap, {
        vendor,
        nowMs: getNowMs(),
        ...(opts.getModelInventories
          ? { modelInventories: opts.getModelInventories() }
          : {}),
        ...(opts.getConfigs ? { nodeConfigs: opts.getConfigs() } : {}),
      }),
    );
  };
}

/**
 * Production Express route handler for admin-only `POST /api/storage/refresh`.
 * Auth is enforced by the caller (`verifyMutationAuth`); this handler applies
 * cooldown rate-limiting (HTTP 429 + `Retry-After`) and triggers immediate
 * single-flight model cache rescans on opted-in online nodes.
 */
export function createStorageRefreshHandler(
  refreshFn: (nowMs?: number) => ModelRefreshResult,
  getNowMs: () => number = () => Date.now(),
): express.RequestHandler {
  return (_req, res) => {
    res.setHeader("Cache-Control", "no-store");
    const result = refreshFn(getNowMs());
    if (result.rateLimited) {
      const retryAfterSec = Math.max(
        1,
        Math.ceil((result.retryAfterMs ?? 10_000) / 1000),
      );
      res.setHeader("Retry-After", String(retryAfterSec));
      res.status(429).json({
        error: `Model cache refresh rate-limited; retry in ${retryAfterSec}s`,
        retryAfterMs: result.retryAfterMs ?? retryAfterSec * 1000,
      });
      return;
    }
    res.status(202).json({
      ok: true,
      triggeredNodes: result.triggeredNodes,
      skippedNodes: result.skippedNodes,
    });
  };
}
