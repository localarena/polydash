import type express from "express";
import type { ClusterSnapshot, StorageVendorFilter } from "../../shared/types.ts";
import { isValidEnergyVendorFilter } from "../../shared/energyAccounting.ts";
import { buildStorageOverview } from "../../shared/storage.ts";

/**
 * Production Express route handler for `GET /api/storage`.
 * Always sets `Cache-Control: no-store`, validates optional `?vendor=all|nvidia|apple|amd`,
 * and derives `StorageOverviewResponse` live from the current `ClusterSnapshot` using request-time `now`.
 */
export function createStorageApiHandler(
  getSnapshot: () => ClusterSnapshot,
  getNowMs: () => number = () => Date.now(),
): express.RequestHandler {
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
    res.json(buildStorageOverview(snap, { vendor, nowMs: getNowMs() }));
  };
}
