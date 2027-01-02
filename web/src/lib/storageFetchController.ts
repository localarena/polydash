import type { StorageOverviewResponse } from '../../../shared/types.ts';
import type { GpuVendorFilter } from './vendorFilter.ts';

export interface StorageFetchInit {
  method?: 'GET' | 'POST';
  cache: 'no-store';
  credentials: 'same-origin';
  signal: AbortSignal;
}

export interface StorageFetchResponse {
  ok: boolean;
  status: number;
  headers?: { get(name: string): string | null };
  json(): Promise<unknown>;
}

export type StorageFetcher = (
  url: string,
  init: StorageFetchInit,
) => Promise<StorageFetchResponse>;

export interface StorageFetchState {
  url: string | null;
  data: StorageOverviewResponse | null;
  loading: boolean;
  refreshing: boolean;
  error: string | null;
}

export type StorageFetchOutcome =
  | { status: 'ok'; data: StorageOverviewResponse }
  | { status: 'unauthorized' }
  | { status: 'error'; error: string }
  | { status: 'aborted' };

export function buildStorageApiUrl(vendor: GpuVendorFilter): string {
  if (vendor === 'all') return '/api/storage';
  return `/api/storage?vendor=${encodeURIComponent(vendor)}`;
}

export function createInitialStorageFetchState(
  initialOverview: StorageOverviewResponse | null = null,
): StorageFetchState {
  const initialUrl = initialOverview
    ? buildStorageApiUrl(initialOverview.vendor)
    : null;
  return {
    url: initialUrl,
    data: initialOverview,
    loading: initialOverview === null,
    refreshing: false,
    error: null,
  };
}

function isAbortError(err: unknown): boolean {
  return (
    (err instanceof DOMException && err.name === 'AbortError') ||
    (err instanceof Error && err.name === 'AbortError')
  );
}

export interface StorageFetchControllerOptions {
  fetcher?: StorageFetcher;
  onStateChange: (
    updater: (prev: StorageFetchState) => StorageFetchState,
  ) => void;
  onUnauthorized: () => void;
}

export interface StorageFetchController {
  load(
    url: string,
    opts?: { background?: boolean },
  ): Promise<StorageFetchOutcome>;
  cancel(): void;
  dispose(): void;
  isActive(): boolean;
  isInFlight(): boolean;
  getGeneration(): number;
}

/**
 * React 19 StrictMode-safe, generation-guarded, abort-safe fetch controller for
 * `GET /api/storage`. Every async boundary — including `401 Unauthorized`,
 * non-OK error body parsing, success JSON parsing, and catch handlers — is
 * gated by controller identity, generation, active flag, and `signal.aborted`.
 */
export function createStorageFetchController(
  options: StorageFetchControllerOptions,
): StorageFetchController {
  const fetcher: StorageFetcher =
    options.fetcher ?? ((input, init) => fetch(input, init));

  let active = true;
  let generation = 0;
  let currentController: AbortController | null = null;

  const cancel = () => {
    generation += 1;
    if (currentController) {
      currentController.abort();
      currentController = null;
    }
  };

  const dispose = () => {
    active = false;
    cancel();
  };

  const load = async (
    url: string,
    opts?: { background?: boolean },
  ): Promise<StorageFetchOutcome> => {
    if (!active) return { status: 'aborted' };

    const background = opts?.background === true;

    if (currentController) {
      currentController.abort();
      currentController = null;
    }

    const controller = new AbortController();
    currentController = controller;
    const gen = ++generation;

    const isSuperseded = () =>
      !active ||
      gen !== generation ||
      controller.signal.aborted ||
      currentController !== controller;

    options.onStateChange((prev) => {
      const sameUrl = prev.url === url;
      return {
        url: sameUrl ? prev.url : null,
        data: sameUrl ? prev.data : null,
        loading: !sameUrl || prev.data === null,
        refreshing: sameUrl && prev.data !== null,
        error: background && sameUrl ? prev.error : null,
      };
    });

    try {
      const res = await fetcher(url, {
        cache: 'no-store',
        credentials: 'same-origin',
        signal: controller.signal,
      });

      if (isSuperseded()) {
        return { status: 'aborted' };
      }

      if (res.status === 401) {
        options.onStateChange((prev) => ({
          ...prev,
          loading: false,
          refreshing: false,
        }));
        options.onUnauthorized();
        return { status: 'unauthorized' };
      }

      if (!res.ok) {
        const errBody = (await res.json().catch(() => ({}))) as {
          error?: string;
        };
        if (isSuperseded()) {
          return { status: 'aborted' };
        }
        throw new Error(errBody.error || `HTTP ${res.status}`);
      }

      const json = (await res.json()) as StorageOverviewResponse;
      if (isSuperseded()) {
        return { status: 'aborted' };
      }

      options.onStateChange(() => ({
        url,
        data: json,
        loading: false,
        refreshing: false,
        error: null,
      }));
      return { status: 'ok', data: json };
    } catch (err) {
      if (isSuperseded() || isAbortError(err)) {
        return { status: 'aborted' };
      }
      const msg =
        err instanceof Error ? err.message : 'Failed to load storage overview';
      options.onStateChange((prev) => ({
        ...prev,
        loading: false,
        refreshing: false,
        error: msg,
      }));
      return { status: 'error', error: msg };
    } finally {
      if (currentController === controller) {
        currentController = null;
      }
    }
  };

  return {
    load,
    cancel,
    dispose,
    isActive: () => active,
    isInFlight: () => currentController !== null,
    getGeneration: () => generation,
  };
}

export interface StoragePollingSessionOptions
  extends StorageFetchControllerOptions {
  url: string;
  intervalMs: number;
  setIntervalFn?: (cb: () => void, ms: number) => unknown;
  clearIntervalFn?: (handle: unknown) => void;
}

export interface StoragePollingSession {
  initialLoad: Promise<StorageFetchOutcome>;
  refreshNow(): Promise<StorageFetchOutcome>;
  dispose(): void;
  isActive(): boolean;
  isInFlight(): boolean;
}

/**
 * Owns a single effect lifecycle for `StoragePage`: runs the initial fetch,
 * schedules periodic background refreshes, and cleans up both the timer and
 * any in-flight `AbortController` on unmount / vendor switch / StrictMode replay.
 */
export function startStoragePollingSession(
  options: StoragePollingSessionOptions,
): StoragePollingSession {
  const controller = createStorageFetchController({
    fetcher: options.fetcher,
    onStateChange: options.onStateChange,
    onUnauthorized: options.onUnauthorized,
  });

  const setIntervalImpl =
    options.setIntervalFn ?? ((cb, ms) => globalThis.setInterval(cb, ms));
  const clearIntervalImpl =
    options.clearIntervalFn ??
    ((handle) => globalThis.clearInterval(handle as ReturnType<typeof setInterval>));

  const initialLoad = controller.load(options.url, { background: false });
  const timerHandle = setIntervalImpl(() => {
    void controller.load(options.url, { background: true });
  }, options.intervalMs);

  let disposed = false;
  const dispose = () => {
    if (disposed) return;
    disposed = true;
    clearIntervalImpl(timerHandle);
    controller.dispose();
  };

  return {
    initialLoad,
    refreshNow: () => controller.load(options.url, { background: true }),
    dispose,
    isActive: () => controller.isActive(),
    isInFlight: () => controller.isInFlight(),
  };
}

// ---------------------------------------------------------------------------
// Admin-aware Rescan Caches controller (POST /api/storage/refresh)
// ---------------------------------------------------------------------------

export interface ModelCacheRefreshNotice {
  tone: 'success' | 'info' | 'warning' | 'danger';
  message: string;
  retryAfterSec?: number;
}

export interface ModelCacheRefreshState {
  refreshing: boolean;
  notice: ModelCacheRefreshNotice | null;
}

export type ModelCacheRefreshOutcome =
  | { status: 'ok'; triggeredNodes: number; skippedNodes: number; message: string }
  | { status: 'unauthorized'; message: string }
  | { status: 'forbidden'; message: string }
  | { status: 'rate-limited'; retryAfterSec: number; message: string }
  | { status: 'error'; message: string }
  | { status: 'aborted' };

export interface ModelCacheRefreshControllerOptions {
  fetcher?: StorageFetcher;
  onStateChange: (
    updater: (prev: ModelCacheRefreshState) => ModelCacheRefreshState,
  ) => void;
  onTriggered?: () => void;
}

export interface ModelCacheRefreshController {
  trigger(): Promise<ModelCacheRefreshOutcome>;
  clearNotice(): void;
  cancel(): void;
  dispose(): void;
  isActive(): boolean;
  isInFlight(): boolean;
}

export function createInitialModelCacheRefreshState(): ModelCacheRefreshState {
  return {
    refreshing: false,
    notice: null,
  };
}

/**
 * React 19 StrictMode-safe, generation-guarded, abort-safe trigger for
 * `POST /api/storage/refresh`. Gracefully handles `200`/`202` success,
 * `401`/`403` read-only or demo restrictions, and `429` cooldown without
 * crashing or discarding existing `/api/storage` overview data.
 */
export function createModelCacheRefreshController(
  options: ModelCacheRefreshControllerOptions,
): ModelCacheRefreshController {
  const fetcher: StorageFetcher =
    options.fetcher ?? ((input, init) => fetch(input, init));

  let active = true;
  let generation = 0;
  let currentController: AbortController | null = null;

  const cancel = () => {
    generation += 1;
    if (currentController) {
      currentController.abort();
      currentController = null;
    }
  };

  const dispose = () => {
    active = false;
    cancel();
  };

  const clearNotice = () => {
    if (!active) return;
    options.onStateChange((prev) => ({ ...prev, notice: null }));
  };

  const trigger = async (): Promise<ModelCacheRefreshOutcome> => {
    if (!active) return { status: 'aborted' };

    if (currentController) {
      currentController.abort();
      currentController = null;
    }

    const controller = new AbortController();
    currentController = controller;
    const gen = ++generation;

    const isSuperseded = () =>
      !active ||
      gen !== generation ||
      controller.signal.aborted ||
      currentController !== controller;

    options.onStateChange((prev) => ({
      ...prev,
      refreshing: true,
    }));

    try {
      const res = await fetcher('/api/storage/refresh', {
        method: 'POST',
        cache: 'no-store',
        credentials: 'same-origin',
        signal: controller.signal,
      });

      if (isSuperseded()) {
        return { status: 'aborted' };
      }

      const body = (await res.json().catch(() => ({}))) as {
        ok?: boolean;
        error?: string;
        triggeredNodes?: string[] | number;
        skippedNodes?: string[] | number;
        retryAfterMs?: number;
      };

      if (isSuperseded()) {
        return { status: 'aborted' };
      }

      if (res.status === 401) {
        const message =
          body.error ||
          'Admin authentication required to rescan model caches (read-only view).';
        options.onStateChange(() => ({
          refreshing: false,
          notice: { tone: 'warning', message },
        }));
        return { status: 'unauthorized', message };
      }

      if (res.status === 403) {
        const message =
          body.error ||
          'Model cache rescan requires admin permissions (read-only or demo mode).';
        options.onStateChange(() => ({
          refreshing: false,
          notice: { tone: 'info', message },
        }));
        return { status: 'forbidden', message };
      }

      if (res.status === 429) {
        const headerVal = res.headers?.get('retry-after');
        const parsedHeader = headerVal ? Number.parseInt(headerVal, 10) : NaN;
        const retryAfterSec =
          Number.isFinite(parsedHeader) && parsedHeader > 0
            ? parsedHeader
            : typeof body.retryAfterMs === 'number' &&
                Number.isFinite(body.retryAfterMs) &&
                body.retryAfterMs > 0
              ? Math.max(1, Math.ceil(body.retryAfterMs / 1000))
              : 10;
        const message =
          body.error ||
          `Rescan cooldown active — retry in ${retryAfterSec}s.`;
        options.onStateChange(() => ({
          refreshing: false,
          notice: { tone: 'warning', message, retryAfterSec },
        }));
        return { status: 'rate-limited', retryAfterSec, message };
      }

      if (!res.ok) {
        const message = body.error || `Rescan failed (HTTP ${res.status}).`;
        options.onStateChange(() => ({
          refreshing: false,
          notice: { tone: 'danger', message },
        }));
        return { status: 'error', message };
      }

      const triggeredNodes = Array.isArray(body.triggeredNodes)
        ? body.triggeredNodes.length
        : typeof body.triggeredNodes === 'number' &&
            Number.isFinite(body.triggeredNodes)
          ? body.triggeredNodes
          : 0;
      const skippedNodes = Array.isArray(body.skippedNodes)
        ? body.skippedNodes.length
        : typeof body.skippedNodes === 'number' &&
            Number.isFinite(body.skippedNodes)
          ? body.skippedNodes
          : 0;

      const message =
        triggeredNodes > 0
          ? `Rescan started on ${triggeredNodes} ${triggeredNodes === 1 ? 'node' : 'nodes'}${skippedNodes > 0 ? ` (${skippedNodes} skipped)` : ''}.`
          : 'No opted-in online nodes needed rescanning.';

      options.onStateChange(() => ({
        refreshing: false,
        notice: { tone: 'success', message },
      }));
      options.onTriggered?.();
      return { status: 'ok', triggeredNodes, skippedNodes, message };
    } catch (err) {
      if (isSuperseded() || isAbortError(err)) {
        return { status: 'aborted' };
      }
      const message =
        err instanceof Error ? err.message : 'Failed to trigger cache rescan.';
      options.onStateChange(() => ({
        refreshing: false,
        notice: { tone: 'danger', message },
      }));
      return { status: 'error', message };
    } finally {
      if (currentController === controller) {
        currentController = null;
      }
    }
  };

  return {
    trigger,
    clearNotice,
    cancel,
    dispose,
    isActive: () => active,
    isInFlight: () => currentController !== null,
  };
}
