import type { StorageOverviewResponse } from '../../../shared/types.ts';
import type { GpuVendorFilter } from './vendorFilter.ts';

export interface StorageFetchInit {
  cache: 'no-store';
  credentials: 'same-origin';
  signal: AbortSignal;
}

export interface StorageFetchResponse {
  ok: boolean;
  status: number;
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
