import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import {
  getNodeStaleThresholdMs,
  NODE_HISTORY_CURSOR_HEADER,
  NODE_STALE_MS,
  type AuthRole,
  type AuthSessionResponse,
  type AuthStatusResponse,
  type AuthWsTicketResponse,
  type ClusterSnapshot,
  type HistoryPoint,
  type NodeHistoryResponse,
  type NodeSnapshot,
} from '@shared/types';
import { isValidClusterSnapshot } from '@shared/wsDelta';
import {
  applyHttpSnapshot,
  applyWsMessage,
  buildClusterWsUrl,
  createInitialClusterStreamState,
  resetWsConnectionState,
  type ClusterStreamState,
  type ClusterStreamTransition,
} from './wsClientState';
import {
  filterSnapshotByVendor,
  getAvailableVendors,
  parseGpuVendorFilter,
  type AvailableVendorInfo,
  type GpuVendorFilter,
} from './vendorFilter';

export { NODE_STALE_MS };
export type { AvailableVendorInfo, GpuVendorFilter };

const VENDOR_FILTER_STORAGE_KEY = 'polydash-vendor-filter';

function readInitialVendorFilter(): GpuVendorFilter {
  try {
    const fromUrl = parseGpuVendorFilter(
      new URLSearchParams(window.location.search).get('vendor'),
    );
    if (fromUrl) return fromUrl;
  } catch {
    // ignore URL access errors
  }
  try {
    const fromSession = parseGpuVendorFilter(
      window.sessionStorage.getItem(VENDOR_FILTER_STORAGE_KEY),
    );
    if (fromSession) return fromSession;
  } catch {
    // ignore sessionStorage errors
  }
  return 'all';
}

function syncVendorToUrl(next: GpuVendorFilter): void {
  try {
    const url = new URL(window.location.href);
    if (next === 'all') {
      url.searchParams.delete('vendor');
    } else {
      url.searchParams.set('vendor', next);
    }
    const nextHref = `${url.pathname}${url.search}${url.hash}`;
    const curHref = `${window.location.pathname}${window.location.search}${window.location.hash}`;
    if (nextHref !== curHref) {
      window.history.replaceState(window.history.state, '', nextHref);
    }
  } catch {
    // ignore history errors
  }
}

function syncVendorToSessionStorage(next: GpuVendorFilter): void {
  try {
    if (next === 'all') {
      window.sessionStorage.removeItem(VENDOR_FILTER_STORAGE_KEY);
    } else {
      window.sessionStorage.setItem(VENDOR_FILTER_STORAGE_KEY, next);
    }
  } catch {
    // ignore storage errors
  }
}

export type ConnectionState = 'connecting' | 'live' | 'reconnecting' | 'offline';

export function getNodeObservedAt(node: NodeSnapshot): number | null {
  const observed = node.observedAt;
  if (typeof observed === 'number' && Number.isFinite(observed) && observed > 0) {
    return observed;
  }
  const seen = node.lastSeenTs;
  if (typeof seen === 'number' && Number.isFinite(seen) && seen > 0) {
    return seen;
  }
  return null;
}

export function isNodeInitializing(node: NodeSnapshot): boolean {
  if (node.initializing === true) return true;
  const observedAt = getNodeObservedAt(node);
  if (observedAt !== null) return false;
  if (node.status === 'online' || node.status === 'degraded' || node.status === 'sleeping') {
    return false;
  }
  const err = (node.error ?? '').trim();
  return err.length === 0 || /^initializing\b/i.test(err);
}

export function isNodeStale(
  node: NodeSnapshot,
  nowMs: number = Date.now(),
  pollIntervalMs: number = 2500,
): boolean {
  if (isNodeInitializing(node)) return false;
  if (node.stale === true) return true;
  const observedAt = getNodeObservedAt(node);
  if (observedAt === null) return false;
  const thresholdMs = Math.max(NODE_STALE_MS, getNodeStaleThresholdMs(pollIntervalMs));
  return nowMs - observedAt > thresholdMs;
}

export function isNodeFreshOnline(
  node: NodeSnapshot,
  nowMs: number = Date.now(),
  pollIntervalMs: number = 2500,
): boolean {
  return (
    node.status === 'online' &&
    !isNodeInitializing(node) &&
    !isNodeStale(node, nowMs, pollIntervalMs)
  );
}

function isValidAuthStatus(data: unknown): data is AuthStatusResponse {
  if (!data || typeof data !== 'object') return false;
  const d = data as Record<string, unknown>;
  return (
    typeof d.authReadRequired === 'boolean' &&
    typeof d.authenticated === 'boolean' &&
    (d.role === 'none' || d.role === 'read' || d.role === 'admin') &&
    typeof d.adminEnabled === 'boolean' &&
    typeof d.hasReadToken === 'boolean'
  );
}

const HTTP_SNAPSHOT_TIMEOUT_MS = 12_000;

export interface SignInResult {
  ok: boolean;
  role?: Exclude<AuthRole, 'none'>;
  error?: string;
}

interface ClusterContextValue {
  snapshot: ClusterSnapshot | null;
  rawSnapshot: ClusterSnapshot | null;
  vendorFilter: GpuVendorFilter;
  setVendorFilter: (next: GpuVendorFilter) => void;
  availableVendors: AvailableVendorInfo[];
  connection: ConnectionState;
  lastReceivedAt: number | null;
  isStale: boolean;
  nowTick: number;
  error: string | null;
  authStatus: AuthStatusResponse | null;
  authLoading: boolean;
  authRequired: boolean;
  authGeneration: number;
  checkAuthStatus: () => Promise<AuthStatusResponse | null>;
  signInWithToken: (token: string) => Promise<SignInResult>;
  signOut: () => Promise<void>;
  handleUnauthorized: () => void;
  refreshNow: () => Promise<void>;
  getNodeById: (id: string) => NodeSnapshot | undefined;
  isNodeStale: (node: NodeSnapshot) => boolean;
  isNodeFreshOnline: (node: NodeSnapshot) => boolean;
}

const ClusterContext = createContext<ClusterContextValue>({
  snapshot: null,
  rawSnapshot: null,
  vendorFilter: 'all',
  setVendorFilter: () => {},
  availableVendors: [],
  connection: 'connecting',
  lastReceivedAt: null,
  isStale: false,
  nowTick: Date.now(),
  error: null,
  authStatus: null,
  authLoading: true,
  authRequired: false,
  authGeneration: 0,
  checkAuthStatus: async () => null,
  signInWithToken: async () => ({ ok: false, error: 'Not initialized' }),
  signOut: async () => {},
  handleUnauthorized: () => {},
  refreshNow: async () => {},
  getNodeById: () => undefined,
  isNodeStale: (node) => isNodeStale(node),
  isNodeFreshOnline: (node) => isNodeFreshOnline(node),
});

function buildWsUrl(ticket?: string): string {
  return buildClusterWsUrl(window.location, { ticket });
}

function isAbortError(err: unknown): boolean {
  return (
    (err instanceof DOMException && err.name === 'AbortError') ||
    (err instanceof Error && err.name === 'AbortError')
  );
}

export function ClusterProvider({ children }: { children: React.ReactNode }) {
  const [rawSnapshot, setRawSnapshot] = useState<ClusterSnapshot | null>(null);
  const [vendorFilter, setVendorFilterState] = useState<GpuVendorFilter>(
    readInitialVendorFilter,
  );
  const [connection, setConnection] = useState<ConnectionState>('connecting');
  const [lastReceivedAt, setLastReceivedAt] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [nowTick, setNowTick] = useState<number>(() => Date.now());
  const [authStatus, setAuthStatus] = useState<AuthStatusResponse | null>(null);
  const [authLoading, setAuthLoading] = useState<boolean>(true);
  const [authGeneration, setAuthGeneration] = useState<number>(0);

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);
  const retryAttemptRef = useRef<number>(0);
  const wsAttemptIdRef = useRef<number>(0);
  const mountedRef = useRef<boolean>(true);
  const httpAbortRef = useRef<AbortController | null>(null);
  const httpInFlightRef = useRef<boolean>(false);
  const streamStateRef = useRef<ClusterStreamState>(
    createInitialClusterStreamState(),
  );
  const wsOpenedAtRef = useRef<number>(0);
  const authStatusRef = useRef<AuthStatusResponse | null>(null);
  const authCheckInFlightRef = useRef<Promise<AuthStatusResponse | null> | null>(null);
  const signInInFlightRef = useRef<boolean>(false);

  const authRequired = Boolean(
    authStatus?.authReadRequired && !authStatus.authenticated,
  );
  const authRequiredRef = useRef<boolean>(authRequired);
  authRequiredRef.current = authRequired;

  const commitTransition = useCallback((transition: ClusterStreamTransition) => {
    streamStateRef.current = transition.state;
    if (transition.visibleChanged) {
      setRawSnapshot(transition.state.visibleSnapshot);
      if (transition.accepted) {
        setError(null);
      }
    }
    if (transition.freshnessAdvanced) {
      setLastReceivedAt(transition.state.lastReceivedAt);
    }
    if (transition.promoteLive) {
      retryAttemptRef.current = 0;
      setConnection('live');
    }
  }, []);

  const stopRealtime = useCallback(() => {
    wsAttemptIdRef.current += 1;
    if (reconnectTimerRef.current !== null) {
      window.clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    if (httpAbortRef.current) {
      httpAbortRef.current.abort();
      httpAbortRef.current = null;
      httpInFlightRef.current = false;
    }
    const ws = wsRef.current;
    wsRef.current = null;
    wsOpenedAtRef.current = 0;
    streamStateRef.current = resetWsConnectionState(streamStateRef.current);
    if (ws) {
      try {
        ws.close();
      } catch {
        // ignore close errors
      }
    }
  }, []);

  const checkAuthStatus = useCallback(
    async (options?: { fresh?: boolean }): Promise<AuthStatusResponse | null> => {
      if (!options?.fresh && authCheckInFlightRef.current) {
        return authCheckInFlightRef.current;
      }
      let req: Promise<AuthStatusResponse | null> | null = null;
      req = (async () => {
        try {
          const res = await fetch('/api/auth/status', {
            cache: 'no-store',
            credentials: 'same-origin',
          });
          if (!res.ok) return null;
          const raw: unknown = await res.json();
          if (!mountedRef.current || !isValidAuthStatus(raw)) return null;
          authStatusRef.current = raw;
          setAuthStatus(raw);
          if (raw.authReadRequired && !raw.authenticated) {
            stopRealtime();
            streamStateRef.current = createInitialClusterStreamState();
            setRawSnapshot(null);
            setLastReceivedAt(null);
            setConnection('offline');
            setError(null);
          }
          return raw;
        } catch {
          return null;
        } finally {
          if (mountedRef.current) {
            setAuthLoading(false);
          }
          if (authCheckInFlightRef.current === req) {
            authCheckInFlightRef.current = null;
          }
        }
      })();
      authCheckInFlightRef.current = req;
      return req;
    },
    [stopRealtime],
  );

  const handleUnauthorized = useCallback(() => {
    stopRealtime();
    streamStateRef.current = createInitialClusterStreamState();
    setRawSnapshot(null);
    setLastReceivedAt(null);
    setConnection('offline');
    setError(null);
    // Optimistically mark unauthenticated if read auth was required so UI flips immediately
    setAuthStatus((prev) => {
      const next: AuthStatusResponse = prev
        ? { ...prev, authReadRequired: true, authenticated: false, role: 'none' }
        : {
            authReadRequired: true,
            authenticated: false,
            role: 'none',
            adminEnabled: true,
            hasReadToken: false,
          };
      authStatusRef.current = next;
      return next;
    });
    void checkAuthStatus({ fresh: true });
  }, [stopRealtime, checkAuthStatus]);

  const signInWithToken = useCallback(
    async (token: string): Promise<SignInResult> => {
      signInInFlightRef.current = true;
      try {
        const res = await fetch('/api/auth/session', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          credentials: 'same-origin',
          body: JSON.stringify({ token }),
        });
        const body = (await res.json().catch(() => ({}))) as Partial<AuthSessionResponse> & {
          error?: string;
        };
        if (!res.ok) {
          return {
            ok: false,
            error:
              body.error ||
              (res.status === 401
                ? 'Invalid access token.'
                : res.status === 503
                  ? 'Authentication is not configured on this server.'
                  : `Sign in failed (HTTP ${res.status}).`),
          };
        }

        // Refresh canonical status from server, then bump generation so snapshot/WS/history reload
        const updated = await checkAuthStatus({ fresh: true });
        if (mountedRef.current) {
          streamStateRef.current = createInitialClusterStreamState();
          retryAttemptRef.current = 0;
          setError(null);
          setConnection('connecting');
          setAuthGeneration((g) => g + 1);
        }
        const role =
          body.role === 'admin' || body.role === 'read'
            ? body.role
            : updated?.role === 'admin' || updated?.role === 'read'
              ? updated.role
              : undefined;
        return { ok: true, role };
      } catch (err) {
        return {
          ok: false,
          error: err instanceof Error ? err.message : 'Unable to reach server.',
        };
      } finally {
        signInInFlightRef.current = false;
      }
    },
    [checkAuthStatus],
  );

  const signOut = useCallback(async () => {
    stopRealtime();
    try {
      await fetch('/api/auth/logout', {
        method: 'POST',
        credentials: 'same-origin',
      });
    } catch {
      // Proceed to refresh auth status even if logout request failed
    }
    if (!mountedRef.current) return;
    streamStateRef.current = createInitialClusterStreamState();
    retryAttemptRef.current = 0;
    setRawSnapshot(null);
    setLastReceivedAt(null);
    setError(null);
    await checkAuthStatus({ fresh: true });
    if (mountedRef.current) {
      setAuthGeneration((g) => g + 1);
    }
  }, [stopRealtime, checkAuthStatus]);

  // Initial auth probe on startup
  useEffect(() => {
    mountedRef.current = true;
    void checkAuthStatus();
    return () => {
      mountedRef.current = false;
    };
  }, [checkAuthStatus]);

  const fetchSnapshotHttp = useCallback(
    async (options?: { force?: boolean }) => {
      if (authRequiredRef.current) return;

      const force = options?.force === true;
      // Single-flight for background fallback polling: never abort a slow in-flight request every 2.5s
      if (httpInFlightRef.current) {
        if (!force) return;
        if (httpAbortRef.current) {
          httpAbortRef.current.abort();
        }
      }

      const controller = new AbortController();
      httpAbortRef.current = controller;
      httpInFlightRef.current = true;
      let timedOut = false;
      const timeoutId = window.setTimeout(() => {
        timedOut = true;
        controller.abort();
      }, HTTP_SNAPSHOT_TIMEOUT_MS);

      try {
        const res = await fetch('/api/snapshot', {
          cache: 'no-store',
          credentials: 'same-origin',
          signal: controller.signal,
        });
        if (res.status === 401) {
          if (mountedRef.current) {
            handleUnauthorized();
          }
          return;
        }
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        const raw: unknown = await res.json();
        if (
          !mountedRef.current ||
          httpAbortRef.current !== controller ||
          controller.signal.aborted
        ) {
          return;
        }
        if (!isValidClusterSnapshot(raw)) {
          throw new Error('Invalid snapshot payload');
        }
        const transition = applyHttpSnapshot(
          streamStateRef.current,
          raw,
          Date.now(),
        );
        commitTransition(transition);
      } catch (err) {
        if (!mountedRef.current) return;
        if (timedOut) {
          setError('Snapshot request timed out');
          return;
        }
        if (controller.signal.aborted || isAbortError(err)) {
          return;
        }
        setError(err instanceof Error ? err.message : 'Failed to fetch snapshot');
      } finally {
        window.clearTimeout(timeoutId);
        if (httpAbortRef.current === controller) {
          httpAbortRef.current = null;
          httpInFlightRef.current = false;
        }
      }
    },
    [commitTransition, handleUnauthorized],
  );

  const refreshNow = useCallback(
    () => fetchSnapshotHttp({ force: true }),
    [fetchSnapshotHttp],
  );

  const authReadRequiredFlag = authStatus?.authReadRequired === true;

  // Start HTTP snapshot + WS stream once auth check completes and access is permitted
  useEffect(() => {
    if (authLoading || authRequired) {
      stopRealtime();
      return;
    }

    mountedRef.current = true;

    // Kick off immediate HTTP fetch so first paint is instant even while WS handshakes
    void fetchSnapshotHttp({ force: true });

    const clearReconnectTimer = () => {
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
    };

    const scheduleReconnect = () => {
      if (!mountedRef.current || authRequiredRef.current) return;
      retryAttemptRef.current += 1;
      setConnection(retryAttemptRef.current > 3 ? 'offline' : 'reconnecting');
      const delay = Math.min(
        10_000,
        800 * Math.pow(1.6, Math.min(retryAttemptRef.current, 6)),
      );
      clearReconnectTimer();
      reconnectTimerRef.current = window.setTimeout(() => {
        void connect();
      }, delay);
    };

    const requestWsTicket = async (): Promise<
      { ok: true; ticket: string } | { ok: false; unauthorized: boolean }
    > => {
      try {
        const res = await fetch('/api/auth/ws-ticket', {
          method: 'POST',
          cache: 'no-store',
          credentials: 'same-origin',
        });
        if (res.status === 401 || res.status === 403) {
          return { ok: false, unauthorized: true };
        }
        if (!res.ok) {
          return { ok: false, unauthorized: false };
        }
        const body = (await res.json()) as Partial<AuthWsTicketResponse>;
        if (typeof body.ticket !== 'string' || !body.ticket.trim()) {
          return { ok: false, unauthorized: false };
        }
        return { ok: true, ticket: body.ticket.trim() };
      } catch {
        return { ok: false, unauthorized: false };
      }
    };

    const connect = async () => {
      if (!mountedRef.current || authRequiredRef.current) return;
      clearReconnectTimer();
      if (
        wsRef.current &&
        (wsRef.current.readyState === WebSocket.CONNECTING ||
          wsRef.current.readyState === WebSocket.OPEN)
      ) {
        return;
      }

      const attemptId = ++wsAttemptIdRef.current;
      let wsUrl = buildWsUrl();

      // When read auth is required, ALWAYS mint a fresh single-use short-lived ticket
      // before opening /ws (both on initial connect and on every reconnect).
      if (authReadRequiredFlag) {
        const ticketRes = await requestWsTicket();
        if (
          !mountedRef.current ||
          authRequiredRef.current ||
          wsAttemptIdRef.current !== attemptId
        ) {
          return;
        }
        if (!ticketRes.ok) {
          if (ticketRes.unauthorized) {
            handleUnauthorized();
            return;
          }
          scheduleReconnect();
          return;
        }
        wsUrl = buildWsUrl(ticketRes.ticket);
      }

      if (
        !mountedRef.current ||
        authRequiredRef.current ||
        wsAttemptIdRef.current !== attemptId
      ) {
        return;
      }

      streamStateRef.current = resetWsConnectionState(streamStateRef.current);
      wsOpenedAtRef.current = 0;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        if (!mountedRef.current || wsRef.current !== ws) {
          ws.close();
          return;
        }
        // NEVER mark "live" on ws.onopen — stay connecting/reconnecting until
        // a complete, validated, non-older snapshot frame is accepted.
        wsOpenedAtRef.current = Date.now();
      };

      ws.onmessage = (evt) => {
        if (!mountedRef.current || wsRef.current !== ws) return;
        try {
          const parsed: unknown = JSON.parse(String(evt.data));
          if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
            return;
          }
          const msgType = (parsed as { type?: unknown }).type;
          if (msgType === 'ping') {
            if (ws.readyState === WebSocket.OPEN) {
              ws.send(JSON.stringify({ type: 'pong', ts: Date.now() }));
            }
            return;
          }
          const transition = applyWsMessage(
            streamStateRef.current,
            parsed,
            Date.now(),
          );
          commitTransition(transition);
          if (transition.resyncMessage && ws.readyState === WebSocket.OPEN) {
            try {
              ws.send(JSON.stringify(transition.resyncMessage));
            } catch {
              // socket error/close will trigger reconnect fallback
            }
          }
        } catch {
          // ignore malformed frames (never advance freshness)
        }
      };

      ws.onerror = () => {
        if (!mountedRef.current || wsRef.current !== ws) return;
        // close event will handle reconnect
      };

      ws.onclose = (evt) => {
        if (!mountedRef.current || wsRef.current !== ws) return;
        wsRef.current = null;
        wsOpenedAtRef.current = 0;
        streamStateRef.current = resetWsConnectionState(streamStateRef.current);
        if (evt.code === 4001) {
          if (!signInInFlightRef.current) {
            handleUnauthorized();
          }
          return;
        }
        if (authRequiredRef.current) return;
        scheduleReconnect();
      };
    };

    void connect();

    // Freshness ticker every 2.5s + single-flight HTTP fallback & reconnect if WS is down
    // or accepted snapshot data stops advancing (pings/activity/rejected frames never suppress fallback).
    const ticker = window.setInterval(() => {
      if (authRequiredRef.current) return;
      const now = Date.now();
      setNowTick(now);
      const ws = wsRef.current;
      const streamState = streamStateRef.current;
      const thresholdMs = Math.max(10_000, streamState.pollIntervalMs * 3.5);

      if (!ws || ws.readyState !== WebSocket.OPEN) {
        void fetchSnapshotHttp();
        return;
      }

      const lastWsProgressAt =
        streamState.lastWsSnapshotAt > 0
          ? streamState.lastWsSnapshotAt
          : wsOpenedAtRef.current;
      const wsSnapshotStalled =
        lastWsProgressAt > 0 && now - lastWsProgressAt > thresholdMs;

      if (wsSnapshotStalled) {
        // Socket is open (even if pings/activity/rejected frames arrived) but accepted
        // snapshot progress stalled past threshold: trigger HTTP fallback + recycle WS.
        void fetchSnapshotHttp();
        wsRef.current = null;
        wsOpenedAtRef.current = 0;
        streamStateRef.current = resetWsConnectionState(streamStateRef.current);
        try {
          ws.close();
        } catch {
          // ignore close errors
        }
        setConnection('reconnecting');
        void connect();
      } else if (
        !streamState.wsHasValidSnapshot ||
        (streamState.lastAcceptedSnapshotAt > 0 &&
          now - streamState.lastAcceptedSnapshotAt > thresholdMs)
      ) {
        // Socket opened without an accepted snapshot yet (or overall accepted snapshot is stale):
        // keep single-flight HTTP fallback active.
        void fetchSnapshotHttp();
      }
    }, 2500);

    return () => {
      window.clearInterval(ticker);
      stopRealtime();
    };
  }, [
    authLoading,
    authRequired,
    authReadRequiredFlag,
    authGeneration,
    fetchSnapshotHttp,
    commitTransition,
    handleUnauthorized,
    stopRealtime,
  ]);

  const setVendorFilter = useCallback((next: GpuVendorFilter) => {
    setVendorFilterState(next);
    syncVendorToSessionStorage(next);
    syncVendorToUrl(next);
  }, []);

  // Keep URL and browser history navigation synchronized with active GPU vendor filter
  useEffect(() => {
    // If restored from sessionStorage without a URL param, sync URL cleanly
    if (vendorFilter !== 'all') {
      syncVendorToUrl(vendorFilter);
    }
    const onPopState = () => {
      try {
        const fromUrl = parseGpuVendorFilter(
          new URLSearchParams(window.location.search).get('vendor'),
        );
        const next: GpuVendorFilter = fromUrl ?? 'all';
        setVendorFilterState(next);
        syncVendorToSessionStorage(next);
      } catch {
        // ignore
      }
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const availableVendors = useMemo<AvailableVendorInfo[]>(
    () => getAvailableVendors(rawSnapshot?.nodes ?? []),
    [rawSnapshot],
  );

  const snapshot = useMemo<ClusterSnapshot | null>(
    () => (rawSnapshot ? filterSnapshotByVendor(rawSnapshot, vendorFilter) : null),
    [rawSnapshot, vendorFilter],
  );

  const pollIntervalMs = rawSnapshot?.pollIntervalMs ?? 2500;
  const staleThresholdMs = Math.max(10_000, pollIntervalMs * 3.5);
  const isStale =
    lastReceivedAt !== null && nowTick - lastReceivedAt > staleThresholdMs;

  const nodeMap = useMemo(() => {
    const map = new Map<string, NodeSnapshot>();
    if (snapshot) {
      for (const n of snapshot.nodes) {
        map.set(n.id, n);
      }
    }
    return map;
  }, [snapshot]);

  const rawNodeMap = useMemo(() => {
    const map = new Map<string, NodeSnapshot>();
    if (rawSnapshot) {
      for (const n of rawSnapshot.nodes) {
        map.set(n.id, n);
      }
    }
    return map;
  }, [rawSnapshot]);

  const getNodeById = useCallback(
    (id: string) => nodeMap.get(id) ?? rawNodeMap.get(id),
    [nodeMap, rawNodeMap],
  );

  const checkNodeStale = useCallback(
    (node: NodeSnapshot) => isNodeStale(node, nowTick, pollIntervalMs),
    [nowTick, pollIntervalMs],
  );

  const checkNodeFreshOnline = useCallback(
    (node: NodeSnapshot) => isNodeFreshOnline(node, nowTick, pollIntervalMs),
    [nowTick, pollIntervalMs],
  );

  const value = useMemo<ClusterContextValue>(
    () => ({
      snapshot,
      rawSnapshot,
      vendorFilter,
      setVendorFilter,
      availableVendors,
      connection,
      lastReceivedAt,
      isStale,
      nowTick,
      error,
      authStatus,
      authLoading,
      authRequired,
      authGeneration,
      checkAuthStatus,
      signInWithToken,
      signOut,
      handleUnauthorized,
      refreshNow,
      getNodeById,
      isNodeStale: checkNodeStale,
      isNodeFreshOnline: checkNodeFreshOnline,
    }),
    [
      snapshot,
      rawSnapshot,
      vendorFilter,
      setVendorFilter,
      availableVendors,
      connection,
      lastReceivedAt,
      isStale,
      nowTick,
      error,
      authStatus,
      authLoading,
      authRequired,
      authGeneration,
      checkAuthStatus,
      signInWithToken,
      signOut,
      handleUnauthorized,
      refreshNow,
      getNodeById,
      checkNodeStale,
      checkNodeFreshOnline,
    ],
  );

  return <ClusterContext.Provider value={value}>{children}</ClusterContext.Provider>;
}

export function useClusterData() {
  return useContext(ClusterContext);
}

interface NodeHistoryState {
  key: string;
  points: HistoryPoint[];
  loading: boolean;
  error: string | null;
}

/** One range as last loaded, with the server's cursor for fetching only what follows. */
interface HeldHistory {
  points: HistoryPoint[];
  cursor: string | null;
}

/**
 * Loads full server-persisted history (2h or 24h) for a specific node, fetches only
 * what is new on each refresh, and seamlessly appends live incoming points
 * from NodeSnapshot.recentHistory.
 * Strictly keyed by (nodeId, range) with AbortController cancellation so
 * stale responses or cached points from another node can never leak across switches.
 */
export function useNodeHistory(
  nodeId: string,
  range: '2h' | '24h',
  livePoints: HistoryPoint[] | undefined,
) {
  const { authRequired, authGeneration, handleUnauthorized } = useClusterData();
  const key = `${nodeId}::${range}`;
  const [state, setState] = useState<NodeHistoryState>({
    key,
    points: [],
    loading: true,
    error: null,
  });
  const heldRef = useRef(new Map<'2h' | '24h', HeldHistory>());
  const liveCount = livePoints?.length ?? 0;
  const liveCountRef = useRef(liveCount);

  useEffect(() => {
    const held = heldRef.current;
    return () => held.clear();
  }, [nodeId, authRequired, authGeneration]);

  // The live series shrinks when the server starts a node's history over (removed or retargeted).
  useEffect(() => {
    if (liveCount < liveCountRef.current) heldRef.current.clear();
    liveCountRef.current = liveCount;
  }, [liveCount]);

  useEffect(() => {
    if (authRequired) return;

    let active = true;
    let currentController: AbortController | null = null;

    // Immediately switch state to the new (nodeId, range), showing what is already held
    const shown = heldRef.current.get(range);
    setState({
      key,
      points: shown?.points ?? [],
      loading: !shown,
      error: null,
    });

    const load = async () => {
      if (currentController) {
        currentController.abort();
      }
      const controller = new AbortController();
      currentController = controller;
      const held = heldRef.current.get(range);

      try {
        const res = await fetch(
          `/api/nodes/${encodeURIComponent(nodeId)}/history?range=${range}${
            held?.cursor ? `&since=${held.cursor}` : ''
          }`,
          {
            cache: 'no-store',
            credentials: 'same-origin',
            signal: controller.signal,
          },
        );
        if (res.status === 401) {
          if (active) {
            handleUnauthorized();
          }
          return;
        }
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const json = (await res.json()) as NodeHistoryResponse;
        if (!active || controller.signal.aborted) return;
        if (json.nodeId && json.nodeId !== nodeId) return;
        if (json.range && json.range !== range) return;
        const received = Array.isArray(json.points) ? json.points : [];
        // The cursor is the second newest held point; the newest one is always sent again.
        const nextPoints =
          held && json.keep
            ? [...held.points.slice(-1 - json.keep, -1), ...received]
            : received;
        heldRef.current.set(range, {
          points: nextPoints,
          cursor: res.headers.get(NODE_HISTORY_CURSOR_HEADER),
        });
        setState({
          key,
          points: nextPoints,
          loading: false,
          error: null,
        });
      } catch (err) {
        if (!active || controller.signal.aborted || isAbortError(err)) return;
        const msg = err instanceof Error ? err.message : 'Failed to load history';
        setState((prev) =>
          prev.key === key
            ? { ...prev, loading: false, error: msg }
            : { key, points: [], loading: false, error: msg },
        );
      } finally {
        if (currentController === controller) {
          currentController = null;
        }
      }
    };

    void load();
    // Refresh long history occasionally so 24h rollups stay current
    const interval = window.setInterval(() => {
      void load();
    }, range === '24h' ? 60_000 : 30_000);

    return () => {
      active = false;
      window.clearInterval(interval);
      if (currentController) {
        currentController.abort();
        currentController = null;
      }
    };
  }, [key, nodeId, range, authRequired, authGeneration, handleUnauthorized]);

  // Synchronous key guard prevents any single-frame bleed from previous (nodeId, range)
  const serverPoints = state.key === key ? state.points : [];
  const loading = state.key === key ? state.loading : true;
  const error = state.key === key ? state.error : null;

  const merged = useMemo(() => {
    if (!livePoints || livePoints.length === 0) return serverPoints;
    if (serverPoints.length === 0) return livePoints;
    const lastServerTs = serverPoints[serverPoints.length - 1].ts;
    const newer = livePoints.filter((p) => p.ts > lastServerTs);
    if (newer.length === 0) return serverPoints;
    return [...serverPoints, ...newer];
  }, [serverPoints, livePoints]);

  return { points: merged, loading, error };
}
