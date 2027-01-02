import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  ChevronDown,
  ChevronUp,
  Info,
  Lock,
  Pencil,
  Plus,
  RefreshCw,
  Server,
  ShieldCheck,
  SlidersHorizontal,
  Trash2,
} from 'lucide-react';
import type { NodeConfig, NodeConnectionMode, NodeSnapshot } from '@shared/types';
import {
  createFleetMutationGuard,
  deleteFleetNode,
  fetchFleetConfig,
  type FleetMutationGuard,
  sortFleetNodesByOrder,
  swapFleetNodeOrder,
  toggleFleetNodeEnabled,
} from '@/lib/fleetManageActions';
import {
  closeEditModalSession,
  createInitialEditModalSessionState,
  type EditModalSessionState,
  openEditModalSession,
} from '@/lib/nodeSaveSession';
import { Link } from '@/lib/router';
import { isNodeInitializing, useClusterData } from '@/lib/useClusterData';
import { AddNodeModal } from '@/components/AddNodeModal';
import { Pill, PlatformBadge, StatusDot } from '@/components/ui/Badges';

const DEFAULT_LUCEBOX_API_PORT = 8081;
const DEFAULT_LUCEBOX_WEB_UI_PORT = 7744;
const DEFAULT_HTTP_ENDPOINT_API_PORT = 8080;

type AccessMode = 'loading' | 'ready' | 'needs-admin-token' | 'lan-readonly' | 'error';

function connectionLabel(connection: NodeConnectionMode): string {
  if (connection === 'local') return 'Local';
  if (connection === 'http') return 'HTTP';
  return 'SSH';
}

function connectionTone(
  connection: NodeConnectionMode,
): 'accent' | 'info' | 'neutral' {
  if (connection === 'http') return 'accent';
  if (connection === 'local') return 'info';
  return 'neutral';
}

function formatHostDisplay(node: NodeConfig): string {
  const host = node.host;
  if (node.connection === 'ssh') {
    const userPrefix = node.sshUser ? `${node.sshUser}@` : '';
    const portSuffix = node.sshPort && node.sshPort !== 22 ? `:${node.sshPort}` : '';
    return `${userPrefix}${host}${portSuffix}`;
  }
  return host;
}

function resolveNodeStatusDisplay(
  configNode: NodeConfig,
  liveNode: NodeSnapshot | undefined,
  isNodeStale: (node: NodeSnapshot) => boolean,
): {
  label: string;
  dot: 'online' | 'degraded' | 'offline' | 'sleeping' | 'initializing' | 'disabled';
  pulse: boolean;
  tone: 'success' | 'warning' | 'danger' | 'info' | 'neutral';
} {
  if (!configNode.enabled) {
    return {
      label: 'Disabled',
      dot: 'disabled',
      pulse: false,
      tone: 'neutral',
    };
  }
  if (!liveNode) {
    return {
      label: 'Pending',
      dot: 'initializing',
      pulse: true,
      tone: 'info',
    };
  }
  if (isNodeInitializing(liveNode)) {
    return {
      label: 'Initializing',
      dot: 'initializing',
      pulse: true,
      tone: 'info',
    };
  }
  if (liveNode.status === 'offline') {
    return {
      label: 'Offline',
      dot: 'offline',
      pulse: false,
      tone: 'danger',
    };
  }
  if (isNodeStale(liveNode)) {
    return {
      label: 'Stale',
      dot: 'degraded',
      pulse: false,
      tone: 'warning',
    };
  }
  if (liveNode.status === 'degraded') {
    return {
      label: 'Degraded',
      dot: 'degraded',
      pulse: false,
      tone: 'warning',
    };
  }
  if (liveNode.status === 'sleeping') {
    return {
      label: 'Sleeping',
      dot: 'sleeping',
      pulse: false,
      tone: 'info',
    };
  }
  return {
    label: 'Online',
    dot: 'online',
    pulse: true,
    tone: 'success',
  };
}

export function FleetManagePage() {
  const {
    rawSnapshot,
    snapshot,
    authStatus,
    authGeneration,
    refreshNow,
    isNodeStale,
  } = useClusterData();
  const fullSnapshot = rawSnapshot ?? snapshot;

  const [accessMode, setAccessMode] = useState<AccessMode>('loading');
  const [nodes, setNodes] = useState<NodeConfig[]>([]);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  // One-time in-memory admin token for this page visit ONLY (never persisted to localStorage).
  const [unlockedToken, setUnlockedToken] = useState('');
  const [unlockInput, setUnlockInput] = useState('');
  const [unlocking, setUnlocking] = useState(false);

  const [busyNodeId, setBusyNodeId] = useState<string | null>(null);
  const [reordering, setReordering] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const [addOpen, setAddOpen] = useState(false);
  const [editModalState, setEditModalState] = useState<EditModalSessionState<NodeConfig>>(
    createInitialEditModalSessionState,
  );

  const hasAdminSession =
    authStatus?.authenticated === true && authStatus.role === 'admin';
  const isReadOnlySession =
    authStatus?.authenticated === true && authStatus.role === 'read';

  const unlockedTokenRef = useRef('');
  unlockedTokenRef.current = unlockedToken;

  const loadGuardRef = useRef<FleetMutationGuard | null>(null);
  const actionGuardRef = useRef<FleetMutationGuard | null>(null);

  // Initialize fresh active guards on effect setup (including React StrictMode replay)
  // and dispose ONLY this effect's instances on cleanup.
  useEffect(() => {
    const loadGuard = createFleetMutationGuard();
    const actionGuard = createFleetMutationGuard({
      onInvalidate: () => {
        setBusyNodeId(null);
        setReordering(false);
        setDeletingId(null);
      },
    });
    loadGuardRef.current = loadGuard;
    actionGuardRef.current = actionGuard;
    return () => {
      loadGuard.unmount();
      actionGuard.unmount();
      if (loadGuardRef.current === loadGuard) {
        loadGuardRef.current = null;
      }
      if (actionGuardRef.current === actionGuard) {
        actionGuardRef.current = null;
      }
      unlockedTokenRef.current = '';
    };
  }, []);

  const loadConfig = useCallback(
    async (opts?: { tokenOverride?: string; silentLoading?: boolean }) => {
      const loadGuard = loadGuardRef.current;
      if (!loadGuard) return false;

      const explicitToken =
        opts?.tokenOverride !== undefined
          ? opts.tokenOverride.trim()
          : hasAdminSession
            ? ''
            : unlockedTokenRef.current.trim();

      if (!opts?.silentLoading) {
        setAccessMode((prev) => (prev === 'ready' ? 'ready' : 'loading'));
      }
      setLoadError(null);

      const result = await loadGuard.run((signal) =>
        fetchFleetConfig({
          adminToken: explicitToken || undefined,
          signal,
          adminEnabled: authStatus?.adminEnabled,
          isReadOnlySession,
        }),
      );

      if (result.status === 'stale' || result.status === 'aborted') {
        return false;
      }

      if (result.status === 'error') {
        // Always wipe in-memory token on auth failure
        if (result.error.requiresAdminToken || result.error.lanMutationsDisabled) {
          setUnlockedToken('');
        }
        setLoadError(result.error.message);
        if (result.error.lanMutationsDisabled) {
          setAccessMode('lan-readonly');
        } else if (result.error.requiresAdminToken) {
          setAccessMode('needs-admin-token');
        } else {
          setAccessMode('error');
        }
        return false;
      }

      setNodes(sortFleetNodesByOrder(result.data.nodes));
      setAccessMode('ready');
      setLoadError(null);
      setActionError(null);
      if (opts?.tokenOverride !== undefined && !hasAdminSession) {
        setUnlockedToken(explicitToken);
      }
      return true;
    },
    [authStatus?.adminEnabled, hasAdminSession, isReadOnlySession],
  );

  // Initial load & reload on auth generation change
  useEffect(() => {
    void loadConfig();
  }, [loadConfig, authGeneration]);

  const liveNodeMap = useMemo(() => {
    const map = new Map<string, NodeSnapshot>();
    for (const n of fullSnapshot?.nodes ?? []) {
      map.set(n.id, n);
    }
    return map;
  }, [fullSnapshot]);

  const configuredCount = nodes.length;
  const enabledCount = useMemo(
    () => nodes.filter((n) => n.enabled).length,
    [nodes],
  );
  const disabledCount = configuredCount - enabledCount;
  const anyMutationBusy =
    busyNodeId !== null || reordering || deletingId !== null;

  const handleUnlockSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (unlocking) return;
    const submitted = unlockInput.trim();
    // Clear input immediately before network call
    setUnlockInput('');
    if (!submitted) {
      setLoadError('Enter the admin POLYDASH_TOKEN to unlock fleet management.');
      return;
    }
    setUnlocking(true);
    setLoadError(null);
    try {
      await loadConfig({ tokenOverride: submitted, silentLoading: true });
    } finally {
      setUnlocking(false);
    }
  };

  const handleLockSession = () => {
    actionGuardRef.current?.invalidate();
    setBusyNodeId(null);
    setReordering(false);
    setDeletingId(null);
    setUnlockedToken('');
    setUnlockInput('');
    setConfirmDeleteId(null);
    setActionError(null);
    void loadConfig({ tokenOverride: '' });
  };

  const handleMutationError = (err: {
    message: string;
    requiresAdminToken: boolean;
    lanMutationsDisabled: boolean;
  }) => {
    if (err.lanMutationsDisabled) {
      setUnlockedToken('');
      setLoadError(err.message);
      setAccessMode('lan-readonly');
      return;
    }
    if (err.requiresAdminToken) {
      setUnlockedToken('');
      setLoadError(err.message);
      setAccessMode('needs-admin-token');
      return;
    }
    setActionError(err.message);
  };

  const handleToggleEnabled = async (node: NodeConfig) => {
    const actionGuard = actionGuardRef.current;
    if (anyMutationBusy || accessMode !== 'ready' || !actionGuard) return;
    setActionError(null);
    setConfirmDeleteId(null);
    setBusyNodeId(node.id);

    const token = hasAdminSession ? undefined : unlockedToken.trim() || undefined;
    const res = await actionGuard.run((signal) =>
      toggleFleetNodeEnabled({
        nodeId: node.id,
        enabled: !node.enabled,
        adminToken: token,
        signal,
        adminEnabled: authStatus?.adminEnabled,
        isReadOnlySession,
      }),
    );

    if (res.status === 'stale' || res.status === 'aborted') {
      if (actionGuard.isMounted() && !actionGuard.isInFlight()) {
        setBusyNodeId((prev) => (prev === node.id ? null : prev));
      }
      return;
    }

    setBusyNodeId(null);
    if (res.status === 'error') {
      handleMutationError(res.error);
      return;
    }

    setNodes((prev) =>
      sortFleetNodesByOrder(
        prev.map((n) => (n.id === node.id ? { ...n, ...res.data } : n)),
      ),
    );
    await refreshNow();
    void loadConfig({ silentLoading: true });
  };

  const handleMoveNode = async (index: number, delta: -1 | 1) => {
    const actionGuard = actionGuardRef.current;
    const targetIndex = index + delta;
    if (
      anyMutationBusy ||
      accessMode !== 'ready' ||
      !actionGuard ||
      targetIndex < 0 ||
      targetIndex >= nodes.length
    ) {
      return;
    }

    setActionError(null);
    setConfirmDeleteId(null);
    setReordering(true);

    const token = hasAdminSession ? undefined : unlockedToken.trim() || undefined;
    const res = await actionGuard.run((signal) =>
      swapFleetNodeOrder({
        nodes,
        indexA: index,
        indexB: targetIndex,
        adminToken: token,
        signal,
        adminEnabled: authStatus?.adminEnabled,
        isReadOnlySession,
      }),
    );

    if (res.status === 'stale' || res.status === 'aborted') {
      if (actionGuard.isMounted() && !actionGuard.isInFlight()) {
        setReordering(false);
      }
      return;
    }

    setReordering(false);
    if (res.status === 'error') {
      handleMutationError(res.error);
      void loadConfig({ silentLoading: true });
      return;
    }

    setNodes(res.data.nodes);
    await refreshNow();
    void loadConfig({ silentLoading: true });
  };

  const handleConfirmDelete = async (node: NodeConfig) => {
    const actionGuard = actionGuardRef.current;
    if (anyMutationBusy || accessMode !== 'ready' || !actionGuard) return;
    setActionError(null);
    setDeletingId(node.id);

    const token = hasAdminSession ? undefined : unlockedToken.trim() || undefined;
    const res = await actionGuard.run((signal) =>
      deleteFleetNode({
        nodeId: node.id,
        adminToken: token,
        signal,
        adminEnabled: authStatus?.adminEnabled,
        isReadOnlySession,
      }),
    );

    if (res.status === 'stale' || res.status === 'aborted') {
      if (actionGuard.isMounted() && !actionGuard.isInFlight()) {
        setDeletingId((prev) => (prev === node.id ? null : prev));
      }
      return;
    }

    setDeletingId(null);
    setConfirmDeleteId(null);

    if (res.status === 'error') {
      handleMutationError(res.error);
      return;
    }

    setNodes((prev) => prev.filter((n) => n.id !== node.id));
    await refreshNow();
    void loadConfig({ silentLoading: true });
  };

  const handleOpenEdit = (node: NodeConfig) => {
    setConfirmDeleteId(null);
    setActionError(null);
    setEditModalState((prev) =>
      openEditModalSession(prev, {
        editingNode: node,
        editNodeId: node.id,
        editNodeName: node.name,
        configLoadRequired: false,
        configLoadError: null,
      }),
    );
  };

  const closeEditSession = useCallback((sessionKey: number) => {
    setEditModalState((prev) => closeEditModalSession(prev, sessionKey));
  }, []);

  const snapshotNodes = fullSnapshot?.nodes ?? [];
  const headerSubtitle =
    accessMode === 'ready'
      ? `${configuredCount} configured · ${enabledCount} enabled · ${disabledCount} disabled`
      : accessMode === 'lan-readonly'
        ? `${snapshotNodes.length} active in live snapshot · read-only`
        : accessMode === 'needs-admin-token'
          ? 'Admin authentication required'
          : 'Loading fleet inventory…';

  return (
    <div className="space-y-4">
      {/* Page Header */}
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-2.5">
          <Link
            to="/"
            className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md border transition-colors hover:bg-[var(--bg-hover)]"
            style={{
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-secondary)',
              backgroundColor: 'var(--bg-surface)',
            }}
            title="Back to Cluster Overview"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
          </Link>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h1
                className="text-[15px] font-bold leading-tight tracking-tight"
                style={{ color: 'var(--text-primary)' }}
              >
                Manage Fleet
              </h1>
              {hasAdminSession && (
                <Pill tone="success">
                  <span className="inline-flex items-center gap-1">
                    <ShieldCheck className="h-2.5 w-2.5" />
                    Admin session
                  </span>
                </Pill>
              )}
              {!hasAdminSession && unlockedToken && accessMode === 'ready' && (
                <span className="inline-flex items-center gap-1">
                  <Pill tone="accent">
                    <span className="inline-flex items-center gap-1">
                      <Lock className="h-2.5 w-2.5" />
                      Unlocked (visit only)
                    </span>
                  </Pill>
                  <button
                    type="button"
                    onClick={handleLockSession}
                    className="cursor-pointer rounded px-1.5 py-0.5 text-[10px] font-medium transition-colors hover:bg-[var(--bg-hover)]"
                    style={{ color: 'var(--text-muted)' }}
                    title="Clear in-memory admin token"
                  >
                    Lock
                  </button>
                </span>
              )}
              {accessMode === 'lan-readonly' && (
                <Pill tone="warning">Read-only LAN</Pill>
              )}
            </div>
            <div
              className="mono-num mt-0.5 text-[11px]"
              style={{ color: 'var(--text-muted)' }}
            >
              {headerSubtitle}
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => void loadConfig()}
            disabled={accessMode === 'loading' || anyMutationBusy}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors hover:bg-[var(--bg-hover)] disabled:opacity-50"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
            title="Reload configuration from /api/config"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            <span>Refresh</span>
          </button>

          <button
            type="button"
            onClick={() => setAddOpen(true)}
            disabled={accessMode === 'lan-readonly'}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-45"
            style={{
              backgroundColor: 'var(--accent)',
              color: 'var(--text-inverse)',
            }}
          >
            <Plus className="h-3.5 w-3.5" />
            <span>Add Node</span>
          </button>
        </div>
      </header>

      {/* Action error banner */}
      {actionError && (
        <div
          className="flex items-start justify-between gap-2 rounded-xl border px-3.5 py-2.5 text-xs"
          style={{
            backgroundColor: 'var(--status-danger-soft)',
            borderColor: 'color-mix(in srgb, var(--status-danger) 30%, transparent)',
            color: 'var(--status-danger)',
          }}
        >
          <div className="flex items-start gap-2">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>{actionError}</span>
          </div>
          <button
            type="button"
            onClick={() => setActionError(null)}
            className="shrink-0 cursor-pointer text-[11px] font-semibold underline"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Loading State */}
      {accessMode === 'loading' && (
        <div className="panel flex flex-col items-center justify-center gap-2.5 rounded-xl py-16">
          <div
            className="h-5 w-5 animate-spin rounded-full border-2 border-t-transparent"
            style={{ borderColor: 'var(--accent)', borderTopColor: 'transparent' }}
          />
          <div className="text-xs" style={{ color: 'var(--text-muted)' }}>
            Loading saved fleet configuration…
          </div>
        </div>
      )}

      {/* Inline Admin Token Unlock Card (401 or 403 read-only with adminEnabled) */}
      {accessMode === 'needs-admin-token' && (
        <section
          className="panel mx-auto max-w-lg rounded-xl p-5"
          aria-label="Admin Token Unlock"
        >
          <div className="flex items-start gap-3">
            <div
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg"
              style={{
                backgroundColor: 'var(--accent-soft)',
                border: '1px solid var(--accent-border)',
                color: 'var(--accent)',
              }}
            >
              <Lock className="h-4.5 w-4.5" />
            </div>
            <div className="min-w-0">
              <h2
                className="text-sm font-semibold"
                style={{ color: 'var(--text-primary)' }}
              >
                Admin Token Required
              </h2>
              <p
                className="mt-1 text-xs leading-relaxed"
                style={{ color: 'var(--text-secondary)' }}
              >
                Enter the admin{' '}
                <code className="mono-num font-semibold" style={{ color: 'var(--text-primary)' }}>
                  POLYDASH_TOKEN
                </code>{' '}
                to load <code className="mono-num">/api/config</code> and manage fleet nodes for
                this page visit. The token is kept only in memory (never stored in{' '}
                <code className="mono-num">localStorage</code>) and cleared automatically when you
                leave this page or on error.
              </p>
            </div>
          </div>

          <form onSubmit={handleUnlockSubmit} className="mt-4 space-y-3">
            <label className="block space-y-1">
              <span
                className="text-[11px] font-medium"
                style={{ color: 'var(--text-secondary)' }}
              >
                Admin Access Token (POLYDASH_TOKEN)
              </span>
              <input
                type="password"
                value={unlockInput}
                onChange={(e) => setUnlockInput(e.target.value)}
                placeholder="Enter admin bearer token…"
                autoComplete="off"
                autoFocus
                className="mono-num w-full rounded-lg border px-2.5 py-2 text-xs outline-none"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  borderColor: 'var(--border-default)',
                  color: 'var(--text-primary)',
                }}
              />
            </label>

            {loadError && (
              <div
                className="rounded-md px-2.5 py-1.5 text-[11px]"
                style={{
                  backgroundColor: 'var(--status-danger-soft)',
                  color: 'var(--status-danger)',
                }}
              >
                {loadError}
              </div>
            )}

            <div className="flex items-center justify-end gap-2">
              <Link
                to="/"
                className="rounded-lg px-3 py-1.5 text-xs font-medium hover:bg-[var(--bg-hover)]"
                style={{ color: 'var(--text-secondary)' }}
              >
                Back to Overview
              </Link>
              <button
                type="submit"
                disabled={unlocking}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90 disabled:opacity-50"
                style={{
                  backgroundColor: 'var(--accent)',
                  color: 'var(--text-inverse)',
                }}
              >
                <Lock className="h-3.5 w-3.5" />
                {unlocking ? 'Unlocking…' : 'Unlock Fleet Management'}
              </button>
            </div>
          </form>
        </section>
      )}

      {/* LAN Non-Loopback Read-Only Banner + Snapshot Preview */}
      {accessMode === 'lan-readonly' && (
        <div className="space-y-3">
          <section
            className="panel flex items-start gap-3 rounded-xl p-4"
            style={{
              borderColor: 'color-mix(in srgb, var(--status-warning) 35%, transparent)',
              backgroundColor: 'var(--status-warning-soft)',
            }}
            aria-label="Fleet Mutations Disabled on LAN"
          >
            <Info
              className="mt-0.5 h-4 w-4 shrink-0"
              style={{ color: 'var(--status-warning)' }}
            />
            <div className="min-w-0 space-y-1 text-xs">
              <div className="font-semibold" style={{ color: 'var(--text-primary)' }}>
                Fleet mutations are disabled on non-loopback LAN bind
              </div>
              <p className="leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                Start polydash with{' '}
                <code
                  className="mono-num rounded px-1 py-0.5 font-semibold"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    color: 'var(--text-primary)',
                  }}
                >
                  POLYDASH_TOKEN=&lt;secret&gt;
                </code>{' '}
                to manage fleet nodes over LAN, or edit{' '}
                <code className="mono-num font-semibold" style={{ color: 'var(--text-primary)' }}>
                  config/nodes.json
                </code>{' '}
                directly.
              </p>
              {loadError && (
                <div className="mono-num text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                  Server response: {loadError}
                </div>
              )}
            </div>
          </section>

          <section className="panel overflow-hidden rounded-xl" aria-label="Read-Only Live Nodes">
            <div
              className="flex items-center justify-between border-b px-4 py-2.5"
              style={{ borderColor: 'var(--border-subtle)' }}
            >
              <div className="flex items-center gap-2">
                <SlidersHorizontal
                  className="h-3.5 w-3.5"
                  style={{ color: 'var(--text-muted)' }}
                />
                <span
                  className="text-[11px] font-semibold uppercase tracking-wider"
                  style={{ color: 'var(--text-secondary)' }}
                >
                  Active Fleet Nodes (Read-Only Snapshot)
                </span>
              </div>
              <Pill tone="neutral">{snapshotNodes.length} loaded</Pill>
            </div>

            {snapshotNodes.length === 0 ? (
              <div
                className="px-4 py-10 text-center text-xs"
                style={{ color: 'var(--text-muted)' }}
              >
                No enabled nodes are currently loaded in the live snapshot.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr
                      className="border-b text-[10px] uppercase tracking-wider"
                      style={{
                        borderColor: 'var(--border-subtle)',
                        color: 'var(--text-muted)',
                        backgroundColor: 'var(--bg-inset)',
                      }}
                    >
                      <th className="px-4 py-2 font-semibold">Status</th>
                      <th className="px-3 py-2 font-semibold">Node</th>
                      <th className="px-3 py-2 font-semibold">Platform</th>
                      <th className="px-3 py-2 font-semibold">Host / IP</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
                    {snapshotNodes.map((n) => {
                      const init = isNodeInitializing(n);
                      const stale = !init && n.status !== 'offline' && isNodeStale(n);
                      const dot = init ? 'initializing' : stale ? 'degraded' : n.status;
                      return (
                        <tr key={n.id} className="hover:bg-[var(--bg-hover)]">
                          <td className="px-4 py-2.5">
                            <span className="inline-flex items-center gap-1.5">
                              <StatusDot
                                status={dot}
                                pulse={dot === 'online' || dot === 'initializing'}
                                size="xs"
                              />
                              <span
                                className="text-[11px] font-medium capitalize"
                                style={{ color: 'var(--text-secondary)' }}
                              >
                                {stale ? 'Stale' : dot}
                              </span>
                            </span>
                          </td>
                          <td className="px-3 py-2.5">
                            <Link
                              to={`/node/${encodeURIComponent(n.id)}`}
                              className="font-semibold hover:underline"
                              style={{ color: 'var(--text-primary)' }}
                            >
                              {n.name}
                            </Link>
                            <div
                              className="mono-num text-[10.5px]"
                              style={{ color: 'var(--text-muted)' }}
                            >
                              {n.id}
                            </div>
                          </td>
                          <td className="px-3 py-2.5">
                            <PlatformBadge
                              platform={n.platform}
                              chipLabel={n.staticInfo.chipLabel}
                              gpuModel={n.staticInfo.gpuModel}
                            />
                          </td>
                          <td
                            className="mono-num px-3 py-2.5 text-[11px]"
                            style={{ color: 'var(--text-secondary)' }}
                          >
                            {n.host}
                            {n.staticInfo.lanIp && n.staticInfo.lanIp !== n.host
                              ? ` (${n.staticInfo.lanIp})`
                              : ''}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </div>
      )}

      {/* Generic Load Error */}
      {accessMode === 'error' && (
        <section className="panel mx-auto max-w-lg rounded-xl p-6 text-center">
          <div
            className="mx-auto flex h-9 w-9 items-center justify-center rounded-lg"
            style={{
              backgroundColor: 'var(--status-danger-soft)',
              color: 'var(--status-danger)',
            }}
          >
            <AlertTriangle className="h-4.5 w-4.5" />
          </div>
          <div className="mt-2.5 text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
            Unable to load fleet configuration
          </div>
          <p className="mt-1 text-xs" style={{ color: 'var(--text-muted)' }}>
            {loadError || 'Failed to query /api/config.'}
          </p>
          <button
            type="button"
            onClick={() => void loadConfig()}
            className="mt-4 inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90"
            style={{
              backgroundColor: 'var(--accent)',
              color: 'var(--text-inverse)',
            }}
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Retry
          </button>
        </section>
      )}

      {/* Full Fleet Management Table (Ready) */}
      {accessMode === 'ready' && (
        <section className="panel overflow-hidden rounded-xl" aria-label="Configured Fleet Nodes">
          {nodes.length === 0 ? (
            <div className="flex flex-col items-center justify-center gap-2.5 px-4 py-14 text-center">
              <div
                className="flex h-10 w-10 items-center justify-center rounded-xl"
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  border: '1px solid var(--accent-border)',
                  color: 'var(--accent)',
                }}
              >
                <Server className="h-5 w-5" />
              </div>
              <div className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
                No cluster nodes configured
              </div>
              <p className="max-w-sm text-xs" style={{ color: 'var(--text-muted)' }}>
                Add an Apple Silicon Mac, DGX Spark, Linux GPU host, LuceBox appliance, or
                HTTP-only inference endpoint to start collecting telemetry.
              </p>
              <button
                type="button"
                onClick={() => setAddOpen(true)}
                className="mt-1 inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition-opacity hover:opacity-90"
                style={{
                  backgroundColor: 'var(--accent)',
                  color: 'var(--text-inverse)',
                }}
              >
                <Plus className="h-3.5 w-3.5" />
                Add First Node
              </button>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[760px] border-collapse text-left text-xs">
                <thead>
                  <tr
                    className="border-b text-[10px] uppercase tracking-wider"
                    style={{
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-muted)',
                      backgroundColor: 'var(--bg-inset)',
                    }}
                  >
                    <th className="w-[74px] px-3 py-2 font-semibold">Order</th>
                    <th className="w-[116px] px-3 py-2 font-semibold">Status</th>
                    <th className="px-3 py-2 font-semibold">Node</th>
                    <th className="w-[132px] px-3 py-2 font-semibold">Platform</th>
                    <th className="w-[88px] px-3 py-2 font-semibold">Transport</th>
                    <th className="px-3 py-2 font-semibold">Host / Target</th>
                    <th className="w-[116px] px-3 py-2 font-semibold">Polling</th>
                    <th className="w-[152px] px-3 py-2 text-right font-semibold">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
                  {nodes.map((node, index) => {
                    const liveNode = liveNodeMap.get(node.id);
                    const statusInfo = resolveNodeStatusDisplay(node, liveNode, isNodeStale);
                    const isFirst = index === 0;
                    const isLast = index === nodes.length - 1;
                    const isToggling = busyNodeId === node.id;
                    const isDeleting = deletingId === node.id;
                    const isConfirmingDelete = confirmDeleteId === node.id;
                    const rowMuted = !node.enabled;

                    return (
                      <React.Fragment key={node.id}>
                        <tr
                          className="transition-colors hover:bg-[var(--bg-hover)]"
                          style={{
                            opacity: rowMuted ? 0.72 : 1,
                          }}
                        >
                          {/* Order controls */}
                          <td className="px-3 py-2.5 align-middle">
                            <div className="inline-flex items-center gap-0.5">
                              <button
                                type="button"
                                onClick={() => void handleMoveNode(index, -1)}
                                disabled={isFirst || anyMutationBusy}
                                title="Move up"
                                aria-label={`Move ${node.name} up`}
                                className="inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded border transition-colors hover:bg-[var(--bg-elevated)] disabled:cursor-not-allowed disabled:opacity-35"
                                style={{
                                  borderColor: 'var(--border-subtle)',
                                  color: 'var(--text-secondary)',
                                }}
                              >
                                <ChevronUp className="h-3.5 w-3.5" />
                              </button>
                              <button
                                type="button"
                                onClick={() => void handleMoveNode(index, 1)}
                                disabled={isLast || anyMutationBusy}
                                title="Move down"
                                aria-label={`Move ${node.name} down`}
                                className="inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded border transition-colors hover:bg-[var(--bg-elevated)] disabled:cursor-not-allowed disabled:opacity-35"
                                style={{
                                  borderColor: 'var(--border-subtle)',
                                  color: 'var(--text-secondary)',
                                }}
                              >
                                <ChevronDown className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          </td>

                          {/* Live / Disabled status */}
                          <td className="px-3 py-2.5 align-middle">
                            <div className="inline-flex items-center gap-1.5">
                              {statusInfo.dot === 'disabled' ? (
                                <span
                                  className="inline-block h-2 w-2 shrink-0 rounded-full"
                                  style={{ backgroundColor: 'var(--text-muted)', opacity: 0.55 }}
                                />
                              ) : (
                                <StatusDot
                                  status={statusInfo.dot}
                                  pulse={statusInfo.pulse}
                                  size="sm"
                                />
                              )}
                              <Pill tone={statusInfo.tone}>{statusInfo.label}</Pill>
                            </div>
                          </td>

                          {/* Name + ID + tags */}
                          <td className="px-3 py-2.5 align-middle">
                            <div className="min-w-0">
                              {node.enabled ? (
                                <Link
                                  to={`/node/${encodeURIComponent(node.id)}`}
                                  className="block truncate font-semibold hover:underline"
                                  style={{ color: 'var(--text-primary)' }}
                                >
                                  {node.name}
                                </Link>
                              ) : (
                                <span
                                  className="block truncate font-semibold"
                                  style={{ color: 'var(--text-secondary)' }}
                                >
                                  {node.name}
                                </span>
                              )}
                              <div className="mt-0.5 flex flex-wrap items-center gap-1.5">
                                <span
                                  className="mono-num text-[10.5px]"
                                  style={{ color: 'var(--text-muted)' }}
                                >
                                  {node.id}
                                </span>
                                {node.sleepTolerant && (
                                  <Pill tone="info">Sleep-tolerant</Pill>
                                )}
                                {node.scanModelCaches && (
                                  <Pill tone="cyan">Model scan</Pill>
                                )}
                                {node.tags && node.tags.length > 0 && (
                                  <span
                                    className="mono-num text-[9.5px]"
                                    style={{ color: 'var(--text-muted)' }}
                                  >
                                    · {node.tags.slice(0, 3).join(', ')}
                                  </span>
                                )}
                              </div>
                            </div>
                          </td>

                          {/* Platform */}
                          <td className="px-3 py-2.5 align-middle">
                            <PlatformBadge
                              platform={node.platform}
                              chipLabel={liveNode?.staticInfo.chipLabel}
                              gpuModel={liveNode?.staticInfo.gpuModel}
                            />
                          </td>

                          {/* Connection */}
                          <td className="px-3 py-2.5 align-middle">
                            <Pill tone={connectionTone(node.connection)}>
                              {connectionLabel(node.connection)}
                            </Pill>
                          </td>

                          {/* Host / IP + LuceBox ports + API key badge */}
                          <td className="px-3 py-2.5 align-middle">
                            <div
                              className="mono-num truncate text-[11px]"
                              style={{ color: 'var(--text-primary)' }}
                              title={formatHostDisplay(node)}
                            >
                              {formatHostDisplay(node)}
                            </div>
                            <div className="mono-num mt-0.5 flex flex-wrap items-center gap-1.5 text-[10px]">
                              {node.lanIp && node.lanIp !== node.host && (
                                <span style={{ color: 'var(--text-muted)' }}>
                                  LAN {node.lanIp}
                                </span>
                              )}
                              {node.platform === 'lucebox' && (
                                <>
                                  {node.connection === 'http' && (
                                    <span style={{ color: 'var(--text-muted)' }}>
                                      api :{node.apiPort ?? DEFAULT_LUCEBOX_API_PORT}
                                    </span>
                                  )}
                                  <span style={{ color: 'var(--text-muted)' }}>
                                    ui :{node.webUiPort ?? DEFAULT_LUCEBOX_WEB_UI_PORT}
                                  </span>
                                </>
                              )}
                              {node.platform === 'http-endpoint' && (
                                <>
                                  <span style={{ color: 'var(--text-muted)' }}>
                                    api :{node.apiPort ?? DEFAULT_HTTP_ENDPOINT_API_PORT}
                                  </span>
                                  {node.webUiPort !== undefined && (
                                    <span style={{ color: 'var(--text-muted)' }}>
                                      ui :{node.webUiPort}
                                    </span>
                                  )}
                                </>
                              )}
                              {node.hasApiKey && (
                                <span
                                  className="inline-flex items-center gap-0.5 rounded px-1 py-px text-[9.5px] font-medium"
                                  style={{
                                    backgroundColor: 'var(--accent-soft)',
                                    color: 'var(--accent)',
                                    border: '1px solid var(--accent-border)',
                                  }}
                                  title="API key stored securely on server (redacted)"
                                >
                                  <Lock className="h-2.5 w-2.5" />
                                  API key
                                </span>
                              )}
                            </div>
                          </td>

                          {/* Enable / Disable switch */}
                          <td className="px-3 py-2.5 align-middle">
                            <button
                              type="button"
                              role="switch"
                              aria-checked={node.enabled}
                              aria-label={`${node.enabled ? 'Disable' : 'Enable'} ${node.name}`}
                              disabled={anyMutationBusy}
                              onClick={() => void handleToggleEnabled(node)}
                              className="inline-flex cursor-pointer items-center gap-2 rounded-md px-1.5 py-1 transition-colors hover:bg-[var(--bg-elevated)] disabled:cursor-not-allowed disabled:opacity-50"
                            >
                              <span
                                className="relative inline-flex h-4 w-7 shrink-0 items-center rounded-full transition-colors"
                                style={{
                                  backgroundColor: node.enabled
                                    ? 'var(--status-success)'
                                    : 'var(--border-strong)',
                                }}
                              >
                                <span
                                  className={`inline-block h-3 w-3 rounded-full transition-transform ${
                                    node.enabled ? 'translate-x-3.5' : 'translate-x-0.5'
                                  }`}
                                  style={{ backgroundColor: 'var(--text-inverse)' }}
                                />
                              </span>
                              <span
                                className="text-[11px] font-medium"
                                style={{
                                  color: node.enabled
                                    ? 'var(--text-primary)'
                                    : 'var(--text-muted)',
                                }}
                              >
                                {isToggling ? '…' : node.enabled ? 'Enabled' : 'Disabled'}
                              </span>
                            </button>
                          </td>

                          {/* Edit & Delete actions */}
                          <td className="px-3 py-2.5 text-right align-middle">
                            <div className="inline-flex items-center justify-end gap-1.5">
                              <button
                                type="button"
                                onClick={() => handleOpenEdit(node)}
                                disabled={anyMutationBusy}
                                className="inline-flex cursor-pointer items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors hover:bg-[var(--bg-elevated)] disabled:opacity-45"
                                style={{
                                  borderColor: 'var(--border-subtle)',
                                  color: 'var(--text-secondary)',
                                }}
                                title={`Edit ${node.name}`}
                              >
                                <Pencil className="h-3 w-3" />
                                <span>Edit</span>
                              </button>
                              <button
                                type="button"
                                onClick={() => {
                                  setActionError(null);
                                  setConfirmDeleteId((prev) =>
                                    prev === node.id ? null : node.id,
                                  );
                                }}
                                disabled={anyMutationBusy}
                                className="inline-flex cursor-pointer items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors hover:bg-[var(--status-danger-soft)] disabled:opacity-45"
                                style={{
                                  borderColor: isConfirmingDelete
                                    ? 'color-mix(in srgb, var(--status-danger) 40%, transparent)'
                                    : 'var(--border-subtle)',
                                  backgroundColor: isConfirmingDelete
                                    ? 'var(--status-danger-soft)'
                                    : 'transparent',
                                  color: 'var(--status-danger)',
                                }}
                                title={`Delete ${node.name}`}
                                aria-label={`Delete ${node.name}`}
                              >
                                <Trash2 className="h-3 w-3" />
                                <span>Delete</span>
                              </button>
                            </div>
                          </td>
                        </tr>

                        {/* Inline Two-Step Delete Confirmation Row */}
                        {isConfirmingDelete && (
                          <tr
                            style={{
                              backgroundColor: 'var(--status-danger-soft)',
                            }}
                          >
                            <td colSpan={8} className="px-4 py-2.5">
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <div
                                  className="flex items-center gap-2 text-xs"
                                  style={{ color: 'var(--status-danger)' }}
                                >
                                  <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                                  <span>
                                    Remove{' '}
                                    <strong style={{ color: 'var(--text-primary)' }}>
                                      {node.name}
                                    </strong>
                                    ? Historical token totals stay archived.
                                  </span>
                                </div>
                                <div className="flex items-center gap-1.5">
                                  <button
                                    type="button"
                                    onClick={() => setConfirmDeleteId(null)}
                                    disabled={isDeleting}
                                    className="cursor-pointer rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors hover:bg-[var(--bg-hover)] disabled:opacity-50"
                                    style={{
                                      backgroundColor: 'var(--bg-surface)',
                                      borderColor: 'var(--border-subtle)',
                                      color: 'var(--text-secondary)',
                                    }}
                                  >
                                    Cancel
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() => void handleConfirmDelete(node)}
                                    disabled={isDeleting}
                                    className="inline-flex cursor-pointer items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-semibold transition-opacity hover:opacity-90 disabled:opacity-50"
                                    style={{
                                      backgroundColor: 'var(--status-danger)',
                                      color: 'var(--text-inverse)',
                                    }}
                                  >
                                    <Trash2 className="h-3 w-3" />
                                    {isDeleting ? 'Removing…' : 'Confirm Delete'}
                                  </button>
                                </div>
                              </div>
                            </td>
                          </tr>
                        )}
                      </React.Fragment>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* Add Node Modal */}
      {addOpen && (
        <AddNodeModal
          open={addOpen}
          onClose={() => setAddOpen(false)}
          presetAdminToken={hasAdminSession ? undefined : unlockedToken || undefined}
          onSaved={() => {
            void loadConfig({ silentLoading: true });
          }}
        />
      )}

      {/* Edit Node Modal (keyed by open session) */}
      {editModalState.open && (
        <AddNodeModal
          key={editModalState.sessionKey}
          open={editModalState.open}
          onClose={() => closeEditSession(editModalState.sessionKey)}
          editingNode={editModalState.editingNode}
          editNodeId={editModalState.editNodeId}
          editNodeName={editModalState.editNodeName}
          configLoadRequired={editModalState.configLoadRequired}
          configLoadError={editModalState.configLoadError}
          presetAdminToken={hasAdminSession ? undefined : unlockedToken || undefined}
          onSaved={() => {
            void loadConfig({ silentLoading: true });
          }}
          onDeleted={(removedId) => {
            setNodes((prev) => prev.filter((n) => n.id !== removedId));
            void loadConfig({ silentLoading: true });
          }}
        />
      )}
    </div>
  );
}
