import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Lock, Plus, Save, ShieldCheck, Trash2, X } from 'lucide-react';
import type {
  NodeConfig,
  NodeConnectionMode,
  PlatformType,
} from '@shared/types';
import {
  type AdminUnlockController,
  type AdminUnlockState,
  createAdminUnlockController,
  INITIAL_ADMIN_UNLOCK_STATE,
} from '@/lib/adminUnlock';
import {
  createFleetMutationGuard,
  deleteFleetNode,
  type FleetMutationGuard,
} from '@/lib/fleetManageActions';
import {
  type NodeSaveController,
  createNodeSaveController,
} from '@/lib/nodeSaveSession';
import {
  formatModelDirsForTextarea,
  MAX_MODEL_DIRS_PER_NODE,
  parseAndValidateModelDirsText,
} from '@/lib/modelLibraryView';
import { useClusterData } from '@/lib/useClusterData';

const DEFAULT_LUCEBOX_API_PORT = 8081;
const DEFAULT_LUCEBOX_WEB_UI_PORT = 7744;
const DEFAULT_HTTP_ENDPOINT_API_PORT = 8080;

function parseOptionalPort(raw: string, fallback: number): number | null {
  const trimmed = raw.trim();
  if (!trimmed) return fallback;
  if (!/^\d+$/.test(trimmed)) return null;
  const n = Number(trimmed);
  if (!Number.isInteger(n) || n < 1 || n > 65535) return null;
  return n;
}

function parseOptionalPortOrUndefined(raw: string): number | undefined | null {
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  if (!/^\d+$/.test(trimmed)) return null;
  const n = Number(trimmed);
  if (!Number.isInteger(n) || n < 1 || n > 65535) return null;
  return n;
}

export function AddNodeModal({
  open,
  onClose,
  onSaved,
  onDeleted,
  editingNode = null,
  editNodeId = null,
  editNodeName = null,
  configLoadRequired = false,
  configLoadError = null,
  presetAdminToken,
}: {
  open: boolean;
  onClose: () => void;
  onSaved?: () => void;
  onDeleted?: (nodeId: string) => void;
  editingNode?: NodeConfig | null;
  editNodeId?: string | null;
  editNodeName?: string | null;
  configLoadRequired?: boolean;
  configLoadError?: string | null;
  presetAdminToken?: string;
}) {
  const { refreshNow, authStatus } = useClusterData();

  const [unlockState, setUnlockState] = useState<AdminUnlockState>(() => ({
    ...INITIAL_ADMIN_UNLOCK_STATE,
    unlockError: open ? (configLoadError ?? null) : null,
  }));
  const unlockControllerRef = useRef<AdminUnlockController | null>(null);
  if (unlockControllerRef.current === null) {
    unlockControllerRef.current = createAdminUnlockController({
      initialUnlockError: open ? (configLoadError ?? null) : null,
      onChange: (next) => setUnlockState(next),
    });
  }

  const {
    loadedEditingNode,
    gateToken,
    adminToken,
    unlocking,
    unlockError,
    needsAuth,
  } = unlockState;

  const activeEditingNode = loadedEditingNode ?? editingNode;
  const isEditing = Boolean(activeEditingNode);
  const isConfigLocked = Boolean(configLoadRequired && !activeEditingNode && editNodeId);

  const initialEditing = open ? activeEditingNode : null;
  const initialPlatform: PlatformType = initialEditing?.platform ?? 'apple-silicon';
  const initialConnection: NodeConnectionMode = initialEditing
    ? initialEditing.platform === 'lucebox'
      ? initialEditing.connection === 'ssh'
        ? 'ssh'
        : 'http'
      : initialEditing.platform === 'http-endpoint'
        ? 'http'
        : initialEditing.connection === 'http'
          ? 'ssh'
          : initialEditing.connection
    : 'ssh';
  const initialNodeIsHttp =
    initialPlatform === 'http-endpoint' ||
    (initialPlatform === 'lucebox' && initialConnection !== 'ssh');

  const [id, setId] = useState(() => initialEditing?.id ?? '');
  const [name, setName] = useState(() => initialEditing?.name ?? '');
  const [host, setHost] = useState(() => initialEditing?.host ?? '');
  const [platform, setPlatform] = useState<PlatformType>(initialPlatform);
  const [connection, setConnection] = useState<NodeConnectionMode>(initialConnection);
  const [sshUser, setSshUser] = useState('');
  const [sshPort, setSshPort] = useState('');
  const [apiPort, setApiPort] = useState('');
  const [webUiPort, setWebUiPort] = useState('');
  const [apiKey, setApiKey] = useState('');
  const [clearApiKey, setClearApiKey] = useState(false);
  const [sleepTolerant, setSleepTolerant] = useState(() =>
    Boolean(initialEditing?.sleepTolerant),
  );
  const [scanModelCaches, setScanModelCaches] = useState(() =>
    initialNodeIsHttp ? false : Boolean(initialEditing?.scanModelCaches),
  );
  const [modelDirsText, setModelDirsText] = useState(() =>
    initialNodeIsHttp ? '' : formatModelDirsForTextarea(initialEditing?.modelDirs),
  );
  const [submitting, setSubmitting] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const saveGenRef = useRef(0);
  const saveControllerRef = useRef<NodeSaveController | null>(null);
  const deleteGuardRef = useRef<FleetMutationGuard | null>(null);

  const invalidateUnlock = useCallback((nextUnlockError: string | null = null) => {
    unlockControllerRef.current?.invalidate({ unlockError: nextUnlockError });
  }, []);

  const invalidateSave = useCallback(() => {
    saveGenRef.current += 1;
    saveControllerRef.current?.invalidate();
    deleteGuardRef.current?.invalidate();
  }, []);

  const hasAdminSession =
    authStatus?.authenticated === true && authStatus.role === 'admin';
  const isReadOnlySession =
    authStatus?.authenticated === true && authStatus.role === 'read';
  const isLucebox = platform === 'lucebox';
  const isHttpEndpoint = platform === 'http-endpoint';
  const isHttpMode = isLucebox && connection === 'http';
  const isCredentialedHttpMode = (isLucebox || isHttpEndpoint) && connection === 'http';
  const isLuceboxSsh = isLucebox && connection === 'ssh';
  const effectiveConnectionPreview: NodeConnectionMode =
    platform === 'lucebox'
      ? connection === 'ssh'
        ? 'ssh'
        : 'http'
      : platform === 'http-endpoint'
        ? 'http'
        : connection === 'http'
          ? 'ssh'
          : connection;
  const supportsModelCacheScanning = effectiveConnectionPreview !== 'http';
  const modelDirsValidation = scanModelCaches
    ? parseAndValidateModelDirsText(modelDirsText)
    : { ok: true, dirs: [], error: null };

  const origDefaultApiPort =
    activeEditingNode?.platform === 'http-endpoint'
      ? DEFAULT_HTTP_ENDPOINT_API_PORT
      : DEFAULT_LUCEBOX_API_PORT;
  const currentDefaultApiPort =
    platform === 'http-endpoint'
      ? DEFAULT_HTTP_ENDPOINT_API_PORT
      : DEFAULT_LUCEBOX_API_PORT;
  const origHost = activeEditingNode?.host.trim() ?? '';
  const origApiPort = activeEditingNode?.apiPort ?? origDefaultApiPort;
  const parsedCurrentApiPort = parseOptionalPort(apiPort, currentDefaultApiPort);
  const origHadCredentialedHttp = Boolean(
    activeEditingNode &&
      (activeEditingNode.platform === 'lucebox' ||
        activeEditingNode.platform === 'http-endpoint') &&
      activeEditingNode.connection === 'http' &&
      activeEditingNode.hasApiKey,
  );
  const destinationChanged = Boolean(
    isEditing &&
      origHadCredentialedHttp &&
      isCredentialedHttpMode &&
      activeEditingNode?.platform === platform &&
      (host.trim() !== origHost ||
        (parsedCurrentApiPort !== null && parsedCurrentApiPort !== origApiPort)),
  );
  const leavingCredentialedHttpWithKey = Boolean(
    isEditing &&
      origHadCredentialedHttp &&
      (!isCredentialedHttpMode || activeEditingNode?.platform !== platform),
  );
  const hasSamePlatformStoredKey = Boolean(
    isEditing &&
      origHadCredentialedHttp &&
      activeEditingNode?.platform === platform &&
      isCredentialedHttpMode,
  );

  const editingNodeId = editingNode?.id ?? null;

  // Initialize fresh active controllers/guards on effect setup (including React
  // StrictMode replay) and dispose ONLY this effect's instances on cleanup.
  useEffect(() => {
    mountedRef.current = true;
    const saveController = createNodeSaveController({
      onSubmittingChange: (next) => {
        if (mountedRef.current) setSubmitting(next);
      },
      onError: (next) => {
        if (mountedRef.current) setError(next);
      },
    });
    const deleteGuard = createFleetMutationGuard();
    saveControllerRef.current = saveController;
    deleteGuardRef.current = deleteGuard;

    return () => {
      mountedRef.current = false;
      saveGenRef.current += 1;
      saveController.unmount();
      deleteGuard.unmount();
      if (saveControllerRef.current === saveController) {
        saveControllerRef.current = null;
      }
      if (deleteGuardRef.current === deleteGuard) {
        deleteGuardRef.current = null;
      }
      unlockControllerRef.current?.invalidate({ silent: true });
    };
  }, []);

  // Invalidate any in-flight unlock/save/delete and reset gate/secret state on close, reopen, or target change
  useEffect(() => {
    if (!open) {
      invalidateSave();
      invalidateUnlock(null);
      setApiKey('');
      setClearApiKey(false);
      setScanModelCaches(false);
      setModelDirsText('');
      setConfirmDelete(false);
      setDeleting(false);
      setError(null);
      setSubmitting(false);
      return;
    }

    invalidateSave();
    invalidateUnlock(configLoadError ?? null);
    setConfirmDelete(false);
    setDeleting(false);
    setError(null);
  }, [
    open,
    editNodeId,
    editingNodeId,
    editingNode,
    configLoadRequired,
    configLoadError,
    invalidateSave,
    invalidateUnlock,
  ]);

  // Sync form fields from real (never guessed) activeEditingNode when unlocked
  useEffect(() => {
    if (!open) return;

    if (activeEditingNode) {
      setId(activeEditingNode.id);
      setName(activeEditingNode.name);
      setHost(activeEditingNode.host);
      setPlatform(activeEditingNode.platform);
      setConnection(
        activeEditingNode.platform === 'lucebox'
          ? activeEditingNode.connection === 'ssh'
            ? 'ssh'
            : 'http'
          : activeEditingNode.platform === 'http-endpoint'
            ? 'http'
            : activeEditingNode.connection === 'http'
              ? 'ssh'
              : activeEditingNode.connection,
      );
      setSshUser(activeEditingNode.sshUser ?? '');
      setSshPort(activeEditingNode.sshPort ? String(activeEditingNode.sshPort) : '');
      setApiPort(
        activeEditingNode.platform === 'http-endpoint'
          ? String(activeEditingNode.apiPort ?? DEFAULT_HTTP_ENDPOINT_API_PORT)
          : activeEditingNode.platform === 'lucebox'
            ? String(activeEditingNode.apiPort ?? DEFAULT_LUCEBOX_API_PORT)
            : '',
      );
      setWebUiPort(
        activeEditingNode.platform === 'http-endpoint'
          ? activeEditingNode.webUiPort !== undefined
            ? String(activeEditingNode.webUiPort)
            : ''
          : activeEditingNode.platform === 'lucebox'
            ? String(activeEditingNode.webUiPort ?? DEFAULT_LUCEBOX_WEB_UI_PORT)
            : '',
      );
      setApiKey('');
      setClearApiKey(false);
      setSleepTolerant(Boolean(activeEditingNode.sleepTolerant));
      const nodeIsHttp =
        activeEditingNode.platform === 'http-endpoint' ||
        (activeEditingNode.platform === 'lucebox' &&
          activeEditingNode.connection !== 'ssh');
      setScanModelCaches(
        nodeIsHttp ? false : Boolean(activeEditingNode.scanModelCaches),
      );
      setModelDirsText(
        nodeIsHttp ? '' : formatModelDirsForTextarea(activeEditingNode.modelDirs),
      );
    } else if (!configLoadRequired) {
      setId('');
      setName('');
      setHost('');
      setPlatform('apple-silicon');
      setConnection('ssh');
      setSshUser('');
      setSshPort('');
      setApiPort('');
      setWebUiPort('');
      setApiKey('');
      setClearApiKey(false);
      setSleepTolerant(false);
      setScanModelCaches(false);
      setModelDirsText('');
    }

    if (isReadOnlySession && authStatus?.adminEnabled) {
      // Proactively offer one-time admin Bearer token input for read-only sessions
      unlockControllerRef.current?.setNeedsAuth(true);
    }
  }, [open, activeEditingNode, configLoadRequired, isReadOnlySession, authStatus?.adminEnabled]);

  const handleClose = useCallback(() => {
    invalidateSave();
    invalidateUnlock(null);
    setApiKey('');
    setClearApiKey(false);
    setScanModelCaches(false);
    setModelDirsText('');
    setConfirmDelete(false);
    setDeleting(false);
    setError(null);
    setSubmitting(false);
    onClose();
  }, [invalidateSave, invalidateUnlock, onClose]);

  const handleUnlockConfig = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!editNodeId || unlocking) return;
    const result = await unlockControllerRef.current!.unlock({
      editNodeId,
      hasAdminSession,
    });
    if (result.status === 'unlocked') {
      setError(null);
    }
  };

  const handlePlatformChange = (next: PlatformType) => {
    setPlatform(next);
    if (next === 'lucebox') {
      if (platform !== 'lucebox') {
        setConnection('http');
        setApiPort(
          activeEditingNode?.platform === 'lucebox'
            ? String(activeEditingNode.apiPort ?? DEFAULT_LUCEBOX_API_PORT)
            : String(DEFAULT_LUCEBOX_API_PORT),
        );
        setWebUiPort(
          activeEditingNode?.platform === 'lucebox'
            ? String(activeEditingNode.webUiPort ?? DEFAULT_LUCEBOX_WEB_UI_PORT)
            : String(DEFAULT_LUCEBOX_WEB_UI_PORT),
        );
        setApiKey('');
        setClearApiKey(false);
        setScanModelCaches(false);
        setModelDirsText('');
      } else {
        if (connection !== 'ssh' && connection !== 'http') {
          setConnection('http');
        }
        if (!apiPort.trim()) setApiPort(String(DEFAULT_LUCEBOX_API_PORT));
        if (!webUiPort.trim()) setWebUiPort(String(DEFAULT_LUCEBOX_WEB_UI_PORT));
      }
    } else if (next === 'http-endpoint') {
      setConnection('http');
      setScanModelCaches(false);
      setModelDirsText('');
      if (platform !== 'http-endpoint') {
        setApiPort(
          activeEditingNode?.platform === 'http-endpoint'
            ? String(activeEditingNode.apiPort ?? DEFAULT_HTTP_ENDPOINT_API_PORT)
            : String(DEFAULT_HTTP_ENDPOINT_API_PORT),
        );
        setWebUiPort(
          activeEditingNode?.platform === 'http-endpoint'
            ? activeEditingNode.webUiPort !== undefined
              ? String(activeEditingNode.webUiPort)
              : ''
            : '',
        );
        setApiKey('');
        setClearApiKey(false);
      } else if (!apiPort.trim()) {
        setApiPort(String(DEFAULT_HTTP_ENDPOINT_API_PORT));
      }
    } else {
      if (connection === 'http') {
        setConnection('ssh');
      }
      setApiKey('');
      setClearApiKey(false);
      if (platform === 'lucebox' || platform === 'http-endpoint') {
        const restoreFromEditing =
          activeEditingNode &&
          activeEditingNode.platform !== 'http-endpoint' &&
          activeEditingNode.connection !== 'http';
        setScanModelCaches(
          restoreFromEditing ? Boolean(activeEditingNode.scanModelCaches) : false,
        );
        setModelDirsText(
          restoreFromEditing
            ? formatModelDirsForTextarea(activeEditingNode.modelDirs)
            : '',
        );
      }
    }
  };

  const handleConnectionChange = (next: NodeConnectionMode) => {
    if (platform === 'lucebox') {
      const normalized: NodeConnectionMode = next === 'ssh' ? 'ssh' : 'http';
      setConnection(normalized);
      if (normalized === 'ssh') {
        setApiKey('');
        setClearApiKey(false);
        const restoreFromEditing =
          activeEditingNode?.platform === 'lucebox' &&
          activeEditingNode.connection === 'ssh';
        setScanModelCaches(
          restoreFromEditing ? Boolean(activeEditingNode.scanModelCaches) : false,
        );
        setModelDirsText(
          restoreFromEditing
            ? formatModelDirsForTextarea(activeEditingNode.modelDirs)
            : '',
        );
      } else {
        setScanModelCaches(false);
        setModelDirsText('');
      }
      return;
    }
    if (platform === 'http-endpoint') {
      setConnection('http');
      setScanModelCaches(false);
      setModelDirsText('');
      return;
    }
    if (next === 'http') {
      setConnection('ssh');
      return;
    }
    setConnection(next);
  };

  if (!open) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (isConfigLocked) return;
    setError(null);
    const cleanId = isEditing
      ? activeEditingNode!.id
      : (id || name).trim().toLowerCase().replace(/[^a-z0-9-_]+/g, '-');
    const cleanName = (name || id).trim();
    const cleanHost = (host || cleanId).trim();
    const cleanSshUser = sshUser.trim();

    // Capture secrets and clear from React state immediately on submit
    const cleanToken = (adminToken.trim() || (!hasAdminSession ? (presetAdminToken?.trim() ?? '') : ''));
    const cleanApiKey = apiKey.trim();
    const shouldClearApiKey = clearApiKey;
    unlockControllerRef.current?.clearSecrets();
    setApiKey('');
    setConfirmDelete(false);

    if (!cleanId || !cleanName || !cleanHost) {
      setError('Node ID, name, and host are required.');
      return;
    }

    const effectiveConnection: NodeConnectionMode =
      platform === 'lucebox'
        ? connection === 'ssh'
          ? 'ssh'
          : 'http'
        : platform === 'http-endpoint'
          ? 'http'
          : connection === 'http'
            ? 'ssh'
            : connection;

    let parsedApiPort: number | undefined;
    let parsedWebUiPort: number | undefined;
    let parsedSshPort: number | undefined;

    if (platform === 'lucebox') {
      const pUi = parseOptionalPort(webUiPort, DEFAULT_LUCEBOX_WEB_UI_PORT);
      if (pUi === null) {
        setError('Web UI Port must be an integer between 1 and 65535.');
        return;
      }
      parsedWebUiPort = pUi;

      if (effectiveConnection === 'http') {
        const pApi = parseOptionalPort(apiPort, DEFAULT_LUCEBOX_API_PORT);
        if (pApi === null) {
          setError('API Port must be an integer between 1 and 65535.');
          return;
        }
        parsedApiPort = pApi;

        if (destinationChanged && !cleanApiKey && !shouldClearApiKey) {
          setError(
            'Host or API port changed for a node with a stored API key. Re-enter the API key for the new destination or check "Clear stored API key on save".',
          );
          return;
        }
      } else {
        const pSsh = parseOptionalPortOrUndefined(sshPort);
        if (pSsh === null) {
          setError('SSH Port must be an integer between 1 and 65535.');
          return;
        }
        parsedSshPort = pSsh;
      }
    } else if (platform === 'http-endpoint') {
      const pApi = parseOptionalPort(apiPort, DEFAULT_HTTP_ENDPOINT_API_PORT);
      if (pApi === null) {
        setError('API Port must be an integer between 1 and 65535.');
        return;
      }
      parsedApiPort = pApi;
      const pUi = parseOptionalPortOrUndefined(webUiPort);
      if (pUi === null) {
        setError('Web UI Port must be an integer between 1 and 65535.');
        return;
      }
      parsedWebUiPort = pUi;

      if (destinationChanged && !cleanApiKey && !shouldClearApiKey) {
        setError(
          'Host or API port changed for a node with a stored API key. Re-enter the API key for the new destination or check "Clear stored API key on save".',
        );
        return;
      }
    }

    let validatedModelDirs: string[] | undefined;
    if (effectiveConnection !== 'http' && scanModelCaches) {
      const parsedDirs = parseAndValidateModelDirsText(modelDirsText);
      if (!parsedDirs.ok) {
        setError(parsedDirs.error || 'Invalid custom model directories.');
        return;
      }
      validatedModelDirs = parsedDirs.dirs;
    }

    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    // When already authenticated as admin via HttpOnly session cookie, rely on
    // cookie auth automatically unless a one-time Bearer token was explicitly entered.
    if (cleanToken) {
      headers.Authorization = `Bearer ${cleanToken}`;
    }

    const payload: Record<string, unknown> = {
      name: cleanName,
      platform,
      host: cleanHost,
      connection: effectiveConnection,
      isLocal: effectiveConnection === 'local',
    };
    if (isEditing || sleepTolerant) {
      payload.sleepTolerant = sleepTolerant;
    }
    if (effectiveConnection !== 'http') {
      if (isEditing || scanModelCaches) {
        payload.scanModelCaches = scanModelCaches;
      }
      if (scanModelCaches) {
        if (validatedModelDirs && validatedModelDirs.length > 0) {
          payload.modelDirs = validatedModelDirs;
        } else if (
          isEditing &&
          activeEditingNode?.modelDirs &&
          activeEditingNode.modelDirs.length > 0
        ) {
          payload.modelDirs = null;
        }
      }
    } else if (isEditing) {
      if (activeEditingNode?.scanModelCaches) {
        payload.scanModelCaches = false;
      }
      if (
        activeEditingNode?.modelDirs &&
        activeEditingNode.modelDirs.length > 0
      ) {
        payload.modelDirs = null;
      }
    }
    if (!isEditing) {
      payload.id = cleanId;
      payload.enabled = true;
    }
    if (platform === 'lucebox') {
      payload.webUiPort = parsedWebUiPort;
      if (effectiveConnection === 'http') {
        payload.apiPort = parsedApiPort;
        if (cleanApiKey) {
          payload.apiKey = cleanApiKey;
        } else if (isEditing && shouldClearApiKey) {
          payload.apiKey = null;
        }
      } else {
        if (cleanSshUser) {
          payload.sshUser = cleanSshUser;
        } else if (isEditing && activeEditingNode?.sshUser) {
          payload.sshUser = '';
        }
        if (parsedSshPort !== undefined) {
          payload.sshPort = parsedSshPort;
        } else if (isEditing && activeEditingNode?.sshPort !== undefined) {
          payload.sshPort = null;
        }
      }
    } else if (platform === 'http-endpoint') {
      payload.apiPort = parsedApiPort;
      if (parsedWebUiPort !== undefined) {
        payload.webUiPort = parsedWebUiPort;
      } else if (isEditing && activeEditingNode?.webUiPort !== undefined) {
        payload.webUiPort = null;
      }
      if (cleanApiKey) {
        payload.apiKey = cleanApiKey;
      } else if (isEditing && shouldClearApiKey) {
        payload.apiKey = null;
      }
    }

    const url = isEditing
      ? `/api/nodes/${encodeURIComponent(activeEditingNode!.id)}`
      : '/api/nodes';
    const method: 'POST' | 'PATCH' = isEditing ? 'PATCH' : 'POST';
    const saveController = saveControllerRef.current;
    if (!saveController) return;
    deleteGuardRef.current?.invalidate();
    const reqGen = ++saveGenRef.current;

    await saveController.save({
      url,
      method,
      headers,
      body: JSON.stringify(payload),
      refreshNow,
      fallbackError: `Failed to ${isEditing ? 'update' : 'add'} node`,
      onHttpError: (status, serverError) => {
        if (status === 401) {
          unlockControllerRef.current?.setNeedsAuth(true);
          return (
            serverError ||
            'Invalid or missing admin POLYDASH_TOKEN. Enter the admin bearer token below and retry.'
          );
        }
        if (status === 403) {
          const canRetryWithAdminToken =
            authStatus?.adminEnabled !== false &&
            (isReadOnlySession || /read-only|admin/i.test(serverError ?? ''));
          unlockControllerRef.current?.setNeedsAuth(canRetryWithAdminToken);
          return (
            serverError ||
            (canRetryWithAdminToken
              ? `Current session is read-only. Enter the admin POLYDASH_TOKEN below to ${isEditing ? 'update' : 'add'} a node.`
              : 'Mutations are disabled on non-loopback bind without POLYDASH_TOKEN (or request origin is not allowed).')
          );
        }
        return serverError || `HTTP ${status}`;
      },
      onSaved: () => {
        if (!mountedRef.current || reqGen !== saveGenRef.current) return;
        invalidateUnlock(null);
        setId('');
        setName('');
        setHost('');
        setSshUser('');
        setSshPort('');
        setApiKey('');
        setClearApiKey(false);
        setSleepTolerant(false);
        setScanModelCaches(false);
        setModelDirsText('');
        setError(null);
        onSaved?.();
      },
      onClose: () => {
        if (!mountedRef.current || reqGen !== saveGenRef.current) return;
        onClose();
      },
    });
  };

  const handleConfirmDelete = async () => {
    if (!isEditing || !activeEditingNode || isConfigLocked || deleting || submitting) return;
    const targetNodeId = activeEditingNode.id;

    // Capture secret and clear from React state immediately before awaiting network
    const cleanToken =
      adminToken.trim() || (!hasAdminSession ? (presetAdminToken?.trim() ?? '') : '');
    unlockControllerRef.current?.clearSecrets();
    setApiKey('');
    setError(null);

    const deleteGuard = deleteGuardRef.current;
    if (!deleteGuard) return;
    saveControllerRef.current?.invalidate();
    const reqGen = ++saveGenRef.current;
    setDeleting(true);

    const res = await deleteGuard.run((signal) =>
      deleteFleetNode({
        nodeId: targetNodeId,
        adminToken: cleanToken || undefined,
        signal,
        adminEnabled: authStatus?.adminEnabled,
        isReadOnlySession,
      }),
    );

    if (!mountedRef.current || reqGen !== saveGenRef.current || res.status === 'stale' || res.status === 'aborted') {
      return;
    }

    if (res.status === 'error') {
      if (res.error.requiresAdminToken) {
        unlockControllerRef.current?.setNeedsAuth(true);
      }
      setDeleting(false);
      setConfirmDelete(false);
      setError(res.error.message);
      return;
    }

    await refreshNow();
    if (!mountedRef.current || reqGen !== saveGenRef.current) {
      return;
    }

    invalidateUnlock(null);
    setConfirmDelete(false);
    setDeleting(false);
    setError(null);
    onDeleted?.(targetNodeId);
    onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 px-4 backdrop-blur-xs"
      onClick={handleClose}
    >
      <div
        className="w-full max-w-md rounded-xl border p-4"
        style={{
          backgroundColor: 'var(--bg-popover)',
          borderColor: 'var(--border-default)',
          boxShadow: 'var(--shadow-popover)',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-3 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <h2 className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
              {isEditing
                ? `Edit ${activeEditingNode!.name}`
                : isConfigLocked
                  ? `Authenticate to Edit ${editNodeName || editNodeId}`
                  : 'Add Cluster Node'}
            </h2>
            {hasAdminSession && (
              <span
                className="inline-flex items-center gap-1 rounded-full px-1.5 py-0.5 text-[9.5px] font-semibold"
                style={{
                  backgroundColor: 'var(--status-success-soft)',
                  color: 'var(--status-success)',
                }}
                title="Authenticated with an Admin session cookie"
              >
                <ShieldCheck className="h-2.5 w-2.5" />
                Admin session
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={handleClose}
            className="flex h-6 w-6 items-center justify-center rounded-md hover:bg-[var(--bg-hover)]"
            style={{ color: 'var(--text-muted)' }}
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {isConfigLocked ? (
          <form onSubmit={handleUnlockConfig} className="space-y-3 text-xs">
            <div
              className="flex items-start gap-2 rounded-lg border px-2.5 py-2 text-[11px] leading-relaxed"
              style={{
                backgroundColor: 'var(--bg-inset)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
            >
              <Lock
                className="mt-0.5 h-3.5 w-3.5 shrink-0"
                style={{ color: 'var(--status-warning)' }}
              />
              <div>
                To prevent overwriting custom ports or sending credentials to an unverified
                destination, enter the admin{' '}
                <code className="mono-num font-semibold" style={{ color: 'var(--text-primary)' }}>
                  POLYDASH_TOKEN
                </code>{' '}
                to load the saved configuration for{' '}
                <strong style={{ color: 'var(--text-primary)' }}>
                  {editNodeName || editNodeId}
                </strong>{' '}
                from <code className="mono-num">/api/config</code>.
              </div>
            </div>

            <label className="block space-y-1">
              <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                Admin Access Token (POLYDASH_TOKEN)
              </span>
              <input
                type="password"
                value={gateToken}
                onChange={(e) => unlockControllerRef.current?.setGateToken(e.target.value)}
                placeholder="One-time admin bearer token (not stored)"
                autoComplete="off"
                autoFocus
                className="mono-num w-full rounded-lg border px-2.5 py-1.5 text-xs outline-none"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  borderColor: 'var(--border-subtle)',
                  color: 'var(--text-primary)',
                }}
              />
              <span className="block text-[10px]" style={{ color: 'var(--text-muted)' }}>
                Used only to fetch the real redacted node config and save your changes; cleared
                immediately on submit or close.
              </span>
            </label>

            {unlockError && (
              <div
                className="rounded-md px-2.5 py-1.5 text-[11px]"
                style={{
                  backgroundColor: 'var(--status-danger-soft)',
                  color: 'var(--status-danger)',
                }}
              >
                {unlockError}
              </div>
            )}

            <div className="flex items-center justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={handleClose}
                className="rounded-lg px-3 py-1.5 text-xs font-medium hover:bg-[var(--bg-hover)]"
                style={{ color: 'var(--text-secondary)' }}
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={unlocking}
                className="inline-flex items-center gap-1 rounded-lg px-3 py-1.5 text-xs font-semibold transition-opacity disabled:opacity-50"
                style={{
                  backgroundColor: 'var(--accent)',
                  color: 'var(--text-inverse)',
                }}
              >
                <Lock className="h-3.5 w-3.5" />
                {unlocking ? 'Loading Config…' : 'Load Saved Config'}
              </button>
            </div>
          </form>
        ) : (
        <form onSubmit={handleSubmit} className="space-y-3 text-xs">
          <div className="grid grid-cols-2 gap-2.5">
            <label className="block space-y-1">
              <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                Display Name
              </span>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder={
                  platform === 'lucebox'
                    ? 'LuceBox 1'
                    : platform === 'http-endpoint'
                      ? 'Phone 1'
                      : 'Studio 1'
                }
                className="w-full rounded-lg border px-2.5 py-1.5 text-xs outline-none"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  borderColor: 'var(--border-subtle)',
                  color: 'var(--text-primary)',
                }}
              />
            </label>

            <label className="block space-y-1">
              <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                Node ID
              </span>
              <input
                type="text"
                value={id}
                onChange={(e) => setId(e.target.value)}
                disabled={isEditing}
                placeholder={
                  platform === 'lucebox'
                    ? 'lucebox-1'
                    : platform === 'http-endpoint'
                      ? 'phone-1'
                      : 'studio-1'
                }
                className="mono-num w-full rounded-lg border px-2.5 py-1.5 text-xs outline-none disabled:opacity-60"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  borderColor: 'var(--border-subtle)',
                  color: 'var(--text-primary)',
                }}
              />
            </label>
          </div>

          <label className="block space-y-1">
            <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
              {isHttpMode || isHttpEndpoint ? 'Host / IP Address' : 'SSH Alias / Hostname / IP'}
            </span>
            <input
              type="text"
              value={host}
              onChange={(e) => setHost(e.target.value)}
              placeholder={
                isHttpMode
                  ? '192.0.2.50 or lucebox-1.local'
                  : isHttpEndpoint
                    ? '192.0.2.60 or phone-1.local'
                    : 'studio-1, 192.0.2.21, or localhost'
              }
              className="mono-num w-full rounded-lg border px-2.5 py-1.5 text-xs outline-none"
              style={{
                backgroundColor: 'var(--bg-inset)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-primary)',
              }}
            />
          </label>

          <div className="grid grid-cols-2 gap-2.5">
            <label className="block space-y-1">
              <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                Platform
              </span>
              <select
                value={platform}
                onChange={(e) => handlePlatformChange(e.target.value as PlatformType)}
                className="w-full rounded-lg border px-2 py-1.5 text-xs outline-none"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  borderColor: 'var(--border-subtle)',
                  color: 'var(--text-primary)',
                }}
              >
                <option value="apple-silicon">Apple Silicon Mac</option>
                <option value="dgx-spark">DGX Spark (GB10)</option>
                <option value="linux-gpu">Linux GPU Host</option>
                <option value="lucebox">LuceBox Appliance</option>
                <option value="http-endpoint">HTTP Endpoint (No SSH)</option>
              </select>
            </label>

            <label className="block space-y-1">
              <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                Connection
              </span>
              <select
                value={
                  platform === 'lucebox'
                    ? connection === 'ssh'
                      ? 'ssh'
                      : 'http'
                    : platform === 'http-endpoint'
                      ? 'http'
                      : connection === 'http'
                        ? 'ssh'
                        : connection
                }
                onChange={(e) => handleConnectionChange(e.target.value as NodeConnectionMode)}
                className="w-full rounded-lg border px-2 py-1.5 text-xs outline-none"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  borderColor: 'var(--border-subtle)',
                  color: 'var(--text-primary)',
                }}
              >
                <option value="ssh" disabled={platform === 'http-endpoint'}>
                  {platform === 'lucebox'
                    ? 'SSH Multiplexed (Full AMD HW)'
                    : 'SSH Multiplexed'}
                </option>
                <option
                  value="local"
                  disabled={platform === 'lucebox' || platform === 'http-endpoint'}
                >
                  Local Machine
                </option>
                <option
                  value="http"
                  disabled={platform !== 'lucebox' && platform !== 'http-endpoint'}
                >
                  {platform === 'http-endpoint'
                    ? 'HTTP API (No SSH)'
                    : 'HTTP API (LuceBox / HTTP Endpoint)'}
                </option>
              </select>
            </label>
          </div>

          {leavingCredentialedHttpWithKey && (
            <div
              className="rounded-md px-2.5 py-1.5 text-[10.5px]"
              style={{
                backgroundColor: 'var(--status-info-soft)',
                color: 'var(--status-info)',
              }}
            >
              {isLuceboxSsh
                ? 'Switching LuceBox to SSH mode will automatically clear the stored HTTP API key.'
                : activeEditingNode?.platform === 'http-endpoint'
                  ? 'Switching away from HTTP Endpoint will automatically clear the stored HTTP API key.'
                  : 'Switching away from LuceBox will automatically clear the stored HTTP API key.'}
            </div>
          )}

          {isLuceboxSsh && (
            <div
              className="space-y-2.5 rounded-lg border p-2.5"
              style={{
                backgroundColor: 'var(--bg-inset)',
                borderColor: 'var(--border-subtle)',
              }}
            >
              <div className="grid grid-cols-3 gap-2">
                <label className="block space-y-1">
                  <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                    SSH User
                  </span>
                  <input
                    type="text"
                    value={sshUser}
                    onChange={(e) => setSshUser(e.target.value)}
                    placeholder="~/.ssh/config"
                    className="mono-num w-full rounded-lg border px-2 py-1.5 text-xs outline-none"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-primary)',
                    }}
                  />
                </label>

                <label className="block space-y-1">
                  <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                    SSH Port
                  </span>
                  <input
                    type="number"
                    min={1}
                    max={65535}
                    value={sshPort}
                    onChange={(e) => setSshPort(e.target.value)}
                    placeholder="22"
                    className="mono-num w-full rounded-lg border px-2 py-1.5 text-xs outline-none"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-primary)',
                    }}
                  />
                </label>

                <label className="block space-y-1">
                  <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                    Web UI Port
                  </span>
                  <input
                    type="number"
                    min={1}
                    max={65535}
                    value={webUiPort}
                    onChange={(e) => setWebUiPort(e.target.value)}
                    placeholder="7744"
                    className="mono-num w-full rounded-lg border px-2 py-1.5 text-xs outline-none"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-primary)',
                    }}
                  />
                </label>
              </div>
              <div className="text-[10px] leading-snug" style={{ color: 'var(--text-muted)' }}>
                Zero-sudo SSH collects dual AMD GPU, CPU, power, temp, fan, and loopback{' '}
                <code className="mono-num">luce_server</code> telemetry (no HTTP API key needed).
              </div>
            </div>
          )}

          {isHttpMode && (
            <div
              className="space-y-2.5 rounded-lg border p-2.5"
              style={{
                backgroundColor: 'var(--bg-inset)',
                borderColor: 'var(--border-subtle)',
              }}
            >
              <div className="grid grid-cols-2 gap-2.5">
                <label className="block space-y-1">
                  <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                    API Port
                  </span>
                  <input
                    type="number"
                    min={1}
                    max={65535}
                    value={apiPort}
                    onChange={(e) => setApiPort(e.target.value)}
                    placeholder="8081"
                    className="mono-num w-full rounded-lg border px-2.5 py-1.5 text-xs outline-none"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-primary)',
                    }}
                  />
                </label>

                <label className="block space-y-1">
                  <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                    Web UI Port
                  </span>
                  <input
                    type="number"
                    min={1}
                    max={65535}
                    value={webUiPort}
                    onChange={(e) => setWebUiPort(e.target.value)}
                    placeholder="7744"
                    className="mono-num w-full rounded-lg border px-2.5 py-1.5 text-xs outline-none"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-primary)',
                    }}
                  />
                </label>
              </div>

              {destinationChanged && (
                <div
                  className="rounded-md px-2 py-1.5 text-[10.5px] leading-snug"
                  style={{
                    backgroundColor: 'var(--status-warning-soft)',
                    color: 'var(--status-warning)',
                  }}
                >
                  Destination host or API port changed. For secret safety, re-enter the API key
                  below for the new destination or check <strong>Clear stored API key on save</strong>.
                </div>
              )}

              <label className="block space-y-1">
                <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                  API Key ({destinationChanged ? 're-enter or clear below' : 'optional'})
                </span>
                <input
                  type="password"
                  value={apiKey}
                  onChange={(e) => {
                    setApiKey(e.target.value);
                    if (e.target.value) setClearApiKey(false);
                  }}
                  placeholder={
                    destinationChanged
                      ? 'Re-enter API key for new host/port (or clear below)'
                      : hasSamePlatformStoredKey
                        ? 'Configured (leave blank to keep)'
                        : 'Bearer API key for :8081 /health & /v1/models'
                  }
                  autoComplete="off"
                  className="mono-num w-full rounded-lg border px-2.5 py-1.5 text-xs outline-none"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: destinationChanged
                      ? 'var(--status-warning)'
                      : 'var(--border-subtle)',
                    color: 'var(--text-primary)',
                  }}
                />
              </label>

              {hasSamePlatformStoredKey && (
                <label
                  className="flex cursor-pointer items-center gap-1.5 text-[10.5px]"
                  style={{ color: 'var(--text-muted)' }}
                >
                  <input
                    type="checkbox"
                    checked={clearApiKey}
                    onChange={(e) => {
                      setClearApiKey(e.target.checked);
                      if (e.target.checked) setApiKey('');
                    }}
                  />
                  <span>Clear stored API key on save</span>
                </label>
              )}
            </div>
          )}

          {isHttpEndpoint && (
            <div
              className="space-y-2.5 rounded-lg border p-2.5"
              style={{
                backgroundColor: 'var(--bg-inset)',
                borderColor: 'var(--border-subtle)',
              }}
            >
              <div className="grid grid-cols-2 gap-2.5">
                <label className="block space-y-1">
                  <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                    API Port
                  </span>
                  <input
                    type="number"
                    min={1}
                    max={65535}
                    value={apiPort}
                    onChange={(e) => setApiPort(e.target.value)}
                    placeholder="8080"
                    className="mono-num w-full rounded-lg border px-2.5 py-1.5 text-xs outline-none"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-primary)',
                    }}
                  />
                </label>

                <label className="block space-y-1">
                  <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                    Web UI Port (optional)
                  </span>
                  <input
                    type="number"
                    min={1}
                    max={65535}
                    value={webUiPort}
                    onChange={(e) => setWebUiPort(e.target.value)}
                    placeholder="None"
                    className="mono-num w-full rounded-lg border px-2.5 py-1.5 text-xs outline-none"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-primary)',
                    }}
                  />
                </label>
              </div>
              {destinationChanged && (
                <div
                  className="rounded-md px-2 py-1.5 text-[10.5px] leading-snug"
                  style={{
                    backgroundColor: 'var(--status-warning-soft)',
                    color: 'var(--status-warning)',
                  }}
                >
                  Destination host or API port changed. For secret safety, re-enter the API key
                  below for the new destination or check <strong>Clear stored API key on save</strong>.
                </div>
              )}

              <label className="block space-y-1">
                <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                  API Key ({destinationChanged ? 're-enter or clear below' : 'optional'})
                </span>
                <input
                  type="password"
                  value={apiKey}
                  onChange={(e) => {
                    setApiKey(e.target.value);
                    if (e.target.value) setClearApiKey(false);
                  }}
                  placeholder={
                    destinationChanged
                      ? 'Re-enter API key for new host/port (or clear below)'
                      : hasSamePlatformStoredKey
                        ? 'Configured (leave blank to keep)'
                        : 'Bearer API key for /health, /v1/models & /metrics'
                  }
                  autoComplete="off"
                  className="mono-num w-full rounded-lg border px-2.5 py-1.5 text-xs outline-none"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: destinationChanged
                      ? 'var(--status-warning)'
                      : 'var(--border-subtle)',
                    color: 'var(--text-primary)',
                  }}
                />
              </label>

              {hasSamePlatformStoredKey && (
                <label
                  className="flex cursor-pointer items-center gap-1.5 text-[10.5px]"
                  style={{ color: 'var(--text-muted)' }}
                >
                  <input
                    type="checkbox"
                    checked={clearApiKey}
                    onChange={(e) => {
                      setClearApiKey(e.target.checked);
                      if (e.target.checked) setApiKey('');
                    }}
                  />
                  <span>Clear stored API key on save</span>
                </label>
              )}

              <div className="text-[10px] leading-snug" style={{ color: 'var(--text-muted)' }}>
                Zero-SSH direct HTTP polling for OpenAI-compatible, TensorFold, or Prometheus-enabled
                servers. Optional Bearer API key is sent only to this node&apos;s configured host
                and API port over plaintext HTTP — use only on a trusted LAN or Tailscale/WireGuard.
                Hardware metrics remain <code className="mono-num">null</code>.
              </div>
            </div>
          )}

          <label
            className="flex cursor-pointer items-start gap-2 rounded-lg border px-2.5 py-2 text-[11px]"
            style={{
              backgroundColor: 'var(--bg-inset)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            <input
              type="checkbox"
              checked={sleepTolerant}
              onChange={(e) => setSleepTolerant(e.target.checked)}
              className="mt-0.5"
            />
            <span className="space-y-0.5 leading-snug">
              <span className="block font-medium" style={{ color: 'var(--text-primary)' }}>
                Sleep-tolerant (sometimes-on)
              </span>
              <span className="block text-[10px]" style={{ color: 'var(--text-muted)' }}>
                Suppresses critical &ldquo;Node unreachable&rdquo; alerts while offline. Status
                stays honestly offline/stale.
              </span>
            </span>
          </label>

          {supportsModelCacheScanning && (
            <div
              className="space-y-2 rounded-lg border px-2.5 py-2 text-[11px]"
              style={{
                backgroundColor: 'var(--bg-inset)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
            >
              <label className="flex cursor-pointer items-start gap-2">
                <input
                  type="checkbox"
                  checked={scanModelCaches}
                  onChange={(e) => setScanModelCaches(e.target.checked)}
                  className="mt-0.5"
                />
                <span className="space-y-0.5 leading-snug">
                  <span className="block font-medium" style={{ color: 'var(--text-primary)' }}>
                    Scan local model caches
                  </span>
                  <span className="block text-[10px]" style={{ color: 'var(--text-muted)' }}>
                    Opt-in privacy disclosure: scans local cache directories (Hugging Face, Ollama,
                    LM Studio, MLX, plus optional custom directories) and exposes sanitized model
                    IDs on <code className="mono-num">/storage</code> and{' '}
                    <code className="mono-num">/api/agent/models</code> (never raw paths or
                    usernames).
                  </span>
                </span>
              </label>

              {scanModelCaches && (
                <label className="block space-y-1 pt-0.5">
                  <span
                    className="block text-[10.5px] font-medium"
                    style={{ color: 'var(--text-secondary)' }}
                  >
                    Custom local model directories (optional)
                  </span>
                  <textarea
                    rows={3}
                    value={modelDirsText}
                    onChange={(e) => setModelDirsText(e.target.value)}
                    placeholder={'/data/models\n/mnt/models/gguf'}
                    aria-label="Custom local model directories"
                    className="mono-num w-full rounded-lg border px-2.5 py-1.5 text-[11px] outline-none"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: modelDirsValidation.ok
                        ? 'var(--border-subtle)'
                        : 'var(--status-danger)',
                      color: 'var(--text-primary)',
                    }}
                  />
                  {modelDirsValidation.error ? (
                    <span
                      className="block text-[10px]"
                      style={{ color: 'var(--status-danger)' }}
                    >
                      {modelDirsValidation.error}
                    </span>
                  ) : (
                    <span
                      className="block text-[10px]"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      One absolute path per line (max {MAX_MODEL_DIRS_PER_NODE}, starting with{' '}
                      <code className="mono-num">/</code>, no <code className="mono-num">.</code> /{' '}
                      <code className="mono-num">..</code> or shell/glob metacharacters).
                    </span>
                  )}
                </label>
              )}
            </div>
          )}

          {needsAuth && !hasAdminSession && (
            <label className="block space-y-1">
              <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                Admin Access Token (POLYDASH_TOKEN)
              </span>
              <input
                type="password"
                value={adminToken}
                onChange={(e) => unlockControllerRef.current?.setAdminToken(e.target.value)}
                placeholder="One-time admin bearer token"
                autoComplete="off"
                className="mono-num w-full rounded-lg border px-2.5 py-1.5 text-xs outline-none"
                style={{
                  backgroundColor: 'var(--bg-inset)',
                  borderColor: 'var(--border-subtle)',
                  color: 'var(--text-primary)',
                }}
              />
              {isReadOnlySession && (
                <span className="block text-[10px]" style={{ color: 'var(--text-muted)' }}>
                  Your current session is read-only. Provide the admin token for this mutation (not stored).
                </span>
              )}
            </label>
          )}

          {error && (
            <div
              className="rounded-md px-2.5 py-1.5 text-[11px]"
              style={{
                backgroundColor: 'var(--status-danger-soft)',
                color: 'var(--status-danger)',
              }}
            >
              {error}
            </div>
          )}

          {isEditing && confirmDelete && activeEditingNode && (
            <div
              className="space-y-2 rounded-lg border px-2.5 py-2 text-[11px]"
              style={{
                backgroundColor: 'var(--status-danger-soft)',
                borderColor: 'color-mix(in srgb, var(--status-danger) 35%, transparent)',
                color: 'var(--status-danger)',
              }}
            >
              <div className="leading-snug">
                Remove <strong style={{ color: 'var(--text-primary)' }}>{activeEditingNode.name}</strong>?
                Historical token totals stay archived.
              </div>
              <div className="flex items-center justify-end gap-1.5">
                <button
                  type="button"
                  onClick={() => setConfirmDelete(false)}
                  disabled={deleting}
                  className="cursor-pointer rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors hover:bg-[var(--bg-hover)] disabled:opacity-50"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    color: 'var(--text-secondary)',
                    border: '1px solid var(--border-subtle)',
                  }}
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={() => void handleConfirmDelete()}
                  disabled={deleting}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-semibold transition-opacity hover:opacity-90 disabled:opacity-50"
                  style={{
                    backgroundColor: 'var(--status-danger)',
                    color: 'var(--text-inverse)',
                  }}
                >
                  <Trash2 className="h-3 w-3" />
                  {deleting ? 'Removing…' : 'Confirm Delete'}
                </button>
              </div>
            </div>
          )}

          <div
            className={`flex items-center gap-2 pt-1 ${
              isEditing ? 'justify-between' : 'justify-end'
            }`}
          >
            {isEditing && (
              <button
                type="button"
                onClick={() => {
                  setError(null);
                  setConfirmDelete((prev) => !prev);
                }}
                disabled={submitting || deleting}
                className="inline-flex cursor-pointer items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium transition-colors hover:bg-[var(--status-danger-soft)] disabled:opacity-50"
                style={{ color: 'var(--status-danger)' }}
                title="Remove node from cluster configuration"
              >
                <Trash2 className="h-3.5 w-3.5" />
                <span>Delete Node</span>
              </button>
            )}
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleClose}
                className="cursor-pointer rounded-lg px-3 py-1.5 text-xs font-medium hover:bg-[var(--bg-hover)]"
                style={{ color: 'var(--text-secondary)' }}
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={submitting || deleting}
                className="inline-flex cursor-pointer items-center gap-1 rounded-lg px-3 py-1.5 text-xs font-semibold transition-opacity disabled:opacity-50"
                style={{
                  backgroundColor: 'var(--accent)',
                  color: 'var(--text-inverse)',
                }}
              >
                {isEditing ? <Save className="h-3.5 w-3.5" /> : <Plus className="h-3.5 w-3.5" />}
                {submitting ? (isEditing ? 'Saving…' : 'Adding…') : isEditing ? 'Save Changes' : 'Add Node'}
              </button>
            </div>
          </div>
        </form>
        )}
      </div>
    </div>
  );
}
