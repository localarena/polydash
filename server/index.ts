import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import express from "express";
import { WebSocket, WebSocketServer } from "ws";
import type {
  AuthRole,
  AuthSessionResponse,
  AuthStatusResponse,
  AuthWsTicketResponse,
  EnergyPeriodPreset,
  EnergyVendorFilter,
  NodeHistoryResponse,
  WsMessage,
} from "../shared/types.ts";
import { NODE_HISTORY_CURSOR_HEADER } from "../shared/types.ts";
import {
  isValidEnergyPeriodPreset,
  isValidEnergyVendorFilter,
} from "../shared/energyAccounting.ts";
import {
  isWsResyncRequestMessage,
  parseWsProtocolVersion,
} from "../shared/wsDelta.ts";
import { APP_VERSION } from "../shared/version.ts";
import {
  ConfigNotFoundError,
  ConfigPersistenceError,
  ConfigStore,
  ConfigValidationError,
  isPlainObject,
  redactNodeConfig,
  redactPowerMeterConfig,
} from "./config.ts";
import { createDemoCluster, type DemoClusterManager } from "./demoFixture.ts";
import {
  createAgentApiRouter,
  createAgentDiscoveryRouter,
} from "./routes/agentApi.ts";
import {
  createStorageApiHandler,
  createStorageRefreshHandler,
} from "./routes/storageApi.ts";
import { ClusterManager } from "./store/clusterManager.ts";
import { historySince } from "./store/historyStore.ts";
import { WsSnapshotBroadcaster } from "./wsStream.ts";

function parseEnvBool(val: string | undefined): boolean {
  const norm = (val ?? "").trim().toLowerCase();
  return norm === "1" || norm === "true" || norm === "yes";
}

const PORT = Number(process.env.PORT ?? 5555);
const BIND_HOST = (process.env.BIND_HOST ?? "127.0.0.1").trim();
const API_TOKEN = process.env.POLYDASH_TOKEN?.trim() || "";
const READ_TOKEN = process.env.POLYDASH_READ_TOKEN?.trim() || "";
const AUTH_READ = parseEnvBool(process.env.POLYDASH_AUTH_READ);
const HAS_ANY_AUTH_TOKEN = API_TOKEN.length > 0 || READ_TOKEN.length > 0;
const IS_DEMO_MODE = parseEnvBool(process.env.POLYDASH_DEMO);

const SESSION_COOKIE_NAME = "polydash_session";
function parseSessionTtlMs(raw: string | undefined): number {
  const fallback = 24 * 60 * 60 * 1000;
  if (!raw || !raw.trim()) return fallback;
  const parsed = Number(raw.trim());
  if (!Number.isFinite(parsed) || !Number.isInteger(parsed)) return fallback;
  return Math.min(30 * 24 * 60 * 60 * 1000, Math.max(100, parsed));
}
const SESSION_TTL_MS = parseSessionTtlMs(process.env.POLYDASH_SESSION_TTL_MS);
const SESSION_SWEEP_INTERVAL_MS = Math.min(
  30_000,
  Math.max(100, Math.floor(SESSION_TTL_MS / 2)),
);
const MAX_SESSIONS = 1024;
const WS_TICKET_TTL_MS = 30_000;
const MAX_WS_TICKETS = 1024;
const TRUST_PROXY = parseEnvBool(process.env.POLYDASH_TRUST_PROXY);

function normalizeConfiguredOrigin(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return null;
    }
    return parsed.origin.toLowerCase();
  } catch {
    return null;
  }
}

const EXTRA_ALLOWED_ORIGINS = new Set<string>();
for (const entry of [
  ...(process.env.POLYDASH_ALLOWED_ORIGINS ?? "").split(","),
  process.env.POLYDASH_PUBLIC_URL ?? "",
]) {
  const norm = normalizeConfiguredOrigin(entry);
  if (norm) EXTRA_ALLOWED_ORIGINS.add(norm);
}
const STARTED_AT = Date.now();

const WS_MAX_PAYLOAD_BYTES = 64 * 1024;
const WS_MAX_BUFFERED_BYTES = 512 * 1024;
const WS_HEARTBEAT_INTERVAL_MS = 30_000;
const SHUTDOWN_DISPOSE_TIMEOUT_MS = 3_000;

function isLoopbackBindHost(host: string): boolean {
  const h = host.toLowerCase();
  return h === "127.0.0.1" || h === "::1" || h === "localhost";
}

const IS_LOOPBACK_BIND = isLoopbackBindHost(BIND_HOST);

const SAFE_HOST_HEADER_RE =
  /^(?:[a-zA-Z0-9._-]+|\[[0-9a-fA-F:]+\])(?::[0-9]{1,5})?$/;

function isLoopbackRemoteAddress(addr: string | undefined): boolean {
  if (!addr) return false;
  const norm = addr.toLowerCase();
  return norm === "127.0.0.1" || norm === "::1" || norm === "::ffff:127.0.0.1";
}

function resolveRequestProtocol(
  req: express.Request | http.IncomingMessage,
): "http:" | "https:" {
  if ("secure" in req && req.secure === true) return "https:";
  const sock = req.socket as
    | { encrypted?: boolean; remoteAddress?: string }
    | undefined;
  if (sock?.encrypted) return "https:";
  if (TRUST_PROXY || isLoopbackRemoteAddress(sock?.remoteAddress)) {
    const fwd = req.headers["x-forwarded-proto"];
    if (typeof fwd === "string") {
      const first = fwd.split(",")[0]?.trim().toLowerCase();
      if (first === "https") return "https:";
      if (first === "http") return "http:";
    }
  }
  return "http:";
}

function parseExactOrigin(origin: string | undefined): string | null {
  if (typeof origin !== "string") return null;
  const trimmed = origin.trim();
  if (!trimmed || trimmed.endsWith("/")) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return null;
    }
    if (
      parsed.username ||
      parsed.password ||
      parsed.pathname !== "/" ||
      parsed.search ||
      parsed.hash
    ) {
      return null;
    }
    return parsed.origin.toLowerCase();
  } catch {
    return null;
  }
}

function resolveRequestOrigin(
  req: express.Request | http.IncomingMessage,
): string | null {
  const rawHost = req.headers.host;
  if (typeof rawHost !== "string") return null;
  const host = rawHost.trim();
  if (!host || !SAFE_HOST_HEADER_RE.test(host)) return null;
  const proto = resolveRequestProtocol(req);
  try {
    const parsed = new URL(`${proto}//${host}`);
    if (parsed.protocol !== proto) return null;
    return parsed.origin.toLowerCase();
  } catch {
    return null;
  }
}

function isAllowedOrigin(
  origin: string | undefined,
  req: express.Request | http.IncomingMessage,
): boolean {
  const normalizedOrigin = parseExactOrigin(origin);
  if (!normalizedOrigin) return false;
  if (EXTRA_ALLOWED_ORIGINS.has(normalizedOrigin)) return true;
  const expectedOrigin = resolveRequestOrigin(req);
  return expectedOrigin !== null && normalizedOrigin === expectedOrigin;
}

function timingSafeTokenMatch(expected: string, actual: string): boolean {
  const expectedBuf = Buffer.from(expected, "utf8");
  const actualBuf = Buffer.from(actual, "utf8");
  if (expectedBuf.length !== actualBuf.length) {
    // Compare against self to keep constant-time shape without leaking match
    crypto.timingSafeEqual(expectedBuf, expectedBuf);
    return false;
  }
  return crypto.timingSafeEqual(expectedBuf, actualBuf);
}

interface SessionRecord {
  role: Exclude<AuthRole, "none">;
  createdAt: number;
  expiresAt: number;
}

interface WsTicketRecord {
  role: Exclude<AuthRole, "none">;
  expiresAt: number;
  sessionId: string | null;
}

interface ResolvedAuth {
  authenticated: boolean;
  role: AuthRole;
  via: "bearer" | "cookie" | "none";
  sessionId: string | null;
}

const sessions = new Map<string, SessionRecord>();
const wsTickets = new Map<string, WsTicketRecord>();
const sessionSockets = new Map<string, Set<WebSocket>>();
const wsSessionId = new WeakMap<WebSocket, string>();
const wsReqSessionId = new WeakMap<http.IncomingMessage, string | null>();

function revokeSessionArtifacts(sessionId: string): void {
  if (!sessionId) return;
  for (const [ticket, rec] of wsTickets.entries()) {
    if (rec.sessionId === sessionId) {
      wsTickets.delete(ticket);
    }
  }
  const sockets = sessionSockets.get(sessionId);
  if (sockets) {
    sessionSockets.delete(sessionId);
    for (const ws of sockets) {
      wsSessionId.delete(ws);
      try {
        if (
          ws.readyState === WebSocket.OPEN ||
          ws.readyState === WebSocket.CONNECTING
        ) {
          ws.close(4001, "Session ended");
        } else {
          ws.terminate();
        }
      } catch {
        try {
          ws.terminate();
        } catch {
          // ignore
        }
      }
    }
  }
}

function pruneExpiredSessions(now = Date.now()): void {
  for (const [id, rec] of sessions.entries()) {
    if (rec.expiresAt <= now) {
      sessions.delete(id);
      revokeSessionArtifacts(id);
    }
  }
}

function pruneSessionsForInsert(now = Date.now()): void {
  pruneExpiredSessions(now);
  while (sessions.size >= MAX_SESSIONS) {
    const oldestKey = sessions.keys().next().value;
    if (oldestKey === undefined) break;
    sessions.delete(oldestKey);
    revokeSessionArtifacts(oldestKey);
  }
}

function createSession(role: Exclude<AuthRole, "none">): string {
  const now = Date.now();
  pruneSessionsForInsert(now);
  const id = crypto.randomBytes(32).toString("base64url");
  sessions.set(id, {
    role,
    createdAt: now,
    expiresAt: now + SESSION_TTL_MS,
  });
  return id;
}

function lookupSession(id: string | undefined): SessionRecord | null {
  if (!id) return null;
  const rec = sessions.get(id);
  if (!rec) return null;
  if (rec.expiresAt <= Date.now()) {
    sessions.delete(id);
    revokeSessionArtifacts(id);
    return null;
  }
  return rec;
}

function pruneWsTickets(now = Date.now()): void {
  for (const [ticket, rec] of wsTickets.entries()) {
    if (rec.expiresAt <= now) {
      wsTickets.delete(ticket);
    }
  }
  while (wsTickets.size >= MAX_WS_TICKETS) {
    const oldestKey = wsTickets.keys().next().value;
    if (oldestKey === undefined) break;
    wsTickets.delete(oldestKey);
  }
}

function mintWsTicket(
  role: Exclude<AuthRole, "none">,
  sessionId: string | null,
): AuthWsTicketResponse {
  const now = Date.now();
  pruneWsTickets(now);
  const ticket = crypto.randomBytes(24).toString("base64url");
  wsTickets.set(ticket, {
    role,
    expiresAt: now + WS_TICKET_TTL_MS,
    sessionId,
  });
  return { ticket, expiresInMs: WS_TICKET_TTL_MS };
}

function consumeWsTicket(ticket: string | null): WsTicketRecord | null {
  const now = Date.now();
  pruneWsTickets(now);
  if (!ticket) return null;
  const rec = wsTickets.get(ticket);
  wsTickets.delete(ticket);
  if (!rec || rec.expiresAt <= now) {
    return null;
  }
  if (rec.sessionId !== null && !lookupSession(rec.sessionId)) {
    return null;
  }
  return rec;
}

function parseCookies(cookieHeader: string | undefined): Record<string, string> {
  const out: Record<string, string> = {};
  if (typeof cookieHeader !== "string" || !cookieHeader) return out;
  for (const part of cookieHeader.split(";")) {
    const eqIdx = part.indexOf("=");
    if (eqIdx <= 0) continue;
    const key = part.slice(0, eqIdx).trim();
    const val = part.slice(eqIdx + 1).trim();
    if (key) out[key] = val;
  }
  return out;
}

function isSecureRequest(req: express.Request | http.IncomingMessage): boolean {
  return resolveRequestProtocol(req) === "https:";
}

function buildSessionCookie(
  value: string,
  maxAgeSec: number,
  secure: boolean,
): string {
  return `${SESSION_COOKIE_NAME}=${value}; HttpOnly; SameSite=Strict; Path=/; Max-Age=${maxAgeSec}${secure ? "; Secure" : ""}`;
}

function matchTokenRole(token: string): Exclude<AuthRole, "none"> | null {
  if (API_TOKEN.length > 0 && timingSafeTokenMatch(API_TOKEN, token)) {
    return "admin";
  }
  if (READ_TOKEN.length > 0 && timingSafeTokenMatch(READ_TOKEN, token)) {
    return "read";
  }
  return null;
}

function extractBearerToken(authHeader: string | undefined): string | null {
  if (typeof authHeader !== "string") return null;
  const match = /^Bearer\s+(.+)$/i.exec(authHeader.trim());
  return match ? match[1].trim() : null;
}

function resolveRequestAuth(
  req: express.Request | http.IncomingMessage,
): ResolvedAuth {
  const rawAuth = req.headers.authorization;
  if (typeof rawAuth === "string" && rawAuth.trim().length > 0) {
    const bearer = extractBearerToken(rawAuth);
    if (bearer) {
      const role = matchTokenRole(bearer);
      if (role) {
        return { authenticated: true, role, via: "bearer", sessionId: null };
      }
    }
    return { authenticated: false, role: "none", via: "none", sessionId: null };
  }

  const cookies = parseCookies(req.headers.cookie);
  const sid = cookies[SESSION_COOKIE_NAME];
  const session = lookupSession(sid);
  if (session && sid) {
    return { authenticated: true, role: session.role, via: "cookie", sessionId: sid };
  }

  return { authenticated: false, role: "none", via: "none", sessionId: null };
}

function extractWsTicketParam(req: http.IncomingMessage): string | null {
  if (typeof req.url !== "string" || !req.url.includes("ticket=")) {
    return null;
  }
  try {
    const parsed = new URL(req.url, "http://127.0.0.1");
    const ticket = parsed.searchParams.get("ticket")?.trim();
    return ticket || null;
  } catch {
    return null;
  }
}

function verifyCsrfOrigin(
  req: express.Request,
  res: express.Response,
  requireExplicitOrigin: boolean,
): boolean {
  const secFetchSite = req.headers["sec-fetch-site"];
  if (
    typeof secFetchSite === "string" &&
    secFetchSite.toLowerCase() === "cross-site"
  ) {
    res.status(403).json({ error: "Cross-site requests are forbidden" });
    return false;
  }

  const origin = req.headers.origin;
  if (typeof origin === "string" && origin.length > 0) {
    if (!isAllowedOrigin(origin, req)) {
      res.status(403).json({ error: "Forbidden request origin" });
      return false;
    }
    return true;
  }

  const referer = req.headers.referer;
  if (typeof referer === "string" && referer.length > 0) {
    try {
      const refOrigin = new URL(referer).origin;
      if (!isAllowedOrigin(refOrigin, req)) {
        res.status(403).json({ error: "Forbidden request referer" });
        return false;
      }
      return true;
    } catch {
      res.status(403).json({ error: "Invalid request referer" });
      return false;
    }
  }

  if (requireExplicitOrigin) {
    res.status(403).json({
      error:
        "Forbidden: cookie-authenticated mutations require an allowed Origin or Referer header",
    });
    return false;
  }

  return true;
}

/**
 * Protect sensitive configuration reads (GET /api/config exposes SSH users, hosts,
 * private IPs, and notes — P0-3, P1-1 privilege separation).
 */
function verifyConfigReadAuth(
  req: express.Request,
  res: express.Response,
): boolean {
  const auth = resolveRequestAuth(req);

  if (API_TOKEN.length > 0) {
    if (auth.role === "admin") return true;
    if (auth.role === "read") {
      res.status(403).json({
        error: "Forbidden: admin token (POLYDASH_TOKEN) required for GET /api/config",
      });
      return false;
    }
    res.setHeader("WWW-Authenticate", "Bearer");
    res.status(401).json({
      error: "Unauthorized: valid admin Bearer token or session required",
    });
    return false;
  }

  if (!IS_LOOPBACK_BIND) {
    res.status(403).json({
      error:
        "GET /api/config is disabled on non-loopback binds unless POLYDASH_TOKEN is configured",
    });
    return false;
  }

  if (AUTH_READ || auth.role === "read") {
    res.status(403).json({
      error:
        "Forbidden: read-only credentials cannot access GET /api/config (configure POLYDASH_TOKEN for admin access)",
    });
    return false;
  }

  return true;
}

function requireAdminAuth(
  req: express.Request,
  res: express.Response,
  actionLabel = "admin actions",
): boolean {
  const auth = resolveRequestAuth(req);

  // 1. CSRF defense: reject cross-site requests and require allowed Origin/Referer on cookie-authenticated mutations
  if (!verifyCsrfOrigin(req, res, auth.via === "cookie")) {
    return false;
  }

  // 2. Admin role enforcement (POLYDASH_READ_TOKEN / read sessions are strictly rejected with 403)
  if (API_TOKEN.length > 0) {
    if (auth.role === "admin") return true;
    if (auth.role === "read") {
      res.status(403).json({
        error: `Forbidden: admin token (POLYDASH_TOKEN) required for ${actionLabel}`,
      });
      return false;
    }
    res.setHeader("WWW-Authenticate", "Bearer");
    res.status(401).json({
      error: "Unauthorized: valid admin Bearer token or session required",
    });
    return false;
  }

  if (!IS_LOOPBACK_BIND) {
    res.status(403).json({
      error:
        `${actionLabel} disabled on non-loopback binds unless POLYDASH_TOKEN is configured`,
    });
    return false;
  }

  if (AUTH_READ || auth.role === "read") {
    res.status(403).json({
      error:
        `Forbidden: read-only credentials cannot perform ${actionLabel} (configure POLYDASH_TOKEN for admin access)`,
    });
    return false;
  }

  return true;
}

function verifyMutationAuth(
  req: express.Request,
  res: express.Response,
): boolean {
  if (IS_DEMO_MODE) {
    res.status(403).json({
      error: "Node mutations are disabled in demo mode (POLYDASH_DEMO=1)",
    });
    return false;
  }

  return requireAdminAuth(req, res, "node mutations");
}

let configStore: ConfigStore;
let clusterManager: ClusterManager | DemoClusterManager;

if (IS_DEMO_MODE) {
  const demo = createDemoCluster();
  configStore = demo.configStore;
  clusterManager = demo.clusterManager;
} else {
  configStore = new ConfigStore();
  clusterManager = new ClusterManager(configStore);
}

const app = express();

// Strict CORS: allow only exact same-origin / explicitly configured allowlist origins (never wildcard *)
app.use((req, res, next) => {
  const origin = req.headers.origin;
  if (typeof origin === "string" && origin.length > 0) {
    res.setHeader("Vary", "Origin");
    if (isAllowedOrigin(origin, req)) {
      res.setHeader("Access-Control-Allow-Origin", origin);
      res.setHeader("Access-Control-Allow-Credentials", "true");
      res.setHeader(
        "Access-Control-Allow-Methods",
        "GET, POST, PATCH, DELETE, OPTIONS",
      );
      res.setHeader(
        "Access-Control-Allow-Headers",
        "Content-Type, Authorization",
      );
      if (req.method === "OPTIONS") {
        res.sendStatus(204);
        return;
      }
    } else if (req.method === "OPTIONS") {
      res.sendStatus(403);
      return;
    }
  } else if (req.method === "OPTIONS") {
    res.sendStatus(204);
    return;
  }
  next();
});

// Optional full read authentication mode (P0-3, P1-1, P1-2, P2-4: POLYDASH_AUTH_READ=1|true|yes)
// Guards /api/* endpoints (except /api/health and /api/auth/{status,session,logout}) AND root
// discovery documents (/llms.txt, /llms-full.txt, /AGENTS.md, /.well-known/agent.json) with a
// valid polydash_session cookie OR Authorization: Bearer <POLYDASH_READ_TOKEN|POLYDASH_TOKEN>.
const AUTH_READ_PUBLIC_API_PATHS = new Set([
  "/health",
  "/auth/status",
  "/auth/session",
  "/auth/logout",
]);

const AUTH_READ_PROTECTED_DISCOVERY_PATHS = [
  "/llms.txt",
  "/llms-full.txt",
  "/AGENTS.md",
  "/.well-known/agent.json",
] as const;

function requireReadAuth(
  req: express.Request,
  res: express.Response,
  next: express.NextFunction,
): void {
  if (req.method === "OPTIONS") {
    next();
    return;
  }
  if (!HAS_ANY_AUTH_TOKEN) {
    res.status(503).json({
      error:
        "POLYDASH_AUTH_READ requires POLYDASH_READ_TOKEN or POLYDASH_TOKEN to be configured",
    });
    return;
  }
  const auth = resolveRequestAuth(req);
  if (!auth.authenticated) {
    res.setHeader("WWW-Authenticate", "Bearer");
    res.status(401).json({
      error: "Unauthorized: valid Bearer token or session cookie required",
    });
    return;
  }
  next();
}

if (AUTH_READ) {
  app.use("/api", (req, res, next) => {
    if (AUTH_READ_PUBLIC_API_PATHS.has(req.path)) {
      next();
      return;
    }
    requireReadAuth(req, res, next);
  });

  for (const discoveryPath of AUTH_READ_PROTECTED_DISCOVERY_PATHS) {
    app.use(discoveryPath, requireReadAuth);
  }
}

// Read-only Agent & Placement API (strict 16kb JSON body cap)
app.use(
  "/api/agent",
  createAgentApiRouter(clusterManager, configStore, {
    readAuthRequired: AUTH_READ && HAS_ANY_AUTH_TOKEN,
  }),
);
// HTTP Agent Discovery docs (/llms.txt, /llms-full.txt, /AGENTS.md, /.well-known/agent.json)
app.use(
  "/",
  createAgentDiscoveryRouter(clusterManager, {
    readAuthRequired: AUTH_READ && HAS_ANY_AUTH_TOKEN,
  }),
);

// P1-3: Support both application/json and application/*+json
app.use(
  express.json({
    limit: "256kb",
    type: ["application/json", "application/*+json"],
  }),
);

// Browser session & single-use WS ticket auth endpoints (P1-1, P1-2)
app.get("/api/auth/status", (req, res) => {
  res.setHeader("Cache-Control", "no-store");
  const auth = resolveRequestAuth(req);
  const adminEnabled =
    !IS_DEMO_MODE &&
    (API_TOKEN.length > 0 || (IS_LOOPBACK_BIND && !AUTH_READ));
  const payload: AuthStatusResponse = {
    authReadRequired: AUTH_READ,
    authenticated: auth.authenticated,
    role: auth.role,
    adminEnabled,
    hasReadToken: READ_TOKEN.length > 0,
  };
  res.json(payload);
});

app.post("/api/auth/session", (req, res) => {
  res.setHeader("Cache-Control", "no-store");
  if (!verifyCsrfOrigin(req, res, false)) return;
  if (!HAS_ANY_AUTH_TOKEN) {
    res.status(503).json({
      error: "No authentication token is configured on the server",
    });
    return;
  }
  if (!isPlainObject(req.body) || typeof req.body.token !== "string") {
    res.status(400).json({ error: "Request body must include string 'token'" });
    return;
  }
  const token = req.body.token.trim();
  const role = token ? matchTokenRole(token) : null;
  if (!role) {
    res.status(401).json({ error: "Invalid access token" });
    return;
  }

  // Rotate any prior session to prevent session fixation and revoke its WS tickets/sockets
  const prevCookies = parseCookies(req.headers.cookie);
  const prevSid = prevCookies[SESSION_COOKIE_NAME];
  if (prevSid) {
    sessions.delete(prevSid);
    revokeSessionArtifacts(prevSid);
  }

  const sessionId = createSession(role);
  const secure = isSecureRequest(req);
  res.setHeader(
    "Set-Cookie",
    buildSessionCookie(
      sessionId,
      Math.max(1, Math.ceil(SESSION_TTL_MS / 1000)),
      secure,
    ),
  );
  const payload: AuthSessionResponse = { ok: true, role };
  res.json(payload);
});

app.post("/api/auth/logout", (req, res) => {
  res.setHeader("Cache-Control", "no-store");
  const cookies = parseCookies(req.headers.cookie);
  const sid = cookies[SESSION_COOKIE_NAME];
  if (!verifyCsrfOrigin(req, res, Boolean(sid))) return;
  if (sid) {
    sessions.delete(sid);
    revokeSessionArtifacts(sid);
  }
  const secure = isSecureRequest(req);
  res.setHeader("Set-Cookie", buildSessionCookie("", 0, secure));
  res.json({ ok: true });
});

app.post("/api/auth/ws-ticket", (req, res) => {
  res.setHeader("Cache-Control", "no-store");
  const auth = resolveRequestAuth(req);
  if (!verifyCsrfOrigin(req, res, auth.via === "cookie")) return;

  if (AUTH_READ) {
    if (!HAS_ANY_AUTH_TOKEN) {
      res.status(503).json({
        error:
          "POLYDASH_AUTH_READ requires POLYDASH_READ_TOKEN or POLYDASH_TOKEN to be configured",
      });
      return;
    }
    if (!auth.authenticated) {
      res.setHeader("WWW-Authenticate", "Bearer");
      res.status(401).json({
        error: "Unauthorized: valid Bearer token or session cookie required",
      });
      return;
    }
  }

  const ticketRole: Exclude<AuthRole, "none"> =
    auth.role === "admin" ? "admin" : "read";
  const boundSessionId = auth.via === "cookie" ? auth.sessionId : null;
  const payload = mintWsTicket(ticketRole, boundSessionId);
  res.json(payload);
});

app.get("/api/health", (_req, res) => {
  const snap = clusterManager.getLastSnapshot();
  res.json({
    ok: true,
    version: snap.version,
    demo: IS_DEMO_MODE || undefined,
    uptimeSec: Math.floor((Date.now() - STARTED_AT) / 1000),
    nodesOnline: snap.summary.nodesOnline,
    nodesTotal: snap.summary.nodesTotal,
    enginesOnline: snap.summary.enginesOnline,
  });
});

app.get("/api/snapshot", (_req, res) => {
  res.json(clusterManager.getLastSnapshot());
});

app.get("/api/energy", (req, res) => {
  res.setHeader("Cache-Control", "no-store");

  const rawPeriod = req.query.period;
  let period: EnergyPeriodPreset = "7d";
  if (rawPeriod !== undefined) {
    if (typeof rawPeriod !== "string" || !isValidEnergyPeriodPreset(rawPeriod.trim())) {
      res.status(400).json({
        error:
          "Invalid 'period' query parameter (expected today, yesterday, 7d, 30d, month, or custom)",
      });
      return;
    }
    period = rawPeriod.trim() as EnergyPeriodPreset;
  }

  const rawVendor = req.query.vendor;
  let vendor: EnergyVendorFilter = "all";
  if (rawVendor !== undefined) {
    if (typeof rawVendor !== "string" || !isValidEnergyVendorFilter(rawVendor.trim().toLowerCase())) {
      res.status(400).json({
        error:
          "Invalid 'vendor' query parameter (expected all, nvidia, apple, or amd)",
      });
      return;
    }
    vendor = rawVendor.trim().toLowerCase() as EnergyVendorFilter;
  }

  const rawFrom = req.query.from;
  const rawTo = req.query.to;
  if (
    (rawFrom !== undefined && typeof rawFrom !== "string") ||
    (rawTo !== undefined && typeof rawTo !== "string")
  ) {
    res.status(400).json({
      error: "Query parameters 'from' and 'to' must be YYYY-MM-DD strings",
    });
    return;
  }

  const result = clusterManager.getEnergyReport({
    period,
    fromDate: typeof rawFrom === "string" ? rawFrom : undefined,
    toDate: typeof rawTo === "string" ? rawTo : undefined,
    vendor,
  });
  if (!result.ok) {
    res.status(400).json({ error: result.error });
    return;
  }
  res.json(result.report);
});

app.get("/api/comparisons", (req, res) => {
  res.setHeader("Cache-Control", "no-store");
  const result = clusterManager.getComparisonReport(
    req.query as Record<string, unknown>,
  );
  if (!result.ok) {
    res.status(400).json({ error: result.error });
    return;
  }
  res.json(result.report);
});

app.get("/api/achievements", (_req, res) => {
  res.setHeader("Cache-Control", "no-store");
  res.json(clusterManager.getAchievementsReport());
});

app.get(
  "/api/storage",
  createStorageApiHandler(() => clusterManager.getLastSnapshot(), {
    getModelInventories: () => clusterManager.getModelInventories(),
    getConfigs: () => configStore.getNodes(),
  }),
);

app.post("/api/storage/refresh", (req, res, next) => {
  res.setHeader("Cache-Control", "no-store");
  if (!verifyMutationAuth(req, res)) return;
  if (!(clusterManager instanceof ClusterManager)) {
    res.status(403).json({
      error: "Model cache refresh is disabled in demo mode (POLYDASH_DEMO=1)",
    });
    return;
  }
  const handler = createStorageRefreshHandler((nowMs) =>
    clusterManager.refreshModelInventories(nowMs),
  );
  handler(req, res, next);
});

app.get("/api/pricing", (_req, res) => {
  res.setHeader("Cache-Control", "no-store");
  res.json(clusterManager.getPricingState());
});

app.post("/api/pricing/refresh", async (req, res) => {
  res.setHeader("Cache-Control", "no-store");
  if (!requireAdminAuth(req, res, "pricing refresh")) return;
  if (IS_DEMO_MODE || !(clusterManager instanceof ClusterManager)) {
    res.status(400).json({
      error: "OpenRouter pricing refresh is disabled in demo mode (POLYDASH_DEMO=1)",
    });
    return;
  }
  if (!clusterManager.isPricingSyncEnabled()) {
    res.status(400).json({
      error: "OpenRouter pricing sync is disabled (POLYDASH_OPENROUTER_PRICING=0)",
    });
    return;
  }
  const result = await clusterManager.refreshPricing(false);
  if (result.rateLimited) {
    const retryAfterSec = Math.max(
      1,
      Math.ceil((result.retryAfterMs ?? 60_000) / 1000),
    );
    res.setHeader("Retry-After", String(retryAfterSec));
    res.status(429).json({
      error: `OpenRouter pricing refresh rate-limited; retry in ${retryAfterSec}s`,
      retryAfterMs: result.retryAfterMs ?? retryAfterSec * 1000,
      state: result.state,
    });
    return;
  }
  if (!result.ok) {
    res.status(502).json({
      error: result.state.lastError ?? "Failed to refresh OpenRouter pricing",
      state: result.state,
    });
    return;
  }
  res.json(result.state);
});

app.get("/api/nodes/:id/history", (req, res) => {
  const nodeId = req.params.id;
  const rangeParam = req.query.range === "24h" ? "24h" : "2h";
  const { cursor, ...history } = historySince(
    clusterManager.getNodeHistory(nodeId, rangeParam),
    req.query.since,
  );
  if (cursor) res.setHeader(NODE_HISTORY_CURSOR_HEADER, cursor);
  const payload: NodeHistoryResponse = { nodeId, range: rangeParam, ...history };
  res.json(payload);
});

app.get("/api/config", (req, res) => {
  if (!verifyConfigReadAuth(req, res)) return;
  res.json(configStore.getRedacted());
});

function handleConfigError(err: unknown, res: express.Response): void {
  const msg = err instanceof Error ? err.message : String(err);
  if (err instanceof ConfigNotFoundError) {
    res.status(404).json({ error: msg });
  } else if (err instanceof ConfigPersistenceError) {
    res.status(500).json({ error: msg });
  } else if (err instanceof ConfigValidationError) {
    res.status(400).json({ error: msg });
  } else {
    res.status(400).json({ error: msg });
  }
}

app.post("/api/nodes", (req, res) => {
  if (!verifyMutationAuth(req, res)) return;
  try {
    const node = configStore.addNode(req.body);
    clusterManager.syncCollectors();
    clusterManager.triggerRefresh(node.id);
    res.status(201).json(redactNodeConfig(node));
  } catch (err) {
    handleConfigError(err, res);
  }
});

app.post("/api/nodes/reorder", (req, res) => {
  if (!verifyMutationAuth(req, res)) return;
  try {
    if (!isPlainObject(req.body) || !Array.isArray(req.body.orderedIds)) {
      res.status(400).json({
        error:
          "Request body must be a JSON object with an 'orderedIds' array of node IDs",
      });
      return;
    }
    configStore.reorderNodes(req.body.orderedIds);
    clusterManager.syncCollectors();
    clusterManager.triggerRefresh();
    res.json({ ok: true, config: configStore.getRedacted() });
  } catch (err) {
    handleConfigError(err, res);
  }
});

app.patch("/api/nodes/:id", (req, res) => {
  if (!verifyMutationAuth(req, res)) return;
  try {
    const node = configStore.updateNode(req.params.id, req.body);
    clusterManager.syncCollectors();
    clusterManager.triggerRefresh(node.id);
    res.json(redactNodeConfig(node));
  } catch (err) {
    handleConfigError(err, res);
  }
});

app.delete("/api/nodes/:id", (req, res) => {
  if (!verifyMutationAuth(req, res)) return;
  try {
    const removed = configStore.removeNode(req.params.id);
    if (!removed) {
      res.status(404).json({ error: `Node '${req.params.id}' not found` });
      return;
    }
    clusterManager.syncCollectors();
    res.json({ ok: true, id: req.params.id });
  } catch (err) {
    handleConfigError(err, res);
  }
});

app.post("/api/power-meters", (req, res) => {
  if (!verifyMutationAuth(req, res)) return;
  try {
    if (!isPlainObject(req.body)) {
      res.status(400).json({ error: "Request body must be a JSON object" });
      return;
    }
    const meter = configStore.addPowerMeter(req.body);
    clusterManager.syncCollectors();
    clusterManager.triggerPowerMeterRefresh(meter.id);
    res.status(201).json(redactPowerMeterConfig(meter));
  } catch (err) {
    handleConfigError(err, res);
  }
});

app.patch("/api/power-meters/:id", (req, res) => {
  if (!verifyMutationAuth(req, res)) return;
  try {
    if (!isPlainObject(req.body)) {
      res.status(400).json({ error: "Request body must be a JSON object" });
      return;
    }
    const meter = configStore.updatePowerMeter(req.params.id, req.body);
    clusterManager.syncCollectors();
    clusterManager.triggerPowerMeterRefresh(meter.id);
    res.json(redactPowerMeterConfig(meter));
  } catch (err) {
    handleConfigError(err, res);
  }
});

app.delete("/api/power-meters/:id", (req, res) => {
  if (!verifyMutationAuth(req, res)) return;
  try {
    const removed = configStore.deletePowerMeter(req.params.id);
    if (!removed) {
      res
        .status(404)
        .json({ error: `Power meter '${req.params.id}' not found` });
      return;
    }
    clusterManager.syncCollectors();
    res.json({ ok: true, id: req.params.id });
  } catch (err) {
    handleConfigError(err, res);
  }
});

// Serve built frontend SPA in production if web/dist exists
const webDistDir = path.resolve(process.cwd(), "web", "dist");
if (fs.existsSync(webDistDir)) {
  app.use(express.static(webDistDir));
  app.get("/{*splat}", (req, res, next) => {
    if (req.path.startsWith("/api/") || req.path === "/ws") {
      next();
      return;
    }
    const indexPath = path.join(webDistDir, "index.html");
    if (fs.existsSync(indexPath)) {
      res.sendFile(indexPath);
    } else {
      next();
    }
  });
}

const server = http.createServer(app);
const wss = new WebSocketServer({
  server,
  path: "/ws",
  maxPayload: WS_MAX_PAYLOAD_BYTES,
  handleProtocols: (protocols) => {
    // P1-2: NEVER accept or echo auth subprotocols (`bearer.*` / `polydash.auth.*`)
    for (const proto of protocols) {
      if (proto.startsWith("bearer.") || proto.startsWith("polydash.auth.")) {
        return false;
      }
    }
    const first = protocols.values().next();
    return first.done ? false : first.value;
  },
  verifyClient: (info, done) => {
    const secFetchSite = info.req.headers["sec-fetch-site"];
    if (
      typeof secFetchSite === "string" &&
      secFetchSite.toLowerCase() === "cross-site"
    ) {
      done(false, 403, "Cross-site WebSocket upgrade forbidden");
      return;
    }

    const rawOrigin = info.req.headers.origin ?? info.origin;
    if (rawOrigin !== undefined && !isAllowedOrigin(rawOrigin, info.req)) {
      done(false, 403, "Forbidden origin");
      return;
    }

    const qTicket = extractWsTicketParam(info.req);

    if (AUTH_READ) {
      if (!HAS_ANY_AUTH_TOKEN) {
        done(
          false,
          503,
          "POLYDASH_AUTH_READ requires POLYDASH_READ_TOKEN or POLYDASH_TOKEN",
        );
        return;
      }

      // 1. Single-use short-lived ?ticket=<ticket> (consumed immediately on upgrade)
      if (qTicket !== null) {
        const ticketRec = consumeWsTicket(qTicket);
        if (ticketRec) {
          wsReqSessionId.set(info.req, ticketRec.sessionId);
          done(true);
          return;
        }
        done(false, 401, "Unauthorized");
        return;
      }

      // 2. Authorization: Bearer <token> OR polydash_session HttpOnly cookie
      const auth = resolveRequestAuth(info.req);
      if (!auth.authenticated) {
        done(false, 401, "Unauthorized");
        return;
      }
      wsReqSessionId.set(
        info.req,
        auth.via === "cookie" ? auth.sessionId : null,
      );
    } else if (qTicket !== null) {
      // Consume ticket if supplied even when read auth is disabled
      consumeWsTicket(qTicket);
    }

    done(true);
  },
});

const wsAlive = new WeakMap<WebSocket, boolean>();
const WS_MAX_RESYNCS_PER_SEC = 5;

function isWsClientAuthorized(ws: WebSocket): boolean {
  const boundSid = wsSessionId.get(ws);
  if (boundSid && !lookupSession(boundSid)) {
    // Session expired: lookupSession already revoked tickets & closed socket
    return false;
  }
  return true;
}

const wsBroadcaster = new WsSnapshotBroadcaster<WebSocket>({
  getFallbackSnapshot: () => clusterManager.getLastSnapshot(),
  maxBufferedBytes: WS_MAX_BUFFERED_BYTES,
  isClientAuthorized: isWsClientAuthorized,
  onSendError: (err) => {
    console.warn("[ws] Send failed:", err.message);
  },
  maxResyncsPerSec: WS_MAX_RESYNCS_PER_SEC,
});

wss.on("error", (err) => {
  console.error("[ws] WebSocketServer error:", err);
});

wss.on("connection", (ws, req) => {
  const boundSid = wsReqSessionId.get(req) ?? null;
  wsReqSessionId.delete(req);
  if (boundSid !== null) {
    if (!lookupSession(boundSid)) {
      try {
        ws.close(4001, "Session ended");
      } catch {
        ws.terminate();
      }
      return;
    }
    wsSessionId.set(ws, boundSid);
    let set = sessionSockets.get(boundSid);
    if (!set) {
      set = new Set();
      sessionSockets.set(boundSid, set);
    }
    set.add(ws);
  }

  wsAlive.set(ws, true);

  ws.on("pong", () => {
    wsAlive.set(ws, true);
  });

  ws.on("error", (err) => {
    console.warn("[ws] Client socket error:", err.message);
  });

  ws.on("close", () => {
    wsAlive.delete(ws);
    wsBroadcaster.removeClient(ws);
    const sid = wsSessionId.get(ws);
    if (sid) {
      wsSessionId.delete(ws);
      const set = sessionSockets.get(sid);
      if (set) {
        set.delete(ws);
        if (set.size === 0) sessionSockets.delete(sid);
      }
    }
  });

  // Register client (protocol=2 opts into incremental histories; default protocol=1 stays legacy)
  // and immediately send its initial snapshot frame.
  const protocol = parseWsProtocolVersion(req.url);
  wsBroadcaster.addClient(ws, protocol);

  ws.on("message", (raw) => {
    try {
      const msg = JSON.parse(raw.toString()) as WsMessage;
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "ping") {
        wsBroadcaster.sendPong(ws);
      } else if (isWsResyncRequestMessage(msg)) {
        wsBroadcaster.handleResync(ws, msg);
      }
    } catch {
      // Ignore malformed client frames
    }
  });
});

// Heartbeat sweep to terminate half-open / unresponsive WS clients
const wsHeartbeatTimer = setInterval(() => {
  for (const client of wss.clients) {
    if (wsAlive.get(client) === false) {
      try {
        client.terminate();
      } catch {
        // Ignore terminate error
      }
      continue;
    }
    wsAlive.set(client, false);
    try {
      if (client.readyState === WebSocket.OPEN) {
        client.ping();
      }
    } catch {
      try {
        client.terminate();
      } catch {
        // Ignore
      }
    }
  }
}, WS_HEARTBEAT_INTERVAL_MS);
wsHeartbeatTimer.unref();

// Periodic session & WS ticket expiry sweep so expired cookie sessions immediately
// revoke outstanding tickets and close open cookie-derived WebSockets (P1-4).
const sessionSweepTimer = setInterval(() => {
  const now = Date.now();
  pruneExpiredSessions(now);
  pruneWsTickets(now);
}, SESSION_SWEEP_INTERVAL_MS);
sessionSweepTimer.unref();

clusterManager.onSnapshot((snapshot) => {
  wsBroadcaster.broadcastSnapshot(snapshot);
});

clusterManager.onActivity((event) => {
  wsBroadcaster.broadcastActivity(event);
});

server.listen(PORT, BIND_HOST, () => {
  console.log(
    `[polydash v${APP_VERSION}] Server listening on http://${BIND_HOST}:${PORT} (WS: /ws)`,
  );
  if (IS_DEMO_MODE) {
    console.log(
      "[polydash] DEMO MODE enabled (POLYDASH_DEMO=1): serving synthetic 6-node cluster (RFC 5737, zero real host data)",
    );
  }
  if (AUTH_READ) {
    if (HAS_ANY_AUTH_TOKEN) {
      console.log(
        `[polydash] Read authentication enabled (POLYDASH_AUTH_READ): session cookie or Bearer token (${READ_TOKEN ? "POLYDASH_READ_TOKEN / " : ""}${API_TOKEN ? "POLYDASH_TOKEN" : "no admin token"}) required for /api/* (except /api/health & /api/auth/{status,session,logout}), discovery docs (/llms.txt, /llms-full.txt, /AGENTS.md, /.well-known/agent.json), and /ws`,
      );
    } else {
      console.error(
        "[polydash] WARNING: POLYDASH_AUTH_READ set without POLYDASH_READ_TOKEN or POLYDASH_TOKEN — protected /api/*, discovery docs, and /ws will fail closed with 503",
      );
    }
  }
  if (!IS_LOOPBACK_BIND && !API_TOKEN) {
    console.warn(
      "[polydash] Non-loopback bind without POLYDASH_TOKEN: GET /api/config and mutating /api/nodes endpoints are disabled",
    );
  }
  clusterManager.start();
});

let shuttingDown = false;

async function shutdown(signal: string): Promise<void> {
  if (shuttingDown) return;
  shuttingDown = true;
  console.log(`\n[polydash] Received ${signal}, shutting down...`);
  clearInterval(wsHeartbeatTimer);
  clearInterval(sessionSweepTimer);

  // Hard failsafe exit if HTTP close or disk flush ever hangs beyond bounded budget
  const failsafe = setTimeout(() => {
    process.exit(0);
  }, SHUTDOWN_DISPOSE_TIMEOUT_MS + 1500);
  failsafe.unref();

  for (const client of wss.clients) {
    try {
      client.terminate();
    } catch {
      // Ignore
    }
  }
  wss.close();

  const serverClosed = new Promise<void>((resolve) => {
    server.close(() => resolve());
  });

  // P1-10 & P3: Await store flush (historyStore, tokenStore, activityStore) and warn if dirty stores remain
  const [disposeOutcome] = await Promise.allSettled([
    clusterManager.dispose(SHUTDOWN_DISPOSE_TIMEOUT_MS),
    Promise.race([
      serverClosed,
      new Promise<void>((resolve) => {
        const t = setTimeout(resolve, 1000);
        t.unref();
      }),
    ]),
  ]);

  if (disposeOutcome.status === "rejected") {
    console.warn(
      "[polydash] WARNING: Graceful shutdown store flush failed:",
      disposeOutcome.reason instanceof Error
        ? disposeOutcome.reason.message
        : disposeOutcome.reason,
    );
  } else {
    const val = disposeOutcome.value as unknown;
    if (
      val &&
      typeof val === "object" &&
      ("clean" in val || "dirtyStores" in val)
    ) {
      const disposeRes = val as { clean?: boolean; dirtyStores?: string[] };
      const dirtyStores = Array.isArray(disposeRes.dirtyStores)
        ? disposeRes.dirtyStores
        : [];
      if (disposeRes.clean === false || dirtyStores.length > 0) {
        console.warn(
          `[polydash] WARNING: Graceful shutdown could not flush dirty store(s) within ${SHUTDOWN_DISPOSE_TIMEOUT_MS}ms: ${dirtyStores.join(", ") || "unknown"}`,
        );
      }
    }
  }

  clearTimeout(failsafe);
  process.exit(0);
}

process.on("SIGINT", () => {
  void shutdown("SIGINT");
});
process.on("SIGTERM", () => {
  void shutdown("SIGTERM");
});
