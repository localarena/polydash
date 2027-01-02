# polydash Agent & Placement API (`/api/agent/*`)

A strictly **read-only**, token-efficient HTTP JSON API designed for lab agents, schedulers, and automation scripts to query machine availability, unified memory/storage headroom, Docker daemon readiness, RDMA interconnects, and live inference endpoints.

- **Base URL:** `POLYDASH_URL` — defaults to `http://127.0.0.1:5555` (`$POLYDASH_URL/api/agent`, or your configured `BIND_HOST:PORT`). Behind a reverse proxy, set `POLYDASH_PUBLIC_URL` so discovery docs emit canonical public URLs.
- **Authentication:** Unauthenticated by default for read-only discovery; when `POLYDASH_AUTH_READ=1` (or `true`/`yes`) is set alongside `POLYDASH_READ_TOKEN` and/or `POLYDASH_TOKEN`, every `/api/*` endpoint (except `/api/health` and `/api/auth/{status,session,logout}`), all root discovery docs (`/llms.txt`, `/llms-full.txt`, `/AGENTS.md`, `/.well-known/agent.json`), and `/ws` require authentication. Programmatic agents should send `Authorization: Bearer <POLYDASH_READ_TOKEN>` (least-privilege read-only; `POLYDASH_TOKEN` also works for reads and additionally unlocks admin `GET /api/config` and `/api/nodes` mutations). Browser UI clients authenticate with an `HttpOnly; SameSite=Strict` `polydash_session` cookie via `POST /api/auth/session` and obtain session-bound single-use 30s WebSocket tickets via `POST /api/auth/ws-ticket` (`/ws?ticket=<ticket>`; logout, session rotation, and expiry immediately close cookie-derived sockets and revoke tickets). Note that `GET /api/config` (which contains SSH usernames and host settings) is always restricted to admin credentials and rejects `POLYDASH_READ_TOKEN` with `403`, while per-node telemetry history is served at `GET /api/nodes/:id/history?range=2h|24h`.
- **HTTP Agent Discovery Docs** (served at runtime by the running instance — distinct from the repository root `AGENTS.md` setup playbook):
  - `GET /llms.txt` (`text/markdown`) — concise [`llmstxt.org`](https://llmstxt.org/) index
  - `GET /llms-full.txt` (`text/markdown`) — complete self-contained manual with schemas and `curl` recipes
  - `GET /AGENTS.md` (`text/markdown`) — runtime query & placement instructions for coding agents
  - `GET /.well-known/agent.json` (`application/json`) — well-known agent discovery card
  - `GET /api/agent/openapi.json` (`application/json`) — OpenAPI 3.1.0 specification
- **Global Coding-Agent Skill:** `~/.agents/skills/polydash/SKILL.md`
- **Validation:** Strict parameter and JSON body validation (`16kb` body cap). Accepts `application/json` and structured `+json` media types (e.g. `application/vnd.example+json`). Invalid parameters return HTTP `400` with `{ "error": "..." }`; non-empty `POST /api/agent/placement` requests with a non-JSON `Content-Type` or unparsed body return HTTP `415`; unknown node lookups return HTTP `404` with `availableNodeIds`; ambiguous aliases (including case-folded ID collisions) return HTTP `409`.

---

## Endpoints Overview

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/agent` | Discovery document with live fleet counts (`nodesOnline`, `freeNodes`, `busyNodes`, `dockerReadyNodes`, `activeEndpoints`) and OpenAPI link |
| `GET` | `/api/agent/openapi.json` | Complete OpenAPI 3.1 JSON specification |
| `GET` | `/api/agent/nodes` | Concise summary of every node (no sparkline history arrays), with availability, memory, storage (including per-volume `fsType` and `scope: "local" \| "network"`), Docker, interconnect, engines, and health |
| `GET` | `/api/agent/nodes/:id` | Single node lookup (exact `id` prioritized first, then case-insensitive `name` with/without `.local` or `sshHost`; `409` on ambiguous alias) with optional requirement eligibility check |
| `GET` / `POST` | `/api/agent/placement` | Workload placement solver (single-node or multi-node connected RDMA peer groups) with ranked `eligible` candidates and structured `ineligible[].reasons` |
| `GET` | `/api/agent/endpoints` | Live inference endpoint catalog filterable by model, backend, node, reachability, and active traffic |
| `GET` | `/api/agent/models` | Unified catalog of opt-in (`scanModelCaches: true`) on-disk cached models and live-served engine models with independent `cached`/`catalog`/`loaded`/`active` states (`?model=`, `?format=`, `?node=`, `?state=`) |

---

## Availability Classification

Every node summary includes `availability` and `busyReasons`:

- **`offline`**: Node is offline, sleeping, or still initializing.
- **`stale`**: Telemetry is older than the staleness window or the collector marked the last sample stale.
- **`unknown`**: Node is online and fresh, but required GPU utilization telemetry is missing (`null`), so free status cannot be verified.
- **`busy`**: GPU utilization `>= 50%`, OR active inference requests `> 0`, OR part of an active Tensor Parallel (TP) group whose head/peer is busy.
- **`active`**: GPU utilization `> 15%` (or TP peer `> 15%`) without meeting `busy` criteria.
- **`free`**: Online, fresh telemetry, known GPU utilization `<= 15%`, and `0` active requests.

Nodes opted into `sleepTolerant: true` in `config/nodes.json` emit `"sleepTolerant": true` on `/api/agent/nodes` and `/api/agent/nodes/:id` (omitted when `false`/unset). This flag only suppresses critical `"Node unreachable"` alerts and critical outage activity spam when the node goes offline — `status: "offline"`, `stale: true`, `availability: "offline"`, `freeOnly=true`, `requireFree=true` placement, and `reachableOnly=true` endpoint filtering remain strictly honest.

---

## Copy-Pasteable `curl` Examples

### 1. Quick cluster discovery & live counts

```bash
curl -s http://127.0.0.1:5555/api/agent | jq '{cluster, openapiUrl}'
```

### 2. List all currently free machines

```bash
curl -s 'http://127.0.0.1:5555/api/agent/nodes?freeOnly=true' \
  | jq '.nodes[] | {id, platform, availability, memAvailGiB: .memory.availableGiB, diskAvailGiB: .storage.availableGiB, docker: .docker.canHostContainer}'
```

### 3. Check which machines can host a Docker container right now

```bash
curl -s 'http://127.0.0.1:5555/api/agent/nodes?dockerOnly=true' \
  | jq '.nodes[] | {id, availability, docker}'
```

### 4. Inspect a single node & check if it meets specific requirements

Prioritizes exact `id` match first, then matches `name` (with or without `.local`) or `sshHost` (case-insensitive):

```bash
curl -s 'http://127.0.0.1:5555/api/agent/nodes/studio-1?minAvailableMemoryGiB=200&requireDocker=true&requireFree=true' \
  | jq '{id: .node.id, availability: .node.availability, check}'
```

### 5. Find a free machine with ≥ 100 GiB RAM, ≥ 500 GiB disk, and Docker ready

Via `GET`:

```bash
curl -s 'http://127.0.0.1:5555/api/agent/placement?minAvailableMemoryGiB=100&minAvailableStorageGiB=500&requireDocker=true&prefer=memory' \
  | jq '{ok, recommended: (.recommended | {id: .node.id, score, summary}), ineligible}'
```

Via `POST` (JSON body — requires `Content-Type: application/json`):

```bash
curl -s -X POST http://127.0.0.1:5555/api/agent/placement \
  -H 'Content-Type: application/json' \
  -d '{
    "minAvailableMemoryGiB": 100,
    "minAvailableStorageGiB": 500,
    "requireFree": true,
    "requireDocker": true,
    "prefer": "memory"
  }' | jq '{ok, recommended: (.recommended | {id: .node.id, score, summary}), ineligible}'
```

### 6. Check a specific storage mount (e.g. `/Volumes/Models`)

```bash
curl -s 'http://127.0.0.1:5555/api/agent/placement?mount=/Volumes/Models&minAvailableStorageGiB=500&requireFree=false' \
  | jq '{ok, eligible: [.eligible[] | {id: .node.id, score, summary}], ineligible}'
```

### 7. Find a 2-node connected RDMA pair (RoCEv2 or TB5 RDMA)

When `minNodes > 1`, the solver finds the highest-scoring connected peer group over **confirmed** live RoCEv2 or Thunderbolt 5 RDMA links and returns it in `recommendedGroup`. If no valid group can be formed, `ok` is `false`, `recommended` is `null`, and `groupFailureReason` explains why:

```bash
curl -s -X POST http://127.0.0.1:5555/api/agent/placement \
  -H 'Content-Type: application/json' \
  -d '{
    "minNodes": 2,
    "requireRdma": true,
    "requireFree": true,
    "minAvailableMemoryGiB": 80,
    "prefer": "balanced"
  }' | jq '{ok, recommendedGroup: (.recommendedGroup | {nodeIds, interconnect, connected, totalAvailableMemoryGiB, summary}), groupFailureReason, ineligible}'
```

### 8. Discover live, network-reachable inference endpoints

All network-reachable endpoints on fresh online nodes (excludes offline/stale nodes, SSH-tunnel-only or HTTP-unverified discoveries without `directHttpReachable: true`, loopback-only engines, and sidecars):

```bash
curl -s 'http://127.0.0.1:5555/api/agent/endpoints?reachableOnly=true' \
  | jq '.endpoints[] | {nodeId, backend, model, endpoint, decodeTps, activeRequests, slotsAvailable}'
```

Filter by model substring (case-insensitive — matches display `model`, `models`, AND routable `servedModel` / `servedModels`) or backend (22 supported backends: `ds41-fast`, `tensorfold`, `hyperflare`, `nemochonk`, `strata`, `tundra`, `splash`, `mtplx`, `nativ`, `lucebox`, `mlx-serve`, `omlx`, `sushi`, `anemll-forge`, `kaillm`, `vllm`, `sglang`, `llama.cpp`, `ollama`, `comfyui`, `localcode`, and `openai-compat`; legacy alias `flare` maps to `hyperflare`):

```bash
curl -s 'http://127.0.0.1:5555/api/agent/endpoints?model=qwen&reachableOnly=true' | jq .
curl -s 'http://127.0.0.1:5555/api/agent/endpoints?backend=hyperflare,kaillm,nativ,lucebox,mlx-serve,omlx&activeOnly=true' | jq .
```

For **kaiLLM** (`backend: "kaillm"`), when the default served name `"kaillm"` is paired with a verified GGUF model filename, `model` shows the human-readable GGUF name (e.g. `Qwen4-35B-A3B`) while `servedModel` / `servedModels` preserves the routable OpenAI API model ID (`"kaillm"`) on both `/api/agent/nodes` and `/api/agent/endpoints`. Filter with `?model=` using either the display name or `"kaillm"`, and send `servedModel ?? model` in OpenAI `/v1/chat/completions` requests.

For **Nativ**, use `?backend=nativ` to include loopback-only Mac servers. Check `activeRequests` during generation. Nativ records token counts and timings when a request finishes. `residentModels` only includes loaded models.

For **Splash** (`backend: "splash"`), use `?backend=splash` to discover Apple Silicon Splash servers (default port `8000`). `residentModels` is emptied when idle weight release (`weights.released: true`) frees GPU weights, and live decode/prefill TPS reports `0` while idle rather than lifetime averages.

For **MTPLX** (`backend: "mtplx"`), use `?backend=mtplx` to discover Apple Silicon MTPLX servers (default port `8000`, native MTP & DFlash2 block-drafter). Live decode/prefill TPS reflects active in-flight streams and reports `0` when idle (keeping last-turn speeds in `extra.lastDecodeTps` / `extra.lastPrefillTps`), while cumulative token totals anchor strictly on monotonic `lifetime` counters.

For **LuceBox** appliances (`platform: "lucebox"`), both `connection: "http"` (zero-SSH appliance mode) and `connection: "ssh"` (zero-sudo AMD `amdgpu`/`hwmon` dual-GPU, CPU, power, temps, fans, and SSH-tunneled `luce_server` `/props` + `/status/json` telemetry) are supported (`connection: "local"` is rejected for `lucebox`, and `connection: "http"` is restricted to `lucebox` and `http-endpoint`). Both modes expose `webUiUrl` (e.g. `http://192.0.2.50:7744`) and `backend: "lucebox"` engine summaries. In **HTTP mode**, `polydash` polls `host:apiPort` (e.g. `http://192.0.2.50:8081`) for `/health`, `/v1/models`, and optional `/v1/lucebox/thermal` (active/queued requests, phase, live/EMA TPS) & `/v1/residency` (resident VRAM/GTT per GPU); because Bearer keys travel over plaintext HTTP, only configure `apiKey` on a trusted private LAN/overlay (`0600` `config/nodes.json`, bound to `platform: "lucebox"` + `connection: "http"` and `(host, apiPort)`, cleared automatically on `http -> ssh` or platform switch, redacted from `GET /api/config`, and never exposed on `/api/agent/*`). Because HTTP mode does not expose host GPU util/CPU/RAM counters, an active HTTP-only LuceBox reports `availability: "busy"` while an idle HTTP-only LuceBox reports `availability: "unknown"` (excluded from `requireFree=true` placement unless `requireFree=false`). In **SSH mode**, real AMD GPU utilization (`gpu.utilPct`), per-GPU devices, unified/GTT memory, CPU, thermals, and storage are reported so placement and availability (`free` / `active` / `busy`) work just like Linux GPU nodes.

For **HTTP-Only Inference Endpoints** (`platform: "http-endpoint"`, `connection: "http"` only), `polydash` polls standalone OpenAI-compatible, TensorFold, or Prometheus-enabled HTTP servers directly without SSH (`apiPort` defaults to `8080`, optional `webUiPort`, `llmPorts`, `extraPorts`, `ignoredPorts`). An optional plaintext HTTP Bearer `apiKey` may be configured on a trusted private LAN/overlay (`0600` `config/nodes.json`, origin-scoped strictly to `(host, effective apiPort)` and never sent to `llmPorts`/`extraPorts`/`webUiPort`, cleared automatically on platform switch, redacted from `GET /api/config`, and never exposed on `/api/agent/*`). Unavailable host hardware telemetry remains honestly `null`, so idle endpoints report `availability: "unknown"` while active endpoints report `availability: "busy"`.

### 9. Query opt-in cached and live-served models

Returns unified model presence across nodes without exposing raw filesystem paths or non-opted-in local caches (`?model=`, `?format=gguf|mlx|safetensors|ollama|pytorch|unknown`, `?node=`, `?state=cached|catalog|loaded|active`):

```bash
curl -s 'http://127.0.0.1:5555/api/agent/models?state=cached' \
  | jq '.models[] | {nodeId, displayName, format, quantization, rootLabel, logicalBytes, states}'
```

### 10. Fetch the OpenAPI 3.1 schema

```bash
curl -s http://127.0.0.1:5555/api/agent/openapi.json | jq '{openapi, info, paths: (.paths | keys)}'
```

### 11. Authenticated requests when `POLYDASH_AUTH_READ=1` is enabled

When `POLYDASH_AUTH_READ=1` is active, root discovery docs (`/llms.txt`, `/llms-full.txt`, `/AGENTS.md`, `/.well-known/agent.json`) and `/api/*` (except `/api/health` and `/api/auth/{status,session,logout}`) require a valid Bearer token (`POLYDASH_READ_TOKEN` or `POLYDASH_TOKEN`) or browser session cookie:

```bash
AUTH=(-H "Authorization: Bearer ${POLYDASH_READ_TOKEN}")

# Fetch protected discovery doc & fleet summary
curl -s "${AUTH[@]}" http://127.0.0.1:5555/llms.txt | head -n 20
curl -s "${AUTH[@]}" http://127.0.0.1:5555/api/agent | jq '.cluster'

# Authenticated placement query & per-node telemetry history
curl -s "${AUTH[@]}" -X POST http://127.0.0.1:5555/api/agent/placement \
  -H 'Content-Type: application/json' \
  -d '{"minAvailableMemoryGiB": 64, "requireFree": true}' | jq '{ok, recommended: .recommended.node.id}'
curl -s "${AUTH[@]}" 'http://127.0.0.1:5555/api/nodes/spark-1/history?range=2h' | jq '{nodeId, count: (.points | length)}'
```

---

## Placement Constraints Reference (`GET` & `POST /api/agent/placement`)

All numeric resource thresholds (`minAvailableMemoryGiB`, `minAvailableStorageGiB`) are evaluated against **raw byte counts** (never rounded display GiB).

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `minAvailableMemoryGiB` | `number` (`>= 0`) | `null` | Minimum available unified/system memory in GiB (checked against raw `availableBytes`) |
| `minAvailableStorageGiB` | `number` (`>= 0`) | `null` | Minimum available storage in GiB on target mount (checked against raw `availBytes`; defaults to primary local volume with `scope !== "network"`) |
| `mount` | `string` (starts with `/`) | main local volume | Specific mount to check (`/` on Linux/DGX, `/System/Volumes/Data` or `/` on macOS by default; excludes `scope: "network"` unless explicitly named) |
| `requireFree` | `boolean` | `true` | Requires online, fresh telemetry, known GPU util `<= maxGpuUtilPct`, active requests `<= maxActiveRequests`, no critical alerts, and no busy TP group |
| `maxGpuUtilPct` | `number` (`0..100`) | `15` if `requireFree`, else `null` | Maximum allowed GPU utilization percentage (inclusive `<=`) |
| `maxActiveRequests` | `integer` (`>= 0`) | `0` if `requireFree`, else `null` | Maximum allowed active inference requests (inclusive `<=`) |
| `requireDocker` | `boolean` | `false` | Requires `docker.canHostContainer === true` (daemon installed, running, node online & fresh) |
| `requireRdma` | `boolean` | `false` | Requires active confirmed RoCEv2 or TB5 RDMA ports (and a confirmed connected peer group when `minNodes > 1`) |
| `platform` | `string \| string[]` | `null` | Allowed platforms: `dgx-spark`, `apple-silicon`, `linux-gpu`, `lucebox`, `http-endpoint` |
| `exclude` | `string \| string[]` | `[]` | Node IDs, names, or SSH hosts to skip |
| `minNodes` | `integer` (`1..16`) | `1` | Number of nodes required; `> 1` populates `recommendedGroup` |
| `prefer` | `enum` | `"balanced"` | Ranking weights: `"memory"`, `"storage"`, `"gpu-headroom"`, or `"balanced"` |
