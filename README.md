# polydash

> [!WARNING]
> **Early Beta (`v0.1.0`) — Not Ready for Production Use**
>
> `polydash` is an early beta / experimental community preview provided **"as is"**, without warranty of any kind, express or implied (see [LICENSE](./LICENSE)). It is **not** intended or recommended for production, mission-critical, or public internet-exposed environments. You assume full responsibility and risk for any use, deployment, configuration, or operation of this software, and the authors and copyright holders (`Devocracy srl`) accept no responsibility or liability for any damages, outages, data loss, or security incidents arising from its use.
>
> We are releasing `polydash` early to invite feedback, bug reports, new engine integrations, and pull requests from the local-AI and homelab community — see [CONTRIBUTING.md](./CONTRIBUTING.md) to get involved!

Real-time telemetry dashboard and read-only agent placement API for heterogeneous AI compute clusters — combining **NVIDIA DGX Spark / Linux GPU** (GB10 Grace Blackwell, multi-GPU Linux workstations, dual-rail 200G RoCEv2) and **Apple Silicon** (Mac Studio / MacBook / Mac mini, Thunderbolt 5 RDMA, MLX & ANE) nodes alongside multi-engine LLM inference servers.

## AI-Assisted Setup (`AGENTS.md`)

Point any coding agent (**Codex, Claude Code, Antigravity, Cursor, Hermes**) at the repository setup playbook **[AGENTS.md](./AGENTS.md)** and ask:

> `"Read AGENTS.md and help me discover and configure my machines for polydash."`

The repository **[AGENTS.md](./AGENTS.md)** walks through discovering SSH/Tailscale/mDNS hosts, verifying passwordless `BatchMode=yes` SSH, checking zero-sudo Linux GPU and Apple Silicon (`mactop`) prerequisites, creating a private gitignored `config/nodes.json` (starting from [`config/nodes.example.json`](./config/nodes.example.json)), building and launching `polydash`, and connecting other lab agents.

> **Note:** Repository `./AGENTS.md` is the **setup & onboarding playbook**. Once running, `polydash` also serves a runtime **`GET /AGENTS.md`** endpoint (alongside `/llms.txt`, `/llms-full.txt`, `/.well-known/agent.json`, and `/api/agent/openapi.json`) tailored for agents querying live availability and workload placement.

## Screenshots

*All screenshots below are rendered from the built-in synthetic demo fleet (`POLYDASH_DEMO=1 npm start`) using synthetic documentation and example addresses.*

### Cluster Overview — Heterogeneous Fleet & 7-Tile KPI Strip
![Cluster Overview](docs/screenshots/overview.png)
*Live WebSocket overview showing 4× NVIDIA DGX Spark GB10 nodes (`spark-1`–`spark-4`, `DS41-Fast` TP=4 & `Hyperflare`) and 2× Apple Silicon nodes (`studio-1` M3 Ultra & `mini-ane` M6), clickable KPI tiles (`Decode`, `Prefill`, `Power`, `Unified Mem`, `Active / Queued`, `Tokens Tracked`, `Est. API Cost`), interconnect mini-map, token totals, and recent cluster activity.*

### Tokens Tracked & Hosted API Cost Comparison
![Tokens Tracked and Hosted API Cost Comparison](docs/screenshots/tokens.png)
*Cumulative token accounting with canonical uncached/cached/output splits, matched open-weight serverless API value, prefix/KV cache savings, frontier hosted API equivalents (**GPT-6.3 Astra**, **Gemini 4 Neon**, **Claude Opus 5.6**), projected local electricity with live power coverage pill (`Mixed · 6/6 fresh nodes (4 wall, 2 sensor)`), versioned pricing rate card with sources, and click-to-filter **Top Models by Cost**, **Top Models by Volume**, and **By Node & By Engine** breakdowns.*

### Power & Efficiency — Wall Meters & Learned Calibration
![Power and Efficiency](docs/screenshots/efficiency.png)
*Real-time fleet efficiency (`tok/s/W`, `J/tok`, `$/1M`), live efficiency vs. fleet power chart, local electricity vs. hosted API comparison, efficiency leaderboard across Wall AC meter groups (`TP=4`) and System DC nodes, and external smart-plug wall telemetry (`Meross LAN` Wall AC vs. on-board sensors, PSU/system overhead, and `Backup model ready` learned calibration).*

### Persisted UTC Energy History
![Persisted UTC Energy History](docs/screenshots/energy.png)
*Bounded UTC energy accounting showing measured kWh and computational electricity estimates (Flat What-If or dated tariff schedules), coincident peak power and coverage quality, daily energy stacked by measurement source (wall counter, integrated wall, unmetered component sensors), cumulative cost curve, UTC hourly energy heatmap (distinguishing measured hours, unobserved gaps, and future hours), and power vs. TP-deduped output token alignment.*

### Passive Inference Performance Comparisons
![Passive Inference Performance Comparisons](docs/screenshots/compare.png)
*Read-only observational cohorts grouped by model, quantization, engine version, hardware, TP layout, cache state, context, and concurrency — separating aggregate, direct 1-req, and estimated per-req throughput, non-averaged reported-window TTFT summaries, unblended Wall AC vs. Component Sensor aligned `Wh/1M` efficiency, A/B diff selection, and CSV/JSON exports.*

### Cluster Missions & Badges
![Cluster Missions and Badges](docs/screenshots/missions.png)
*80 passive cluster milestones across 8 categories (`Fleet`, `Tokens`, `Output`, `Hosted Equiv.`, `Energy`, `Speed`, `Caching`, `Craft`), XP rank progression (`12,075` total XP), "Up Next" closest milestones, retroactive history badges, tier and state filters, and collectible SVG medallions.*

### NVIDIA DGX Spark Node Detail (`GB10` + `DS41-Fast` TP=4)
![NVIDIA DGX Spark Node Detail](docs/screenshots/node-dgx.png)
*Per-node 2h/24h GPU & CPU telemetry, active compute processes, unified memory breakdown, and live `DS41-Fast` TP=4 head metrics (decode/prefill throughput, active slots, KV cache hit rate, MTP speculative decode acceptance, and TTFT).*

### Apple Silicon Node Detail (CPU Clusters, DRAM Bandwidth & ANE)
![Apple Silicon Node Detail](docs/screenshots/node-apple.png)
*Zero-sudo Apple Silicon hardware telemetry via `mactop` (with native macOS fallback): GPU utilization, live unified DRAM bandwidth (GB/s), per-cluster **Super / Performance / Efficiency (S/P/E)** core clocks & power, **Apple Neural Engine (ANE)** rail monitoring, and unified memory pressure.*

### Topology — Dual-Rail 200G RoCEv2 & 80G TB5 RDMA
![Topology](docs/screenshots/topology.png)
*Live cluster mesh diagram linking 4×200G dual-rail ConnectX-7 RoCEv2 peers, distributed Tensor-Parallel (`TP=4`) groups, confirmed 80G Thunderbolt 5 RDMA peer links, and per-port RDMA throughput & error counters.*

## Features

> Looking for the full scannable inventory of every shipped platform, engine, UI route, API endpoint, environment variable, and owning source file? See **[`docs/FEATURES.md`](./docs/FEATURES.md)** (canonical feature map for humans and coding agents — updated alongside PRs and verified in CI).

- **Heterogeneous Hardware Telemetry:** Zero-sudo multiplexed SSH, direct local execution, and HTTP appliance polling across **NVIDIA DGX Spark / Linux GPU** (`nvidia-smi` with multi-GPU aggregation, `/sys/class/hwmon`, ConnectX RoCEv2), **Apple Silicon** (per-cluster E/P/S CPU utilization & clocks, ANE rail telemetry, GPU/DRAM/package watts, and unified DRAM bandwidth via `mactop` with native macOS fallback), and **LuceBox** inference appliances (`platform: "lucebox"`, supporting both `connection: "http"` zero-SSH `:8081` API + `:7744` Manage polling and `connection: "ssh"` zero-sudo AMD `amdgpu`/`hwmon` dual-GPU, CPU, power, temps, fans, and loopback `luce_server` telemetry), plus storage mount headroom and live Docker daemon/container readiness.
- **Multi-Engine Inference Discovery (23 Backends):** Automatic port/process discovery and live throughput, slot, KV-cache, and MTP telemetry across **`ds41-fast`**, **`tensorfold`**, **`hyperflare`** ([`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference), with legacy `flare` compatibility), **`nemochonk`** ([`MiaAI-Lab/NemoChonk-Engine`](https://github.com/MiaAI-Lab/NemoChonk-Engine)), **`strata`** ([`Niko1221/Strata`](https://stratallm.org)), **`tundra`** ([`alesha-pro/Tundra`](https://github.com/alesha-pro/Tundra)), **`splash`** ([`incoai/splash`](https://github.com/incoai/splash)), **`mtplx`** ([`youssofal/MTPLX`](https://github.com/youssofal/MTPLX)), **`nativ`** ([Nativ](https://github.com/Neywa-Labs/nativ)), **`lucebox`** (LuceBox inference appliance over HTTP API or SSH-tunneled `luce_server`), **`mlx-serve`**, **`sushi`**, **`omlx`**, **`anemll-forge`**, **`kaillm`** ([kaiLLM](https://github.com/the-kaitchup/kaiLLM)), **`vllm`**, **`sglang`**, **`llama.cpp`**, **`ollama`**, **`localcode`**, **`comfyui`**, **`litellm`**, and generic **`openai-compat`** servers.
- **External Wall Power Meters & Learned Calibration Fallback (`/efficiency`):** Poll LAN smart plugs and energy meters (**Meross LAN**, **Shelly Gen2/PM**, **Tasmota**, **Home Assistant**, or **HTTP JSON**) to measure true AC wall draw alongside on-board sensor telemetry (`sensorPowerW` & `overheadW`) with zero double-counting, 2-poll outage/recovery alerts, origin-scoped `0600` secret storage (`node scripts/meross-key.mjs` retrieves Meross local keys without storing credentials), and passive per-meter linear wall-vs-sensor calibration fallback (`config/power-calibration.json`) that surfaces clearly labeled additive estimates during meter outages without modifying measured accounting.
- **Persisted UTC Energy Accounting & Historical AI Economics (`/energy`):** Bounded 7-day hourly and 90-day daily energy persistence (`config/energy.json`), cumulative counter deltas, 4-ledger separation between measured totals and estimated shared-wall allocations, dated tariff schedules, aligned kWh & USD per 1M output tokens, and strictly separate hypothetical hosted API comparisons.
- **Passive Inference Performance Comparisons (`/compare`):** Bounded 90-day UTC cohort rollups (`config/comparisons.json`) with active-only anti-replay gating across all 23 backends, separated aggregate vs. direct single-request vs. estimated per-request throughput, non-averaged reported-window TTFT summaries, basis-separated aligned energy efficiency, compatibility & engine-version diffs without unqualified winners, and formula-safe RFC 4180 CSV & JSON exports.
- **Cluster Missions & Badges (`/missions`):** 80 passive cluster milestones (10 per category across 8 categories) with crafted collectible SVG medallions, 8 rank tiers derived strictly from allowlisted badge IDs, silent retroactive history bootstrap, anchored 90-day streak rollover, and an accessible detail dialog.
- **Hosted API Cost Estimates & Token Analytics (`/tokens`):** Persistent per-node/engine/model token accounting, OpenRouter-standardized open-weight API cost equivalents (cached live sync from `https://openrouter.ai/api/v1/models` every 12 hours into `config/pricing-cache.json` with built-in snapshot fallback and `POLYDASH_OPENROUTER_PRICING=0` air-gap opt-out), KV/prefix cache savings, frontier hosted API comparisons, local electricity cost estimates, and interactive **Top Models by Cost** filtering.
- **Collector Health Diagnostics, KPI Drill-Downs & Interconnect Topology:** Inspect zero-extra-probe collector health diagnostics and cluster event timelines on `/activity`, drill into fleet-wide `/fleet/*` metric views directly from Overview KPI tiles, and visualize dual-rail 200G RoCEv2 rings, 80G Thunderbolt 5 RDMA meshes, and multi-node Tensor-Parallel (`TP`) head/follower groups on `/topology`.
- **Token-Efficient Agent & Placement API (`/api/agent/*`):** Strictly read-only HTTP JSON API for AI coding agents and schedulers — node availability, Docker readiness, single- and multi-node confirmed RDMA placement solving, and live network-reachable endpoint discovery.
- **Built-in HTTP Agent Discovery:** Serves `/llms.txt`, `/llms-full.txt`, `/AGENTS.md`, `/.well-known/agent.json`, and `/api/agent/openapi.json` directly from the running server.
- **Engine Integration Skill:** Includes [`.agents/skills/integrate-engine/SKILL.md`](./.agents/skills/integrate-engine/SKILL.md) so coding agents and contributors can quickly add new inference backends with full generation stats, KV/prefix cache, MTP, and token accounting.
- **Web UI, WS v2 Incremental Stream & Kiosk Mode:** Live WebSocket-streamed React 19 dashboard opting into versioned incremental history updates (`/ws?protocol=2`, cutting steady-state WS traffic by >75% with strict sequence/streamId validation and automatic full-snapshot recovery), featuring Overview, Engines, Tokens, Efficiency, Energy, Compare, Missions, Topology, Activity, Kiosk wall display, Command Palette (`⌘K`), first-run onboarding state, and 4 neutral themes (Dark, OLED, Light, White).

## Quick Start

Requires **Node.js 24+** (TypeScript runs natively via `node server/index.ts`).

```bash
git clone https://github.com/localarena/polydash.git && cd polydash
npm ci && npm --prefix web ci && npm run build
```

Try the synthetic 6-node demo fleet immediately with zero SSH configuration:

```bash
POLYDASH_DEMO=1 npm start
```

Or configure your own private cluster inventory (`config/nodes.json` is gitignored):

```bash
[ -e config/nodes.json ] || cp config/nodes.example.json config/nodes.json
# Edit config/nodes.json with your hosts and set "enabled": true
npm start
```

Open `http://127.0.0.1:5555` in your browser. If `config/nodes.json` does not exist yet, `polydash` starts cleanly with an empty-fleet onboarding screen where you can add nodes via the UI.

For local development (backend auto-reload + Vite HMR on `http://localhost:5173`, proxying `/api`, `/ws`, and discovery routes to `http://127.0.0.1:5555` while preserving the browser `Host` header for strict same-origin checks) and regression tests:

```bash
npm run dev
npm run dev:web
npm test
```

### Platform & Engine Prerequisites

- **Linux / DGX Spark:** Zero-sudo SSH (`BatchMode=yes`), `nvidia-smi`, standard `/sys/class/hwmon` & `/sys/class/infiniband`.
- **Apple Silicon:** Works zero-sudo out of the box via native macOS utilities (`ioreg`, `vm_stat`, `sysctl`, `df`, `lsof`); install **`mactop`** (`brew install mactop`) on each Mac to unlock temperatures, per-rail power watts, fan RPMs, unified DRAM bandwidth, per-cluster CPU clocks, ANE power, and Thunderbolt 5 RDMA peer telemetry.
- **LuceBox Appliances (`platform: "lucebox"`, `connection: "http"` or `"ssh"`):** Supports two connection modes (rejecting `connection: "local"`, while keeping `connection: "http"` restricted strictly to `lucebox`):
  - **HTTP Appliance Mode (`connection: "http"`, zero SSH):** Polls read-only HTTP `GET` endpoints on `host:apiPort` (`:8081/health`, `:8081/v1/models`, plus optional `:8081/v1/lucebox/thermal` for live/EMA TPS, phase, and active/queued counts and `:8081/v1/residency` for per-GPU resident VRAM/GTT with optional Bearer `apiKey`, alongside unauthenticated `:7744/health` for the Manage UI). **Transport & secret security:** LuceBox Bearer authentication uses **plaintext HTTP**; only configure LuceBox `apiKey` values on a trusted, isolated private lab LAN or protected overlay network (such as Tailscale). Stored `apiKey` values are bound strictly to `platform: "lucebox"` + `connection: "http"` and the exact `(host, apiPort)` origin (re-entry or explicit clearing is required if `host`/`apiPort` changes; switching to `ssh` or another platform automatically clears the key), saved atomically with private **`0600`** permissions in gitignored `config/nodes.json`, redacted from `GET /api/config` (`hasApiKey: true`), and never emitted into snapshots, agent APIs, or logs.
  - **SSH Full-Telemetry Mode (`connection: "ssh"`, zero `sudo`):** Collects native Linux AMD `amdgpu` DRM + `hwmon` dual-GPU telemetry (e.g., Radeon AI PRO R9700 + Strix Halo Radeon 8060S per-GPU utilization, VRAM/GTT memory, clocks, power, temps, and fans), Ryzen CPU load/temps (`k10temp`), chassis fans (`cros_ec`), unified memory, storage, and unauthenticated loopback `luce_server` metrics (`/props`, `/status/json`, `/v1/lucebox/thermal`, `/v1/residency`, `/v1/models` — slots, KV cache %, DFlash speculative accept rate, live/EMA TPS, and deduplicated cumulative token accounting) while keeping the clickable **Manage `:7744`** link (no HTTP `apiKey` needed).
- **External Wall Power Meters (`powerMeters`):** Add optional `powerMeters` entries in `config/nodes.json` (or via `/api/power-meters`) for `meross-lan`, `shelly-gen2`, `tasmota`, `home-assistant`, or `http-json` meters covering one or more `nodeIds` (overlapping `nodeIds` across enabled meters are rejected to prevent double-counting). For Meross plugs on a trusted LAN, run `node scripts/meross-key.mjs --test-ip 192.0.2.46` to fetch your local signing key and verify live Watts/Voltage/Current without writing account credentials to disk.
- **macOS Local Network Privacy (Background Services / `LaunchAgents`):** On macOS 15+, user **LaunchAgents** (`~/Library/LaunchAgents`) running `node` directly can be blocked by macOS Local Network Privacy from opening direct outbound LAN sockets (`fetch failed (EHOSTUNREACH)` — which can also have ordinary routing causes, so verify the same `node` command works interactively in Terminal). In that setup, SSH-monitored nodes may still appear online while LAN wall power meters, HTTP-mode LuceBox / `http-endpoint` nodes, and direct LAN engine probes fail. Grant **Local Network** access to `node` (or the parent app) in **System Settings → Privacy & Security → Local Network**, run from a permitted interactive terminal session, or install as a system **`/Library/LaunchDaemons`** plist (set **`UserName` as a top-level plist key** so it does not run as `root`, set `HOME` inside `EnvironmentVariables`, and note that system daemons do not inherit the GUI Keychain `SSH_AUTH_SOCK`).
- **Inference Metrics:** Start `mlx-serve` and `llama-server` with `--metrics` for full Prometheus throughput, KV-cache, and per-model token counters.

## Container Deployment (Docker & Apple Container)

Run `polydash` in **Docker** (`./scripts/deploy-docker.sh` or `docker compose up -d --build`) with non-destructive per-run ephemeral SSH key staging enforced on a dedicated `/run/polydash-ssh` `tmpfs` mount (`mktemp -d`, verified via `POLYDASH_REQUIRE_TMPFS_STAGING=1`, cleaned up on exit via `trap`, never touching `/root/.ssh`), or in macOS **Apple Container** (`./scripts/deploy-apple-container.sh`) with per-run ephemeral staging (`mktemp -d` + `EXIT`/`INT`/`TERM` `trap` cleanup and failure cleanup, never touching `/root/.ssh`, without Docker `tmpfs` enforcement). Both runtimes share cycle-safe unlimited-depth `Include` & quoted-path normalization, strict symlink/outside-root/overlap rejection, complete verified rollback protection, isolated `--demo` / `polydash-demo` mode without private mounts, IPv6 publish normalization, `--trust-proxy` reverse-proxy opt-in, and **loopback (`127.0.0.1`) port publishing by default** — see **[docs/deploy.md](docs/deploy.md)** for full instructions, LAN opt-in flags, and `isLocal: true` notes.

## Configuration, Security & Environment Variables

Private node inventory lives in `config/nodes.json` (gitignored; see [`config/nodes.example.json`](./config/nodes.example.json) and [AGENTS.md](./AGENTS.md#step-e--generate-confignodesjson)).

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PORT` | `5555` | HTTP and WebSocket (`/ws`) listen port |
| `BIND_HOST` | `127.0.0.1` | Bind interface (`127.0.0.1` loopback by default; set `0.0.0.0` explicitly for LAN) |
| `POLYDASH_TOKEN` | _(unset)_ | Admin token for `GET /api/config`, `/api/nodes`, `/api/power-meters`, `POST /api/pricing/refresh` mutations, and reads (required to unlock admin endpoints on non-loopback binds; store in a non-clobbered `0600` `.env` file or secret manager) |
| `POLYDASH_READ_TOKEN` | _(unset)_ | Optional least-privilege read-only token for read APIs (`/api/snapshot`, `/api/nodes/:id/history`, `/api/energy`, `/api/comparisons`, `/api/achievements`, `/api/pricing`, `/api/agent/*`), root discovery docs (`/llms.txt`, `/llms-full.txt`, `/AGENTS.md`, `/.well-known/agent.json`), `/ws`, and `/api/auth/ws-ticket` (rejected with `403` on admin endpoints) |
| `POLYDASH_AUTH_READ` | _(unset)_ | Set to `1` (or `true`/`yes`) alongside `POLYDASH_READ_TOKEN` and/or `POLYDASH_TOKEN` to require authentication on `/api/*` (except `/api/health` and `/api/auth/{status,session,logout}`), root discovery docs (`/llms.txt`, `/llms-full.txt`, `/AGENTS.md`, `/.well-known/agent.json`), and `/ws` (browser UI uses `HttpOnly` `polydash_session` cookies + session-bound single-use 30s `/ws?ticket=` tickets; API clients use `Authorization: Bearer`) |
| `POLYDASH_PUBLIC_URL` | _(unset)_ | Canonical external base URL (e.g. `https://dash.example.com`) emitted by `/llms.txt`, `/AGENTS.md`, `/.well-known/agent.json`, and `/api/agent` behind reverse proxies |
| `POLYDASH_ALLOWED_ORIGINS` | _(unset)_ | Comma-separated extra CORS, WebSocket, and cookie-CSRF origins allowed beyond exact same-origin (`scheme + host + port`) and `POLYDASH_PUBLIC_URL` |
| `POLYDASH_TRUST_PROXY` | _(unset)_ | Set to `1` (or `true`/`yes`, or `--trust-proxy` in deploy scripts) when behind a **non-loopback** trusted TLS-terminating reverse proxy so `X-Forwarded-Proto: https` marks `polydash_session` cookies `Secure` (only enable when `polydash` is isolated behind that proxy) |
| `POLYDASH_DEMO` | _(unset)_ | Set to `1` (or `true`/`yes`) to launch the deterministic 6-node synthetic demo fleet without SSH polling or private container mounts |
| `POLYDASH_OPENROUTER_PRICING` | `1` (enabled) | Syncs live model rates from `https://openrouter.ai/api/v1/models` (with `redirect: "error"`) every 12 hours and caches them in gitignored `config/pricing-cache.json` (`0600`) with a built-in snapshot fallback; set to `0` (or `false`/`no`, or pass `--no-openrouter-pricing` to container deploy scripts) for air-gapped environments (forwarded by `docker-compose.yml`, `scripts/deploy-docker.sh`, and `scripts/deploy-apple-container.sh`; also disabled automatically in `POLYDASH_DEMO=1`) |

> **Security note:** When `BIND_HOST=0.0.0.0` (or container `--bind 0.0.0.0`) is enabled without `POLYDASH_AUTH_READ=1`, read-only telemetry (Web UI, `/ws`, `/api/snapshot`, `/api/nodes/:id/history`, `/api/agent/*`, and root discovery docs) is anonymously readable on that interface while `GET /api/config` (SSH users/hosts/notes) and `/api/nodes` mutations remain protected. See [docs/deploy.md](docs/deploy.md#7-security-lan-exposure--token-management) for the full access-control matrix, browser session & WS ticket revocation model, and safe non-clobbering `.env` generation.

## Agent & Placement API

Every `/api/agent/*` endpoint (including `POST /api/agent/placement`) is **strictly read-only** (unauthenticated by default; when `POLYDASH_AUTH_READ=1`, add `-H "Authorization: Bearer $POLYDASH_READ_TOKEN"` for both `/api/*` and root discovery docs `/llms.txt`, `/llms-full.txt`, `/AGENTS.md`, `/.well-known/agent.json`):

```bash
POLYDASH_URL="${POLYDASH_URL:-http://127.0.0.1:5555}"

# Cluster availability summary (add -H "Authorization: Bearer $POLYDASH_READ_TOKEN" if POLYDASH_AUTH_READ=1)
curl -s "$POLYDASH_URL/api/agent" | jq .cluster

# Currently free machines
curl -s "$POLYDASH_URL/api/agent/nodes?freeOnly=true" | jq .

# Workload placement (RAM + disk + Docker)
curl -s -X POST "$POLYDASH_URL/api/agent/placement" \
  -H 'Content-Type: application/json' \
  -d '{"minAvailableMemoryGiB":100,"minAvailableStorageGiB":500,"requireFree":true,"requireDocker":true}' | jq .

# Connected 2-node RDMA peer group (RoCEv2 or TB5 RDMA)
curl -s -X POST "$POLYDASH_URL/api/agent/placement" \
  -H 'Content-Type: application/json' \
  -d '{"minNodes":2,"requireRdma":true,"requireFree":true}' | jq .

# Live network-reachable inference endpoints
curl -s "$POLYDASH_URL/api/agent/endpoints?reachableOnly=true" | jq .
```

See [docs/agent-api.md](docs/agent-api.md) or fetch `/llms.txt` / `/llms-full.txt` from a running instance for the full API manual. Coding agents can also load the global skill at `~/.agents/skills/polydash/SKILL.md`.

## Inspiration & Acknowledgments

`polydash` was originally inspired by **[sparkDash](https://github.com/MiaAI-Lab/sparkDash)** by **MIA (`MiaAI-Lab`)** — adopting its compact telemetry aesthetic, honest-availability philosophy, and focused cluster monitoring design, and extending it for mixed NVIDIA DGX Spark + Apple Silicon clusters, multi-engine inference telemetry, and a read-only agent placement API.

## License

`Copyright (c) 2026 Devocracy srl` — released under the **MIT License**.

- [LICENSE](./LICENSE) — MIT License text
- [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) — Fonts, iconography, inspiration, and open-source dependency notices
- [CHANGELOG.md](./CHANGELOG.md) — Release history
- [SECURITY.md](./SECURITY.md) — Vulnerability reporting and deployment hardening
