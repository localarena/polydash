# AGENTS.md — AI-Assisted Setup & Operations Guide for `polydash`

This guide is written for AI coding agents (**Codex, Claude Code, Antigravity, Cursor, Hermes**, etc.) onboarding a user's machines onto **`polydash`** — a real-time cluster telemetry dashboard and read-only placement API for heterogeneous **NVIDIA DGX Spark / Linux GPU** and **Apple Silicon** clusters.

> **Repository `AGENTS.md` vs. HTTP `GET /AGENTS.md`:**
> - **This file (`./AGENTS.md` in the repository root)** is the **installation & cluster onboarding playbook** (discovering machines, checking SSH/mactop prerequisites, writing `config/nodes.json`, and launching the server).
> - **HTTP `GET /AGENTS.md` (served by a running `polydash` instance alongside `/llms.txt`, `/llms-full.txt`, `/.well-known/agent.json`, and `/api/agent/openapi.json`)** is the **runtime operational manual** for lab agents querying live availability, placement, and inference endpoints.

---

## Contributing & Changing the Code?

Human contributors are welcome to open lightweight or draft PRs anytime (CI runs the checks automatically). For **AI coding agents** editing `polydash` code, opening a PR, or adding an inference engine, the checklists, invariants, and bans below and in `CONTRIBUTING.md` are mandatory:

- **[`CONTRIBUTING.md`](./CONTRIBUTING.md)** — **Single source of truth** for PR standards, security/telemetry/accounting/concurrency invariants, verification requirements, and mandatory coding-agent guardrails & bans.
- **[`docs/FEATURES.md`](./docs/FEATURES.md)** — **Single source of truth** for existing features, UI routes, engines, power meters, APIs, env vars, owning files, and intentional non-goals. Check it before building anything new so you extend existing capabilities instead of duplicating them, and update it in the same PR when adding or changing a feature (enforced in CI by `tests/features-doc.test.ts`).
- **[`.agents/skills/integrate-engine/SKILL.md`](./.agents/skills/integrate-engine/SKILL.md)** — End-to-end checklist for integrating or upgrading an inference backend.

**Golden rules for coding agents:**
- **Check [`docs/FEATURES.md`](./docs/FEATURES.md) first & keep it current:** Before designing or implementing any feature, inspect [`docs/FEATURES.md`](./docs/FEATURES.md) to verify whether it already exists or has an extension point — and update [`docs/FEATURES.md`](./docs/FEATURES.md) in the same PR whenever you add, change, or remove a capability.
- **Follow [`CONTRIBUTING.md`](./CONTRIBUTING.md) invariants:** Preserve auth/secret origin-scoping, honest `null` telemetry, `TokenStore` conservation, wall vs. sensor power & TP accounting, collector concurrency safety, and React 19 `StrictMode` resilience.
- **No unsolicited live actions or git mutations:** Never run network discovery, SSH commands, live model completions, device/config writes, or git commits/pushes without explicit user authorization — default to synthetic fixtures for PRs.
- **Strict privacy hygiene:** Use only RFC 5737 IPs (`192.0.2.x` / `198.51.100.x` / `203.0.113.x`), generic node IDs (`spark-1`, `studio-1`, `mac-1`), and `POLYDASH_DEMO=1` synthetic data in fixtures, tests, docs, and screenshots.
- **Verify and report honestly:** Use `npm ci` + `npm --prefix web ci` on fresh checkouts, run whitespace/conflict checks (`git diff --check`, `git diff --cached --check`, `git diff --check origin/main...HEAD`, plus inspecting untracked files), `bash -n scripts/deploy-docker.sh`, `bash -n scripts/deploy-apple-container.sh`, `npm run build`, and `POLYDASH_OPENROUTER_PRICING=0 npm test`, reporting exact `pass / fail / skip` counts and separating synthetic/mocked evidence from live verification.
- **Runtime vs. repo boundary:** HTTP `GET /AGENTS.md` served by a running `polydash` instance remains strictly runtime-only (fleet status, placement, endpoints); contributor & PR rules live only in repo [`CONTRIBUTING.md`](./CONTRIBUTING.md).

---

## 1. Quick Orientation

| Layer | Details |
| :--- | :--- |
| **Runtime & Backend** | **Node.js 24+** (`node server/index.ts` executes TypeScript natively), **Express 5**, and **`ws`** (`/ws` live WebSocket stream). Default listen: `http://127.0.0.1:5555`. |
| **Frontend** | **React 19 + Vite 6 + Tailwind CSS v4** in `web/` (compiled to `web/dist/` and served by Express in production). |
| **Telemetry Transport** | **Zero-sudo SSH multiplexing** (`ControlMaster` / `ControlPersist`) for remote Linux and macOS nodes, direct **local execution** (`connection: "local"`, `isLocal: true`) for the host running `polydash`, and read-only **HTTP API polling** (`connection: "http"`) for LuceBox inference appliances. |
| **Node Inventory** | `config/nodes.json` (**gitignored** private local inventory — copy from [`config/nodes.example.json`](./config/nodes.example.json), edit directly, or manage via the Web UI / `/api/nodes`). If absent on first run, `polydash` starts cleanly with an empty fleet. |
| **Demo Mode** | Set `POLYDASH_DEMO=1` (`POLYDASH_DEMO=1 npm start`) to boot a deterministic synthetic 6-node cluster with live-ticking telemetry and zero SSH configuration. |
| **Persistent Runtime State** | `config/history.json` (24h rolling time-series), `config/tokens.json` (cumulative per-node/engine/model token totals), and `config/activity.json` (cluster event log). All three are gitignored and created automatically. |

---

## 2. Step-by-Step Interactive Setup Playbook

When a user asks you to set up or configure `polydash`, walk through **Steps A–G** in order. Prefer non-interactive checks, summarize findings concisely, and confirm host selections with the user before writing `config/nodes.json`.

---

### Step A — Discover Candidate Machines

Gather candidate machines from local network and SSH sources before asking the user which ones to monitor:

```bash
# 1. Identify the local machine (potential connection: "local" node)
hostname
uname -sm
# macOS chip & RAM:
sysctl -n machdep.cpu.brand_string hw.memsize 2>/dev/null
# Linux GPU check:
nvidia-smi -L 2>/dev/null || true

# 2. Inspect configured SSH hosts/aliases
grep -E '^[[:space:]]*(Host|HostName|User|Port)[[:space:]]+' ~/.ssh/config 2>/dev/null || true

# 3. Check Tailscale peers (if installed)
tailscale status 2>/dev/null || true

# 4. Discover local mDNS / Bonjour SSH hosts (run for ~3s then stop)
# On macOS:
dns-sd -B _ssh._tcp local. & pid=$!; sleep 3; kill $pid 2>/dev/null || true
# On Linux (if avahi-utils is installed):
avahi-browse -rt _ssh._tcp --terminate 2>/dev/null || true
```

**Ask the user:** Present a compact table of discovered machines (local host, SSH aliases, Tailscale peers, mDNS hosts) and ask:
1. Which machines should be added to `polydash`?
2. Which platform type each belongs to (`dgx-spark`, `linux-gpu`, `apple-silicon`, `lucebox`, or `http-endpoint`)?
3. Preferred short `id`, display `name`, optional `tags`, and whether the local machine should be monitored with `connection: "local"`.

---

### Step B — Verify Passwordless SSH (`BatchMode=yes`)

`polydash` executes non-interactive SSH commands over multiplexed control sockets. Password prompts or interactive host-key prompts will cause a node to appear offline.

Test every remote candidate with:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=5 <host> 'uname -a'
```

If using an explicit user or non-default port:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=5 -p <port> <user>@<host> 'uname -a'
```

**Troubleshooting tips:**
- **Missing SSH key auth:** Generate a key (`ssh-keygen -t ed25519`) if needed and install it with `ssh-copy-id <user>@<host>`.
- **Unknown host key (`Host key verification failed`):** Have the user connect once interactively (`ssh <host>`) or verify and add the host key to `~/.ssh/known_hosts`.
- **Flaky `.local` mDNS resolution:** Avoid relying on stale `.local` entries or outdated `/etc/hosts` overrides if `ConnectTimeout` triggers intermittently — prefer a static LAN IP or Tailscale IP (either directly in `config/nodes.json` or as `HostName` inside `~/.ssh/config`).
- **macOS Remote Login disabled:** On remote Macs, enable **System Settings → General → Sharing → Remote Login**.
- **SSH aliases recommended:** If `~/.ssh/config` already defines `Host`, `HostName`, `User`, `Port`, and `IdentityFile`, you can simply set `"host": "<ssh-alias>"` in `config/nodes.json` and omit `sshUser`/`sshPort`.

---

### Step C — Verify Platform Prerequisites

#### Linux / NVIDIA GPU / DGX Spark (`dgx-spark`, `linux-gpu`)

Everything works **without `sudo`**. Verify standard interfaces over SSH:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=5 <host> '
  command -v nvidia-smi && nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
  ls /sys/class/hwmon 2>/dev/null | head -n 5
  ls /sys/class/infiniband 2>/dev/null || echo "no-infiniband"
  docker info --format "docker={{.ServerVersion}}" 2>/dev/null || echo "docker=unavailable"
'
```

What `polydash` reads automatically:
- **GPU & Unified/Discrete Memory:** `nvidia-smi` (aggregates across all detected GPUs on multi-GPU Linux nodes, retaining per-device metrics), `/proc/meminfo`, `/proc/stat`, `/proc/loadavg`
- **Thermals & Fans:** `/sys/class/hwmon` (SoC, GPU, NVMe, NIC sensors & fan RPMs)
- **RoCEv2 / ConnectX RDMA:** `/sys/class/infiniband` + `ip`/`ethtool` counters (auto-detects confirmed peer links, link rates, and error deltas)
- **Storage & Listening Ports:** `df -kP`, `/proc/diskstats`, `ss -tlnp`
- **Optional Docker Readiness:** Works automatically if the SSH user can run `docker info` / `docker ps` without `sudo` (e.g., member of the `docker` group).

#### Apple Silicon Macs (`apple-silicon`)

Apple Silicon nodes work **out of the box with zero `sudo`** via a built-in native fallback (`ioreg`, `vm_stat`, `sysctl`, `ps`, `top`, `lsof`, `ifconfig`, `df`), which provides GPU utilization/memory, unified memory breakdown, swap, memory pressure, CPU load & cluster core counts, real `df` storage mounts, network interfaces, and listening ports.

However, **strongly recommend installing [`mactop`](https://github.com/context-labs/mactop)** on every Apple Silicon node (local and remote) to unlock full zero-sudo hardware telemetry:
- SoC / GPU / CPU die temperatures
- Per-rail power draw (**CPU, GPU, DRAM, ANE, and total package watts**)
- Fan RPMs
- Unified **DRAM bandwidth (GB/s)**
- Per-cluster **E / P / S core utilization and clock frequencies (MHz)**
- **ANE (Apple Neural Engine)** power and activity telemetry
- **Thunderbolt 5 RDMA** interface/peer telemetry (confirmed point-to-point subnet peer matching is used for strict RDMA placement)

Install `mactop` via Homebrew (or place the binary in `/opt/homebrew/bin/mactop` or `~/.local/bin/mactop`, both of which are on `polydash`'s collector `PATH`):

```bash
brew install mactop
```

Verify zero-sudo operation locally or over SSH:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=5 <mac-host> '
  export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
  command -v mactop && mactop --headless --count 1 -i 200 | head -c 240
  echo ""
  docker info --format "docker={{.ServerVersion}}" 2>/dev/null || echo "docker=unavailable"
'
```

- **Optional Docker:** Detected automatically when Docker Desktop, OrbStack, or Colima is running and `docker` is in `PATH` (`/opt/homebrew/bin` or `/usr/local/bin`).

#### LuceBox Inference Appliances (`lucebox`, `connection: "http"` or `"ssh"`)

LuceBox appliances support **two connection modes** (`connection: "local"` is rejected for `lucebox`, and `connection: "http"` is restricted strictly to `platform: "lucebox"` and `platform: "http-endpoint"`):

1. **HTTP-Only Appliance Mode (`connection: "http"`, zero SSH):** Requires **no SSH keys**. `polydash` uses read-only HTTP **`GET`** requests only (LuceBox returns `501` on `HEAD`/`OPTIONS`):
   - `GET http://<host>:<apiPort>/health` & `GET http://<host>:<apiPort>/v1/models` (default `apiPort: 8081`, sending `Authorization: Bearer <apiKey>` when configured)
   - `GET http://<host>:<apiPort>/v1/lucebox/thermal` & `GET http://<host>:<apiPort>/v1/residency` (when `:8081` is healthy, non-fatal on `404` — exposes active/queued requests, phase, live/EMA decode & prefill TPS, thermal duty, and per-GPU resident VRAM/GTT)
   - `GET http://<host>:<webUiPort>/health` (default `webUiPort: 7744`, unauthenticated liveness check for the LuceBox Manage Web UI; the `:8081` API key is never sent to `:7744`)

   Verify HTTP reachability with `curl` (replace `192.0.2.50` and `$LUCEBOX_API_KEY` with your appliance's address and key):

   ```bash
   curl -sS http://192.0.2.50:7744/health
   curl -sS -H "Authorization: Bearer $LUCEBOX_API_KEY" http://192.0.2.50:8081/health
   curl -sS -H "Authorization: Bearer $LUCEBOX_API_KEY" http://192.0.2.50:8081/v1/models
   curl -sS -H "Authorization: Bearer $LUCEBOX_API_KEY" http://192.0.2.50:8081/v1/lucebox/thermal
   curl -sS -H "Authorization: Bearer $LUCEBOX_API_KEY" http://192.0.2.50:8081/v1/residency
   ```

   - **Plaintext HTTP Bearer transport & trusted network requirement:** Because LuceBox serves its private inference API over plaintext HTTP (`http://<host>:8081`), Bearer `apiKey` headers are transmitted in plaintext on the wire. Only enable LuceBox API keys on a trusted, segmented private lab LAN or encrypted overlay network (e.g., Tailscale / WireGuard), never across untrusted networks.
   - **Origin-scoped secret storage & `0600` permissions:** Node `apiKey` is stored only for `platform: "lucebox"` or `platform: "http-endpoint"` with `connection: "http"` in gitignored `config/nodes.json`, written atomically with strict **`0600`** permissions (and `0700` for newly created config directories, plus `0600` corrupt backups). Keys are strictly bound to the configured `(host, effective apiPort)` origin — changing `host` or `apiPort` requires re-entering or explicitly clearing `apiKey`, switching to `connection: "ssh"` or another platform automatically clears it, generic port probing never sends stored keys, and `apiKey` is redacted from `GET /api/config` / `POST /api/nodes` / `PATCH /api/nodes/:id` (`hasApiKey: true`) and never emitted into `/api/snapshot`, `/api/agent/*`, or parse/error logs.
   - **Honest hardware telemetry:** Over HTTP, LuceBox exposes inference liveness, served model metadata, context length, and optional `/v1/lucebox/thermal` & `/v1/residency` live stats (no host GPU util/temp/power/CPU/RAM/fan counters), so unavailable hardware metrics are honestly reported as `null`.

2. **SSH Full-Telemetry Mode (`connection: "ssh"`, zero `sudo`):** Uses passwordless multiplexed SSH (`BatchMode=yes`, no HTTP `apiKey` needed) to collect complete AMD hardware + native `luce_server` telemetry while preserving the clickable **Manage `:7744`** link (`webUiPort`, default `7744`):
   - **Dual-GPU AMD `amdgpu` DRM + `hwmon`:** Reads `/sys/class/drm/card*/device/` (`vendor` `0x1002`) for discrete + integrated GPUs (e.g., Radeon AI PRO R9700 + Strix Halo Radeon 8060S) — per-GPU utilization, VRAM/GTT memory, active DPM clocks, power (W), edge/junction temps, and fan RPMs.
   - **Host CPU, Unified Memory, Thermals & Storage:** Ryzen CPU utilization & `k10temp` die temp, `cros_ec` chassis fans, unified memory pool, storage mounts, and network interfaces.
   - **Native `luce_server` Loopback Probing:** Probes `/props`, `/status/json`, `/v1/lucebox/thermal`, `/v1/residency`, and `/v1/models` over SSH tunnel for active/total/waiting slots, KV cache %, DFlash speculative decode accept rate, live vs. EMA TPS, resident VRAM/GTT, and deduplicated `perf_history` cumulative token accounting.

   Verify SSH hardware interfaces on a LuceBox host (e.g. `192.0.2.50`):

   ```bash
   ssh -o BatchMode=yes -o ConnectTimeout=5 192.0.2.50 '
     ls /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null
     ls /sys/class/hwmon 2>/dev/null | head -n 5
     ss -tlnp 2>/dev/null | grep -E "luce_server|:8080|:7744" || true
   '
   ```

#### HTTP-Only Inference Endpoints (`http-endpoint`, `connection: "http"`)

For standalone OpenAI-compatible, TensorFold, or Prometheus-enabled inference servers without SSH (e.g., mobile devices or lightweight appliances on a private LAN/Tailscale), use `platform: "http-endpoint"` with `connection: "http"` (`connection: "ssh"` and `"local"` are rejected):
- Polls `http://<host>:<apiPort>` (default `8080`, plus optional `llmPorts`/`extraPorts`, honoring `ignoredPorts`) directly with `redirect: "error"` and zero SSH fallback.
- Optional plaintext HTTP Bearer `apiKey` is origin-scoped strictly to `(host, effective apiPort)` (never sent to `llmPorts`, `extraPorts`, or `webUiPort`), stored with `0600` permissions, redacted via `hasApiKey: true`, and auto-cleared on platform switch — enable only on a trusted private LAN or encrypted overlay (e.g., Tailscale/WireGuard).
- Unavailable host hardware telemetry (GPU/CPU/RAM/thermals/power/storage/fans/RDMA) remains honestly `null` (`collectorSource: "http-inference"`).

---

### Step D — Verify Supported Inference Engines & Custom Ports

`polydash` automatically inspects listening TCP ports (`ss` on Linux, `lsof` on macOS) and probes HTTP endpoints (directly when bound to LAN, via SSH tunnel when bound to `127.0.0.1`, or directly over HTTP for `connection: "http"` appliances) across **23 supported backends**:

| Backend ID | Engine / Server |
| :--- | :--- |
| `ds41-fast` | **DS41-Fast** (including multi-node Tensor Parallel head/follower linking) |
| `tensorfold` | **TensorFold** |
| `hyperflare` | **Hyperflare** (`NVIDIA/hyperflare-inference`, also accepts legacy `flare`) |
| `nemochonk` | [**NemoChonk-Engine**](https://github.com/MiaAI-Lab/NemoChonk-Engine) (native CUDA/GB10 inference with paged KV, prefix caching, vision, MTP & copy-draft speculative decoding) |
| `strata` | **Strata** (`stratallm.org` — MoE streaming engine with OpenAI/Anthropic APIs, Prometheus & JSON metrics) |
| `tundra` | [**Tundra**](https://github.com/alesha-pro/Tundra) (CUDA MoE streaming engine with FROST quantization, DFlash-2 speculative decoding, vision, and dual-format Prometheus/JSON metrics) |
| `splash` | [**Splash**](https://github.com/incoai/splash) (Apple Silicon Metal + optional ANE prefill + DFlash2 speculative decoding + SSD prefix cache) |
| `mtplx` | [**MTPLX**](https://github.com/youssofal/MTPLX) (Apple Silicon C++/Metal + MLX with native Multi-Token Prediction, lossless DFlash2 block-drafter, and warm SSD session cache) |
| `nativ` | [**Nativ**](https://github.com/Neywa-Labs/nativ) (MLX-VLM on Apple Silicon) |
| `lucebox` | **LuceBox** (LuceBox inference appliance over HTTP API on `:8081` + Manage UI on `:7744`, or SSH-tunneled `luce_server` + AMD `amdgpu`/`hwmon` dual-GPU telemetry) |
| `mlx-serve` | **MLX-Serve** |
| `sushi` | **Sushi** |
| `omlx` | **oMLX** |
| `anemll-forge` | **ANEMLL-Forge** (ANE + GPU hybrid inference) |
| `kaillm` | [**kaiLLM**](https://github.com/the-kaitchup/kaiLLM) (vLLM runtime on NVIDIA GPUs) |
| `vllm` | **vLLM** |
| `sglang` | **SGLang** |
| `llama.cpp` | **llama.cpp** (`llama-server`) |
| `ollama` | **Ollama** |
| `localcode` | **LocalCode** |
| `comfyui` | **ComfyUI** |
| `litellm` | **LiteLLM** proxy |
| `openai-compat` | Generic **OpenAI-compatible** (`/v1/models`) servers |

**Auto-discovery ports:** Common inference ports (`1234`, `4000`, `8000`, `8001`, `8080`, `8081`, `8188`, `8765`, `8888`, `8889`, `11234`, `11235`, `11238`, `11434`, `11435`, `12345`, `30000`, `52415`) and processes matching known engine names are probed automatically (up to 12 candidate ports per node).

**Per-node port overrides in `config/nodes.json`:**
- `llmPorts`: Explicit ports to always probe as inference endpoints (e.g., `[9000, 9001]`).
- `extraPorts`: Additional non-standard ports to include alongside auto-discovered ports.
- `ignoredPorts`: Ports to skip probing (useful if a non-LLM web service listens on `8000` or `8080`).

**Engine tuning tips for richest telemetry:**
- **`mlx-serve`:** Launch with `--metrics` so Prometheus throughput, KV-cache, and per-model token counters are exposed.
- **`llama.cpp` (`llama-server`):** Launch with `--metrics` (and `--slots` if needed) to expose live decode/prefill TPS and slot states.
- **`oMLX`:** Enable KV/prefix caching to track cache-hit rate and hosted API cost savings on `/tokens`.
- **`nativ`** — Start the local server from Nativ’s Developer page. The default `127.0.0.1:8080` works locally and over SSH. Add a custom port to `llmPorts` if needed. The dashboard reads `/health`, `/v1/models` and `/metrics`, and can check `/openapi.json` to distinguish Nativ from plain MLX-VLM. Keep your API key enabled if configured. Protected data stays unavailable. Request counts update during generation, while token totals and last-turn speeds update at completion. Prefix-cache hit rate is separate from cached token usage.
- **`kaillm`** — `kaillm serve /path/to/model.gguf` defaults to `127.0.0.1:8000`. Keep the default served name `kaillm` or use `--served-model-name kaillm/<model-id>` to identify the model in the UI and token history. When the default `kaillm` served name is used on a verified listener PID or unique port-matched container, `polydash` extracts the human-readable GGUF display name for `model` while preserving the routable OpenAI API ID in `servedModel` / `servedModels` (`"kaillm"`) on `/api/agent/nodes` and `/api/agent/endpoints` (and `/api/agent/endpoints?model=...` matches both names). Always send `servedModel` (e.g. `"kaillm"`) as the `model` field in OpenAI inference requests. Discovery checks `/v1/models` and vLLM metrics at `/metrics`. Other aliases can appear as vLLM unless the listener or a port-matched container identifies kaiLLM. Add custom ports to `llmPorts` when the listener is Python.
- **`nemochonk`:** Auto-discovered on default port `8888` (or via `nemochonk` / `nemochonk_engine` process hints). Exposes `/health`, `/v1/models`, and Prometheus `/metrics` (`nemochonk_*` + `vllm:*` compatibility counters, with authoritative `nemochonk_prompt_tokens_cached_total`, MTP drafted/accepted, and zero-cost `nemochonk_copy_draft_accepted_total` counters). Native `nemochonk_engine` GPU VRAM and process uptime are enriched automatically on NVIDIA/DGX Spark nodes.
- **`strata`:** Auto-discovered on default port `8080` or any custom `--port` via `strata` / Python `serve.server --engine strata` process discovery (both macOS and Linux). Exposes `/health` (`service: "strata"`), `/v1/models`, `/v1/status`, and dual-format `/metrics` (Prometheus `vllm:*` + `strata:*` with `Accept: text/plain` or `?format=prometheus`, and JSON by default). Launch with `--access lan --no-api-key` on a trusted private lab LAN for unauthenticated live TPS, KV-cache, DFlash2/MTP, and token accounting (when an API key is enabled, `/health` still reports model, context, and loaded status).
- **`tundra`:** Auto-discovered on default port `8080` or custom ports via `tundra` / `tundra-server` / Python `tundra/terminal/strata.py serve` process discovery on Linux NVIDIA GPU nodes. Exposes `/health` (`service: "tundra"`, `version`), `/v1/models` (`owned_by: "tundra"`), `/v1/status` (uptime, concurrency, INT8/Q8 KV dtype, vision, last-turn timings), and dual-format `/metrics` (Prometheus `vllm:*` + `tundra:*` with `Accept: text/plain` or `?format=prometheus`, and JSON by default) with live decode/prefill TPS, prefix cache, DFlash-2 speculative decoding, latency histograms, and native GPU VRAM enrichment. When Tundra serves a short alias (e.g. `"qwen4"`) backed by a uniquely matched `--native` GGUF process/container, `polydash` surfaces the human-readable GGUF weight name (e.g. `Qwen4-35B-A3B-FROST3.5`) for display/accounting while preserving the routable OpenAI API ID in `servedModel` / `servedModels` (`"qwen4"`).
- **`splash`:** Auto-discovered on Apple Silicon Macs on default port `8000` (or via `splash` / `splash-server` / `Splash.app` process discovery; add custom `--port` values to `llmPorts` if needed). Exposes `/health`, `/v1/models`, Prometheus `/metrics` (`splash_*`), and `/status` (concurrency budget, KV pages/capacity, Metal memory, SSD prefix cache, DFlash2 speculative decoding, ANE FFN prefill state, and idle weight release). Leave `--api-key` unset on a trusted private LAN (or bind to `127.0.0.1` for SSH-tunneled monitoring) for full metrics; when `--api-key` is enabled, public `/health` stays online with `authRequired: true` and honest `null` metrics. Use `--idle-release off` if you want the model to remain resident while idle.
- **`mtplx`:** Auto-discovered on Apple Silicon Macs on default port `8000` (or via `mtplx` / `MTPLX.app` / `mtplx.server.openai` process discovery; add custom `--port` values to `llmPorts` if needed). Exposes JSON `/health`, `/v1/models`, `/metrics`, and `/v1/mtplx/snapshot` (live in-flight decode/prefill activity, monotonic `lifetime` token counters, MTP/DFlash2 acceptance & depth, session bank KV & SSD cold-tier usage, TTFT p50/p95, Metal memory, and energy per token). Default `127.0.0.1:8000` works locally and over SSH tunnels without an API key; for LAN binds without auth on a trusted private network use `--host 0.0.0.0 --no-auth --trust-network`, or keep `--api-key` enabled (auth-gated instances report `authRequired: true` with honest `null` metrics and skip `/v1/mtplx/snapshot`).
- **`lucebox`:** Supports `platform: "lucebox"` with either `connection: "http"` (zero-SSH appliance mode: `apiPort` default `8081`, `webUiPort` default `7744`, optional plaintext HTTP Bearer `apiKey` on a trusted LAN only; stored in `0600` `config/nodes.json`, redacted from `GET /api/config` via `hasApiKey: true`, origin-scoped so `host`/`apiPort` changes require re-entry or explicit clearing, using `GET` only on `/health`, `/v1/models`, `/v1/lucebox/thermal`, `/v1/residency`, and unauthenticated `:7744/health`; `401`/`403` on `:8081` with `200` on `:7744/health` reports `status: "degraded"` with `authRequired: true` and `authStatusCode`) OR `connection: "ssh"` (zero-sudo AMD `amdgpu`/`hwmon` dual-GPU, CPU, power, temps, fans, and SSH-tunneled loopback `luce_server` `/props`, `/status/json`, `/v1/lucebox/thermal`, `/v1/residency`, and `/v1/models` telemetry; `apiKey` is automatically cleared and not used, while `webUiPort` keeps the clickable Manage `:7744` link).
- **Network reachability for lab agents:** Bind servers to `0.0.0.0` (or the node's LAN/Tailscale IP) if you want them surfaced under `/api/agent/endpoints?reachableOnly=true`. Loopback-only (`127.0.0.1`) servers are still discovered and monitored by `polydash` over SSH tunnels, and marked `loopbackOnly: true` (excluded from `reachableOnly=true`).

---

### Step E — Generate `config/nodes.json`

Copy [`config/nodes.example.json`](./config/nodes.example.json) to `config/nodes.json` (which is **gitignored** so private lab IPs and SSH users are never committed) and populate your hosts, or write `config/nodes.json` directly using the schema validated by `server/config.ts`:

```json
{
  "pollIntervalMs": 2500,
  "nodes": [
    {
      "id": "spark-1",
      "name": "DGX Spark 1",
      "platform": "dgx-spark",
      "host": "spark-1",
      "connection": "ssh",
      "sshUser": "ops",
      "sshPort": 22,
      "lanIp": "192.0.2.11",
      "tailscaleIp": "100.64.0.11",
      "ringIp": "10.10.0.11",
      "enabled": true,
      "order": 0,
      "tags": ["dgx", "blackwell", "roce"],
      "extraPorts": [8000],
      "ignoredPorts": []
    },
    {
      "id": "gpu-workstation-1",
      "name": "Linux GPU Workstation",
      "platform": "linux-gpu",
      "host": "192.0.2.21",
      "connection": "ssh",
      "sshUser": "ops",
      "enabled": true,
      "order": 1,
      "tags": ["cuda", "linux"],
      "llmPorts": [8000, 11434]
    },
    {
      "id": "studio-1",
      "name": "Mac Studio 1",
      "platform": "apple-silicon",
      "host": "studio-1",
      "connection": "ssh",
      "lanIp": "192.0.2.31",
      "tailscaleIp": "100.64.0.31",
      "enabled": true,
      "order": 2,
      "tags": ["apple-silicon", "mlx", "tb5"],
      "extraPorts": [8080]
    },
    {
      "id": "local-mac",
      "name": "Local Mac",
      "platform": "apple-silicon",
      "host": "localhost",
      "connection": "local",
      "isLocal": true,
      "enabled": true,
      "order": 3,
      "tags": ["apple-silicon", "local"]
    },
    {
      "id": "lucebox-1",
      "name": "LuceBox 1",
      "platform": "lucebox",
      "host": "192.0.2.50",
      "connection": "http",
      "lanIp": "192.0.2.50",
      "apiPort": 8081,
      "webUiPort": 7744,
      "enabled": true,
      "order": 4,
      "tags": ["lucebox", "appliance", "http"]
    }
  ],
  "powerMeters": [
    {
      "id": "dgx-cluster-plug",
      "name": "DGX Cluster Wall Plug",
      "type": "meross-lan",
      "host": "192.0.2.46",
      "nodeIds": ["spark-1"],
      "enabled": true
    }
  ]
}
```

#### External Wall Power Meters (`powerMeters`)

Optional top-level `powerMeters` entries in `config/nodes.json` (and admin CRUD at `POST`/`PATCH`/`DELETE /api/power-meters`) poll LAN smart plugs and power meters (`meross-lan`, `shelly-gen2`, `tasmota`, `home-assistant`, `http-json`) to measure wall-AC power (`watts`, `voltageV`, `currentA`, `sensorPowerW`, `overheadW`) while replacing covered nodes' sensor power in `summary.totalPowerW` with zero double-counting (falling back to sensor power if a meter is offline).

- **Validation & secret hygiene:** Overlapping `nodeIds` across two different `enabled: true` meters are rejected. Wildcard destinations (`0.0.0.0`, `::`) are rejected. Optional `secret` values (Meross local key or Bearer token) are stored in `0600` `config/nodes.json`, redacted from `GET /api/config` (`hasSecret: true`), never emitted into snapshots or logs, and strictly origin-scoped to `(type, scheme, host, port)` (changing target origin requires re-entering `secret` or explicitly clearing it with `null`/`""`).
- **Meross local key helper:** Run `node scripts/meross-key.mjs --test-ip 192.0.2.46` (zero external deps; prompts interactively with masked password input, handles `apiStatus === 1030` regional redirects, never logs or persists credentials) to retrieve a Meross local signing key and print a ready-to-paste `powerMeters` snippet.

#### Validation Rules (`server/config.ts`)

| Field | Required | Rules & Defaults |
| :--- | :--- | :--- |
| `pollIntervalMs` | No | Top-level integer `1000..60000` (default `2500`). |
| `id` | **Yes** | Unique slug matching `^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`. Immutable after creation. |
| `name` | No | Display label (defaults to `id`, max 120 chars, no control chars). |
| `platform` | **Yes** | One of `"dgx-spark"`, `"apple-silicon"`, `"linux-gpu"`, `"lucebox"`, or `"http-endpoint"`. |
| `connection` | No | `"ssh"` (default for Linux/macOS; also supported for `lucebox` full AMD hardware + `luce_server` telemetry; rejected for `http-endpoint`), `"local"` (rejected for `lucebox` and `http-endpoint`), or `"http"` (allowed **only** when `platform === "lucebox"` or `"http-endpoint"`, and default when omitted on both). |
| `isLocal` | No | Boolean; automatically kept in sync with `connection: "local"`. |
| `host` | **Yes** | Safe hostname, SSH alias, IPv4, or IPv6 address (bare `::1` / `fd00::1` or bracketed `[::1]`; no leading `-`, spaces, or `..`). |
| `sshUser` | No | Safe username (`^[a-zA-Z0-9_][a-zA-Z0-9._-]{0,63}$`). Omit to inherit from `~/.ssh/config`. |
| `sshPort` | No | Integer `1..65535`. Omit to inherit from `~/.ssh/config` (default `22`). |
| `apiPort` | No | HTTP inference API port (`1..65535`, default `8081` for `lucebox`, `8080` for `http-endpoint`). |
| `webUiPort` | No | HTTP management UI port (`1..65535`, default `7744` for `lucebox`, optional/unset by default for `http-endpoint`). |
| `apiKey` | No | Optional plaintext HTTP Bearer API key for `lucebox` or `http-endpoint` with `connection: "http"` only (max 512 chars, no control chars/newlines; use only on a trusted LAN/overlay). Stored in `0600` `config/nodes.json`, redacted from `GET /api/config` (`hasApiKey: true`), preserved ONLY on same-origin `(host, effective apiPort)` metadata edits (changing `host`/`apiPort` requires re-entry or explicit `null`/`""` clear; switching to `connection: "ssh"` or switching platforms clears it automatically). |
| `lanIp`, `tailscaleIp`, `ringIp` | No | Optional IP/host overrides for display, direct probing, and topology labeling (prioritized over auto-detected IPs). |
| `enabled` | No | Boolean (default `true`). Disabled nodes stay in config without polling. |
| `sleepTolerant` | No | Optional boolean (default `false`; omitted when `false`). Suppresses critical `"Node unreachable"` alerts and critical outage activity events for intermittent/mobile/laptop nodes while honestly reporting `status: "offline"` and `stale: true` (excluded from `freeOnly=true`, placement, and `reachableOnly=true`). Toggling preserves same-origin `apiKey` and re-evaluates alerts immediately. |
| `order` | No | Integer `-1000..100000` controlling dashboard sort order. |
| `tags` | No | Up to 32 short strings (max 64 chars each). |
| `llmPorts`, `extraPorts`, `ignoredPorts` | No | Up to 32 unique integers (`1..65535`) per array. |
| `notes` | No | Optional freeform note (max 1000 chars). |

> **Safety note:** `polydash` uses atomic writes with exclusive `0600` temp files (and `0700` newly created config directories) when saving `config/nodes.json`. If a manually edited file contains invalid JSON, the server backs it up with `0600` permissions to `config/nodes.json.corrupt.<timestamp>` rather than overwriting it, and redacts raw parse snippets from logs and `loadIssues` to protect stored secrets.

---

### Step F — Build, Launch & Verify

1. **Check Node.js version** (Node 24+ is required for native TypeScript execution):

```bash
node -v
```

2. **Install dependencies and build the web UI:**

```bash
npm install && npm --prefix web install && npm run build
```

3. **Launch `polydash`:**

- **Local loopback (default — safest for single-machine use):**
  ```bash
  npm start
  # Listening on http://127.0.0.1:5555 (UI + read APIs + /api/config + /api/nodes mutations enabled on loopback)
  ```
- **Synthetic demo mode (try immediately with zero SSH hosts):**
  ```bash
  POLYDASH_DEMO=1 npm start
  ```
- **LAN / Tailscale exposure (explicit opt-in):**
  Generate and persist separated admin (`POLYDASH_TOKEN`) and least-privilege read (`POLYDASH_READ_TOKEN`) tokens in a gitignored `0600` `.env` file without ever overwriting an existing `.env`:
  ```bash
  if [ -e .env ]; then
    echo ".env already exists — keeping existing tokens"
  else
    (
      umask 077
      printf 'POLYDASH_TOKEN=%s\nPOLYDASH_READ_TOKEN=%s\n' \
        "$(openssl rand -hex 24)" \
        "$(openssl rand -hex 24)" > .env
    )
  fi
  set -a && source .env && set +a
  BIND_HOST=0.0.0.0 POLYDASH_TOKEN="$POLYDASH_TOKEN" POLYDASH_READ_TOKEN="$POLYDASH_READ_TOKEN" POLYDASH_AUTH_READ=1 npm start
  ```
  - **Privilege separation (`POLYDASH_TOKEN` vs `POLYDASH_READ_TOKEN`):**
    - `POLYDASH_TOKEN` (admin) unlocks `GET /api/config` (SSH users/hosts/notes), `POST`/`PATCH`/`DELETE /api/nodes`, and all read APIs & discovery docs. On non-loopback binds without `POLYDASH_TOKEN`, admin endpoints return `403`.
    - `POLYDASH_READ_TOKEN` (least-privilege read-only) grants read access to `/api/snapshot`, `/api/nodes/:id/history`, `/api/agent/*`, root discovery docs (`/llms.txt`, `/llms-full.txt`, `/AGENTS.md`, `/.well-known/agent.json`), `/ws`, and `/api/auth/ws-ticket`, and is rejected with `403` on `/api/config` and `/api/nodes` mutations.
  - **Read authentication & browser sessions:** By default, read APIs, root discovery docs, and `/ws` are readable without a token. Set **`POLYDASH_AUTH_READ=1`** (also accepts `true` or `yes`, case-insensitive) alongside `POLYDASH_READ_TOKEN` and/or `POLYDASH_TOKEN` to require authentication (`Authorization: Bearer <token>` or browser session cookie) on every `/api/*` endpoint (except `/api/health` and `/api/auth/{status,session,logout}`), root discovery docs (`/llms.txt`, `/llms-full.txt`, `/AGENTS.md`, `/.well-known/agent.json`), and `/ws`. Browser clients sign in via `POST /api/auth/session` (sets an `HttpOnly; SameSite=Strict` `polydash_session` cookie, plus `Secure` over HTTPS; cookie-authenticated mutations and `/ws` upgrades enforce strict scheme + host + port `Origin`/`Referer` checks) and mint session-bound single-use 30s WebSocket tickets via `POST /api/auth/ws-ticket` (`/ws?ticket=<ticket>`; logout, rotation, and expiry immediately close cookie-derived sockets and revoke tickets). Programmatic/API clients use `Authorization: Bearer <token>`.
  - Set `PORT=<port>` to change the default `5555` port, `POLYDASH_PUBLIC_URL=https://dash.example.com` for canonical reverse-proxy discovery URLs, and `POLYDASH_ALLOWED_ORIGINS=https://dash.example.com` for custom proxy origins.
- **Containerized deployment (Docker, Docker Compose, or macOS Apple Container):**
  ```bash
  ./scripts/deploy-docker.sh          # publishes on 127.0.0.1:5555 by default
  ./scripts/deploy-apple-container.sh # macOS native Apple Container CLI (127.0.0.1:5555 by default)
  ./scripts/deploy-docker.sh up --demo # isolated synthetic demo (skips ~/.ssh and ./config mounts)
  ```
  - Pass `--bind 0.0.0.0 --token "$POLYDASH_TOKEN" --read-token "$POLYDASH_READ_TOKEN" --auth-read` for explicit LAN exposure (IPv6 `--bind ::1` / `--bind fd00::1` is also supported).
  - In live mode, stages mounted `~/.ssh` into a unique per-run ephemeral `mktemp -d` directory (`$STAGED_HOME/.ssh`, cleaned up on exit via `trap` installed before staging; never touches or wipes `/root/.ssh`) via `/usr/local/lib/polydash/stage-ssh.mjs` with strict Linux `0600` permissions, cycle-safe unlimited-depth `Include` & quoted-path handling, symlink/outside-root rejection, and real alias validation via `ssh -G` (see `docs/deploy.md`; note that monitoring the host Mac from inside a Linux container requires `connection: "ssh"` instead of `isLocal: true`). In `--demo` mode, SSH staging and private host mounts are skipped completely.

4. **Verify live telemetry after ~5 seconds:**

```bash
# Health summary (nodesOnline should match nodesTotal)
curl -s http://127.0.0.1:5555/api/health | jq .

# Per-node live status, availability, hardware, and discovered engines
curl -s http://127.0.0.1:5555/api/agent/nodes \
  | jq '.nodes[] | {id, platform, status, availability, chip, memGiB: .memory.totalGiB, engines: [.engines[] | {backend, model, status}]}'
```

If any node shows `status: "offline"` or `error`, re-check **Step B** (`BatchMode=yes` SSH test) and inspect server logs for that node ID.

> **macOS 15+ Local Network Privacy (`~/Library/LaunchAgents`):** If direct LAN HTTP targets — external wall power meters (`meross-lan`, `shelly-gen2`, `tasmota`, `home-assistant`, `http-json`), HTTP-mode LuceBox appliances or `http-endpoint` nodes, or remote LAN inference engines (`directHttpReachable: false`, falling back to SSH) — fail with `fetch failed (EHOSTUNREACH)` while running under a user LaunchAgent (`~/Library/LaunchAgents`) even though the exact same `node` binary succeeds interactively in Terminal (ruling out ordinary LAN routing or firewall issues), macOS Local Network Privacy may be blocking `node`'s direct LAN sockets (even if SSH-monitored nodes still appear online). Fix by enabling **Local Network** access for `node` (or the parent app) in **System Settings → Privacy & Security → Local Network** and restarting the service, running `polydash` from a permitted interactive terminal session, or migrating the plist to a system **`/Library/LaunchDaemons`** service (exempt from Local Network Privacy per Apple TN3179; set **`UserName` as a top-level plist key** so the daemon does not run as `root`, set `HOME` inside `EnvironmentVariables`, and note that system daemons do not inherit the GUI Keychain `SSH_AUTH_SOCK`, so SSH keys must work without Keychain unlock).

---

### Step G — Expose `polydash` to Lab Agents

Once verified, point other coding agents, schedulers, and automation scripts at the running server's built-in discovery endpoints (unauthenticated by default; when `POLYDASH_AUTH_READ=1`, root discovery docs and `/api/*` — except `/api/health` and `/api/auth/{status,session,logout}` — require `Authorization: Bearer <POLYDASH_READ_TOKEN|POLYDASH_TOKEN>` or a browser session cookie):

| Endpoint | Purpose |
| :--- | :--- |
| `GET /llms.txt` | Concise [`llmstxt.org`](https://llmstxt.org/) index for LLM agents |
| `GET /llms-full.txt` | Complete self-contained API reference with schemas and `curl` recipes |
| `GET /AGENTS.md` | Runtime operational instructions for querying cluster availability & placement |
| `GET /.well-known/agent.json` | Machine-readable well-known agent capability card |
| `GET /api/agent/openapi.json` | OpenAPI 3.1.0 specification for `/api/agent/*` |
| `GET /api/agent` | Live fleet availability counts (`freeNodes`, `busyNodes`, `dockerReadyNodes`, `activeEndpoints`) |

**Optional global coding-agent skill:**
If the user runs coding agents (Codex, Claude Code, Antigravity, etc.) across multiple repos, install or point them to `~/.agents/skills/polydash/SKILL.md` and export `POLYDASH_URL` (e.g. `http://127.0.0.1:5555` or `http://<host-ip>:5555`) so any agent can immediately solve single-node or multi-node RDMA placement (`POST /api/agent/placement`) and discover live inference endpoints (`GET /api/agent/endpoints?reachableOnly=true`).

Quick smoke check for placement & endpoints:

```bash
# Find currently free nodes (loopback default)
curl -s 'http://127.0.0.1:5555/api/agent/nodes?freeOnly=true' | jq '[.nodes[].id]'

# Discover network-reachable inference endpoints
curl -s 'http://127.0.0.1:5555/api/agent/endpoints?reachableOnly=true' \
  | jq '.endpoints[] | {nodeId, backend, model, endpoint, decodeTps}'

# When POLYDASH_AUTH_READ=1 is enabled, include Authorization: Bearer "$POLYDASH_READ_TOKEN":
curl -s -H "Authorization: Bearer $POLYDASH_READ_TOKEN" 'http://127.0.0.1:5555/llms.txt' | head -n 20
curl -s -H "Authorization: Bearer $POLYDASH_READ_TOKEN" 'http://127.0.0.1:5555/api/nodes/spark-1/history?range=2h' | jq '.points | length'
```
