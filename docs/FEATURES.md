# `polydash` Feature & Capability Map

> **Single source of truth for existing features.**
> Before designing or implementing a new capability, **check this file first** so you extend existing modules instead of building parallel ones.
> When a PR adds, changes, or removes a user-facing feature, platform, engine, power meter, UI route, API endpoint, or environment variable, **update this file in the same PR** (`tests/features-doc.test.ts` enforces synchronization in CI).

- **PR invariants & verification rules:** [`CONTRIBUTING.md`](../CONTRIBUTING.md)
- **Cluster onboarding & setup playbook:** [`AGENTS.md`](../AGENTS.md)
- **Engine integration checklist:** [`.agents/skills/integrate-engine/SKILL.md`](../.agents/skills/integrate-engine/SKILL.md)
- **Agent API manual:** [`docs/agent-api.md`](./agent-api.md)
- **Container deployment guide:** [`docs/deploy.md`](./deploy.md)

---

## System Overview

```mermaid
flowchart LR
  subgraph Collectors["Collectors (Zero-Sudo)"]
    DGX["DGX / Linux GPU\n(SSH / local)"]
    MAC["Apple Silicon\n(mactop / fallback)"]
    LUCE["LuceBox\n(HTTP / SSH amdgpu)"]
    HTTP["HTTP Endpoint\n(zero-SSH direct HTTP)"]
    ENG["EngineProbe\n(22 inference backends)"]
    PWR["PowerMeterCollector\n(5 AC meter drivers)"]
  end

  subgraph Core["Server & Persistent Stores (Node.js 24)"]
    CM["ClusterManager\n(poll orchestration)"]
    STORES["HistoryStore · TokenStore\nEnergyStore · ComparisonStore\nPowerCalibrationStore · AchievementStore\nPricingStore · ActivityStore\nHealthEvaluator · TopologyBuilder"]
    API["Express 5 + ws\n(/api/*, /ws, /api/agent/*)"]
  end

  subgraph Consumers["Consumers"]
    UI["React 19 Web UI\n(Overview, Fleet, Nodes, Kiosk)"]
    AGENTS["Lab Agents & Schedulers\n(/llms.txt, /AGENTS.md, OpenAPI)"]
  end

  DGX --> CM
  MAC --> CM
  LUCE --> CM
  HTTP --> CM
  ENG --> CM
  PWR --> CM
  CM --> STORES
  STORES --> API
  API --> UI
  API --> AGENTS
```

---

## 1. Hardware Platforms & Telemetry Collectors

| Feature | What It Covers | Surface / Config | Owning Code |
| :--- | :--- | :--- | :--- |
| **NVIDIA DGX Spark & Linux GPU** | Zero-sudo `nvidia-smi` (single & multi-GPU aggregation with per-device metrics), `/proc` CPU/RAM, `/sys/class/hwmon` thermals & fans, `/sys/class/infiniband` RoCEv2, storage mounts, disk I/O, listening ports (`ss`), and Docker readiness | `platform: "dgx-spark"` / `"linux-gpu"`, `connection: "ssh"` / `"local"` | `server/collectors/dgxCollector.ts`, `server/collectors/ssh.ts` |
| **Apple Silicon Macs** | Persistent zero-sudo `mactop --headless --count 0` NDJSON streaming hardware telemetry (die temps, per-rail CPU/GPU/DRAM/ANE/package watts, fans, unified DRAM GB/s, E/P/S CPU cluster clocks & util, TB5 RDMA) with bounded reconnect backoff, stall watchdog, and automatic native macOS fallback (`ioreg`, `vm_stat`, `sysctl`, `df`, `lsof`, `ifconfig`) and battery/AC state | `platform: "apple-silicon"`, `connection: "ssh"` / `"local"` | `server/collectors/macCollector.ts`, `server/collectors/ssh.ts` |
| **LuceBox Inference Appliances** | Two modes: zero-SSH read-only HTTP `GET` polling (`:8081` `/health`, `/v1/models`, `/v1/lucebox/thermal`, `/v1/residency` with optional origin-scoped Bearer `apiKey` + unauthenticated `:7744/health`), or zero-sudo SSH AMD `amdgpu` DRM + `hwmon` dual-GPU, Ryzen CPU, fans, and loopback `luce_server` telemetry | `platform: "lucebox"`, `connection: "http"` / `"ssh"`, `apiPort`, `webUiPort`, `apiKey` | `server/collectors/luceboxCollector.ts` |
| **HTTP-Only Inference Endpoints** | Zero-SSH direct HTTP polling for mobile/appliance or standalone servers (e.g., OpenAI-compatible, TensorFold, Prometheus-enabled endpoints) reusing `EngineProbe` with no SSH fallback, optional origin-scoped Bearer `apiKey` (sent only to the configured `(host, apiPort)`, `0600` persistence, redacted `hasApiKey`), `redirect: "error"`, wildcard rejection, `authRequired` 401/403 detection, optional `webUiPort` link, and honest `null` hardware telemetry (`collectorSource: "http-inference"`) | `platform: "http-endpoint"`, `connection: "http"`, `apiPort` (default `8080`), `apiKey`, `llmPorts`, `extraPorts`, `ignoredPorts`, optional `webUiPort` | `server/collectors/httpInferenceCollector.ts`, `server/collectors/engineProbe.ts` |
| **Multiplexed SSH & Local Transport** | Passwordless `BatchMode=yes` SSH `ControlMaster`/`ControlPersist` transport with bounded timeouts, direct local execution (`isLocal: true`), and single-owner concurrency guards (`configGen` + abort-controller ownership) | `connection: "ssh"` / `"local"` / `"http"` | `server/collectors/ssh.ts`, `server/collectors/collectorInterface.ts`, `server/store/clusterManager.ts` |
| **Synthetic Demo Fleet** | Deterministic 6-node mixed cluster (4× DGX Spark + 2× Apple Silicon) with live-ticking telemetry, TP=4 topology, wall power meters, and zero SSH or external network access | `POLYDASH_DEMO=1` | `server/demoFixture.ts` |

---

## 2. Inference Engine Discovery & Telemetry (22 Backends)

Automatic listening-port & process inspection (`ss` / `lsof`), direct HTTP or SSH-tunneled loopback probing, Prometheus (`server/utils/prometheus.ts`) and JSON metric parsing, live vs. delta decode/prefill TPS, slots/queue, KV-cache, prefix-cache, speculative decoding (MTP/DFlash/drafter), latency histograms, VRAM/memory, and strict catalog (`models`) vs. loaded (`residentModels`) vs. active (`currentlyActiveModels`) separation.

Per-node discovery overrides: `llmPorts`, `extraPorts`, `ignoredPorts` in `config/nodes.json`.

| Backend ID | Engine / Runtime | Primary Signals & Notes | Owning Code |
| :--- | :--- | :--- | :--- |
| `ds41-fast` | DS41-Fast | Live TPS, slots, KV/prefix cache, MTP, multi-node TP head/follower linking | `server/collectors/engineProbe.ts`, `server/store/topologyBuilder.ts` |
| `tensorfold` | TensorFold | Prometheus/JSON throughput, KV cache, slots, TP grouping, and mobile `/metrics` telemetry (model fallback via `tensorfold:model_info`, uptime, last-turn decode/prefill TPS, device/available memory, iOS/Android/generic thermal state pill) | `server/collectors/engineProbe.ts`, `web/src/components/EngineDetailCard.tsx` |
| `hyperflare` | Hyperflare (`NVIDIA/hyperflare-inference`, legacy `flare`) | Native Prometheus metrics (`promptIncludesCached: false` semantics), MTP, KV cache | `server/collectors/engineProbe.ts` |
| `nemochonk` | NemoChonk-Engine | Default `:8888`, paged KV, prefix cache, vision, MTP & copy-draft counters, GPU VRAM enrichment | `server/collectors/engineProbe.ts`, `server/collectors/dgxCollector.ts` |
| `strata` | Strata | Dual-format Prometheus + JSON `/metrics`, `/v1/status`, `/health`, live TPS, DFlash2/MTP | `server/collectors/engineProbe.ts` |
| `tundra` | Tundra | Dual-format Prometheus (`vllm:*` + `tundra:*`) + JSON `/metrics`, `/v1/status`, `/health`, live TPS, INT8/Q8 KV, DFlash-2 speculative decoding, vision, and GPU VRAM enrichment | `server/collectors/engineProbe.ts`, `server/collectors/dgxCollector.ts` |
| `splash` | Splash | Apple Silicon Metal + ANE prefill, DFlash2, SSD prefix cache, `/status` & `splash_*` Prometheus | `server/collectors/engineProbe.ts` |
| `mtplx` | MTPLX | Apple Silicon C++/Metal + MLX, `/v1/mtplx/snapshot`, monotonic lifetime counters, MTP/DFlash2, session bank & SSD cold-tier KV | `server/collectors/engineProbe.ts` |
| `kaillm` | kaiLLM | vLLM-based GGUF serving with verified GGUF display name + preserved routable `servedModel` API ID | `server/collectors/engineProbe.ts` |
| `nativ` | Nativ | Apple Silicon MLX-VLM app server (`/health`, `/v1/models`, `/metrics`, `/openapi.json` disambiguation) | `server/collectors/nativ.ts`, `server/collectors/engineProbe.ts` |
| `lucebox` | LuceBox (`luce_server`) | HTTP appliance `:8081` + `:7744` Manage UI or SSH loopback `/props`, `/status/json`, `/v1/lucebox/thermal`, `/v1/residency`, deduplicated `perf_history` | `server/collectors/luceboxCollector.ts` |
| `vllm` | vLLM | Standard `vllm:*` Prometheus metrics, slots, KV/prefix cache, latency histograms | `server/collectors/engineProbe.ts` |
| `sglang` | SGLang | `sglang:*` metrics, radix/prefix cache, running/waiting requests | `server/collectors/engineProbe.ts` |
| `llama.cpp` | llama.cpp (`llama-server`) | `--metrics` Prometheus + `/props` + `/slots` (volatile epoch separation), KV & speculative stats | `server/collectors/engineProbe.ts` |
| `ollama` | Ollama | `/api/ps`, `/api/tags`, resident VRAM, loaded vs. installed model catalog | `server/collectors/engineProbe.ts` |
| `mlx-serve` | MLX-Serve | `--metrics` Prometheus, per-model token counters, KV/prefix cache | `server/collectors/engineProbe.ts` |
| `omlx` | oMLX | Prefix/KV cache hit tracking, per-model & cached token accounting | `server/collectors/engineProbe.ts` |
| `sushi` | Sushi | Apple Silicon Metal engine metrics, live TPS, KV cache | `server/collectors/engineProbe.ts` |
| `anemll-forge` | ANEMLL-Forge | ANE + GPU hybrid inference telemetry | `server/collectors/engineProbe.ts` |
| `localcode` | LocalCode | Local coding inference server discovery & stats | `server/collectors/engineProbe.ts` |
| `comfyui` | ComfyUI | Multimodal workflow queue & system stats (`/system_stats`, `/queue`) | `server/collectors/engineProbe.ts` |
| `openai-compat` | Generic OpenAI-compatible | Fallback `/v1/models` + `/health` discovery for standard servers | `server/collectors/engineProbe.ts` |

---

## 3. Power Metering, Efficiency & Cost Accounting

| Feature | What It Covers | Surface / Config | Owning Code |
| :--- | :--- | :--- | :--- |
| **External Wall Power Meters** | Poll LAN smart plugs & energy meters across 5 drivers: `meross-lan`, `shelly-gen2`, `tasmota`, `home-assistant`, and `http-json`; supports multi-node shared meters (`Wall Est.`), zero double-counting, sensor fallback when offline, and 2-poll hysteresis outage/recovery `power` activity alerts with server-owned `healthState` (`initializing` / `normal` / `outage`) and silent clear on disable, removal, or retargeting | `config.powerMeters`, `/api/power-meters`, `/api/power-meters/:id` | `server/collectors/powerMeterCollector.ts`, `shared/powerMeterHealth.ts`, `server/config.ts` |
| **Learned Wall-Meter Calibration Fallback (`PowerCalibrationStore`)** | Passively learns per-meter linear wall-vs-sensor models ($\hat{P}_{\text{wall}} = \beta_0 + \beta_1 \sum P_{\text{sensor}}$) via centered exponentially-weighted Welford OLS (`effectiveN <= 2000`) strictly inside completed meter polls with monotonic `pollSeq` + strict monotonic per-member `sampleSeq` freshness/skew checks (accounting for `mactop` `metricsAgeMs`), per-member sensor-basis matching (`system`/`package`/`gpu`), bounded 128-sample support ring (`p05`–`p95`, requiring `>= 30` samples, `>= 40 W` repeated distinct-load spread with `>= 5` low & `>= 5` high samples), physical bounds (`intercept >= 0`, `1.0 <= slope <= 2.2`, `R² >= 0.85`), sustained-drift suppression (`>= 3` outliers -> `drifting`) before auto-reset (`>= 15`), and explicit extrapolation / hard-margin suppression; persists bounded sufficient stats (`config/power-calibration.json`, exclusive `wx` atomic temp writes with `0600` files / `0700` dir / `0600` `.corrupt.*` backup, max `64` meters, `30`-day max model age, zero raw hosts/GPU or chip names/secrets/errors on disk or wire) bound separately by an opaque config `bindingHash` (config-only startup reconciliation) and stable GPU/Apple-chip private `hardwareHash` (omitting volatile CPU metadata; suppressing read-only snapshot estimates with `hardware-mismatch` when hardware evidence is missing or mismatched, and auto-invalidating on target, secret, member-set, or confirmed hardware drift); surfaces strictly additive `effective`-mode estimates (`fit RMSE X W`, never `±`, hidden in `sensor`/`gpu` modes and when stale) alongside measured sensor fallback without mutating measured `watts`, `FleetSummary`, `EnergyStore`, `ComparisonStore`, or `TokenStore` | `/efficiency`, `/tokens`, `config/power-calibration.json` | `shared/powerCalibration.ts`, `server/store/powerCalibrationStore.ts`, `web/src/lib/efficiency.ts`, `web/src/pages/EfficiencyPage.tsx`, `web/src/pages/TokensPage.tsx` |
| **Meross Local Key Helper** | Zero-dependency interactive CLI to fetch a Meross LAN signing key and test live Watts/Voltage/Current without saving account credentials to disk | `node scripts/meross-key.mjs` | `scripts/meross-key.mjs` |
| **Efficiency & Power Bases** | Strict separation of `Wall + System` (`effective`), `On-Board` (`sensor`), and `GPU Only` (`gpu`) bases; canonical power coverage (`wall` / `sensor` / `mixed` / `unknown`) + fresh covered node counts, redacted outage/recovering banners in `effective` mode, tok/W, J/tok, Wh/1M tokens, USD/1M electricity cost, projected 24h power cost, and TP-accurate watts/throughput accounting | `/efficiency`, `/fleet/power` | `web/src/lib/efficiency.ts`, `web/src/pages/EfficiencyPage.tsx` |
| **Persisted Energy Accounting & Historical AI Economics (`EnergyStore`)** | Bounded UTC hourly (7d) & daily (90d) persistence (`config/energy.json`, atomic `0600`) independent of UI; prefers cumulative `energyKwh` counter deltas (with bounded quantization plateau, flush-once anti-double-charge, spike & reset guards) over trapezoidal watt integration; asynchronous wall/sensor overlap clipping, non-gap-diluted average power, coincident peaks, 4-ledger separation (measured totals vs estimated shared-wall allocations), conservative active/idle/unknown split, aligned kWh & USD per 1M output tokens (complete TP only), and strictly separate hypothetical hosted API comparisons | `/energy`, `GET /api/energy`, `config/energy.json` | `shared/energyAccounting.ts`, `server/store/energyStore.ts`, `web/src/lib/energyView.ts`, `web/src/pages/EnergyPage.tsx` |
| **Passive Inference Performance Comparisons (`ComparisonStore`)** | Bounded 90-day calendar-age UTC daily cohort persistence (`config/comparisons.json`, expiring days older than `today - 89d` on load/observe/flush, atomic `0600` writes, `0700` dir, `0600` `.corrupt.*` backup, deterministic `250`/day admission cap, bounded `256` tracked omitted keys/day with lower-bound `omittedCohortCountIsLowerBound` saturation and `omittedObservationCount`, `500`/response cap with `truncated`/`omittedCohortCount`, structured as bounded daily rollups for future unified storage consolidation; no passive comparison cohort history is sent in `/ws` frames, while optional `EngineSnapshot.observedContextTokens` travels on snapshots when explicitly observed); active-only, phase-separated, anti-replay passive observation ingestion across 22 backends (TP head-only, safe `org/model` namespace preservation, conservative version/label allowlists, zero prompts/endpoints/secrets/commands); observed cohort grouping (`model`, evidenced `quantization`, `engine` + `version`, verified TP `hardware` + `gpuCount`, `tpLayout`, separated `cacheState`/`cacheEvidence`, strictly observed `contextBucket` never inferred from `contextLength`, `concurrencyBucket`, `measurementKind`); 3 separated throughput channels (`aggregate`, `directSingleRequest`, `estimatedPerRequest`), reported-window TTFT summaries (non-averaged p95 ranges), basis-separated aligned energy efficiency reused from `EnergyStore` (`wall-ac` vs `component-sensor`, never blended, honest `null` on shared meters/colocation/partial TP/transitions), compatibility evaluator (explicit `compareDimension`, overlapping-period flagging, suppressed deltas on incompatible pairs, zero unqualified winners), and formula-safe RFC 4180 CSV & JSON exports matching active filters and sort order | `/compare`, `GET /api/comparisons`, `config/comparisons.json` | `shared/comparisons.ts`, `server/store/comparisonStore.ts`, `web/src/lib/compareView.ts`, `web/src/pages/ComparePage.tsx` |
| **Cumulative Token Accounting (`TokenStore`)** | Persistent per-node/backend/model uncached/cached/output token totals, 90-day UTC daily buckets with overflow rollups, restart/reload safety, separate counter sources & volatile epochs, and fleet peak TPS records | `/tokens`, `config/tokens.json` | `server/store/tokenStore.ts`, `shared/types.ts` |
| **Hosted API Pricing & Live OpenRouter Sync** | OpenRouter live rate sync every 12h (`config/pricing-cache.json`, `0600`) with built-in snapshot fallback, manual refresh endpoint, prefix/KV cache USD savings, frontier API comparisons, and customizable $/kWh projected electricity cost with live `wall`/`sensor`/`mixed`/`unknown` coverage, fresh node counts, and meter fallback visibility | `GET /api/pricing`, `POST /api/pricing/refresh`, `POLYDASH_OPENROUTER_PRICING` | `server/store/pricingStore.ts`, `shared/pricing.ts`, `web/src/pages/TokensPage.tsx` |

---

## 4. Topology, Health Alerts, History & Activity

| Feature | What It Covers | Surface / Config | Owning Code |
| :--- | :--- | :--- | :--- |
| **Interconnect & TP Topology** | Automatic mesh discovery for dual-rail 200G RoCEv2 rings, confirmed 80G Thunderbolt 5 RDMA peer links, and multi-node Tensor-Parallel (`TP`) head/follower groups | `/topology`, `/api/snapshot` | `server/store/topologyBuilder.ts`, `web/src/components/TopologyRingSvg.tsx` |
| **Per-Platform Health Alerts** | Hysteresis-gated alerts (thermal, memory, RoCE, engine, node, disk, GPU) that advance only on distinct observations and hold on `null` readings; optional `sleepTolerant` flag suppresses `critical` "Node unreachable" alerts and critical outage activity spam for intermittent/mobile/laptop nodes while honestly reporting `status: "offline"` / `stale: true` (re-evaluates immediately on toggle) | `node.sleepTolerant`, Overview, Fleet Manage, Node Detail, `/api/snapshot`, `/api/agent/nodes` | `server/store/healthEvaluator.ts`, `server/store/clusterManager.ts` |
| **Collector Health & Diagnostics** | Pure derived fleet collector diagnostics using existing observations (zero extra probes): parser-evidenced `collectorSource`, last-known sample age & latency, freshness, allowlisted missing/capability-limit reasons, affected-first sorting with healthy access, and fresh same-GPU throttling + clocks diagnosis (stale-suppressed) | `/activity` (collapsible panel) | `shared/collectorDiagnostics.ts`, `web/src/components/CollectorHealthPanel.tsx` |
| **Rolling Time-Series History** | Persistent 2h and 24h per-node GPU/CPU/ANE/memory/TPS/RoCE/KV history plus fleet KPI sparklines | `GET /api/nodes/:id/history?range=2h\|24h`, `config/history.json` | `server/store/historyStore.ts` |
| **Cluster Activity Log** | Persistent chronological event feed for node, engine, thermal, memory, RoCE, power meter outage/recovery, and system transitions streamed over WebSocket | `/activity`, `/ws`, `config/activity.json` | `server/store/activityStore.ts`, `shared/powerMeterHealth.ts`, `web/src/pages/ActivityPage.tsx` |
| **Gamification Missions & Badges (`AchievementStore`)** | Cluster-wide 80-badge milestone & XP progression system across 8 categories (10 badges per category: `fleet`, `tokens`, `output`, `savings`, `energy`, `performance`, `caching`, `craft`) with 8 rank tiers derived strictly from allowlisted badge IDs (never trusting persisted XP); silent retroactive history bootstrap (`retroactive: true, unlockedAt: null`, never inventing timestamps) plus grouped redacted cluster-wide `system` Activity events (`nodeId: null`, `nodeName: null`) on live unlocks; separate `currentValue` vs `bestValue` tracking with raw unrounded threshold checks and floor-safe locked progress (`< 100%`), explicit caveats on hypothetical hosted API equivalent, decoupled O(1) `EnergyStore` `lifetimeMeasuredKwh` (stored atomically in `config/energy.json` immune to 90-day rollover, excluding estimated/calibrated power) vs token/pricing hot-path evaluation, anchored 90-day streak prefix rollover (`streakPrefixDays`/`streakPrefixBeforeDate` preserving unbroken streaks past 90 retained UTC dates), and complete-coverage active decode efficiency (`>= 20 tok/s`, `tok/J`, TP head counted once, failing closed on `0 W` or non-fresh online wall meters); Compare-shared active-decode gating (`evaluateAchievementEngineActivity`), independent plausible concurrency (`<= 10,000`), zero-credit MTP/speculative re-anchoring on discontinuities, and SHA-256 hashed normalized models with a bounded model-hash cache (zero raw model names, hosts, secrets, or errors on disk or wire); persisted in `config/achievements.json` (exclusive `wx` atomic `0600` writes, `0700` dir, `0600` `.corrupt.*` backup, schema v1 + `+5m` future guard); compact `achievementsSummary` on `/ws` (omitted when unchanged on WS v2 deltas = 0 steady-state bytes/tick) | `/missions`, `GET /api/achievements`, `config/achievements.json` | `shared/achievements.ts`, `server/store/achievementStore.ts`, `web/src/lib/achievementsView.ts`, `web/src/pages/MissionsPage.tsx` |

Each history response names a cursor in its `X-History-Cursor` header. `GET /api/nodes/:id/history?range=2h|24h&since=<cursor>` then returns only the points after it, plus `keep`, the number of older points that are still current. An unknown or missing cursor returns the full range.

---

## 5. Web UI Pages & Interactive UX

All routes are client-side routed in `web/src/lib/router.tsx` (preserving `?vendor=...` across navigations) and fed by a live WebSocket stream (opting into incremental history protocol v2 via `?protocol=2` with sequence/streamId validation, in-band `resync`, and HTTP `/api/snapshot` fallback/reconnect) in `web/src/lib/useClusterData.tsx` and `web/src/lib/wsClientState.ts`.

| Surface / Route | What It Provides | Owning Code |
| :--- | :--- | :--- |
| `/` (Overview) | Heterogeneous fleet cards, 7-tile clickable KPI strip, interconnect mini-map, alerts, token summary, activity feed, and empty-fleet onboarding | `web/src/pages/OverviewPage.tsx`, `web/src/components/NodeCard.tsx` |
| `/node/:id` | Per-node 2h/24h interactive charts, GPU/multi-GPU & CPU cluster (S/P/E) breakdowns, ANE rail, unified memory bar, thermals/fans, storage (with `NAS` badge on network mounts and `/storage` link), RDMA/network, processes, containers, and engine cards | `web/src/pages/NodeDetailPage.tsx`, `web/src/components/EngineDetailCard.tsx` |
| `/engines` | Fleet-wide view of all discovered inference engines with live throughput, slots, KV/prefix cache, MTP, and copyable endpoints | `web/src/pages/EnginesPage.tsx`, `web/src/components/ui/EndpointChip.tsx` |
| `/tokens` | 7d / 30d / All-Time token analytics, OpenRouter cost equivalents, cache savings, frontier comparisons, daily volume hover with real measured electricity cost alongside API equivalent, local electricity estimate, and click-to-filter model/node/engine breakdowns | `web/src/pages/TokensPage.tsx`, `web/src/lib/energyView.ts` |
| `/efficiency` | Fleet & per-node/meter energy efficiency (`tok/W`, `J/tok`, `Wh/1M`, `$/1M`), selectable power bases, and cumulative energy comparison | `web/src/pages/EfficiencyPage.tsx`, `web/src/lib/efficiency.ts` |
| `/energy` | Dedicated UTC period energy analytics (`Today`, `Yesterday`, `7D`, `30D`, `This Month`, `Custom`), flat & effective-UTC-date tariff estimates, strictly separated live projection vs measured history, keyboard/touch-accessible SVG charts (stacked daily with hover readout & floating details popover, 7D UTC heatmap, cumulative cost, power vs output, coverage gaps), meter/node/vendor drill-downs, and aligned historical AI economics | `web/src/pages/EnergyPage.tsx`, `web/src/lib/energyView.ts` |
| `/storage` | Local-first, progressive-disclosure cluster storage dashboard backed by `GET /api/storage`: adaptive KPI strip (fleet local free/total with covered/unsupported/offline counts, tightest local mount headroom, aggregate live disk I/O, plus a conditional Detected Network Shares tile rendered only when network mounts exist), searchable/filterable/sortable per-server local mount cards (`MicroBar`, `fsType`, NVMe max temp, live read/write throughput, honest unsupported/stale/offline/unavailable states), opt-in **Model Library** (compact opt-in empty state when disabled; footprint summary with logical vs. allocated bytes, incomplete bytes, complete-scan-only orphan blob candidates, and `Truncated` warnings; search + format/independent state/node filters; 4 overlapping state pills `Cached`/`Catalog`/`Loaded`/`Active`; admin-aware `Rescan Caches` via `POST /api/storage/refresh`), **Duplicate Candidates** panel (`Verified`/`Probable`/`Possible` confidence tiers with evidence, shared-backing alias vs. independent physical copy labeling, and logical vs. allocated breakdown), **Honest Multi-Factor Fit Indicators** (largest single local filesystem +10% headroom, estimated RAM/VRAM headroom, and complete-scan cached status with explicit unknown KV/runtime overhead disclaimer), and an optional Detected Network Shares section hidden on local-only clusters | `web/src/pages/StoragePage.tsx`, `web/src/lib/storageFetchController.ts`, `web/src/lib/modelLibraryView.ts`, `shared/storage.ts`, `shared/modelInventory.ts` |
| `/compare` | Passive inference performance comparisons across UTC calendar periods (`today`, `7d`, `30d`, `90d`, `custom`), Model/Engine/Min Samples/Search filters, sortable leaderboard (separated `aggregate`, `directSingleRequest`, and `estimatedPerRequest` throughput, reported-window TTFT, basis-separated energy efficiency, evidence quality & caveats, zero unqualified winners), side-by-side & engine-version comparison (explicit `compareDimension`, overlapping-period flagging, suppressed deltas when incompatible), 3 keyboard/touch-accessible SVG charts (single-basis Speed vs Energy scatter, Observed Context vs Decode, Concurrency vs Throughput), and formula-safe RFC 4180 CSV & JSON exports | `web/src/pages/ComparePage.tsx`, `web/src/lib/compareView.ts` |
| `/topology` | Interactive cluster ring/mesh SVG showing RoCEv2, TB5 RDMA, and TP groups with per-port rates and error deltas | `web/src/pages/TopologyPage.tsx`, `web/src/components/TopologyRingSvg.tsx` |
| `/activity` | Compact collapsible collector health diagnostics panel (affected-first, status & capability-limit filters, `/node/:id` links), active health alerts, and filterable cluster event timeline | `web/src/pages/ActivityPage.tsx`, `web/src/components/CollectorHealthPanel.tsx` |
| `/missions` | Cluster-wide 80-badge collectible medallion missions hall (10 per category across 8 categories) with circular Rank XP dial, tier counts, collapsible cluster milestone stats, Up Next shelf, 8-category/tier/status/search/sort filters, accessible native detail dialog with exact grouped token counts, separate current vs best-ever progress, honest retroactive/UTC unlock provenance, and inline methodology caveats | `web/src/pages/MissionsPage.tsx`, `web/src/lib/achievementsView.ts` |
| `/kiosk` | Wall-display dashboard with live clock, GPU vendor filter, theme toggle, and Screen Wake Lock API support | `web/src/pages/KioskPage.tsx` |
| `/fleet/manage` & `/nodes` | Admin fleet management: add/edit/enable-disable/reorder/delete nodes with admin unlock modal, `StrictMode`-safe mutation guards, and per-node opt-in `Scan local model caches` (`scanModelCaches`, privacy disclosure) + validated `modelDirs` (SSH/local nodes only) | `web/src/pages/FleetManagePage.tsx`, `web/src/components/AddNodeModal.tsx`, `web/src/lib/fleetManageActions.ts`, `web/src/lib/modelLibraryView.ts` |
| `/fleet/decode`, `/fleet/prefill`, `/fleet/power`, `/fleet/memory`, `/fleet/requests` | Clickable fleet KPI drill-down views with shared tab switcher | `web/src/pages/FleetMetricPage.tsx`, `web/src/components/FleetMetricTabs.tsx` |
| **Command Palette (`⌘K`)** | Keyboard-driven jump to any node, fleet KPI view, page, theme, sidebar toggle, or Add Node modal | `web/src/components/CommandPalette.tsx` |
| **GPU Vendor Filter** | Global `?vendor=nvidia\|apple\|amd` fleet scoping across Overview, KPIs, Efficiency, Energy, Storage, Compare, Tokens, Activity, and Kiosk (with TP-safe & single-vendor-meter math) | `web/src/lib/vendorFilter.ts` |
| **4 Neutral Themes** | `dark`, `oled`, `light`, and `white` themes persisted in `localStorage` (`polydash-theme`) | `web/src/lib/theme.tsx`, `web/src/index.css` |
| **Browser Auth Gate & Admin Unlock** | Login gate when `POLYDASH_AUTH_READ=1` and inline admin-token unlock for mutating fleet config | `web/src/components/AuthGate.tsx`, `web/src/lib/adminUnlock.ts` |

---

## 6. HTTP, WebSocket & Agent Discovery APIs

### Core Server & Admin API (`server/index.ts`)

| Endpoint | Access | Purpose |
| :--- | :--- | :--- |
| `GET /api/health` | Public | Lightweight liveness check and online/total node counts |
| `GET /api/snapshot` | Read | Full `ClusterSnapshot` (nodes, power meters, topology, alerts, tokens, pricing, activity) |
| `GET /api/nodes/:id/history` | Read | Per-node rolling history (`?range=2h\|24h`) |
| `GET /api/energy` | Read | Bounded UTC energy consumption, coverage, meter/node/vendor drill-downs, and aligned historical AI economics (`?period=today\|yesterday\|7d\|30d\|month\|custom&from=&to=&vendor=`) |
| `GET /api/comparisons` | Read | Bounded UTC passive inference performance cohorts, matched engine-version pair suggestions, and capacity/truncation metadata (`?period=today\|7d\|30d\|90d\|custom&from=&to=&vendor=&model=&engine=&minSamples=`; `Cache-Control: no-store`) |
| `GET /api/achievements` | Read | Cluster-wide 80-badge achievements report (10 per category) with derived XP/rank/tier counts, lifetime & peak stats, and per-badge `currentValue`/`bestValue` progress (`Cache-Control: no-store`) |
| `GET /api/storage` | Read | Live derived local-first cluster storage overview (conservatively deduplicated local capacity, tightest mount headroom, live disk I/O, honest unsupported/offline/stale states, optional detected network shares, and opt-in on-disk model library & duplicate candidates from `server/collectors/modelCacheScanner.ts`, `shared/gguf.ts`, and `shared/modelInventory.ts`; `?vendor=all\|nvidia\|apple\|amd`, `Cache-Control: no-store`) |
| `POST /api/storage/refresh` | Admin | Rate-limited (10s cooldown) single-flight rescan trigger for opted-in (`scanModelCaches: true`) online nodes (`Cache-Control: no-store`) |
| `GET /api/pricing` | Read | Current OpenRouter/snapshot pricing state and rate map |
| `POST /api/pricing/refresh` | Admin | Trigger an immediate OpenRouter pricing refresh |
| `GET /api/config` | Admin | Redacted node & power-meter configuration (`hasApiKey`/`hasSecret` booleans only) |
| `POST /api/nodes` | Admin | Add a node to `config/nodes.json` and start its collector |
| `POST /api/nodes/reorder` | Admin | Atomically persist a full node display-order permutation |
| `PATCH /api/nodes/:id` | Admin | Update node config (enforcing origin-scoped secret rules) |
| `DELETE /api/nodes/:id` | Admin | Remove node, dispose collector, and clean up active alerts |
| `POST /api/power-meters` | Admin | Add an external AC wall power meter (rejects overlapping `nodeIds`) |
| `PATCH /api/power-meters/:id` | Admin | Update power meter config (enforcing origin-scoped secret rules) |
| `DELETE /api/power-meters/:id` | Admin | Remove power meter and dispose its collector |
| `GET /api/auth/status` | Public | Report read-auth requirement, current session role, and admin availability |
| `POST /api/auth/session` | Public | Exchange bearer token for an `HttpOnly; SameSite=Strict` `polydash_session` cookie |
| `POST /api/auth/logout` | Public | Clear session cookie and immediately close cookie-derived WebSocket clients |
| `POST /api/auth/ws-ticket` | Read | Mint a session-bound, single-use 30-second `/ws?ticket=` upgrade ticket |
| `WS /ws` | Read | Live snapshot & activity stream (cookie ticket or `Authorization: Bearer`); supports legacy full snapshots (`/ws`) and opt-in versioned incremental history updates (`/ws?protocol=2`: `streamId`/`seq`/`baseSeq` `snapshot_full` + history-only `snapshot_delta` for node/fleet history & daily token buckets, in-band `resync`, and slow-consumer full-snapshot recovery) in `server/wsStream.ts` and `shared/wsDelta.ts` |

### Read-Only Agent & Placement API (`server/routes/agentApi.ts`)

| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/agent` | Discovery index with live fleet counts (`freeNodes`, `busyNodes`, `dockerReadyNodes`, `activeEndpoints`) |
| `GET /api/agent/openapi.json` | OpenAPI 3.1.0 specification for `/api/agent/*` |
| `GET /api/agent/nodes` | Token-efficient node summaries (availability, memory, storage, Docker, RDMA, engines; supports `?freeOnly=true`, `?dockerOnly=true`) |
| `GET /api/agent/nodes/:id` | Single-node lookup (exact ID or unambiguous alias) with optional inline eligibility check |
| `GET /api/agent/placement` & `POST /api/agent/placement` | Single-node and multi-node confirmed RDMA peer-group placement solver (`minAvailableMemoryGiB`, `minAvailableStorageGiB`, `requireFree`, `requireDocker`, `requireRdma`, `minNodes`, `prefer`) |
| `GET /api/agent/endpoints` | Live inference endpoint catalog (`?reachableOnly=true`, `?model=`, `?backend=`, `?node=`, `?activeOnly=true`) |
| `GET /api/agent/models` | Unified opt-in on-disk cached and live-served model catalog (`?model=`, `?format=`, `?node=`, `?state=cached\|catalog\|loaded\|active`; never exposes raw paths or non-opted-in on-disk caches) |
| `GET /llms.txt` | Concise `llmstxt.org` discovery index |
| `GET /llms-full.txt` | Self-contained API reference with schemas and `curl` recipes |
| `GET /AGENTS.md` | Runtime operational manual for lab agents (strictly runtime-only) |
| `GET /.well-known/agent.json` | Machine-readable well-known agent capability card |

---

## 7. Security, Authentication & Environment Variables

| Variable | Default | Purpose | Owning Code |
| :--- | :--- | :--- | :--- |
| `PORT` | `5555` | HTTP and WebSocket listen port | `server/index.ts` |
| `BIND_HOST` | `127.0.0.1` | Bind address (loopback by default; explicit opt-in for LAN) | `server/index.ts` |
| `POLYDASH_TOKEN` | _(unset)_ | Admin token for `/api/config`, `/api/nodes`, `/api/power-meters`, `/api/pricing/refresh`, and reads | `server/index.ts` |
| `POLYDASH_READ_TOKEN` | _(unset)_ | Least-privilege read-only token for read APIs, discovery docs, `/ws`, and WS tickets | `server/index.ts` |
| `POLYDASH_AUTH_READ` | _(unset)_ | Require authentication on read APIs, root discovery docs, and `/ws` | `server/index.ts` |
| `POLYDASH_SESSION_TTL_MS` | `86400000` (24h) | Browser session cookie lifetime in milliseconds | `server/index.ts` |
| `POLYDASH_PUBLIC_URL` | _(unset)_ | Canonical external base URL emitted by discovery docs behind reverse proxies | `server/index.ts`, `server/routes/agentApi.ts` |
| `POLYDASH_ALLOWED_ORIGINS` | _(unset)_ | Extra allowed CORS / WebSocket / cookie-CSRF origins beyond exact same-origin | `server/index.ts` |
| `POLYDASH_TRUST_PROXY` | _(unset)_ | Trust `X-Forwarded-Proto: https` behind a non-loopback TLS reverse proxy for `Secure` cookies | `server/index.ts` |
| `POLYDASH_DEMO` | _(unset)_ | Launch synthetic 6-node demo fleet without SSH or external network access | `server/index.ts`, `server/store/pricingStore.ts` |
| `POLYDASH_OPENROUTER_PRICING` | `1` (enabled) | Toggle live 12h OpenRouter pricing sync (`0` for air-gapped environments) | `server/store/pricingStore.ts` |
| `POLYDASH_MODEL_SCAN_INTERVAL_MS` | `300000` (5m) | Background cadence (clamped 2m–15m) for strictly opt-in (`scanModelCaches: true`) on-disk model cache scans | `server/collectors/modelCacheScanner.ts` |

**Core security controls:** origin-scoped secret persistence (`0600` atomic writes + `0700` new config dirs in `server/config.ts`), strict `Origin`/CSRF checks, session-bound single-use WS tickets with instant logout/rotation/expiry revocation, wildcard/path-traversal/prototype-pollution validation, `redirect: "error"` on outbound probes, and strict `reachableOnly=true` gating.

---

## 8. Deployment & Repository Tooling

| Feature | What It Provides | Surface / Command | Owning Code |
| :--- | :--- | :--- | :--- |
| **Docker & Docker Compose Deployment** | Loopback-by-default container deploy with isolated `--demo` mode, `tmpfs` ephemeral SSH staging, rollback protection, and LAN/proxy flags | `./scripts/deploy-docker.sh`, `docker compose up -d --build` | `scripts/deploy-docker.sh`, `Dockerfile`, `docker-compose.yml` |
| **Apple Container Deployment** | Native macOS Apple Container CLI deployment with per-run ephemeral SSH staging and rollback protection | `./scripts/deploy-apple-container.sh` | `scripts/deploy-apple-container.sh` |
| **Ephemeral SSH Key Stager** | Cycle-safe unlimited-depth `Include` & quoted-path normalization, strict symlink/outside-root rejection, Linux `0600` staging, and `ssh -G` validation | Container entrypoint staging | `scripts/stage-ssh.mjs` |
| **SemVer Bump CLI** | Synchronized SemVer version bumping across `package.json`, `web/package.json`, lockfiles, and `shared/version.ts` | `npm run version:bump -- <patch\|minor\|major\|X.Y.Z>` | `scripts/bump-version.mjs`, `shared/version.ts` |
| **CI TAP Verification & Hygiene Suite** | Enforces 0 skipped/todo tests, exact live loopback security/reorder tests, RFC 5737/privacy hygiene, and feature-map sync | `npm test`, `scripts/verify-ci-tap.mjs` | `scripts/verify-ci-tap.mjs`, `tests/deploy-and-hygiene.test.ts`, `tests/features-doc.test.ts` |

---

## 9. Intentional Non-Goals & Architectural Boundaries

Check these before proposing additions — they are **intentional invariants** (see [`CONTRIBUTING.md`](../CONTRIBUTING.md)):

- **Strictly read-only Agent API:** `/api/agent/*` never exposes write, launch, restart, or mutation endpoints.
- **Zero `sudo` on monitored hosts:** Collectors must never require `sudo` over SSH or locally.
- **Honest `null` telemetry:** Missing or auth-gated metrics stay `null` — never synthesize `0` or estimated hardware counters.
- **No credential leakage or cross-origin reuse:** Generic port probing never sends stored `apiKey`/`secret` values; changing a node/meter destination, transport, or port requires re-entry or explicit clearing.
- **Strict transport/platform pairing:** `connection: "http"` is restricted to `platform: "lucebox"` and `platform: "http-endpoint"`, `connection: "local"` is rejected for both, `connection: "ssh"` is rejected for `platform: "http-endpoint"`, and node `apiKey` is strictly restricted to `platform: "lucebox"` or `platform: "http-endpoint"` with `connection: "http"` (scoped solely to the exact configured `(host, effective apiPort)` origin).
- **Runtime vs. repo `AGENTS.md` boundary:** HTTP `GET /AGENTS.md` served by a running instance stays strictly runtime-only (live fleet status, placement, endpoints); contributor & PR rules stay in repository docs (`CONTRIBUTING.md`, `docs/FEATURES.md`).
- **Passive-only comparisons (no synthetic benchmark runner):** `/compare` records only passive active inference observations without issuing live completions, running benchmark harnesses, adding extra device probes, or claiming unqualified winners across heterogeneous cohorts.
- **Inference runtimes only (no API proxies/routers):** `EngineProbe` tracks actual local/appliance inference engines rather than routing proxies such as LiteLLM (ignored during auto-discovery).
