# Local llama.cpp Endpoint — Gemma 4 E2B QAT (sub-LM for TraceDigest)

> Research design & plan. This is the spec-level document; a granular task-by-task
> implementation plan can be derived from it via the writing-plans skill when ready.

**Goal:** Stand up a local, OpenAI-compatible `llama.cpp` (`llama-server`) endpoint serving `unsloth/gemma-4-E2B-it-qat-GGUF` for use as TraceDigest's `DSPY_RLM_LM` (the cheaper coding-tuned sub-LM that drives the RLM inner REPL). General-purpose enough for any OpenAI-compatible client, but tuned and profiled around the sub-LM workload.

**One-line identity:** *A local Gemma 4 E2B endpoint, staged up under a 6 GB GPU constraint — measure first, then add MTP and parallelism from data.*

---

## How we got here (context)

- **Original idea (dropped):** serve the model with **vLLM**. Dropped because the model is a **GGUF** release (`unsloth/...-qat-GGUF`) and vLLM's primary format is HuggingFace `safetensors`/compressed-tensors. vLLM's GGUF support is limited and not the intended path for this checkpoint.
- **Pivot:** use **`llama.cpp` (`llama-server`)** — the native runtime for GGUF, and the path the model card itself documents. It also ships **MTP (Multi-Token Prediction) speculative-decoding** support, which was a stated reason for choosing llama.cpp.
- **Hardware reality (the central constraint):** a **6 GB NVIDIA GPU** with **system contention** (the GPU also drives the OS/display, so usable VRAM is < 6 GB). This makes "4-way parallel + MTP + multimodal" infeasible at once and forces a **measurement-driven, staged rollout** rather than a fixed launch config.
- **Scope refinement:** workload is **text-only** (the RLM sub-LM writes Python to probe traces — no image/audio). Multimodal build is explicitly out of scope for now.
- **Thinking mode:** **OFF**, enforced at the server via `--reasoning off` (the E2B chat template injects `<|think|>` by default, so this flag is required — see the "Thinking-OFF contract" section).

---

## The model

**Checkpoint:** [`unsloth/gemma-4-E2B-it-qat-GGUF`](https://huggingface.co/unsloth/gemma-4-E2B-it-qat-GGUF) (Apache-2.0; derived from `google/gemma-4-E2B-it`).

**Quantization chosen:** `UD-Q4_K_XL` (Unsloth Dynamic 2.0, ~2.62 GB). This is the card's recommended ready-to-deploy quant and a good quality/size trade-off for a memory-constrained GPU. Alternatives available in-repo (fallback if VRAM is tight): `UD-Q2_K_XL` (~2.19 GB, smaller), `Q8_0`, `BF16`/`F16` (larger). Exact sizes for the larger quants to be confirmed from the repo's file listing at install time — only `UD-Q4_K_XL` and `UD-Q2_K_XL` sizes are relied on in the budget above.

**Relevant Gemma 4 E2B specs (from the card):**

| Property | Value |
|---|---|
| Effective parameters | 2.3B (5.1B with embeddings) |
| Layers | 35 |
| Sliding window | 512 tokens (hybrid local + global attention) |
| Context window | up to 128K tokens |
| Modalities supported by weights | Text, Image, Audio — **we use Text only** |
| Recommended sampling | `temperature=1.0, top_p=0.95, top_k=64` (server default; DSPy overrides per call) |
| Thinking trigger | `<|think|>` token at start of system prompt — **we omit it (OFF)** |
| Native system role | Yes (Gemma 4 improvement over Gemma 3) |

---

## Architecture & data flow

```
TraceDigest RLM inner loop  ──(OpenAI HTTP)──►  llama-server (127.0.0.1:8080)
  (dspy.LM, DSPY_RLM_LM)                            │
                                                    ├─ Gemma 4 E2B  (UD-Q4_K_XL)
                                                    ├─ MTP drafter  (Phase 2+ only)
                                                    └─ N parallel slots (2 → from data)
```

The endpoint is a generic OpenAI-compatible server (any tool/editor can hit `/v1/chat/completions`), but its tuning, profiling workload, and DSPy integration are oriented to the sub-LM role: many short, code-centric calls.

**DSPy wiring (`.env`):**

```
DSPY_RLM_LM=openai/gemma-4-e2b-local
OPENAI_BASE_URL=http://127.0.0.1:8080/v1
OPENAI_API_KEY=none
```

`gemma-4-e2b-local` is just a model-name string the client sends; the server ignores it (only one model is loaded). The name is deliberately not a real hosted model, so a misconfigured base URL fails fast rather than silently hitting a cloud API.

---

## Hardware budget (6 GB GPU, contended)

Order-of-magnitude VRAM estimate for the loaded server, before any KV cache:

| Component | Estimate |
|---|---|
| Model weights (`UD-Q4_K_XL`) | ~2.6 GB |
| MTP drafter (`mtp-gemma-4-E2B-it.gguf`, Q4_0) | ~1.3 GB (Phase 2 only) |
| CUDA context + runtime overhead | ~0.5 GB |
| **Subtotal (Phase 1, no MTP)** | **~3.1 GB** |
| **Subtotal (Phase 2, +MTP)** | **~4.4 GB** |

These are estimates to be confirmed empirically in Phase 1; they drive the KV-cache budget. With KV quantized to `q8_0` (~half of FP16), the remaining budget on a contended 6 GB card covers ~2 slots at moderate per-slot context in Phase 1, and is tight once MTP is added in Phase 2 — which is exactly why slot count and context are tuned from data in Phase 3, not fixed upfront.

---

## Staged rollout (measurement-driven)

| Phase | Slots | MTP | Goal | Success criteria |
|---|---|---|---|---|
| **1 — Baseline** | 2 | off | Stand up the server; measure the floor | `/v1/chat/completions` responds correctly; profiler writes a baseline report (output tok/s aggregate + per-request, TTFT, p50/p95 latency, VRAM peak, error rate) |
| **2 — +MTP** | 2 | on | Re-profile with speculative decoding | Comparison report vs Phase 1; **decision rule — keep MTP if ≥ 1.3× throughput at ≤ +0.5 GB VRAM peak**, otherwise revert to baseline |
| **3 — Upscale** | from data | from data | Tune slot count and per-slot context | Pick the highest slot count in {2, 3, 4} with < 2× TTFT regression and no OOM under a soak test; `uv run python scripts/summarize_one.py` runs end-to-end against the endpoint |

The decision rule and thresholds are **starting points** — revise them once Phase 1 data is in hand.

### Phase 1 results (Task 9, baseline, no MTP, 2 slots)

RTX 4050 Laptop + CUDA 12.4 build, `UD-Q4_K_XL`, `-c 32768 --parallel 2`, KV `q8_0`, `--reasoning off`. Canned RLM-style prompts, `max_tokens=400`:

| metric | serial (c=1) | load (c=2) |
|---|---|---|
| throughput | 163 tok/s | 253 tok/s |
| TTFT p50 / p95 | 0.10s / 0.12s | 0.19s / 0.23s |
| latency p50 / p95 | 2.24s / 4.30s | 2.66s / 4.87s |
| requests ok / failed | 3 / 0 | 6 / 0 |
| **VRAM peak** | **4154 MiB / 6141** | **4154 MiB / 6141** |

**Go/no-go for Phase 2:** **GO.** 0 failures; headroom = 6141 − 4154 ≈ **1990 MiB**, against a ~1.3 GB MTP drafter need. Tight under load but feasible; the partial-offload fallback (`-ngl < 999`) is ready if Phase 2 OOMs. Concurrency-2 yields ~1.55× serial throughput for modest latency cost — good scaling on the small model.

### Phase 2 results + verdict (Task 10, +MTP, 2 slots)

`--spec-type draft-mtp --spec-draft-n-max 4` added; drafter `mtp-gemma-4-E2B-it.gguf` auto-loaded from `-hf` (verified in log); `thinking = 0` preserved; drafter KV is `f16`:

| metric | baseline | +MTP | delta |
|---|---|---|---|
| VRAM peak | 4154 | 4254 | **+100 MiB** |
| throughput serial (c=1) | 163 | 266 | **1.63×** |
| **latency p50 serial** | 2.24s | **1.14s** | **~halved** |
| throughput load (c=2) | 253 | 270 | 1.07× |
| latency p50 load (c=2) | 2.66s | 1.80s | lower |
| failures | 0 | 0 | — |

**Verdict: KEEP MTP.** The original decision rule (≥1.3× load-throughput at ≤+0.5 GB VRAM) technically failed on load-throughput (1.07×), but the data showed the rule targeted the wrong metric: **MTP's benefit is per-request latency (~halved), not saturated aggregate throughput** (at c=2 the GPU is already busy, so spec-decode adds little on top). For the actual `DSPY_RLM_LM` workload — the RLM inner loop makes many largely *sequential* calls where latency dominates wall-clock — the latency halving at +100 MiB is the valuable trade. **Decision rule revised:** weigh per-request latency and serial throughput, not just saturated load-throughput.

**Locked config going into Phase 3:** `--phase mtp` (MTP **on**), `--reasoning off`, KV `q8_0`. Slot count is what Phase 3 now sweeps. Headroom remaining: 6141 − 4254 ≈ **1887 MiB**.

### Phase 3 results + locked config (Task 11, slot sweep, MTP on)

| slots (`--parallel`) | load tok/s (c=N) | load latency p50 | load TTFT p50 | VRAM peak | failures |
|---|---|---|---|---|---|
| 2 | 270 | 1.80s | 0.222s | 4254 | 0 |
| **3 (chosen)** | **404** | 2.64s | 0.224s | 4173 | 0 |
| 4 | 399 | 3.10s | 0.334s | 4207 | 0 |

**Verdict: lock at 3 slots.** Throughput peaks at 3 slots (404 tok/s, +50% over 2 slots); 4 slots adds latency and TTFT regression for **zero** throughput gain. The constraint is **GPU compute saturation, not VRAM** — memory was never the limiter (all configs sit at ~4.2 GB, ~1.9 GB headroom). The original "is 6 GB enough?" worry is settled: comfortably, even with MTP + 3 slots.

**Final locked config (recorded in `.env`):**

| param | value |
|---|---|
| `LLAMA_SERVER_BIN` | `C:\Users\prath\AppData\Local\llama-cuda\llama-server.exe` (CUDA 12.4, b9637) |
| `LLAMA_QUANT` | `UD-Q4_K_XL` |
| `LLAMA_PARALLEL` | **3** |
| `LLAMA_CTX_TOTAL` | 32768 (→ 10922 tokens/slot) |
| `LLAMA_KV_TYPE` | `q8_0` |
| `LLAMA_NGL` | 999 (full GPU offload) |
| `LLAMA_REASONING` | `off` |
| MTP | **on** (`--phase mtp` → `--spec-type draft-mtp --spec-draft-n-max 4`) |
| Launch | `scripts/serve_llamacpp.py --phase mtp` (foreground) or `scripts/serve-detached.ps1 -Phase mtp -Parallel 3` (backgrounded, tool-safe) |

### Task 12 — DSPy integration check

`scripts/check_dspy_endpoint.py` builds a `dspy.LM` directly against the local endpoint and runs a code-generation prediction (1 serial + 3 concurrent). **Result: PASS** — clean code returned, no thinking markers, 3/3 concurrent calls succeeded.

**Findings:**

1. **llama-server ignores the model-name string** in the request body — it serves whatever GGUF is loaded. So the existing `DSPY_RLM_LM` value (`openai/glm-4.5-air`) works as-is against the local base URL; only `OPENAI_BASE_URL`/`DSPY_API_BASE` needs to point at `127.0.0.1:8080/v1`. Convenient for swapping the RLM driver to local without renaming anything.
2. **Routing limitation blocks the full `summarize_one.py` run (follow-up, out of this plan's scope):** `tracedigest/config.py:42` routes *all* `openai/*` models through a single `DSPY_API_BASE`. Setting it to local would also misroute the hosted Stage-2 rephrase model. To run the full pipeline with **RLM-local + rephrase-hosted**, `tracedigest.config` needs **per-role base URLs** (e.g. `DSPY_RLM_API_BASE` vs `DSPY_REPHRASE_API_BASE`). Tracked as a follow-up; the endpoint itself is ready.
3. **Model-capability caveat for the full RLM loop:** the RLM inner loop makes many structured-output / code-probing calls. Whether the 2.3B Gemma E2B (no thinking) follows that structured format reliably enough for the full RLM is unverified — the focused check used plain code-gen, not RLM-style structured extraction. A real `summarize_one.py` run (after finding #2 is fixed) is the test that answers this.

---

## llama-server invocation

### Phase 1 (baseline)

Mirrors the model card's recommended command, with KV quantization added to respect the 6 GB budget, and `--reasoning off` to enforce the thinking-OFF contract at the server (see that section):

```
llama-server \
  -hf unsloth/gemma-4-E2B-it-qat-GGUF:UD-Q4_K_XL \
  -ngl 999 -fa on \
  -c 32768 --parallel 2 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --host 127.0.0.1 --port 8080 \
  --reasoning off \
  --jinja -t 4
```

### Phase 2 (delta only)

Add speculative decoding (drafter is auto-discovered from `-hf` per the card; no `--model-draft`). `--reasoning off` is kept:

```
  --spec-type draft-mtp --spec-draft-n-max 4
```

### Flags verified at implementation time (Task 8)

> Per the project's "don't claim correctness you haven't verified" rule, these were flagged for verification and are now resolved against llama.cpp b9637:

- **`-c` / `--ctx-size` with `--parallel > 1` — RESOLVED.** `-c` is the *total* KV budget split across slots. Smoke-test log with `-c 32768 --parallel 2` showed `new slot, n_ctx = 16384` × 2. So per-slot context = `ctx_total / parallel`.
- **`-t` / `--threads`** — left at 4 (host has ample CPU; not a bottleneck since inference is GPU-bound on this small model).
- **`--jinja` + the Gemma 4 E2B chat template — RESOLVED (with a surprise).** The default template **injects `<|think|>` into the system turn** (`init: chat template, thinking = 1`), so "omit the token from the prompt" was *insufficient*. Fixed by enforcing **`--reasoning off`** at the server, which yields `thinking = 0` and clean non-empty completions (verified: `finish_reason=stop`, no `reasoning_content`, 22 completion tokens for a one-line-code task).
- **MTP drafter resolution via `-hf`** — still to confirm at Phase 2 startup (Task 10).

---

## Thinking-OFF contract

Thinking is **OFF** for this endpoint, enforced **at the server** as the primary mechanism, with prompt-side checks as defense-in-depth.

**Primary enforcement — server flag (verified working in Task 8):**

- The launcher passes **`--reasoning off`** (configurable via `LLAMA_REASONING`, default `off`). This is necessary because the Gemma 4 E2B chat template (loaded via `--jinja`) **injects `<|think|>` into the system turn by default** (`init: chat template, thinking = 1`), so merely omitting the token from the request prompt is *not* sufficient. With `--reasoning off`, the server reports `thinking = 0` and produces clean non-empty completions with no `reasoning_content`.

**Defense-in-depth — prompt side:**

1. **Profiler (`profile_endpoint.py`)** — canned prompts and replayed call logs must not contain `<|think|>` (unit-tested: `test_canned_prompts_have_no_think_token`).
2. **DSPy config** — the TraceDigest RLM sub-LM system prompt must not include `<|think|>`. Owned by the TraceDigest program config; called out here as a hard dependency.

If a later phase wants thinking on, flip `LLAMA_REASONING=on` in `.env` and restart — no code change or DSPy edit required. (For E2B specifically, the token's presence is what enables thinking; the larger variants would additionally emit empty thought tags.)

If a later phase wants thinking on, it is enabled purely by adding the token on the DSPy side — no server restart required.

---

## Profiling methodology

- **Tool:** `scripts/profile_endpoint.py` (uv/Python; matches the existing flat `scripts/` convention). Uses the `openai` client to issue concurrent requests against `127.0.0.1:8080/v1`.
- **VRAM measurement:** polls `nvidia-smi --query-gpu=memory.used --format=csv` via `subprocess` (no extra dependency; avoids `pynvml`). Samples on a timer during the run and records the peak.
- **Workload:**
  - **Phase 1** — a small canned set of RLM-style prompts (a chunk of agent trace + "write Python to extract X"). Short prompts (~1–4K tokens), short code completions (~200–800 tokens), reflecting the real sub-LM call shape.
  - **Phase 2+** — **replays real sub-LM calls** captured by the project's existing `CallLogger` from `runs/calls/*.jsonl`. This reuses infra already in the repo and measures the actual production workload rather than a synthetic one.
- **Metrics recorded (per phase):** aggregate and per-request output tokens/sec, time-to-first-token (TTFT), p50/p95 end-to-end latency, VRAM peak, error/OOM rate, slot utilization.
- **Concurrency ramp:** each phase runs at 1, then N (N = current slot count) concurrent requests, so single-request latency and saturated throughput are both captured.
- **Outputs:** a JSON blob + a Markdown report under `runs/profiling/<phase>-<timestamp>/` (gitignored, consistent with the existing `runs/` convention).

---

## Server launch script

**`scripts/serve_llamacpp.py`** — a phase-aware Python launcher that keeps everything in the uv/Python world and reads tunables from `.env`. It:

1. Resolves `llama-server` binary path (env-overridable).
2. Builds the argv from `--phase {baseline,mtp}` plus env-driven params (port, host, threads, KV type, per-slot context, slot count).
3. **Prints the exact command it is about to run** (transparency / debuggability — the literal binary + flags are always visible).
4. Shells out to the native `llama-server`, forwarding its stdout/stderr.

Run as: `uv run python scripts/serve_llamacpp.py --phase baseline` (or `--phase mtp`).

Rationale for a Python launcher over a raw `.ps1`: configurability via `.env`, phase selection, and consistency with the all-Python `scripts/` directory — while still surfacing the real underlying command for debugging.

---

## llama.cpp install (Windows + CUDA)

- **Primary path:** pre-built CUDA release binary from the `llama.cpp` releases page (fastest route to the first profile). Verify `llama-server --version` runs and reports CUDA.
- **Fallback path:** build from source with CMake + CUDA Toolkit (only if a required flag, e.g. a specific MTP option, is absent from the pre-built binary).
- **Pre-flight:**
  - CUDA runtime/toolkit present and visible to the binary.
  - HuggingFace auth: the unsloth GGUF repo is Apache-2.0 and *likely ungated*, but the underlying `google/gemma-4` line may require a license acceptance that can cause a 401 on derivative pulls. Handle with `huggingface-cli login` using the token from `.env` (the project already depends on `huggingface-hub`); if the `-hf` pull 401s, accept the license on the base model page and retry.
  - Binary path recorded in `.env` (consumed by the launcher).

### Verified install findings (Task 7)

Recorded so the verified facts aren't lost:

- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU, **6140 MiB total, ~5072 MiB free** (system/display uses ~1072 MiB). Confirms the contended-6 GB budget: only ~5 GB is actually usable, tightening the Phase 2 MTP fit further.
- **Driver:** 591.74, supporting **CUDA up to 13.1** → the **CUDA 12.4** prebuilt build is compatible; the **CUDA 13.3** build is not (needs a newer driver).
- **Binary chosen:** prebuilt `llama-b9637-bin-win-cuda-12.4-x64.zip` (b9637) at `C:\Users\prath\AppData\Local\llama-cuda\llama-server.exe`.
- **CUDA runtime DLLs ship separately:** the build zip does NOT bundle `cudart64_12.dll`; the matching `cudart-llama-bin-win-cuda-12.4-x64.zip` must be extracted into the same folder. Without it, `--list-devices` shows no CUDA device (silent CPU fallback). After adding cudart: `CUDA0: NVIDIA GeForce RTX 4050 Laptop GPU (6140 MiB, 5072 MiB free)`.
- **winget gotcha:** `winget install ggml.llamacpp` installs a **Vulkan** build (`llama-b9637-bin-win-vulkan-x64.zip`), not CUDA. Vulkan would run on the NVIDIA GPU but is slower and has uncertain `-fa`/MTP support — rejected in favour of the CUDA prebuilt above.
- **Flags present in b9637 (verified):** `-fa/--flash-attn`, `--spec-type` (accepts `draft-mtp`), `--spec-draft-n-max`, `-hf`. So the launcher's argv (Tasks 2–3) is valid as-written for this version.
- **`LLAMA_SERVER_BIN` set** in the real `.env` (gitignored); `.env.example` committed as the template.

---

## Proposed file structure

```
exploring_summarisation/
├── plans/
│   ├── code-summarization.md          # existing
│   └── local-llamacpp-endpoint.md     # NEW — this file
├── scripts/
│   ├── load_traces.py                 # existing
│   ├── summarize_one.py               # existing
│   ├── serve_llamacpp.py              # NEW — phase-aware launcher
│   └── profile_endpoint.py            # NEW — profiler
└── runs/
    └── profiling/                     # NEW (gitignored) — phase reports
        └── <phase>-<timestamp>/
```

**New pyproject dependency:** `openai>=1.0` (used by the profiler client; the launcher shells out and needs no extra dep). Add to `[project].dependencies` to match the existing flat-deps style.

**`.env` additions (gitignored already):** `LLAMA_SERVER_BIN`, `LLAMA_HOST`, `LLAMA_PORT`, `LLAMA_THREADS`, `LLAMA_KV_TYPE`, `LLAMA_CTX_PER_SLOT`, `LLAMA_PARALLEL`, plus the `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `DSPY_RLM_LM` entries shown in the data-flow section.

---

## Pipeline / milestones

1. **Install + smoke test** — get `llama-server` running on Windows+CUDA; pull the model via `-hf`; confirm a single `/v1/chat/completions` round-trip returns a clean (non-thinking) completion.
2. **Launcher** — `serve_llamacpp.py` (`--phase baseline`) with `.env`-driven params and the printed-command transparency behaviour.
3. **Phase 1 profile** — `profile_endpoint.py` on canned RLM-style prompts; produce the baseline report; **empirically confirm the VRAM budget and `-c`/`--parallel` semantics**.
4. **Phase 2 profile** — flip to `--phase mtp`; re-profile; apply the decision rule; record the verdict.
5. **Phase 3 upscale** — sweep slot count {2, 3, 4} (and per-slot context) using the Phase 2 model-choice; soak-test; lock the final config.
6. **DSPy end-to-end** — point `DSPY_RLM_LM` at the endpoint and run `summarize_one.py`; confirm the RLM inner loop completes against the local model.

---

## Open questions & risks

1. **VRAM under system contention** — the core reason for staging. Phase 1 establishes the real floor; Phase 3 upscales only with hard data. If Phase 1 already OOMs, fallbacks are: KV type `q4_0`, smaller quant (`UD-Q2_K_XL`), or partial offload (`-ngl` < 999).
2. **`-c` / `--parallel` semantics** — flagged for verification, not assumed (see above).
3. **MTP drafter resolution via `-hf`** — card says auto-discovered; verify in server log at Phase 2.
4. **Profiling workload fidelity** — Phase 1 uses synthetic prompts; Phase 2+ replay of `runs/calls/*.jsonl` is the trustworthy signal. Until then, absolute numbers are indicative, not final.
5. **Sampling defaults** — card recommends `temp=1.0/top_p=0.95/top_k=64`, but sub-LM grounding likely wants lower temperature. **Left to DSPy per-call config**; the server ships defaults and does not override client sampling params.
6. **Thinking mode** — resolved: **OFF**, via prompt-side contract (no `<|think|>`). Documented as a hard dependency on the TraceDigest program config.

---

## Assumptions (stated)

- The endpoint is **general-purpose OpenAI-compatible**, but its design is driven by the TraceDigest `DSPY_RLM_LM` role — a text-only, many-short-calls, code-centric workload.
- **Text-only.** Multimodal (image/audio) build is out of scope; revisited only if a bigger GPU or a genuine multimodal need appears.
- **Thinking is OFF** for this endpoint's intended use, enforced by omitting `<|think|>` (E2B-specific clean disablement).
- **Platform is Windows + NVIDIA CUDA** (per the working environment); the launcher is Python but assumes a Windows-accessible `llama-server.exe`.
- VRAM budget figures are **estimates** to be confirmed empirically in Phase 1, not guarantees.
- No fine-tuning or training happens here; this is a serving-only spec.
