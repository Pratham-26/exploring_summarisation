# Code Summarisation — DSPy Agent-Trace Summariser ("TraceDigest")

> Research design & plan. This is the spec-level document; a granular task-by-task
> implementation plan can be derived from it via the writing-plans skill when ready.

**Goal:** Build a DSPy tool that ingests a coding-agent **session trace** and produces a concise, accurate summary of what the agent did, using a novel **RLM + rephrase** method. No LLM fine-tuning; no reference summary required.

**One-line identity:** *Summarise the agent's **process** (the trace), not just its **result** (the diff) — using recursive, trace-grounded reasoning.*

---

## How we got here (context)

This project pivoted during design. Captured so the rationale isn't lost:

- **Original premise (dropped):** fine-tune a small model (Liquid LFM2.5 / Qwen / FLAN-T5) on the `nuprl/AgentPack` dataset to generate commit messages from diffs.
- **Pivot reasons:**
  1. We're not fine-tuning an LLM — we're designing a **DSPy-based tool** with a **novel summarisation method** we co-design.
  2. The tool's input is a **full agent session trace** (conversation + tool calls + reasoning + final patch), not just a diff.
  3. **AgentPack has no traces** (columns: `event_id, agent, repo, sha, description, patch`) — only the final committed result. It therefore **cannot** be the trace eval set.
- **Consequence:** the trace data is sourced from OpenHands trajectories (`nebius/SWE-rebench-openhands-trajectories`). AgentPack has been dropped entirely — no traces, and its data + prep plan have been deleted.

---

## The novel method (the research contribution)

Two stages:

### Stage 1 — Recursive summarisation via DSPy RLM
Agent traces are long (21–100+ assistant turns, tool-call observations, often >100k tokens — too large for one context window). We use **`dspy.RLM` (Recursive Language Model)**:
- Recursively chunks the trace and reasons over it at multiple levels.
- Uses a **sandboxed Python REPL to programmatically probe the trace** (e.g., extract the ordered tool-call sequence, diff hunks, error/retry events, file touch-map) rather than naively stuffing the whole trace into one prompt.
- Output: a **draft process summary**.

### Stage 2 — Rephrase (expression)
A prose-strong model re-expresses the RLM's draft as a clear, well-structured summary. This stage sees **only the short draft** — never the raw trace — so an expensive prose model never pays long-context cost. It improves clarity, flow, and structure but must **not add information** (the draft is the sole source of truth).

**Specialisation of labour:** Stage 1 (RLM, code-tuned model) owns *grounding* — it greps the actual trace, so coverage is exhaustive and nothing is invented. Stage 2 (prose model) owns *expression*. Splitting them lets a coding-tuned model do the faithful digestion and a prose-strong model do the writing, with the long trace read exactly once.

> **Design change, flagged:** the earlier "critique → refine against the trace" stage was dropped. Feeding the whole trace into a critique stage doubles long-context cost and defeats the read-once contract. Faithfulness is now owned by Stage 1 (RLM greps the real trace) and *measured* by the reference-free eval — not enforced by a pipeline critique stage.

**Why this is novel:** (a) RLM applied to *agent-trace* summarisation with code-probing of the trace for grounding; (b) a clean specialisation-of-labour split (RLM grounds by grepping the trace; a prose model re-expresses) with the long trace read exactly once. Neither is standard for commit/trace summarisation (diff→message is well-trodden; trace→grounded-summary is not).

---

## Input data

**Trace source (resolved):** [`nebius/SWE-rebench-openhands-trajectories`](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) — 67,074 OpenHands (v0.54.0) trajectories on real GitHub issues (Qwen3-Coder-480B agent), **2.08 GB**, CC-BY-4.0.

Verified schema (each row):
- `trajectory` (list) — **full session**: `system` (initial prompt), `assistant` (reasoning + `tool_calls`), `user`/`tool` (environment observations). This is the Stage-1 input.
- `model_patch` (str) — final diff (unified).
- `resolved` (int) — `1` = agent solved the issue. Filter here for successful traces.
- `instance_id`, `repo`, `exit_status`, plus `gen_tests_correct` / `pred_passes_gen_tests` (agent-generated test signals).
- Avg 64.3 turns, max 100; **32,161 resolved**.

Load idiom (the card provides a `filter_and_deserialize` helper to unpack the serialized `tool_calls.arguments`):

```python
ds = load_dataset("nebius/SWE-rebench-openhands-trajectories", split="train")
resolved = ds.filter(lambda r: r["resolved"] == 1)  # ~32k successful traces
```

> `tool_calls.arguments` is stringified for storage; deserialize with `json.loads` before use (helper in the dataset card).

---

## Evaluation (reference-free)

> **Design change, flagged:** Earlier we said "NLG metrics only." Standard NLG metrics (BLEU, ROUGE, BERTScore) **require a reference summary**. You subsequently specified **no reference** ("we're building a summarisation tool"). Those two are incompatible, so the eval is **reference-free**. This is noted openly rather than silently.

Primary signals (no ground-truth summary needed):
- **Trace-grounded faithfulness** (0–1): fraction of summary claims that are supported by evidence in the trace. Computed by a verifier over (trace, summary).
- **Trace-grounded completeness** (0–1): are the trace's key events/decisions represented in the summary?
- **Intrinsic quality:** length distribution, structural coverage (phases/decisions mentioned), readability.

Optional add-on (if a holistic score is wanted later): **LLM-as-judge** holistic quality — still reference-free (the judge sees trace + summary, no gold). Listed as optional because it reintroduces an LLM dependency in the loop.

These metrics are implementable as a DSPy metric function returning rich feedback — suitable for both evaluation and GEPA optimisation.

---

## DSPy build approach (skills mapping)

The available DSPy skills map directly onto the build:

| Build area | Skill |
|---|---|
| Typed Signatures, `dspy.Module`, Predict/ChainOfThought/ReAct | `dspy-fundamentals` |
| **Stage 1** — RLM over long traces + sandboxed probing | `dspy-rlm-module` |
| Reference-free metric + `dspy.Evaluate`, dev/val splits | `dspy-evaluation-harness` |
| **Optimise** the multi-stage program (reflective/evolutionary) | `dspy-gepa-optimizer` |
| End-to-end orchestration (spec→program→metric→baseline→GEPA→export) | `dspy-advanced-workflow` |

**LM choice:** start with a capable hosted model for development (e.g. a strong Claude/GPT-class model) since this is a program-design effort, not a small-model deployment. Local LFM2.5 via Ollama can be a secondary/dev path if cost matters (see `dspy-ollama` skill).

**Stage/LM mapping:** Stage 2 (rephrase) and the RLM's outer loop run on the global LM (`DSPY_LM`, a prose-strong model); the RLM's inner REPL recursion runs on a cheaper coding-tuned sub-LM (`DSPY_SUB_LM`). This realises the specialisation-of-labour split — the expensive prose model never sees the long trace.

---

## Pipeline / milestones

1. **Trace data acquisition** — load `nebius/SWE-rebench-openhands-trajectories`; build the resolved-only working set (~32k traces).
2. **Trace schema & loader** — a typed loader that yields (session, tool_calls, observations, patch, metadata) per trajectory.
3. **Baseline summariser** — a zero-shot `dspy.Predict`/`ChainOfThought` (trace → summary) as the floor to beat.
4. **Stage 1 — RLM module** — recursive, code-probing trace summariser → draft.
5. **Stage 2 — rephrase module** — rephrase the RLM draft into a clean final summary (sees only the draft, no trace).
6. **Reference-free eval harness** — faithfulness/completeness/quality metrics + `dspy.Evaluate`.
7. **GEPA optimisation** — optimise the full program against the metric.
8. **Comparison & write-up** — baseline vs RLM-only vs RLM+rephrase; feasibility/quality verdict.

---

## Proposed file structure

```
exploring_summarisation/
├── plans/
│   └── code-summarization.md      # this file
├── src/tracedigest/               # the DSPy tool
│   ├── schemas.py                 # trace loader + typed dataclasses
│   ├── rlm_stage.py               # Stage 1: RLM recursive summariser
│   ├── rephrase_stage.py          # Stage 2: rephrase
│   ├── program.py                 # composes the full dspy.Module
│   └── metrics.py                 # reference-free faithfulness/completeness/quality
├── scripts/
│   ├── load_traces.py             # fetch/load OpenHands traces
│   └── run_eval.py                # run the eval harness
├── data/
│   └── traces/                    # OpenHands trajectories (nebius dataset)
└── pyproject.toml                 # uv project (add: dspy deps)
```

---

## Open questions & risks

1. **Raw trajectory text source — RESOLVED.** Use [`nebius/SWE-rebench-openhands-trajectories`](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) (see Input data). It contains the full `trajectory` (session) + `model_patch` + `resolved`. The earlier `davongluck/...` dataset is metadata-only and won't be used as the trace source.
2. **Reference-free eval validity.** Faithfulness/completeness are only as good as the verifier. We should sanity-check the verifier on a few hand-inspected traces before trusting aggregate scores.
3. **RLM cost/latency.** Recursive reasoning + sandboxed code-probing over 100k+ token traces is expensive per call; budget/throughput needs a reality check before full eval runs.
4. **GEPA optimisability.** A two-stage RLM+rephrase program is a complex optimisation target; GEPA may need the metric to return rich, actionable feedback (the eval-harness skill addresses this).

---

## Assumptions (stated)

- We are **not** fine-tuning any model. All capability comes from the DSPy program + a hosted (or local) LM.
- The tool summarises the **agent's session trace**, not the bare diff.
- Evaluation is **reference-free** (no gold summary). This supersedes the earlier "NLG metrics" framing because NLG metrics require references.
- Development LM is a capable hosted model; small/local deployment is out of scope for this phase.
