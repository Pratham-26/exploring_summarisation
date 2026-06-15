# Local llama.cpp Endpoint — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stand up a local OpenAI-compatible `llama.cpp` endpoint for Gemma 4 E2B QAT, profiled in three phases (baseline → +MTP → upscale), usable as TraceDigest's `DSPY_RLM_LM`.

**Architecture:** Native `llama-server` binary (Windows + CUDA) wrapped by a phase-aware Python launcher (`serve_llamacpp.py`) and measured by a Python profiler (`profile_endpoint.py`) that polls `nvidia-smi` for VRAM and streams completions for TTFT. Pure logic in both scripts is unit-tested; the server and GPU path are exercised by integration/verification tasks.

**Tech Stack:** Python 3.13 + uv, pytest (new dev dep), `openai` client (new dep), `python-dotenv` (existing), native `llama.cpp` CUDA binary, `nvidia-smi`.

**Spec:** `plans/local-llamacpp-endpoint.md`. Read it before starting.

---

## File structure (locked here)

```
exploring_summarisation/
├── pyproject.toml                         # MODIFY: add openai, pytest(dev)
├── scripts/
│   ├── serve_llamacpp.py                  # CREATE — phase-aware launcher
│   └── profile_endpoint.py                # CREATE — profiler
├── tests/
│   ├── conftest.py                        # CREATE — puts scripts/ on sys.path
│   ├── test_serve_llamacpp.py             # CREATE
│   └── test_profile_endpoint.py           # CREATE
├── .env.example                           # CREATE — committed template
└── runs/profiling/                        # CREATE at runtime (gitignored)
```

Each script separates a **pure, unit-tested core** from a **side-effecting `main()`**, so the logic is testable without a GPU or server.

---

## Task 1: Add test infrastructure

**Files:**
- Modify: `pyproject.toml`
- Create: `tests/conftest.py`, `tests/test_smoke.py`

- [ ] **Step 1: Add deps via uv**

Run (from `exploring_summarisation/`):
```bash
uv add openai>=1.0
uv add --dev pytest>=8.0
```
Expected: `pyproject.toml` gains `openai` under `[project].dependencies` and `pytest` under `[dependency-groups].dev`.

- [ ] **Step 2: Create conftest so scripts/ is importable**

Create `tests/conftest.py`:
```python
import sys
import pathlib

_SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
```

- [ ] **Step 3: Write a sanity test**

Create `tests/test_smoke.py`:
```python
def test_pytest_runs():
    assert 1 + 1 == 2
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest -q`
Expected: `1 passed`.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml uv.lock tests/conftest.py tests/test_smoke.py
git commit -m "test: add pytest infra and openai dep for local endpoint work"
```

---

## Task 2: Launcher — pure config + argv builder (TDD)

**Files:**
- Create: `scripts/serve_llamacpp.py`
- Create: `tests/test_serve_llamacpp.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_serve_llamacpp.py`:
```python
import pytest
from serve_llamacpp import ServeConfig, build_argv


def _cfg(**kw):
    base = dict(
        bin_path="llama-server", repo_id="unsloth/gemma-4-E2B-it-qat-GGUF",
        quant="UD-Q4_K_XL", host="127.0.0.1", port=8080, ngl=999,
        flash_attn=True, ctx_total=32768, parallel=2, kv_type="q8_0",
        threads=4, jinja=True,
    )
    base.update(kw)
    return ServeConfig(**base)


def test_argv_baseline_has_no_mtp_flags():
    argv = build_argv("baseline", _cfg())
    assert "--spec-type" not in argv
    assert "--spec-draft-n-max" not in argv


def test_argv_hf_token_is_repo_colon_quant():
    argv = build_argv("baseline", _cfg())
    i = argv.index("-hf")
    assert argv[i + 1] == "unsloth/gemma-4-E2B-it-qat-GGUF:UD-Q4_K_XL"


def test_argv_mtp_adds_spec_flags():
    argv = build_argv("mtp", _cfg())
    i = argv.index("--spec-type")
    assert argv[i + 1] == "draft-mtp"
    j = argv.index("--spec-draft-n-max")
    assert argv[j + 1] == "4"


def test_argv_reflects_kv_and_parallel_overrides():
    argv = build_argv("baseline", _cfg(parallel=3, kv_type="q4_0"))
    assert argv[argv.index("--parallel") + 1] == "3"
    assert argv[argv.index("--cache-type-k") + 1] == "q4_0"
    assert argv[argv.index("--cache-type-v") + 1] == "q4_0"


def test_argv_jinja_off_omits_flag():
    argv = build_argv("baseline", _cfg(jinja=False))
    assert "--jinja" not in argv


def test_argv_rejects_unknown_phase():
    with pytest.raises(ValueError):
        build_argv("nope", _cfg())
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_serve_llamacpp.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'serve_llamacpp'`.

- [ ] **Step 3: Write minimal implementation**

Create `scripts/serve_llamacpp.py`:
```python
"""Phase-aware launcher for the local llama.cpp (llama-server) endpoint.

Builds the llama-server argv from .env + --phase, prints the exact command,
then shells out. See plans/local-llamacpp-endpoint.md.

Usage:
    uv run python scripts/serve_llamacpp.py --phase baseline
    uv run python scripts/serve_llamacpp.py --phase mtp
    uv run python scripts/serve_llamacpp.py --phase baseline --dry-run
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass
class ServeConfig:
    bin_path: str
    repo_id: str
    quant: str
    host: str
    port: int
    ngl: int
    flash_attn: bool
    ctx_total: int
    parallel: int
    kv_type: str
    threads: int
    jinja: bool

    @classmethod
    def from_env(cls) -> "ServeConfig":
        load_dotenv()
        return cls(
            bin_path=os.environ.get("LLAMA_SERVER_BIN", "llama-server"),
            repo_id=os.environ.get("LLAMA_REPO_ID", "unsloth/gemma-4-E2B-it-qat-GGUF"),
            quant=os.environ.get("LLAMA_QUANT", "UD-Q4_K_XL"),
            host=os.environ.get("LLAMA_HOST", "127.0.0.1"),
            port=int(os.environ.get("LLAMA_PORT", "8080")),
            ngl=int(os.environ.get("LLAMA_NGL", "999")),
            flash_attn=os.environ.get("LLAMA_FLASH_ATTN", "1") == "1",
            ctx_total=int(os.environ.get("LLAMA_CTX_TOTAL", "32768")),
            parallel=int(os.environ.get("LLAMA_PARALLEL", "2")),
            kv_type=os.environ.get("LLAMA_KV_TYPE", "q8_0"),
            threads=int(os.environ.get("LLAMA_THREADS", "4")),
            jinja=os.environ.get("LLAMA_JINJA", "1") == "1",
        )


def build_argv(phase: str, cfg: ServeConfig) -> list[str]:
    if phase not in ("baseline", "mtp"):
        raise ValueError(f"unknown phase: {phase!r} (expected 'baseline' or 'mtp')")
    argv: list[str] = [
        cfg.bin_path,
        "-hf", f"{cfg.repo_id}:{cfg.quant}",
        "-ngl", str(cfg.ngl),
        "-fa", "on" if cfg.flash_attn else "off",
        "-c", str(cfg.ctx_total),
        "--parallel", str(cfg.parallel),
        "--cache-type-k", cfg.kv_type,
        "--cache-type-v", cfg.kv_type,
        "--host", cfg.host,
        "--port", str(cfg.port),
        "-t", str(cfg.threads),
    ]
    if cfg.jinja:
        argv.append("--jinja")
    if phase == "mtp":
        argv += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"]
    return argv
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_serve_llamacpp.py -q`
Expected: `6 passed`.

- [ ] **Step 5: Commit**

```bash
git add scripts/serve_llamacpp.py tests/test_serve_llamacpp.py
git commit -m "feat(serve): add phase-aware llama.cpp argv builder (pure core)"
```

---

## Task 3: Launcher — main + shell-out

**Files:**
- Modify: `scripts/serve_llamacpp.py` (append `main()`)

- [ ] **Step 1: Append `main()` to the launcher**

Append to `scripts/serve_llamacpp.py`:
```python
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=["baseline", "mtp"], required=True)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the exact command and exit without running it")
    args = ap.parse_args()

    cfg = ServeConfig.from_env()
    argv = build_argv(args.phase, cfg)
    pretty = " ".join(shlex.quote(a) for a in argv)
    print(f"[serve_llamacpp] phase={args.phase}\n[serve_llamacpp] running:\n  {pretty}", flush=True)
    if args.dry_run:
        return 0
    try:
        proc = subprocess.run(argv)
        return proc.returncode
    except FileNotFoundError:
        print(f"[serve_llamacpp] binary not found: {cfg.bin_path!r} "
              f"(set LLAMA_SERVER_BIN in .env)", file=sys.stderr)
        return 127


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Verify dry-run prints the command without launching**

Run: `uv run python scripts/serve_llamacpp.py --phase baseline --dry-run`
Expected output (exact lines):
```
[serve_llamacpp] phase=baseline
[serve_llamacpp] running:
  llama-server -hf unsloth/gemma-4-E2B-it-qat-GGUF:UD-Q4_K_XL -ngl 999 -fa on -c 32768 --parallel 2 --cache-type-k q8_0 --cache-type-v q8_0 --host 127.0.0.1 --port 8080 -t 4 --jinja
```
And: `--phase mtp --dry-run` must additionally print `--spec-type draft-mtp --spec-draft-n-max 4` at the end.

- [ ] **Step 3: Verify the test suite still passes**

Run: `uv run pytest -q`
Expected: all pass (the new `main()` is untested logic — it is exercised by the integration tasks 8–10).

- [ ] **Step 4: Commit**

```bash
git add scripts/serve_llamacpp.py
git commit -m "feat(serve): add main() with dry-run and shell-out"
```

---

## Task 4: Profiler — nvidia-smi output parser (TDD)

**Files:**
- Create: `scripts/profile_endpoint.py`
- Create: `tests/test_profile_endpoint.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_profile_endpoint.py`:
```python
import pytest
from profile_endpoint import parse_nvidia_smi_mib


def test_parse_single_value():
    assert parse_nvidia_smi_mib("4521\n") == 4521


def test_parse_strips_whitespace_and_units_line():
    # noheader,nounits variant: just the number, possibly with spaces
    assert parse_nvidia_smi_mib("  4521  \n") == 4521


def test_parse_takes_first_gpu_line():
    assert parse_nvidia_smi_mib("1000\n2000\n") == 1000


def test_parse_rejects_garbage():
    with pytest.raises(ValueError):
        parse_nvidia_smi_mib("not-a-number\n")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_profile_endpoint.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'profile_endpoint'`.

- [ ] **Step 3: Write minimal implementation (header + parser only)**

Create `scripts/profile_endpoint.py`:
```python
"""Profiler for the local llama.cpp endpoint.

Streams completions at a target concurrency while polling nvidia-smi for VRAM,
then writes a JSON + Markdown report to runs/profiling/<phase>-<timestamp>/.
See plans/local-llamacpp-endpoint.md.

Usage:
    uv run python scripts/profile_endpoint.py --phase baseline --concurrency 2
    uv run python scripts/profile_endpoint.py --phase baseline --replay runs/calls/sub.jsonl
"""

from __future__ import annotations


def parse_nvidia_smi_mib(csv_text: str) -> int:
    """Parse the MiB value from `nvidia-smi --query-gpu=memory.used
    --format=csv,noheader,nounits`. Returns the first GPU's memory.used in MiB.
    """
    line = csv_text.strip().splitlines()[0]
    return int(line.strip())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_profile_endpoint.py -q`
Expected: `4 passed`.

- [ ] **Step 5: Commit**

```bash
git add scripts/profile_endpoint.py tests/test_profile_endpoint.py
git commit -m "feat(profile): add nvidia-smi output parser"
```

---

## Task 5: Profiler — prompts, aggregation, report rendering (TDD)

**Files:**
- Modify: `scripts/profile_endpoint.py`
- Modify: `tests/test_profile_endpoint.py`

- [ ] **Step 1: Write the failing tests (append to test file)**

Append to `tests/test_profile_endpoint.py`:
```python
from profile_endpoint import (
    build_canned_prompts,
    aggregate_results,
    render_markdown_report,
    RequestResult,
)


def test_canned_prompts_have_no_think_token():
    for messages in build_canned_prompts():
        blob = str(messages)
        assert "<|think|>" not in blob
        assert len(messages) >= 2  # system + user at least


def test_aggregate_computes_throughput_and_percentiles():
    rs = [
        RequestResult(prompt_index=0, latency_s=2.0, ttft_s=0.1, completion_tokens=100, error=None),
        RequestResult(prompt_index=1, latency_s=4.0, ttft_s=0.2, completion_tokens=200, error=None),
    ]
    agg = aggregate_results(rs, vram_peak_mib=4000, phase="baseline", concurrency=2)
    assert agg["n_ok"] == 2 and agg["n_failed"] == 0
    assert agg["vram_peak_mib"] == 4000
    # throughput = total tokens / max wall = 300 / 4.0
    assert agg["throughput_tok_s"] == pytest.approx(75.0)
    assert agg["latency_p50_s"] is not None
    assert agg["latency_p95_s"] is not None


def test_aggregate_handles_all_failures():
    rs = [RequestResult(prompt_index=0, latency_s=0.0, ttft_s=None, completion_tokens=0, error="500")]
    agg = aggregate_results(rs, vram_peak_mib=4000, phase="baseline", concurrency=2)
    assert agg["n_ok"] == 0 and agg["n_failed"] == 1
    assert agg["throughput_tok_s"] == 0.0


def test_render_report_contains_phase_and_metrics():
    rs = [RequestResult(prompt_index=0, latency_s=2.0, ttft_s=0.1, completion_tokens=100, error=None)]
    agg = aggregate_results(rs, vram_peak_mib=4000, phase="mtp", concurrency=1)
    md = render_markdown_report(agg)
    assert "## Profiling report" in md
    assert "phase: mtp" in md
    assert "vram_peak_mib" in md
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_profile_endpoint.py -q`
Expected: FAIL — `ImportError: cannot import name 'build_canned_prompts'...`.

- [ ] **Step 3: Write minimal implementation (append to profiler)**

Append to `scripts/profile_endpoint.py`:
```python
from dataclasses import dataclass
from typing import Optional


@dataclass
class RequestResult:
    prompt_index: int
    latency_s: float
    ttft_s: Optional[float]
    completion_tokens: int
    error: Optional[str]


_SYSTEM = (
    "You are a trace-analysis assistant. You write short, correct Python to "
    "extract structured facts from a coding-agent session trace. Return only "
    "Python code, no prose."
)

_TRACE_SNIPPET = """\
[tool_call] bash: pytest tests/test_base58.py -x  (turn 3)
[observation] FAILED tests/test_base58.py::test_roundtrip - AssertionError
[assistant] The roundtrip test fails. Let me inspect the encode path.
[tool_call] edit: src/base58.py lines 24-31  (turn 4)
[observation] replaced base58_encode body; added alphabet constant
[tool_call] bash: pytest tests/test_base58.py -x  (turn 5)
[observation] PASSED
[assistant] Encode path fixed. Moving to the decode-side edge case.
"""


def build_canned_prompts() -> list[list[dict]]:
    """Phase 1 canned RLM-style prompts. NOTE: no `<|think|>` token anywhere —
    honours the endpoint's thinking-OFF contract (E2B fully disables thinking
    when the token is absent)."""
    tasks = [
        "Write a function `ordered_tool_calls(trace: str) -> list[str]` that returns the ordered list of [tool_call] descriptions.",
        "Write a function `retry_events(trace: str) -> list[int]` returning turn numbers where a FAILED observation was later followed by a PASSED one for the same command.",
        "Write a function `file_touch_map(trace: str) -> dict[str, list[int]]` mapping each edited file path to the turns that touched it.",
    ]
    return [
        [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": f"{task}\n\n<trace>\n{_TRACE_SNIPPET}</trace>"},
        ]
        for task in tasks
    ]


def _percentile(sorted_vals: list[float], p: float) -> Optional[float]:
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * p))
    return sorted_vals[idx]


def aggregate_results(
    results: list[RequestResult],
    vram_peak_mib: int,
    phase: str,
    concurrency: int,
) -> dict:
    ok = [r for r in results if r.error is None]
    failed = [r for r in results if r.error is not None]
    lats = sorted(r.latency_s for r in ok)
    ttfts = sorted(r.ttft_s for r in ok if r.ttft_s is not None)
    total_tokens = sum(r.completion_tokens for r in ok)
    wall = max((r.latency_s for r in ok), default=0.0)
    return {
        "phase": phase,
        "concurrency": concurrency,
        "n_total": len(results),
        "n_ok": len(ok),
        "n_failed": len(failed),
        "vram_peak_mib": vram_peak_mib,
        "throughput_tok_s": (total_tokens / wall) if wall else 0.0,
        "latency_p50_s": _percentile(lats, 0.50),
        "latency_p95_s": _percentile(lats, 0.95),
        "ttft_p50_s": _percentile(ttfts, 0.50),
        "ttft_p95_s": _percentile(ttfts, 0.95),
    }


def render_markdown_report(agg: dict) -> str:
    def fmt(v):
        return "n/a" if v is None else f"{v:.3f}"
    lines = [
        "## Profiling report",
        "",
        f"- phase: `{agg['phase']}`",
        f"- concurrency: {agg['concurrency']}",
        f"- requests: total={agg['n_total']} ok={agg['n_ok']} failed={agg['n_failed']}",
        f"- vram_peak_mib: {agg['vram_peak_mib']}",
        f"- throughput_tok_s: {agg['throughput_tok_s']:.2f}",
        f"- latency_p50_s: {fmt(agg['latency_p50_s'])}",
        f"- latency_p95_s: {fmt(agg['latency_p95_s'])}",
        f"- ttft_p50_s: {fmt(agg['ttft_p50_s'])}",
        f"- ttft_p95_s: {fmt(agg['ttft_p95_s'])}",
    ]
    return "\n".join(lines) + "\n"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_profile_endpoint.py -q`
Expected: all pass (8 total now).

- [ ] **Step 5: Commit**

```bash
git add scripts/profile_endpoint.py tests/test_profile_endpoint.py
git commit -m "feat(profile): add canned prompts, aggregation, and report rendering"
```

---

## Task 6: Profiler — main (HTTP + VRAM polling + output)

**Files:**
- Modify: `scripts/profile_endpoint.py`

- [ ] **Step 1: Append the polling helper and `main()`**

Append to `scripts/profile_endpoint.py`:
```python
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from openai import OpenAI


def _vram_mib_now() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, text=True,
        )
        return parse_nvidia_smi_mib(out)
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError):
        return None


class VramSampler:
    """Polls nvidia-smi on a background thread; tracks the peak."""

    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self._peak = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return self._peak

    def _run(self) -> None:
        while not self._stop.is_set():
            mib = _vram_mib_now()
            if mib is not None and mib > self._peak:
                self._peak = mib
            self._stop.wait(self.interval_s)


def _stream_one(client: OpenAI, model: str, messages: list[dict],
                max_tokens: int, prompt_index: int) -> RequestResult:
    t0 = time.perf_counter()
    ttft: Optional[float] = None
    completion_tokens = 0
    try:
        stream = client.chat.completions.create(
            model=model, messages=messages, stream=True,
            max_tokens=max_tokens, temperature=0.3,
            stream_options={"include_usage": True},
        )
        for chunk in stream:
            if ttft is None and chunk.choices:
                ttft = time.perf_counter() - t0
            if chunk.usage is not None:
                completion_tokens = chunk.usage.completion_tokens
        return RequestResult(prompt_index, time.perf_counter() - t0, ttft,
                             completion_tokens, None)
    except Exception as e:  # noqa: BLE001 - record any failure, keep going
        return RequestResult(prompt_index, time.perf_counter() - t0, None, 0, str(e))


def _run_workload(client: OpenAI, model: str, prompts: list[list[dict]],
                  concurrency: int, max_tokens: int) -> list[RequestResult]:
    results: list[RequestResult] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(_stream_one, client, model, msg, max_tokens, i): i
            for i, msg in enumerate(prompts)
        }
        for fut in as_completed(futures):
            results.append(fut.result())
    results.sort(key=lambda r: r.prompt_index)
    return results


def _write_outputs(out_dir: Path, agg_ser1: dict, agg_serN: dict, raw: list[RequestResult]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "serial_1": agg_ser1,
        "serial_concurrency": agg_serN,
        "raw": [r.__dict__ for r in raw],
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md = "# Endpoint profiling\n\n"
    md += "### Serial (concurrency=1)\n" + render_markdown_report(agg_ser1) + "\n"
    md += f"### Under load (concurrency={agg_serN['concurrency']})\n" + render_markdown_report(agg_serN)
    (out_dir / "report.md").write_text(md, encoding="utf-8")


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", required=True, help="label stored in the report (e.g. baseline, mtp)")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default=os.environ.get("PROFILE_MODEL", "gemma-4-e2b-local"))
    ap.add_argument("--concurrency", type=int, default=int(os.environ.get("LLAMA_PARALLEL", "2")))
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--replay", default=None,
                    help="path to a runs/calls/*.jsonl to replay (Phase 2+); overrides canned prompts")
    ap.add_argument("--out-root", default=str(Path("runs/profiling")))
    args = ap.parse_args()

    if args.replay:
        prompts = _load_replay(Path(args.replay))
        if not prompts:
            print(f"[profile] no usable prompts in {args.replay}", file=sys.stderr)
            return 2
    else:
        prompts = build_canned_prompts()

    client = OpenAI(base_url=args.base_url, api_key=os.environ.get("OPENAI_API_KEY", "none"))

    sampler = VramSampler()
    sampler.start()
    try:
        print(f"[profile] phase={args.phase} warming 1 request...", flush=True)
        warmup = _run_workload(client, args.model, prompts[:1], concurrency=1, max_tokens=args.max_tokens)
        if warmup and warmup[0].error:
            print(f"[profile] warmup failed: {warmup[0].error}", file=sys.stderr)
            return 1

        print(f"[profile] serial pass (concurrency=1)...", flush=True)
        ser1 = _run_workload(client, args.model, prompts, concurrency=1, max_tokens=args.max_tokens)

        print(f"[profile] load pass (concurrency={args.concurrency})...", flush=True)
        serN = _run_workload(client, args.model, prompts * max(1, args.concurrency),
                             concurrency=args.concurrency, max_tokens=args.max_tokens)
    finally:
        vram_peak = sampler.stop()

    agg1 = aggregate_results(ser1, vram_peak_mib=vram_peak, phase=args.phase, concurrency=1)
    aggN = aggregate_results(serN, vram_peak_mib=vram_peak, phase=args.phase, concurrency=args.concurrency)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out_root) / f"{args.phase}-{stamp}"
    _write_outputs(out_dir, agg1, aggN, serN)

    print(f"\n[profile] wrote {out_dir}/")
    print(render_markdown_report(aggN))
    return 0


def _load_replay(path: Path) -> list[list[dict]]:
    """Load a JSONL of captured LM calls (one {messages: [...]} per line)."""
    out: list[list[dict]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        msgs = obj.get("messages") or obj.get("prompt")
        if isinstance(msgs, list):
            out.append(msgs)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Verify imports and help render**

Run: `uv run python scripts/profile_endpoint.py --help`
Expected: argparse usage text prints with no import error.

- [ ] **Step 3: Verify the full unit suite still passes**

Run: `uv run pytest -q`
Expected: all pass (the new code is exercised by Tasks 9–10).

- [ ] **Step 4: Commit**

```bash
git add scripts/profile_endpoint.py
git commit -m "feat(profile): wire HTTP streaming, VRAM sampling, and report output"
```

---

## Task 7: Install llama.cpp (Windows + CUDA)

> This is an environment task, not TDD. Verification is via `--version` and the smoke test (Task 8).

**Files:**
- Create: `.env.example` (template; the real `.env` stays gitignored)

- [ ] **Step 1: Attempt winget install**

Run:
```bash
winget install llama.cpp
```
Expected: install completes and `llama-server` is on PATH (or a known location).

- [ ] **Step 2: Verify the binary and CUDA support**

Run:
```bash
llama-server --version
```
Expected: a version string. Then check CUDA is active:
```bash
llama-server -h | Select-String -Pattern "cuda|CUDA"
```
Expected: evidence of a CUDA build. **If the winget build is CPU-only or missing flags**, fall back to Step 3.

Also resolve and persist the absolute path so later tasks don't depend on PATH:
```bash
if (-not $env:LLAMA_SERVER_BIN) {
  $env:LLAMA_SERVER_BIN = (Get-Command llama-server).Source
}
echo "LLAMA_SERVER_BIN=$env:LLAMA_SERVER_BIN"
```
Then write that value into `.env` (the real `.env`, gitignored) under `LLAMA_SERVER_BIN=...`.

- [ ] **Step 3: Fallback — prebuilt CUDA binary**

If Step 2 shows no CUDA (or `--spec-type` is absent from `-h`):
1. Download a Windows CUDA build archive from the `llama.cpp` releases page (pick a `*win-cuda*` archive matching your CUDA toolkit).
2. Extract it to a local path (e.g. `C:\Tools\llama.cpp\`).
3. Set (in `.env`): `LLAMA_SERVER_BIN=C:\Tools\llama.cpp\llama-server.exe`.
4. Re-run `llama-server --version` using that full path; confirm CUDA.

> The exact release asset name is not asserted here — select a `win-cuda` build at install time and record the path in `.env`.

- [ ] **Step 4: Create the `.env.example` template**

Create `.env.example` (committed; the real `.env` is gitignored):
```
# llama.cpp launcher (see scripts/serve_llamacpp.py)
LLAMA_SERVER_BIN=llama-server
LLAMA_REPO_ID=unsloth/gemma-4-E2B-it-qat-GGUF
LLAMA_QUANT=UD-Q4_K_XL
LLAMA_HOST=127.0.0.1
LLAMA_PORT=8080
LLAMA_NGL=999
LLAMA_FLASH_ATTN=1
LLAMA_CTX_TOTAL=32768
LLAMA_PARALLEL=2
LLAMA_KV_TYPE=q8_0
LLAMA_THREADS=4
LLAMA_JINJA=1

# OpenAI-compatible client (profiler + DSPy)
OPENAI_BASE_URL=http://127.0.0.1:8080/v1
OPENAI_API_KEY=none
PROFILE_MODEL=gemma-4-e2b-local

# TraceDigest wiring (consumed by tracedigest.config)
DSPY_RLM_LM=openai/gemma-4-e2b-local
```

- [ ] **Step 5: Commit**

```bash
git add .env.example
git commit -m "chore: add .env.example for the local llama.cpp endpoint"
```

---

## Task 8: Smoke-test the server (Phase 1 baseline)

**Files:** none (verification)

> First `-hf` run downloads ~2.6 GB. Allow time. If it 401s, the underlying Gemma license may need accepting — run `uv run huggingface-cli login` (token in `.env`), accept the license on `google/gemma-4-E2B`, retry.

- [ ] **Step 1: Start the server in the background (PowerShell)**

Run:
```bash
$bin = $env:LLAMA_SERVER_BIN
if (-not $bin) { $bin = (Get-Command llama-server).Source }
$env:LLAMA_PARALLEL="2"
Start-Process -FilePath $bin `
  -ArgumentList '-hf','unsloth/gemma-4-E2B-it-qat-GGUF:UD-Q4_K_XL','-ngl','999','-fa','on','-c','32768','--parallel','2','--cache-type-k','q8_0','--cache-type-v','q8_0','--host','127.0.0.1','--port','8080','--jinja','-t','4' `
  -RedirectStandardOutput "runs/server-baseline.out.log" -RedirectStandardError "runs/server-baseline.err.log"
```
Expected: a process starts (note the printed PID). The first run downloads the model before listening.

- [ ] **Step 2: Wait for the server to listen**

Run (polls the `/health` endpoint until up or timeout):
```bash
for ($i=0; $i -lt 120; $i++) { try { (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8080/health).StatusCode; break } catch { Start-Sleep -Seconds 2 } }
```
Expected: eventually prints `200`.

- [ ] **Step 3: Send a single chat completion and verify NO thinking output**

Run:
```bash
$body = @{ model='gemma-4-e2b-local'; messages=@(@{role='system';content='You are a helpful coding assistant.'},@{role='user';content='Write a one-line Python function that returns the length of a list.'}); max_tokens=120; temperature=0.3 } | ConvertTo-Json -Depth 5
$resp = Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8080/v1/chat/completions -Method POST -Body $body -ContentType 'application/json'
$resp.Content
```
Expected: a JSON response with `choices[0].message.content` containing a Python snippet, and **no `<|channel>thought` block** (E2B + no `<|think|>` = thinking fully off).

- [ ] **Step 4: Sanity-check VRAM fits**

Run:
```bash
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```
Expected: `memory.used` is comfortably below `memory.total` (no OOM warnings in `runs/server-baseline.err.log`).

- [ ] **Step 5: Stop the server**

Run:
```bash
Stop-Process -Name llama-server -ErrorAction SilentlyContinue
```
Expected: process ends cleanly.

> If Step 3 shows a thought block or Step 4 shows OOM, **stop and revise** (the spec's "Flags to verify" subsection is where `-c`/`--parallel` semantics get corrected). Do not proceed to profiling.

---

## Task 9: Phase 1 baseline profile

**Files:** outputs to `runs/profiling/baseline-<timestamp>/` (gitignored)

- [ ] **Step 1: Start the server via the launcher (background)**

Run:
```bash
$bin = $env:LLAMA_SERVER_BIN
if (-not $bin) { $bin = (Get-Command llama-server).Source }
$env:LLAMA_SERVER_BIN = $bin
$env:LLAMA_PARALLEL = "2"
Start-Process -FilePath "pwsh" `
  -ArgumentList '-Command','uv run python scripts/serve_llamacpp.py --phase baseline' `
  -RedirectStandardOutput "runs/server-baseline.out.log" -RedirectStandardError "runs/server-baseline.err.log"
```
This exercises the launcher's `main()` (its argv was already verified by Task 3's `--dry-run`). Then poll `/health` until `200` as in Task 8 Step 2.

- [ ] **Step 2: Run the profiler**

Run:
```bash
uv run python scripts/profile_endpoint.py --phase baseline --concurrency 2
```
Expected: profiler prints a Markdown report and writes `runs/profiling/baseline-<timestamp>/{results.json,report.md}`.

- [ ] **Step 3: Capture the baseline numbers into the spec**

Open the printed report. Record in `plans/local-llamacpp-endpoint.md` (append a "Phase 1 results" subsection): throughput_tok_s, ttft_p50/p95, latency_p50/p95, vram_peak_mib, n_failed.

- [ ] **Step 4: Decide go/no-go for Phase 2**

- **Go** if `n_failed == 0` and `vram_peak_mib` leaves ≥ ~1.5 GB headroom under the Phase 2 budget (model + drafter ≈ +1.3 GB).
- **No-go** if OOMs occurred or headroom is insufficient — fall back per the spec's risk #1 (KV `q4_0`, smaller quant, or fewer slots) and re-run before attempting Phase 2.

- [ ] **Step 5: Stop the server and commit the spec update**

```bash
Stop-Process -Name llama-server -ErrorAction SilentlyContinue
git add plans/local-llamacpp-endpoint.md
git commit -m "docs(plan): record Phase 1 baseline profiling results"
```

---

## Task 10: Phase 2 (+MTP) profile and decision

**Files:** outputs to `runs/profiling/mtp-<timestamp>/`; updates to spec

- [ ] **Step 1: Start the server with `--phase mtp`**

Run:
```bash
$bin = $env:LLAMA_SERVER_BIN
if (-not $bin) { $bin = (Get-Command llama-server).Source }
Start-Process -FilePath $bin `
  -ArgumentList '-hf','unsloth/gemma-4-E2B-it-qat-GGUF:UD-Q4_K_XL','-ngl','999','-fa','on','-c','32768','--parallel','2','--cache-type-k','q8_0','--cache-type-v','q8_0','--host','127.0.0.1','--port','8080','--jinja','-t','4','--spec-type','draft-mtp','--spec-draft-n-max','4' `
  -RedirectStandardOutput "runs/server-mtp.out.log" -RedirectStandardError "runs/server-mtp.err.log"
```
Then poll `/health` until `200`.

- [ ] **Step 2: Verify the drafter actually loaded**

Run:
```bash
Select-String -Path runs/server-mtp.out.log,runs/server-mtp.err.log -Pattern "draft","spec","mtp" -SimpleMatch
```
Expected: at least one log line referencing the draft/MTP model loading. **If absent**, the drafter was not auto-discovered — record this in the spec's "Flags to verify" and proceed (MTP is effectively off; the decision in Step 4 will then default to "revert").

- [ ] **Step 3: Run the profiler**

Run:
```bash
uv run python scripts/profile_endpoint.py --phase mtp --concurrency 2
```
Expected: report written under `runs/profiling/mtp-<timestamp>/`.

- [ ] **Step 4: Apply the decision rule**

Compare `throughput_tok_s` and `vram_peak_mib` between Phase 1 and Phase 2:
- **Keep MTP** if `mtp_throughput >= 1.3 * baseline_throughput` **AND** `mtp_vram_peak - baseline_vram_peak <= 512` MiB.
- **Revert to baseline** otherwise.

Record the verdict (with numbers) in `plans/local-llamacpp-endpoint.md` under a new "Phase 2 verdict" subsection. Set `LLAMA_PHASE=baseline` or `LLAMA_PHASE=mtp` in `.env` accordingly (the launcher reads `--phase` from CLI, but recording the chosen default here documents the decision).

- [ ] **Step 5: Stop the server and commit**

```bash
Stop-Process -Name llama-server -ErrorAction SilentlyContinue
git add plans/local-llamacpp-endpoint.md
git commit -m "docs(plan): record Phase 2 MTP profiling and verdict"
```

---

## Task 11: Phase 3 — upscale slot sweep

**Files:** outputs to `runs/profiling/upscale-<slots>-<timestamp>/`; spec updates

- [ ] **Step 1: For each candidate slot count in {2, 3, 4}, profile**

`$chosenPhase` is the phase verdict from Task 10 (`"baseline"` or `"mtp"`). For each `S` in `2,3,4`:
```bash
$bin = $env:LLAMA_SERVER_BIN
if (-not $bin) { $bin = (Get-Command llama-server).Source }
$env:LLAMA_PARALLEL = "$S"
$extraArgs = if ($chosenPhase -eq 'mtp') { @('--spec-type','draft-mtp','--spec-draft-n-max','4') } else { @() }
Stop-Process -Name llama-server -ErrorAction SilentlyContinue
Start-Process -FilePath $bin `
  -ArgumentList (@('-hf','unsloth/gemma-4-E2B-it-qat-GGUF:UD-Q4_K_XL','-ngl','999','-fa','on','-c','32768','--parallel',"$S",'--cache-type-k','q8_0','--cache-type-v','q8_0','--host','127.0.0.1','--port','8080','--jinja','-t','4') + $extraArgs) `
  -RedirectStandardOutput "runs/server-upscale-$S.out.log" -RedirectStandardError "runs/server-upscale-$S.err.log"
# poll /health until 200 (Task 8 Step 2 idiom), then:
uv run python scripts/profile_endpoint.py --phase "upscale-$S" --concurrency $S
Stop-Process -Name llama-server -ErrorAction SilentlyContinue
```
Expected: three reports under `runs/profiling/upscale-<S>-*`.

- [ ] **Step 2: Soak test the chosen slot count**

Pick the highest `S` such that `ttft_p95(upscale-S) < 2 * ttft_p95(baseline-2)` and `n_failed == 0`. Keep that server up and run a longer profiler pass with more prompts:
```bash
uv run python scripts/profile_endpoint.py --phase upscale-soak-$S --concurrency $S
```
Expected: a stable report with `n_failed == 0` over the larger workload.

- [ ] **Step 3: Lock the final config**

Record the winning `S` and per-slot context in `.env` (`LLAMA_PARALLEL`, `LLAMA_CTX_TOTAL`) and in the spec under a "Phase 3 result" subsection.

- [ ] **Step 4: Commit**

```bash
git add plans/local-llamacpp-endpoint.md
git commit -m "docs(plan): record Phase 3 upscale result and locked config"
```

---

## Task 12: DSPy end-to-end against the endpoint

**Files:** none (verification); uses existing `scripts/summarize_one.py`

- [ ] **Step 1: Start the server with the locked config**

Using the phase and slot count chosen in Tasks 10–11, start the server (background) and poll `/health` until `200`.

- [ ] **Step 2: Point DSPy at the endpoint and run on one trace**

Ensure `.env` has `DSPY_RLM_LM=openai/gemma-4-e2b-local`, `OPENAI_BASE_URL=http://127.0.0.1:8080/v1`, `OPENAI_API_KEY=none`. Then:
```bash
uv run python scripts/summarize_one.py --parquet data/traces/test_sample.parquet --index 0 --calls runs/calls/local-e2b-first.jsonl
```
Expected: the RLM inner loop runs against the local model and prints a draft + rephrased summary; the call log is written. Failures (`logger.failures`) should be 0 or close to 0.

- [ ] **Step 3: (Optional) Phase 2 replay using the real captured calls**

Once `runs/calls/local-e2b-first.jsonl` exists, re-profile against the real workload:
```bash
uv run python scripts/profile_endpoint.py --phase replay-real --replay runs/calls/local-e2b-first.jsonl --concurrency 2
```
Expected: a report reflecting the actual RLM sub-LM call distribution (more trustworthy than the canned prompts).

- [ ] **Step 4: Stop the server**

```bash
Stop-Process -Name llama-server -ErrorAction SilentlyContinue
```

- [ ] **Step 5: Commit the call log location note (logs themselves are gitignored under runs/)**

```bash
git add plans/local-llamacpp-endpoint.md
git commit -m "docs(plan): record DSPy end-to-end validation against local endpoint"
```

---

## Done

All twelve tasks complete when:
- Launcher and profiler committed with passing unit tests.
- `llama-server` runs locally on CUDA via the launcher.
- Phase 1, 2, 3 reports exist under `runs/profiling/`.
- The spec records baseline numbers, the MTP verdict, and the locked slot count.
- `summarize_one.py` runs end-to-end against the local endpoint.
