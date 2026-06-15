"""Profiler for the local llama.cpp endpoint.

Streams completions at a target concurrency while polling nvidia-smi for VRAM,
then writes a JSON + Markdown report to runs/profiling/<phase>-<timestamp>/.
See plans/local-llamacpp-endpoint.md.

Usage:
    uv run python scripts/profile_endpoint.py --phase baseline --concurrency 2
    uv run python scripts/profile_endpoint.py --phase baseline --replay runs/calls/sub.jsonl
"""

from __future__ import annotations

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
    """Phase 1 canned RLM-style prompts. NOTE: no `<|think|>` token anywhere -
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


def parse_nvidia_smi_mib(csv_text: str) -> int:
    """Parse the MiB value from `nvidia-smi --query-gpu=memory.used
    --format=csv,noheader,nounits`. Returns the first GPU's memory.used in MiB.
    """
    line = csv_text.strip().splitlines()[0]
    return int(line.strip())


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


if __name__ == "__main__":
    raise SystemExit(main())
