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
