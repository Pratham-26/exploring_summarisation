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
