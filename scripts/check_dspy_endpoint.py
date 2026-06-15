"""Quick integration check: can DSPy drive the local llama.cpp endpoint?

Builds a dspy.LM directly against the local OpenAI-compatible endpoint and runs a
small code-generation prediction, serially then concurrently (3 calls, to exercise
multi-slot). Verifies responses are non-empty and free of thinking markers.

This proves the endpoint serves DSPy for the sub-LM workload WITHOUT touching
tracedigest.config (whose single DSPY_API_BASE can't yet route RLM-local and
rephrase-hosted separately - see plans/local-llamacpp-endpoint.md, Task 12 notes).

Usage:
    uv run python scripts/check_dspy_endpoint.py
"""

from __future__ import annotations

import concurrent.futures
import os

import dspy
from dotenv import load_dotenv


class WriteFunction(dspy.Signature):
    """Write a short Python function matching the instruction."""
    instruction: str = dspy.InputField()
    code: str = dspy.OutputField(desc="Python code only, no prose")


_INSTRUCTIONS = [
    "Return the length of a list.",
    "Return the first element of a list, or None if empty.",
    "Count how many times 'pytest' appears in a string.",
]


def _predict(instruction: str) -> str:
    return dspy.Predict(WriteFunction)(instruction=instruction).code


def main() -> int:
    load_dotenv()
    base = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1")
    model = os.environ.get("DSPY_RLM_LM", "openai/gemma-4-e2b-local")
    lm = dspy.LM(
        model,
        api_base=base,
        api_key=os.environ.get("OPENAI_API_KEY", "none"),
        cache=False,
    )
    dspy.configure(lm=lm, track_usage=True)
    print(f"[check] model={model}  base={base}")

    # Serial: one call, check non-empty + no thinking markers.
    code0 = _predict(_INSTRUCTIONS[0])
    blob = str(code0)
    has_think = ("<|think|>" in blob) or ("<|channel|>thought" in blob)
    print(f"[check] serial code (first 80 chars): {str(code0)[:80]!r}")
    print(f"[check] thinking markers present: {has_think}")

    # Concurrent (3 calls) to exercise multi-slot serving.
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        codes = list(pool.map(_predict, _INSTRUCTIONS))
    print(f"[check] concurrent calls returned: {len(codes)}/{len(_INSTRUCTIONS)}")

    ok = bool(code0) and not has_think and len(codes) == len(_INSTRUCTIONS)
    print(f"[check] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
