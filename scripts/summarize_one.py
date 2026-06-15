"""Run TraceDigest on a single trace; print summary + capture all LM calls.

Usage:
    uv run python scripts/summarize_one.py --parquet data/traces/test_sample.parquet --index 0 \
        --calls runs/calls/keis__base58-46.jsonl

Requires:
  - Deno installed (for dspy.RLM) - already verified available.
  - .env with provider keys + DSPY_* model config (see tracedigest.config).
"""

import argparse
import os
import sys
import time

from dotenv import load_dotenv

from tracedigest.call_log import CallLogger
from tracedigest.config import PRICE_TABLE, configure_lm
from tracedigest.dspy_programs import TraceDigest
from tracedigest.schemas import TraceStore, render_trace_text


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=int, default=0, help="trace index in the parquet")
    ap.add_argument("--parquet", type=str, default=None, help="path to a traces parquet (default: full resolved set)")
    ap.add_argument("--include-patch", action="store_true", help="append model_patch to context")
    ap.add_argument("--verbose", action="store_true", help="stream RLM REPL steps (debug)")
    ap.add_argument("--calls", type=str, default=None, help="write a JSONL log of every LM call (for fine-tuning curation)")
    args = ap.parse_args()

    rephrase_lm = configure_lm()
    logger = CallLogger(price_table=PRICE_TABLE)
    logger.install()

    store = TraceStore(args.parquet) if args.parquet else TraceStore()
    if args.index < 0 or args.index >= len(store):
        print(f"index {args.index} out of range (have {len(store)} traces)", file=sys.stderr)
        return 1

    trace = store.get(args.index)
    print(f"instance: {trace.instance_id}  | repo: {trace.repo}")
    print(f"messages (system dropped): {len(trace.messages)}\n")

    t0 = time.time()
    program = TraceDigest(rephrase_lm=rephrase_lm, verbose=args.verbose)
    text = render_trace_text(trace, include_patch=args.include_patch)
    pred = program(trace_text=text)
    elapsed = time.time() - t0

    print("=== DRAFT SUMMARY (Stage 1, RLM) ===")
    print(pred.draft_summary)
    print("\n=== REPHRASED SUMMARY (Stage 2) ===")
    print(pred.summary)

    rlm_model = os.environ.get("DSPY_RLM_LM") or os.environ.get("DSPY_LM", "?")
    rph_model = os.environ.get("DSPY_REPHRASE_LM", "none")
    print("\n--- cost/timing (cache off) ---")
    print(f"roles: RLM driver [{rlm_model}] | rephrase [{rph_model}]")
    print(f"elapsed: {elapsed:.1f}s | failed: {logger.failures} | calls: {len(logger.calls)} | est cost: ${logger.cost_usd():.4f}")
    for model, r in sorted(logger.per_model().items()):
        print(f"  {model}: calls={r['calls']} prompt={r['prompt']} completion={r['completion']} total={r['total']}")

    if args.calls:
        logger.write_jsonl(args.calls)
        print(f"(call log: {len(logger.calls)} calls -> {args.calls})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
