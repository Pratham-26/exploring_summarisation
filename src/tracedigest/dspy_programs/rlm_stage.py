"""Stage 1: grounded trace summary via dspy.RLM.

The RLM runs the LM in a sandboxed Python REPL (Deno + Pyodide/WASM) with the
full trace as a `context` variable. The LM writes code to slice/grep/sub-query
the trace and produces ONE faithful, comprehensive summary of what the agent did.

Specialisation of labour: the RLM is code-driven and optimised for grounding
(it greps the real trace -> exhaustive coverage, no invention). Its prose can be
terse or uneven, so expression is left to the Stage-2 rephrase.

Efficiency contract: the (long) trace is read by the RLM EXACTLY ONCE, here.
The rephrase (Stage 2) operates only on the (short) draft summary - never the
raw trace again.

Requires Deno installed (the #1 RLM failure mode is a missing Deno binary).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import dspy

if TYPE_CHECKING:
    from dspy import LM, RLM

SUMMARIZE_QUERY = (
    "Use the REPL to explore the trace (it is the `context` variable). Produce "
    "a faithful, comprehensive summary of WHAT the agent did across the session: "
    "the problem it was solving, what it tried, what failed and why, and what "
    "finally worked. Ground every claim in the trace; do not invent. Capture the "
    "process, not just the result. Return a single summary."
)


class SummarizeSignature(dspy.Signature):
    """Summarise an agent session trace.

    The `context` is a coding agent's session (messages + tool calls +
    observations; system message removed). Lines like `[012 assistant]` index
    turns by role; `TOOL_CALL: name(args)` lines are the agent's tool
    invocations. Explore the trace via the REPL and return ONE faithful,
    comprehensive summary of what the agent did. Ground every claim in the
    trace; ignore boilerplate.
    """

    context: str = dspy.InputField(
        desc="full agent session trace (messages + tool calls + observations); system message removed"
    )
    query: str = dspy.InputField(
        desc="what the summary should cover and how to use the REPL"
    )
    draft_summary: str = dspy.OutputField(
        desc="one faithful, comprehensive summary of what the agent did, grounded in the trace"
    )


def build_rlm_stage(
    sub_lm: "LM | None" = None,
    max_iterations: int = 25,
    max_llm_calls: int = 50,
    verbose: bool = False,
) -> "RLM":
    """Construct the Stage-1 summarising RLM.

    The trace is processed by the RLM exactly once, here. Keep `max_llm_calls`
    bounded - the REPL issues several sub-LLM calls during its exploration.
    Set `verbose=True` to stream the REPL steps (useful when debugging the RLM).
    """
    return dspy.RLM(
        SummarizeSignature,
        max_iterations=max_iterations,
        max_llm_calls=max_llm_calls,
        max_output_chars=20_000,
        sub_lm=sub_lm,
        verbose=verbose,
    )
