"""TraceDigest program - Stage 1 (RLM grounded draft) + Stage 2 (rephrase).

Pure composition. LM/provider wiring lives in `config` (`configure_lm`); call
capture in `call_log` (`CallLogger`).

Stage 1: the RLM (driven by the global LM = the cheap RLM driver set via
`configure_lm`) digests the trace once -> draft_summary.
Stage 2: a stronger LM rephrases the short draft -> summary, passed per-call so
the expensive model never pays long-context cost.
"""

from __future__ import annotations

import dspy

from .rephrase_stage import RephraseSignature
from .rlm_stage import SUMMARIZE_QUERY, build_rlm_stage
from ..schemas import Trace, render_trace_text


class TraceDigest(dspy.Module):
    """Two-stage agent-trace summariser: RLM grounded draft, then rephrase."""

    def __init__(self, rephrase_lm: "dspy.LM | None" = None, verbose: bool = False) -> None:
        super().__init__()
        self.summarize = build_rlm_stage(verbose=verbose)   # Stage 1 (RLM; driven by the global LM)
        self.rephrase = dspy.Predict(RephraseSignature)     # Stage 2 (short draft -> summary)
        self.rephrase_lm = rephrase_lm

    def forward(self, trace_text: str, query: str = SUMMARIZE_QUERY) -> dspy.Prediction:
        # Stage 1: RLM digests the trace once (uses the global LM = the cheap driver).
        draft_summary = self.summarize(context=trace_text, query=query).draft_summary
        # Stage 2: rephrase on the strong LM (explicit per-call override).
        rkw = {"lm": self.rephrase_lm} if self.rephrase_lm is not None else {}
        summary = self.rephrase(draft_summary=draft_summary, **rkw).summary
        return dspy.Prediction(draft_summary=draft_summary, summary=summary)

    def summarise_trace(self, trace: Trace, include_patch: bool = False) -> dspy.Prediction:
        text = render_trace_text(trace, include_patch=include_patch)
        return self(trace_text=text)
