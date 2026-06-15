"""Stage 2: rephrase the RLM's grounded draft into a clean process summary.

The RLM (Stage 1) is code-driven and optimised for faithfulness; its prose can
be terse or uneven. This stage is a single LM call that re-expresses the draft
as a clear, well-structured summary - WITHOUT adding any information not present
in the draft (the draft is the sole source of truth).

Efficiency contract: the rephrase sees ONLY the short draft summary, never the
long trace. Use a prose-strong model here - the expensive model never pays
long-context cost, because it only rephrases a short grounded draft.

Primitive: `dspy.Predict` (rephrase is a transform, not multi-step reasoning).
"""

from __future__ import annotations

import dspy


class RephraseSignature(dspy.Signature):
    """Rephrase a grounded draft summary into a clear, well-structured summary.

    The `draft_summary` is a faithful summary produced from the trace. Improve
    its clarity, flow, and structure for a reader. Preserve every fact; do NOT
    add information, speculate, or invent. The draft is the sole source of
    truth - you are re-expressing, not expanding.
    """

    draft_summary: str = dspy.InputField(
        desc="faithful grounded summary of the agent session (from the RLM)"
    )
    summary: str = dspy.OutputField(
        desc="the same content, rephrased into a clear, well-structured summary; no new information"
    )
