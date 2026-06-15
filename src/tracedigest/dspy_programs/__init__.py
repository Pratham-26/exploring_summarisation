"""DSPy programs for TraceDigest (signatures, stages, modules).

Importing from this package gives you the composed program; the individual
signatures/stages live in the sibling modules (rlm_stage, rephrase_stage).
"""

from .trace_digest import TraceDigest

__all__ = ["TraceDigest"]
