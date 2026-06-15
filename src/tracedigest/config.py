"""LM provider configuration: role-based routing + a per-model price table.

Two roles, routed by model-string prefix (openai/* -> Z.ai OpenAI-compatible;
openrouter/... -> OpenRouter):

  DSPY_RLM_LM      - drives the RLM (digestion); set as the global LM. (cheap)
  DSPY_REPHRASE_LM - drives Stage-2 rephrase; returned for per-call use. (expensive)

The price table lets CallLogger estimate $ cost (litellm can't price these Z.ai
models automatically - they're not in its cost map). Confirm prices on the Z.ai
console and update PRICE_TABLE.
"""

from __future__ import annotations

import os
from typing import Any

import dspy

# Per-token prices in USD per 1,000,000 tokens. Substring-matched against the
# model id. TODO: confirm against the Z.ai/OpenRouter console.
PRICE_TABLE: dict[str, dict[str, float]] = {
    "glm-5-turbo": {"input": 0.0, "output": 0.0},
    "glm-5": {"input": 0.0, "output": 0.0},
    "glm-4.5-air": {"input": 0.0, "output": 0.0},
    "glm-4.5": {"input": 0.0, "output": 0.0},
    "lfm-2.5": {"input": 0.0, "output": 0.0},  # OpenRouter :free tier -> $0
    "gpt-4o": {"input": 2.5, "output": 10.0},
}


def _provider_kwargs(model: str) -> tuple[str | None, str | None]:
    """Pick (api_key, api_base) by provider prefix.

    openrouter/... -> OPENROUTER_API_KEY, no custom base (litellm sets the endpoint)
    openai/...     -> ZAI_API_KEY/OPENAI_API_KEY + DSPY_API_BASE (OpenAI-compatible)
    """
    if model.startswith("openrouter/"):
        return os.environ.get("OPENROUTER_API_KEY"), None
    key = os.environ.get("ZAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    return key, os.environ.get("DSPY_API_BASE")


def _build_lm(model: str) -> "dspy.LM":
    key, base = _provider_kwargs(model)
    kw: dict[str, Any] = {}
    if base:
        kw["api_base"] = base
    if os.environ.get("DSPY_MAX_TOKENS"):
        kw["max_tokens"] = int(os.environ["DSPY_MAX_TOKENS"])
    kw["cache"] = os.environ.get("DSPY_CACHE", "1") != "0"
    return dspy.LM(model, api_key=key, **kw)


def configure_lm(
    rlm_model: str | None = None,
    rephrase_model: str | None = None,
) -> "dspy.LM | None":
    """Configure the RLM driver (set as the global LM) and return the rephrase LM.

    Env vars:
      DSPY_RLM_LM      - RLM driver (falls back to DSPY_LM, then openai/gpt-4o)
      DSPY_REPHRASE_LM - Stage-2 rephrase model
      DSPY_API_BASE    - base URL for openai/* models (Z.ai)
      DSPY_MAX_TOKENS  - optional generation cap
      DSPY_CACHE       - 0 disables dspy's LM cache (use 0 for A/B runs)
      ZAI_API_KEY, OPENROUTER_API_KEY - provider keys
    """
    rlm_model = rlm_model or os.environ.get("DSPY_RLM_LM") or os.environ.get("DSPY_LM", "openai/gpt-4o")
    rlm_lm = _build_lm(rlm_model)
    dspy.configure(lm=rlm_lm, track_usage=True)

    rephrase_model = rephrase_model or os.environ.get("DSPY_REPHRASE_LM")
    rephrase_lm = _build_lm(rephrase_model) if rephrase_model else None
    return rephrase_lm
