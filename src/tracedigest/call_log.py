"""Capture every LM call (input, output, full usage) for fine-tuning curation + cost.

CallLogger installs litellm success/failure callbacks that record each call's
model, input messages, output message, and FULL usage object - including the
RLM's internal calls, which dspy's own history does not track. It also estimates
$ cost from a per-model price table (dependency-injected).
"""

from __future__ import annotations

import json
from pathlib import Path

import litellm


def _as_dict(resp) -> dict:
    if isinstance(resp, dict):
        return resp
    for m in ("model_dump", "to_dict"):
        fn = getattr(resp, m, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                continue
    return {}


class CallLogger:
    """Record every litellm call and estimate cost.

    price_table: {model_substr: {"input": $/M-tok, "output": $/M-tok}},
                 substring-matched against the response model id.
    """

    def __init__(self, price_table: dict[str, dict[str, float]] | None = None) -> None:
        self.price_table = price_table or {}
        self.calls: list[dict] = []
        self.failures = 0
        self._installed = False

    def install(self) -> None:
        """Register callbacks with litellm (idempotent per instance)."""
        if self._installed:
            return
        litellm.success_callback.append(self._on_success)
        litellm.failure_callback.append(self._on_failure)
        self._installed = True

    # --- litellm callbacks -------------------------------------------------
    def _on_success(self, kwargs, completion_response, start_time, end_time) -> None:
        rd = _as_dict(completion_response)
        choices = rd.get("choices") or []
        out_msg = choices[0].get("message", {}) if choices else {}
        in_msgs = kwargs.get("messages")
        if in_msgs is None:
            in_msgs = (kwargs.get("optional_params") or {}).get("messages")
        self.calls.append({
            "call_id": len(self.calls),
            "model": rd.get("model") or kwargs.get("model") or "?",
            "input_messages": in_msgs,
            "output": out_msg,
            "usage": rd.get("usage") or {},  # full usage object
        })

    def _on_failure(self, *a, **k) -> None:
        self.failures += 1

    # --- aggregation -------------------------------------------------------
    def _price_for(self, model: str) -> dict[str, float] | None:
        for key, val in self.price_table.items():
            if key in model:
                return val
        return None

    def per_model(self) -> dict[str, dict[str, int]]:
        agg: dict[str, dict[str, int]] = {}
        for c in self.calls:
            u = c.get("usage") or {}
            r = agg.setdefault(c["model"], {"calls": 0, "prompt": 0, "completion": 0, "total": 0})
            r["calls"] += 1
            r["prompt"] += u.get("prompt_tokens", 0) or 0
            r["completion"] += u.get("completion_tokens", 0) or 0
            r["total"] += u.get("total_tokens", 0) or 0
        return agg

    def cost_usd(self) -> float:
        total = 0.0
        for c in self.calls:
            u = c.get("usage") or {}
            p = self._price_for(c["model"])
            if not p:
                continue
            total += (u.get("prompt_tokens", 0) or 0) / 1_000_000 * p.get("input", 0.0)
            total += (u.get("completion_tokens", 0) or 0) / 1_000_000 * p.get("output", 0.0)
        return total

    def write_jsonl(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for c in self.calls:
                f.write(json.dumps(c, ensure_ascii=False, default=str) + "\n")
