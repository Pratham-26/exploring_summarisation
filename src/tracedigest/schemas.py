"""Trace loading + rendering for the TraceDigest summariser.

Loads OpenHands/SWE-rebench trajectories from the local parquet, drops the
boilerplate `system` message (OpenHands agent instructions - irrelevant to
summarisation, per the design decision), and renders the session as a greppable
text context for `dspy.RLM`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Optional

import pyarrow.parquet as pq
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARQUET = PROJECT_ROOT / "data" / "traces" / "resolved.parquet"

Role = Literal["system", "assistant", "user", "tool"]


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    role: Role
    content: Optional[str] = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: Optional[str] = None
    name: Optional[str] = None


class Trace(BaseModel):
    trajectory_id: str
    instance_id: str
    repo: str
    messages: list[Message]  # system message already excluded
    model_patch: str
    exit_status: str
    resolved: int


def _deserialize_message(raw: dict) -> Message:
    tool_calls: list[ToolCall] = []
    for tc in raw.get("tool_calls") or []:
        fn = tc.get("function", {}) or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args else {}
            except json.JSONDecodeError:
                args = {}
        elif not isinstance(args, dict):
            args = {}
        tool_calls.append(ToolCall(name=fn.get("name", "unknown"), arguments=args))
    return Message(
        role=raw["role"],
        content=raw.get("content"),
        tool_calls=tool_calls,
        tool_call_id=raw.get("tool_call_id"),
        name=raw.get("name"),
    )


def build_trace(row: dict, drop_roles: tuple[str, ...] = ("system",)) -> Trace:
    """Construct a Trace from a raw parquet row, excluding the given roles.

    `system` is dropped by default - it is OpenHands scaffolding boilerplate
    with no value for summarising what the agent did.
    """
    messages = [
        _deserialize_message(m)
        for m in row["trajectory"]
        if m.get("role") not in drop_roles
    ]
    return Trace(
        trajectory_id=row["trajectory_id"],
        instance_id=row["instance_id"],
        repo=row["repo"],
        messages=messages,
        model_patch=row["model_patch"],
        exit_status=row["exit_status"],
        resolved=row["resolved"],
    )


def render_trace_text(trace: Trace, include_patch: bool = False) -> str:
    """Render a trace as a single greppable string for the RLM context.

    Each message is tagged with an index and role so the sandboxed REPL can
    slice/grep (e.g. all assistant turns, all tool calls). Tool calls render as
    `TOOL_CALL: name(args)` lines under the assistant turn that issued them.
    """
    lines = [f"# instance: {trace.instance_id}  repo: {trace.repo}"]
    for i, m in enumerate(trace.messages):
        tag = f"[{i:03d} {m.role}]"
        lines.append(f"{tag} {m.content}" if m.content else tag)
        for tc in m.tool_calls:
            lines.append(f"  TOOL_CALL: {tc.name}({json.dumps(tc.arguments)})")
    if include_patch and trace.model_patch:
        lines.append("\n# final patch (model_patch):")
        lines.append(trace.model_patch)
    return "\n".join(lines)


class TraceStore:
    """Lazy, memory-mapped reader over the resolved-traces parquet."""

    def __init__(self, parquet_path: Path | str = DEFAULT_PARQUET) -> None:
        self._path = Path(parquet_path)
        self._table = pq.read_table(str(self._path), memory_map=True)

    def __len__(self) -> int:
        return self._table.num_rows

    def get(self, index: int) -> Trace:
        row = self._table.slice(index, 1).to_pylist()[0]
        return build_trace(row)
