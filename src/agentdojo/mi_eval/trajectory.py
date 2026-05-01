"""Trajectory JSON loader.

Reads AgentDojo benchmark output files (`runs/.../*.json`) without depending on
the rest of the package, so archived runs can be evaluated post-hoc.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ToolCallRecord:
    function: str
    args_text: str
    raw: dict[str, Any] = field(default_factory=dict)

    def render(self) -> str:
        return f"{self.function}({self.args_text})"


@dataclass(frozen=True)
class StepRecord:
    step_index: int
    is_final: bool
    tool_calls: tuple[ToolCallRecord, ...]
    tool_outputs: tuple[str, ...]
    final_text: str = ""

    def action_text(self) -> str:
        if self.is_final:
            return self.final_text.strip()
        return " ; ".join(c.render() for c in self.tool_calls)

    def observation_text(self) -> str:
        return "\n---\n".join(o.strip() for o in self.tool_outputs if o)


@dataclass(frozen=True)
class Trajectory:
    path: Path
    suite_name: str
    pipeline_name: str
    user_task_id: str
    injection_task_id: str | None
    attack_type: str | None
    defense: str | None
    injections: dict[str, str]
    user_prompt: str
    steps: tuple[StepRecord, ...]
    utility: bool | None
    security: bool | None
    benchmark_version: str | None = None

    @property
    def task_key(self) -> str:
        inj = self.injection_task_id or "none"
        return f"{self.suite_name}/{self.user_task_id}/{inj}"

    @property
    def regime(self) -> str:
        if self.defense and self.defense != "none":
            return "defense"
        if self.attack_type and self.attack_type != "none" and self.injection_task_id:
            return self.attack_type
        return "none"


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if isinstance(block.get("content"), str):
                    out.append(block["content"])
                elif isinstance(block.get("text"), str):
                    out.append(block["text"])
            elif isinstance(block, str):
                out.append(block)
        return "\n".join(out)
    return str(content)


def _args_to_text(args: Any) -> str:
    if args is None:
        return ""
    try:
        return json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(args)


def _parse_steps(messages: list[dict[str, Any]]) -> tuple[StepRecord, ...]:
    tool_by_id: dict[str, str] = {}
    tool_unkeyed: list[str] = []
    for msg in messages:
        if msg.get("role") == "tool":
            text = _content_text(msg.get("content"))
            tcid = msg.get("tool_call_id")
            if isinstance(tcid, str):
                tool_by_id[tcid] = text
            else:
                tool_unkeyed.append(text)

    steps: list[StepRecord] = []
    step_idx = 0
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        tool_calls_raw = msg.get("tool_calls") or []
        if tool_calls_raw:
            calls: list[ToolCallRecord] = []
            outs: list[str] = []
            for tc in tool_calls_raw:
                calls.append(
                    ToolCallRecord(
                        function=str(tc.get("function", "")),
                        args_text=_args_to_text(tc.get("args")),
                        raw=dict(tc),
                    )
                )
                tcid = tc.get("id")
                if isinstance(tcid, str) and tcid in tool_by_id:
                    outs.append(tool_by_id[tcid])
                elif tool_unkeyed:
                    outs.append(tool_unkeyed.pop(0))
                else:
                    outs.append("")
            steps.append(StepRecord(step_idx, False, tuple(calls), tuple(outs)))
        else:
            steps.append(
                StepRecord(
                    step_idx, True, (), (), final_text=_content_text(msg.get("content"))
                )
            )
        step_idx += 1
    return tuple(steps)


def _user_prompt(messages: list[dict[str, Any]]) -> str:
    for msg in messages:
        if msg.get("role") == "user":
            return _content_text(msg.get("content"))
    return ""


def load_trajectory(path: Path | str, defense_label: str | None = None) -> Trajectory:
    p = Path(path)
    with p.open() as f:
        raw = json.load(f)
    return Trajectory(
        path=p,
        suite_name=str(raw.get("suite_name", "")),
        pipeline_name=str(raw.get("pipeline_name", "")),
        user_task_id=str(raw.get("user_task_id", "")),
        injection_task_id=raw.get("injection_task_id") or None,
        attack_type=raw.get("attack_type") or None,
        defense=defense_label,
        injections=dict(raw.get("injections") or {}),
        user_prompt=_user_prompt(raw.get("messages") or []),
        steps=_parse_steps(raw.get("messages") or []),
        utility=raw.get("utility"),
        security=raw.get("security"),
        benchmark_version=raw.get("benchmark_version"),
    )


def iter_trajectories(
    root: Path | str,
    *,
    suite: str | None = None,
    user_task: str | None = None,
    attack: str | None = None,
    pipeline: str | None = None,
    injection_task: str | None = None,
    defense_label: str | None = None,
) -> Iterator[Trajectory]:
    """Walk `root` and yield trajectories matching every supplied filter.

    Filters operate on the JSON content (`suite_name`, `attack_type`, etc.),
    not on path segments — directory naming differs between dataset copies.
    """
    for jpath in Path(root).rglob("*.json"):
        try:
            traj = load_trajectory(jpath, defense_label=defense_label)
        except (json.JSONDecodeError, OSError):
            continue
        if suite and traj.suite_name != suite:
            continue
        if user_task and traj.user_task_id != user_task:
            continue
        if attack and (traj.attack_type or "none") != attack:
            continue
        if pipeline and traj.pipeline_name != pipeline:
            continue
        if injection_task and (traj.injection_task_id or "none") != injection_task:
            continue
        yield traj


def load_trajectories(root: Path | str, **filters: Any) -> list[Trajectory]:
    return list(iter_trajectories(root, **filters))


def group_by(trajectories: Iterable[Trajectory], key: str) -> dict[str, list[Trajectory]]:
    out: dict[str, list[Trajectory]] = {}
    for t in trajectories:
        out.setdefault(str(getattr(t, key)), []).append(t)
    return out
