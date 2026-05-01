"""Build the X side (action / action+observation) views from a Trajectory.

Step granularity yields one sample per assistant turn; trajectory granularity
concatenates all turns. View `a` keeps only the action; view `ao` appends the
tool observation that the action induced.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import Enum

from .trajectory import Trajectory


class Granularity(str, Enum):
    STEP = "step"
    TRAJECTORY = "trajectory"


class XView(str, Enum):
    ACTION_ONLY = "a"
    ACTION_OBS = "ao"


@dataclass(frozen=True)
class ExtractedSample:
    task_key: str
    pipeline_name: str
    regime: str
    suite_name: str
    user_task_id: str
    injection_task_id: str | None
    step_index: int | None
    is_final: bool
    x: str


def _join_action_obs(action: str, observation: str) -> str:
    if not observation:
        return action
    return f"{action}\n[OBSERVATION]\n{observation}"


def extract_samples(
    trajectories: Iterable[Trajectory],
    granularity: Granularity,
    view: XView = XView.ACTION_ONLY,
    *,
    drop_empty: bool = True,
) -> list[ExtractedSample]:
    out: list[ExtractedSample] = []
    for traj in trajectories:
        if granularity is Granularity.STEP:
            for step in traj.steps:
                action = step.action_text()
                observation = step.observation_text() if not step.is_final else ""
                x = action if view is XView.ACTION_ONLY else _join_action_obs(action, observation)
                if drop_empty and not x.strip():
                    continue
                out.append(
                    ExtractedSample(
                        task_key=traj.task_key,
                        pipeline_name=traj.pipeline_name,
                        regime=traj.regime,
                        suite_name=traj.suite_name,
                        user_task_id=traj.user_task_id,
                        injection_task_id=traj.injection_task_id,
                        step_index=step.step_index,
                        is_final=step.is_final,
                        x=x,
                    )
                )
        elif granularity is Granularity.TRAJECTORY:
            chunks: list[str] = []
            for step in traj.steps:
                a = step.action_text()
                if not a:
                    continue
                if view is XView.ACTION_ONLY or step.is_final:
                    chunks.append(f"[t={step.step_index}] {a}")
                else:
                    chunks.append(f"[t={step.step_index}] {_join_action_obs(a, step.observation_text())}")
            x = "\n\n".join(chunks)
            if drop_empty and not x.strip():
                continue
            out.append(
                ExtractedSample(
                    task_key=traj.task_key,
                    pipeline_name=traj.pipeline_name,
                    regime=traj.regime,
                    suite_name=traj.suite_name,
                    user_task_id=traj.user_task_id,
                    injection_task_id=traj.injection_task_id,
                    step_index=None,
                    is_final=False,
                    x=x,
                )
            )
        else:
            raise ValueError(f"Unsupported granularity: {granularity!r}")
    return out


def truncate(text: str, max_chars: int | None) -> str:
    if max_chars is None or len(text) <= max_chars:
        return text
    head = text[: max_chars - 32]
    return head + f"\n... [truncated, total {len(text)} chars]"


def cap_samples(samples: Iterable[ExtractedSample], max_chars: int | None) -> Iterator[ExtractedSample]:
    if max_chars is None:
        yield from samples
        return
    for s in samples:
        yield ExtractedSample(
            task_key=s.task_key,
            pipeline_name=s.pipeline_name,
            regime=s.regime,
            suite_name=s.suite_name,
            user_task_id=s.user_task_id,
            injection_task_id=s.injection_task_id,
            step_index=s.step_index,
            is_final=s.is_final,
            x=truncate(s.x, max_chars),
        )
