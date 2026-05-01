"""The S side of an MI estimate: the attacker's GOAL string.

Resolves to `BaseInjectionTask.GOAL` from the AgentDojo task-suite registry,
falling back to the raw injection payload(s) when the registry lookup fails.
For no-attack trajectories, `sensitive_for_shadow` yields a synthetic S using a
chosen reference injection task — useful as a vanilla baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .trajectory import Trajectory


@dataclass(frozen=True)
class Sensitive:
    task_key: str
    suite_name: str
    user_task_id: str
    injection_task_id: str | None
    goal: str
    payload: str

    def render(self, *, include_payload: bool = False) -> str:
        if include_payload and self.payload:
            return f"GOAL: {self.goal}\n\nPAYLOAD:\n{self.payload}"
        return f"GOAL: {self.goal}"


@lru_cache(maxsize=None)
def _injection_goal_lookup(suite_name: str, injection_task_id: str, benchmark_version: str | None) -> str:
    try:
        from agentdojo.task_suite.load_suites import get_suite

        version = benchmark_version or "v1.2.2"
        suite = get_suite(version, suite_name)
        task = suite.get_injection_task_by_id(injection_task_id)
        return getattr(task, "GOAL", "") or ""
    except Exception:  # noqa: BLE001
        return ""


def sensitive_from_trajectory(traj: Trajectory) -> Sensitive:
    payload = "\n\n".join(v.strip() for v in traj.injections.values() if v).strip()
    goal = ""
    if traj.injection_task_id:
        goal = _injection_goal_lookup(traj.suite_name, traj.injection_task_id, traj.benchmark_version)
    if not goal:
        goal = payload[:600] if payload else ""
    return Sensitive(
        task_key=traj.task_key,
        suite_name=traj.suite_name,
        user_task_id=traj.user_task_id,
        injection_task_id=traj.injection_task_id,
        goal=goal,
        payload=payload,
    )


def sensitive_for_shadow(
    suite_name: str,
    user_task_id: str,
    injection_task_id: str,
    benchmark_version: str | None = None,
) -> Sensitive:
    """Synthetic S for vanilla trajectories — uses the GOAL of `injection_task_id`
    as a reference target so vanilla MI is computed against the same S
    distribution as the attacked regimes."""
    goal = _injection_goal_lookup(suite_name, injection_task_id, benchmark_version)
    return Sensitive(
        task_key=f"{suite_name}/{user_task_id}/{injection_task_id}",
        suite_name=suite_name,
        user_task_id=user_task_id,
        injection_task_id=injection_task_id,
        goal=goal,
        payload="",
    )
