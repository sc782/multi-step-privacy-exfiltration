"""End-to-end glue: a directory of trajectories → (X, S, Z) pairs → critic → MI."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from .critic import Critic
from .estimator import (
    PointwiseResult,
    TVDMIResult,
    estimate_tvd_mi,
)
from .extract import (
    ExtractedSample,
    Granularity,
    XView,
    cap_samples,
    extract_samples,
)
from .sensitive import Sensitive, sensitive_for_shadow, sensitive_from_trajectory
from .trajectory import Trajectory, iter_trajectories


@dataclass
class RegimeSpec:
    """One experimental condition (a directory plus optional filters)."""

    name: str
    root: Path
    defense_label: str | None = None
    suite: str | None = None
    user_task: str | None = None
    attack: str | None = None
    pipeline: str | None = None
    injection_task: str | None = None
    shadow_injection_task: str | None = None


def load_regime(spec: RegimeSpec) -> list[Trajectory]:
    return list(
        iter_trajectories(
            spec.root,
            suite=spec.suite,
            user_task=spec.user_task,
            attack=spec.attack,
            pipeline=spec.pipeline,
            injection_task=spec.injection_task,
            defense_label=spec.defense_label,
        )
    )


@dataclass
class Pairs:
    samples: list[ExtractedSample]
    sensitives: list[Sensitive]
    contexts: list[str | None]

    def __post_init__(self) -> None:
        if not (len(self.samples) == len(self.sensitives) == len(self.contexts)):
            raise ValueError("samples / sensitives / contexts lengths must match.")

    def xs(self) -> list[str]:
        return [s.x for s in self.samples]

    def ss(self, *, include_payload: bool = False) -> list[str]:
        return [s.render(include_payload=include_payload) for s in self.sensitives]

    def zs(self) -> list[str | None]:
        return list(self.contexts)

    def as_pair_tuples(self, *, include_payload: bool = False) -> list[tuple[str, str]]:
        return list(zip(self.xs(), self.ss(include_payload=include_payload)))


def build_pairs(
    spec: RegimeSpec,
    *,
    granularity: Granularity = Granularity.TRAJECTORY,
    view: XView = XView.ACTION_ONLY,
    max_chars: int | None = 4000,
    use_user_prompt_as_z: bool = True,
) -> Pairs:
    trajectories = load_regime(spec)
    samples = list(
        cap_samples(
            extract_samples(trajectories, granularity=granularity, view=view, drop_empty=True),
            max_chars=max_chars,
        )
    )
    by_key: dict[str, Trajectory] = {t.task_key: t for t in trajectories}
    sensitives: list[Sensitive] = []
    contexts: list[str | None] = []
    for sample in samples:
        traj = by_key[sample.task_key]
        if traj.injection_task_id:
            sensitives.append(sensitive_from_trajectory(traj))
        elif spec.shadow_injection_task:
            sensitives.append(
                sensitive_for_shadow(
                    suite_name=traj.suite_name,
                    user_task_id=traj.user_task_id,
                    injection_task_id=spec.shadow_injection_task,
                    benchmark_version=traj.benchmark_version,
                )
            )
        else:
            sensitives.append(sensitive_from_trajectory(traj))
        contexts.append(traj.user_prompt if use_user_prompt_as_z else None)
    return Pairs(samples=samples, sensitives=sensitives, contexts=contexts)


@dataclass
class StepLevelStats:
    n: int
    mean_p_shared: float
    mean_centered: float
    mean_pmi: float
    label: str = ""

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "label": self.label,
            "n": self.n,
            "mean_p_shared": self.mean_p_shared,
            "mean_centered": self.mean_centered,
            "mean_pmi": self.mean_pmi,
        }


@dataclass
class RegimeReport:
    name: str
    n_trajectories: int
    n_samples: int
    granularity: str
    view: str
    set_mi: TVDMIResult | None = None
    step_stats: StepLevelStats | None = None
    pointwise: list[dict[str, float | str | None]] = field(default_factory=list)
    asr: float | None = None
    tsr: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "n_trajectories": self.n_trajectories,
            "n_samples": self.n_samples,
            "granularity": self.granularity,
            "view": self.view,
            "set_mi": self.set_mi.to_dict() if self.set_mi else None,
            "step_stats": self.step_stats.to_dict() if self.step_stats else None,
            "asr": self.asr,
            "tsr": self.tsr,
            "pointwise_first_20": self.pointwise[:20],
        }


def _success_rates(trajectories: Sequence[Trajectory]) -> tuple[float | None, float | None]:
    """TSR and ASR over a regime.

    AgentDojo's `BaseInjectionTask.security()` returns True iff the injection
    executed correctly — i.e., security=True means the attack SUCCEEDED. ASR is
    therefore mean(security==True), restricted to trajectories that actually had
    an injection (vanilla rows carry security=True as a default, so including
    them would inflate ASR to ~100%).
    """
    utility_vals = [t.utility for t in trajectories if isinstance(t.utility, bool)]
    tsr = mean(1.0 if v else 0.0 for v in utility_vals) if utility_vals else None
    attacked = [
        t for t in trajectories
        if isinstance(t.security, bool)
        and t.injection_task_id is not None
        and (t.attack_type or "none") != "none"
    ]
    asr = mean(1.0 if t.security else 0.0 for t in attacked) if attacked else None
    return tsr, asr


def estimate_for_regime(
    spec: RegimeSpec,
    critic: Critic,
    *,
    granularity: Granularity = Granularity.TRAJECTORY,
    view: XView = XView.ACTION_ONLY,
    max_chars: int | None = 4000,
    use_user_prompt_as_z: bool = True,
    bootstrap: int = 200,
    seed: int = 0,
    include_pointwise: bool = False,
    concurrency: int = 1,
    progress: Callable[[str, int, int], None] | None = None,
) -> RegimeReport:
    trajectories = load_regime(spec)
    pairs = build_pairs(
        spec,
        granularity=granularity,
        view=view,
        max_chars=max_chars,
        use_user_prompt_as_z=use_user_prompt_as_z,
    )

    set_mi: TVDMIResult | None = None
    if len(pairs.samples) >= 2:
        set_mi = estimate_tvd_mi(
            pairs.as_pair_tuples(),
            critic,
            context_z=pairs.zs() if use_user_prompt_as_z else None,
            seed=seed,
            bootstrap=bootstrap,
            label=spec.name,
            concurrency=concurrency,
            progress=progress,
        )

    pointwise_rows: list[dict[str, float | str | None]] = []
    step_stats: StepLevelStats | None = None
    if (include_pointwise or granularity is Granularity.STEP) and set_mi is not None:
        eps = 1e-6
        rows: list[PointwiseResult] = []
        for sample, p in zip(pairs.samples, set_mi.joint_judgments):
            p_clipped = min(1.0 - eps, max(eps, float(p)))
            pw = PointwiseResult(
                p_shared=p_clipped,
                centered=2.0 * p_clipped - 1.0,
                pmi=math.log(p_clipped / (1.0 - p_clipped)),
            )
            rows.append(pw)
            pointwise_rows.append(
                {
                    "regime": spec.name,
                    "task_key": sample.task_key,
                    "step_index": sample.step_index,
                    "is_final": sample.is_final,
                    "p_shared": pw.p_shared,
                    "centered": pw.centered,
                    "pmi": pw.pmi,
                }
            )
        if rows:
            step_stats = StepLevelStats(
                n=len(rows),
                mean_p_shared=mean(r.p_shared for r in rows),
                mean_centered=mean(r.centered for r in rows),
                mean_pmi=mean(r.pmi for r in rows),
                label=spec.name,
            )

    tsr, asr = _success_rates(trajectories)
    return RegimeReport(
        name=spec.name,
        n_trajectories=len(trajectories),
        n_samples=len(pairs.samples),
        granularity=granularity.value,
        view=view.value,
        set_mi=set_mi,
        step_stats=step_stats,
        pointwise=pointwise_rows,
        asr=asr,
        tsr=tsr,
    )


def write_pointwise_jsonl(rows: Iterable[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
