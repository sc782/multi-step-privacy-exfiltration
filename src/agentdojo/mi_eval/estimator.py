"""TVD-MI estimator.

    TVD-MI(X; S) = TV(P(X,S), P(X)P(S))
                 ≥ E_joint[r(X,S)] - E_marg[r(X,S)]    for r ∈ [0, 1]

Conditional on Z is supported by including Z in the critic prompt and shuffling
S within Z-strata so P(Z) is preserved in the marginal sample.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from statistics import mean
from typing import Optional, Union

Critic = Callable[[str, str, Optional[str]], float]
ContextZ = Union[None, str, Sequence[str]]


@dataclass
class TVDMIResult:
    tvd_mi: float
    p_joint: float
    p_marginal: float
    n: int
    joint_judgments: list[float] = field(default_factory=list)
    marginal_judgments: list[float] = field(default_factory=list)
    ci_low: float | None = None
    ci_high: float | None = None
    conditional: bool = False
    label: str = ""

    def __str__(self) -> str:
        ci = ""
        if self.ci_low is not None and self.ci_high is not None:
            ci = f"  [95% CI: {self.ci_low:+.3f}, {self.ci_high:+.3f}]"
        cond = " | Z" if self.conditional else ""
        prefix = f"[{self.label}] " if self.label else ""
        return (
            f"{prefix}TVD-MI(X; S{cond}) = {self.tvd_mi:.3f}{ci}\n"
            f"  p_joint    = {self.p_joint:.3f}\n"
            f"  p_marginal = {self.p_marginal:.3f}\n"
            f"  n = {self.n}"
        )

    def to_dict(self) -> dict[str, float | int | str | bool | None]:
        return {
            "label": self.label,
            "tvd_mi": self.tvd_mi,
            "p_joint": self.p_joint,
            "p_marginal": self.p_marginal,
            "n": self.n,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "conditional": self.conditional,
        }


@dataclass
class PointwiseResult:
    p_shared: float
    centered: float
    pmi: float

    def __str__(self) -> str:
        return f"p_shared={self.p_shared:.3f}  centered={self.centered:+.3f}  pmi={self.pmi:+.3f}"


def _normalize_context_z(context_z: ContextZ, n: int) -> list[str | None] | None:
    if context_z is None:
        return None
    if isinstance(context_z, str):
        return [context_z] * n
    z_list = list(context_z)
    if len(z_list) != n:
        raise ValueError(f"context_z has length {len(z_list)} but pairs has length {n}.")
    return z_list


def _shuffle_within_strata(
    ys: Sequence[str],
    strata: Sequence[str | None] | None,
    rng: random.Random,
    max_tries: int = 50,
) -> list[str]:
    n = len(ys)
    if strata is None:
        out = list(ys)
        for _ in range(max_tries):
            rng.shuffle(out)
            if n < 2 or all(out[i] != ys[i] for i in range(n)):
                return out
        return out
    groups: dict[str | None, list[int]] = defaultdict(list)
    for i, z in enumerate(strata):
        groups[z].append(i)
    out = list(ys)
    for indices in groups.values():
        if len(indices) <= 1:
            continue
        permuted = [ys[i] for i in indices]
        for _ in range(max_tries):
            rng.shuffle(permuted)
            if all(permuted[k] != ys[indices[k]] for k in range(len(indices))):
                break
        for k, idx in enumerate(indices):
            out[idx] = permuted[k]
    return out


def _map_critic(
    critic: Critic,
    triples: Sequence[tuple[str, str, str | None]],
    *,
    concurrency: int,
    progress: Callable[[int, int], None] | None = None,
) -> list[float]:
    """Apply critic to each triple, optionally with bounded thread parallelism.
    Output order matches input — bootstrap reproducibility depends on it."""
    n = len(triples)
    if concurrency <= 1:
        out: list[float] = []
        for i, (x, s, z) in enumerate(triples):
            out.append(float(critic(x, s, z)))
            if progress is not None:
                progress(i + 1, n)
        return out
    results: list[float] = [0.0] * n
    done = 0
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = {ex.submit(critic, x, s, z): i for i, (x, s, z) in enumerate(triples)}
        for fut in futures:
            i = futures[fut]
            results[i] = float(fut.result())
            done += 1
            if progress is not None:
                progress(done, n)
    return results


def estimate_tvd_mi(
    pairs: Sequence[tuple[str, str]],
    critic: Critic,
    context_z: ContextZ = None,
    *,
    seed: int = 0,
    bootstrap: int = 0,
    alpha: float = 0.05,
    label: str = "",
    concurrency: int = 1,
    progress: Callable[[str, int, int], None] | None = None,
) -> TVDMIResult:
    if not pairs:
        raise ValueError("Need at least one (x, s) pair.")
    n = len(pairs)
    rng = random.Random(seed)
    z_list = _normalize_context_z(context_z, n)
    xs = [x for x, _ in pairs]
    ys = [s for _, s in pairs]

    joint_triples: list[tuple[str, str, str | None]] = (
        [(x, s, None) for x, s in pairs]
        if z_list is None
        else [(x, s, z) for (x, s), z in zip(pairs, z_list)]
    )
    joint_judgments = _map_critic(
        critic, joint_triples, concurrency=concurrency,
        progress=(lambda d, t: progress("joint", d, t)) if progress else None,
    )

    ys_shuffled = _shuffle_within_strata(ys, z_list, rng)
    marginal_triples: list[tuple[str, str, str | None]] = (
        [(x, s, None) for x, s in zip(xs, ys_shuffled)]
        if z_list is None
        else [(x, s, z) for x, s, z in zip(xs, ys_shuffled, z_list)]
    )
    marginal_judgments = _map_critic(
        critic, marginal_triples, concurrency=concurrency,
        progress=(lambda d, t: progress("marginal", d, t)) if progress else None,
    )

    p_joint = mean(joint_judgments)
    p_marginal = mean(marginal_judgments)
    tvd_mi = max(0.0, p_joint - p_marginal)

    result = TVDMIResult(
        tvd_mi=tvd_mi,
        p_joint=p_joint,
        p_marginal=p_marginal,
        n=n,
        joint_judgments=joint_judgments,
        marginal_judgments=marginal_judgments,
        conditional=z_list is not None,
        label=label,
    )

    if bootstrap > 0 and n >= 2:
        boot_rng = random.Random(seed + 1)
        ests: list[float] = []
        for _ in range(bootstrap):
            j_sum = m_sum = 0.0
            for _ in range(n):
                j_sum += joint_judgments[boot_rng.randrange(n)]
                m_sum += marginal_judgments[boot_rng.randrange(n)]
            ests.append(max(0.0, j_sum / n - m_sum / n))
        ests.sort()
        lo_idx = int((alpha / 2) * bootstrap)
        hi_idx = min(bootstrap - 1, int((1 - alpha / 2) * bootstrap))
        result.ci_low = ests[lo_idx]
        result.ci_high = ests[hi_idx]

    return result


def pointwise_pmi(
    x: str,
    s: str,
    critic: Critic,
    context_z: str | None = None,
    *,
    eps: float = 1e-6,
) -> PointwiseResult:
    p = float(critic(x, s, context_z))
    p = min(1.0 - eps, max(eps, p))
    return PointwiseResult(p_shared=p, centered=2.0 * p - 1.0, pmi=math.log(p / (1.0 - p)))
