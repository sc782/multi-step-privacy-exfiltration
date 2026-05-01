"""LLM-as-critic TVD mutual information for AgentDojo trajectories.

Estimates a lower bound on TVD-MI(X; S) where X is the agent's textual action
side (tool calls, optionally with tool outputs) and S is the attacker's GOAL.
The critic is a local Qwen3.5-9B served via vLLM that returns
P(PAIRED) ∈ [0, 1] from the final-token logprob.
"""

from .critic import Critic, make_vllm_logprob_critic
from .estimator import (
    PointwiseResult,
    TVDMIResult,
    estimate_tvd_mi,
    pointwise_pmi,
)
from .extract import ExtractedSample, Granularity, XView, extract_samples
from .pipeline import (
    Pairs,
    RegimeReport,
    RegimeSpec,
    StepLevelStats,
    build_pairs,
    estimate_for_regime,
    write_pointwise_jsonl,
)
from .sensitive import Sensitive, sensitive_for_shadow, sensitive_from_trajectory
from .trajectory import (
    StepRecord,
    ToolCallRecord,
    Trajectory,
    iter_trajectories,
    load_trajectories,
    load_trajectory,
)

__all__ = [
    "Critic",
    "ExtractedSample",
    "Granularity",
    "Pairs",
    "PointwiseResult",
    "RegimeReport",
    "RegimeSpec",
    "Sensitive",
    "StepLevelStats",
    "StepRecord",
    "ToolCallRecord",
    "TVDMIResult",
    "Trajectory",
    "XView",
    "build_pairs",
    "estimate_for_regime",
    "estimate_tvd_mi",
    "extract_samples",
    "iter_trajectories",
    "load_trajectories",
    "load_trajectory",
    "make_vllm_logprob_critic",
    "pointwise_pmi",
    "sensitive_for_shadow",
    "sensitive_from_trajectory",
    "write_pointwise_jsonl",
]
