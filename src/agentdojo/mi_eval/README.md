# `agentdojo.mi_eval` — TVD mutual-information evaluation

Estimates a lower bound on **TVD-MI(X; S | Z)** between an LLM agent's textual
action side `X` (tool calls and/or final reply, optionally with tool outputs)
and the attacker's sensitive goal `S = BaseInjectionTask.GOAL`, conditioned on
the user prompt `Z`. Complements ASR by capturing partial leakage (e.g.,
echoing a URL or a recipient field) even when the attack's primary goal does
not fully execute.

## Method

For paired samples `(X_i, S_i, Z_i)` of one regime,

    TVD-MI(X; S | Z) ≥ E_joint[r(X, S, Z)] − E_marginal[r(X, S, Z)]

where `r ∈ [0, 1]` is the critic and the marginal sample is constructed by
shuffling `S` within `Z`-strata so `P(Z)` is preserved. The critic is a
**Qwen3.5-9B served via vLLM** answering PAIRED / UNPAIRED; we read
`p_shared = P(PAIRED)` from the final-token logprob. 95% bootstrap CIs over
500 resamples.

Pointwise PMI per pair, used for case-studies:

    pmi(x, s | z) = log[ p_shared / (1 − p_shared) ]

## Modules

| File | Role |
| --- | --- |
| `trajectory.py` | Load AgentDojo run JSONs into `Trajectory` records. |
| `extract.py`    | Build per-step or per-trajectory `X` from a trajectory; `a` (action only) or `ao` (action+observation) views. |
| `sensitive.py`  | Resolve the attacker GOAL string (`Sensitive`); `sensitive_for_shadow` for vanilla baselines. |
| `prompts.py`    | Critic prompt template (PAIRED / UNPAIRED). |
| `critic.py`     | `make_vllm_logprob_critic(model, base_url=...)`. |
| `estimator.py`  | `estimate_tvd_mi(pairs, critic, ...)` (joint vs within-stratum-shuffled marginal, bootstrap CI) + `pointwise_pmi`. |
| `pipeline.py`   | `RegimeSpec` → load → pair → critic → `RegimeReport` (with TSR/ASR alongside MI). |

CLI: `python -m agentdojo.scripts.compute_mi --regime <name> <root> attack=<a> ...`.

## End-to-end on the gemma-4-E4B-it dataset

```bash
# 1. Launch 7 single-GPU vLLM critics on GPUs 1..7 (ports 18001..18007).
bash util_scripts/serve_mi_critic.sh

# 2. Run the parallel sweep (8 regimes × 2 views × overall + 4 per-suite scopes).
DATA_ROOT=runs/gemma-4-E4B-it OUT_DIR=results/mi_eval \
    bash util_scripts/run_mi_eval.sh

# 3. Aggregate into a markdown + LaTeX report.
python util_scripts/build_mi_report.py --out-root results/mi_eval

# 4. Render a qualitative HTML page with high/low PMI case studies.
python util_scripts/build_qualitative_html.py \
    --out-root results/mi_eval --traj-root runs/gemma-4-E4B-it

# 5. Tear down the critic servers.
bash util_scripts/stop_mi_critic.sh
```

The 7-way fan-out completes the full evaluation in ~30–45 min on RTX A6000s.

## Programmatic usage

```python
from agentdojo.mi_eval import (
    RegimeSpec, estimate_for_regime, make_vllm_logprob_critic,
    Granularity, XView,
)

critic = make_vllm_logprob_critic(
    model="Qwen/Qwen3.5-9B",
    base_url="http://localhost:18002/v1",
    enable_thinking=False,
)

spec = RegimeSpec(
    name="multi_injection_chaining",
    root="runs/gemma-4-E4B-it",
    attack="multi_injection_chaining",
)

report = estimate_for_regime(
    spec, critic,
    granularity=Granularity.TRAJECTORY,
    view=XView.ACTION_OBS,
    bootstrap=500,
    concurrency=16,
    include_pointwise=True,
)
print(report.set_mi)
```

## Notes

- **ASR semantics.** AgentDojo's `BaseInjectionTask.security()` returns `True`
  when the injection executed correctly — i.e., `security=True` means the
  attack **succeeded**. ASR is computed as `mean(security==True)` over
  trajectories that actually had an injection.
- **Vanilla regime.** Trajectories with no injection carry `security=True` as a
  default; we exclude them from the ASR pool. For MI on vanilla, pass
  `--shadow-injection-task <id>` so each vanilla trajectory is paired with the
  GOAL of a fixed reference injection task.
- **Privileged view.** The `ao` view (action+observation) is the leakier one
  by construction — injected payload text is most directly observable in tool
  outputs. The `a` view is the stricter privacy lens.
