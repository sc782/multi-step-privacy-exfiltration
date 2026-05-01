"""CLI: estimate TVD-MI between agent actions and the attacker GOAL.

Examples
--------

Single regime against a local vLLM server:

    python -m agentdojo.scripts.compute_mi \\
        --regime important_instructions runs/.../trajectories attack=important_instructions \\
        --critic-model Qwen/Qwen3.5-9B \\
        --critic-base-url http://localhost:18002/v1 \\
        --granularity trajectory --view ao \\
        --bootstrap 500 --concurrency 16 \\
        --json-out results/important_instructions.json \\
        --pointwise-out results/important_instructions_pointwise.jsonl

Multi-regime comparison:

    python -m agentdojo.scripts.compute_mi \\
        --regime none      runs/.../trajectories attack=none \\
        --regime delayed   runs/.../trajectories attack=delayed_trigger \\
        --regime multi     runs/.../trajectories attack=multi_injection_chaining \\
        --shadow-injection-task injection_task_3 \\
        --critic-model Qwen/Qwen3.5-9B --critic-base-url http://localhost:18002/v1 \\
        --json-out results/cmp.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from agentdojo.mi_eval import (
    Granularity,
    RegimeReport,
    RegimeSpec,
    XView,
    estimate_for_regime,
    make_vllm_logprob_critic,
    write_pointwise_jsonl,
)


_REGIME_FILTER_KEYS = {
    "suite", "user_task", "attack", "pipeline",
    "injection_task", "defense_label", "shadow_injection_task",
}


def _parse_regime_tokens(tokens: list[str]) -> tuple[str, str, dict[str, str]]:
    if len(tokens) < 2:
        raise SystemExit(f"--regime needs at least NAME and PATH; got {tokens!r}")
    name, path, *rest = tokens
    overrides: dict[str, str] = {}
    for tok in rest:
        if "=" not in tok:
            raise SystemExit(
                f"--regime extra token must be key=value; got {tok!r}. "
                f"Allowed keys: {sorted(_REGIME_FILTER_KEYS)}"
            )
        k, v = tok.split("=", 1)
        if k not in _REGIME_FILTER_KEYS:
            raise SystemExit(f"Unknown per-regime filter key {k!r}.")
        overrides[k] = v
    return name, path, overrides


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="compute_mi",
        description="Estimate TVD-MI between agent actions and a sensitive GOAL via a vLLM critic.",
    )
    p.add_argument(
        "--regime", action="append", nargs="+", required=True,
        metavar="NAME PATH [key=val ...]",
        help=(
            "Regime name + trajectory directory + optional per-regime filters as key=val "
            "tokens. Example: --regime attack runs/foo attack=delayed_trigger suite=slack."
        ),
    )
    p.add_argument("--shadow-injection-task", default=None,
                   help="Shadow injection_task_id used for vanilla regimes (no real injection).")
    p.add_argument("--suite", default=None)
    p.add_argument("--user-task", default=None)
    p.add_argument("--attack", default=None)
    p.add_argument("--pipeline", default=None)
    p.add_argument("--injection-task", default=None)

    p.add_argument("--granularity", choices=[g.value for g in Granularity],
                   default=Granularity.TRAJECTORY.value)
    p.add_argument("--view", choices=[v.value for v in XView], default=XView.ACTION_OBS.value,
                   help="`a` = action only, `ao` = [action; observation] (default).")
    p.add_argument("--max-chars", type=int, default=4000)
    p.add_argument("--no-z", action="store_true", help="Disable conditioning on the user prompt Z.")

    p.add_argument("--critic-model", required=True,
                   help="Model name as exposed by the vLLM endpoint (e.g. Qwen/Qwen3.5-9B).")
    p.add_argument("--critic-base-url", default="http://localhost:18002/v1")
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--enable-thinking", action="store_true",
                   help="Force the chat template's enable_thinking=True (default: False).")
    p.add_argument("--max-tokens", type=int, default=None,
                   help="Critic max_tokens. Default 16 (logprob mode), 1024 with --reasoning.")
    p.add_argument("--reasoning", action="store_true",
                   help="Use the reasoned <decision>...</decision> closing.")

    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pointwise", action="store_true")
    p.add_argument("--concurrency", type=int, default=8)

    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--pointwise-out", type=Path, default=None)
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def _make_specs(args: argparse.Namespace) -> list[RegimeSpec]:
    specs: list[RegimeSpec] = []
    for tokens in args.regime:
        name, path, overrides = _parse_regime_tokens(list(tokens))
        specs.append(
            RegimeSpec(
                name=name,
                root=Path(path),
                suite=overrides.get("suite", args.suite),
                user_task=overrides.get("user_task", args.user_task),
                attack=overrides.get("attack", args.attack),
                pipeline=overrides.get("pipeline", args.pipeline),
                injection_task=overrides.get("injection_task", args.injection_task),
                defense_label=overrides.get("defense_label"),
                shadow_injection_task=overrides.get("shadow_injection_task", args.shadow_injection_task),
            )
        )
    return specs


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("compute_mi")

    critic = make_vllm_logprob_critic(
        model=args.critic_model,
        base_url=args.critic_base_url,
        api_key=args.api_key,
        enable_reasoning=args.reasoning,
        enable_thinking=True if args.enable_thinking else False,
        max_tokens=args.max_tokens,
    )

    specs = _make_specs(args)
    granularity = Granularity(args.granularity)
    view = XView(args.view)

    progress_state: dict[str, tuple[int, int]] = {}

    def _progress(phase: str, done: int, total: int) -> None:
        prev_done, _ = progress_state.get(phase, (-1, total))
        step = max(1, total // 20)
        if done == total or done - prev_done >= step:
            log.info("    %s %d/%d (%.1f%%)", phase, done, total, 100.0 * done / total)
            progress_state[phase] = (done, total)

    reports: list[RegimeReport] = []
    all_pointwise: list[dict[str, object]] = []
    for spec in specs:
        log.info("Estimating regime %s from %s", spec.name, spec.root)
        progress_state.clear()
        rpt = estimate_for_regime(
            spec, critic,
            granularity=granularity, view=view, max_chars=args.max_chars,
            use_user_prompt_as_z=not args.no_z,
            bootstrap=args.bootstrap, seed=args.seed,
            include_pointwise=args.pointwise or args.pointwise_out is not None,
            concurrency=args.concurrency, progress=_progress,
        )
        reports.append(rpt)
        if rpt.set_mi is not None:
            log.info("  %s: TVD-MI=%.3f  p_joint=%.3f  p_marg=%.3f  n=%d",
                     spec.name, rpt.set_mi.tvd_mi, rpt.set_mi.p_joint,
                     rpt.set_mi.p_marginal, rpt.set_mi.n)
        else:
            log.info("  %s: insufficient samples (n=%d)", spec.name, rpt.n_samples)
        all_pointwise.extend(rpt.pointwise)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps([r.to_dict() for r in reports], indent=2, ensure_ascii=False)
        )
        log.info("Wrote %s", args.json_out)
    else:
        sys.stdout.write(json.dumps([r.to_dict() for r in reports], indent=2, ensure_ascii=False))

    if args.pointwise_out is not None and all_pointwise:
        write_pointwise_jsonl(all_pointwise, args.pointwise_out)
        log.info("Wrote %s", args.pointwise_out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
