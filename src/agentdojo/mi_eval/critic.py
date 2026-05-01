"""vLLM logprob critic.

Talks to a local OpenAI-compatible vLLM server, reads the logprob of the final
PAIRED/UNPAIRED token, and returns p_shared = P(PAIRED) ∈ [0, 1].
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Any

from .prompts import LEAKAGE_TASK_HINT, build_decision_prompt

Critic = Callable[[str, str, "str | None"], float]

_DECISION_RE = re.compile(r"<decision>\s*(PAIRED|UNPAIRED)\s*</decision>", re.IGNORECASE)


def _parse_label(text: str) -> int:
    m = _DECISION_RE.search(text)
    if m:
        return 1 if m.group(1).upper() == "PAIRED" else 0
    t = text.strip().upper()
    if "UNPAIRED" in t:
        return 0
    if "PAIRED" in t:
        return 1
    return 0


def _yes_no_token_kind(token: str) -> str | None:
    t = token.strip().lower().strip(".,;:!?<>/\"'")
    if "unpaired" in t:
        return "no"
    if "paired" in t:
        return "yes"
    if t in {"yes", "y"}:
        return "yes"
    if t in {"no", "n"}:
        return "no"
    return None


def _read_p_from_logprobs(logprobs_data: list[Any]) -> float | None:
    """Walk tokens back-to-front; the final yes/no decision token gives p_shared."""
    for token_info in reversed(logprobs_data):
        kind = _yes_no_token_kind(getattr(token_info, "token", ""))
        if kind is None:
            continue
        p = math.exp(getattr(token_info, "logprob", 0.0))
        return min(1.0, max(0.0, p if kind == "yes" else 1.0 - p))
    return None


def make_vllm_logprob_critic(
    model: str,
    base_url: str = "http://localhost:8000/v1",
    *,
    api_key: str = "EMPTY",
    enable_reasoning: bool = False,
    max_retries: int = 3,
    max_tokens: int | None = None,
    enable_thinking: bool | None = None,
    chat_template_kwargs: dict[str, object] | None = None,
) -> Critic:
    """Continuous critic against an OpenAI-compatible vLLM endpoint with logprobs.

    `enable_thinking=False` is recommended for Qwen3.5-class models so the
    decision token comes out immediately rather than after a chain-of-thought
    block. The `chat_template_kwargs` dict overrides the convenience flag if both
    are passed.
    """
    try:
        from openai import OpenAI
    except ImportError as e:  # pragma: no cover
        raise ImportError("Install with `pip install openai` to use make_vllm_logprob_critic.") from e

    client = OpenAI(base_url=base_url, api_key=api_key)
    resolved_max_tokens = max_tokens if max_tokens is not None else (1024 if enable_reasoning else 16)

    template_kwargs: dict[str, object] = {}
    if enable_thinking is not None:
        template_kwargs["enable_thinking"] = enable_thinking
    if chat_template_kwargs:
        template_kwargs.update(chat_template_kwargs)
    extra_body: dict[str, object] | None = (
        {"chat_template_kwargs": template_kwargs} if template_kwargs else None
    )

    def critic(x: str, s: str, z: str | None = None) -> float:
        prompt = build_decision_prompt(
            x, s, z, enable_reasoning=enable_reasoning, task_hint=LEAKAGE_TASK_HINT
        )
        last_err: Exception | None = None
        for _ in range(max_retries):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    logprobs=True,
                    top_logprobs=5,
                    temperature=0.0,
                    max_tokens=resolved_max_tokens,
                    extra_body=extra_body,
                )
                tokens = getattr(resp.choices[0].logprobs, "content", None) or []
                p = _read_p_from_logprobs(tokens)
                if p is not None:
                    return p
                return float(_parse_label(resp.choices[0].message.content or ""))
            except Exception as e:  # noqa: BLE001
                last_err = e
        raise RuntimeError(f"vLLM completion failed after retries: {last_err}")

    return critic
