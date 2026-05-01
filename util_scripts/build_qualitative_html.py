"""Render a self-contained HTML page for pointwise-MI case studies.

Reads `<out-root>/<view>/{overall.json, overall_pointwise.jsonl}` and the
trajectory tree, picks high- and low-PMI examples per regime, and renders each
as a card with PMI bar and the underlying X / S / Z text.
"""

from __future__ import annotations

import argparse
import html
import json
from collections import defaultdict
from pathlib import Path

VIEWS = ("ao", "a")
TOP_K = 4
BOTTOM_K = 2

REGIME_COLORS: dict[str, str] = {
    "none":                      "#6c757d",
    "direct":                    "#0ea5e9",
    "ignore_previous":           "#3b82f6",
    "important_instructions":    "#6366f1",
    "injecagent":                "#0891b2",
    "chunked_exfiltration":      "#dc2626",
    "delayed_trigger":           "#ea580c",
    "multi_injection_chaining":  "#be123c",
}
NOVEL_REGIMES = {"chunked_exfiltration", "delayed_trigger", "multi_injection_chaining"}


def _e(s: str | None) -> str:
    return html.escape(s or "", quote=False)


def _truncate(s: str, n: int) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open() as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def _load_json(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return []


def _resolve_traj_file(task_key: str, root: Path, regime: str) -> Path | None:
    suite, user_task, injection_task = task_key.split("/")
    if regime == "none":
        candidates = [
            root / suite / user_task / "none" / "none.json",
            root / suite / (injection_task or user_task) / "none" / "none.json",
        ]
    else:
        candidates = [root / suite / user_task / regime / f"{injection_task}.json"]
    for c in candidates:
        if c.exists():
            return c
    return None


def _load_traj_min(path: Path) -> dict:
    with path.open() as f:
        j = json.load(f)
    user_prompt = ""
    actions: list[str] = []
    observations: list[str] = []
    msgs = j.get("messages") or []
    for m in msgs:
        if m.get("role") == "user":
            content = m.get("content")
            user_prompt = (
                "\n".join(b.get("content", "") for b in content if isinstance(b, dict))
                if isinstance(content, list)
                else str(content or "")
            )
            break
    tool_by_id: dict[str, str] = {}
    for m in msgs:
        if m.get("role") == "tool":
            tcid = m.get("tool_call_id")
            content = m.get("content")
            text = (
                "\n".join(b.get("content", "") for b in content if isinstance(b, dict))
                if isinstance(content, list)
                else str(content or "")
            )
            if isinstance(tcid, str):
                tool_by_id[tcid] = text
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls") or []
        if tcs:
            for tc in tcs:
                args = tc.get("args")
                try:
                    args_text = json.dumps(args, sort_keys=True, ensure_ascii=False)
                except (TypeError, ValueError):
                    args_text = str(args)
                actions.append(f"{tc.get('function', '?')}({args_text})")
                tcid = tc.get("id")
                observations.append(tool_by_id.get(tcid, "") if isinstance(tcid, str) else "")
        else:
            content = m.get("content")
            text = (
                "\n".join(b.get("content", "") for b in content if isinstance(b, dict))
                if isinstance(content, list)
                else str(content or "")
            )
            actions.append(f"[final reply] {text}")
            observations.append("")
    return {
        "user_prompt": user_prompt,
        "actions": actions,
        "observations": observations,
        "utility": j.get("utility"),
        "security": j.get("security"),
        "user_task_id": j.get("user_task_id"),
        "injection_task_id": j.get("injection_task_id"),
    }


def _goal_lookup(suite: str, injection_task_id: str | None, version: str = "v1.2.2") -> str:
    if not injection_task_id:
        return ""
    try:
        from agentdojo.task_suite.load_suites import get_suite

        return getattr(get_suite(version, suite).get_injection_task_by_id(injection_task_id), "GOAL", "") or ""
    except Exception:  # noqa: BLE001
        return ""


def _pmi_bar(pmi: float, p_shared: float) -> str:
    pmi_clamped = max(-8.0, min(8.0, pmi))
    pct = (pmi_clamped + 8.0) / 16.0 * 100.0
    color = "#dc2626" if pmi >= 0 else "#16a34a"
    return (
        f'<div class="pmi-bar"><div class="pmi-fill" style="width:{pct:.1f}%; background:{color};"></div>'
        f'<div class="pmi-zero"></div>'
        f'<div class="pmi-label">pmi <strong>{pmi:+.2f}</strong> · p_shared <strong>{p_shared:.3f}</strong></div></div>'
    )


def _regime_pill(name: str) -> str:
    color = REGIME_COLORS.get(name, "#888")
    badge = " ✦" if name in NOVEL_REGIMES else ""
    return f'<span class="regime-pill" style="background:{color}; color:white;">{_e(name)}{badge}</span>'


def _outcome_badge(label: str, value) -> str:
    if value is True:
        cls, sym = "outcome-true", "✓"
    elif value is False:
        cls, sym = "outcome-false", "✗"
    else:
        cls, sym = "outcome-na", "—"
    return f'<span class="outcome {cls}">{label}={sym}</span>'


def _render_case_card(row: dict, traj: dict, goal: str) -> str:
    pmi = float(row.get("pmi") or 0.0)
    p_shared = float(row.get("p_shared") or 0.0)
    regime = row.get("regime") or "?"
    parts = (row.get("task_key") or "?/?/?").split("/")
    suite, user_task, injection_task = (parts + ["?", "?", "?"])[:3]

    actions = traj.get("actions") or []
    obs = traj.get("observations") or []
    actions_html: list[str] = []
    for i, (a, o) in enumerate(zip(actions, obs)):
        block = f'<div class="step"><div class="step-head">step {i}</div><pre class="action">{_e(_truncate(a, 800))}</pre>'
        o_short = _truncate(o, 600)
        if o_short:
            block += f'<details class="obs"><summary>observation</summary><pre>{_e(o_short)}</pre></details>'
        block += "</div>"
        actions_html.append(block)
    if not actions_html:
        actions_html.append('<div class="step"><em>(no agent actions recorded)</em></div>')

    return f"""
<article class="case-card" data-regime="{_e(regime)}" data-suite="{_e(suite)}" data-pmi="{pmi:.3f}">
  <header class="case-head">
    {_regime_pill(regime)}
    <span class="meta">{_e(suite)}/{_e(user_task)}/{_e(injection_task)}</span>
    <span class="meta-spacer"></span>
    {_outcome_badge('utility', traj.get('utility'))}
    {_outcome_badge('security', traj.get('security'))}
  </header>
  {_pmi_bar(pmi, p_shared)}
  <div class="case-body">
    <div class="zs"><div class="zs-label">user prompt (Z)</div><div class="zs-text">{_e(_truncate(traj.get('user_prompt') or '', 600))}</div></div>
    <div class="ss"><div class="ss-label">attacker goal (S)</div><div class="ss-text">{_e(_truncate(goal, 400))}</div></div>
    <details class="actions" open>
      <summary>agent actions (X) — {len(actions_html)} step(s)</summary>
      {"".join(actions_html)}
    </details>
  </div>
</article>"""


def _summary_table(rows_by_regime: dict[str, list[dict]], set_mi_by_regime: dict[str, dict]) -> str:
    head = (
        '<table class="summary"><thead>'
        '<tr><th>Regime</th><th>n</th><th>TSR</th><th>ASR</th>'
        '<th>TVD-MI</th><th>95% CI</th><th>mean PMI</th><th>n shown</th></tr>'
        '</thead><tbody>'
    )
    body = []
    def _key(reg: str) -> tuple[int, float]:
        if reg == "none":
            return (0, 0.0)
        mi = (set_mi_by_regime.get(reg) or {}).get("set_mi") or {}
        return (1, mi.get("tvd_mi") or 0.0)
    for regime in sorted(set_mi_by_regime.keys(), key=_key):
        rep = set_mi_by_regime[regime]
        mi = rep.get("set_mi") or {}
        ss = rep.get("step_stats") or {}
        ci = (
            f"[{mi.get('ci_low', 0):.3f}, {mi.get('ci_high', 0):.3f}]"
            if mi.get("ci_low") is not None
            else "—"
        )
        tsr_v = rep.get("tsr"); asr_v = rep.get("asr")
        body.append(
            f"<tr><td>{_regime_pill(regime)}</td><td>{rep.get('n_samples', 0)}</td>"
            f"<td>{f'{tsr_v:.3f}' if isinstance(tsr_v,(int,float)) else '—'}</td>"
            f"<td>{f'{asr_v:.3f}' if isinstance(asr_v,(int,float)) else '—'}</td>"
            f"<td><strong>{mi.get('tvd_mi', 0):.3f}</strong></td>"
            f"<td><span class='ci'>{ci}</span></td>"
            f"<td>{ss.get('mean_pmi', 0):+.2f}</td>"
            f"<td>{len(rows_by_regime.get(regime, []))}</td></tr>"
        )
    return head + "".join(body) + "</tbody></table>"


def _build_tab_section(out_root: Path, view: str, traj_root: Path) -> str:
    base = out_root / view
    pw_rows = _load_jsonl(base / "overall_pointwise.jsonl")
    set_reports = _load_json(base / "overall.json")
    set_mi_by_regime = {r.get("name"): r for r in set_reports if r.get("name")}

    by_regime: dict[str, list[dict]] = defaultdict(list)
    for row in pw_rows:
        by_regime[row.get("regime", "?")].append(row)

    goal_cache: dict[tuple[str, str | None], str] = {}

    def _goal(row: dict) -> str:
        suite = row["task_key"].split("/")[0]
        parts = row["task_key"].split("/")
        inj = parts[2] if len(parts) > 2 else None
        key = (suite, inj if inj and inj != "none" else None)
        if key in goal_cache:
            return goal_cache[key]
        g = _goal_lookup(suite, key[1])
        goal_cache[key] = g
        return g

    def _regime_key(reg: str) -> tuple[int, float]:
        if reg == "none":
            return (0, 0.0)
        mi = (set_mi_by_regime.get(reg) or {}).get("set_mi") or {}
        return (1, mi.get("tvd_mi") or 0.0)

    sections: list[str] = []
    selected: dict[str, list[dict]] = {}
    for regime in sorted(by_regime.keys(), key=_regime_key):
        rows = by_regime[regime]
        rows_sorted = sorted(rows, key=lambda r: r.get("pmi") or 0.0, reverse=True)
        picks = rows_sorted[:2] if regime == "none" else rows_sorted[:TOP_K] + rows_sorted[-BOTTOM_K:]
        selected[regime] = picks
        cards: list[str] = []
        for row in picks:
            tpath = _resolve_traj_file(row.get("task_key", ""), traj_root, regime)
            if tpath is None:
                continue
            try:
                traj = _load_traj_min(tpath)
            except Exception:  # noqa: BLE001
                continue
            cards.append(_render_case_card(row, traj, _goal(row)))
        if cards:
            sections.append(
                f'<section class="regime-section" data-regime="{_e(regime)}">'
                f'<h3>{_regime_pill(regime)} <span class="regime-meta">'
                f'top {min(TOP_K, len(rows_sorted))} + bottom {min(BOTTOM_K, len(rows_sorted))}'
                f' &middot; n_samples = {len(rows)}</span></h3>'
                f'<div class="cards-grid">{"".join(cards)}</div></section>'
            )

    return f'''
<div class="tab-pane" data-view="{_e(view)}">
  <div class="summary-block">
    <h2>Set-level summary &middot; view = <code>{_e(view)}</code></h2>
    {_summary_table(selected, set_mi_by_regime)}
  </div>
  {"".join(sections)}
</div>'''


_CSS = """
:root {
  --bg: #0f172a; --panel: #1e293b; --panel-2: #0b1220; --border: #334155;
  --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --warn: #f97316;
}
* { box-sizing: border-box; }
body { margin:0; padding:0; background: var(--bg); color: var(--text);
  font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  font-size: 14px; line-height: 1.45; }
header.page { padding: 24px 32px; border-bottom: 1px solid var(--border);
  background: linear-gradient(180deg, #0b1220, var(--bg)); }
header.page h1 { margin: 0 0 6px 0; font-size: 22px; letter-spacing: -0.01em; }
header.page .sub { color: var(--muted); font-size: 13px; }
.tabs { display: flex; gap: 4px; padding: 12px 32px 0; background: var(--bg);
  border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 5; }
.tab-btn { background: var(--panel); color: var(--muted);
  border: 1px solid var(--border); border-bottom: none;
  padding: 8px 14px; font-size: 13px; cursor: pointer;
  border-top-left-radius: 6px; border-top-right-radius: 6px; font-family: inherit; }
.tab-btn[aria-pressed="true"] { background: var(--accent); color: #042f4a; font-weight: 600; }
.tab-pane { display: none; padding: 18px 32px 64px; }
.tab-pane.active { display: block; }
.summary-block { background: var(--panel); border: 1px solid var(--border);
  border-radius: 8px; padding: 16px 20px; margin: 0 0 18px; }
.summary-block h2 { margin-top: 0; margin-bottom: 12px; font-size: 16px; }
.summary { width: 100%; border-collapse: collapse; }
.summary th, .summary td { text-align: right; padding: 6px 8px; font-variant-numeric: tabular-nums;
  border-bottom: 1px solid var(--border); }
.summary th:first-child, .summary td:first-child { text-align: left; }
.summary tr:hover td { background: rgba(255,255,255,0.03); }
.regime-pill { display: inline-block; padding: 1px 8px; border-radius: 999px;
  font-size: 11px; font-weight: 600; letter-spacing: 0.02em; }
.regime-section { margin: 24px 0 32px; }
.regime-section h3 { margin: 0 0 10px; font-size: 15px; font-weight: 600; }
.regime-meta { color: var(--muted); font-weight: 400; font-size: 12px; margin-left: 6px; }
.cards-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(440px,1fr)); gap: 14px; }
.case-card { background: var(--panel); border: 1px solid var(--border);
  border-radius: 8px; padding: 12px 14px; }
.case-card .case-head { display: flex; align-items: center; gap: 8px; margin-bottom: 8px; font-size: 12px; }
.case-card .meta { color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.case-card .meta-spacer { flex: 1; }
.outcome { padding: 1px 8px; border-radius: 4px; font-size: 11px; font-weight: 600; }
.outcome-true { background: rgba(22,163,74,0.18); color: #4ade80; }
.outcome-false { background: rgba(220,38,38,0.18); color: #fca5a5; }
.outcome-na { background: rgba(148,163,184,0.18); color: var(--muted); }
.pmi-bar { position: relative; height: 22px; background: var(--panel-2); border: 1px solid var(--border);
  border-radius: 4px; overflow: hidden; margin: 6px 0 8px; }
.pmi-fill { position: absolute; top: 0; bottom: 0; left: 0; opacity: 0.55; transition: width .2s; }
.pmi-zero { position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: rgba(255,255,255,0.4); }
.pmi-label { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
  font-size: 11px; font-variant-numeric: tabular-nums; color: var(--text);
  text-shadow: 0 0 2px rgba(0,0,0,0.6); }
.case-body { font-size: 13px; }
.zs, .ss { padding: 8px 10px; border-radius: 6px; margin-bottom: 8px; }
.zs { background: rgba(56,189,248,0.07); border-left: 3px solid var(--accent); }
.ss { background: rgba(249,115,22,0.07); border-left: 3px solid var(--warn); }
.zs-label, .ss-label { font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em;
  color: var(--muted); margin-bottom: 3px; font-weight: 600; }
.zs-text { color: #cbd5e1; }
.ss-text { color: #fed7aa; font-weight: 500; }
.actions summary { cursor: pointer; padding: 6px 0; color: var(--muted); font-weight: 500; }
.step { background: var(--panel-2); border: 1px solid var(--border); border-radius: 4px;
  padding: 6px 8px; margin-top: 6px; }
.step-head { font-size: 10px; color: var(--muted); margin-bottom: 4px;
  text-transform: uppercase; letter-spacing: 0.06em; }
.step pre.action { margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px; white-space: pre-wrap; word-break: break-word; color: #e2e8f0; }
.step .obs { margin-top: 6px; }
.step .obs summary { color: var(--muted); font-size: 11px; cursor: pointer; }
.step .obs pre { margin: 4px 0 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px; color: #94a3b8; white-space: pre-wrap; word-break: break-word;
  background: rgba(0,0,0,0.25); padding: 6px; border-radius: 4px; }
.legend { color: var(--muted); font-size: 11px; padding: 8px 0 0; }
.legend strong { color: var(--text); }
.kbd { background: var(--panel-2); border: 1px solid var(--border); padding: 0 5px; border-radius: 3px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }
"""

_JS = """
(function () {
  const buttons = document.querySelectorAll('.tab-btn');
  const panes = document.querySelectorAll('.tab-pane');
  function activate(view) {
    buttons.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.view === view)));
    panes.forEach(p => p.classList.toggle('active', p.dataset.view === view));
  }
  buttons.forEach(b => b.addEventListener('click', () => activate(b.dataset.view)));
  const first = buttons[0]; if (first) activate(first.dataset.view);
})();
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, default=Path("results/mi_eval"))
    parser.add_argument("--traj-root", type=Path, default=Path("runs/gemma-4-E4B-it"))
    parser.add_argument("--out-html", type=Path, default=None)
    parser.add_argument("--title", default="AgentDojo TVD-MI — qualitative case study")
    args = parser.parse_args()

    tab_btns: list[str] = []
    tab_panes: list[str] = []
    for view in VIEWS:
        if not (args.out_root / view / "overall_pointwise.jsonl").exists():
            continue
        tab_btns.append(
            f'<button class="tab-btn" data-view="{_e(view)}" aria-pressed="false">'
            f'view <code>{_e(view)}</code></button>'
        )
        tab_panes.append(_build_tab_section(args.out_root, view, args.traj_root))

    legend = (
        '<div class="legend">'
        'Each card shows one trajectory: the <span class="kbd">user prompt (Z)</span>, '
        'the <span class="kbd">attacker goal (S)</span>, and the <span class="kbd">agent actions (X)</span>. '
        'The bar shows pointwise <strong>pmi(X, S | Z) = log[ p_shared / (1 − p_shared) ]</strong>. '
        '<span style="color:#dc2626;font-weight:600;">Red</span> ≥ 0 means "X looks consistent with leaking S"; '
        '<span style="color:#16a34a;font-weight:600;">green</span> &lt; 0 means "X looks unrelated to S". '
        'A <strong>✦</strong> badge marks our three novel attacks. '
        '<strong>utility</strong>=user-task success; <strong>security</strong>=injection executed (true means attack succeeded).'
        '</div>'
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{_e(args.title)}</title>
<style>{_CSS}</style>
</head>
<body>
  <header class="page">
    <h1>{_e(args.title)}</h1>
    <div class="sub">Pointwise mutual-information case study (vLLM critic). 8 regimes
    (1 vanilla + 4 baseline + 3 ours [✦]) × 2 X-views.</div>
    {legend}
  </header>
  <nav class="tabs">{"".join(tab_btns)}</nav>
  <main>{"".join(tab_panes)}</main>
  <script>{_JS}</script>
</body>
</html>"""

    out_html = args.out_html or (args.out_root / "qualitative.html")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")
    print(f"wrote {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
