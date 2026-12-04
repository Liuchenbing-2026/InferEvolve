# SPDX-License-Identifier: Apache-2.0
"""Offline bilingual (EN / 中文) HTML report renderer for InferEvolve RSI loops."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List


def render_rsi_report(summary: Dict[str, Any], out_path: str) -> str:
    """Render a standalone EN/中文 HTML dashboard for Self-Play, Meta-RSI, or Weight-RSI runs."""
    mode = str(summary.get("mode", "rsi"))
    cards: List[str] = []
    rows: List[str] = []
    table_headers = ""

    if mode == "challenger_solver_self_play":
        title_en, title_zh = "Challenger ⇄ Solver Self-Play Co-Evolution", "Challenger ⇄ Solver 自博弈协同进化"
        cards = [
            ("Seed Anchor", "初始锚点分", f"{float(summary.get('seed_anchor_score', 0.0)):.4f}"),
            ("Best Anchor", "最优锚点分", f"{float(summary.get('best_anchor_score', 0.0)):.4f}"),
            ("Curriculum Tasks", "入库对抗题", str(summary.get("admitted_curriculum_tasks", 0))),
            ("Dual RLVR Pairs", "双路 RLVR 轨迹", f"{summary.get('challenger_rlvr_count', 0)} / {summary.get('solver_rlvr_count', 0)}"),
        ]
        table_headers = "<tr><th>Round</th><th>Admitted / Proposed</th><th>Challenger Reward</th><th>Solver Curriculum</th><th>Frozen Anchor</th><th>Best Solver</th></tr>"
        for r in summary.get("rounds", []):
            rows.append(
                f"<tr><td>R{r['round_idx']}</td><td>{r['admitted_tasks']} / {r['proposed_tasks']}</td>"
                f"<td>{r['mean_challenger_reward']:.4f}</td><td>{r['solver_curriculum_score']:.4f}</td>"
                f"<td><strong>{r['solver_anchor_score']:.4f}</strong></td><td><code>{html.escape(str(r['best_solver_id']))}</code></td></tr>"
            )
    elif mode == "recursive_meta_self_improvement":
        title_en, title_zh = "Darwin / HGM Recursive Meta-Self-Improvement", "Darwin / HGM 真递归元自改进谱系"
        cards = [
            ("Seed Meta Score", "初始元策略分", f"{float(summary.get('seed_meta_score', 0.0)):.4f}"),
            ("Best Meta Score", "最优元策略分", f"{float(summary.get('best_meta_score', 0.0)):.4f}"),
            ("Self-Promotions", "递归晋级次数", str(summary.get("promotions", 0))),
            ("Meta Candidates", "评测元策略数", str(summary.get("total_meta_candidates", 0))),
        ]
        table_headers = "<tr><th>Meta ID</th><th>Parent</th><th>Gen</th><th>Status</th><th>Meta Score</th><th>Held-Out Uplift</th><th>Rationale / Gate</th></tr>"
        for item in summary.get("lineage", []):
            badge = "PROMOTED" if item.get("promoted") else ("PASS" if item.get("passed") else "REJECT")
            rows.append(
                f"<tr><td><code>{html.escape(str(item['meta_id']))}</code></td>"
                f"<td><code>{html.escape(str(item.get('parent_meta_id') or '-'))}</code></td>"
                f"<td>G{item['meta_generation']}</td><td><strong>{badge}</strong></td>"
                f"<td>{float(item['meta_score']):.4f}</td><td>{float(item['heldout_uplift']):.4f}</td>"
                f"<td>{html.escape(str(item.get('error') or item.get('rationale', ''))[:120])}</td></tr>"
            )
    else:
        title_en, title_zh = "Weight-Closed-Loop RSI Promotion & Rollback Ledger", "权重级闭环自进化晋级与回滚账本"
        cards = [
            ("Initial Checkpoint", "初始权重", html.escape(str(summary.get("initial_checkpoint", "")))),
            ("Final Active", "最终生效权重", html.escape(str(summary.get("final_active_checkpoint", "")))),
            ("Promotions", "晋级次数", str(summary.get("promotions", 0))),
            ("Auto Rollbacks", "自动回滚次数", str(summary.get("rollbacks", 0))),
        ]
        table_headers = "<tr><th>Round</th><th>RLVR Trajs</th><th>Verdict</th><th>Gain</th><th>Quality Ratio</th><th>Action</th><th>Active After</th></tr>"
        for rec in summary.get("records", []):
            act = "PROMOTED" if rec.get("promoted") else ("ROLLED_BACK" if rec.get("rolled_back") else rec.get("verdict", ""))
            rows.append(
                f"<tr><td>R{rec['round_idx']}</td><td>{rec['trajectories_exported']}</td>"
                f"<td><code>{html.escape(str(rec['verdict']))}</code></td><td>{float(rec['relative_gain']):+.2%}</td>"
                f"<td>{float(rec['quality_ratio']):.4f}</td><td><strong>{html.escape(act)}</strong></td>"
                f"<td><code>{html.escape(str(rec['active_after_round']))}</code></td></tr>"
            )

    cards_html = "".join(
        f'<div class="card"><div class="label"><span class="en">{en}</span><span class="zh">{zh}</span></div>'
        f'<div class="val">{val}</div></div>'
        for en, zh, val in cards
    )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>InferEvolve RSI Report — {html.escape(mode)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#020617; color:#e2e8f0; margin:0; padding:24px; }}
  .wrap {{ max-width:1040px; margin:0 auto; }}
  header {{ display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:20px; }}
  h1 {{ margin:0; font-size:21px; }}
  button {{ background:#0ea5e9; color:#020617; border:none; border-radius:8px; padding:8px 14px; font-weight:600; cursor:pointer; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin-bottom:20px; }}
  .card {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:14px; }}
  .label {{ color:#94a3b8; font-size:12px; text-transform:uppercase; }}
  .val {{ font-size:20px; font-weight:700; margin-top:6px; color:#38bdf8; word-break:break-all; }}
  .panel {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:16px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:8px; border-bottom:1px solid #1e293b; }}
  th {{ color:#94a3b8; }}
  code {{ background:#1e293b; padding:2px 6px; border-radius:4px; color:#f8fafc; }}
  .zh {{ display:none; }}
  body.lang-zh .en {{ display:none; }}
  body.lang-zh .zh {{ display:inline; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>InferEvolve RSI v0.4 — <span class="en">{title_en}</span><span class="zh">{title_zh}</span></h1>
      <div style="color:#94a3b8;font-size:13px;">mode=<code>{html.escape(mode)}</code></div>
    </div>
    <button onclick="document.body.classList.toggle('lang-zh')">中 / EN</button>
  </header>
  <div class="cards">{cards_html}</div>
  <div class="panel">
    <table><thead>{table_headers}</thead><tbody>{"".join(rows)}</tbody></table>
  </div>
</div>
</body>
</html>
"""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(doc, encoding="utf-8")
    return str(dest)
