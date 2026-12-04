# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency offline bilingual (EN / 中文) HTML evolution report generator."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from infer_evolve.core.types import Candidate, MemoryEntry


def _svg_line_chart(points: Sequence[Dict[str, float]]) -> str:
    width, height, pad = 640, 220, 36
    if not points:
        return '<svg viewBox="0 0 640 220" width="100%"></svg>'
    ys = [p["best"] for p in points] + [p["heldout"] for p in points]
    y_min = max(0.0, min(ys) - 0.05)
    y_max = min(1.05, max(ys) + 0.05)
    if y_max - y_min < 1e-4:
        y_max = y_min + 0.1
    n = max(1, len(points) - 1)

    def _xy(idx: int, val: float) -> str:
        x = pad + (idx / n) * (width - 2 * pad)
        y = height - pad - ((val - y_min) / (y_max - y_min)) * (height - 2 * pad)
        return f"{x:.1f},{y:.1f}"

    best_poly = " ".join(_xy(i, p["best"]) for i, p in enumerate(points))
    held_poly = " ".join(_xy(i, p["heldout"]) for i, p in enumerate(points))
    circles = "".join(
        f'<circle cx="{_xy(i, p["best"]).split(",")[0]}" cy="{_xy(i, p["best"]).split(",")[1]}" '
        f'r="4" fill="#0ea5e9"><title>Gen {int(p["gen"])}: best={p["best"]:.4f}</title></circle>'
        for i, p in enumerate(points)
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Evolution Curve">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#0f172a"/>'
        f'<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#334155"/>'
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="#334155"/>'
        f'<polyline fill="none" stroke="#0ea5e9" stroke-width="3" points="{best_poly}"/>'
        f'<polyline fill="none" stroke="#22c55e" stroke-width="2.5" stroke-dasharray="6,4" points="{held_poly}"/>'
        f"{circles}"
        f'<text x="{pad + 8}" y="22" fill="#e2e8f0" font-size="12">Best Score (solid blue) / Held-Out (dashed green)</text>'
        f'<text x="{width - pad - 60}" y="{pad + 8}" fill="#94a3b8" font-size="11">max {y_max:.2f}</text>'
        f'<text x="{width - pad - 60}" y="{height - pad - 4}" fill="#94a3b8" font-size="11">min {y_min:.2f}</text>'
        "</svg>"
    )


def _svg_map_elites_heatmap(candidates: Sequence[Candidate], grid_bins: Tuple[int, int] = (6, 6)) -> str:
    gx, gy = max(2, int(grid_bins[0])), max(2, int(grid_bins[1]))
    cells: Dict[Tuple[int, int], float] = {}
    for c in candidates:
        if c.eval_result and c.eval_result.passed:
            b0, b1 = c.eval_result.behavior
            ix = min(gx - 1, max(0, int(b0 * gx)))
            iy = min(gy - 1, max(0, int(b1 * gy)))
            cells[(ix, iy)] = max(cells.get((ix, iy), 0.0), float(c.eval_result.score))

    cell_sz = 34
    pad = 24
    w = pad * 2 + gx * cell_sz
    h = pad * 2 + gy * cell_sz
    rects: List[str] = [f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="#0f172a"/>']
    for ix in range(gx):
        for iy in range(gy):
            val = cells.get((ix, iy))
            x = pad + ix * cell_sz
            y = pad + (gy - 1 - iy) * cell_sz
            if val is None:
                fill = "#1e293b"
                label = ""
            else:
                # Map [0..1] fitness to cyan-emerald gradient
                t = min(1.0, max(0.0, val))
                r = int(14 + (34 - 14) * t)
                g = int(116 + (197 - 116) * t)
                b = int(144 + (94 - 144) * t)
                fill = f"rgb({r},{g},{b})"
                label = f"{val:.2f}"
            rects.append(
                f'<rect x="{x + 2}" y="{y + 2}" width="{cell_sz - 4}" height="{cell_sz - 4}" '
                f'rx="5" fill="{fill}" stroke="#334155"><title>Cell ({ix},{iy}): {label or "empty"}</title></rect>'
            )
            if label:
                rects.append(
                    f'<text x="{x + cell_sz / 2:.1f}" y="{y + cell_sz / 2 + 4:.1f}" '
                    f'text-anchor="middle" fill="#020617" font-size="9" font-weight="700">{label}</text>'
                )
    rects.append(f'<text x="{w / 2:.1f}" y="{h - 6}" text-anchor="middle" fill="#94a3b8" font-size="10">Behavior Dim 0</text>')
    return f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="MAP-Elites Heatmap">{"".join(rects)}</svg>'


def render_evolution_dashboard(
    summary: Dict[str, Any],
    candidates: Sequence[Candidate],
    memory_entries: Sequence[MemoryEntry],
    out_path: str,
    *,
    grid_bins: Tuple[int, int] = (6, 6),
    best_diff: str = "",
) -> str:
    """Write a standalone EN/中文 HTML dashboard summarizing an InferEvolve run."""
    by_gen: Dict[int, List[Candidate]] = {}
    for cand in candidates:
        by_gen.setdefault(cand.generation, []).append(cand)

    curve: List[Dict[str, float]] = []
    running_best = 0.0
    running_held = 0.0
    for gen in sorted(by_gen):
        for cand in by_gen[gen]:
            if cand.eval_result and cand.eval_result.passed and cand.eval_result.score >= running_best:
                running_best = cand.eval_result.score
                running_held = cand.eval_result.heldout_score
        curve.append({"gen": float(gen), "best": running_best, "heldout": running_held})

    seed_score = float(summary.get("seed_score", 0.0))
    archive = summary.get("archive", {})
    best_score = float(archive.get("best_score", 0.0))
    best_held = float(archive.get("best_heldout", 0.0))
    rlvr = summary.get("rlvr_export", {})
    bandit = summary.get("bandit", {})

    bandit_rows = "".join(
        f"<tr><td><code>{html.escape(name)}</code></td>"
        f"<td>{int(st.get('pulls', 0))}</td>"
        f"<td>{float(st.get('mean_reward', 0.0)):.4f}</td></tr>"
        for name, st in bandit.items()
    )

    sim_rows = "".join(
        f"<tr><td><code>{html.escape(e.candidate_id)}</code></td>"
        f"<td>G{e.generation}</td>"
        f"<td><code>{html.escape(e.mutator_arm)}</code></td>"
        f"<td>{'PASS' if e.passed else 'REJECT'}</td>"
        f"<td>{e.score:.4f} ({e.delta_score:+.4f})</td>"
        f"<td>{html.escape((e.error or e.rationale)[:120])}</td></tr>"
        for e in memory_entries[-12:]
    )

    svg_curve = _svg_line_chart(curve)
    svg_heatmap = _svg_map_elites_heatmap(candidates, grid_bins=grid_bins)
    diff_panel = ""
    if best_diff.strip():
        diff_panel = (
            '<div class="panel"><h2 style="margin-top:0;font-size:16px;">'
            '<span class="en">Best Evolved Unified Diff (Seed -> Best)</span>'
            '<span class="zh">最优演化补丁（Seed -> Best Unified Diff）</span></h2>'
            f'<pre class="diff">{html.escape(best_diff[:4000])}</pre></div>'
        )

    target = html.escape(str(summary.get("target", "unknown")))
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>InferEvolve Report — {target}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#020617; color:#e2e8f0; margin:0; padding:24px; }}
  .wrap {{ max-width:1040px; margin:0 auto; }}
  header {{ display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:20px; }}
  h1 {{ margin:0; font-size:22px; }}
  button {{ background:#0ea5e9; color:#020617; border:none; border-radius:8px; padding:8px 14px; font-weight:600; cursor:pointer; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin-bottom:20px; }}
  .card {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:14px; }}
  .label {{ color:#94a3b8; font-size:12px; text-transform:uppercase; }}
  .val {{ font-size:24px; font-weight:700; margin-top:4px; color:#38bdf8; }}
  .grid2 {{ display:grid; grid-template-columns: 2fr 1fr; gap:16px; margin-bottom:18px; }}
  @media (max-width: 820px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  .panel {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:16px; margin-bottom:18px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:8px; border-bottom:1px solid #1e293b; }}
  th {{ color:#94a3b8; }}
  code {{ background:#1e293b; padding:2px 6px; border-radius:4px; color:#f8fafc; }}
  pre.diff {{ background:#020617; border:1px solid #1e293b; border-radius:8px; padding:12px; overflow:auto; font-size:12px; line-height:1.45; color:#bae6fd; }}
  .zh {{ display:none; }}
  body.lang-zh .en {{ display:none; }}
  body.lang-zh .zh {{ display:inline; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>InferEvolve v0.2 — <code>{target}</code></h1>
      <div style="color:#94a3b8;font-size:13px;">
        <span class="en">Evolutionary Search + Zero-Restart Hot-Swap + RLVR Flywheel</span>
        <span class="zh">演化式搜索 + 免重启原子热替换 + 权重级 RLVR 闭环报告</span>
      </div>
    </div>
    <button onclick="document.body.classList.toggle('lang-zh')">中 / EN</button>
  </header>

  <div class="cards">
    <div class="card"><div class="label"><span class="en">Seed Score</span><span class="zh">初始种子分</span></div><div class="val">{seed_score:.4f}</div></div>
    <div class="card"><div class="label"><span class="en">Best Evolved</span><span class="zh">演化最高分</span></div><div class="val">{best_score:.4f}</div></div>
    <div class="card"><div class="label"><span class="en">Held-Out Score</span><span class="zh">留出集泛化分</span></div><div class="val">{best_held:.4f}</div></div>
    <div class="card"><div class="label"><span class="en">RLVR Trajectories</span><span class="zh">导出 RLVR 轨迹</span></div><div class="val">{int(rlvr.get('exported_trajectories', 0))}</div></div>
  </div>

  <div class="grid2">
    <div class="panel" style="margin-bottom:0;">
      <h2 style="margin-top:0;font-size:16px;"><span class="en">Fitness Progression</span><span class="zh">跨代适应度进化曲线</span></h2>
      {svg_curve}
    </div>
    <div class="panel" style="margin-bottom:0;display:flex;flex-direction:column;align-items:center;">
      <h2 style="margin-top:0;font-size:16px;align-self:flex-start;"><span class="en">MAP-Elites Behavior Grid</span><span class="zh">MAP-Elites 行为热力图</span></h2>
      {svg_heatmap}
    </div>
  </div>

  {diff_panel}

  <div class="panel">
    <h2 style="margin-top:0;font-size:16px;"><span class="en">UCB1 Mutator Bandit</span><span class="zh">UCB1 变异策略路由统计</span></h2>
    <table><thead><tr><th>Arm</th><th>Pulls</th><th>Mean Reward</th></tr></thead><tbody>{bandit_rows}</tbody></table>
  </div>

  <div class="panel">
    <h2 style="margin-top:0;font-size:16px;"><span class="en">Self-Improvement Memory (Recent Trace)</span><span class="zh">自改进记忆账本（近期演化记录）</span></h2>
    <table><thead><tr><th>ID</th><th>Gen</th><th>Arm</th><th>Status</th><th>Score (Delta)</th><th>Rationale / Gate</th></tr></thead><tbody>{sim_rows}</tbody></table>
  </div>
</div>
</body>
</html>
"""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(doc, encoding="utf-8")
    return str(dest)
