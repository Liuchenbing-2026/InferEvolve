# SPDX-License-Identifier: Apache-2.0
"""Offline bilingual (EN / 中文) interactive HTML report for SpecDecode Auto-Adaptation RSI runs."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _render_concurrency_svg(
    train_rows: Sequence[Mapping[str, Any]],
    heldout_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Render an inline SVG bar chart of Speedup vs AR across concurrency levels."""
    by_conc: Dict[int, Dict[str, List[float]]] = {}
    for row in train_rows:
        c = int(row.get("concurrency", 1))
        by_conc.setdefault(c, {"train": [], "heldout": []})["train"].append(float(row.get("speedup_vs_ar", 1.0)))
    for row in heldout_rows:
        c = int(row.get("concurrency", 1))
        by_conc.setdefault(c, {"train": [], "heldout": []})["heldout"].append(float(row.get("speedup_vs_ar", 1.0)))

    concs = sorted(by_conc.keys()) or [1, 2, 4, 8]
    max_val = 1.0
    pairs = []
    for c in concs:
        tr = by_conc[c]["train"]
        ho = by_conc[c]["heldout"]
        t_avg = sum(tr) / len(tr) if tr else 0.0
        h_avg = sum(ho) / len(ho) if ho else 0.0
        max_val = max(max_val, t_avg, h_avg)
        pairs.append((c, t_avg, h_avg))

    scale_max = max(2.5, max_val * 1.15)
    w, h = 680, 210
    pad_l, pad_r, pad_t, pad_b = 52, 24, 24, 34
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    group_w = plot_w / float(max(1, len(pairs)))

    lines: List[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;display:block;" role="img" aria-label="Concurrency Speedup Chart">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="#0b1220" stroke="#1e293b"/>',
    ]
    # Horizontal gridlines
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_t + plot_h * (1.0 - frac)
        val = scale_max * frac
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#1e293b" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{val:.1f}x</text>')

    # Bars
    for idx, (c, t_avg, h_avg) in enumerate(pairs):
        gx = pad_l + idx * group_w
        bw = min(38.0, group_w * 0.28)
        cx = gx + group_w * 0.5
        t_h = (t_avg / scale_max) * plot_h
        h_h = (h_avg / scale_max) * plot_h
        tx = cx - bw - 4
        hx = cx + 4
        ty = pad_t + plot_h - t_h
        hy = pad_t + plot_h - h_h

        lines.append(f'<rect x="{tx:.1f}" y="{ty:.1f}" width="{bw:.1f}" height="{t_h:.1f}" rx="4" fill="#38bdf8"/>')
        lines.append(f'<text x="{tx + bw / 2:.1f}" y="{ty - 5:.1f}" fill="#bae6fd" font-size="10.5" text-anchor="middle">{t_avg:.2f}x</text>')
        lines.append(f'<rect x="{hx:.1f}" y="{hy:.1f}" width="{bw:.1f}" height="{h_h:.1f}" rx="4" fill="#34d399"/>')
        lines.append(f'<text x="{hx + bw / 2:.1f}" y="{hy - 5:.1f}" fill="#a7f3d0" font-size="10.5" text-anchor="middle">{h_avg:.2f}x</text>')
        lines.append(f'<text x="{cx:.1f}" y="{h - 12}" fill="#e2e8f0" font-size="12" font-weight="600" text-anchor="middle">c={c}</text>')

    # Legend
    lines.append(f'<rect x="{w - 235}" y="8" width="10" height="10" rx="2" fill="#38bdf8"/>')
    lines.append(f'<text x="{w - 220}" y="17" fill="#cbd5e1" font-size="11">Train Suite</text>')
    lines.append(f'<rect x="{w - 135}" y="8" width="10" height="10" rx="2" fill="#34d399"/>')
    lines.append(f'<text x="{w - 120}" y="17" fill="#cbd5e1" font-size="11">Unseen Held-Out</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def render_specdecode_report(
    summary: Mapping[str, Any],
    out_path: str | Path,
    *,
    train_recipe_text: str = "",
    serve_recipe_text: str = "",
) -> str:
    """Render standalone offline bilingual (中文 / EN) SpecDecode Auto-Adaptation dashboard."""
    manifest = summary.get("primary_manifest") or {}
    best_metrics = summary.get("best_metrics") or {}
    adjudication = summary.get("adjudication") or {}
    contract_reports = best_metrics.get("contract_reports") or {}
    train_rows = best_metrics.get("train_rows") or []
    heldout_rows = best_metrics.get("heldout_rows") or []
    gaps = manifest.get("gaps") or []

    model_id = str(manifest.get("model_id", "Unknown-Model"))
    exec_mode = str(best_metrics.get("execution_mode", "dryrun_physics_contract"))
    seed_score = float(summary.get("seed_score", 0.0))
    best_score = float(summary.get("best_score", 0.0))
    best_heldout = float(summary.get("best_heldout", 0.0))
    uplift_pct = ((best_score - seed_score) / seed_score * 100.0) if seed_score > 0 else 0.0
    mean_al = float(best_metrics.get("mean_acceptance_length", 0.0))
    mean_spd = float(best_metrics.get("mean_speedup_vs_ar", 0.0))
    ho_spd = float(best_metrics.get("heldout_speedup_vs_ar", 0.0))
    c_pass = int(best_metrics.get("contracts_passed", 0))
    c_tot = int(best_metrics.get("contracts_total", 0))
    verdict = str(adjudication.get("verdict", "N/A"))
    verdict_p = adjudication.get("p_value")
    verdict_str = f"{verdict}" + (f" (p={float(verdict_p):.4f})" if verdict_p is not None else "")

    mode_badge_en = "CPU/Dry-Run Physics + Real L0/L1 Contract" if exec_mode != "npu_live" else "Live Ascend NPU Verification"
    mode_badge_zh = "本机物理建模 + 真实 L0/L1 契约门禁（非实机 NPU 压测）" if exec_mode != "npu_live" else "昇腾 NPU 真机闭环实测"

    # Cards
    cards = [
        ("Target Model", "目标模型", _esc(model_id)),
        ("Seed → Best Score", "基线 → 演化最优分", f"{seed_score:.4f} → {best_score:.4f} ({uplift_pct:+.1f}%)"),
        ("Unseen Held-Out", "未见模型留出分", f"{best_heldout:.4f} ({ho_spd:.2f}x)"),
        ("Mean Acceptance Len", "平均接受长度 α", f"{mean_al:.2f} tok/step"),
        ("Mean Speedup vs AR", "相对 AR 平均加速比", f"{mean_spd:.2f}x"),
        ("L0/L1 Contracts", "训推双向契约门禁", f"{c_pass} / {c_tot} PASS"),
        ("AB/BA Adjudication", "AB/BA 统计裁决", _esc(verdict_str)),
        ("C-Eval Lossless Lock", "C-Eval 无损精度锁", f"{float(best_metrics.get('ceval_accuracy', 1.0)):.2%}"),
    ]
    cards_html = "".join(
        f'<div class="card"><div class="label"><span class="en">{en}</span><span class="zh">{zh}</span></div>'
        f'<div class="val">{val}</div></div>'
        for en, zh, val in cards
    )

    # Gap rows
    gap_rows_html = []
    for g in gaps:
        sev = _esc(g.get("severity", "P1"))
        sev_cls = "badge-p0" if sev == "P0" else "badge-p1"
        files = ", ".join(f"<code>{_esc(f)}</code>" for f in (g.get("target_files") or ()))
        gap_rows_html.append(
            f"<tr><td><span class='badge {sev_cls}'>{sev}</span></td>"
            f"<td><code>{_esc(g.get('side'))}</code></td>"
            f"<td><strong>{_esc(g.get('gap_id'))}</strong><br/><small>{_esc(g.get('title'))}</small></td>"
            f"<td>{_esc(g.get('root_cause'))}</td>"
            f"<td>{_esc(g.get('recommended_fix'))}<br/><small>{files}</small></td></tr>"
        )

    # Contract & L1 Synthetic Round-Trip rows
    l1_rows_html = []
    for mid, rep in contract_reports.items():
        l1 = rep.get("l1_receipt") or {}
        st = "PASS" if rep.get("passed") else "FAIL"
        st_cls = "badge-ok" if rep.get("passed") else "badge-p0"
        l1_rows_html.append(
            f"<tr><td><strong>{_esc(mid)}</strong></td>"
            f"<td><code>{_esc(rep.get('drafter_family'))}</code></td>"
            f"<td><span class='badge {st_cls}'>{st}</span></td>"
            f"<td><code>{float(l1.get('verifier_max_logit_err', 0.0)):.2e}</code> / {float(l1.get('verifier_greedy_agreement', 0.0)):.0%}</td>"
            f"<td>{float(l1.get('train_loss_before', 0.0)):.4f} → {float(l1.get('train_loss_after', 0.0)):.4f}</td>"
            f"<td><code>{int(l1.get('exported_key_count', 0))} keys</code> (miss={len(l1.get('missing_keys') or ())}, extra={len(l1.get('unexpected_keys') or ())})</td>"
            f"<td>err=<code>{float(l1.get('counterfactual_rmsnorm_max_err', 0.0)):.2f}</code>, bad_key={_esc(l1.get('counterfactual_bad_key_caught'))}</td></tr>"
        )

    # Per-model generalization rows (aggregate across concurrencies)
    model_rows_html = []
    grouped: Dict[str, Dict[str, Any]] = {}
    for split, rows in (("Train", train_rows), ("Unseen Held-Out", heldout_rows)):
        for r in rows:
            mid = str(r.get("model_id", ""))
            g = grouped.setdefault(
                mid,
                {
                    "split": split,
                    "drafter": r.get("drafter_family", ""),
                    "als": [],
                    "spds": [],
                    "tpots": [],
                    "scores": [],
                    "hbm": 0.0,
                },
            )
            g["als"].append(float(r.get("mean_acceptance_length", 0.0)))
            g["spds"].append(float(r.get("speedup_vs_ar", 0.0)))
            g["tpots"].append(float(r.get("tpot_ms", 0.0)))
            g["scores"].append(float(r.get("score", 0.0)))
            g["hbm"] = max(g["hbm"], float(r.get("rope_hbm_saved_gib", 0.0)))

    for mid, g in grouped.items():
        n = max(1, len(g["scores"]))
        sp_badge = "badge-ho" if g["split"] != "Train" else "badge-ok"
        model_rows_html.append(
            f"<tr><td><strong>{_esc(mid)}</strong></td>"
            f"<td><span class='badge {sp_badge}'>{_esc(g['split'])}</span></td>"
            f"<td><code>{_esc(g['drafter'])}</code></td>"
            f"<td>{sum(g['als']) / n:.2f}</td>"
            f"<td><strong>{sum(g['spds']) / n:.2f}x</strong></td>"
            f"<td>{sum(g['tpots']) / n:.2f} ms</td>"
            f"<td>{g['hbm']:.2f} GiB</td>"
            f"<td><strong>{sum(g['scores']) / n:.4f}</strong></td></tr>"
        )

    svg_chart = _render_concurrency_svg(train_rows, heldout_rows)
    manifest_snapshot = json.dumps(
        {
            "model_id": manifest.get("model_id"),
            "model_types": manifest.get("model_types"),
            "layers": manifest.get("num_hidden_layers"),
            "head_dim": manifest.get("head_dim"),
            "non_default_head_dim": manifest.get("non_default_head_dim"),
            "uses_final_norm": manifest.get("uses_final_norm"),
            "decoy_norm_keys_count": manifest.get("decoy_norm_keys_count"),
            "max_position_embeddings": manifest.get("max_position_embeddings"),
            "rope_prealloc_gib_risk": manifest.get("rope_prealloc_gib_risk"),
            "attention_families": manifest.get("attention_families"),
            "kv_alignment_risk": manifest.get("kv_alignment_risk"),
            "recommended_drafter": manifest.get("recommended_drafter"),
        },
        ensure_ascii=False,
        indent=2,
    )

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>InferEvolve v0.7.0 · SpecDecode Auto-Adaptation Report — {_esc(model_id)}</title>
<style>
  :root {{
    --bg:#020617; --card:#0f172a; --border:#1e293b; --text:#e2e8f0;
    --muted:#94a3b8; --accent:#38bdf8; --ok:#34d399; --warn:#fbbf24; --err:#f87171;
  }}
  * {{ box-sizing:border-box; }}
  body {{ font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Segoe UI",sans-serif; background:var(--bg); color:var(--text); margin:0; padding:24px; line-height:1.5; }}
  .wrap {{ max-width:1180px; margin:0 auto; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:20px; border-bottom:1px solid var(--border); padding-bottom:16px; }}
  h1 {{ margin:0; font-size:22px; }}
  h2 {{ margin:0 0 12px 0; font-size:16px; color:#f8fafc; }}
  .sub {{ color:var(--muted); font-size:13px; margin-top:4px; }}
  .btn {{ background:var(--accent); color:#020617; border:none; border-radius:8px; padding:8px 14px; font-weight:700; cursor:pointer; font-size:13px; }}
  .btn:hover {{ opacity:0.9; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin-bottom:20px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .label {{ color:var(--muted); font-size:11.5px; text-transform:uppercase; letter-spacing:0.03em; }}
  .val {{ font-size:18px; font-weight:700; margin-top:6px; color:var(--accent); word-break:break-word; }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; margin-bottom:18px; overflow-x:auto; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
  @media (max-width:900px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); vertical-align:top; }}
  th {{ color:var(--muted); font-weight:600; }}
  code {{ background:#1e293b; padding:2px 6px; border-radius:4px; color:#f8fafc; font-size:12px; }}
  pre {{ background:#0b1220; border:1px solid var(--border); border-radius:8px; padding:12px; overflow-x:auto; font-size:12px; color:#cbd5e1; margin:0; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .badge-p0 {{ background:rgba(248,113,113,0.18); color:#fca5a5; border:1px solid rgba(248,113,113,0.4); }}
  .badge-p1 {{ background:rgba(251,191,36,0.18); color:#fde68a; border:1px solid rgba(251,191,36,0.4); }}
  .badge-ok {{ background:rgba(52,211,153,0.18); color:#6ee7b7; border:1px solid rgba(52,211,153,0.4); }}
  .badge-ho {{ background:rgba(56,189,248,0.18); color:#7dd3fc; border:1px solid rgba(56,189,248,0.4); }}
  .en {{ display:none; }}
  body.lang-en .zh {{ display:none; }}
  body.lang-en .en {{ display:inline; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>
        InferEvolve v0.7.0 ·
        <span class="zh">投机推理训推一体自动进化适配报告</span>
        <span class="en">SpecDecode Joint Train ⇄ Infer RSI Auto-Adaptation Report</span>
      </h1>
      <div class="sub">
        <span class="badge badge-ho"><span class="zh">{_esc(mode_badge_zh)}</span><span class="en">{_esc(mode_badge_en)}</span></span>
        &nbsp; Target: <code>{_esc(model_id)}</code> · Requested Drafter: <code>{_esc(summary.get('requested_drafter', 'auto'))}</code>
      </div>
    </div>
    <button class="btn" id="langBtn" onclick="toggleLang()">EN / 中文</button>
  </header>

  <div class="cards">{cards_html}</div>

  <div class="grid2">
    <div class="panel">
      <h2><span class="zh">1. 多并发（c=1/2/4/8）相对 AR 加速比</span><span class="en">1. Multi-Concurrency (c=1/2/4/8) Speedup vs AR</span></h2>
      {svg_chart}
    </div>
    <div class="panel">
      <h2><span class="zh">2. Layer-1 目标模型结构指纹摘要</span><span class="en">2. Layer-1 Target Model Fingerprint Snapshot</span></h2>
      <pre>{_esc(manifest_snapshot)}</pre>
    </div>
  </div>

  <div class="panel">
    <h2><span class="zh">3. 跨模型泛化矩阵（训练集 3 模型 vs 未见留出 2 模型）</span><span class="en">3. Cross-Model Generalization Matrix (3 Train vs 2 Unseen Held-Out)</span></h2>
    <table>
      <thead><tr>
        <th>Model</th><th>Split</th><th>Drafter</th><th>Mean AL</th><th>Speedup vs AR</th><th>Mean TPOT</th><th>RoPE HBM Saved</th><th>Composite Score</th>
      </tr></thead>
      <tbody>{"".join(model_rows_html)}</tbody>
    </table>
  </div>

  <div class="panel">
    <h2><span class="zh">4. Layer-2 训推双向契约 &amp; L1 合成权重端到端实证（含反事实防假绿）</span><span class="en">4. Layer-2 Train ⇄ Infer Contract &amp; L1 Synthetic Round-Trip Parity (Anti-Fake-Green)</span></h2>
    <table>
      <thead><tr>
        <th>Model</th><th>Drafter</th><th>Contract</th><th>Max Logit Err / Greedy</th><th>1-Step Loss</th><th>AutoWeightsLoader Keys</th><th>Counterfactual Proof</th>
      </tr></thead>
      <tbody>{"".join(l1_rows_html)}</tbody>
    </table>
  </div>

  <div class="panel">
    <h2><span class="zh">5. 自动检出的训推适配断点清单</span><span class="en">5. Auto-Detected Train / Bridge / Infer Adaptation Gaps</span></h2>
    <table>
      <thead><tr>
        <th>Sev</th><th>Side</th><th>Gap</th><th>Root Cause</th><th>Recommended Fix &amp; Touchpoints</th>
      </tr></thead>
      <tbody>{"".join(gap_rows_html)}</tbody>
    </table>
  </div>

  <div class="grid2">
    <div class="panel">
      <h2><span class="zh">6. 自动生成的 verl-SpeCo 训练配方</span><span class="en">6. Generated verl-SpeCo Training Recipe</span></h2>
      <pre>{_esc(train_recipe_text or '# See scaffold/verl_speco_train_recipe.sh')}</pre>
    </div>
    <div class="panel">
      <h2><span class="zh">7. 自动生成的 vLLM-Ascend 推理与 1k/1k + C-Eval 验收脚本</span><span class="en">7. Generated vLLM-Ascend Serving &amp; 1k/1k + C-Eval Script</span></h2>
      <pre>{_esc(serve_recipe_text or '# See scaffold/vllm_ascend_serve_and_bench.sh')}</pre>
    </div>
  </div>
</div>
<script>
function toggleLang() {{
  document.body.classList.toggle("lang-en");
}}
</script>
</body>
</html>
"""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(doc, encoding="utf-8")
    return str(dest)
