# SPDX-License-Identifier: Apache-2.0
"""Deterministic adaptation scaffold & recipe generator for verl-SpeCo + vLLM-Ascend.

Emits privacy-clean, ready-to-run training/serving scripts and a minimal compliant patch
blueprint from a :class:`ModelAdaptationManifest` + evolved adaptation plan.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from infer_evolve.specdecode.contract import ContractReport
from infer_evolve.specdecode.fingerprint import ModelAdaptationManifest


def _render_verl_speco_script(manifest: ModelAdaptationManifest, plan: Mapping[str, Any]) -> str:
    fam = str(plan.get("drafter_family", manifest.recommended_drafter)).lower()
    aux = ",".join(str(x) for x in plan.get("aux_hidden_state_layer_ids", ()))
    block_size = int(plan.get("block_size", 16))
    mask_id = int(plan.get("mask_token_id", manifest.recommended_mask_token_id))
    vnorm = str(plan.get("verifier_norm_mode", "identity" if not manifest.uses_final_norm else "rmsnorm"))
    rope_cap = int(plan.get("rope_init_max_pos", 32768))
    attn_impl = str(plan.get("draft_attn_impl", "sdpa"))
    bubble = "true" if plan.get("online_bubble_time") else "false"
    bare_cb = "true" if plan.get("export_bare_selector_codebook") else "false"
    export_mt = str(plan.get("export_servable_model_type", "qwen3"))

    return f"""#!/usr/bin/env bash
# Emitted by InferEvolve specdecode auto-adaptation scaffold
# Target Model : {manifest.model_id} (model_types={','.join(manifest.model_types)})
# Drafter      : {fam} | verifier_norm={vnorm} | head_dim={manifest.head_dim} | lazy_rope_cap={rope_cap}
set -euo pipefail

TARGET_MODEL_DIR="${{TARGET_MODEL_DIR:-<TARGET_MODEL_DIR>}}"
OUTPUT_DIR="${{OUTPUT_DIR:-<DRAFT_OUTPUT_DIR>}}"
TRAIN_DATASET="${{TRAIN_DATASET:-<TRAIN_DATASET_JSONL>}}"
NUM_NPUS="${{NUM_NPUS:-2}}"

export VERL_SPECO_DRAFTER_FAMILY="{fam}"
export VERL_SPECO_AUX_LAYERS="{aux}"
export VERL_SPECO_BLOCK_SIZE="{block_size}"
export VERL_SPECO_MASK_TOKEN_ID="{mask_id}"
export VERL_SPECO_VERIFIER_NORM="{vnorm}"
export VERL_SPECO_DRAFT_HEAD_DIM="{manifest.head_dim}"
export VERL_SPECO_ROPE_INIT_MAX_POS="{rope_cap}"
export VERL_SPECO_DRAFT_ATTN_IMPL="{attn_impl}"
export VERL_SPECO_EXPORT_MODEL_TYPE="{export_mt}"
export VERL_SPECO_EXPORT_BARE_CODEBOOKS="{bare_cb}"
export VERL_SPECO_ONLINE_BUBBLE_TIME="{bubble}"

echo "[InferEvolve] Launching verl-SpeCo standalone/bubble drafter training for {manifest.model_id} ({fam})..."
torchrun --nproc_per_node="${{NUM_NPUS}}" -m verl_speco.trainer.draft_train \\
  +target_model_path="${{TARGET_MODEL_DIR}}" \\
  +output_dir="${{OUTPUT_DIR}}" \\
  +train_dataset="${{TRAIN_DATASET}}" \\
  +drafter.family="{fam}" \\
  +drafter.aux_hidden_state_layer_ids="[{aux}]" \\
  +drafter.block_size="{block_size}" \\
  +drafter.mask_token_id="{mask_id}" \\
  +drafter.head_dim="{manifest.head_dim}" \\
  +drafter.verifier_norm_mode="{vnorm}" \\
  +drafter.rope_init_max_pos="{rope_cap}" \\
  +drafter.attn_impl="{attn_impl}" \\
  +drafter.export_servable_model_type="{export_mt}"
"""


def _render_vllm_ascend_script(manifest: ModelAdaptationManifest, plan: Mapping[str, Any]) -> str:
    fam = str(plan.get("drafter_family", manifest.recommended_drafter)).lower()
    method = "dflash" if fam in ("dflash2", "dspine", "xpress") else fam
    num_spec = int(plan.get("num_speculative_tokens", 15))
    aclgraph = str(plan.get("aclgraph_mode", "full")).lower()
    adapt_verif = bool(plan.get("enable_adaptive_verification", False))

    spec_cfg: Dict[str, Any] = {
        "model": "<DRAFT_CHECKPOINT_DIR>",
        "method": method,
        "num_speculative_tokens": num_spec,
    }
    if adapt_verif:
        spec_cfg["enable_adaptive_verification"] = True
    if aclgraph == "eager":
        spec_cfg["enforce_eager"] = True
    spec_json = json.dumps(spec_cfg, ensure_ascii=False)

    eager_flag = "--enforce-eager" if aclgraph == "eager" else "--compilation-config '{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}'"

    return f"""#!/usr/bin/env bash
# Emitted by InferEvolve specdecode auto-adaptation scaffold
# Target Model : {manifest.model_id} | Drafter: {fam} (vLLM method={method})
# KV Isolation : {plan.get('kv_pool_isolation')} | ACLGraph: {aclgraph} | AdaptiveVerif: {adapt_verif}
set -euo pipefail

TARGET_MODEL_DIR="${{TARGET_MODEL_DIR:-<TARGET_MODEL_DIR>}}"
DRAFT_CHECKPOINT_DIR="${{DRAFT_CHECKPOINT_DIR:-<DRAFT_CHECKPOINT_DIR>}}"
SERVER_HOST="${{SERVER_HOST:-127.0.0.1}}"
SERVER_PORT="${{SERVER_PORT:-8000}}"
TP_SIZE="${{TP_SIZE:-2}}"

# 1) Start vLLM-Ascend serving with exported drafter checkpoint
vllm serve "${{TARGET_MODEL_DIR}}" \\
  --host "${{SERVER_HOST}}" \\
  --port "${{SERVER_PORT}}" \\
  --tensor-parallel-size "${{TP_SIZE}}" \\
  {eager_flag} \\
  --speculative-config '{spec_json}'

# 2) Mandatory 1k/1k throughput & latency gate (c=1,2,4,8; 1 warmup + 3 median rounds)
# for C in 1 2 4 8; do
#   vllm bench serve --backend vllm --host "${{SERVER_HOST}}" --port "${{SERVER_PORT}}" \\
#     --model "${{TARGET_MODEL_DIR}}" --dataset-name random \\
#     --random-input-len 1024 --random-output-len 1024 --max-concurrency "${{C}}" --num-prompts "$((C * 8))"
# done

# 3) Mandatory lossless accuracy gate: evalscope C-Eval 100 (natural EOS; NEVER ignore_eos=true)
# evalscope eval --model "${{TARGET_MODEL_DIR}}" --api-url "http://${{SERVER_HOST}}:${{SERVER_PORT}}/v1" \\
#   --datasets ceval --limit 100 --generation-config '{{"temperature": 0.0}}'
"""


def _render_blueprint_md(
    manifest: ModelAdaptationManifest,
    plan: Mapping[str, Any],
    contract_report: Optional[ContractReport],
) -> str:
    fam = str(plan.get("drafter_family", manifest.recommended_drafter)).lower()
    gap_lines = []
    for g in manifest.gaps:
        files_str = ", ".join(f"`{f}`" for f in g.target_files)
        gap_lines.append(
            f"- **[{g.severity} · {g.side}] `{g.gap_id}` — {g.title}**\n"
            f"  - Root cause: {g.root_cause}\n"
            f"  - Fix: {g.recommended_fix}\n"
            f"  - Touchpoints: {files_str}"
        )
    gaps_block = "\n".join(gap_lines) if gap_lines else "- No P0/P1 structural gaps detected."

    l1_line = "Not run"
    if contract_report and contract_report.l1_receipt:
        r = contract_report.l1_receipt
        l1_line = (
            f"`PASS={r.passed}` | `max_logit_err={r.verifier_max_logit_err}` | "
            f"`greedy={r.verifier_greedy_agreement:.0%}` | "
            f"`loss {r.train_loss_before:.4f} -> {r.train_loss_after:.4f}` | "
            f"`anti_fake_green={r.anti_fake_green_verified}` (counterfactual norm err=`{r.counterfactual_rmsnorm_max_err}`)"
        )

    return f"""# Speculative Decoding Auto-Adaptation Blueprint — `{manifest.model_id}` (`{fam}`)

## 1. Model Fingerprint Summary
- **Model Types**: `{', '.join(manifest.model_types) or 'unknown'}` (`nested_text_config={manifest.nested_text_config}`)
- **Geometry**: `layers={manifest.num_hidden_layers}`, `hidden={manifest.hidden_size}`, `heads={manifest.num_attention_heads}/{manifest.num_key_value_heads}`, `head_dim={manifest.head_dim}` (`non_default={manifest.non_default_head_dim}`), `vocab={manifest.vocab_size}`
- **Final Norm Forensics**: `uses_final_norm={manifest.uses_final_norm}` (`final_norm_key={manifest.final_norm_key}`, `decoy_norm_keys={manifest.decoy_norm_keys_count}`)
- **RoPE & Memory**: `max_pos={manifest.max_position_embeddings}`, `rope_theta={manifest.rope_theta}`, `prealloc_risk={manifest.rope_prealloc_gib_risk} GiB/card` (`requires_lazy_rope={manifest.requires_lazy_rope}`)
- **Attention & KV Topology**: `families={', '.join(manifest.attention_families)}`, `requires_kv_bank_isolation={manifest.requires_kv_bank_isolation}` (`{manifest.kv_alignment_risk}`)

## 2. Evolved Unified Adaptation Plan
```json
{json.dumps(dict(plan), ensure_ascii=False, indent=2)}
```

## 3. L0 / L1 Contract Verification Receipt
- **Overall**: `{'PASS' if (contract_report and contract_report.passed) else 'PENDING/FAIL'}`
- **L1 2-Layer Synthetic Round-Trip**: {l1_line}

## 4. Itemized Adaptation Gaps & Minimal Compliant Touchpoints
{gaps_block}

## 5. Mandatory Merge & Verification Checklist (`vllm-ascend` & `verl-SpeCo`)
- [ ] **Dual-baseline guard**: Wrap `vLLM main` vs `v0.34.0` differences explicitly with `vllm_ascend.utils.vllm_version_is("0.34.0")` (no `getattr(super())` / `hasattr` sniffing).
- [ ] **Thin subclass rule**: Never copy full upstream model/speculator classes; inherit via minimal MRO plugin subclass.
- [ ] **Triton-Ascend hardware guard**: Zero FP64, zero `tldevice.log1p`, int64 pointer offsets, `BLOCK_SIZE` within 192 KiB UB, register via `triton_kernel_overrides.py` (no `patch_triton.py`).
- [ ] **L2 Hardware Smoke**: Real weights `initialize_from_config` (verify KV shapes) + Eager & `FULL` ACLGraph replay + `0 U+FFFD`.
- [ ] **L3 Performance & Lossless Accuracy**: `vllm bench serve` `1k/1k × c=1/2/4/8` (1 warmup + 3 median) + `evalscope` C-Eval 100 (natural EOS, no `ignore_eos=true`).
"""


def generate_adaptation_scaffold(
    output_dir: str | Path,
    manifest: ModelAdaptationManifest,
    best_plan: Mapping[str, Any],
    *,
    contract_report: Optional[ContractReport] = None,
    all_model_plans: Optional[Mapping[str, Any]] = None,
) -> Dict[str, str]:
    """Write complete scaffold files to ``<output_dir>/scaffold/`` and return file paths."""
    root = Path(output_dir) / "scaffold"
    root.mkdir(parents=True, exist_ok=True)

    manifest_path = root / "manifest.json"
    manifest_path.write_text(manifest.to_json(indent=2) + "\n", encoding="utf-8")

    contract_path = root / "contract_audit.json"
    contract_payload = contract_report.to_dict() if contract_report is not None else {"status": "not_run"}
    contract_path.write_text(json.dumps(contract_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    plans_path = root / "best_plan_matrix.json"
    plans_payload = dict(all_model_plans) if all_model_plans is not None else {manifest.model_id: dict(best_plan)}
    plans_path.write_text(json.dumps(plans_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    train_sh = root / "verl_speco_train_recipe.sh"
    train_sh.write_text(_render_verl_speco_script(manifest, best_plan), encoding="utf-8")

    serve_sh = root / "vllm_ascend_serve_and_bench.sh"
    serve_sh.write_text(_render_vllm_ascend_script(manifest, best_plan), encoding="utf-8")

    bp_md = root / "adaptation_blueprint.md"
    bp_md.write_text(_render_blueprint_md(manifest, best_plan, contract_report), encoding="utf-8")

    return {
        "scaffold_dir": str(root),
        "manifest_json": str(manifest_path),
        "contract_audit_json": str(contract_path),
        "best_plan_matrix_json": str(plans_path),
        "verl_speco_train_recipe": str(train_sh),
        "vllm_ascend_serve_and_bench": str(serve_sh),
        "adaptation_blueprint_md": str(bp_md),
    }
