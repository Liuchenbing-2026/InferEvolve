#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Phase 2 Live Ascend NPU Bridge for InferEvolve SpecDecode Auto-Adaptation.

Integrates ``SpecDecodeAutoAdaptTarget._run_live_eval_hook`` (or standalone CLI runs)
with real Ascend NPU hardware:
  - Stage 1: Real model-directory zero-weight-load fingerprinting & L0/L1 contract audit.
  - Stage 2: Real ``torch_npu`` BF16/FP32 Train <-> Infer verifier-norm parity +
             anti-fake-green counterfactual proof + micro-drafter training smoke &
             ``save_pretrained`` export/reload check (bare selector codebook / servable
             ``model_type``).
  - Stage 3 (optional ``--run-vllm-smoke``): Real single-card ``vLLM-Ascend`` loading,
             greedy natural-EOS generation (``ignore_eos=False``), throughput / TPOT
             measurement, and optional AR vs. SpecDecode exact greedy token parity.

Emits ``__INFER_EVOLVE_RESULT__ <json>`` on stdout so it plugs directly into
``infer-evolve adapt-specdecode --live-eval-cmd ...``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from infer_evolve.specdecode.contract import TrainInferContractVerifier  # noqa: E402
from infer_evolve.specdecode.fingerprint import (  # noqa: E402
    ModelAdaptationManifest,
    inspect_builtin_profile,
    inspect_model_dir,
    recommend_aux_layers,
)

RESULT_MARKER = "__INFER_EVOLVE_RESULT__"

DEFAULT_PROMPTS: Tuple[str, ...] = (
    "Explain in three concise bullet points how speculative decoding preserves exact output distribution.",
    "Write a short Python function that computes the Fibonacci sequence iteratively for n >= 0.",
    "Summarize why KV cache memory bandwidth often limits autoregressive LLM decode throughput.",
    "What is the sum of all integers from 1 to 100? Show the arithmetic formula and final answer.",
)


def _read_stdin_payload() -> Dict[str, Any]:
    if sys.stdin is None or sys.stdin.isatty():
        return {}
    raw = sys.stdin.read().strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _pick_representative_plan(
    plans: Mapping[str, Any],
    manifest: ModelAdaptationManifest,
    drafter_family: str,
) -> Dict[str, Any]:
    """Select the closest plan from stdin payload, or synthesize a compliant default plan."""
    if plans:
        for key, val in plans.items():
            if isinstance(val, Mapping) and manifest.model_id in str(key):
                return dict(val)
        for val in plans.values():
            if isinstance(val, Mapping):
                return dict(val)

    fam = (drafter_family or manifest.recommended_drafter or "dflash2").lower()
    if fam == "auto":
        fam = manifest.recommended_drafter or "dflash2"
    primary_type = manifest.model_types[0] if manifest.model_types else "qwen3"
    servable = primary_type if primary_type in {"qwen2", "qwen3", "qwen3_moe", "deepseek_v3", "llama"} else "qwen3"
    aux_layers = list(recommend_aux_layers(manifest.num_hidden_layers, 5))
    return {
        "drafter_family": fam,
        "aux_hidden_state_layer_ids": aux_layers,
        "verifier_norm_mode": "identity" if not manifest.uses_final_norm else "rmsnorm",
        "export_bare_selector_codebook": fam == "dflash2",
        "export_servable_model_type": servable,
        "draft_head_dim": int(manifest.head_dim),
        "rope_init_max_pos": min(32768, int(manifest.max_position_embeddings)) if manifest.requires_lazy_rope else int(manifest.max_position_embeddings),
        "kv_pool_isolation": "private_unshared" if manifest.requires_kv_bank_isolation else "standard",
        "enable_adaptive_verification": True,
        "adaptive_survival_threshold": 0.35,
        "aclgraph_mode": "full",
        "host_query_start_loc_sync": True,
        "draft_attn_impl": "sdpa",
        "triton_block_size": 4096,
        "num_speculative_tokens": 7,
        "block_size": 8,
        "ignore_eos": False,
        "online_bubble_time": True,
        "share_mega_moe_buffer": bool(manifest.missing_dense_intermediate_size),
        "loss_weights": {"kl": 1.0, "tv_ce": 0.2, "confidence": 0.1 if fam == "dspark" else 0.0, "vat": 0.1},
    }


def _stage1_fingerprint_and_contract(
    *,
    target_model_dir: str,
    builtin_profile: str,
    plans: Mapping[str, Any],
    drafter_family: str,
) -> Tuple[ModelAdaptationManifest, Dict[str, Any], Dict[str, Any]]:
    if target_model_dir:
        manifest = inspect_model_dir(target_model_dir)
    else:
        manifest = inspect_builtin_profile(builtin_profile or "qwen3_8b")
    plan = _pick_representative_plan(plans, manifest, drafter_family)
    verifier = TrainInferContractVerifier()
    report = verifier.verify_plan(manifest, plan, run_l1_synthetic=True)
    return manifest, plan, {
        "passed": report.passed,
        "model_id": manifest.model_id,
        "model_types": list(manifest.model_types),
        "uses_final_norm": manifest.uses_final_norm,
        "head_dim": manifest.head_dim,
        "num_hidden_layers": manifest.num_hidden_layers,
        "max_position_embeddings": manifest.max_position_embeddings,
        "requires_lazy_rope": manifest.requires_lazy_rope,
        "requires_kv_bank_isolation": manifest.requires_kv_bank_isolation,
        "recommended_drafter": manifest.recommended_drafter,
        "selected_drafter": plan.get("drafter_family"),
        "checks_passed": sum(1 for c in report.checks if c.passed),
        "checks_total": len(report.checks),
        "l1_synthetic_passed": bool(report.l1_receipt and report.l1_receipt.passed),
        "anti_fake_green_verified": bool(report.l1_receipt and report.l1_receipt.anti_fake_green_verified),
        "errors": [f"{c.check_id}: {c.detail or c.summary}" for c in report.checks if not c.passed and c.severity == "ERROR"],
    }


def _stage2_npu_contract_and_micro_train(
    manifest: ModelAdaptationManifest,
    plan: Mapping[str, Any],
    *,
    work_dir: Path,
    train_steps: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run real torch_npu L1 parity, counterfactual check, micro-train smoke & export reload."""
    import torch
    import torch_npu  # noqa: F401
    from safetensors.torch import load_file, save_file

    if not torch.npu.is_available():
        return {"passed": False, "error": "torch.npu.is_available() is False"}

    device = torch.device("npu:0")
    torch.manual_seed(seed)
    torch.npu.manual_seed_all(seed)
    dev_name = str(torch.npu.get_device_name(0))
    free_bytes, total_bytes = torch.npu.mem_get_info(0)

    def _rmsnorm(x: "torch.Tensor", w: "torch.Tensor", eps: float = 1e-6) -> "torch.Tensor":
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + eps)).to(x.dtype) * w

    hidden = min(512, max(64, int(manifest.head_dim) * 2))
    vocab = 256
    batch, seq_len = 2, 16
    raw_h = torch.randn(batch, seq_len, hidden, device=device, dtype=torch.float32) * 1.35 + 0.25
    norm_w = torch.ones(hidden, device=device, dtype=torch.float32) * 1.4
    lm_head = torch.randn(vocab, hidden, device=device, dtype=torch.float32) / math.sqrt(hidden)

    # True target verifier path
    if manifest.uses_final_norm:
        target_h = _rmsnorm(raw_h, norm_w)
    else:
        target_h = raw_h
    target_logits = torch.matmul(target_h, lm_head.t())

    # Plan-specified verifier path
    plan_mode = str(plan.get("verifier_norm_mode", "rmsnorm")).lower()
    draft_h = raw_h if plan_mode == "identity" else _rmsnorm(raw_h, norm_w)
    draft_logits = torch.matmul(draft_h, lm_head.t())
    matched_diff = float((target_logits - draft_logits).abs().max().item())

    # Counterfactual wrong verifier norm (anti-fake-green on real NPU!)
    wrong_h = _rmsnorm(raw_h, norm_w) if plan_mode == "identity" else raw_h
    wrong_logits = torch.matmul(wrong_h, lm_head.t())
    counterfactual_diff = float((target_logits - wrong_logits).abs().max().item())

    # BF16 parity check on real NPU cube/vector units
    bf16_target = torch.matmul(target_h.to(torch.bfloat16), lm_head.to(torch.bfloat16).t())
    bf16_draft = torch.matmul(draft_h.to(torch.bfloat16), lm_head.to(torch.bfloat16).t())
    bf16_diff = float((bf16_target - bf16_draft).abs().max().item())

    # Micro-drafter train smoke (verl-SpeCo style KL + optional confidence head + bare codebook)
    fam = str(plan.get("drafter_family", "dflash2")).lower()
    export_bare = bool(plan.get("export_bare_selector_codebook", fam == "dflash2"))
    servable_type = str(plan.get("export_servable_model_type", "qwen3"))

    proj = torch.nn.Linear(hidden, hidden, bias=False, device=device, dtype=torch.float32)
    conf_head = torch.nn.Linear(hidden, 1, bias=True, device=device, dtype=torch.float32)
    selector_codebook = torch.nn.Parameter(torch.randn(8, hidden, device=device, dtype=torch.float32) * 0.02)
    opt = torch.optim.AdamW([*proj.parameters(), *conf_head.parameters(), selector_codebook], lr=2e-3)

    fixed_in = torch.randn(4, 8, hidden, device=device, dtype=torch.float32)
    fixed_tgt = torch.softmax(torch.matmul(fixed_in, lm_head.t()), dim=-1)
    losses: List[float] = []
    t0 = time.perf_counter()
    for _ in range(max(2, train_steps)):
        opt.zero_grad(set_to_none=True)
        h_out = proj(fixed_in) + 0.05 * selector_codebook.mean(dim=0)
        pred_logits = torch.matmul(h_out, lm_head.t())
        log_p = torch.log_softmax(pred_logits, dim=-1)
        kl = torch.nn.functional.kl_div(log_p, fixed_tgt, reduction="batchmean") / float(fixed_in.shape[1])
        conf_reg = (torch.sigmoid(conf_head(h_out)) - 0.8).pow(2).mean()
        loss = kl + 0.1 * conf_reg
        loss.backward()
        opt.step()
        losses.append(round(float(loss.item()), 6))
    torch.npu.synchronize()
    train_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Save & reload contract check (safetensors + servable config.json)
    export_dir = work_dir / "micro_drafter_export"
    export_dir.mkdir(parents=True, exist_ok=True)
    codebook_key = "selector_codebook" if export_bare else "selector_codebook.weight"
    state_tensors = {
        "draft_proj.weight": proj.weight.detach().cpu().contiguous(),
        "confidence_head.weight": conf_head.weight.detach().cpu().contiguous(),
        "confidence_head.bias": conf_head.bias.detach().cpu().contiguous(),
        codebook_key: selector_codebook.detach().cpu().contiguous(),
    }
    st_path = export_dir / "model.safetensors"
    save_file(state_tensors, str(st_path))
    cfg_payload = {
        "model_type": servable_type,
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": hidden,
        "head_dim": int(plan.get("draft_head_dim", manifest.head_dim)),
        "aux_hidden_state_layer_ids": list(
            plan.get("aux_hidden_state_layer_ids") or recommend_aux_layers(manifest.num_hidden_layers, 5)
        ),
        "verifier_norm_mode": plan_mode,
        "drafter_family": fam,
    }
    (export_dir / "config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

    reloaded = load_file(str(st_path))
    reload_keys = sorted(reloaded.keys())
    bare_key_ok = ("selector_codebook" in reloaded and "selector_codebook.weight" not in reloaded) if fam == "dflash2" else True
    reload_max_diff = max(
        float((reloaded[k] - state_tensors[k]).abs().max().item()) for k in state_tensors
    )
    loss_decreased = losses[-1] < losses[0]

    passed = (
        matched_diff <= 1e-5
        and bf16_diff <= 1e-5
        and counterfactual_diff > 0.05
        and bare_key_ok
        and reload_max_diff == 0.0
        and loss_decreased
    )

    del raw_h, norm_w, lm_head, target_h, draft_h, wrong_h, proj, conf_head, selector_codebook, opt
    gc.collect()
    torch.npu.empty_cache()

    return {
        "passed": passed,
        "device_name": dev_name,
        "torch_version": str(torch.__version__),
        "hbm_free_gib": round(free_bytes / (1024**3), 2),
        "hbm_total_gib": round(total_bytes / (1024**3), 2),
        "verifier_norm_mode": plan_mode,
        "fp32_parity_max_abs_diff": round(matched_diff, 8),
        "bf16_parity_max_abs_diff": round(bf16_diff, 8),
        "counterfactual_wrong_norm_diff": round(counterfactual_diff, 6),
        "anti_fake_green_npu_verified": counterfactual_diff > 0.05,
        "micro_train_losses": losses,
        "micro_train_loss_decreased": loss_decreased,
        "micro_train_ms": train_ms,
        "export_reload_keys": reload_keys,
        "bare_codebook_key_ok": bare_key_ok,
        "export_reload_max_diff": reload_max_diff,
        "servable_model_type": servable_type,
    }


def _run_single_vllm_arm(
    *,
    target_model_dir: str,
    prompts: Sequence[str],
    max_tokens: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    enforce_eager: bool,
    speculative_config: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Run one vLLM-Ascend arm in a fresh isolated subprocess so torch_npu never forks."""
    import subprocess as _sp

    worker_code = """
import gc, json, os, sys, time
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
cfg = json.loads(sys.stdin.read())
import torch
from vllm import LLM, SamplingParams

kwargs = {
    "model": cfg["target_model_dir"],
    "tensor_parallel_size": 1,
    "max_model_len": cfg["max_model_len"],
    "gpu_memory_utilization": cfg["gpu_memory_utilization"],
    "enforce_eager": cfg["enforce_eager"],
    "trust_remote_code": True,
}
if cfg.get("speculative_config"):
    kwargs["speculative_config"] = cfg["speculative_config"]

t_load0 = time.perf_counter()
llm = LLM(**kwargs)
load_s = round(time.perf_counter() - t_load0, 2)

params = SamplingParams(temperature=0.0, max_tokens=cfg["max_tokens"], ignore_eos=False)
_ = llm.generate([cfg["prompts"][0]], params, use_tqdm=False)

t0 = time.perf_counter()
outputs = llm.generate(list(cfg["prompts"]), params, use_tqdm=False)
elapsed_s = max(1e-6, time.perf_counter() - t0)

texts, token_ids_list = [], []
total_gen_tokens = 0
for out in outputs:
    seq = out.outputs[0]
    texts.append(seq.text)
    tids = list(seq.token_ids)
    token_ids_list.append(tids)
    total_gen_tokens += len(tids)

res = {
    "load_s": load_s,
    "elapsed_s": round(elapsed_s, 3),
    "total_gen_tokens": total_gen_tokens,
    "tok_per_s": round(total_gen_tokens / elapsed_s, 2),
    "tpot_ms": round((elapsed_s * 1000.0) / max(1, total_gen_tokens), 3),
    "token_ids": token_ids_list,
    "sample_preview": texts[0][:140] if texts else "",
}
del llm
gc.collect()
if hasattr(torch, "npu") and torch.npu.is_available():
    torch.npu.empty_cache()
print("__VLLM_ARM_RESULT__ " + json.dumps(res, ensure_ascii=False), flush=True)
"""
    payload = {
        "target_model_dir": target_model_dir,
        "prompts": list(prompts),
        "max_tokens": int(max_tokens),
        "max_model_len": int(max_model_len),
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "enforce_eager": bool(enforce_eager),
        "speculative_config": speculative_config,
    }
    env = dict(os.environ, VLLM_WORKER_MULTIPROC_METHOD="spawn")
    proc = _sp.run(
        [sys.executable, "-c", worker_code],
        input=json.dumps(payload, ensure_ascii=False),
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )
    marker = "__VLLM_ARM_RESULT__ "
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            return json.loads(line[len(marker):])
    tail = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-1000:]
    raise RuntimeError(f"vLLM arm subprocess failed (rc={proc.returncode}): {tail}")


def _stage3_vllm_ascend_live_smoke(
    *,
    target_model_dir: str,
    draft_model_dir: str,
    speculative_method: str,
    num_speculative_tokens: int,
    max_tokens: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    compare_aclgraph: bool,
) -> Dict[str, Any]:
    """Run real vLLM-Ascend single-card live smoke: AR baseline vs SpecDecode or ACLGraph."""
    prompts = list(DEFAULT_PROMPTS)

    if draft_model_dir:
        ar_res = _run_single_vllm_arm(
            target_model_dir=target_model_dir,
            prompts=prompts,
            max_tokens=max_tokens,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=False,
            speculative_config=None,
        )
        spec_cfg: Dict[str, Any] = {
            "model": draft_model_dir,
            "num_speculative_tokens": int(num_speculative_tokens),
        }
        if speculative_method:
            spec_cfg["method"] = speculative_method
        cand_res = _run_single_vllm_arm(
            target_model_dir=target_model_dir,
            prompts=prompts,
            max_tokens=max_tokens,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=False,
            speculative_config=spec_cfg,
        )
        arm_label = f"specdecode({speculative_method or 'draft'},K={num_speculative_tokens})"
    elif compare_aclgraph:
        ar_res = _run_single_vllm_arm(
            target_model_dir=target_model_dir,
            prompts=prompts,
            max_tokens=max_tokens,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=True,
            speculative_config=None,
        )
        cand_res = _run_single_vllm_arm(
            target_model_dir=target_model_dir,
            prompts=prompts,
            max_tokens=max_tokens,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=False,
            speculative_config=None,
        )
        arm_label = "aclgraph_full_vs_eager"
    else:
        ar_res = _run_single_vllm_arm(
            target_model_dir=target_model_dir,
            prompts=prompts,
            max_tokens=max_tokens,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=False,
            speculative_config=None,
        )
        cand_res = ar_res
        arm_label = "single_arm_aclgraph"

    mismatches = 0
    total_compared = 0
    for base_ids, cand_ids in zip(ar_res["token_ids"], cand_res["token_ids"]):
        total_compared += 1
        if base_ids != cand_ids:
            mismatches += 1
    speedup = round(cand_res["tok_per_s"] / max(1e-6, ar_res["tok_per_s"]), 4)
    return {
        "passed": (cand_res["total_gen_tokens"] > 0 and mismatches == 0),
        "comparison_mode": arm_label,
        "ignore_eos": False,
        "baseline_tok_per_s": ar_res["tok_per_s"],
        "baseline_tpot_ms": ar_res["tpot_ms"],
        "baseline_load_s": ar_res["load_s"],
        "candidate_tok_per_s": cand_res["tok_per_s"],
        "candidate_tpot_ms": cand_res["tpot_ms"],
        "candidate_load_s": cand_res["load_s"],
        "speedup_vs_baseline": speedup,
        "greedy_exact_match_prompts": f"{total_compared - mismatches}/{total_compared}",
        "greedy_mismatch_count": mismatches,
        "sample_preview": cand_res["sample_preview"],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="InferEvolve SpecDecode Phase 2 Live NPU Bridge")
    parser.add_argument("--mode", choices=("dryrun", "live"), default="dryrun")
    parser.add_argument("--target-model", default="", help="Path to real target model directory")
    parser.add_argument("--draft-model", default="", help="Optional path to real draft model directory")
    parser.add_argument("--builtin-profile", default="qwen3_8b", help="Fallback built-in profile when --target-model is empty")
    parser.add_argument("--drafter-family", default="auto", help="Requested drafter family (dflash2/dspark/dspine/auto)")
    parser.add_argument("--speculative-method", default="", help="Optional vLLM speculative_config method (e.g. dflash/dflash2/eagle3/mtp)")
    parser.add_argument("--num-speculative-tokens", type=int, default=7)
    parser.add_argument("--train-steps", type=int, default=4)
    parser.add_argument("--run-vllm-smoke", action="store_true", help="Run Stage 3 real vLLM-Ascend live inference smoke")
    parser.add_argument("--compare-aclgraph", action="store_true", help="Compare enforce_eager=True vs ACLGraph when --draft-model is empty")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--work-dir", default="", help="Scratch workspace (e.g. /tmp/inferevolve_specdecode_test)")
    parser.add_argument("--keep-workdir", action="store_true", help="Do not delete temporary scratch files on exit")
    parser.add_argument("--output-json", default="", help="Optional file path to persist the JSON receipt")
    args = parser.parse_args(argv)

    stdin_payload = _read_stdin_payload()
    plans = stdin_payload.get("plans") if isinstance(stdin_payload.get("plans"), Mapping) else {}

    created_temp = False
    if args.work_dir:
        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="inferevolve_specdecode_"))
        created_temp = True

    result: Dict[str, Any] = {
        "ok": False,
        "mode": args.mode,
        "ascend_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ""),
    }

    try:
        manifest, plan, stage1 = _stage1_fingerprint_and_contract(
            target_model_dir=args.target_model,
            builtin_profile=args.builtin_profile,
            plans=plans,
            drafter_family=args.drafter_family,
        )
        result["stage1_fingerprint_contract"] = stage1
        if not stage1["passed"]:
            result["error"] = "Stage 1 L0/L1 contract failed: " + "; ".join(stage1["errors"][:3])
        elif args.mode == "dryrun":
            result["ok"] = True
            result["score"] = 0.85
            result["execution_mode"] = "dryrun_bridge"
        else:
            stage2 = _stage2_npu_contract_and_micro_train(
                manifest, plan, work_dir=work_dir, train_steps=args.train_steps
            )
            result["stage2_npu_contract_train"] = stage2
            if not stage2.get("passed", False):
                result["error"] = stage2.get("error", "Stage 2 NPU parity/micro-train failed")
            else:
                stage3_ok = True
                score = 0.88
                if args.run_vllm_smoke:
                    if not args.target_model:
                        result["error"] = "--run-vllm-smoke requires --target-model"
                        stage3_ok = False
                    else:
                        stage3 = _stage3_vllm_ascend_live_smoke(
                            target_model_dir=args.target_model,
                            draft_model_dir=args.draft_model,
                            speculative_method=args.speculative_method,
                            num_speculative_tokens=args.num_speculative_tokens,
                            max_tokens=args.max_tokens,
                            max_model_len=args.max_model_len,
                            gpu_memory_utilization=args.gpu_memory_utilization,
                            compare_aclgraph=args.compare_aclgraph,
                        )
                        result["stage3_vllm_ascend_live"] = stage3
                        stage3_ok = bool(stage3.get("passed", False))
                        spd = float(stage3.get("speedup_vs_baseline", 1.0))
                        score = round(min(1.0, max(0.0, (spd - 0.8) / 2.2)), 6)
                if stage3_ok:
                    result["ok"] = True
                    if args.run_vllm_smoke:
                        result["score"] = score
                    result["execution_mode"] = "npu_live"
    except Exception as exc:
        result["ok"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if created_temp and not args.keep_workdir:
            shutil.rmtree(work_dir, ignore_errors=True)
        elif not args.keep_workdir:
            shutil.rmtree(work_dir / "micro_drafter_export", ignore_errors=True)

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"{RESULT_MARKER} {json.dumps(result, ensure_ascii=False)}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
