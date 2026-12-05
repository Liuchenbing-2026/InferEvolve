# SPDX-License-Identifier: Apache-2.0
"""vLLM-Ascend Triton PagedAttention tiling & Vector-Cube pipeline schedule target."""

from __future__ import annotations

from infer_evolve.core.types import EvalResult
from infer_evolve.sandbox.runner import SandboxBackend
from infer_evolve.targets.base import RESULT_MARKER, EvolutionTarget, parse_result_marker, register_target

_SEED_TRITON_ATTENTION = '''\
import math


def paged_attention_schedule(q_len, kv_len, head_dim, num_q_heads, num_kv_heads, block_size=16, dtype_bytes=2):
    """Return Ascend 910B / Atlas A3 Triton PagedAttention tiling & Vector-Cube schedule.

    Args:
        q_len: query sequence length (1 for decode, >1 for chunked prefill)
        kv_len: context KV length in tokens
        head_dim: per-head hidden dimension
        num_q_heads: total query heads
        num_kv_heads: total KV heads (GQA ratio = num_q_heads // num_kv_heads)
        block_size: physical KV cache page size
        dtype_bytes: element byte width (2 for fp16/bf16)

    Returns:
        dict with keys:
          - block_m (int): query token tile rows
          - block_n (int): KV sequence tile columns
          - kv_group_pack (int): packed GQA query heads sharing one KV tile load
          - double_buffer (bool): enable MTE2 KV prefetch ping-pong buffering
          - ub_tile_bytes (int): Unified Buffer working set in bytes (<= 196608)
          - online_softmax_fuse (bool): fuse Vector online softmax inside Cube-Vector loop
    """
    block_m = min(q_len, 16)
    block_n = min(max(1, kv_len), block_size)
    kv_group_pack = 1
    double_buffer = False
    online_softmax_fuse = False
    eff_q_rows = block_m * kv_group_pack
    ub_tile_bytes = (
        eff_q_rows * head_dim * dtype_bytes
        + 2 * block_n * head_dim * dtype_bytes
        + eff_q_rows * block_n * 4
        + eff_q_rows * 8
        + eff_q_rows * head_dim * 4
    )
    return {
        "block_m": block_m,
        "block_n": block_n,
        "kv_group_pack": kv_group_pack,
        "double_buffer": double_buffer,
        "ub_tile_bytes": ub_tile_bytes,
        "online_softmax_fuse": online_softmax_fuse,
    }


def blocked_paged_attention(query, k_cache, v_cache, block_table, kv_len, scale, schedule):
    """Compute blocked PagedAttention over paged KV blocks under ``schedule``.

    Args:
        query: [q_len][num_q_heads][head_dim]
        k_cache: [num_phys_blocks][block_size][num_kv_heads][head_dim]
        v_cache: [num_phys_blocks][block_size][num_kv_heads][head_dim]
        block_table: list[int] mapping logical block index -> physical block index
        kv_len: int number of valid KV tokens
        scale: float softmax scale (typically 1 / sqrt(head_dim))
        schedule: dict returned by paged_attention_schedule

    Returns:
        output tensor [q_len][num_q_heads][head_dim]
    """
    q_len = len(query)
    num_q_heads = len(query[0])
    head_dim = len(query[0][0])
    num_kv_heads = len(k_cache[0][0])
    block_size = len(k_cache[0])
    gqa_ratio = max(1, num_q_heads // num_kv_heads)
    block_n = max(1, int(schedule["block_n"]))

    out = [[[0.0] * head_dim for _ in range(num_q_heads)] for _ in range(q_len)]
    for qi in range(q_len):
        for qh in range(num_q_heads):
            kvh = qh // gqa_ratio
            q_vec = query[qi][qh]
            scores = []
            v_vecs = []
            for kb_start in range(0, kv_len, block_n):
                kb_end = min(kv_len, kb_start + block_n)
                for pos in range(kb_start, kb_end):
                    phys_blk = block_table[pos // block_size]
                    blk_off = pos % block_size
                    k_vec = k_cache[phys_blk][blk_off][kvh]
                    v_vec = v_cache[phys_blk][blk_off][kvh]
                    dot = 0.0
                    for d in range(head_dim):
                        dot += q_vec[d] * k_vec[d]
                    scores.append(dot * scale)
                    v_vecs.append(v_vec)
            max_s = max(scores)
            exps = [math.exp(s - max_s) for s in scores]
            inv_sum = 1.0 / sum(exps)
            acc = [0.0] * head_dim
            for p_w, v_vec in zip(exps, v_vecs):
                w = p_w * inv_sum
                for d in range(head_dim):
                    acc[d] += w * v_vec[d]
            out[qi][qh] = acc
    return out
'''

_TRITON_ATTENTION_HARNESS = f'''\
import json
import math
import random
import time

from candidate import blocked_paged_attention, paged_attention_schedule

MARKER = {RESULT_MARKER!r}
UB_BUDGET_BYTES = 192 * 1024  # 196608 bytes Ascend 910B / Atlas A3 Unified Buffer limit


def _detect_backend():
    try:
        import torch
        import torch_npu  # noqa: F401
        if hasattr(torch, "npu") and torch.npu.is_available():
            return "npu_live"
    except Exception:
        pass
    return "cpu_roofline_dryrun"


def _compute_actual_ub_bytes(spec, head_dim, dtype_bytes):
    eff_q_rows = spec["block_m"] * spec["kv_group_pack"]
    kv_mult = 2 if spec["double_buffer"] else 1
    q_bytes = eff_q_rows * head_dim * dtype_bytes
    k_bytes = spec["block_n"] * head_dim * dtype_bytes * kv_mult
    v_bytes = spec["block_n"] * head_dim * dtype_bytes * kv_mult
    scores_bytes = eff_q_rows * spec["block_n"] * 4
    softmax_state_bytes = eff_q_rows * 8
    accum_bytes = eff_q_rows * head_dim * 4
    return q_bytes + k_bytes + v_bytes + scores_bytes + softmax_state_bytes + accum_bytes


def _validate_schedule(spec, q_len, kv_len, head_dim, num_q_heads, num_kv_heads, dtype_bytes=2):
    if not isinstance(spec, dict):
        return None, "schedule must be a dict"
    required = ("block_m", "block_n", "kv_group_pack", "double_buffer", "ub_tile_bytes", "online_softmax_fuse")
    for k in required:
        if k not in spec:
            return None, f"missing required schedule key {{k!r}}"

    for k in ("block_m", "block_n", "kv_group_pack", "ub_tile_bytes"):
        v = spec[k]
        if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
            return None, f"invalid integer field {{k}}={{v!r}}"
    for k in ("double_buffer", "online_softmax_fuse"):
        if not isinstance(spec[k], bool):
            return None, f"invalid bool field {{k}}={{spec[k]!r}}"

    gqa_ratio = num_q_heads // num_kv_heads
    if spec["kv_group_pack"] > gqa_ratio or (gqa_ratio % spec["kv_group_pack"]) != 0:
        return None, f"kv_group_pack={{spec['kv_group_pack']}} must evenly divide gqa_ratio={{gqa_ratio}}"
    if spec["block_m"] > max(16, q_len) or spec["block_m"] > 128:
        return None, f"block_m={{spec['block_m']}} out of bounds for q_len={{q_len}}"
    if spec["block_n"] > 256:
        return None, f"block_n={{spec['block_n']}} exceeds max tile 256"

    actual_ub = _compute_actual_ub_bytes(spec, head_dim, dtype_bytes)
    if actual_ub > UB_BUDGET_BYTES:
        return None, f"Ascend UB overflow: actual={{actual_ub}}B > {{UB_BUDGET_BYTES}}B"
    if spec["ub_tile_bytes"] > UB_BUDGET_BYTES:
        return None, f"Ascend UB overflow: declared={{spec['ub_tile_bytes']}}B > {{UB_BUDGET_BYTES}}B"
    if spec["ub_tile_bytes"] < actual_ub:
        return None, f"under-reported ub_tile_bytes={{spec['ub_tile_bytes']}}B < actual={{actual_ub}}B"
    return actual_ub, ""


def _gen_paged_case(seed, q_len, kv_len, head_dim, num_q_heads, num_kv_heads, block_size):
    rng = random.Random(seed)
    num_logical_blocks = (kv_len + block_size - 1) // block_size
    num_phys_blocks = num_logical_blocks + 3
    phys_ids = list(range(num_phys_blocks))
    rng.shuffle(phys_ids)
    block_table = phys_ids[:num_logical_blocks]

    query = [
        [[rng.uniform(-1.0, 1.0) for _ in range(head_dim)] for _ in range(num_q_heads)]
        for _ in range(q_len)
    ]
    k_cache = [
        [
            [[rng.uniform(-1.0, 1.0) for _ in range(head_dim)] for _ in range(num_kv_heads)]
            for _ in range(block_size)
        ]
        for _ in range(num_phys_blocks)
    ]
    v_cache = [
        [
            [[rng.uniform(-1.0, 1.0) for _ in range(head_dim)] for _ in range(num_kv_heads)]
            for _ in range(block_size)
        ]
        for _ in range(num_phys_blocks)
    ]
    return query, k_cache, v_cache, block_table


def _reference_attention(query, k_cache, v_cache, block_table, kv_len, scale):
    q_len = len(query)
    num_q_heads = len(query[0])
    head_dim = len(query[0][0])
    num_kv_heads = len(k_cache[0][0])
    block_size = len(k_cache[0])
    gqa_ratio = num_q_heads // num_kv_heads

    out = [[[0.0] * head_dim for _ in range(num_q_heads)] for _ in range(q_len)]
    for qi in range(q_len):
        for qh in range(num_q_heads):
            kvh = qh // gqa_ratio
            q_vec = query[qi][qh]
            scores = []
            for pos in range(kv_len):
                pb = block_table[pos // block_size]
                off = pos % block_size
                k_vec = k_cache[pb][off][kvh]
                scores.append(sum(q_vec[d] * k_vec[d] for d in range(head_dim)) * scale)
            m = max(scores)
            exps = [math.exp(s - m) for s in scores]
            denom = sum(exps)
            for pos, e in enumerate(exps):
                w = e / denom
                pb = block_table[pos // block_size]
                off = pos % block_size
                v_vec = v_cache[pb][off][kvh]
                for d in range(head_dim):
                    out[qi][qh][d] += w * v_vec[d]
    return out


def _check_numerical(got, ref, tol=1e-4):
    if not isinstance(got, list) or len(got) != len(ref):
        return False, "output q_len shape mismatch", 1.0
    max_err = 0.0
    for qi in range(len(ref)):
        if not isinstance(got[qi], list) or len(got[qi]) != len(ref[qi]):
            return False, "output head shape mismatch", 1.0
        for qh in range(len(ref[qi])):
            if not isinstance(got[qi][qh], list) or len(got[qi][qh]) != len(ref[qi][qh]):
                return False, "output head_dim mismatch", 1.0
            for a, b in zip(got[qi][qh], ref[qi][qh]):
                if not isinstance(a, (int, float)) or math.isnan(a) or math.isinf(a):
                    return False, "NaN or Inf in attention output", 1.0
                err = abs(float(a) - b)
                if err > max_err:
                    max_err = err
    if max_err > tol:
        return False, f"numerical accuracy violation: max_abs_err={{max_err:.2e}} > {{tol:.1e}}", max_err
    return True, "", max_err


def _analytical_latency_us(spec, actual_ub, q_len, kv_len, head_dim, num_q_heads, num_kv_heads, dtype_bytes=2):
    """Ascend 910B / Atlas A3 Roofline + Vector-Cube overlap latency model (microseconds)."""
    bm = spec["block_m"]
    bn = spec["block_n"]
    pack = spec["kv_group_pack"]
    db = spec["double_buffer"]
    fuse = spec["online_softmax_fuse"]

    gqa_ratio = num_q_heads // num_kv_heads
    q_tiles = math.ceil(q_len / bm)
    group_tiles = math.ceil(gqa_ratio / pack)
    programs = num_kv_heads * group_tiles * q_tiles
    kv_steps = math.ceil(kv_len / bn)
    eff_rows = min(bm, q_len) * pack

    # Da Vinci Cube unit operates on 16x16 fractals: eff_rows <= 16 fits in a single fractal row tile
    cube_m_padded = 16.0 * math.ceil(eff_rows / 16.0)
    cube_n_padded = 16.0 * math.ceil(bn / 16.0)
    cube_flops_per_step = 4.0 * cube_m_padded * cube_n_padded * head_dim
    t_cube = cube_flops_per_step / 6.5e5

    # Per-program MTE2 HBM->UB DMA time (KV tile shared across `pack` GQA heads)
    kv_bytes_step = 2.0 * bn * head_dim * dtype_bytes
    # Aggregate HBM contention scales with total redundant KV reads across active programs
    hbm_contention = 1.0 + 0.14 * max(0, group_tiles - 1)
    t_dma = (kv_bytes_step * hbm_contention) / 4.2e4

    # Vector online-softmax + rescale cost
    vec_ops = eff_rows * bn * 6.0 + eff_rows * head_dim * 2.0
    t_vec = vec_ops / 4.5e4

    if fuse and db:
        # MTE2 double-buffering hides DMA; Vector online softmax overlaps with Cube QK/PV
        step_us = max(t_cube, t_vec * 0.45, t_dma * 0.55) + 0.25 * min(t_cube, t_vec) + 0.28
    elif fuse:
        # Vector-Cube overlap without double buffering
        step_us = t_dma * 0.85 + max(t_cube, t_vec * 0.50) + 0.42
    else:
        # Unfused: Cube writes S_ij to HBM, Vector reads/writes P_ij via HBM, Cube reads P_ij
        hbm_spill_bytes = 2.0 * eff_rows * bn * 4.0
        t_spill = hbm_spill_bytes / 3.8e4
        step_us = t_cube + t_vec + t_dma + t_spill + 0.65

    # Multicore AI Core wave scheduling (24 AI Cores per die) + total HBM KV traffic term
    wave_mult = math.ceil(programs / 24.0)
    ub_util = actual_ub / UB_BUDGET_BYTES
    ub_penalty = 1.0 + max(0.0, 0.20 - ub_util) * 0.25
    launch_us = 1.5
    core_time = wave_mult * (launch_us + kv_steps * step_us) * ub_penalty
    global_kv_bytes = programs * kv_len * 2.0 * head_dim * dtype_bytes
    hbm_bw_time = global_kv_bytes / 2.2e5
    return max(0.5, max(core_time, hbm_bw_time) + 0.35 * min(core_time, hbm_bw_time))


def _baseline_schedule(q_len, kv_len, head_dim, num_q_heads, num_kv_heads, block_size=16, dtype_bytes=2):
    bm = min(q_len, 16)
    bn = min(max(1, kv_len), block_size)
    eff_q_rows = bm
    ub = (
        eff_q_rows * head_dim * dtype_bytes
        + 2 * bn * head_dim * dtype_bytes
        + eff_q_rows * bn * 4
        + eff_q_rows * 8
        + eff_q_rows * head_dim * 4
    )
    return {{
        "block_m": bm,
        "block_n": bn,
        "kv_group_pack": 1,
        "double_buffer": False,
        "ub_tile_bytes": ub,
        "online_softmax_fuse": False,
    }}


def _eval_workloads(sched_fn, attn_fn, workloads, num_cases):
    total_lat = 0.0
    base_lat = 0.0
    worst_err = 0.0
    ub_utils = []
    for idx, (ql, kvl, hd, nqh, nkvh, bs) in enumerate(workloads):
        spec = sched_fn(ql, kvl, hd, nqh, nkvh, bs, 2)
        actual_ub, err = _validate_schedule(spec, ql, kvl, hd, nqh, nkvh, 2)
        if err:
            return None, err, 1.0, 0.0
        ub_utils.append(actual_ub / UB_BUDGET_BYTES)

        cand_l = _analytical_latency_us(spec, actual_ub, ql, kvl, hd, nqh, nkvh, 2)
        b_spec = _baseline_schedule(ql, kvl, hd, nqh, nkvh, bs, 2)
        b_ub = _compute_actual_ub_bytes(b_spec, hd, 2)
        base_l = _analytical_latency_us(b_spec, b_ub, ql, kvl, hd, nqh, nkvh, 2)
        total_lat += cand_l
        base_lat += base_l

    for seed, ql, kvl, hd, nqh, nkvh, bs in num_cases:
        spec = sched_fn(ql, kvl, hd, nqh, nkvh, bs, 2)
        _, err = _validate_schedule(spec, ql, kvl, hd, nqh, nkvh, 2)
        if err:
            return None, err, 1.0, 0.0
        q, kc, vc, bt = _gen_paged_case(seed, ql, kvl, hd, nqh, nkvh, bs)
        scale = 1.0 / math.sqrt(hd)
        ref = _reference_attention(q, kc, vc, bt, kvl, scale)
        got = attn_fn(q, kc, vc, bt, kvl, scale, spec)
        ok, nerr, merr = _check_numerical(got, ref, tol=1e-4)
        if not ok:
            return None, nerr, merr, 0.0
        worst_err = max(worst_err, merr)

    speedup = base_lat / max(1e-6, total_lat)
    mean_ub_util = sum(ub_utils) / len(ub_utils)
    score = speedup / (1.0 + speedup)
    return {{
        "score": score,
        "speedup": speedup,
        "latency_us": total_lat,
        "ub_util": mean_ub_util,
    }}, "", worst_err, mean_ub_util


def main():
    t0 = time.perf_counter()
    hw_mode = _detect_backend()

    train_workloads = [
        (1, 512, 64, 8, 2, 16),
        (16, 1024, 128, 8, 1, 16),
        (32, 768, 128, 16, 4, 32),
    ]
    heldout_workloads = [
        (1, 1536, 128, 16, 2, 16),
        (24, 900, 128, 12, 3, 16),
        (64, 2048, 128, 16, 4, 32),
    ]
    train_num = [
        (101, 1, 53, 32, 4, 1, 16),
        (102, 4, 45, 32, 8, 2, 16),
    ]
    heldout_num = [
        (201, 1, 71, 32, 8, 1, 16),
        (202, 6, 59, 32, 6, 2, 16),
    ]

    tr, err, tr_err, _ = _eval_workloads(paged_attention_schedule, blocked_paged_attention, train_workloads, train_num)
    if err:
        print(MARKER + json.dumps({{"passed": False, "error": f"train: {{err}}"}}))
        return
    ho, err, ho_err, _ = _eval_workloads(paged_attention_schedule, blocked_paged_attention, heldout_workloads, heldout_num)
    if err:
        print(MARKER + json.dumps({{"passed": False, "error": f"heldout: {{err}}"}}))
        return

    # Mutation gate 1: UB-overflowing schedule MUST be rejected
    bad_ub_r, bad_ub_err, _, _ = _eval_workloads(
        lambda ql, kvl, hd, nqh, nkvh, bs=16, db=2: {{
            "block_m": min(max(16, ql), 64),
            "block_n": 128,
            "kv_group_pack": max(1, min(4, nqh // nkvh)),
            "double_buffer": True,
            "ub_tile_bytes": 400000,
            "online_softmax_fuse": True,
        }},
        blocked_paged_attention,
        [heldout_workloads[2]],
        [],
    )
    ub_gate_ok = (bad_ub_r is None and "UB overflow" in bad_ub_err)

    # Mutation gate 2: numerically wrong attention output MUST be rejected
    bad_num_r, bad_num_err, _, _ = _eval_workloads(
        paged_attention_schedule,
        lambda q, kc, vc, bt, kvl, sc, sp: [[[0.0] * len(q[0][0]) for _ in range(len(q[0]))] for _ in range(len(q))],
        [heldout_workloads[0]],
        [heldout_num[0]],
    )
    num_gate_ok = (bad_num_r is None and "numerical accuracy" in bad_num_err)
    mutation_passed = bool(ub_gate_ok and num_gate_ok)

    final_score = 0.4 * tr["score"] + 0.6 * ho["score"]
    ref_spec = paged_attention_schedule(16, 1024, 128, 16, 4, 16, 2)
    b0 = min(0.999, ho["ub_util"])
    b1 = min(0.999, (ref_spec["kv_group_pack"] / 4.0) * 0.5 + (0.5 if ref_spec["online_softmax_fuse"] else 0.0))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(MARKER + json.dumps({{
        "passed": bool(mutation_passed),
        "score": round(final_score, 6),
        "train_score": round(tr["score"], 6),
        "heldout_score": round(ho["score"], 6),
        "correctness": True,
        "mutation_passed": mutation_passed,
        "latency_ms": round(elapsed_ms, 3),
        "behavior": [round(b0, 4), round(b1, 4)],
        "metrics": {{
            "hardware_mode_is_npu": 1.0 if hw_mode == "npu_live" else 0.0,
            "heldout_speedup_vs_seed": round(ho["speedup"], 4),
            "heldout_latency_us": round(ho["latency_us"], 3),
            "mean_ub_utilization": round(ho["ub_util"], 4),
            "max_abs_err": max(tr_err, ho_err),
        }},
    }}))


if __name__ == "__main__":
    main()
'''


@register_target
class VLLMAscendTritonAttentionTarget(EvolutionTarget):
    name = "vllm_ascend_triton_attention"
    description = (
        "vLLM-Ascend Triton blocked PagedAttention tiling & Vector-Cube pipeline target "
        "(192KB UB gate + 1e-4 online-softmax accuracy lock)"
    )
    default_guard_profile = "vllm_ascend"

    def seed_code(self) -> str:
        return _SEED_TRITON_ATTENTION

    def task_instructions(self) -> str:
        return (
            "Optimize `paged_attention_schedule(q_len, kv_len, head_dim, num_q_heads, num_kv_heads, "
            "block_size=16, dtype_bytes=2)` and `blocked_paged_attention(query, k_cache, v_cache, "
            "block_table, kv_len, scale, schedule)` for Ascend 910B / Atlas A3 Triton PagedAttention.\n"
            "Hard invariants:\n"
            "  1) `ub_tile_bytes >= actual_ub_bytes` and `<= 196608` (192 KB Unified Buffer limit).\n"
            "  2) `kv_group_pack` evenly divides `num_q_heads // num_kv_heads`.\n"
            "  3) Numerical accuracy `max_abs_err <= 1e-4` against FP64 reference over non-contiguous paged KV blocks.\n"
            "Goal: maximize GQA KV-reuse (`kv_group_pack`), enable `double_buffer=True` and `online_softmax_fuse=True` "
            "for Vector-Cube pipeline overlap, and scale `(block_m, block_n)` up to the 192 KB UB ceiling.\n"
            "Do NOT import torch.cuda or add mutable module globals."
        )

    def evaluate(
        self,
        candidate_code: str,
        sandbox: SandboxBackend,
        *,
        enforce_mutation_gate: bool = True,
    ) -> EvalResult:
        run = sandbox.run_python(
            {"candidate.py": candidate_code, "harness.py": _TRITON_ATTENTION_HARNESS},
            "harness.py",
        )
        if run.exit_code != 0:
            return EvalResult(
                passed=False,
                score=0.0,
                error=f"sandbox exit={run.exit_code}: {(run.stderr or run.stdout)[-400:]}",
                stdout=run.stdout,
                stderr=run.stderr,
            )
        parsed = parse_result_marker(run.stdout)
        if parsed is None:
            return EvalResult(
                passed=False,
                score=0.0,
                error="triton_attention evaluator produced no structured result marker",
                stdout=run.stdout,
                stderr=run.stderr,
            )
        mutation_ok = bool(parsed.get("mutation_passed", False))
        passed = bool(parsed.get("passed", False)) and (mutation_ok if enforce_mutation_gate else True)
        beh = parsed.get("behavior") or [0.0, 0.0]
        return EvalResult(
            passed=passed,
            score=float(parsed.get("score", 0.0)) if passed else 0.0,
            train_score=float(parsed.get("train_score", 0.0)),
            heldout_score=float(parsed.get("heldout_score", 0.0)),
            correctness=bool(parsed.get("correctness", False)),
            mutation_passed=mutation_ok,
            latency_ms=float(parsed.get("latency_ms", 0.0)),
            metrics=dict(parsed.get("metrics") or {}),
            behavior=(float(beh[0]), float(beh[1])),
            error=str(parsed.get("error", "")),
            stdout=run.stdout,
            stderr=run.stderr,
        )
