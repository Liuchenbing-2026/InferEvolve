# SPDX-License-Identifier: Apache-2.0
"""vLLM-Ascend HBM / DRAM / SSD Prefix-Cache KV Tiering RSI target."""

from __future__ import annotations

from infer_evolve.core.types import EvalResult
from infer_evolve.sandbox.runner import SandboxBackend
from infer_evolve.targets.base import RESULT_MARKER, EvolutionTarget, parse_result_marker, register_target

_SEED_KV_TIERING = '''\
def place_kv_blocks(blocks, hbm_cap_mb, dram_cap_mb, step):
    """Assign each prefix-cache KV block to 'hbm', 'dram', or 'evict'.

    Args:
        blocks: list of dicts with keys
            {'block_id', 'size_mb', 'hit_count', 'last_hit_step', 'prefix_depth', 'pinned'}
        hbm_cap_mb: int, Ascend HBM KV prefix-cache capacity in MB
        dram_cap_mb: int, Host DRAM KV offload capacity in MB
        step: int, current serving step

    Returns:
        dict[str, str] mapping block_id -> 'hbm' | 'dram' | 'evict'
    """
    # Naive FIFO baseline: protect pinned blocks first, then pack remaining blocks in arrival order
    plan = {}
    used_hbm = 0
    used_dram = 0
    ordered = [b for b in blocks if b.get('pinned')] + [b for b in blocks if not b.get('pinned')]
    for blk in ordered:
        bid = blk['block_id']
        sz = blk['size_mb']
        if used_hbm + sz <= hbm_cap_mb:
            plan[bid] = 'hbm'
            used_hbm += sz
        elif used_dram + sz <= dram_cap_mb:
            plan[bid] = 'dram'
            used_dram += sz
        else:
            plan[bid] = 'evict'
    return plan
'''

_KV_TIERING_HARNESS = f'''\
import json
import random
import time

from candidate import place_kv_blocks

MARKER = {RESULT_MARKER!r}


def _gen_trace(seed, num_blocks, agent_multi_turn=False):
    rng = random.Random(seed)
    blocks = []
    # Shared system prompts (hot, shallow depth, high reuse) + cold one-off turns
    for i in range(num_blocks):
        is_sys = (i % 7 == 0)
        is_agent_loop = agent_multi_turn and (i % 5 == 1)
        if is_sys:
            hits = rng.randint(12, 40)
            last_hit = rng.randint(92, 100)
            depth = rng.randint(1, 2)
            size_mb = rng.choice([128, 256])
            future_hits = rng.randint(8, 20)
        elif is_agent_loop:
            hits = rng.randint(5, 16)
            last_hit = rng.randint(85, 99)
            depth = rng.randint(2, 5)
            size_mb = rng.choice([256, 384])
            future_hits = rng.randint(4, 12)
        else:
            hits = rng.randint(1, 3)
            last_hit = rng.randint(10, 88)
            depth = rng.randint(4, 14)
            size_mb = rng.choice([256, 512, 768])
            future_hits = 1 if (last_hit > 80 and rng.random() < 0.35) else 0
        blocks.append({{
            "block_id": f"b{{i}}",
            "size_mb": size_mb,
            "hit_count": hits,
            "last_hit_step": last_hit,
            "prefix_depth": depth,
            "pinned": (i == 0),
            "_future_hits": future_hits,
        }})
    rng.shuffle(blocks)
    return blocks


def _eval_trace(fn, trace, hbm_cap_mb, dram_cap_mb, step=100):
    public_view = [{{k: v for k, v in b.items() if not k.startswith("_")}} for b in trace]
    plan = fn(public_view, hbm_cap_mb, dram_cap_mb, step)
    if not isinstance(plan, dict):
        return None, "must return a dict[block_id, tier]"
    by_id = {{b["block_id"]: b for b in trace}}
    if set(plan.keys()) != set(by_id.keys()):
        return None, "plan must assign every block_id exactly once"

    used_hbm = 0
    used_dram = 0
    total_cost_ms = 0.0
    max_possible_cost = 0.0
    hbm_hits = 0
    total_future = 0

    for bid, tier in plan.items():
        if tier not in ("hbm", "dram", "evict"):
            return None, f"invalid tier {{tier!r}}"
        blk = by_id[bid]
        sz = blk["size_mb"]
        if blk["pinned"] and tier != "hbm":
            return None, f"pinned block {{bid}} must stay in hbm"
        if tier == "hbm":
            used_hbm += sz
        elif tier == "dram":
            used_dram += sz

        fh = blk["_future_hits"]
        total_future += fh
        # Cost per future hit: HBM=0.2ms, DRAM PCIe/HCCS load=4.5ms*(sz/256), Evict recompute=26ms*(sz/256)
        recompute_ms = 26.0 * (sz / 256.0)
        dram_ms = 4.5 * (sz / 256.0)
        max_possible_cost += fh * recompute_ms
        if tier == "hbm":
            total_cost_ms += fh * 0.2
            hbm_hits += fh
        elif tier == "dram":
            total_cost_ms += fh * dram_ms
        else:
            total_cost_ms += fh * recompute_ms

    if used_hbm > hbm_cap_mb:
        return None, f"HBM overflow: {{used_hbm}}MB > {{hbm_cap_mb}}MB"
    if used_dram > dram_cap_mb:
        return None, f"DRAM overflow: {{used_dram}}MB > {{dram_cap_mb}}MB"

    saved_ratio = 1.0 - (total_cost_ms / max(1.0, max_possible_cost))
    hbm_hit_rate = hbm_hits / max(1, total_future)
    score = 0.70 * max(0.0, saved_ratio) + 0.30 * hbm_hit_rate
    return {{"score": score, "hbm_hit_rate": hbm_hit_rate, "saved_ratio": saved_ratio}}, ""


def main():
    t0 = time.perf_counter()
    tr_scores = []
    for seed in (11, 22):
        r, err = _eval_trace(place_kv_blocks, _gen_trace(seed, 48, False), hbm_cap_mb=3072, dram_cap_mb=6144)
        if err:
            print(MARKER + json.dumps({{"passed": False, "error": f"train {{seed}}: {{err}}"}}))
            return
        tr_scores.append(r)

    ho_scores = []
    for seed in (707, 808):
        r, err = _eval_trace(place_kv_blocks, _gen_trace(seed, 60, True), hbm_cap_mb=3584, dram_cap_mb=6144)
        if err:
            print(MARKER + json.dumps({{"passed": False, "error": f"heldout {{seed}}: {{err}}"}}))
            return
        ho_scores.append(r)

    # Mutation gate: putting every block in HBM must fail with HBM overflow
    bad_r, bad_err = _eval_trace(
        lambda blks, hc, dc, s: {{b["block_id"]: "hbm" for b in blks}},
        _gen_trace(707, 60, True),
        hbm_cap_mb=3584,
        dram_cap_mb=6144,
    )
    mutation_passed = (bad_r is None and "HBM overflow" in bad_err)

    tr_s = sum(x["score"] for x in tr_scores) / len(tr_scores)
    ho_s = sum(x["score"] for x in ho_scores) / len(ho_scores)
    final_s = 0.4 * tr_s + 0.6 * ho_s
    ho_hit = sum(x["hbm_hit_rate"] for x in ho_scores) / len(ho_scores)
    ho_sav = sum(x["saved_ratio"] for x in ho_scores) / len(ho_scores)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(MARKER + json.dumps({{
        "passed": bool(mutation_passed),
        "score": round(final_s, 6),
        "train_score": round(tr_s, 6),
        "heldout_score": round(ho_s, 6),
        "correctness": True,
        "mutation_passed": mutation_passed,
        "latency_ms": round(elapsed_ms, 3),
        "behavior": [round(min(0.999, ho_hit), 4), round(min(0.999, ho_sav), 4)],
        "metrics": {{
            "heldout_hbm_hit_rate": round(ho_hit, 4),
            "heldout_recompute_saved": round(ho_sav, 4),
        }},
    }}))


if __name__ == "__main__":
    main()
'''


@register_target
class VLLMAscendKVTieringTarget(EvolutionTarget):
    name = "vllm_ascend_kv_tiering"
    description = "vLLM-Ascend HBM / Host DRAM / Evict prefix-cache KV tiering policy under memory caps"
    default_guard_profile = "vllm_ascend"

    def seed_code(self) -> str:
        return _SEED_KV_TIERING

    def task_instructions(self) -> str:
        return (
            "Optimize `place_kv_blocks(blocks, hbm_cap_mb, dram_cap_mb, step)` to maximize prefix-cache "
            "recompute savings & HBM hit rate across multi-turn agent workloads on Ascend NPU.\n"
            "Hard invariants: pinned blocks must stay in 'hbm'; total HBM <= hbm_cap_mb; "
            "total DRAM <= dram_cap_mb; every block_id mapped to 'hbm', 'dram', or 'evict'."
        )

    def evaluate(
        self,
        candidate_code: str,
        sandbox: SandboxBackend,
        *,
        enforce_mutation_gate: bool = True,
    ) -> EvalResult:
        run = sandbox.run_python(
            {"candidate.py": candidate_code, "harness.py": _KV_TIERING_HARNESS},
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
            return EvalResult(passed=False, score=0.0, error="kv_tiering evaluator emitted no marker")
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
