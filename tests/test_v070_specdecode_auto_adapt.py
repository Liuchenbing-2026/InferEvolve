# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit & integration tests for InferEvolve v0.7.0 SpecDecode Auto-Adaptation."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from infer_evolve import __version__
from infer_evolve.benchmark.bon_compare import BestOfNComparator
from infer_evolve.cli import main as cli_main
from infer_evolve.sandbox.runner import SubprocessSandbox
from infer_evolve.specdecode import (
    ModelFingerprintInspector,
    SpecDecodeAutoAdaptTarget,
    TrainInferContractVerifier,
    audit_python_source_for_ascend,
    inspect_builtin_profile,
    inspect_model_dir,
    list_builtin_profiles,
)
from infer_evolve.targets import get_target, list_targets


def _valid_plan_for(manifest, drafter: str = "dspark") -> dict:
    fit = manifest.get_drafter_fit(drafter)
    return {
        "drafter_family": drafter,
        "aux_hidden_state_layer_ids": list(fit.recommended_aux_layers),
        "block_size": fit.recommended_block_size,
        "num_speculative_tokens": fit.recommended_num_spec_tokens,
        "mask_token_id": manifest.recommended_mask_token_id,
        "verifier_norm_mode": "rmsnorm" if manifest.uses_final_norm else "identity",
        "draft_head_dim": manifest.head_dim,
        "rope_init_max_pos": min(manifest.max_position_embeddings, 32768),
        "export_bare_selector_codebook": drafter == "dflash2",
        "export_servable_model_type": "deepseek_v3" if drafter == "mtp" else "qwen3",
        "draft_attn_impl": "sdpa",
        "loss_weights": {"kl": 0.65, "tv_ce": 0.25, "confidence": 0.15 if drafter == "dspark" else 0.0, "vat": 0.1},
        "online_bubble_time": True,
        "kv_pool_isolation": "private_unshared" if manifest.requires_kv_bank_isolation else "shared",
        "aclgraph_mode": "full" if drafter != "xpress" else "eager",
        "enable_adaptive_verification": drafter != "xpress",
        "adaptive_survival_threshold": 0.35,
        "host_query_start_loc_sync": any(a in manifest.attention_families for a in ("qsa", "mla", "dsa")),
        "triton_block_size": 4096,
        "share_mega_moe_buffer": manifest.missing_dense_intermediate_size,
        "ignore_eos": False,
    }


class TestV070SpecDecodeAutoAdapt(unittest.TestCase):
    def test_version_and_target_registration(self) -> None:
        self.assertEqual(__version__, "0.7.0")
        names = [t["name"] for t in list_targets()]
        self.assertIn("specdecode_auto_adapt", names)
        target = get_target("specdecode_auto_adapt")
        self.assertIsInstance(target, SpecDecodeAutoAdaptTarget)

    def test_layer1_fingerprint_all_builtin_profiles(self) -> None:
        inspector = ModelFingerprintInspector()
        profiles = inspector.inspect_all_builtin()
        self.assertEqual(set(profiles.keys()), set(list_builtin_profiles()))

        # Qwen4-35B-A3B exact forensics
        q4 = profiles["qwen4_35b_a3b"]
        self.assertFalse(q4.uses_final_norm)
        self.assertIsNone(q4.final_norm_key)
        self.assertGreaterEqual(q4.decoy_norm_keys_count, 5)
        self.assertTrue(q4.nested_text_config)
        self.assertEqual(q4.num_hidden_layers, 40)
        self.assertEqual(q4.head_dim, 256)
        self.assertTrue(q4.non_default_head_dim)
        self.assertTrue(q4.missing_dense_intermediate_size)
        self.assertEqual(q4.recommended_mask_token_id, 248077)
        self.assertTrue(q4.requires_lazy_rope)
        self.assertGreater(q4.rope_prealloc_gib_risk, 9.0)
        self.assertTrue(q4.requires_kv_bank_isolation)
        self.assertIn("qsa", q4.attention_families)
        self.assertIn("gdn_mamba", q4.attention_families)
        self.assertIn("ple", q4.attention_families)
        gap_ids = {g.gap_id for g in q4.gaps}
        self.assertIn("GAP_NO_FINAL_NORM", gap_ids)
        self.assertIn("GAP_LONG_ROPE_PREALLOC", gap_ids)
        self.assertIn("GAP_HYBRID_KV_ISOLATION", gap_ids)

        # DeepSeek-V4.1 forensics: aux offset == 0 & non-standard Ascend quant index
        ds = profiles["deepseek_v41"]
        self.assertTrue(ds.uses_final_norm)
        self.assertEqual(ds.aux_layer_index_offset, 0)
        self.assertTrue(ds.uses_nonstandard_quant_index)
        self.assertTrue(ds.has_native_mtp)

        # Unseen held-out models: GLM-5-DSA & Gemma4-27B
        glm = profiles["glm5_dsa"]
        self.assertEqual(glm.aux_layer_index_offset, 1)
        self.assertIn("mla", glm.attention_families)
        self.assertIn("dsa", glm.attention_families)

        g4 = profiles["gemma4_27b"]
        self.assertIn("k_eq_v", g4.attention_families)
        self.assertIn("swa", g4.attention_families)

    def test_layer1_inspect_real_model_dirs_sharded_and_safetensors_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Sharded non-standard quant index directory
            sharded = Path(tmp) / "fake_qwen4_quant"
            sharded.mkdir()
            (sharded / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen4_moe",
                        "text_config": {
                            "model_type": "qwen4_moe_text",
                            "num_hidden_layers": 40,
                            "hidden_size": 2048,
                            "num_attention_heads": 16,
                            "head_dim": 256,
                            "vocab_size": 248320,
                            "max_position_embeddings": 1048576,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (sharded / "quant_model_weights.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.language_model.embed_tokens.weight": "shard-0.safetensors",
                            "lm_head.weight": "shard-1.safetensors",
                            "model.visual.merger.norm.weight": "shard-2.safetensors",
                        }
                    }
                ),
                encoding="utf-8",
            )
            m1 = inspect_model_dir(sharded)
            self.assertEqual(m1.source, "local_dir")
            self.assertFalse(m1.uses_final_norm)
            self.assertTrue(m1.uses_nonstandard_quant_index)
            self.assertEqual(m1.decoy_norm_keys_count, 1)

            # 2) Single binary .safetensors header parse (pure stdlib, zero torch/safetensors pkg)
            single = Path(tmp) / "fake_qwen3_single"
            single.mkdir()
            (single / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3",
                        "num_hidden_layers": 28,
                        "hidden_size": 3072,
                        "num_attention_heads": 24,
                        "vocab_size": 151936,
                    }
                ),
                encoding="utf-8",
            )
            header_bytes = json.dumps(
                {
                    "__metadata__": {"format": "pt"},
                    "model.embed_tokens.weight": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 32]},
                    "model.norm.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [32, 40]},
                    "lm_head.weight": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [40, 72]},
                }
            ).encode("utf-8")
            with (single / "model.safetensors").open("wb") as fh:
                fh.write(struct.pack("<Q", len(header_bytes)))
                fh.write(header_bytes)
                fh.write(b"\x00" * 72)

            m2 = inspect_model_dir(single)
            self.assertTrue(m2.uses_final_norm)
            self.assertEqual(m2.final_norm_key, "model.norm.weight")
            self.assertFalse(m2.uses_nonstandard_quant_index)

    def test_layer2_contract_verifier_pass_and_anti_fake_green_red_cases(self) -> None:
        verifier = TrainInferContractVerifier()
        q4 = inspect_builtin_profile("qwen4_35b_a3b")

        # Valid plans for dspark, dflash2, dspine all PASS with exact L1 parity
        for fam in ("dspark", "dflash2", "dspine"):
            plan = _valid_plan_for(q4, fam)
            rep = verifier.verify_plan(q4, plan, run_l1_synthetic=True)
            self.assertTrue(rep.passed, f"{fam} failed: {[c for c in rep.checks if not c.passed]}")
            assert rep.l1_receipt is not None
            self.assertEqual(rep.l1_receipt.verifier_max_logit_err, 0.0)
            self.assertEqual(rep.l1_receipt.verifier_greedy_agreement, 1.0)
            self.assertLess(rep.l1_receipt.train_loss_after, rep.l1_receipt.train_loss_before)
            self.assertTrue(rep.l1_receipt.anti_fake_green_verified)
            self.assertGreater(rep.l1_receipt.counterfactual_rmsnorm_max_err, 0.5)

        # RED Case 1: wrong RMSNorm on NO_FINAL_NORM Qwen4 -> both C02 & L1 synthetic catch it!
        bad_norm = _valid_plan_for(q4, "dspark")
        bad_norm["verifier_norm_mode"] = "rmsnorm"
        rep1 = verifier.verify_plan(q4, bad_norm, run_l1_synthetic=True)
        self.assertFalse(rep1.passed)
        failed_ids1 = {c.check_id for c in rep1.checks if not c.passed}
        self.assertIn("C02_VERIFIER_NORM_CONTRACT", failed_ids1)
        self.assertIn("L1_SYNTHETIC_ROUNDTRIP_PARITY", failed_ids1)
        assert rep1.l1_receipt is not None
        self.assertGreater(rep1.l1_receipt.verifier_max_logit_err, 0.5)

        # RED Case 2: DFlash2 missing bare codebook export (.weight leak -> commit 4575bb7)
        bad_cb = _valid_plan_for(q4, "dflash2")
        bad_cb["export_bare_selector_codebook"] = False
        rep2 = verifier.verify_plan(q4, bad_cb, run_l1_synthetic=True)
        self.assertFalse(rep2.passed)
        failed_ids2 = {c.check_id for c in rep2.checks if not c.passed}
        self.assertIn("C06_DFLASH2_BARE_CODEBOOK_EXPORT", failed_ids2)
        self.assertIn("L1_SYNTHETIC_ROUNDTRIP_PARITY", failed_ids2)
        assert rep2.l1_receipt is not None
        self.assertIn("candidate_selector.predecessor_codebook", rep2.l1_receipt.missing_keys)
        self.assertIn("candidate_selector.predecessor_codebook.weight", rep2.l1_receipt.unexpected_keys)

        # RED Case 3: Hybrid KV shared bank, 1M RoPE cap exceeded, internal model_type, UB overflow, ignore_eos
        bad_multi = _valid_plan_for(q4, "dspine")
        bad_multi["kv_pool_isolation"] = "shared"
        bad_multi["rope_init_max_pos"] = 1048576
        bad_multi["export_servable_model_type"] = "dspine"
        bad_multi["triton_block_size"] = 16384
        bad_multi["ignore_eos"] = True
        bad_multi["num_speculative_tokens"] = 10  # violates block_size == 1 + K for DSpine
        rep3 = verifier.verify_plan(q4, bad_multi, run_l1_synthetic=False)
        failed_ids3 = {c.check_id for c in rep3.checks if not c.passed}
        self.assertTrue(
            {
                "C05_LAZY_ROPE_PREALLOC_CAP",
                "C07_SERVABLE_EXPORT_MODEL_TYPE",
                "C08_BLOCK_SIZE_SPEC_TOKENS_INVARIANT",
                "C09_HYBRID_KV_BANK_ISOLATION",
                "C12_ASCEND_TRITON_UB_LIMIT",
                "C14_NATURAL_EOS_LOCK",
            }.issubset(failed_ids3)
        )

    def test_layer2_static_ascend_triton_redline_audit(self) -> None:
        bad_src = (
            "import patch_triton\n"
            "import torch\n"
            "x = torch.compile(create_block_mask)\n"
            "def f(a):\n"
            "    v = getattr(super(), 'foo', None)\n"
            "    y = tl.float64(a)\n"
            "    z = tldevice.log1p(y)\n"
            "    cfg = {'ignore_eos': True}\n"
            "    return v, z, cfg\n"
        )
        checks = audit_python_source_for_ascend(bad_src, filename="bad_kernel.py")
        failed = {c.check_id for c in checks if not c.passed}
        self.assertTrue(
            {
                "L0_NO_PATCH_TRITON",
                "L0_TRITON_NO_FP64",
                "L0_TRITON_NO_DEVICE_LOG1P",
                "L0_DUAL_BASELINE_EXPLICIT_VERSION",
                "L0_NO_IGNORE_EOS_CHEAT",
                "L0_NO_UNCONDITIONAL_COMPILE_BLOCK_MASK",
            }.issubset(failed)
        )

    def test_layer3_target_seed_and_cli_e2e_adaptation_with_scaffold_and_html(self) -> None:
        target = SpecDecodeAutoAdaptTarget(primary_manifest=inspect_builtin_profile("qwen4_35b_a3b"))
        seed_eval = target.evaluate(target.seed_code(), SubprocessSandbox())
        self.assertTrue(seed_eval.passed, seed_eval.error)
        self.assertGreater(seed_eval.score, 0.25)
        self.assertEqual(seed_eval.metrics["contracts_passed"], 5)

        with tempfile.TemporaryDirectory() as tmp:
            # 1) CLI inspect-specdecode
            insp_out = Path(tmp) / "inspect.json"
            rc_insp = cli_main(
                [
                    "inspect-specdecode",
                    "--profile",
                    "qwen4_35b_a3b",
                    "--drafter",
                    "dflash2",
                    "--output",
                    str(insp_out),
                ]
            )
            self.assertEqual(rc_insp, 0)
            insp_data = json.loads(insp_out.read_text(encoding="utf-8"))
            self.assertTrue(insp_data["contract_report"]["passed"])

            # 2) CLI adapt-specdecode (full AdaEvolve + L0/L1 gate + AB/BA + scaffold + bilingual HTML)
            adapt_dir = Path(tmp) / "adapt_out"
            rc_adapt = cli_main(
                [
                    "adapt-specdecode",
                    "--profile",
                    "qwen4_35b_a3b",
                    "--drafter",
                    "auto",
                    "--concurrency",
                    "1,2,4,8",
                    "--budget",
                    "6",
                    "--islands",
                    "2",
                    "--abba-pairs",
                    "6",
                    "--output-dir",
                    str(adapt_dir),
                ]
            )
            self.assertEqual(rc_adapt, 0)

            summary = json.loads((adapt_dir / "run_summary.json").read_text(encoding="utf-8"))
            self.assertGreater(summary["best_score"], summary["seed_score"] + 0.15)
            self.assertGreater(summary["best_heldout"], 0.65)
            self.assertEqual(summary["adjudication"]["verdict"], "PASS")
            self.assertGreater(summary["best_metrics"]["mean_speedup_vs_ar"], 2.3)

            # Verify all 6 scaffold artifacts + bilingual HTML report exist and are clean
            scaffold = summary["scaffold"]
            for key in (
                "manifest_json",
                "contract_audit_json",
                "best_plan_matrix_json",
                "verl_speco_train_recipe",
                "vllm_ascend_serve_and_bench",
                "adaptation_blueprint_md",
            ):
                p = Path(scaffold[key])
                self.assertTrue(p.is_file(), f"Missing scaffold artifact: {key}")
                self.assertGreater(p.stat().st_size, 100)

            html_text = Path(summary["html_report_path"]).read_text(encoding="utf-8")
            self.assertIn("toggleLang()", html_text)
            self.assertIn("Qwen4-35B-A3B", html_text)
            self.assertIn("GLM-5-DSA", html_text)
            self.assertIn("Gemma4-27B", html_text)
            self.assertIn("<svg", html_text)

            # 3) Compatible with BestOfNComparator out of the box
            bon_dir = Path(tmp) / "bon_specdecode"
            comp = BestOfNComparator(
                target_name="specdecode_auto_adapt",
                eval_budget=4,
                num_trials=1,
                num_islands=2,
                output_dir=str(bon_dir),
            )
            bon_report = comp.run(verbose=False)
            self.assertGreater(bon_report.mean_evo_best_score, bon_report.seed_score + 0.15)

    def test_phase2_live_npu_bridge_dryrun_and_target_hook(self) -> None:
        import subprocess
        import sys

        bridge = Path(__file__).resolve().parent.parent / "scripts" / "specdecode_npu_bridge.py"
        self.assertTrue(bridge.is_file())
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "bridge_receipt.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(bridge),
                    "--mode",
                    "dryrun",
                    "--builtin-profile",
                    "qwen4_35b_a3b",
                    "--drafter-family",
                    "dspark",
                    "--output-json",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            receipt = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(receipt["ok"])
            self.assertEqual(receipt["execution_mode"], "dryrun_bridge")
            self.assertTrue(receipt["stage1_fingerprint_contract"]["passed"])
            self.assertTrue(receipt["stage1_fingerprint_contract"]["anti_fake_green_verified"])

            # Wire bridge directly into SpecDecodeAutoAdaptTarget._run_live_eval_hook
            live_cmd = f"{sys.executable} {bridge} --mode dryrun --builtin-profile qwen3_8b --drafter-family dflash2"
            target = SpecDecodeAutoAdaptTarget(live_eval_cmd=live_cmd)
            res = target.evaluate(target.seed_code(), SubprocessSandbox())
            self.assertTrue(res.passed, msg=res.error)
            self.assertEqual(res.metrics["execution_mode"], "npu_live")


if __name__ == "__main__":
    unittest.main()
