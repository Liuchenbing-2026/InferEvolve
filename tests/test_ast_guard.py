# SPDX-License-Identifier: Apache-2.0
"""Tests for InferenceASTGuard: inference-engine redlines and anti-brittle verifier checks."""

from __future__ import annotations

import unittest

from infer_evolve.guards.ast_guard import InferenceASTGuard


class TestInferenceASTGuard(unittest.TestCase):
    def test_vllm_ascend_accepts_clean_candidate(self) -> None:
        code = (
            "CONST_LIMIT = 128\n"
            "def schedule_step(waiting, running, free_blocks, max_tokens_budget, block_size):\n"
            "    return {'decode': [], 'prefill': []}\n"
        )
        rep = InferenceASTGuard("vllm_ascend").check_candidate(code)
        self.assertTrue(rep.passed, rep.summary())
        self.assertEqual(rep.violations, [])

    def test_blocks_mutable_module_global(self) -> None:
        code = "cache = {}\ndef f(x):\n    cache[x] = 1\n    return x\n"
        rep = InferenceASTGuard("vllm_ascend").check_candidate(code)
        self.assertFalse(rep.passed)
        self.assertIn("no_module_mutable_global", {v.rule for v in rep.violations})

    def test_blocks_hardcoded_model_branch(self) -> None:
        code = "def is_deepseek_v3_r1(cfg):\n    return True\n"
        rep = InferenceASTGuard("vllm_ascend").check_candidate(code)
        self.assertFalse(rep.passed)
        self.assertIn("no_model_hardcoding", {v.rule for v in rep.violations})

    def test_blocks_torch_cuda_leak_on_npu_profile(self) -> None:
        code = "import torch\ndef sync():\n    torch.cuda.synchronize()\n"
        rep_npu = InferenceASTGuard("vllm_ascend").check_candidate(code)
        self.assertFalse(rep_npu.passed)
        self.assertIn("no_cuda_leak_on_npu", {v.rule for v in rep_npu.violations})

        rep_generic = InferenceASTGuard("generic").check_candidate(code)
        self.assertTrue(rep_generic.passed)

    def test_blocks_unsafe_import_and_eval(self) -> None:
        code = "import socket\ndef f(x):\n    return eval(x)\n"
        rep = InferenceASTGuard("generic").check_candidate(code)
        self.assertFalse(rep.passed)
        rules = {v.rule for v in rep.violations}
        self.assertIn("unsafe_import", rules)
        self.assertIn("unsafe_call", rules)

    def test_warns_on_310p_naming_without_failing(self) -> None:
        code = "def hint():\n    return 'runs on 310P'\n"
        rep = InferenceASTGuard("vllm_ascend").check_candidate(code)
        self.assertTrue(rep.passed)
        self.assertIn("naming_hint", {w.rule for w in rep.warnings})

    def test_verifier_guard_rejects_brittle_patterns_and_allows_semantic_checks(self) -> None:
        guard = InferenceASTGuard("verifier")

        bad_source = "assert open('a.py').read() == 'import os\\ndef f(): pass'\n"
        self.assertIn("brittle_source_eq", {v.rule for v in guard.check_verifier_script(bad_source).violations})

        bad_size = "import os\nassert os.path.getsize('out.json') == 421\n"
        self.assertIn("brittle_size_or_hash_eq", {v.rule for v in guard.check_verifier_script(bad_size).violations})

        bad_hash = "import hashlib\nassert hashlib.sha256(b'x').hexdigest() == 'abc123'\n"
        self.assertIn("brittle_size_or_hash_eq", {v.rule for v in guard.check_verifier_script(bad_hash).violations})

        bad_bytes = "assert open('f', 'rb').read() == b'\\x00\\x01'\n"
        self.assertIn("brittle_raw_bytes_eq", {v.rule for v in guard.check_verifier_script(bad_bytes).violations})

        good_verifier = (
            "import os, json\n"
            "assert os.path.getsize('out.json') > 0\n"
            "data = json.load(open('out.json'))\n"
            "assert data['status'] == 'ok'\n"
        )
        rep = guard.check_verifier_script(good_verifier)
        self.assertTrue(rep.passed, rep.summary())


if __name__ == "__main__":
    unittest.main()
