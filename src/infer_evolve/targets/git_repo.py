# SPDX-License-Identifier: Apache-2.0
"""Real Git repository evolution target using isolated git worktrees.

Enables InferEvolve to evolve real files inside local checkouts of vLLM-Ascend,
vLLM, SGLang, or Triton repositories without ever mutating the primary working tree.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from infer_evolve.core.multipatch import is_multifile_bundle, pack_multifile_bundle, unpack_multifile_bundle
from infer_evolve.core.types import EvalResult
from infer_evolve.sandbox.runner import SandboxBackend
from infer_evolve.targets.base import EvolutionTarget, parse_result_marker


class GitRepoEvolutionTarget(EvolutionTarget):
    """Evolves one or more real files inside a Git repository using an ephemeral ``git worktree``.

    For every candidate:
      1. Creates an isolated detached ``git worktree`` at ``base_ref`` (never modifies the user's repo).
      2. Writes the mutated file(s) into the isolated worktree (with workspace-escape check).
      3. Runs ``eval_cmd`` (and optional ``heldout_cmd``) inside the worktree.
      4. Parses either ``__INFER_EVOLVE_RESULT__<json>`` OR ``metric_regex`` from stdout.
      5. Tears down and prunes the ephemeral worktree cleanly in ``finally``.
    """

    name = "git_repo"
    description = "Evolve one or more real target files inside any Git repository using isolated git worktrees"
    default_guard_profile = "vllm_ascend"

    def __init__(
        self,
        *,
        repo_path: str,
        target_relpath: str = "",
        target_relpaths: Sequence[str] = (),
        eval_cmd: str,
        heldout_cmd: str = "",
        base_ref: str = "HEAD",
        metric_regex: str = r"SCORE\s*=\s*([0-9]+(?:\.[0-9]+)?)",
        higher_is_better: bool = True,
        instructions: str = "",
        timeout_s: float = 120.0,
        guard_profile: str = "vllm_ascend",
    ) -> None:
        self.repo_path = Path(repo_path).resolve()
        if not self.repo_path.is_dir():
            raise ValueError(f"repo_path does not exist: {self.repo_path}")
        paths = [p for p in target_relpaths if p]
        if target_relpath and target_relpath not in paths:
            paths.insert(0, target_relpath)
        if not paths:
            raise ValueError("GitRepoEvolutionTarget requires target_relpath or target_relpaths")
        self.target_relpaths: Tuple[str, ...] = tuple(paths)
        self.target_relpath = self.target_relpaths[0]
        self.eval_cmd = eval_cmd
        self.heldout_cmd = heldout_cmd
        self.base_ref = base_ref
        self.metric_re = re.compile(metric_regex)
        self.higher_is_better = bool(higher_is_better)
        self._instructions = instructions
        self.timeout_s = float(timeout_s)
        self.default_guard_profile = guard_profile

        self._target_abs_map: Dict[str, Path] = {}
        for rel in self.target_relpaths:
            abs_p = self._safe_resolve(self.repo_path, rel)
            if not abs_p.is_file():
                raise ValueError(f"target file not found in repo: {rel}")
            self._target_abs_map[rel] = abs_p
        self._target_abs = self._target_abs_map[self.target_relpath]

    @staticmethod
    def _safe_resolve(root: Path, rel_path: str) -> Path:
        root_real = os.path.realpath(str(root))
        norm = os.path.normpath(rel_path)
        if os.path.isabs(rel_path) or norm in (".", "..") or norm.startswith(".." + os.sep):
            raise ValueError(f"path escape refused: {rel_path!r}")
        dest = os.path.realpath(os.path.join(root_real, norm))
        if not (dest == root_real or dest.startswith(root_real + os.sep)):
            raise ValueError(f"path escape refused: {rel_path!r}")
        return Path(dest)

    def seed_code(self) -> str:
        if len(self.target_relpaths) == 1:
            return self._target_abs.read_text(encoding="utf-8")
        return pack_multifile_bundle(
            {rel: path.read_text(encoding="utf-8") for rel, path in self._target_abs_map.items()}
        )

    def task_instructions(self) -> str:
        if self._instructions:
            return self._instructions
        direction = "maximize" if self.higher_is_better else "minimize"
        if len(self.target_relpaths) > 1:
            listed = ", ".join(f"`{p}`" for p in self.target_relpaths)
            return (
                f"Jointly optimize files {listed} in repository `{self.repo_path.name}` to {direction} "
                f"the benchmark metric measured by `{self.eval_cmd}`.\n"
                "Format edits with `=== FILE: <relpath> ===` headers followed by SEARCH/REPLACE hunks.\n"
                "Preserve all public interfaces, pass all tests, and respect engineering redlines."
            )
        return (
            f"Optimize `{self.target_relpath}` in repository `{self.repo_path.name}` to {direction} "
            f"the benchmark metric measured by `{self.eval_cmd}`.\n"
            "Preserve all public interfaces, pass all unit/regression tests, and respect engineering redlines."
        )

    def _run_cmd(self, cmd: str, cwd: Path) -> Tuple[int, str, str]:
        argv: Sequence[str] = shlex.split(cmd)
        if not argv:
            return 1, "", "empty evaluation command"
        try:
            proc = subprocess.run(
                list(argv),
                cwd=str(cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=self.timeout_s,
                env=dict(os.environ),
            )
            return int(proc.returncode), proc.stdout or "", proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode("utf-8", "ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode("utf-8", "ignore") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return 124, out, err + f"\n[git_repo eval timeout after {self.timeout_s}s]"

    def _extract_score(self, stdout: str) -> Tuple[Optional[float], Optional[Dict[str, object]]]:
        parsed = parse_result_marker(stdout)
        if parsed is not None:
            if not parsed.get("passed", True):
                return None, parsed
            raw = float(parsed.get("score", 0.0))
            return (raw if self.higher_is_better else 1.0 / (1.0 + max(0.0, raw))), parsed
        matches = self.metric_re.findall(stdout)
        if not matches:
            return None, None
        raw_val = float(matches[-1])
        score = raw_val if self.higher_is_better else (1.0 / (1.0 + max(0.0, raw_val)))
        return score, {"raw_metric": raw_val}

    def evaluate(
        self,
        candidate_code: str,
        sandbox: SandboxBackend,  # noqa: ARG002 - uses isolated git worktree
        *,
        enforce_mutation_gate: bool = True,  # noqa: ARG002
    ) -> EvalResult:
        t0 = time.perf_counter()
        tmp_parent = tempfile.mkdtemp(prefix="infer-evolve-wt-")
        wt_dir = Path(tmp_parent) / "worktree"
        use_git_wt = (self.repo_path / ".git").exists()

        try:
            if use_git_wt:
                add = subprocess.run(
                    ["git", "-C", str(self.repo_path), "worktree", "add", "--detach", str(wt_dir), self.base_ref],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=30.0,
                )
                if add.returncode != 0:
                    return EvalResult(
                        passed=False,
                        score=0.0,
                        error=f"git worktree add failed: {(add.stderr or add.stdout)[-300:]}",
                    )
            else:
                shutil.copytree(self.repo_path, wt_dir)

            if len(self.target_relpaths) > 1 or is_multifile_bundle(candidate_code):
                file_map = unpack_multifile_bundle(candidate_code)
                for rel, content in file_map.items():
                    dest_file = self._safe_resolve(wt_dir, rel)
                    dest_file.write_text(content, encoding="utf-8")
            else:
                dest_file = self._safe_resolve(wt_dir, self.target_relpath)
                dest_file.write_text(candidate_code, encoding="utf-8")

            rc, out, err = self._run_cmd(self.eval_cmd, wt_dir)
            if rc != 0:
                return EvalResult(
                    passed=False,
                    score=0.0,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    error=f"eval_cmd exit={rc}: {(err or out)[-400:]}",
                    stdout=out[-4000:],
                    stderr=err[-4000:],
                )
            train_score, tr_meta = self._extract_score(out)
            if train_score is None:
                return EvalResult(
                    passed=False,
                    score=0.0,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    error="eval_cmd succeeded but emitted no parseable score marker or regex match",
                    stdout=out[-4000:],
                    stderr=err[-4000:],
                )

            heldout_score = train_score
            if self.heldout_cmd:
                h_rc, h_out, h_err = self._run_cmd(self.heldout_cmd, wt_dir)
                if h_rc != 0:
                    return EvalResult(
                        passed=False,
                        score=0.0,
                        train_score=train_score,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                        error=f"heldout_cmd exit={h_rc}: {(h_err or h_out)[-400:]}",
                        stdout=h_out[-4000:],
                        stderr=h_err[-4000:],
                    )
                hs, _ = self._extract_score(h_out)
                if hs is None:
                    return EvalResult(
                        passed=False,
                        score=0.0,
                        train_score=train_score,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                        error="heldout_cmd emitted no parseable score",
                    )
                heldout_score = hs

            final_score = 0.4 * train_score + 0.6 * heldout_score
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            b0 = min(0.999, max(0.0, final_score / (1.0 + abs(final_score))))
            b1 = min(0.999, max(0.0, len(candidate_code.splitlines()) / 200.0))
            metrics: Dict[str, float] = {}
            if tr_meta and isinstance(tr_meta.get("raw_metric"), (int, float)):
                metrics["raw_metric"] = float(tr_meta["raw_metric"])
            return EvalResult(
                passed=True,
                score=round(final_score, 6),
                train_score=round(train_score, 6),
                heldout_score=round(heldout_score, 6),
                correctness=True,
                mutation_passed=True,
                latency_ms=elapsed_ms,
                metrics=metrics,
                behavior=(round(b0, 4), round(b1, 4)),
                stdout=out[-4000:],
                stderr=err[-4000:],
            )
        finally:
            if use_git_wt:
                subprocess.run(
                    ["git", "-C", str(self.repo_path), "worktree", "remove", "--force", str(wt_dir)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=20.0,
                )
            shutil.rmtree(tmp_parent, ignore_errors=True)
