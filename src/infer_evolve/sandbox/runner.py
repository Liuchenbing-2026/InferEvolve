# SPDX-License-Identifier: Apache-2.0
"""Isolated execution sandboxes: local resource-capped subprocess and remote HTTP worker."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional

TIMEOUT_EXIT_CODE = 124
MAX_OUTPUT_CHARS = 32768


@dataclass(frozen=True)
class SandboxRunResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False


class SandboxBackend(ABC):
    """Unified contract for running untrusted candidate evaluations safely."""

    @abstractmethod
    def run_python(
        self,
        files: Dict[str, str],
        entrypoint: str,
        *,
        timeout_s: Optional[float] = None,
    ) -> SandboxRunResult:
        """Materialize ``files`` in an isolated workspace and execute ``entrypoint``."""


class SubprocessSandbox(SandboxBackend):
    """Local temp-dir subprocess runner with wall-clock timeout and POSIX memory cap.

    Suitable for pure-Python dry runs, unit tests, and low-risk algorithmic benchmarks.
    For production RL/RSI executing arbitrary shell/kernel code on NPU clusters, use
    :class:`RemoteHTTPSandbox` pointing to a decoupled Docker/gVisor/KernelGYM node.
    """

    def __init__(
        self,
        *,
        timeout_s: float = 30.0,
        memory_limit_mb: int = 1024,
        python_executable: Optional[str] = None,
    ) -> None:
        self.timeout_s = float(timeout_s)
        self.memory_limit_mb = int(memory_limit_mb)
        self.python_executable = python_executable or sys.executable

    def _safe_write_files(self, workdir: str, files: Dict[str, str]) -> None:
        root = os.path.realpath(workdir)
        for rel_path, content in files.items():
            norm = os.path.normpath(rel_path)
            if os.path.isabs(rel_path) or norm in (".", "..") or norm.startswith(".." + os.sep):
                raise ValueError(f"workspace escape refused: {rel_path!r}")
            dest = os.path.realpath(os.path.join(root, norm))
            if not (dest == root or dest.startswith(root + os.sep)):
                raise ValueError(f"workspace escape refused: {rel_path!r}")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w", encoding="utf-8") as handle:
                handle.write(content)

    def run_python(
        self,
        files: Dict[str, str],
        entrypoint: str,
        *,
        timeout_s: Optional[float] = None,
    ) -> SandboxRunResult:
        limit = self.timeout_s if timeout_s is None else float(timeout_s)
        workdir = tempfile.mkdtemp(prefix="infer-evolve-sbx-")
        try:
            self._safe_write_files(workdir, files)
            entry_path = os.path.join(workdir, entrypoint)
            if not os.path.isfile(entry_path):
                return SandboxRunResult(1, "", f"missing entrypoint: {entrypoint}")

            clean_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONPATH": workdir,
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "HOME": workdir,
                "TMPDIR": workdir,
            }
            for passthrough in (
                "ASCEND_RT_VISIBLE_DEVICES",
                "ASCEND_HOME_PATH",
                "LD_LIBRARY_PATH",
                "CUDA_VISIBLE_DEVICES",
            ):
                if passthrough in os.environ:
                    clean_env[passthrough] = os.environ[passthrough]

            preexec = None
            if self.memory_limit_mb > 0 and sys.platform.startswith("linux"):
                import resource

                mem_bytes = self.memory_limit_mb * 1024 * 1024

                def _set_limits() -> None:
                    resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))

                preexec = _set_limits

            try:
                completed = subprocess.run(
                    [self.python_executable, "-s", entry_path],
                    cwd=workdir,
                    env=clean_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=limit,
                    preexec_fn=preexec,
                )
                return SandboxRunResult(
                    exit_code=int(completed.returncode),
                    stdout=(completed.stdout or "")[-MAX_OUTPUT_CHARS:],
                    stderr=(completed.stderr or "")[-MAX_OUTPUT_CHARS:],
                )
            except subprocess.TimeoutExpired as exc:
                out = exc.stdout.decode("utf-8", "ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                err = exc.stderr.decode("utf-8", "ignore") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                return SandboxRunResult(
                    exit_code=TIMEOUT_EXIT_CODE,
                    stdout=out[-MAX_OUTPUT_CHARS:],
                    stderr=(err + f"\n[sandbox timeout after {limit}s]")[-MAX_OUTPUT_CHARS:],
                    timed_out=True,
                )
        finally:
            shutil.rmtree(workdir, ignore_errors=True)


class RemoteHTTPSandbox(SandboxBackend):
    """Decoupled HTTP sandbox adapter for remote Docker / gVisor / KernelGYM NPU workers.

    POSTs ``{"files": {...}, "entrypoint": "...", "timeout_s": ...}`` to ``{url}/run``
    and expects ``{"exit_code": int, "stdout": str, "stderr": str, "timed_out": bool}``.
    """

    def __init__(
        self,
        url: str,
        *,
        api_key: str = "",
        timeout_s: float = 120.0,
    ) -> None:
        if not url:
            raise ValueError("RemoteHTTPSandbox requires a non-empty sandbox URL")
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = float(timeout_s)

    def run_python(
        self,
        files: Dict[str, str],
        entrypoint: str,
        *,
        timeout_s: Optional[float] = None,
    ) -> SandboxRunResult:
        limit = self.timeout_s if timeout_s is None else float(timeout_s)
        payload = json.dumps({"files": files, "entrypoint": entrypoint, "timeout_s": limit}).encode("utf-8")
        headers = {"Content-Type": "application/json", "User-Agent": "infer-evolve/0.1"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.url}/run", data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=limit + 15.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return SandboxRunResult(
                exit_code=int(data.get("exit_code", 1)),
                stdout=str(data.get("stdout", ""))[-MAX_OUTPUT_CHARS:],
                stderr=str(data.get("stderr", ""))[-MAX_OUTPUT_CHARS:],
                timed_out=bool(data.get("timed_out", False)),
            )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            return SandboxRunResult(1, "", f"remote sandbox error: {exc}")
