# SPDX-License-Identifier: Apache-2.0
"""Command-line interface for InferEvolve."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import List, Optional

from infer_evolve import __version__
from infer_evolve.core.engine import RSIEngine
from infer_evolve.core.types import RunConfig
from infer_evolve.guards.ast_guard import InferenceASTGuard
from infer_evolve.sandbox.worker_server import serve_forever
from infer_evolve.targets import list_targets


def _load_config(path: str) -> RunConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if "grid_bins" in raw and isinstance(raw["grid_bins"], list):
        raw["grid_bins"] = tuple(raw["grid_bins"])
    return RunConfig(**raw)


def _cmd_demo(args: argparse.Namespace) -> int:
    cfg = RunConfig(
        target=args.target,
        output_dir=args.output_dir,
        generations=args.generations,
        children_per_gen=args.children,
        num_islands=2,
        guard_profile="vllm_ascend",
    )
    summary = RSIEngine(cfg).run(verbose=True)
    print("\n=== InferEvolve Demo Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.base_url:
        cfg.llm_base_url = args.base_url
    if args.model:
        cfg.llm_model = args.model
    summary = RSIEngine(cfg).run(verbose=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_guard(args: argparse.Namespace) -> int:
    source = Path(args.file).read_text(encoding="utf-8")
    guard = InferenceASTGuard(profile=args.profile)
    report = guard.check_verifier_script(source) if args.verifier else guard.check_candidate(source)
    print(f"profile={args.profile} verifier_mode={args.verifier} passed={report.passed}")
    for v in report.violations:
        print(f"  [ERROR:{v.rule}] L{v.line or '?'}: {v.message}")
    for w in report.warnings:
        print(f"  [WARN:{w.rule}] L{w.line or '?'}: {w.message}")
    return 0 if report.passed else 1


def _cmd_targets(_args: argparse.Namespace) -> int:
    for item in list_targets():
        print(f"- {item['name']} (guard={item['guard_profile']}): {item['description']}")
    return 0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    info = {
        "infer_evolve_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "npu_smi_detected": bool(shutil.which("npu-smi")),
        "nvidia_smi_detected": bool(shutil.which("nvidia-smi")),
        "targets": [t["name"] for t in list_targets()],
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def _cmd_sandbox_server(args: argparse.Namespace) -> int:
    serve_forever(
        host=args.host,
        port=args.port,
        api_key=args.api_key,
        default_timeout_s=args.timeout,
        memory_limit_mb=args.memory_mb,
    )
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="infer-evolve",
        description="InferEvolve: Evolutionary + Zero-Restart Hot-Swap + RLVR Engine for LLM Inference Frameworks",
    )
    parser.add_argument("--version", action="version", version=f"infer-evolve {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run zero-key offline evolution demo on an inference target")
    p_demo.add_argument("--target", default="vllm_scheduler", choices=[t["name"] for t in list_targets()])
    p_demo.add_argument("--generations", type=int, default=4)
    p_demo.add_argument("--children", type=int, default=3)
    p_demo.add_argument("--output-dir", default="outputs/infer_evolve_demo")
    p_demo.set_defaults(func=_cmd_demo)

    p_run = sub.add_parser("run", help="Run evolution from a JSON config (connects to vLLM-Ascend/vLLM/SGLang)")
    p_run.add_argument("--config", required=True, help="Path to JSON run config")
    p_run.add_argument("--output-dir", default="", help="Optional output directory override")
    p_run.add_argument("--base-url", default="", help="Optional OpenAI-compatible server base URL")
    p_run.add_argument("--model", default="", help="Optional model name override")
    p_run.set_defaults(func=_cmd_run)

    p_guard = sub.add_parser("guard", help="Run AST redline or anti-brittle verifier check on a Python file")
    p_guard.add_argument("file", help="Python file to audit")
    p_guard.add_argument("--profile", default="vllm_ascend", choices=["vllm_ascend", "generic"])
    p_guard.add_argument("--verifier", action="store_true", help="Also run anti-brittle verifier checks")
    p_guard.set_defaults(func=_cmd_guard)

    p_targets = sub.add_parser("list-targets", help="List built-in inference-engine evolution targets")
    p_targets.set_defaults(func=_cmd_targets)

    p_doc = sub.add_parser("doctor", help="Inspect runtime environment and NPU/GPU readiness")
    p_doc.set_defaults(func=_cmd_doctor)

    p_sbx = sub.add_parser("sandbox-server", help="Start decoupled HTTP sandbox worker for RemoteHTTPSandbox")
    p_sbx.add_argument("--host", default="127.0.0.1")
    p_sbx.add_argument("--port", type=int, default=9100)
    p_sbx.add_argument("--api-key", default="")
    p_sbx.add_argument("--timeout", type=float, default=60.0)
    p_sbx.add_argument("--memory-mb", type=int, default=2048)
    p_sbx.set_defaults(func=_cmd_sandbox_server)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
