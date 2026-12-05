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
from infer_evolve.core.ada_islands import AdaEvolveConfig, AdaEvolveRunner
from infer_evolve.core.engine import RSIEngine
from infer_evolve.core.types import RunConfig
from infer_evolve.guards.ast_guard import InferenceASTGuard
from infer_evolve.rsi import (
    CommandTrainerHook,
    LoRAReloadHook,
    MetaRSIEvolver,
    SelfPlayCoevolver,
    SelfPlayConfig,
    WeightClosedLoopConfig,
    WeightClosedLoopCoordinator,
)
from infer_evolve.sandbox.worker_server import serve_forever
from infer_evolve.serving.live_probe import LiveServingProbe
from infer_evolve.targets import GitRepoEvolutionTarget, list_targets
from infer_evolve.telemetry.hardware import HardwareSafetyGate, collect_hardware_telemetry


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
        max_workers=args.workers,
        resume=args.resume,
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
    if args.workers:
        cfg.max_workers = args.workers
    if args.resume:
        cfg.resume = True
    summary = RSIEngine(cfg).run(verbose=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_evolve_repo(args: argparse.Namespace) -> int:
    target = GitRepoEvolutionTarget(
        repo_path=args.repo,
        target_relpaths=args.file,
        eval_cmd=args.eval_cmd,
        heldout_cmd=args.heldout_cmd,
        base_ref=args.base_ref,
        metric_regex=args.metric_regex,
        higher_is_better=not args.minimize,
        timeout_s=args.timeout,
        guard_profile=args.profile,
    )
    cfg = RunConfig(
        target="git_repo",
        output_dir=args.output_dir,
        generations=args.generations,
        children_per_gen=args.children,
        max_workers=args.workers,
        resume=args.resume,
        guard_profile=args.profile,
        llm_base_url=args.base_url,
        llm_model=args.model,
    )
    summary = RSIEngine(cfg, target=target).run(verbose=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_probe_server(args: argparse.Namespace) -> int:
    prompts = args.prompt or [
        "Explain KV cache paging in 2 sentences.",
        "List 3 optimizations for chunked prefill.",
    ]
    probe = LiveServingProbe(base_url=args.base_url, model=args.model, timeout_s=args.timeout)
    summary = probe.probe(
        prompts,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        concurrency=args.concurrency,
        baseline_receipt_path=args.baseline_receipt or None,
        save_receipt_path=args.save_receipt or None,
    )
    print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
    return 0 if summary.failed == 0 else 1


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
        "git_detected": bool(shutil.which("git")),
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


def _cmd_hardware_check(args: argparse.Namespace) -> int:
    backend, devices = collect_hardware_telemetry(args.backend)
    gate = HardwareSafetyGate(
        device_ids=args.device_id,
        max_temp_c=args.max_temp,
        max_foreign_mem_mb=args.max_busy_mb,
    )
    result = gate.evaluate(backend, devices)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0 if result.ready else 1


def _cmd_self_play(args: argparse.Namespace) -> int:
    cfg = SelfPlayConfig(
        output_dir=args.output_dir,
        rounds=args.rounds,
        tasks_per_round=args.tasks_per_round,
        solver_children_per_round=args.children,
        llm_base_url=args.base_url,
        llm_model=args.model,
    )
    summary = SelfPlayCoevolver(cfg).run(verbose=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_self_improve(args: argparse.Namespace) -> int:
    evolver = MetaRSIEvolver(
        output_dir=args.output_dir,
        meta_generations=args.meta_generations,
        candidates_per_meta_gen=args.candidates,
        train_targets=args.train_target or ["vllm_scheduler"],
        heldout_targets=args.heldout_target or ["vllm_ascend_aclgraph_hotswap"],
        inner_generations=args.inner_generations,
        inner_children=args.inner_children,
        llm_base_url=args.base_url,
        llm_model=args.model,
    )
    summary = evolver.run(verbose=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_rsi_loop(args: argparse.Namespace) -> int:
    cfg = WeightClosedLoopConfig(
        target=args.target,
        output_dir=args.output_dir,
        initial_checkpoint=args.initial_checkpoint,
        rounds=args.rounds,
        rollout_generations=args.generations,
        rollout_children=args.children,
    )
    trainer = CommandTrainerHook(args.train_cmd) if args.train_cmd else None
    reloader = LoRAReloadHook(args.reload_base_url) if args.reload_base_url else None
    summary = WeightClosedLoopCoordinator(cfg, trainer=trainer, reloader=reloader).run(verbose=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_evolve_islands(args: argparse.Namespace) -> int:
    cfg = AdaEvolveConfig(
        target=args.target,
        output_dir=args.output_dir,
        num_islands=args.islands,
        generations=args.generations,
        children_per_gen=args.children,
        migration_interval=args.migration_interval,
        migration_policy=args.migration_policy,
        semantic_threshold=args.sim_threshold,
        max_workers=args.workers,
        llm_base_url=args.base_url,
        llm_model=args.model,
    )
    summary = AdaEvolveRunner(cfg).run(verbose=True)
    print("\n=== InferEvolve AdaEvolve Multi-Island Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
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
    p_demo.add_argument("--workers", type=int, default=1, help="Parallel evaluation worker threads")
    p_demo.add_argument("--resume", action="store_true", help="Resume from checkpoint.json in output-dir")
    p_demo.add_argument("--output-dir", default="outputs/infer_evolve_demo")
    p_demo.set_defaults(func=_cmd_demo)

    p_run = sub.add_parser("run", help="Run evolution from a JSON config (connects to vLLM-Ascend/vLLM/SGLang)")
    p_run.add_argument("--config", required=True, help="Path to JSON run config")
    p_run.add_argument("--output-dir", default="", help="Optional output directory override")
    p_run.add_argument("--base-url", default="", help="Optional OpenAI-compatible server base URL")
    p_run.add_argument("--model", default="", help="Optional model name override")
    p_run.add_argument("--workers", type=int, default=0, help="Optional parallel worker thread override")
    p_run.add_argument("--resume", action="store_true", help="Resume from checkpoint.json")
    p_run.set_defaults(func=_cmd_run)

    p_repo = sub.add_parser("evolve-repo", help="Evolve one or more real files in any Git repo via git worktree")
    p_repo.add_argument("--repo", required=True, help="Path to local Git repository checkout")
    p_repo.add_argument(
        "--file",
        action="append",
        required=True,
        help="Relative path to target file inside repo (repeatable for multi-file evolution)",
    )
    p_repo.add_argument("--eval-cmd", required=True, help="Benchmark/test command run inside isolated worktree")
    p_repo.add_argument("--heldout-cmd", default="", help="Optional held-out verification command")
    p_repo.add_argument("--base-ref", default="HEAD", help="Git ref for worktree checkout (default: HEAD)")
    p_repo.add_argument("--metric-regex", default=r"SCORE\s*=\s*([0-9]+(?:\.[0-9]+)?)")
    p_repo.add_argument("--minimize", action="store_true", help="Treat lower raw metric (e.g., latency_ms) as better")
    p_repo.add_argument("--profile", default="vllm_ascend", choices=["vllm_ascend", "generic"])
    p_repo.add_argument("--generations", type=int, default=4)
    p_repo.add_argument("--children", type=int, default=3)
    p_repo.add_argument("--workers", type=int, default=2)
    p_repo.add_argument("--timeout", type=float, default=120.0)
    p_repo.add_argument("--base-url", default="")
    p_repo.add_argument("--model", default="")
    p_repo.add_argument("--resume", action="store_true")
    p_repo.add_argument("--output-dir", default="outputs/repo_evolve")
    p_repo.set_defaults(func=_cmd_evolve_repo)

    p_probe = sub.add_parser("probe-server", help="Stream SSE TTFT/TPOT/P95 & accuracy-lock probe against a live server")
    p_probe.add_argument("--base-url", required=True, help="OpenAI-compatible server base URL")
    p_probe.add_argument("--model", required=True, help="Served model name")
    p_probe.add_argument("--prompt", action="append", default=[], help="Prompt to send (repeatable)")
    p_probe.add_argument("--max-tokens", type=int, default=64)
    p_probe.add_argument("--temperature", type=float, default=0.0)
    p_probe.add_argument("--concurrency", type=int, default=2)
    p_probe.add_argument("--timeout", type=float, default=60.0)
    p_probe.add_argument("--baseline-receipt", default="", help="Frozen baseline JSON receipt for output locking")
    p_probe.add_argument("--save-receipt", default="", help="Path to write JSON receipt")
    p_probe.set_defaults(func=_cmd_probe_server)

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

    p_hw = sub.add_parser("hardware-check", help="Check Ascend NPU / NVIDIA GPU health, temperature, and busy memory")
    p_hw.add_argument("--backend", default="auto", choices=["auto", "ascend", "cuda"])
    p_hw.add_argument("--device-id", action="append", default=[], help="Target device ID (repeatable)")
    p_hw.add_argument("--max-temp", type=float, default=82.0, help="Max safe temperature in Celsius")
    p_hw.add_argument("--max-busy-mb", type=int, default=2048, help="Max foreign process memory in MB")
    p_hw.set_defaults(func=_cmd_hardware_check)

    p_sp = sub.add_parser("self-play", help="Run Challenger <-> Solver self-play co-evolution with Oracle & frozen anchors")
    p_sp.add_argument("--rounds", type=int, default=3)
    p_sp.add_argument("--tasks-per-round", type=int, default=4)
    p_sp.add_argument("--children", type=int, default=3)
    p_sp.add_argument("--base-url", default="")
    p_sp.add_argument("--model", default="")
    p_sp.add_argument("--output-dir", default="outputs/infer_evolve_self_play")
    p_sp.set_defaults(func=_cmd_self_play)

    p_meta = sub.add_parser("self-improve", help="Run Darwin/HGM recursive meta-self-improvement on InferEvolve's own policy")
    p_meta.add_argument("--meta-generations", type=int, default=2)
    p_meta.add_argument("--candidates", type=int, default=2)
    p_meta.add_argument("--train-target", action="append", default=[])
    p_meta.add_argument("--heldout-target", action="append", default=[])
    p_meta.add_argument("--inner-generations", type=int, default=2)
    p_meta.add_argument("--inner-children", type=int, default=2)
    p_meta.add_argument("--base-url", default="")
    p_meta.add_argument("--model", default="")
    p_meta.add_argument("--output-dir", default="outputs/infer_evolve_meta_rsi")
    p_meta.set_defaults(func=_cmd_self_improve)

    p_wl = sub.add_parser("rsi-loop", help="Run weight-closed-loop RSI: rollout -> RLVR -> train -> reload -> AB/BA gate")
    p_wl.add_argument("--target", default="vllm_scheduler", choices=[t["name"] for t in list_targets()])
    p_wl.add_argument("--initial-checkpoint", default="ckpt_theta_0")
    p_wl.add_argument("--rounds", type=int, default=2)
    p_wl.add_argument("--generations", type=int, default=2)
    p_wl.add_argument("--children", type=int, default=3)
    p_wl.add_argument("--train-cmd", default="", help="Optional trainer command template using {dataset} {base} {output} {round}")
    p_wl.add_argument("--reload-base-url", default="", help="Optional vLLM/vLLM-Ascend URL for /v1/load_lora_adapter hot-reload")
    p_wl.add_argument("--output-dir", default="outputs/infer_evolve_weight_rsi")
    p_wl.set_defaults(func=_cmd_rsi_loop)

    p_isl = sub.add_parser(
        "evolve-islands",
        help="Run AdaEvolve adaptive multi-island allocator + AST semantic rejection filter on a target",
    )
    p_isl.add_argument(
        "--target",
        default="vllm_ascend_triton_attention",
        choices=[t["name"] for t in list_targets()],
    )
    p_isl.add_argument("--islands", type=int, default=3)
    p_isl.add_argument("--generations", type=int, default=3)
    p_isl.add_argument("--children", type=int, default=4)
    p_isl.add_argument("--migration-interval", type=int, default=2)
    p_isl.add_argument(
        "--migration-policy",
        default="best_to_worst",
        choices=["best_to_worst", "ring", "hybrid"],
    )
    p_isl.add_argument("--sim-threshold", type=float, default=0.90)
    p_isl.add_argument("--workers", type=int, default=1)
    p_isl.add_argument("--base-url", default="")
    p_isl.add_argument("--model", default="")
    p_isl.add_argument("--output-dir", default="outputs/infer_evolve_islands")
    p_isl.set_defaults(func=_cmd_evolve_islands)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
