# SPDX-License-Identifier: Apache-2.0
"""Command-line interface for InferEvolve."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from infer_evolve import __version__
from infer_evolve.benchmark.bon_compare import BestOfNComparator
from infer_evolve.core.ada_islands import AdaEvolveConfig, AdaEvolveRunner
from infer_evolve.core.engine import RSIEngine
from infer_evolve.core.types import RunConfig
from infer_evolve.guards.ast_guard import InferenceASTGuard
from infer_evolve.llm.client import LLMClient
from infer_evolve.llm.mutator import LiveLLMCodeMutator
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
from infer_evolve.specdecode import (
    SUPPORTED_DRAFTER_FAMILIES,
    SpecDecodeAutoAdaptTarget,
    TrainInferContractVerifier,
    generate_adaptation_scaffold,
    inspect_builtin_profile,
    inspect_model_dir,
    list_builtin_profiles,
    render_specdecode_report,
)
from infer_evolve.targets import (
    GitRepoEvolutionTarget,
    LiveVLLMServingTarget,
    LocalMockVLLMServer,
    list_targets,
    load_accuracy_cases_jsonl,
)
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


def _parse_concurrency_list(raw: str) -> Tuple[int, ...]:
    vals: List[int] = []
    for part in str(raw or "1,2,4,8").split(","):
        s = part.strip()
        if not s:
            continue
        v = int(s)
        if v < 1:
            raise ValueError(f"concurrency values must be >= 1, got {v}")
        vals.append(v)
    return tuple(vals) if vals else (1,)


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


def _cmd_evolve_vllm(args: argparse.Namespace) -> int:
    if not args.mock_demo and not args.vllm_base:
        print(
            "Error: specify --vllm-base <URL> for a live vLLM/vLLM-Ascend endpoint, or pass --mock-demo.",
            file=sys.stderr,
        )
        return 2

    concurrencies = _parse_concurrency_list(args.concurrency)
    acc_cases = load_accuracy_cases_jsonl(args.ceval_file) if args.ceval_file else None
    hw_gate = None if args.no_hardware_gate else HardwareSafetyGate()

    mock_srv: Optional[LocalMockVLLMServer] = None
    try:
        if args.mock_demo:
            mock_srv = LocalMockVLLMServer(base_ttft_ms=14.0, base_tpot_ms=3.0).start()
            vllm_base = mock_srv.base_url
            vllm_model = args.vllm_model or "mock-vllm-ascend"
        else:
            vllm_base = args.vllm_base
            vllm_model = args.vllm_model

        target = LiveVLLMServingTarget(
            base_url=vllm_base,
            model=vllm_model,
            concurrency_levels=concurrencies,
            prompts_per_concurrency=args.prompts_per_level,
            approx_input_tokens=args.input_tokens,
            accuracy_cases=acc_cases,
            min_accuracy=args.min_accuracy,
            hardware_gate=hw_gate,
            timeout_s=args.timeout,
        )

        mutator = LiveLLMCodeMutator(
            base_url=args.llm_base,
            model=args.llm_model,
            strong_base_url=args.llm_strong_base,
            strong_model=args.llm_strong_model,
            api_key_env=args.llm_api_key_env,
            offline_fallback=True,
            allow_empty_api_key=bool(args.llm_base and args.llm_model and not args.require_api_key),
        )

        budget = max(1, int(args.budget))
        children = min(4, budget)
        generations = max(1, (budget + children - 1) // children)
        cfg = AdaEvolveConfig(
            target="live_vllm_serving",
            output_dir=args.output_dir,
            num_islands=min(3, max(1, budget)),
            generations=generations,
            children_per_gen=children,
            migration_interval=max(1, generations // 2),
            semantic_threshold=args.sim_threshold,
            guard_profile="vllm_ascend",
            seed=args.seed,
        )
        runner = AdaEvolveRunner(cfg, target=target, llm=mutator)
        summary: Dict[str, Any] = runner.run(verbose=True)
        summary["mode"] = "live_vllm_mve0"
        summary["vllm_base_url"] = vllm_base
        summary["vllm_model"] = vllm_model
        summary["mock_demo"] = bool(args.mock_demo)
        summary["concurrency_levels"] = list(concurrencies)
        summary["min_accuracy"] = float(args.min_accuracy)
        summary["mutator_telemetry"] = mutator.telemetry()

        best_cand = runner.islands.best()
        if args.abba_pairs >= 2 and best_cand is not None and best_cand.candidate_id != "g00_seed":
            adj = target.adjudicate_against_baseline(
                best_cand.code,
                num_pairs=args.abba_pairs,
                warmup_runs=1,
                metric="score",
                seed=args.seed,
            )
            summary["adjudication"] = asdict(adj)

        out_summary = Path(args.output_dir) / "run_summary.json"
        out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("\n=== InferEvolve v0.6 MVE-0 Live vLLM Summary ===")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    finally:
        if mock_srv is not None:
            mock_srv.stop()


def _cmd_compare_bon(args: argparse.Namespace) -> int:
    mock_srv: Optional[LocalMockVLLMServer] = None
    try:
        target_obj = None
        if args.target == "live_vllm_serving":
            concurrencies = _parse_concurrency_list(args.concurrency)
            if args.mock_demo or not args.vllm_base:
                mock_srv = LocalMockVLLMServer(base_ttft_ms=10.0, base_tpot_ms=2.0).start()
                vllm_base = mock_srv.base_url
                vllm_model = args.vllm_model or "mock-vllm-ascend"
            else:
                vllm_base = args.vllm_base
                vllm_model = args.vllm_model
            target_obj = LiveVLLMServingTarget(
                base_url=vllm_base,
                model=vllm_model,
                concurrency_levels=concurrencies,
                prompts_per_concurrency=2,
                approx_input_tokens=64,
                min_accuracy=args.min_accuracy,
            )

        llm_factory: Optional[Callable[[int], LLMClient]] = None
        if args.llm_base and args.llm_model:
            def _make_live_mutator(_seed: int) -> LLMClient:
                return LiveLLMCodeMutator(
                    base_url=args.llm_base,
                    model=args.llm_model,
                    strong_base_url=args.llm_strong_base,
                    strong_model=args.llm_strong_model,
                    api_key_env=args.llm_api_key_env,
                    offline_fallback=True,
                )
            llm_factory = _make_live_mutator

        comp = BestOfNComparator(
            target=target_obj,
            target_name=args.target,
            eval_budget=args.budget,
            num_trials=args.trials,
            num_islands=args.islands,
            semantic_threshold=args.sim_threshold,
            base_seed=args.seed,
            llm_factory=llm_factory,
            output_dir=args.output_dir,
        )
        report = comp.run(verbose=True)
        print("\n=== InferEvolve v0.6 Evolution vs Best-of-N Summary ===")
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0
    finally:
        if mock_srv is not None:
            mock_srv.stop()


def _resolve_specdecode_manifest(model_dir: str, profile: str) -> Any:
    if model_dir:
        return inspect_model_dir(model_dir)
    return inspect_builtin_profile(profile)


def _cmd_inspect_specdecode(args: argparse.Namespace) -> int:
    manifest = _resolve_specdecode_manifest(args.model_dir, args.profile)
    drafter = manifest.recommended_drafter if args.drafter == "auto" else args.drafter
    verifier = TrainInferContractVerifier()

    fit = manifest.get_drafter_fit(drafter)
    probe_plan = {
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
        "kv_pool_isolation": "private_unshared" if manifest.requires_kv_bank_isolation else "shared",
        "aclgraph_mode": "full" if drafter != "xpress" else "eager",
        "enable_adaptive_verification": drafter != "xpress",
        "host_query_start_loc_sync": any(a in manifest.attention_families for a in ("qsa", "mla", "dsa")),
        "triton_block_size": 4096,
        "ignore_eos": False,
    }
    report = verifier.verify_plan(manifest, probe_plan, run_l1_synthetic=True)

    repo_checks: List[Dict[str, Any]] = []
    if args.audit_repo and args.audit_file:
        repo_checks = [c.to_dict() for c in verifier.audit_repo_files(args.audit_repo, args.audit_file)]

    payload = {
        "manifest": manifest.to_dict(),
        "probe_plan": probe_plan,
        "contract_report": report.to_dict(),
        "repo_static_audit": repo_checks,
    }
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if report.passed and all(c["passed"] for c in repo_checks) else 1


def _cmd_adapt_specdecode(args: argparse.Namespace) -> int:
    manifest = _resolve_specdecode_manifest(args.model_dir, args.profile)
    concurrencies = _parse_concurrency_list(args.concurrency)
    target = SpecDecodeAutoAdaptTarget(
        primary_manifest=manifest,
        requested_drafter=args.drafter,
        concurrency_levels=concurrencies,
        live_eval_cmd=args.live_eval_cmd,
        timeout_s=args.timeout,
    )

    mutator = LiveLLMCodeMutator(
        base_url=args.llm_base,
        model=args.llm_model,
        strong_base_url=args.llm_strong_base,
        strong_model=args.llm_strong_model,
        api_key_env=args.llm_api_key_env,
        offline_fallback=True,
        allow_empty_api_key=bool(args.llm_base and args.llm_model and not args.require_api_key),
    )

    budget = max(1, int(args.budget))
    children = min(4, budget)
    generations = max(1, (budget + children - 1) // children)
    cfg = AdaEvolveConfig(
        target="specdecode_auto_adapt",
        output_dir=args.output_dir,
        num_islands=min(int(args.islands), max(1, budget)),
        generations=generations,
        children_per_gen=children,
        migration_interval=max(1, generations // 2),
        semantic_threshold=args.sim_threshold,
        guard_profile="vllm_ascend",
        seed=args.seed,
    )
    runner = AdaEvolveRunner(cfg, target=target, llm=mutator)
    summary: Dict[str, Any] = runner.run(verbose=True)
    summary["mode"] = "specdecode_auto_adapt"
    summary["requested_drafter"] = args.drafter
    summary["primary_manifest"] = manifest.to_dict()
    summary["mutator_telemetry"] = mutator.telemetry()

    best_cand = runner.islands.best()
    best_code = best_cand.code if best_cand is not None else target.seed_code()
    best_eval = target.evaluate(best_code, runner.sandbox)
    summary["best_metrics"] = best_eval.metrics

    if args.abba_pairs >= 2 and best_cand is not None and best_cand.candidate_id != "g00_seed":
        adj = target.adjudicate_against_baseline(
            best_code,
            num_pairs=args.abba_pairs,
            warmup_runs=1,
            seed=args.seed,
        )
        summary["adjudication"] = asdict(adj)

    model_plans = best_eval.metrics.get("model_plans") or {}
    primary_plans = model_plans.get(manifest.model_id) or {}
    c_key = f"c{concurrencies[0]}"
    primary_best_plan = primary_plans.get(c_key) or next(iter(primary_plans.values()), {})
    primary_contract = (
        TrainInferContractVerifier().verify_plan(manifest, primary_best_plan, run_l1_synthetic=True)
        if primary_best_plan
        else None
    )

    scaffold_paths = generate_adaptation_scaffold(
        args.output_dir,
        manifest,
        primary_best_plan,
        contract_report=primary_contract,
        all_model_plans=model_plans,
    )
    summary["scaffold"] = scaffold_paths

    train_recipe_txt = Path(scaffold_paths["verl_speco_train_recipe"]).read_text(encoding="utf-8")
    serve_recipe_txt = Path(scaffold_paths["vllm_ascend_serve_and_bench"]).read_text(encoding="utf-8")
    html_path = render_specdecode_report(
        summary,
        Path(args.output_dir) / "specdecode_adaptation_report.html",
        train_recipe_text=train_recipe_txt,
        serve_recipe_text=serve_recipe_txt,
    )
    summary["html_report_path"] = html_path

    out_summary = Path(args.output_dir) / "run_summary.json"
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== InferEvolve v0.7 SpecDecode Auto-Adaptation Summary ===")
    print(
        json.dumps(
            {
                "model_id": manifest.model_id,
                "requested_drafter": args.drafter,
                "seed_score": summary.get("seed_score"),
                "best_score": summary.get("best_score"),
                "best_heldout": summary.get("best_heldout"),
                "mean_acceptance_length": best_eval.metrics.get("mean_acceptance_length"),
                "mean_speedup_vs_ar": best_eval.metrics.get("mean_speedup_vs_ar"),
                "heldout_speedup_vs_ar": best_eval.metrics.get("heldout_speedup_vs_ar"),
                "contracts_passed": f"{best_eval.metrics.get('contracts_passed')}/{best_eval.metrics.get('contracts_total')}",
                "adjudication_verdict": (summary.get("adjudication") or {}).get("verdict"),
                "scaffold_dir": scaffold_paths["scaffold_dir"],
                "html_report_path": html_path,
            },
            ensure_ascii=False,
            indent=2,
        )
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

    p_vllm = sub.add_parser(
        "evolve-vllm",
        help="MVE-0: evolve serving configs against a live OpenAI-compatible vLLM/vLLM-Ascend SSE endpoint",
    )
    p_vllm.add_argument("--vllm-base", default="", help="Live vLLM / vLLM-Ascend OpenAI base URL")
    p_vllm.add_argument("--vllm-model", default="vllm-ascend-model", help="Served model name on vLLM endpoint")
    p_vllm.add_argument("--llm-base", default="", help="Optional mutator LLM OpenAI base URL")
    p_vllm.add_argument("--llm-model", default="", help="Optional mutator LLM model name")
    p_vllm.add_argument("--llm-strong-base", default="", help="Optional strong-tier LLM base URL for escalation")
    p_vllm.add_argument("--llm-strong-model", default="", help="Optional strong-tier LLM model name")
    p_vllm.add_argument("--llm-api-key-env", default="INFER_EVOLVE_API_KEY")
    p_vllm.add_argument("--require-api-key", action="store_true", help="Require non-empty API key for live LLM")
    p_vllm.add_argument(
        "--concurrency",
        default="1,2,4,8",
        help="Comma-separated concurrency levels (default: 1,2,4,8)",
    )
    p_vllm.add_argument("--budget", type=int, default=6, help="Total candidate proposal budget")
    p_vllm.add_argument("--min-accuracy", type=float, default=0.95, help="Strict accuracy / C-Eval floor")
    p_vllm.add_argument("--input-tokens", type=int, default=128, help="Approx benchmark prompt tokens (1024 for 1k/1k)")
    p_vllm.add_argument("--prompts-per-level", type=int, default=4, help="Prompts per concurrency level")
    p_vllm.add_argument("--ceval-file", default="", help="Optional JSONL file of C-Eval accuracy cases")
    p_vllm.add_argument("--sim-threshold", type=float, default=0.90)
    p_vllm.add_argument("--abba-pairs", type=int, default=6, help="AB/BA baseline vs best pairs (0 to skip)")
    p_vllm.add_argument("--no-hardware-gate", action="store_true", help="Disable pre/post HardwareSafetyGate")
    p_vllm.add_argument("--timeout", type=float, default=60.0)
    p_vllm.add_argument("--mock-demo", action="store_true", help="Run offline end-to-end with local SSE mock vLLM")
    p_vllm.add_argument("--seed", type=int, default=42)
    p_vllm.add_argument("--output-dir", default="outputs/infer_evolve_vllm")
    p_vllm.set_defaults(func=_cmd_evolve_vllm)

    p_bon = sub.add_parser(
        "compare-bon",
        help="Equal-budget controlled benchmark: Evolution (AdaEvolve+CMP+AST) vs Best-of-N sampling",
    )
    p_bon.add_argument(
        "--target",
        default="vllm_ascend_triton_attention",
        choices=[t["name"] for t in list_targets()],
    )
    p_bon.add_argument("--budget", type=int, default=8, help="Equal evaluation call budget per trial")
    p_bon.add_argument("--trials", type=int, default=3, help="Number of paired seed trials")
    p_bon.add_argument("--islands", type=int, default=3, help="Number of AdaEvolve islands")
    p_bon.add_argument("--sim-threshold", type=float, default=0.90)
    p_bon.add_argument("--llm-base", default="", help="Optional live mutator LLM base URL")
    p_bon.add_argument("--llm-model", default="", help="Optional live mutator LLM model name")
    p_bon.add_argument("--llm-strong-base", default="")
    p_bon.add_argument("--llm-strong-model", default="")
    p_bon.add_argument("--llm-api-key-env", default="INFER_EVOLVE_API_KEY")
    p_bon.add_argument("--vllm-base", default="", help="Live vLLM base URL when --target live_vllm_serving")
    p_bon.add_argument("--vllm-model", default="vllm-ascend-model")
    p_bon.add_argument("--concurrency", default="1,2", help="Concurrency levels when --target live_vllm_serving")
    p_bon.add_argument("--min-accuracy", type=float, default=0.95)
    p_bon.add_argument("--mock-demo", action="store_true", help="Use local SSE mock server for live_vllm_serving")
    p_bon.add_argument("--seed", type=int, default=42)
    p_bon.add_argument("--output-dir", default="outputs/infer_evolve_bon")
    p_bon.set_defaults(func=_cmd_compare_bon)

    p_insp = sub.add_parser(
        "inspect-specdecode",
        help="Layer-1/2 model fingerprint & Train<->Infer speculative decoding contract audit",
    )
    p_insp.add_argument(
        "--profile",
        default="qwen4_35b_a3b",
        choices=list_builtin_profiles(),
        help="Built-in target architecture profile (ignored when --model-dir is given)",
    )
    p_insp.add_argument("--model-dir", default="", help="Path to local Hugging Face model directory (config.json + safetensors)")
    p_insp.add_argument(
        "--drafter",
        default="auto",
        choices=["auto", *SUPPORTED_DRAFTER_FAMILIES],
        help="Speculative drafter family to validate (default: auto)",
    )
    p_insp.add_argument("--audit-repo", default="", help="Optional local verl-SpeCo or vllm-ascend repo path for static audit")
    p_insp.add_argument("--audit-file", action="append", default=[], help="Relative Python file inside --audit-repo (repeatable)")
    p_insp.add_argument("--output", default="", help="Optional path to save JSON manifest + contract report")
    p_insp.set_defaults(func=_cmd_inspect_specdecode)

    p_adapt = sub.add_parser(
        "adapt-specdecode",
        help="End-to-end Layer-1/2/3 SpecDecode Train<->Infer RSI auto-adaptation + scaffold + bilingual HTML",
    )
    p_adapt.add_argument(
        "--profile",
        default="qwen4_35b_a3b",
        choices=list_builtin_profiles(),
        help="Built-in target architecture profile (ignored when --model-dir is given)",
    )
    p_adapt.add_argument("--model-dir", default="", help="Path to local Hugging Face model directory")
    p_adapt.add_argument(
        "--drafter",
        default="auto",
        choices=["auto", *SUPPORTED_DRAFTER_FAMILIES],
        help="Force a drafter family or let RSI evolve selection (default: auto)",
    )
    p_adapt.add_argument("--concurrency", default="1,2,4,8", help="Comma-separated concurrency levels (default: 1,2,4,8)")
    p_adapt.add_argument("--budget", type=int, default=8, help="Total candidate proposal budget")
    p_adapt.add_argument("--islands", type=int, default=3, help="Number of AdaEvolve islands")
    p_adapt.add_argument("--sim-threshold", type=float, default=0.90)
    p_adapt.add_argument("--abba-pairs", type=int, default=6, help="AB/BA baseline vs best pairs (0 to skip)")
    p_adapt.add_argument("--llm-base", default="", help="Optional live mutator LLM OpenAI base URL")
    p_adapt.add_argument("--llm-model", default="", help="Optional live mutator LLM model name")
    p_adapt.add_argument("--llm-strong-base", default="")
    p_adapt.add_argument("--llm-strong-model", default="")
    p_adapt.add_argument("--llm-api-key-env", default="INFER_EVOLVE_API_KEY")
    p_adapt.add_argument("--require-api-key", action="store_true")
    p_adapt.add_argument("--live-eval-cmd", default="", help="Optional live NPU eval hook command reading plans JSON on stdin")
    p_adapt.add_argument("--timeout", type=float, default=30.0)
    p_adapt.add_argument("--seed", type=int, default=42)
    p_adapt.add_argument("--output-dir", default="outputs/specdecode_auto_adapt")
    p_adapt.set_defaults(func=_cmd_adapt_specdecode)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
