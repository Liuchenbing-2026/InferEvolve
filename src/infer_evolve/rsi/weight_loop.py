# SPDX-License-Identifier: Apache-2.0
"""Weight-Closed-Loop RSI Coordinator: Rollout -> RLVR Filter -> Trainer -> Live LoRA/Weight Reload -> AB/BA Promotion/Rollback."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from infer_evolve.benchmark.adjudicator import ABBAInterleavedAdjudicator, QualityGate
from infer_evolve.core.engine import RSIEngine
from infer_evolve.core.types import RunConfig
from infer_evolve.llm.client import LLMClient
from infer_evolve.sandbox.runner import SandboxBackend
from infer_evolve.viz.rsi_dashboard import render_rsi_report


class TrainerHook(ABC):
    """Pluggable weight/LoRA post-training hook (ms-swift OPSD/RLSD, verl GRPO, twinkle)."""

    @abstractmethod
    def train(
        self,
        *,
        dataset_path: str,
        base_checkpoint: str,
        output_checkpoint: str,
        round_idx: int,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Run one RLVR/OPSD training update and return ``(ok, checkpoint_ref, metrics)``."""


class CommandTrainerHook(TrainerHook):
    """Executes a shell command template with ``{dataset}``, ``{base}``, ``{output}``, ``{round}``."""

    def __init__(self, command_template: str, *, timeout_s: float = 3600.0) -> None:
        self.command_template = command_template
        self.timeout_s = float(timeout_s)

    def train(
        self,
        *,
        dataset_path: str,
        base_checkpoint: str,
        output_checkpoint: str,
        round_idx: int,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        cmd = self.command_template.format(
            dataset=dataset_path,
            base=base_checkpoint,
            output=output_checkpoint,
            round=round_idx,
        )
        t0 = time.perf_counter()
        proc = subprocess.run(
            shlex.split(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=self.timeout_s,
        )
        elapsed_s = round(time.perf_counter() - t0, 3)
        if proc.returncode != 0:
            return False, base_checkpoint, {"exit_code": proc.returncode, "stderr": (proc.stderr or "")[-400:], "elapsed_s": elapsed_s}
        return True, output_checkpoint, {"exit_code": 0, "elapsed_s": elapsed_s}


class WeightReloadHook(ABC):
    """Hot-reloads a newly trained checkpoint/LoRA adapter into a running serving engine."""

    @abstractmethod
    def reload(self, checkpoint_ref: str, *, adapter_name: str = "rsi_active") -> Tuple[bool, str]:
        """Load ``checkpoint_ref`` into the live inference engine without cold restart."""


class LoRAReloadHook(WeightReloadHook):
    """Hot-reloads LoRA adapters on vLLM / vLLM-Ascend OpenAI servers via ``/v1/load_lora_adapter``."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: Optional[str] = None,
        api_key_env: str = "INFER_EVOLVE_API_KEY",
        timeout_s: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self.api_key = api_key if api_key is not None else os.environ.get(api_key_env, "EMPTY")
        self.timeout_s = float(timeout_s)

    def reload(self, checkpoint_ref: str, *, adapter_name: str = "rsi_active") -> Tuple[bool, str]:
        payload = json.dumps({"lora_name": adapter_name, "lora_path": checkpoint_ref}).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key or 'EMPTY'}",
            "User-Agent": "infer-evolve/0.4",
        }
        req = urllib.request.Request(f"{self.base_url}/load_lora_adapter", data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return (200 <= resp.status < 300), f"HTTP {resp.status}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return False, str(exc)


class _NoOpDryRunTrainer(TrainerHook):
    def train(self, *, dataset_path: str, base_checkpoint: str, output_checkpoint: str, round_idx: int):
        Path(output_checkpoint).mkdir(parents=True, exist_ok=True)
        (Path(output_checkpoint) / "adapter_meta.json").write_text(
            json.dumps({"base": base_checkpoint, "dataset": dataset_path, "round": round_idx}, indent=2),
            encoding="utf-8",
        )
        return True, output_checkpoint, {"mode": "dryrun_simulated_update"}


class _NoOpDryRunReloader(WeightReloadHook):
    def __init__(self) -> None:
        self.loaded_history: List[str] = []

    def reload(self, checkpoint_ref: str, *, adapter_name: str = "rsi_active") -> Tuple[bool, str]:
        self.loaded_history.append(checkpoint_ref)
        return True, f"loaded {checkpoint_ref}"


@dataclass(frozen=True)
class CheckpointRecord:
    round_idx: int
    base_checkpoint: str
    candidate_checkpoint: str
    trajectories_exported: int
    train_ok: bool
    reload_ok: bool
    verdict: str  # "PASS" | "FAIL" | "INCONCLUSIVE" | "SKIPPED"
    relative_gain: float
    quality_ratio: float
    promoted: bool
    rolled_back: bool
    reason: str
    active_after_round: str


@dataclass
class WeightClosedLoopConfig:
    target: str = "vllm_scheduler"
    output_dir: str = "outputs/infer_evolve_weight_rsi"
    initial_checkpoint: str = "ckpt_theta_0"
    rounds: int = 3
    rollout_generations: int = 2
    rollout_children: int = 3
    min_trajectories_to_train: int = 2
    min_relative_gain: float = 0.01
    min_quality_ratio: float = 0.99
    abba_pairs: int = 6
    seed: int = 42


class WeightClosedLoopCoordinator:
    """Orchestrates outer-round weight-level RSI with AB/BA promotion and automatic rollback."""

    def __init__(
        self,
        config: WeightClosedLoopConfig,
        *,
        trainer: Optional[TrainerHook] = None,
        reloader: Optional[WeightReloadHook] = None,
        anchor_eval_fn: Optional[Callable[[str, int], Tuple[float, float]]] = None,
        llm_factory: Optional[Callable[[str], LLMClient]] = None,
        sandbox: Optional[SandboxBackend] = None,
    ) -> None:
        self.config = config
        self.out_dir = Path(config.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.trainer = trainer or _NoOpDryRunTrainer()
        self.reloader = reloader or _NoOpDryRunReloader()
        self.anchor_eval_fn = anchor_eval_fn
        self.llm_factory = llm_factory
        self.sandbox = sandbox
        self.adjudicator = ABBAInterleavedAdjudicator(
            higher_is_better=True,
            min_relative_gain=config.min_relative_gain,
            quality_gate=QualityGate(min_relative_ratio=config.min_quality_ratio),
            seed=config.seed,
        )

    def run(self, *, verbose: bool = True) -> Dict[str, Any]:
        active_ckpt = self.config.initial_checkpoint
        records: List[CheckpointRecord] = []
        promotions = 0
        rollbacks = 0

        for rnd in range(1, self.config.rounds + 1):
            round_dir = self.out_dir / f"round_{rnd:02d}"
            rollout_dir = round_dir / "rollout"
            ckpt_out = str(round_dir / f"ckpt_theta_{rnd}")

            # 1) Rollout & evolutionary data collection using active policy checkpoint
            llm = self.llm_factory(active_ckpt) if self.llm_factory else None
            rcfg = RunConfig(
                target=self.config.target,
                output_dir=str(rollout_dir),
                generations=self.config.rollout_generations,
                children_per_gen=self.config.rollout_children,
                seed=self.config.seed + rnd,
                export_rlvr=True,
            )
            roll_summary = RSIEngine(rcfg, llm=llm, sandbox=self.sandbox).run(verbose=False)
            traj_count = int(roll_summary.get("rlvr_export", {}).get("exported_trajectories", 0))
            dataset_path = str(rollout_dir / "rlvr_trajectories.jsonl")

            if traj_count < self.config.min_trajectories_to_train:
                rec = CheckpointRecord(
                    round_idx=rnd,
                    base_checkpoint=active_ckpt,
                    candidate_checkpoint="",
                    trajectories_exported=traj_count,
                    train_ok=False,
                    reload_ok=False,
                    verdict="SKIPPED",
                    relative_gain=0.0,
                    quality_ratio=1.0,
                    promoted=False,
                    rolled_back=False,
                    reason=f"exported {traj_count} < min_trajectories_to_train={self.config.min_trajectories_to_train}",
                    active_after_round=active_ckpt,
                )
                records.append(rec)
                continue

            # 2) Train candidate weights / LoRA
            train_ok, cand_ckpt, _t_meta = self.trainer.train(
                dataset_path=dataset_path,
                base_checkpoint=active_ckpt,
                output_checkpoint=ckpt_out,
                round_idx=rnd,
            )
            if not train_ok:
                rec = CheckpointRecord(
                    round_idx=rnd,
                    base_checkpoint=active_ckpt,
                    candidate_checkpoint=ckpt_out,
                    trajectories_exported=traj_count,
                    train_ok=False,
                    reload_ok=False,
                    verdict="FAIL",
                    relative_gain=0.0,
                    quality_ratio=0.0,
                    promoted=False,
                    rolled_back=False,
                    reason="trainer hook failed",
                    active_after_round=active_ckpt,
                )
                records.append(rec)
                continue

            # 3) Live hot-reload candidate checkpoint into serving engine
            reload_ok, reload_msg = self.reloader.reload(cand_ckpt)
            if not reload_ok:
                rec = CheckpointRecord(
                    round_idx=rnd,
                    base_checkpoint=active_ckpt,
                    candidate_checkpoint=cand_ckpt,
                    trajectories_exported=traj_count,
                    train_ok=True,
                    reload_ok=False,
                    verdict="FAIL",
                    relative_gain=0.0,
                    quality_ratio=0.0,
                    promoted=False,
                    rolled_back=False,
                    reason=f"weight reload failed: {reload_msg}",
                    active_after_round=active_ckpt,
                )
                records.append(rec)
                continue

            # 4) Frozen anchor AB/BA statistical promotion / automatic rollback gate
            eval_fn = self.anchor_eval_fn
            if eval_fn is None:
                # Default dry-run evaluator using verified rollout score gain
                base_s = float(roll_summary["seed_score"])
                best_s = float(roll_summary["archive"]["best_score"])
                eval_fn = lambda ckpt, trial: (best_s, 1.0) if ckpt == cand_ckpt else (base_s, 1.0)

            rep = self.adjudicator.run(
                lambda trial: eval_fn(active_ckpt, trial),
                lambda trial: eval_fn(cand_ckpt, trial),
                num_pairs=self.config.abba_pairs,
                warmup_runs=0,
            )

            promoted = rep.verdict == "PASS"
            rolled_back = False
            if promoted:
                active_ckpt = cand_ckpt
                promotions += 1
            else:
                # Automatic rollback to last verified safe checkpoint
                self.reloader.reload(active_ckpt)
                rolled_back = True
                rollbacks += 1

            rec = CheckpointRecord(
                round_idx=rnd,
                base_checkpoint=records[-1].active_after_round if records else self.config.initial_checkpoint,
                candidate_checkpoint=cand_ckpt,
                trajectories_exported=traj_count,
                train_ok=True,
                reload_ok=True,
                verdict=rep.verdict,
                relative_gain=rep.relative_gain,
                quality_ratio=rep.quality_ratio,
                promoted=promoted,
                rolled_back=rolled_back,
                reason=rep.reason,
                active_after_round=active_ckpt,
            )
            records.append(rec)
            if verbose:
                action = "PROMOTED" if promoted else "ROLLED_BACK"
                print(
                    f"[WeightRSI R{rnd:02d}/{self.config.rounds:02d}] "
                    f"trajs={traj_count} verdict={rep.verdict} gain={rep.relative_gain:+.2%} -> {action} ({active_ckpt})"
                )

        ledger_path = self.out_dir / "weight_loop_ledger.jsonl"
        with open(ledger_path, "w", encoding="utf-8") as handle:
            for r in records:
                handle.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

        summary: Dict[str, Any] = {
            "mode": "weight_closed_loop_rsi",
            "target": self.config.target,
            "initial_checkpoint": self.config.initial_checkpoint,
            "final_active_checkpoint": active_ckpt,
            "rounds_completed": len(records),
            "promotions": promotions,
            "rollbacks": rollbacks,
            "ledger_path": str(ledger_path),
            "records": [asdict(r) for r in records],
        }
        summary["report_path"] = render_rsi_report(summary, str(self.out_dir / "rsi_report.html"))
        (self.out_dir / "weight_rsi_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return summary
