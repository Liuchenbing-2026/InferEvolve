# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU (npu-smi) and NVIDIA GPU (nvidia-smi) telemetry parsing & thermal/busy safety gate."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_NPU_HEALTH_VALUES = frozenset({"ok", "warning", "alarm", "critical", "general", "unknown"})
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class DeviceTelemetry:
    backend: str  # "ascend" | "cuda"
    device_id: str
    model_name: str
    health: str = "OK"
    power_w: Optional[float] = None
    temp_c: Optional[float] = None
    hbm_used_mb: int = 0
    hbm_total_mb: int = 0
    utilization_pct: Optional[float] = None
    process_mem_mb: int = 0
    process_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SafetyCheckResult:
    ready: bool
    backend: str
    devices: Tuple[DeviceTelemetry, ...]
    reasons: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ready": self.ready,
            "backend": self.backend,
            "reasons": list(self.reasons),
            "devices": [d.to_dict() for d in self.devices],
        }


def _framed_cells(line: str) -> Optional[List[str]]:
    stripped = line.strip()
    if not stripped.startswith("|") or not stripped.endswith("|"):
        return None
    return [cell.strip() for cell in stripped[1:-1].split("|")]


def _is_process_header(cells: Sequence[str]) -> bool:
    return len(cells) >= 2 and any(
        "process" in c.casefold() or "pid" in c.casefold() for c in cells
    )


def parse_npu_smi_info(stdout: str) -> List[DeviceTelemetry]:
    """Parse framed ``npu-smi info`` output across Ascend A2 (910B*), A3 (910_93*), 910 ProB, and Atlas 300I DUO.

    Extracts device ID, model name, health, power, temperature, HBM usage, AI Core utilization,
    and per-NPU running process memory from both the device table and trailing process table.
    """
    devices: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    in_process_table = False

    for line in (stdout or "").splitlines():
        cells = _framed_cells(line)
        if cells is None:
            continue
        if _is_process_header(cells):
            in_process_table = True
            continue

        if in_process_table:
            head = cells[0].split()
            if head and head[0].isdigit() and head[0] in devices:
                rec = devices[head[0]]
                rec["process_count"] += 1
                # Last cell in process table carries Process memory(MB)
                mem_nums = _NUM_RE.findall(cells[-1])
                if mem_nums:
                    rec["process_mem_mb"] += int(float(mem_nums[-1]))
            continue

        if len(cells) != 3:
            continue
        head = cells[0].split()
        if len(head) < 2 or not head[0].isdigit():
            continue
        dev_id = head[0]
        col1 = cells[1].strip()

        # Device summary row: col1 is Health (OK/Warning/Alarm/...)
        if col1.casefold() in _NPU_HEALTH_VALUES:
            name = " ".join(head[1:])
            if name.casefold() in {"na", "n/a"}:
                continue
            nums = _NUM_RE.findall(cells[2])
            power = float(nums[0]) if len(nums) >= 1 else None
            temp = float(nums[1]) if len(nums) >= 2 else None
            if dev_id not in devices:
                order.append(dev_id)
                devices[dev_id] = {
                    "device_id": dev_id,
                    "model_name": name,
                    "health": col1,
                    "power_w": power,
                    "temp_c": temp,
                    "hbm_used_mb": 0,
                    "hbm_total_mb": 0,
                    "utilization_pct": None,
                    "process_mem_mb": 0,
                    "process_count": 0,
                }
            continue

        # Chip detail row under an existing NPU (col1 is PCI Bus-Id or NA)
        if dev_id in devices and head[1].isdigit():
            rec = devices[dev_id]
            slash_pairs = re.findall(r"(\d+)\s*/\s*(\d+)", cells[2])
            if slash_pairs:
                # On 910B/A3, the last X / Y pair is HBM-Usage(MB) (or Memory-Usage(MB) on single-pool cards)
                used_mb, total_mb = int(slash_pairs[-1][0]), int(slash_pairs[-1][1])
                rec["hbm_used_mb"] += used_mb
                rec["hbm_total_mb"] += total_mb
            lead = _NUM_RE.findall(cells[2])
            if lead:
                util = float(lead[0])
                rec["utilization_pct"] = max(util, rec["utilization_pct"] or 0.0)

    return [
        DeviceTelemetry(
            backend="ascend",
            device_id=devices[d]["device_id"],
            model_name=devices[d]["model_name"],
            health=devices[d]["health"],
            power_w=devices[d]["power_w"],
            temp_c=devices[d]["temp_c"],
            hbm_used_mb=devices[d]["hbm_used_mb"],
            hbm_total_mb=devices[d]["hbm_total_mb"],
            utilization_pct=devices[d]["utilization_pct"],
            process_mem_mb=devices[d]["process_mem_mb"],
            process_count=devices[d]["process_count"],
        )
        for d in order
    ]


def parse_nvidia_smi_csv(stdout: str) -> List[DeviceTelemetry]:
    """Parse ``nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits``."""
    out: List[DeviceTelemetry] = []
    for line in (stdout or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7 or not parts[0].isdigit():
            continue

        def _opt_float(val: str) -> Optional[float]:
            try:
                return float(val)
            except ValueError:
                return None

        out.append(
            DeviceTelemetry(
                backend="cuda",
                device_id=parts[0],
                model_name=parts[1],
                health="OK",
                temp_c=_opt_float(parts[2]),
                power_w=_opt_float(parts[3]),
                hbm_used_mb=int(float(parts[4])) if _opt_float(parts[4]) is not None else 0,
                hbm_total_mb=int(float(parts[5])) if _opt_float(parts[5]) is not None else 0,
                utilization_pct=_opt_float(parts[6]),
            )
        )
    return out


def collect_hardware_telemetry(
    backend: str = "auto",
    *,
    runner: Optional[Callable[[Sequence[str]], Tuple[int, str]]] = None,
) -> Tuple[str, List[DeviceTelemetry]]:
    """Probe local Ascend NPU or NVIDIA GPU telemetry without external dependencies."""

    def _default_run(argv: Sequence[str]) -> Tuple[int, str]:
        if not shutil.which(argv[0]):
            return 127, ""
        proc = subprocess.run(list(argv), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15.0)
        return int(proc.returncode), proc.stdout or ""

    exec_fn = runner or _default_run
    order = ["ascend", "cuda"] if backend == "auto" else [backend]
    for kind in order:
        if kind == "ascend":
            rc, out = exec_fn(["npu-smi", "info"])
            if rc == 0:
                devs = parse_npu_smi_info(out)
                if devs or backend == "ascend":
                    return "ascend", devs
        elif kind == "cuda":
            rc, out = exec_fn(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,temperature.gpu,power.draw,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ]
            )
            if rc == 0:
                devs = parse_nvidia_smi_csv(out)
                if devs or backend == "cuda":
                    return "cuda", devs
    return "cpu", []


class HardwareSafetyGate:
    """Blocks noisy or thermally-throttled hardware benchmark trials before measurement."""

    def __init__(
        self,
        *,
        device_ids: Sequence[str] = (),
        max_temp_c: float = 82.0,
        max_foreign_mem_mb: int = 2048,
        require_ok_health: bool = True,
    ) -> None:
        self.device_ids = tuple(str(d) for d in device_ids)
        self.max_temp_c = float(max_temp_c)
        self.max_foreign_mem_mb = int(max_foreign_mem_mb)
        self.require_ok_health = bool(require_ok_health)

    def evaluate(self, backend: str, devices: Sequence[DeviceTelemetry]) -> SafetyCheckResult:
        if backend == "cpu":
            return SafetyCheckResult(ready=True, backend="cpu", devices=())
        if not devices:
            return SafetyCheckResult(
                ready=False,
                backend=backend,
                devices=(),
                reasons=(f"no {backend} devices discovered",),
            )
        by_id = {d.device_id: d for d in devices}
        reasons: List[str] = []
        if self.device_ids:
            missing = [d for d in self.device_ids if d not in by_id]
            if missing:
                reasons.append(f"requested device IDs missing: {', '.join(missing)}")
            selected = [by_id[d] for d in self.device_ids if d in by_id]
        else:
            selected = list(devices)

        for dev in selected:
            if self.require_ok_health and dev.health.casefold() != "ok":
                reasons.append(f"device {dev.device_id} ({dev.model_name}) health={dev.health} != OK")
            if dev.temp_c is not None and dev.temp_c > self.max_temp_c:
                reasons.append(
                    f"device {dev.device_id} temperature {dev.temp_c:.1f}C > max_temp_c {self.max_temp_c:.1f}C"
                )
            busy_mb = max(dev.process_mem_mb, dev.hbm_used_mb if dev.process_count > 0 else 0)
            if busy_mb > self.max_foreign_mem_mb:
                reasons.append(
                    f"device {dev.device_id} busy memory {busy_mb}MB > limit {self.max_foreign_mem_mb}MB "
                    f"(processes={dev.process_count})"
                )

        return SafetyCheckResult(
            ready=not reasons,
            backend=backend,
            devices=tuple(selected),
            reasons=tuple(reasons),
        )
