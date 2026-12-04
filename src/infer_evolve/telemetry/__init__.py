# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU and NVIDIA GPU hardware telemetry parsers and pre-benchmark safety gates."""

from infer_evolve.telemetry.hardware import (
    DeviceTelemetry,
    HardwareSafetyGate,
    SafetyCheckResult,
    collect_hardware_telemetry,
    parse_npu_smi_info,
    parse_nvidia_smi_csv,
)

__all__ = [
    "DeviceTelemetry",
    "HardwareSafetyGate",
    "SafetyCheckResult",
    "collect_hardware_telemetry",
    "parse_npu_smi_info",
    "parse_nvidia_smi_csv",
]
