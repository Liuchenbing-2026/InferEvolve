# SPDX-License-Identifier: Apache-2.0
"""Zero-restart transactional hot-swap & stale-graph guard for live inference evolution."""

from infer_evolve.hotswap.runtime import (
    GraphEpochGuard,
    HotSwapReceipt,
    HotSwapSnapshot,
    LiveHotSwapRuntime,
    StaleGraphError,
)

__all__ = [
    "GraphEpochGuard",
    "HotSwapReceipt",
    "HotSwapSnapshot",
    "LiveHotSwapRuntime",
    "StaleGraphError",
]
