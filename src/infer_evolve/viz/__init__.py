# SPDX-License-Identifier: Apache-2.0
"""Self-contained offline bilingual HTML dashboard for InferEvolve runs."""

from infer_evolve.viz.dashboard import render_evolution_dashboard
from infer_evolve.viz.rsi_dashboard import render_rsi_report

__all__ = ["render_evolution_dashboard", "render_rsi_report"]
