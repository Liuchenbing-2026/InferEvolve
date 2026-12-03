#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Feed verified InferEvolve RLVR trajectories into verl GRPO post-training on vLLM / vLLM-Ascend.
# Fill in placeholder paths on your training cluster before running.

set -euo pipefail

MODEL_PATH="${MODEL_PATH:-<WEIGHTS_DIR>/Qwen3-8B}"
TRAIN_PARQUET="${TRAIN_PARQUET:-<DATA_DIR>/infer_evolve_grpo.parquet}"
TRAJECTORIES_JSONL="${TRAJECTORIES_JSONL:-outputs/infer_evolve_demo/rlvr_trajectories.jsonl}"

# Step 1: Convert filtered non-dead-group JSONL into parquet for verl (requires pyarrow/pandas on trainer host)
python3 - "${TRAJECTORIES_JSONL}" "${TRAIN_PARQUET}" <<'PY'
import json, sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
if not src.is_file():
    raise SystemExit(f"Missing {src}; run infer-evolve first.")
rows = [json.loads(ln) for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
print(f"Loaded {len(rows)} filtered InferEvolve RLVR trajectories from {src}")
try:
    import pandas as pd
    dst.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(dst, index=False)
    print(f"Wrote {dst}")
except ImportError:
    print("Install pandas+pyarrow on your training host to materialize parquet:", dst)
PY

# Step 2: Launch verl GRPO with vLLM / vLLM-Ascend rollout engine
cat <<EOF
Ready to launch verl GRPO on your cluster:
  python3 -m verl.trainer.main_ppo \\
    algorithm.adv_estimator=grpo \\
    data.train_files=${TRAIN_PARQUET} \\
    actor_rollout_ref.model.path=${MODEL_PATH} \\
    actor_rollout_ref.rollout.name=vllm \\
    actor_rollout_ref.rollout.n=4 \\
    trainer.n_gpus_per_node=8
EOF
