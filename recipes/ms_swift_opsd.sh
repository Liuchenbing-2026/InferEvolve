#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Feed verified InferEvolve RLVR trajectories into ms-swift OPSD / RLSD self-distillation.
# Fill in placeholder paths on your Ascend NPU or GPU training host before running.

set -euo pipefail

MODEL_PATH="${MODEL_PATH:-<WEIGHTS_DIR>/Qwen3-8B}"
TRAJECTORIES_JSONL="${TRAJECTORIES_JSONL:-outputs/infer_evolve_demo/rlvr_trajectories.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-<OUTPUT_DIR>/ms_swift_opsd_ckpt}"

if [[ ! -f "${TRAJECTORIES_JSONL}" ]]; then
  echo "ERROR: trajectories file not found: ${TRAJECTORIES_JSONL}" >&2
  echo "Run 'infer-evolve demo' or 'infer-evolve run' first to generate rlvr_trajectories.jsonl." >&2
  exit 1
fi

# InferEvolve exports both student `prompt` and privileged `teacher_prompt`
# (conditioned on the highest-scoring verified sibling diff) for OPSD/RLSD.
swift rlhf \
  --rlhf_type gkd \
  --model "${MODEL_PATH}" \
  --dataset "${TRAJECTORIES_JSONL}" \
  --output_dir "${OUTPUT_DIR}" \
  --train_type lora \
  --lora_rank 16 \
  --learning_rate 5e-6 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --use_vllm true \
  --vllm_mode colocate
