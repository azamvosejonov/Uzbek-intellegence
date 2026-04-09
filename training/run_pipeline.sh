#!/usr/bin/env bash
set -euo pipefail

# NOTE: One-command pipeline for analysis -> reset -> dataset -> train.
PROJECT_ROOT="${PROJECT_ROOT:-.}"
MODEL_PATH="${MODEL_PATH:-}"
OUTPUT_DIR="${OUTPUT_DIR:-training/out/final_model}"
DATASET_JSONL="${DATASET_JSONL:-training/out/train_qa.jsonl}"
MAX_BYTES="${MAX_BYTES:-8589934592}"
MAX_PER_SOURCE="${MAX_PER_SOURCE:-120000}"
EPOCHS="${EPOCHS:-3}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-2048}"
VALIDATION_SPLIT="${VALIDATION_SPLIT:-0.02}"
REINIT_WEIGHTS="${REINIT_WEIGHTS:-1}"

if [[ -z "${MODEL_PATH}" ]]; then
  echo "[xato] MODEL_PATH env berilmagan."
  echo "Misol: MODEL_PATH=/path/to/local/base-model training/run_pipeline.sh"
  exit 1
fi

python3 training/project_analysis.py \
  --project-root "${PROJECT_ROOT}" \
  --out training/out/project_analysis.json

python3 training/reset_state.py \
  --project-root "${PROJECT_ROOT}" \
  --remove-kb \
  --remove-kb-data \
  --remove-outputs \
  --remove-training-out \
  --remove-pycache \
  --yes

python3 training/build_qa_dataset.py \
  --out-jsonl "${DATASET_JSONL}" \
  --stats-json training/out/dataset_report.json \
  --max-bytes "${MAX_BYTES}" \
  --max-per-source "${MAX_PER_SOURCE}"

TRAIN_ARGS=(
  --model-path "${MODEL_PATH}"
  --dataset-jsonl "${DATASET_JSONL}"
  --output-dir "${OUTPUT_DIR}"
  --epochs "${EPOCHS}"
  --learning-rate "${LEARNING_RATE}"
  --per-device-batch-size "${PER_DEVICE_BATCH_SIZE}"
  --gradient-accumulation-steps "${GRAD_ACCUM}"
  --max-seq-len "${MAX_SEQ_LEN}"
  --validation-split "${VALIDATION_SPLIT}"
)

if [[ "${REINIT_WEIGHTS}" == "1" ]]; then
  TRAIN_ARGS+=(--reinitialize-weights)
fi

python3 training/train_sft.py "${TRAIN_ARGS[@]}"

echo "[ok] Pipeline tugadi: ${OUTPUT_DIR}"
