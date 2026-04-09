# Local Retraining Pipeline (8 GB max)

This folder provides a practical end-to-end pipeline for your request:

1. Analyze current code and architecture
2. Reset old training artifacts/checkpoints
3. Build a mixed QA dataset (max size limit)
4. Deduplicate and quality-filter data
5. Train SFT model (with scheduler, grad checkpointing, fp16 on GPU)
6. Log metrics per epoch
7. Save final model + run a quick inference test

Default curated non-code sources in `build_qa_dataset.py`:
- SQuAD 2.0
- Natural Questions
- HotpotQA
- TriviaQA
- WikiQA
- Wikimedia Wikipedia (uz/ru/en)
- FineWeb-Edu
- Project Gutenberg cleaned corpus

## 0) Install dependencies

```bash
python3 -m venv .venv_train
source .venv_train/bin/activate
pip install -r training/requirements.txt
```

Install PyTorch separately (choose one):

```bash
# CPU
pip install --index-url https://download.pytorch.org/whl/cpu torch

# NVIDIA GPU (CUDA 12.4 example)
pip install --index-url https://download.pytorch.org/whl/cu124 torch
```

## 1) Analyze current project

```bash
python3 training/project_analysis.py \
  --project-root . \
  --out training/out/project_analysis.json
```

## 2) Clear old learned artifacts

```bash
python3 training/reset_state.py \
  --project-root . \
  --remove-kb \
  --remove-kb-data \
  --remove-outputs \
  --remove-training-out \
  --remove-pycache \
  --yes
```

## 3) Build QA dataset (max 8 GB)

```bash
python3 training/build_qa_dataset.py \
  --out-jsonl training/out/train_qa.jsonl \
  --stats-json training/out/dataset_report.json \
  --max-bytes 8589934592 \
  --max-per-source 120000
```

If HuggingFace/online download is blocked, script automatically falls back to local `kb_data/` text files.
This builder is configured for non-code, factual QA corpora by default.

## 4) Train (SFT)

Pick a local base model first (for example, any local HF model directory):

```bash
python3 training/train_sft.py \
  --model-path /path/to/local/base-model \
  --dataset-jsonl training/out/train_qa.jsonl \
  --output-dir training/out/final_model \
  --epochs 3 \
  --learning-rate 1e-4 \
  --per-device-batch-size 1 \
  --gradient-accumulation-steps 16 \
  --max-seq-len 2048 \
  --validation-split 0.02 \
  --reinitialize-weights
```

## 5) Verify with 10 QA prompts

```bash
python3 training/verify_qa.py \
  --model-path training/out/final_model \
  --out training/out/verification.json
```

## Export to llama.cpp runtime

After fine-tuning, export to GGUF and place model in runtime folder:

```bash
python3 llama.cpp/convert_hf_to_gguf.py \
  training/out/final_model \
  --outfile models/llm/ui_beta.gguf
```

## One-command pipeline

```bash
MODEL_PATH=/path/to/local/base-model \
training/run_pipeline.sh
```

## Docker run (existing container)

If you prefer Docker shell:

```bash
docker compose exec mening-modelim bash -lc '
  cd /app &&
  MODEL_PATH=/host_home/path/to/base-model \
  training/run_pipeline.sh
'
```

## Notes

- "OpenAI/Gemini style full pretraining" is not feasible on a normal local machine.
- This pipeline is a realistic local alternative: base model + high quality SFT data + controlled training.
- If you have no GPU, training will be very slow.
