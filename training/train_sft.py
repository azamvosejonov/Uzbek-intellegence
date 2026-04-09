#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)


@dataclass
class RunSummary:
    model_path: str
    dataset_jsonl: str
    output_dir: str
    train_rows: int
    eval_rows: int
    learning_rate: float
    epochs: float
    per_device_batch_size: int
    gradient_accumulation_steps: int
    gradient_checkpointing: bool
    fp16: bool
    bf16: bool
    best_eval_loss: float | None
    finished_at: str


class EpochMetricsLogger(TrainerCallback):
    # NOTE: Writes per-epoch metrics so user can inspect quality drift.
    def __init__(self, out_path: Path):
        self.out_path = out_path
        self.rows: list[dict] = []

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        payload = {
            "event": "evaluate",
            "epoch": state.epoch,
            "global_step": state.global_step,
            "metrics": metrics or {},
        }
        self.rows.append(payload)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_path.write_text(json.dumps(self.rows, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
        return control


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Supervised fine-tuning for QA JSONL dataset.")
    p.add_argument("--model-path", required=True, help="Local base model path (HF format).")
    p.add_argument("--dataset-jsonl", required=True, help='JSONL with {"question":"...","answer":"..."} rows.')
    p.add_argument("--output-dir", default="training/out/final_model")
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--lr-scheduler-type", default="cosine")
    p.add_argument("--per-device-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=16)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--validation-split", type=float, default=0.02)
    p.add_argument("--logging-steps", type=int, default=20)
    p.add_argument("--save-total-limit", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--reinitialize-weights", action="store_true")
    p.add_argument("--quick-test-prompt", default="Sun'iy intellekt nima?")
    p.add_argument("--quick-test-max-new-tokens", type=int, default=120)
    return p.parse_args()


def format_qa(question: str, answer: str) -> str:
    # NOTE: Stable prompt format to make one-question/one-answer behavior consistent.
    q = (question or "").strip()
    a = (answer or "").strip()
    return f"### Savol:\n{q}\n\n### Javob:\n{a}"


def tokenize_batch(batch: dict, tokenizer, max_seq_len: int) -> dict:
    texts = [format_qa(q, a) for q, a in zip(batch["question"], batch["answer"])]
    tok = tokenizer(
        texts,
        truncation=True,
        max_length=max_seq_len,
        padding=False,
    )
    # NOTE: Causal LM target is next-token prediction on the same sequence.
    tok["labels"] = [ids[:] for ids in tok["input_ids"]]
    return tok


def maybe_reinitialize_weights(model) -> None:
    # NOTE: User requested fresh start; this resets trainable modules where possible.
    def _reset_module(module):
        reset_fn = getattr(module, "reset_parameters", None)
        if callable(reset_fn):
            reset_fn()

    model.apply(_reset_module)


def pick_precision_flags() -> tuple[bool, bool]:
    # NOTE: fp16/bf16 are only enabled on CUDA devices.
    if not torch.cuda.is_available():
        return False, False
    bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    if bf16_ok:
        return False, True
    return True, False


def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    model_path = Path(args.model_path).expanduser().resolve()
    dataset_path = Path(args.dataset_jsonl).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise SystemExit(f"[xato] model path topilmadi: {model_path}")
    if not dataset_path.exists():
        raise SystemExit(f"[xato] dataset JSONL topilmadi: {dataset_path}")

    if args.validation_split <= 0 or args.validation_split >= 0.5:
        raise SystemExit("[xato] --validation-split 0 va 0.5 oralig'ida bo'lishi kerak.")

    fp16, bf16 = pick_precision_flags()
    print(f"[info] precision -> fp16={fp16}, bf16={bf16}, cuda={torch.cuda.is_available()}")

    # NOTE: JSONL must contain question/answer columns.
    raw_ds = load_dataset("json", data_files=str(dataset_path), split="train")
    if "question" not in raw_ds.column_names or "answer" not in raw_ds.column_names:
        raise SystemExit('[xato] datasetda "question" va "answer" ustunlari bo\'lishi shart.')

    split = raw_ds.train_test_split(test_size=args.validation_split, seed=args.seed)
    train_ds = split["train"]
    eval_ds = split["test"]
    print(f"[info] dataset rows -> train={len(train_ds)}, eval={len(eval_ds)}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        # NOTE: Most CausalLM models need explicit pad token for batching.
        tokenizer.pad_token = tokenizer.eos_token

    train_tok = train_ds.map(
        lambda batch: tokenize_batch(batch, tokenizer, args.max_seq_len),
        batched=True,
        remove_columns=train_ds.column_names,
        num_proc=None,
        desc="Tokenizing train split",
    )
    eval_tok = eval_ds.map(
        lambda batch: tokenize_batch(batch, tokenizer, args.max_seq_len),
        batched=True,
        remove_columns=eval_ds.column_names,
        num_proc=None,
        desc="Tokenizing eval split",
    )

    dtype = torch.float16 if fp16 else (torch.bfloat16 if bf16 else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        trust_remote_code=args.trust_remote_code,
        torch_dtype=dtype,
    )

    if args.reinitialize_weights:
        maybe_reinitialize_weights(model)
        print("[info] model weights reset qilindi (reset_parameters mavjud modullarda).")

    # NOTE: Required for gradient checkpointing in most transformer models.
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=max(1, args.per_device_batch_size),
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        fp16=fp16,
        bf16=bf16,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=args.save_total_limit,
        dataloader_num_workers=max(0, args.num_workers),
        remove_unused_columns=False,
        report_to=[],
        seed=args.seed,
    )

    epoch_metrics_path = output_dir / "epoch_metrics.json"
    callbacks = [EpochMetricsLogger(epoch_metrics_path)]

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    print("[info] training boshlandi...")
    trainer.train()
    print("[info] training tugadi.")

    eval_metrics = trainer.evaluate()
    best_eval_loss = eval_metrics.get("eval_loss")
    if best_eval_loss is not None:
        try:
            ppl = math.exp(float(best_eval_loss))
            eval_metrics["eval_perplexity"] = ppl
        except Exception:
            pass

    # NOTE: Saves the final model/tokenizer in output_dir.
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # NOTE: Quick post-train inference test.
    test_prompt = f"### Savol:\n{args.quick_test_prompt}\n\n### Javob:\n"
    inputs = tokenizer(test_prompt, return_tensors="pt")
    device = trainer.model.device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        generated = trainer.model.generate(
            **inputs,
            max_new_tokens=args.quick_test_max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated_text = tokenizer.decode(generated[0], skip_special_tokens=True)
    if generated_text.startswith(test_prompt):
        answer_text = generated_text[len(test_prompt) :].strip()
    else:
        answer_text = generated_text.strip()

    quick_test_payload = {
        "prompt": args.quick_test_prompt,
        "response": answer_text,
    }
    (output_dir / "quick_test.json").write_text(
        json.dumps(quick_test_payload, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = RunSummary(
        model_path=str(model_path),
        dataset_jsonl=str(dataset_path),
        output_dir=str(output_dir),
        train_rows=len(train_tok),
        eval_rows=len(eval_tok),
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        per_device_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        fp16=fp16,
        bf16=bf16,
        best_eval_loss=float(best_eval_loss) if best_eval_loss is not None else None,
        finished_at=datetime.utcnow().isoformat() + "Z",
    )
    summary_payload = {
        "summary": asdict(summary),
        "final_eval_metrics": eval_metrics,
    }
    (output_dir / "train_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary_payload, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
