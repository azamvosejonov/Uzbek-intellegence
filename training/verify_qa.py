#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_QUESTIONS = [
    "Fotosintez jarayoni qanday ishlaydi?",
    "Qaysi omillar iqlim o'zgarishiga eng ko'p ta'sir qiladi?",
    "PCR testi nimani aniqlaydi?",
    "Inflyatsiya nima va u narxlarga qanday ta'sir qiladi?",
    "Qadimgi Misr sivilizatsiyasining asosiy yutuqlari nimalar?",
    "Elektr energiyasi ishlab chiqarishning qayta tiklanuvchi usullari qaysilar?",
    "Miya xotirani qanday shakllantiradi?",
    "Demokratiya va avtoritar boshqaruv o'rtasidagi asosiy farq nima?",
    "Sun'iy intellektda noxolislik (bias) nima degani?",
    "Suv tanqisligini kamaytirish uchun qaysi choralar samarali?",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Quick QA verification on trained model.")
    p.add_argument("--model-path", required=True)
    p.add_argument("--out", default="training/out/verification.json")
    p.add_argument("--max-new-tokens", type=int, default=180)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    model_path = Path(args.model_path).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(model_path))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(str(model_path))
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    rows = []
    for question in DEFAULT_QUESTIONS:
        prompt = f"### Savol:\n{question}\n\n### Javob:\n"
        inputs = tok(prompt, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        text = tok.decode(out_ids[0], skip_special_tokens=True)
        answer = text[len(prompt) :].strip() if text.startswith(prompt) else text.strip()
        rows.append({"question": question, "answer": answer})

    payload = {"ok": True, "model_path": str(model_path), "results": rows}
    out.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
