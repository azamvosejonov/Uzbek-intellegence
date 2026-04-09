#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Callable, Iterable


try:
    from datasets import load_dataset
except Exception:  # pragma: no cover
    load_dataset = None


MAX_DEFAULT_BYTES = 8 * 1024 * 1024 * 1024
LOCAL_TEXT_EXTS = {".txt", ".md", ".markdown", ".json", ".csv", ".tsv", ".log", ".html", ".htm", ".xml"}


def normalize_text(text: str) -> str:
    # NOTE: Shared text cleanup for all sources.
    value = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value).strip()
    return value


def _alpha_ratio(value: str) -> float:
    if not value:
        return 0.0
    letters = sum(1 for ch in value if ch.isalpha())
    return letters / max(1, len(value))


def looks_code_heavy(value: str) -> bool:
    # NOTE: User requested no programming/software-heavy corpus.
    text = normalize_text(value)
    lower = text.lower()
    code_markers = [
        "#include",
        "static ",
        "void ",
        "int ",
        "return ",
        "printf(",
        "def ",
        "class ",
        "public ",
        "private ",
        "import torch",
        "pip install",
    ]
    marker_hits = sum(1 for marker in code_markers if marker in lower)
    symbol_hits = sum(text.count(token) for token in ["{", "}", ";", "::", "->", "#define", "/*", "*/"])
    if marker_hits >= 2 and symbol_hits >= 4:
        return True
    if symbol_hits > 40 and _alpha_ratio(text) < 0.55:
        return True
    return False


def is_good_pair(question: str, answer: str, include_code: bool = False) -> bool:
    # NOTE: Quality filter and dedup guardrails.
    q = normalize_text(question)
    a = normalize_text(answer)
    if len(q) < 6 or len(a) < 20:
        return False
    if len(q) > 1200 or len(a) > 16000:
        return False
    if q.lower() == a.lower():
        return False
    if q.count("http") > 4 or a.count("http") > 12:
        return False
    if _alpha_ratio(q) < 0.40 or _alpha_ratio(a) < 0.40:
        return False
    if not include_code and (looks_code_heavy(q) or looks_code_heavy(a)):
        return False
    return True


def hash_pair(question: str, answer: str) -> str:
    payload = normalize_text(question).lower() + "\n---\n" + normalize_text(answer).lower()
    return hashlib.sha256(payload.encode("utf-8", errors="ignore")).hexdigest()


def to_row(question: str, answer: str, source: str) -> dict:
    return {"question": normalize_text(question), "answer": normalize_text(answer), "source": source}


def _safe_load_dataset(*args, **kwargs):
    # NOTE: Prefer streaming for large sources to keep RAM stable.
    try:
        return load_dataset(*args, streaming=True, **kwargs)
    except TypeError:
        return load_dataset(*args, **kwargs)


def _first_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        for item in value:
            text = _first_text(item)
            if text:
                return text
    if isinstance(value, dict):
        for key in ("text", "value", "answer", "passage", "content", "sentence"):
            if key in value:
                text = _first_text(value[key])
                if text:
                    return text
        for item in value.values():
            text = _first_text(item)
            if text:
                return text
    return ""


def _maybe_context(row: dict, keys: list[str], max_chars: int = 1600) -> str:
    for key in keys:
        if key not in row:
            continue
        text = normalize_text(_first_text(row.get(key)))
        if len(text) >= 50:
            return text[:max_chars]
    return ""


def iter_squad_v2(limit: int, include_code: bool) -> Iterable[dict]:
    ds = _safe_load_dataset("rajpurkar/squad_v2", split="train")
    count = 0
    for row in ds:
        q = _first_text(row.get("question", ""))
        a = _first_text((row.get("answers") or {}).get("text", "")) or _first_text(row.get("answer", ""))
        if not a:
            continue
        ctx = normalize_text(_first_text(row.get("context", "")))
        question = q if not ctx else f"{q}\n\nKontekst:\n{ctx[:1600]}"
        if is_good_pair(question, a, include_code=include_code):
            yield to_row(question, a, "SQuAD2")
            count += 1
            if count >= limit:
                break


def iter_hotpotqa(limit: int, include_code: bool) -> Iterable[dict]:
    ds = _safe_load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    count = 0
    for row in ds:
        q = _first_text(row.get("question", ""))
        a = _first_text(row.get("answer", ""))
        if not a:
            continue
        ctx = _maybe_context(row, ["context", "supporting_facts"])
        question = q if not ctx else f"{q}\n\nKontekst:\n{ctx}"
        if is_good_pair(question, a, include_code=include_code):
            yield to_row(question, a, "HotpotQA")
            count += 1
            if count >= limit:
                break


def iter_triviaqa(limit: int, include_code: bool) -> Iterable[dict]:
    ds = _safe_load_dataset("mandarjoshi/trivia_qa", "rc", split="train")
    count = 0
    for row in ds:
        q = _first_text(row.get("question", ""))
        a = _first_text((row.get("answer") or {}).get("value", "")) or _first_text(row.get("answer", ""))
        if not a:
            continue
        ctx = _maybe_context(row, ["search_results", "entity_pages"])
        question = q if not ctx else f"{q}\n\nKontekst:\n{ctx}"
        if is_good_pair(question, a, include_code=include_code):
            yield to_row(question, a, "TriviaQA")
            count += 1
            if count >= limit:
                break


def iter_wiki_qa(limit: int, include_code: bool) -> Iterable[dict]:
    ds = _safe_load_dataset("microsoft/wiki_qa", split="train")
    count = 0
    for row in ds:
        label = row.get("label")
        if label is not None and int(label) != 1:
            continue
        q = _first_text(row.get("question", "")) or _first_text(row.get("Question", ""))
        a = _first_text(row.get("answer", "")) or _first_text(row.get("Sentence", ""))
        if is_good_pair(q, a, include_code=include_code):
            yield to_row(q, a, "WikiQA")
            count += 1
            if count >= limit:
                break


def iter_natural_questions(limit: int, include_code: bool) -> Iterable[dict]:
    candidates = [("malteos/natural-questions", None), ("lighteval/natural_questions", None)]
    ds = None
    chosen = ""
    for name, cfg in candidates:
        try:
            ds = _safe_load_dataset(name, cfg, split="train")
            chosen = name
            break
        except Exception:
            continue
    if ds is None:
        return

    count = 0
    for row in ds:
        q = _first_text(row.get("question", "")) or _first_text(row.get("query", ""))
        a = _first_text(row.get("answer", "")) or _first_text(row.get("answer_passage", "")) or _first_text(row.get("long_answer", ""))
        if not a:
            continue
        ctx = _maybe_context(row, ["document", "context"])
        question = q if not ctx else f"{q}\n\nKontekst:\n{ctx}"
        if is_good_pair(question, a, include_code=include_code):
            yield to_row(question, a, f"NaturalQuestions({chosen})")
            count += 1
            if count >= limit:
                break


def iter_wikipedia(limit_per_lang: int, include_code: bool) -> Iterable[dict]:
    # NOTE: Use parquet-backed Wikimedia dataset (old "wikipedia" script is deprecated).
    configs = ["20231101.uz", "20231101.ru", "20231101.en"]
    for cfg in configs:
        ds = _safe_load_dataset("wikimedia/wikipedia", cfg, split="train[:1%]")
        count = 0
        for row in ds:
            title = normalize_text(_first_text(row.get("title", "")))
            text = normalize_text(_first_text(row.get("text", "")))
            if len(title) < 2 or len(text) < 200:
                continue
            q = f"{title} mavzusini qisqacha va aniq tushuntiring."
            a = text[:3000]
            if is_good_pair(q, a, include_code=include_code):
                yield to_row(q, a, f"Wikipedia({cfg})")
                count += 1
                if count >= limit_per_lang:
                    break


def iter_fineweb_edu(limit: int, include_code: bool) -> Iterable[dict]:
    ds = _safe_load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train")
    count = 0
    for row in ds:
        text = normalize_text(_first_text(row.get("text", "")))
        if len(text) < 280:
            continue
        q = "Quyidagi matn bo'yicha asosiy faktlar va xulosani aniq tushuntiring."
        a = text[:3000]
        if is_good_pair(q, a, include_code=include_code):
            yield to_row(q, a, "FineWeb-Edu")
            count += 1
            if count >= limit:
                break


def iter_gutenberg(limit: int, include_code: bool) -> Iterable[dict]:
    ds = _safe_load_dataset("NNEngine/Gutenberg-Clean-40M", split="train")
    count = 0
    for row in ds:
        text = normalize_text(_first_text(row.get("text", "")))
        if len(text) < 240:
            continue
        q = "Quyidagi matndan asosiy g'oya va muhim faktlarni tushuntiring."
        a = text[:3000]
        if is_good_pair(q, a, include_code=include_code):
            yield to_row(q, a, "Gutenberg")
            count += 1
            if count >= limit:
                break


def iter_local_fallback(root: Path, limit: int, include_code: bool) -> Iterable[dict]:
    if not root.exists():
        return
    count = 0
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in LOCAL_TEXT_EXTS:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        text = normalize_text(text)
        if len(text) < 200:
            continue
        q = f"{path.stem} mavzusini qisqacha tushuntiring."
        a = text[:3000]
        if is_good_pair(q, a, include_code=include_code):
            yield to_row(q, a, f"local({path})")
            count += 1
            if count >= limit:
                break


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build curated QA dataset up to max bytes (default: 8GB).")
    p.add_argument("--out-jsonl", default="training/out/train_qa.jsonl")
    p.add_argument("--stats-json", default="training/out/dataset_report.json")
    p.add_argument("--max-bytes", type=int, default=MAX_DEFAULT_BYTES)
    p.add_argument("--max-per-source", type=int, default=120000)
    p.add_argument("--include-code", action="store_true", help="Include programming/code-heavy pairs.")
    p.add_argument("--local-fallback-dir", default="kb_data")
    return p.parse_args()


def write_jsonl(path: Path, rows: Iterable[dict], max_bytes: int, seen_hashes: set[str]) -> tuple[int, int]:
    written = 0
    bytes_written = path.stat().st_size if path.exists() else 0
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            key = hash_pair(row["question"], row["answer"])
            if key in seen_hashes:
                continue
            seen_hashes.add(key)
            line = json.dumps(row, ensure_ascii=True) + "\n"
            raw = line.encode("utf-8")
            if bytes_written + len(raw) > max_bytes:
                break
            f.write(line)
            written += 1
            bytes_written += len(raw)
    return written, bytes_written


def main() -> int:
    args = parse_args()
    if load_dataset is None:
        raise SystemExit("datasets kutubxonasi topilmadi. Avval `pip install -r training/requirements.txt` ishga tushiring.")

    out = Path(args.out_jsonl).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    stats_path = Path(args.stats_json).resolve()
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    max_bytes = int(args.max_bytes)
    per_source = int(args.max_per_source)
    include_code = bool(args.include_code)
    seen_hashes: set[str] = set()
    total_rows = 0
    total_bytes = 0

    # NOTE: Priority order follows user request: premium QA -> encyclopedic -> fresh web -> books.
    sources: list[tuple[str, Callable[[], Iterable[dict]]]] = [
        ("SQuAD2", lambda: iter_squad_v2(max(50000, per_source // 2), include_code=include_code)),
        ("NaturalQuestions", lambda: iter_natural_questions(max(50000, per_source // 2), include_code=include_code)),
        ("HotpotQA", lambda: iter_hotpotqa(max(50000, per_source // 2), include_code=include_code)),
        ("TriviaQA", lambda: iter_triviaqa(max(50000, per_source // 2), include_code=include_code)),
        ("WikiQA", lambda: iter_wiki_qa(max(30000, per_source // 4), include_code=include_code)),
        ("Wikipedia", lambda: iter_wikipedia(max(12000, per_source // 8), include_code=include_code)),
        ("FineWeb-Edu", lambda: iter_fineweb_edu(max(40000, per_source // 4), include_code=include_code)),
        ("Gutenberg", lambda: iter_gutenberg(max(30000, per_source // 4), include_code=include_code)),
    ]

    stats = []
    for name, loader in sources:
        try:
            written, total_bytes = write_jsonl(out, loader(), max_bytes=max_bytes, seen_hashes=seen_hashes)
            total_rows += written
            stats.append({"source": name, "written_rows": written, "total_bytes": total_bytes})
            print(f"[ok] {name}: {written} rows")
        except Exception as exc:
            stats.append({"source": name, "written_rows": 0, "error": str(exc)})
            print(f"[warn] {name}: {exc}")
        if total_bytes >= max_bytes:
            break

    # NOTE: Local fallback keeps pipeline working in offline environments.
    if total_rows == 0 and total_bytes < max_bytes:
        fallback_root = Path(args.local_fallback_dir).resolve()
        try:
            written, total_bytes = write_jsonl(
                out,
                iter_local_fallback(fallback_root, max(50000, per_source // 2), include_code=include_code),
                max_bytes=max_bytes,
                seen_hashes=seen_hashes,
            )
            total_rows += written
            stats.append({"source": f"local-fallback({fallback_root})", "written_rows": written, "total_bytes": total_bytes})
            print(f"[ok] local-fallback: {written} rows")
        except Exception as exc:
            stats.append({"source": "local-fallback", "written_rows": 0, "error": str(exc)})
            print(f"[warn] local-fallback: {exc}")

    report = {
        "ok": True,
        "out_jsonl": str(out),
        "rows": total_rows,
        "bytes": total_bytes,
        "max_bytes": max_bytes,
        "include_code": include_code,
        "sources": stats,
    }
    stats_path.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
