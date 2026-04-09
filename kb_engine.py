#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".json",
    ".csv",
    ".tsv",
    ".log",
    ".xml",
    ".html",
    ".htm",
    ".rst",
    ".ini",
    ".yaml",
    ".yml",
    ".py",
    ".js",
    ".ts",
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".cu",
    ".cuh",
    ".java",
    ".go",
    ".rs",
    ".swift",
    ".kt",
    ".kts",
    ".scala",
    ".rb",
    ".php",
    ".lua",
    ".sql",
    ".sh",
    ".bash",
    ".zsh",
    ".ps1",
    ".bat",
    ".cmd",
    ".toml",
    ".cfg",
    ".conf",
    ".cmake",
    ".mk",
    ".make",
}
TEXT_BASENAMES = {
    "makefile",
    "cmakelists.txt",
    "dockerfile",
    "readme",
    "changelog",
    "readme.md",
    "readme.txt",
}
TEXT_SAMPLE_BYTES = 4096
IGNORE_DIR_NAMES = {
    ".git",
    ".hg",
    ".svn",
    ".cline",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".cache",
    ".idea",
    "node_modules",
    "venv",
    ".venv",
    ".tox",
    "dist",
    "build",
    "target",
    "legal",
}
QUERY_STOPWORDS = {
    "a",
    "an",
    "and",
    "or",
    "the",
    "is",
    "are",
    "bu",
    "va",
    "ham",
    "nima",
    "qanday",
    "qanaqa",
    "salom",
}
LOW_QUALITY_PATH_TOKENS = {
    "/legal/",
    "/licenses/",
    "/license",
    "/third_party/",
    "/vendor/",
    "/benchmark/",
    "/benchmarks/",
    "/.cline/",
    "taskhistory",
    "ui_messages",
    "api_conversation_history",
}
HIGH_QUALITY_PATH_TOKENS = {
    "/docs/",
    "/doc/",
    "/guide/",
    "/manual/",
    "readme",
    "tutorial",
}


@dataclass
class KBStats:
    db_path: str
    chunks: int
    sources: int
    total_chars: int
    indexed_bytes: int


@dataclass
class KBHit:
    source_path: str
    title: str
    snippet: str
    score: float


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_path TEXT NOT NULL,
            title TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
        USING fts5(
            title,
            content,
            source_path,
            tokenize='unicode61'
        );
        """
    )
    conn.commit()


def clear_kb(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM chunks;")
    conn.execute("DELETE FROM chunks_fts;")
    conn.commit()


def _looks_like_text_file(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            sample = f.read(TEXT_SAMPLE_BYTES)
    except Exception:
        return False
    if not sample:
        return False
    if b"\x00" in sample:
        return False
    try:
        sample.decode("utf-8")
        return True
    except UnicodeDecodeError:
        # Still allow mostly printable text that has a few broken bytes.
        printable = sum(32 <= b <= 126 or b in (9, 10, 13) for b in sample)
        return printable / len(sample) >= 0.85


def _is_text_candidate(path: Path) -> bool:
    name = path.name.lower()
    if path.suffix.lower() in TEXT_EXTENSIONS or name in TEXT_BASENAMES:
        return True
    # Some repositories use extensionless files for data/config/text.
    return "." not in name


def _iter_files(root: Path) -> Iterable[Path]:
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        pruned: list[str] = []
        for d in dirnames:
            dl = d.lower()
            if dl in IGNORE_DIR_NAMES:
                continue
            if d.startswith(".") and dl not in {".github"}:
                continue
            pruned.append(d)
        dirnames[:] = pruned
        for filename in filenames:
            yield Path(dirpath) / filename


def iter_text_files(source_paths: Iterable[Path]) -> Iterable[Path]:
    for root in source_paths:
        if root.is_file():
            if _is_text_candidate(root) and _looks_like_text_file(root):
                yield root
            continue
        if not root.exists():
            continue
        for p in _iter_files(root):
            if _is_text_candidate(p) and _looks_like_text_file(p):
                yield p


def read_text(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() in {".html", ".htm"}:
        raw = re.sub(r"<script.*?>.*?</script>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
        raw = re.sub(r"<style.*?>.*?</style>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
        raw = re.sub(r"<[^>]+>", " ", raw)
    elif path.suffix.lower() == ".json":
        try:
            obj = json.loads(raw)
            raw = json.dumps(obj, ensure_ascii=True, indent=2)
        except Exception:
            pass
    raw = re.sub(r"\r\n?", "\n", raw)
    raw = re.sub(r"[ \t]+", " ", raw)
    raw = re.sub(r"\n{3,}", "\n\n", raw).strip()
    return raw


def chunk_text(text: str, max_chars: int = 1800, overlap: int = 250) -> list[str]:
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def build_kb(
    db_path: Path,
    sources: list[Path],
    clear_existing: bool = False,
    max_total_bytes: int | None = None,
) -> dict:
    conn = _connect(db_path)
    init_schema(conn)
    if clear_existing:
        clear_kb(conn)

    inserted = 0
    files = 0
    indexed_bytes = 0
    truncated_files = 0
    total_chars = 0
    for path in iter_text_files(sources):
        if max_total_bytes is not None and indexed_bytes >= max_total_bytes:
            break
        try:
            text = read_text(path)
        except Exception:
            continue
        if not text:
            continue
        encoded = text.encode("utf-8", errors="ignore")
        if max_total_bytes is not None:
            remain = max_total_bytes - indexed_bytes
            if remain <= 0:
                break
            if len(encoded) > remain:
                # Truncate safely by decoding with ignore.
                text = encoded[:remain].decode("utf-8", errors="ignore")
                encoded = text.encode("utf-8", errors="ignore")
                truncated_files += 1
            if not text.strip():
                break
        chunks = chunk_text(text)
        if not chunks:
            continue
        files += 1
        title = path.name
        source_path = str(path.resolve())
        for idx, content in enumerate(chunks):
            cur = conn.execute(
                "INSERT INTO chunks(source_path, title, chunk_index, content) VALUES (?, ?, ?, ?)",
                (source_path, title, idx, content),
            )
            row_id = cur.lastrowid
            conn.execute(
                "INSERT INTO chunks_fts(rowid, title, content, source_path) VALUES (?, ?, ?, ?)",
                (row_id, title, content, source_path),
            )
            inserted += 1
            total_chars += len(content)
        indexed_bytes += len(encoded)
        if inserted % 500 == 0:
            conn.commit()
        if max_total_bytes is not None and indexed_bytes >= max_total_bytes:
            break
    conn.commit()
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('indexed_bytes', ?)", (str(indexed_bytes),))
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('chunks', ?)", (str(inserted),))
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('sources', ?)", (str(files),))
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('total_chars', ?)", (str(total_chars),))
    conn.commit()
    stats = get_stats(db_path)
    return {
        "files_indexed": files,
        "chunks_inserted": inserted,
        "indexed_bytes": indexed_bytes,
        "truncated_files": truncated_files,
        "stats": {
            "chunks": stats.chunks,
            "sources": stats.sources,
            "db_path": stats.db_path,
            "total_chars": stats.total_chars,
        },
    }


def _query_tokens(query: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9_'-]{2,}", query.lower())
    return [t for t in tokens if t not in QUERY_STOPWORDS and not _is_noise_token(t)][:24]


def _is_noise_token(token: str) -> bool:
    if len(token) >= 4 and len(set(token)) <= 2:
        return True
    if token.isdigit() and len(token) > 6:
        return True
    return False


def _to_fts_query(tokens: list[str], mode: str) -> str:
    if not tokens:
        return ""
    safe_tokens = []
    for token in tokens:
        clean = token.replace('"', "")
        if not clean:
            continue
        # Quote tokens to avoid FTS parser errors on punctuation (e.g. ob-havo).
        safe_tokens.append(f'"{clean}"')
    if not safe_tokens:
        return ""
    if mode == "and":
        return " ".join(safe_tokens)
    return " OR ".join(safe_tokens)


def _clean_fragment(text: str, max_len: int = 340) -> str:
    cleaned = (text or "").replace("[", "").replace("]", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.strip(" -,.")
    if len(cleaned) > max_len:
        trimmed = cleaned[:max_len].rsplit(" ", 1)[0].strip()
        cleaned = (trimmed or cleaned[:max_len]).rstrip(" -,.") + "..."
    return cleaned


def _path_penalty(path: str) -> float:
    p = path.lower()
    penalty = 0.0
    if any(tok in p for tok in LOW_QUALITY_PATH_TOKENS):
        penalty += 2.5
    if p.endswith((".csv", ".tsv", ".log")):
        penalty += 1.0
    if any(tok in p for tok in HIGH_QUALITY_PATH_TOKENS):
        penalty -= 0.4
    return penalty


def _token_overlap(text: str, tokens: list[str]) -> int:
    lower = text.lower()
    return sum(1 for token in tokens if token in lower)


def _is_low_quality_snippet(text: str) -> bool:
    sample = (text or "").strip().lower()
    if len(sample) < 28:
        return True
    letters = re.findall(r"[a-z]", sample)
    if not letters:
        return True
    unique_letters = len(set(letters))
    if unique_letters <= 3 and len(letters) > 24:
        return True
    freq = {}
    for ch in letters:
        freq[ch] = freq.get(ch, 0) + 1
    if max(freq.values()) / len(letters) > 0.55:
        return True
    if sample.count("\\") > max(6, len(sample) // 14):
        return True
    return False


def _rows_to_hits(rows: list[tuple]) -> list[KBHit]:
    return [
        KBHit(
            source_path=r[0],
            title=r[1],
            snippet=_clean_fragment((r[2] or "").replace("\n", " ")),
            score=float(r[3]),
        )
        for r in rows
    ]


def _rerank_hits(hits: list[KBHit], tokens: list[str], top_k: int) -> list[KBHit]:
    min_overlap = 2 if len(tokens) >= 3 else (1 if tokens else 0)
    scored: list[tuple[float, KBHit]] = []
    for hit in hits:
        overlap = _token_overlap(hit.snippet, tokens)
        rank = hit.score + _path_penalty(hit.source_path) - (0.22 * overlap)
        if overlap < min_overlap:
            rank += 2.2
        scored.append((rank, hit))
    scored.sort(key=lambda item: item[0])

    selected: list[KBHit] = []
    seen = set()
    for _, hit in scored:
        key = (hit.source_path, hit.snippet[:140])
        if key in seen:
            continue
        seen.add(key)
        selected.append(hit)
        if len(selected) >= top_k:
            break
    return selected


def search_kb(db_path: Path, query: str, top_k: int = 5) -> list[KBHit]:
    if not db_path.exists():
        return []
    tokens = _query_tokens(query)
    if not tokens:
        return []
    conn = _connect(db_path)
    init_schema(conn)
    sql = """
    SELECT
        c.source_path,
        c.title,
        substr(c.content, 1, 460) AS snip,
        bm25(chunks_fts) AS score
    FROM chunks_fts
    JOIN chunks c ON c.id = chunks_fts.rowid
    WHERE chunks_fts MATCH ?
    ORDER BY score
    LIMIT ?
    """

    # 1) strict AND query, 2) fallback OR query for short/mixed-language prompts.
    and_q = _to_fts_query(tokens, mode="and")
    rows = conn.execute(sql, (and_q, int(max(top_k * 12, top_k)))).fetchall()
    if rows:
        return _rerank_hits(_rows_to_hits(rows), tokens=tokens, top_k=top_k)

    if len(tokens) == 1:
        return []
    or_q = _to_fts_query(tokens, mode="or")
    rows = conn.execute(sql, (or_q, int(max(top_k * 12, top_k)))).fetchall()
    return _rerank_hits(_rows_to_hits(rows), tokens=tokens, top_k=top_k)


def _build_formal_answer(question: str, hits: list[KBHit], top_k: int) -> str:
    tokens = _query_tokens(question)
    min_overlap = 2 if len(tokens) >= 3 else (1 if tokens else 0)
    picked: list[KBHit] = []
    for hit in hits:
        if _is_low_quality_snippet(hit.snippet):
            continue
        if len(tokens) >= 2 and _token_overlap(hit.snippet, tokens) < min_overlap:
            continue
        picked.append(hit)
        if len(picked) >= top_k:
            break
    if not picked:
        for hit in hits:
            if _is_low_quality_snippet(hit.snippet):
                continue
            picked.append(hit)
            if len(picked) >= top_k:
                break

    lead = picked[0].snippet if picked else ""
    if not lead:
        return ""

    lines = ["Qisqa javob:", lead]
    if len(picked) > 1:
        lines.append("")
        lines.append("Asosiy dalillar:")
        for idx, hit in enumerate(picked[1:], start=1):
            lines.append(f"{idx}. {hit.snippet}")
    lines.append("")
    lines.append("Eslatma: javob lokal bilimlar bazasi asosida tuzildi.")
    return "\n".join(lines)


def answer_from_kb(db_path: Path, question: str, top_k: int = 5) -> dict | None:
    hits = search_kb(db_path, question, top_k=top_k)
    if not hits:
        return None

    response_text = _build_formal_answer(question, hits, top_k=top_k)
    if not response_text:
        return None
    uniq_sources = []
    seen = set()
    for hit in hits:
        if hit.source_path not in seen:
            seen.add(hit.source_path)
            uniq_sources.append(hit.source_path)

    lines = [response_text, "", "Manbalar:"]
    for src in uniq_sources[:6]:
        lines.append(f"- {src}")
    return {
        "text": "\n".join(lines),
        "sources": uniq_sources,
        "hits": [hit.__dict__ for hit in hits],
    }


def get_stats(db_path: Path) -> KBStats:
    if not db_path.exists():
        return KBStats(db_path=str(db_path), chunks=0, sources=0, total_chars=0, indexed_bytes=0)
    conn = _connect(db_path)
    init_schema(conn)
    meta_rows = conn.execute(
        "SELECT key, value FROM meta WHERE key IN ('chunks', 'sources', 'total_chars', 'indexed_bytes')"
    ).fetchall()
    meta = {str(k): str(v) for k, v in meta_rows}

    def as_int(key: str, default: int = 0) -> int:
        val = meta.get(key, "")
        return int(val) if val.isdigit() else default

    chunks = as_int("chunks", 0)
    sources = as_int("sources", 0)
    total_chars = as_int("total_chars", 0)
    indexed_bytes = as_int("indexed_bytes", 0)

    if chunks <= 0:
        seq_row = conn.execute("SELECT seq FROM sqlite_sequence WHERE name='chunks'").fetchone()
        if seq_row and str(seq_row[0]).isdigit():
            chunks = int(seq_row[0])
    return KBStats(
        db_path=str(db_path),
        chunks=chunks,
        sources=sources,
        total_chars=total_chars,
        indexed_bytes=indexed_bytes,
    )
