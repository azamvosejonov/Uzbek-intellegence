#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from kb_engine import answer_from_kb, build_kb, get_stats


ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "kb" / "kb.sqlite"
DEFAULT_SOURCE = ROOT / "kb_data"


def cmd_build(args: argparse.Namespace) -> int:
    sources = [Path(p).expanduser().resolve() for p in args.source]
    db = Path(args.db).expanduser().resolve()
    max_bytes = None if args.max_bytes is None or args.max_bytes <= 0 else int(args.max_bytes)
    res = build_kb(db, sources=sources, clear_existing=args.clear, max_total_bytes=max_bytes)
    print(json.dumps({"ok": True, **res}, ensure_ascii=True, indent=2))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    db = Path(args.db).expanduser().resolve()
    st = get_stats(db)
    print(
        json.dumps(
            {
                "ok": True,
                "db_path": st.db_path,
                "chunks": st.chunks,
                "sources": st.sources,
            },
            ensure_ascii=True,
            indent=2,
        )
    )
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    db = Path(args.db).expanduser().resolve()
    ans = answer_from_kb(db, args.question, top_k=args.top_k)
    if not ans:
        print(json.dumps({"ok": False, "error": "No KB result"}, ensure_ascii=True, indent=2))
        return 1
    print(json.dumps({"ok": True, **ans}, ensure_ascii=True, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="KB manager for ui_beta")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Build KB from text files")
    b.add_argument("--source", action="append", default=[str(DEFAULT_SOURCE)], help="Source dir/file")
    b.add_argument("--db", default=str(DEFAULT_DB))
    b.add_argument("--clear", action="store_true")
    b.add_argument("--max-bytes", type=int, default=None, help="Max total indexed bytes")

    s = sub.add_parser("stats", help="Show KB stats")
    s.add_argument("--db", default=str(DEFAULT_DB))

    a = sub.add_parser("ask", help="Ask KB directly")
    a.add_argument("--db", default=str(DEFAULT_DB))
    a.add_argument("--question", required=True)
    a.add_argument("--top-k", type=int, default=5)

    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.cmd == "build":
        return cmd_build(args)
    if args.cmd == "stats":
        return cmd_stats(args)
    if args.cmd == "ask":
        return cmd_ask(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
