#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def remove_path(path: Path) -> bool:
    # NOTE: Safe delete helper for files/dirs.
    if not path.exists():
        return False
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reset old learned artifacts/checkpoints.")
    p.add_argument("--project-root", default=".")
    p.add_argument("--remove-kb", action="store_true")
    p.add_argument("--remove-kb-data", action="store_true")
    p.add_argument("--remove-outputs", action="store_true")
    p.add_argument("--remove-training-out", action="store_true")
    p.add_argument("--remove-pycache", action="store_true")
    p.add_argument("--yes", action="store_true", help="Skip confirmation prompt.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.project_root).resolve()

    targets = []
    # NOTE: Common checkpoint patterns from HF/Trainer.
    for p in root.glob("**/checkpoint-*"):
        targets.append(p)
    for pattern in (
        "**/*.pt",
        "**/*.bin",
        "**/*.safetensors",
        "**/*.ckpt",
        "**/trainer_state.json",
        "**/optimizer.pt",
        "**/scheduler.pt",
        "**/rng_state.pth",
    ):
        for p in root.glob(pattern):
            if "/models/" in str(p).replace("\\", "/"):
                # NOTE: Keep manually provided base model files in models/.
                continue
            targets.append(p)

    # NOTE: Optional cleanup for KB and runtime outputs.
    if args.remove_kb:
        targets.extend(
            [
                root / "kb" / "kb.sqlite",
                root / "kb" / "kb.sqlite-shm",
                root / "kb" / "kb.sqlite-wal",
            ]
        )
    if args.remove_kb_data:
        targets.append(root / "kb_data" / "online")
    if args.remove_outputs:
        targets.append(root / "outputs")
    if args.remove_training_out:
        targets.append(root / "training" / "out")
    if args.remove_pycache:
        for p in root.glob("**/__pycache__"):
            targets.append(p)
        for p in root.glob("**/*.pyc"):
            targets.append(p)

    # NOTE: Deduplicate target paths.
    uniq = []
    seen = set()
    for t in targets:
        key = str(t.resolve()) if t.exists() else str(t)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(t)

    if not args.yes:
        print("Quyidagi fayllar/o'rinlar o'chiriladi:")
        for t in uniq:
            print("-", t)
        ans = input("Davom etilsinmi? (yes/no): ").strip().lower()
        if ans != "yes":
            print("Bekor qilindi.")
            return 1

    removed = 0
    for t in uniq:
        if remove_path(t):
            removed += 1

    print(f"[ok] O'chirilgan targetlar soni: {removed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
