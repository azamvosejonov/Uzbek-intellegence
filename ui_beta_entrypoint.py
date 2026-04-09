#!/usr/bin/env python3
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


APP_ROOT = Path("/app")
HOST_HOME = Path("/host_home")
LLM_DIR = APP_ROOT / "models" / "llm"
IMAGE_DIR = APP_ROOT / "models" / "image"
KB_DATA_DIR = APP_ROOT / "kb_data"
KB_DB = APP_ROOT / "kb" / "kb.sqlite"
KB_SOURCE_EXTS = {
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
}

LLM_EXTS = {".gguf"}
IMAGE_EXTS = {".safetensors", ".gguf", ".ckpt", ".pth"}
IGNORE_TOKENS = ("ggml-vocab", "tokenizer", "mmproj")


def _read_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
        return value if value > 0 else default
    except ValueError:
        return default


MIN_SIZE_BYTES = _read_int_env("UI_BETA_MODEL_MIN_BYTES", 20 * 1024 * 1024)


def is_placeholder(v: str) -> bool:
    return "your_model" in (v or "").lower()


def scan_dir_for_models(root: Path, exts: set[str], limit: int = 40) -> list[Path]:
    if not root.exists():
        return []
    found: list[Path] = []
    try:
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix.lower() not in exts:
                continue
            if any(t in p.name.lower() for t in IGNORE_TOKENS):
                continue
            try:
                if p.stat().st_size < MIN_SIZE_BYTES:
                    continue
            except Exception:
                continue
            found.append(p)
            if len(found) >= limit:
                break
    except Exception:
        return []
    return found


def pick_local_model(model_dir: Path, exts: set[str]) -> Path | None:
    candidates = scan_dir_for_models(model_dir, exts, limit=10)
    return candidates[0] if candidates else None


def pick_host_model(kind: str) -> Path | None:
    # NOTE: Disabled by default for strict local-only ownership.
    if os.environ.get("UI_BETA_ALLOW_HOST_AUTOLINK", "").strip() != "1":
        return None
    if not HOST_HOME.exists():
        return None
    if kind == "llm":
        exts = LLM_EXTS
        search_roots = [
            HOST_HOME / "Downloads",
            HOST_HOME / "Desktop",
            HOST_HOME / "Documents",
            HOST_HOME / ".cache" / "huggingface" / "hub",
        ]
    else:
        exts = IMAGE_EXTS
        search_roots = [
            HOST_HOME / "Downloads",
            HOST_HOME / "Desktop",
            HOST_HOME / "Documents",
            HOST_HOME / ".cache" / "huggingface" / "hub",
        ]

    for root in search_roots:
        candidates = scan_dir_for_models(root, exts, limit=30)
        if candidates:
            return candidates[0]
    return None


def ensure_symlink(target: Path, link_path: Path) -> Path:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.exists() or link_path.is_symlink():
        try:
            link_path.unlink()
        except Exception:
            pass
    link_path.symlink_to(target)
    return link_path


def resolve_model(kind: str, env_var: str, model_dir: Path, exts: set[str]) -> str:
    current = os.environ.get(env_var, "").strip()
    if current and not is_placeholder(current):
        p = Path(current)
        if not p.is_absolute():
            p = (APP_ROOT / p).resolve()
        if p.exists():
            print(f"[ui_beta] {kind}: env model ishlatiladi -> {p}")
            return str(p)

    local = pick_local_model(model_dir, exts)
    if local:
        print(f"[ui_beta] {kind}: local model topildi -> {local}")
        return str(local)

    host = pick_host_model(kind)
    if host:
        link_name = f"autolink_{host.name}"
        link_path = model_dir / link_name
        link = ensure_symlink(host, link_path)
        print(f"[ui_beta] {kind}: host model autolink -> {link} -> {host}")
        return str(link)

    print(f"[ui_beta] {kind}: model topilmadi")
    return ""


def has_kb_sources(root: Path) -> bool:
    if not root.exists():
        return False
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in KB_SOURCE_EXTS:
            return True
    return False


def get_kb_sources() -> list[Path]:
    env_sources = os.environ.get("UI_BETA_KB_SOURCES", "").strip()
    if env_sources:
        items: list[Path] = []
        for raw in env_sources.split(os.pathsep):
            v = raw.strip()
            if not v:
                continue
            p = Path(v)
            if not p.is_absolute():
                p = (APP_ROOT / p).resolve()
            items.append(p)
        if items:
            return items

    # NOTE: Default to explicit KB folder only, to avoid indexing source code noise.
    return [KB_DATA_DIR]


def maybe_build_kb_once(env: dict[str, str]) -> None:
    if os.environ.get("UI_BETA_SKIP_KB_AUTOBUILD", "").strip() == "1":
        return
    kb_db = Path(env.get("UI_BETA_KB_DB", str(KB_DB)))
    if kb_db.exists():
        return
    sources = get_kb_sources()
    if not any(has_kb_sources(src) for src in sources):
        print("[ui_beta] kb: source topilmadi, autobuild skip")
        return
    kb_db.parent.mkdir(parents=True, exist_ok=True)
    print("[ui_beta] kb: first-time build boshlandi...")
    cmd = [
        "python3",
        "/app/kb_manager.py",
        "build",
        "--db",
        str(kb_db),
        "--max-bytes",
        env.get("UI_BETA_KB_MAX_BYTES", str(5 * 1024 * 1024 * 1024)),
    ]
    for src in sources:
        cmd.extend(["--source", str(src)])
    code = subprocess.call(cmd, env=env)
    if code != 0:
        print(f"[ui_beta] kb: autbuild xato kod={code}")
    else:
        print("[ui_beta] kb: autbuild tayyor")


def pick_writable_kb_db() -> Path:
    preferred = KB_DB
    try:
        preferred.parent.mkdir(parents=True, exist_ok=True)
        test_file = preferred.parent / ".write_test"
        test_file.write_text("ok", encoding="utf-8")
        test_file.unlink(missing_ok=True)
        return preferred
    except Exception:
        pass
    fallback = APP_ROOT / "outputs" / "kb.sqlite"
    fallback.parent.mkdir(parents=True, exist_ok=True)
    return fallback


def main() -> int:
    llm = resolve_model("llm", "WEBAPP_LLM_MODEL", LLM_DIR, LLM_EXTS)
    img = resolve_model("image", "WEBAPP_IMAGE_MODEL", IMAGE_DIR, IMAGE_EXTS)

    env = os.environ.copy()
    env["WEBAPP_LLM_MODEL"] = llm
    env["WEBAPP_IMAGE_MODEL"] = img
    env.setdefault("UI_BETA_KB_DB", str(pick_writable_kb_db()))
    env.setdefault("UI_BETA_KB_MAX_BYTES", str(5 * 1024 * 1024 * 1024))

    maybe_build_kb_once(env)

    cmd = ["python3", "/app/site_server.py", *sys.argv[1:]]
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
