#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path


LLM_EXTS = {".gguf"}
IMAGE_EXTS = {".safetensors", ".gguf", ".ckpt", ".pth"}
IGNORE_TOKENS = ("ggml-vocab", "tokenizer", "mmproj")


def _discover_models(project_root: Path, kind: str, limit: int = 30) -> list[dict]:
    # NOTE: We detect only local model files managed by this project.
    if kind == "llm":
        roots = [project_root / "models" / "llm", project_root / "models"]
        exts = LLM_EXTS
    else:
        roots = [project_root / "models" / "image", project_root / "models"]
        exts = IMAGE_EXTS

    found: list[dict] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in exts:
                continue
            if any(token in path.name.lower() for token in IGNORE_TOKENS):
                continue
            rp = path.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            found.append(
                {
                    "path": str(rp),
                    "suffix": path.suffix.lower(),
                    "size_bytes": rp.stat().st_size,
                }
            )
            if len(found) >= limit:
                return found
    return found


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _parse_train_defaults(script_path: Path) -> dict:
    # NOTE: Parses argparse defaults from train_sft.py for config visibility.
    if not script_path.exists():
        return {}
    try:
        tree = ast.parse(script_path.read_text(encoding="utf-8"))
    except Exception:
        return {}

    defaults = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr != "add_argument":
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        arg_name = node.args[0].value
        if not isinstance(arg_name, str) or not arg_name.startswith("--"):
            continue
        default_value = None
        has_default = False
        for kw in node.keywords:
            if kw.arg == "default":
                has_default = True
                try:
                    default_value = ast.literal_eval(kw.value)
                except Exception:
                    default_value = None
                break
        if has_default:
            defaults[arg_name.lstrip("-")] = default_value
    return defaults


def _docker_mem_limit(compose_path: Path) -> str | None:
    if not compose_path.exists():
        return None
    text = compose_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"^\s*mem_limit:\s*([^\n]+)\s*$", text, flags=re.MULTILINE)
    if not m:
        return None
    return m.group(1).strip().strip('"').strip("'")


def detect_architecture(project_root: Path) -> dict:
    # NOTE: This repository orchestrates inference engines and runtime wrappers.
    llama_root = project_root / "llama.cpp"
    sd_root = project_root / "stable-diffusion.cpp"
    config = _read_json(project_root / "my_model_config.json")
    llm_models = _discover_models(project_root, "llm")
    image_models = _discover_models(project_root, "image")
    return {
        "runtime_type": "inference_orchestration",
        "inference_engine": {
            "llama_cpp_present": llama_root.exists(),
            "stable_diffusion_cpp_present": sd_root.exists(),
            "runner_script": str(project_root / "mening_modelim.py"),
            "web_server_script": str(project_root / "site_server.py"),
        },
        "model_architecture": {
            "description": (
                "Model qatlamlari/parametrlari repository ichida yozilmagan; "
                "ular tashqi model weight fayllarida (.gguf/.safetensors) saqlanadi."
            ),
            "llm_models_found": llm_models,
            "image_models_found": image_models,
            "llm_model_count": len(llm_models),
            "image_model_count": len(image_models),
        },
        "current_runtime_config": {
            "llm_model": config.get("llm_model", ""),
            "image_model": config.get("image_model", ""),
            "llm_system_prompt": config.get("llm_system_prompt", ""),
            "llm_extra_args": config.get("llm_extra_args", []),
            "image_extra_args": config.get("image_extra_args", []),
            "docker_mem_limit": _docker_mem_limit(project_root / "docker-compose.yml"),
        },
    }


def detect_training_assets(project_root: Path) -> dict:
    # NOTE: We scan for explicit training/checkpoint artifacts in the local workspace.
    checkpoints = []
    for pattern in ("**/checkpoint-*", "**/*.ckpt", "**/*.safetensors", "**/*.pt", "**/*.bin"):
        for p in project_root.glob(pattern):
            if p.is_file() or p.is_dir():
                checkpoints.append(str(p))
    train_defaults = _parse_train_defaults(project_root / "training" / "train_sft.py")
    return {
        "found_checkpoints": checkpoints[:1000],
        "count": len(checkpoints),
        "train_script_defaults": train_defaults,
        "dataset_builder_present": (project_root / "training" / "build_qa_dataset.py").exists(),
        "reset_script_present": (project_root / "training" / "reset_state.py").exists(),
    }


def detect_weak_points(project_root: Path) -> list[str]:
    weak = []
    # NOTE: No dedicated full training pipeline exists in root project by default.
    if not (project_root / "training" / "train_sft.py").exists():
        weak.append("Dedicated SFT training script missing (training/train_sft.py).")
    # NOTE: If no local LLM model file exists, answers rely on KB/internet fallback.
    models_llm = list((project_root / "models" / "llm").glob("*.gguf"))
    if not models_llm:
        weak.append("No local .gguf LLM model found in models/llm.")
    models_image = []
    image_dir = project_root / "models" / "image"
    if image_dir.exists():
        for ext in ("*.safetensors", "*.gguf", "*.ckpt", "*.pth"):
            models_image.extend(image_dir.glob(ext))
    if not models_image:
        weak.append("No local image generation model found in models/image.")
    # NOTE: Data quality depends on KB source selection.
    if not (project_root / "kb_data").exists():
        weak.append("kb_data source folder is missing.")
    if not (project_root / "training" / "out" / "train_qa.jsonl").exists():
        weak.append("Training dataset JSONL not built yet (training/out/train_qa.jsonl).")
    return weak


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze current local AI project state.")
    p.add_argument("--project-root", default=".")
    p.add_argument("--out", default="training/out/project_analysis.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.project_root).resolve()
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "project_root": str(root),
        "architecture": detect_architecture(root),
        "training_assets": detect_training_assets(root),
        "weak_points": detect_weak_points(root),
    }
    out.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
