#!/usr/bin/env python3
"""
Local "personal model" runner built on top of:
- llama.cpp (text)
- stable-diffusion.cpp (image)

No external API calls are made by this script.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parent
LLAMA_ROOT = ROOT / "llama.cpp"
SD_ROOT = ROOT / "stable-diffusion.cpp"
DEFAULT_CONFIG_PATH = ROOT / "my_model_config.json"
BLOCKED_EXTERNAL_LLM_FLAGS = {
    "-hf",
    "-hfr",
    "--hf-repo",
    "-hfd",
    "-hfrd",
    "--hf-repo-draft",
    "-hff",
    "--hf-file",
    "-hfv",
    "-hfrv",
    "--hf-repo-v",
    "-hffv",
    "--hf-file-v",
    "-mu",
    "--model-url",
    "-dr",
    "--docker-repo",
}
LLM_MODEL_EXTENSIONS = {".gguf"}
IMAGE_MODEL_EXTENSIONS = {".safetensors", ".gguf", ".ckpt", ".pth"}
MODEL_IGNORE_SUBSTRINGS = ("ggml-vocab", "tokenizer", "mmproj")


def _is_executable(path: Path) -> bool:
    return path.exists() and os.access(path, os.X_OK)


def _first_existing(paths: Iterable[Path]) -> Path | None:
    for p in paths:
        if _is_executable(p):
            return p
    return None


def _shell_quote(parts: list[str]) -> str:
    try:
        import shlex

        return " ".join(shlex.quote(p) for p in parts)
    except Exception:
        return " ".join(parts)


@dataclass
class AppConfig:
    llama_cli: str | None = None
    sd_cli: str | None = None
    llm_model: str | None = None
    image_model: str | None = None
    llm_system_prompt: str | None = None
    llm_extra_args: list[str] = field(default_factory=list)
    image_extra_args: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "AppConfig":
        if not path.exists():
            return cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(
                llama_cli=data.get("llama_cli"),
                sd_cli=data.get("sd_cli"),
                llm_model=data.get("llm_model"),
                image_model=data.get("image_model"),
                llm_system_prompt=data.get("llm_system_prompt"),
                llm_extra_args=list(data.get("llm_extra_args", [])),
                image_extra_args=list(data.get("image_extra_args", [])),
            )
        except Exception as exc:
            print(f"[xato] Config o'qib bo'lmadi: {path} -> {exc}", file=sys.stderr)
            return cls()

    def save_template(self, path: Path) -> None:
        payload = {
            "llama_cli": str(_auto_detect_llama_cli() or ""),
            "sd_cli": str(_auto_detect_sd_cli() or ""),
            "llm_model": "",
            "image_model": "",
            "llm_system_prompt": (
                "Siz professional yordamchisiz. Har doim adabiy o'zbek tilida javob bering, "
                "sheva ishlatmang. Javoblar aniq, tartibli va foydali bo'lsin."
            ),
            "llm_extra_args": [],
            "image_extra_args": [],
        }
        path.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")


def _auto_detect_llama_cli() -> Path | None:
    candidates = [
        LLAMA_ROOT / "build" / "bin" / "llama-cli",
        LLAMA_ROOT / "bin" / "llama-cli",
        LLAMA_ROOT / "llama-cli",
    ]
    return _first_existing(candidates)


def _auto_detect_sd_cli() -> Path | None:
    candidates = [
        SD_ROOT / "build" / "bin" / "sd-cli",
        SD_ROOT / "bin" / "sd-cli",
    ]
    return _first_existing(candidates)


def _resolve_tool(path_value: str | None, fallback: Path | None, name: str) -> Path:
    if path_value:
        p = Path(path_value).expanduser()
        if not p.is_absolute():
            p = ROOT / p
        p = p.resolve()
        if _is_executable(p):
            return p
        raise SystemExit(f"[xato] {name} topilmadi yoki executable emas: {p}")
    if fallback:
        return fallback
    raise SystemExit(
        f"[xato] {name} topilmadi.\n"
        f"- Build qiling yoki config faylda yo'l bering: {DEFAULT_CONFIG_PATH}"
    )


def _discover_candidate_models(kind: str, limit: int = 8) -> list[Path]:
    if kind == "llm":
        exts = LLM_MODEL_EXTENSIONS
        roots = [ROOT / "models" / "llm", ROOT / "models"]
    else:
        exts = IMAGE_MODEL_EXTENSIONS
        roots = [ROOT / "models" / "image", ROOT / "models"]

    found: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix.lower() not in exts:
                continue
            lower = p.name.lower()
            if any(token in lower for token in MODEL_IGNORE_SUBSTRINGS):
                continue
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            found.append(rp)

    found.sort(key=lambda p: str(p))
    return found[:limit]


def _format_candidates_for_error(candidates: list[Path]) -> str:
    if not candidates:
        return "hech narsa topilmadi"
    items = []
    for p in candidates:
        try:
            items.append(str(p.relative_to(ROOT)))
        except ValueError:
            items.append(str(p))
    return ", ".join(items)


def _resolve_model(path_value: str | None, env_name: str, label: str, kind: str) -> Path:
    raw = path_value or os.environ.get(env_name)
    if not raw:
        candidates = _discover_candidate_models(kind)
        raise SystemExit(
            f"[xato] {label} berilmagan.\n"
            f"- argument bilan bering yoki env o'rnating: {env_name}\n"
            f"- Lokal topilgan model nomzodlar: {_format_candidates_for_error(candidates)}"
        )
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = ROOT / p
    p = p.resolve()
    if not p.exists():
        candidates = _discover_candidate_models(kind)
        placeholder_hint = ""
        is_placeholder = "your_model" in raw.lower()
        if is_placeholder and candidates:
            auto_model = candidates[0]
            print(f"[info] {label}: placeholder aniqlandi, avtomatik model tanlandi -> {auto_model}")
            return auto_model
        if is_placeholder:
            placeholder_hint = (
                "\n- Sizda hali test placeholder turibdi: "
                "your_model... ni o'zingizning real model faylingizga almashtiring."
            )
        raise SystemExit(
            f"[xato] {label} fayli topilmadi: {p}{placeholder_hint}\n"
            f"- Lokal topilgan model nomzodlar: {_format_candidates_for_error(candidates)}"
        )
    return p


def _run_cmd(cmd: list[str], cwd: Path | None = None, stream: bool = True) -> int:
    print(f"[run] {_shell_quote(cmd)}")
    env = os.environ.copy()
    env.setdefault("LLAMA_OFFLINE", "1")
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    if stream:
        proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=False, env=env)
        return proc.returncode
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    if proc.stdout:
        print(proc.stdout)
    return proc.returncode


def _require_cmake() -> None:
    if shutil.which("cmake") is None:
        raise SystemExit("[xato] cmake topilmadi. Iltimos cmake o'rnating.")


def cmd_init_config(args: argparse.Namespace) -> int:
    path = Path(args.path).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    if path.exists() and not args.force:
        print(f"[xato] Config allaqachon mavjud: {path}\n--force bilan qayta yozing.")
        return 2
    AppConfig().save_template(path)
    print(f"[ok] Config template yaratildi: {path}")
    return 0


def _build_one(project_root: Path, build_dir: Path, jobs: int, release: bool = True) -> int:
    build_type = "Release" if release else "Debug"
    code = _run_cmd(
        ["cmake", "-S", str(project_root), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=" + build_type],
        cwd=ROOT,
    )
    if code != 0:
        return code
    return _run_cmd(["cmake", "--build", str(build_dir), "-j", str(jobs)], cwd=ROOT)


def cmd_build(args: argparse.Namespace) -> int:
    _require_cmake()
    jobs = args.jobs or max(1, (os.cpu_count() or 1))
    targets = {"llama", "sd"} if args.target == "all" else {args.target}
    if "llama" in targets:
        print("[info] llama.cpp build...")
        code = _build_one(LLAMA_ROOT, LLAMA_ROOT / "build", jobs, release=not args.debug)
        if code != 0:
            return code
    if "sd" in targets:
        print("[info] stable-diffusion.cpp build...")
        code = _build_one(SD_ROOT, SD_ROOT / "build", jobs, release=not args.debug)
        if code != 0:
            return code
    print("[ok] Build tugadi.")
    return 0


def cmd_doctor(args: argparse.Namespace, cfg: AppConfig) -> int:
    llama_cli = _auto_detect_llama_cli()
    sd_cli = _auto_detect_sd_cli()
    print(f"root: {ROOT}")
    print(f"llama.cpp: {'OK' if LLAMA_ROOT.exists() else 'MISSING'} -> {LLAMA_ROOT}")
    print(f"stable-diffusion.cpp: {'OK' if SD_ROOT.exists() else 'MISSING'} -> {SD_ROOT}")
    print(f"llama-cli auto: {llama_cli or 'NOT FOUND'}")
    print(f"sd-cli auto: {sd_cli or 'NOT FOUND'}")
    if cfg.llama_cli:
        print(f"llama-cli config: {cfg.llama_cli}")
    if cfg.sd_cli:
        print(f"sd-cli config: {cfg.sd_cli}")
    llm_candidates = _discover_candidate_models("llm")
    image_candidates = _discover_candidate_models("image")
    print(f"llm model candidates: {_format_candidates_for_error(llm_candidates)}")
    print(f"image model candidates: {_format_candidates_for_error(image_candidates)}")
    print("external model download: BLOCKED (hard rule)")
    return 0


def _find_blocked_external_flag(cmd: list[str]) -> str | None:
    for token in cmd:
        for blocked in BLOCKED_EXTERNAL_LLM_FLAGS:
            if token == blocked or token.startswith(blocked + "="):
                return blocked
    return None


def _collect_llama_cmd(args: argparse.Namespace, cfg: AppConfig) -> list[str]:
    safety_scan_tokens = []
    safety_scan_tokens.extend(cfg.llm_extra_args)
    if args.raw_llama_arg:
        safety_scan_tokens.extend(args.raw_llama_arg)
    blocked = _find_blocked_external_flag(safety_scan_tokens)
    if blocked:
        raise SystemExit(
            f"[xato] tashqi model yuklash flag'i taqiqlangan: {blocked}\n"
            f"Faqat lokal model fayllaridan foydalaning (--model <local_path>)."
        )

    llama_cli = _resolve_tool(cfg.llama_cli, _auto_detect_llama_cli(), "llama-cli")
    model = _resolve_model(args.model or cfg.llm_model, "MY_LLM_MODEL", "LLM model", "llm")

    prompt = args.prompt
    if not prompt:
        raise SystemExit("[xato] chat uchun --prompt kerak.")

    cmd = [
        str(llama_cli),
        "--simple-io",
        "--single-turn",
        "--no-display-prompt",
        "--model",
        str(model),
        "--prompt",
        prompt,
    ]

    system_prompt = args.system or cfg.llm_system_prompt
    if system_prompt:
        cmd.extend(["--system-prompt", system_prompt])

    if args.n_predict is not None:
        cmd.extend(["--n-predict", str(args.n_predict)])
    if args.temp is not None:
        cmd.extend(["--temp", str(args.temp)])
    if args.ctx_size is not None:
        cmd.extend(["--ctx-size", str(args.ctx_size)])
    if args.threads is not None:
        cmd.extend(["--threads", str(args.threads)])

    cmd.extend(cfg.llm_extra_args)
    if args.raw_llama_arg:
        cmd.extend(args.raw_llama_arg)
    blocked = _find_blocked_external_flag(cmd)
    if blocked:
        raise SystemExit(
            f"[xato] tashqi model yuklash flag'i taqiqlangan: {blocked}\n"
            f"Faqat lokal model fayllaridan foydalaning (--model <local_path>)."
        )
    return cmd


def cmd_chat(args: argparse.Namespace, cfg: AppConfig) -> int:
    cmd = _collect_llama_cmd(args, cfg)
    return _run_cmd(cmd, cwd=ROOT, stream=True)


def _default_output_path() -> Path:
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return out_dir / f"img_{stamp}.png"


def _collect_sd_cmd(args: argparse.Namespace, cfg: AppConfig) -> tuple[list[str], Path]:
    sd_cli = _resolve_tool(cfg.sd_cli, _auto_detect_sd_cli(), "sd-cli")
    model = _resolve_model(args.model or cfg.image_model, "MY_IMAGE_MODEL", "Image model", "image")
    prompt = args.prompt
    if not prompt:
        raise SystemExit("[xato] image uchun --prompt kerak.")

    output = Path(args.output).expanduser() if args.output else _default_output_path()
    if not output.is_absolute():
        output = ROOT / output
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(sd_cli),
        "--model",
        str(model),
        "--prompt",
        prompt,
        "--output",
        str(output),
    ]

    if args.negative_prompt:
        cmd.extend(["--negative-prompt", args.negative_prompt])
    if args.width is not None:
        cmd.extend(["--width", str(args.width)])
    if args.height is not None:
        cmd.extend(["--height", str(args.height)])
    if args.steps is not None:
        cmd.extend(["--steps", str(args.steps)])
    if args.cfg_scale is not None:
        cmd.extend(["--cfg-scale", str(args.cfg_scale)])
    if args.seed is not None:
        cmd.extend(["--seed", str(args.seed)])
    if args.threads is not None:
        cmd.extend(["--threads", str(args.threads)])

    cmd.extend(cfg.image_extra_args)
    if args.raw_sd_arg:
        cmd.extend(args.raw_sd_arg)
    return cmd, output


def cmd_image(args: argparse.Namespace, cfg: AppConfig) -> int:
    cmd, output = _collect_sd_cmd(args, cfg)
    code = _run_cmd(cmd, cwd=ROOT, stream=True)
    if code == 0:
        print(f"[ok] image tayyor: {output}")
    return code


def cmd_studio(args: argparse.Namespace, cfg: AppConfig) -> int:
    print("Mening lokal modelim ishga tushdi.")
    print("Komandalar:")
    print("  /img <prompt>    - rasm yaratish")
    print("  /help            - yordam")
    print("  /exit            - chiqish")
    print("")

    while True:
        try:
            line = input("siz> ").strip()
        except EOFError:
            print("")
            return 0
        except KeyboardInterrupt:
            print("")
            return 0

        if not line:
            continue
        if line in {"/exit", "exit", "quit", "/q"}:
            return 0
        if line in {"/help", "help"}:
            print("Oddiy matn kiritsangiz chat bo'ladi.")
            print("/img <prompt> kiritsangiz rasm yaratiladi.")
            continue
        if line.startswith("/img "):
            prompt = line[5:].strip()
            if not prompt:
                print("[xato] /img dan keyin prompt yozing.")
                continue
            image_args = argparse.Namespace(
                model=args.image_model,
                prompt=prompt,
                output=None,
                negative_prompt=args.negative_prompt,
                width=args.width,
                height=args.height,
                steps=args.steps,
                cfg_scale=args.cfg_scale,
                seed=args.seed,
                threads=args.threads,
                raw_sd_arg=args.raw_sd_arg,
            )
            try:
                code = cmd_image(image_args, cfg)
            except SystemExit as exc:
                print(exc)
                code = 1
            if code != 0:
                print(f"[xato] image command xato bilan tugadi: {code}")
            continue

        chat_args = argparse.Namespace(
            model=args.llm_model,
            prompt=line,
            system=args.system,
            n_predict=args.n_predict,
            temp=args.temp,
            ctx_size=args.ctx_size,
            threads=args.threads,
            raw_llama_arg=args.raw_llama_arg,
        )
        try:
            code = cmd_chat(chat_args, cfg)
        except SystemExit as exc:
            print(exc)
            code = 1
        if code != 0:
            print(f"[xato] chat command xato bilan tugadi: {code}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mening_modelim.py",
        description="Lokal personal AI runner (llama.cpp + stable-diffusion.cpp).",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help=f"config json yo'li (default: {DEFAULT_CONFIG_PATH.name})",
    )

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-config", help="config template yaratish")
    p_init.add_argument("--path", default=str(DEFAULT_CONFIG_PATH))
    p_init.add_argument("--force", action="store_true")

    p_doctor = sub.add_parser("doctor", help="yo'llar va binarlarni tekshirish")

    p_build = sub.add_parser("build", help="llama.cpp va/or stable-diffusion.cpp build")
    p_build.add_argument("--target", choices=["all", "llama", "sd"], default="all")
    p_build.add_argument("-j", "--jobs", type=int, default=None)
    p_build.add_argument("--debug", action="store_true")

    p_chat = sub.add_parser("chat", help="matn chat")
    p_chat.add_argument("--model", help="llm model fayli (.gguf)")
    p_chat.add_argument("--prompt", required=True, help="foydalanuvchi prompt")
    p_chat.add_argument("--system", help="system prompt")
    p_chat.add_argument("--n-predict", type=int, default=256)
    p_chat.add_argument("--temp", type=float, default=None)
    p_chat.add_argument("--ctx-size", type=int, default=None)
    p_chat.add_argument("--threads", type=int, default=None)
    p_chat.add_argument("--raw-llama-arg", action="append", default=[], help="llama-cli ga qo'shimcha argument")

    p_image = sub.add_parser("image", help="rasm yaratish")
    p_image.add_argument("--model", help="image model fayli (.safetensors/.gguf)")
    p_image.add_argument("--prompt", required=True, help="rasm prompti")
    p_image.add_argument("--output", help="output png yo'li")
    p_image.add_argument("--negative-prompt", default=None)
    p_image.add_argument("--width", type=int, default=768)
    p_image.add_argument("--height", type=int, default=768)
    p_image.add_argument("--steps", type=int, default=20)
    p_image.add_argument("--cfg-scale", type=float, default=7.0)
    p_image.add_argument("--seed", type=int, default=-1)
    p_image.add_argument("--threads", type=int, default=None)
    p_image.add_argument("--raw-sd-arg", action="append", default=[], help="sd-cli ga qo'shimcha argument")

    p_studio = sub.add_parser("studio", help="interaktiv chat + /img")
    p_studio.add_argument("--llm-model", help="llm model fayli (.gguf)")
    p_studio.add_argument("--image-model", help="image model fayli")
    p_studio.add_argument("--system", help="system prompt")
    p_studio.add_argument("--n-predict", type=int, default=256)
    p_studio.add_argument("--temp", type=float, default=None)
    p_studio.add_argument("--ctx-size", type=int, default=None)
    p_studio.add_argument("--threads", type=int, default=None)
    p_studio.add_argument("--width", type=int, default=768)
    p_studio.add_argument("--height", type=int, default=768)
    p_studio.add_argument("--steps", type=int, default=20)
    p_studio.add_argument("--cfg-scale", type=float, default=7.0)
    p_studio.add_argument("--seed", type=int, default=-1)
    p_studio.add_argument("--negative-prompt", default=None)
    p_studio.add_argument("--raw-llama-arg", action="append", default=[], help="llama-cli ga qo'shimcha argument")
    p_studio.add_argument("--raw-sd-arg", action="append", default=[], help="sd-cli ga qo'shimcha argument")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    cfg_path = Path(args.config).expanduser()
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg = AppConfig.load(cfg_path)

    if args.cmd == "init-config":
        return cmd_init_config(args)
    if args.cmd == "doctor":
        return cmd_doctor(args, cfg)
    if args.cmd == "build":
        return cmd_build(args)
    if args.cmd == "chat":
        return cmd_chat(args, cfg)
    if args.cmd == "image":
        return cmd_image(args, cfg)
    if args.cmd == "studio":
        return cmd_studio(args, cfg)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
