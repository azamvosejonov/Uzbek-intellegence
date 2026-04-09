#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import json
import os
import re
import subprocess
from datetime import datetime
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from internet_fallback import internet_answer
from kb_engine import answer_from_kb, get_stats


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "webapp"
OUTPUTS_DIR = ROOT / "outputs"
CONFIG_PATH = ROOT / "my_model_config.json"
RUNNER_PATH = ROOT / "mening_modelim.py"
KB_DB_PATH = Path(os.environ.get("UI_BETA_KB_DB", str(ROOT / "kb" / "kb.sqlite")))
LLM_MODEL_EXTENSIONS = {".gguf"}
IMAGE_MODEL_EXTENSIONS = {".safetensors", ".gguf", ".ckpt", ".pth"}
MODEL_IGNORE_SUBSTRINGS = ("ggml-vocab", "tokenizer", "mmproj")
GREETING_WORDS = {"salom", "hello", "hi", "hey"}
GREETING_PHRASES = {"assalomu alaykum", "assalomu alaykum va rohmatulloh"}
THANKS_WORDS = {"rahmat", "thanks", "thank", "thx"}
BYE_WORDS = {"xayr", "hayr", "bye", "goodbye"}
CHECKIN_PHRASES = {
    "nima gaplar",
    "nima gap",
    "qalay",
    "qandaysiz",
    "qanday ketyapti",
    "qanday ketmoqda",
    "what's up",
}
IDENTITY_PHRASES = {
    "sen kimsan",
    "siz kimsiz",
    "who are you",
    "what are you",
}
CAPABILITY_PHRASES = {
    "nima qila olasan",
    "nimalarni qila olasan",
    "nima qila olasiz",
    "what can you do",
}
TRAINING_EXPLAINER_MARKERS = {
    "seni qanday o'qitishgan",
    "sizni qanday o'qitishgan",
    "qaysi manbalardan",
    "qayerdan o'rgangan",
    "how were you trained",
}
DEFAULT_FORMAL_SYSTEM_PROMPT = (
    "Siz professional yordamchisiz. Har doim adabiy o'zbek tilida javob bering, "
    "sheva yoki aralash uslubdan foydalanmang. Javoblar aniq, tartibli va mazmunli bo'lsin."
)
INTERNET_FALLBACK_ENABLED = os.environ.get("UI_BETA_ENABLE_INTERNET_FALLBACK", "1").strip() == "1"


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def clean_output(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if line.startswith("[run] "):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def run_runner_command(args: list[str], timeout_sec: int = 600) -> tuple[int, str]:
    cmd = ["python3", str(RUNNER_PATH)] + args
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
        timeout=timeout_sec,
    )
    return proc.returncode, clean_output(proc.stdout or "")


def output_file_to_url(path_str: str) -> str | None:
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    try:
        rel = path.relative_to(ROOT)
    except ValueError:
        return None
    return "/" + rel.as_posix()


def safe_output_path(path_part: str) -> Path | None:
    rel = path_part.lstrip("/")
    candidate = (ROOT / rel).resolve()
    try:
        candidate.relative_to(OUTPUTS_DIR.resolve())
    except ValueError:
        return None
    return candidate


def discover_candidate_models(kind: str, limit: int = 20) -> list[str]:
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
    return [str(p) for p in found[:limit]]


def normalize_model_value(value: str | None) -> str:
    raw = (value or "").strip()
    if "your_model" in raw.lower():
        return ""
    return raw


def maybe_smalltalk_reply(prompt: str) -> str | None:
    normalized = re.sub(r"\s+", " ", re.sub(r"[^0-9a-zA-Z' ]+", " ", prompt.lower())).strip()
    if not normalized:
        return None
    words = [w for w in normalized.split(" ") if w]
    if not words:
        return None

    if normalized in GREETING_PHRASES:
        return "Assalomu alaykum. Savolingizni yozing, men adabiy uslubda aniq javob beraman."
    if len(words) <= 3 and any(w in GREETING_WORDS for w in words):
        return "Assalomu alaykum. Savolingizni yozing, men sizga aniq va tartibli javob beraman."
    if normalized in CHECKIN_PHRASES:
        return (
            "Rahmat, hammasi joyida. Sizga kerak bo'lsa, texnik savol, kod yoki "
            "AI modeli bo'yicha aniq yordam beraman."
        )
    if len(words) <= 4 and any(w in THANKS_WORDS for w in words):
        return "Marhamat. Yana savolingiz bo'lsa, yozishingiz mumkin."
    if len(words) <= 4 and any(w in BYE_WORDS for w in words):
        return "Xayr. Zarur bo'lsa, yana murojaat qiling."
    return None


def maybe_identity_reply(prompt: str) -> str | None:
    normalized = re.sub(r"\s+", " ", re.sub(r"[^0-9a-zA-Z' ]+", " ", prompt.lower())).strip()
    if not normalized:
        return None
    if normalized in IDENTITY_PHRASES:
        return (
            "Men sizning lokal yordamchingizman. "
            "Javoblarni birinchi navbatda lokal bilimlar bazasi va sozlangan lokal modeldan tayyorlayman."
        )
    if normalized in CAPABILITY_PHRASES:
        return (
            "Men savollarga adabiy uslubda javob berish, lokal bilimlar bazasidan ma'lumot topish, "
            "hamda model ulangan bo'lsa generativ javob berishga yordam beraman."
        )
    return None


def maybe_training_explainer_reply(prompt: str) -> str | None:
    # NOTE: Handles common "how are you trained" intent without noisy retrieval.
    normalized = re.sub(r"\s+", " ", re.sub(r"[^0-9a-zA-Z' ]+", " ", prompt.lower())).strip()
    if not normalized:
        return None
    if not any(marker in normalized for marker in TRAINING_EXPLAINER_MARKERS):
        return None
    return (
        "Men to'g'ridan to'g'ri internetdan o'zim mustaqil o'qib bormayman. "
        "Sizning loyiha konfiguratsiyasiga qarab ishlayman:\n\n"
        "1. Asosiy javob manbasi: lokal LLM modeli (`models/llm` dagi `.gguf`).\n"
        "2. Model ulanmagan bo'lsa: lokal bilimlar bazasi (`kb/kb.sqlite`).\n"
        "3. Kerak bo'lsa: internet fallback orqali qidiruv natijalari.\n\n"
        "Agar siz modelni qayta o'qitmoqchi bo'lsangiz, `training/` papkadagi pipeline orqali "
        "dataset tayyorlab, fine-tuning qilishingiz mumkin."
    )


def kb_no_match_reply() -> str:
    return (
        "Savolingiz qabul qilindi, ammo joriy lokal bilimlar bazasida ushbu so'rov bo'yicha "
        "yetarli ishonchli ma'lumot topilmadi. "
        "Iltimos, savolni aniqroq kalit so'zlar bilan qayta yozing."
    )


def try_internet_reply(prompt: str) -> dict | None:
    if not INTERNET_FALLBACK_ENABLED:
        return None
    try:
        return internet_answer(prompt, limit=6)
    except Exception:
        return None


def should_prefer_internet(prompt: str) -> bool:
    normalized = prompt.lower()
    tech_markers = (
        "llama.cpp",
        "whisper.cpp",
        "openai",
        "gemini",
        "claude",
        "api",
        "sdk",
        "docker",
        "python",
        "github",
        "pytorch",
        "tensorflow",
        "vllm",
    )
    return any(marker in normalized for marker in tech_markers)


def create_mock_image(prompt: str, width: int = 1024, height: int = 768) -> tuple[str, str | None]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUTPUTS_DIR / f"mock_{stamp}.svg"
    safe_prompt = html.escape(prompt[:240])
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <defs>
    <linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#13283b"/>
      <stop offset="100%" stop-color="#2e1622"/>
    </linearGradient>
  </defs>
  <rect width="100%" height="100%" fill="url(#g)"/>
  <rect x="24" y="24" width="{max(10, width-48)}" height="{max(10, height-48)}" fill="none" stroke="#86d0ff" stroke-opacity="0.45"/>
  <text x="44" y="72" fill="#f5fbff" font-family="Arial, sans-serif" font-size="30">ui_beta fallback image</text>
  <text x="44" y="114" fill="#a8c0d1" font-family="Arial, sans-serif" font-size="18">Image model topilmadi, prompt saqlandi:</text>
  <foreignObject x="44" y="136" width="{max(20, width-88)}" height="{max(20, height-180)}">
    <div xmlns="http://www.w3.org/1999/xhtml" style="color:#ffffff;font-family:Arial,sans-serif;font-size:22px;line-height:1.3;word-wrap:break-word;">
      {safe_prompt}
    </div>
  </foreignObject>
</svg>
"""
    out.write_text(svg, encoding="utf-8")
    return str(out), output_file_to_url(str(out))


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {}

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        if path == "/api/info":
            return self.handle_info()

        if path.startswith("/outputs/"):
            return self.handle_output_file(path)

        return super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        if path == "/api/chat":
            return self.handle_chat()
        if path == "/api/image":
            return self.handle_image()

        self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")

    def handle_info(self) -> None:
        cfg = load_config()
        llm_model = normalize_model_value(os.environ.get("WEBAPP_LLM_MODEL") or cfg.get("llm_model"))
        image_model = normalize_model_value(os.environ.get("WEBAPP_IMAGE_MODEL") or cfg.get("image_model"))
        llm_candidates = discover_candidate_models("llm")
        image_candidates = discover_candidate_models("image")
        kb_stats = get_stats(KB_DB_PATH)

        def info_for(path_value: str | None) -> dict:
            if not path_value:
                return {"configured": False}
            p = Path(path_value).expanduser()
            if not p.is_absolute():
                p = (ROOT / p).resolve()
            return {
                "configured": True,
                "path": str(p),
                "exists": p.exists(),
            }

        payload = {
            "ok": True,
            "root": str(ROOT),
            "config_path": str(CONFIG_PATH),
            "runner_path": str(RUNNER_PATH),
            "llm_model": info_for(llm_model),
            "image_model": info_for(image_model),
            "llm_candidates": llm_candidates,
            "image_candidates": image_candidates,
            "kb": {
                "db_path": kb_stats.db_path,
                "chunks": kb_stats.chunks,
                "sources": kb_stats.sources,
                "total_chars": kb_stats.total_chars,
                "indexed_bytes": kb_stats.indexed_bytes,
            },
            "answer_source": (
                "1) LLM model bo'lsa javob modeldan olinadi. "
                "2) LLM model bo'lmasa lokal KB (indekslangan matn) dan javob olinadi."
            ),
            "image_source": (
                "Image model bo'lsa rasm modeldan olinadi; bo'lmasa fallback SVG yaratiladi."
            ),
            "source_rule": (
                "Ma'lumot faqat lokal model fayllardan olinadi. "
                "Tashqi model download flaglari runner ichida bloklangan."
            ),
            "internet_fallback": {
                "enabled": INTERNET_FALLBACK_ENABLED,
                "note": (
                    "KB mos javob bermasa, tizim internetdan qidiruv natijalarini ham qaytaradi."
                    if INTERNET_FALLBACK_ENABLED
                    else "Internet fallback o'chirilgan."
                ),
            },
        }
        self.send_json(200, payload)

    def handle_output_file(self, path: str) -> None:
        safe_path = safe_output_path(path)
        if safe_path is None:
            self.send_error(HTTPStatus.FORBIDDEN, "Path denied")
            return
        if not safe_path.exists():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return

        self.send_response(HTTPStatus.OK)
        if safe_path.suffix.lower() in {".png"}:
            self.send_header("Content-Type", "image/png")
        elif safe_path.suffix.lower() in {".jpg", ".jpeg"}:
            self.send_header("Content-Type", "image/jpeg")
        elif safe_path.suffix.lower() in {".webp"}:
            self.send_header("Content-Type", "image/webp")
        elif safe_path.suffix.lower() in {".svg"}:
            self.send_header("Content-Type", "image/svg+xml")
        else:
            self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(safe_path.stat().st_size))
        self.end_headers()
        with safe_path.open("rb") as f:
            self.wfile.write(f.read())

    def handle_chat(self) -> None:
        payload = self.read_json()
        prompt = str(payload.get("prompt", "")).strip()
        if not prompt:
            self.send_json(400, {"ok": False, "error": "prompt kerak"})
            return
        smalltalk = maybe_smalltalk_reply(prompt)
        if smalltalk:
            self.send_json(200, {"ok": True, "mode": "smalltalk", "reply": smalltalk, "sources": []})
            return
        explainer = maybe_training_explainer_reply(prompt)
        if explainer:
            self.send_json(200, {"ok": True, "mode": "training_info", "reply": explainer, "sources": []})
            return
        identity = maybe_identity_reply(prompt)
        if identity:
            self.send_json(200, {"ok": True, "mode": "assistant_info", "reply": identity, "sources": []})
            return

        cfg = load_config()
        model = normalize_model_value(str(payload.get("model", "")).strip())
        if not model:
            model = normalize_model_value(os.environ.get("WEBAPP_LLM_MODEL") or str(cfg.get("llm_model", "")).strip())
        llm_candidates = discover_candidate_models("llm")
        if not model and llm_candidates:
            model = llm_candidates[0]
        kb_answer = answer_from_kb(KB_DB_PATH, prompt, top_k=5)
        if not model:
            prefer_internet = should_prefer_internet(prompt)
            net_answer = try_internet_reply(prompt) if prefer_internet else None
            if net_answer:
                self.send_json(
                    200,
                    {
                        "ok": True,
                        "mode": "internet",
                        "reply": net_answer["text"],
                        "sources": net_answer["sources"],
                        "warning": "Lokal LLM modeli ulanmagan. Javob internet qidiruvi asosida tuzildi.",
                    },
                )
                return
            if kb_answer:
                self.send_json(
                    200,
                    {
                        "ok": True,
                        "mode": "kb",
                        "reply": kb_answer["text"],
                        "sources": kb_answer["sources"],
                    },
                )
                return
            net_answer = try_internet_reply(prompt) if not prefer_internet else None
            if net_answer:
                self.send_json(
                    200,
                    {
                        "ok": True,
                        "mode": "internet",
                        "reply": net_answer["text"],
                        "sources": net_answer["sources"],
                        "warning": "Lokal LLM modeli ulanmagan. Javob internet qidiruvi asosida tuzildi.",
                    },
                )
                return
            self.send_json(
                200,
                {
                    "ok": True,
                    "mode": "kb_no_match",
                    "reply": kb_no_match_reply(),
                    "sources": [],
                    "warning": (
                        "LLM modeli ulanmagan. To'liq generativ javoblar uchun "
                        "models/llm papkasiga .gguf model faylini joylashtiring."
                    ),
                },
            )
            return

        model_path = Path(model)
        if not model_path.is_absolute():
            model_path = (ROOT / model_path).resolve()
        if not model_path.exists():
            prefer_internet = should_prefer_internet(prompt)
            net_answer = try_internet_reply(prompt) if prefer_internet else None
            if net_answer:
                self.send_json(
                    200,
                    {
                        "ok": True,
                        "mode": "internet",
                        "reply": net_answer["text"],
                        "sources": net_answer["sources"],
                        "warning": f"LLM model topilmadi: {model_path}. Javob internet qidiruvi asosida tuzildi.",
                    },
                )
                return
            if kb_answer:
                self.send_json(
                    200,
                    {
                        "ok": True,
                        "mode": "kb",
                        "reply": kb_answer["text"],
                        "sources": kb_answer["sources"],
                        "warning": f"LLM topilmadi: {model_path}; KB fallback ishlatildi.",
                    },
                )
                return
            net_answer = try_internet_reply(prompt) if not prefer_internet else None
            if net_answer:
                self.send_json(
                    200,
                    {
                        "ok": True,
                        "mode": "internet",
                        "reply": net_answer["text"],
                        "sources": net_answer["sources"],
                        "warning": f"LLM model topilmadi: {model_path}. Javob internet qidiruvi asosida tuzildi.",
                    },
                )
                return
            self.send_json(
                200,
                {
                    "ok": True,
                    "mode": "kb_no_match",
                    "reply": kb_no_match_reply(),
                    "sources": [],
                    "warning": f"LLM model topilmadi: {model_path}",
                },
            )
            return

        model = str(model_path)
        args = ["chat", "--model", model, "--prompt", prompt]

        system = str(payload.get("system", "")).strip()
        if not system:
            system = str(cfg.get("llm_system_prompt", "")).strip()
        if not system:
            system = DEFAULT_FORMAL_SYSTEM_PROMPT
        args.extend(["--system", system])

        for key, flag in (
            ("n_predict", "--n-predict"),
            ("temp", "--temp"),
            ("ctx_size", "--ctx-size"),
            ("threads", "--threads"),
        ):
            value = payload.get(key, None)
            if value is not None and str(value) != "":
                args.extend([flag, str(value)])

        code, output = run_runner_command(args, timeout_sec=1800)
        if code != 0:
            if kb_answer:
                self.send_json(
                    200,
                    {
                        "ok": True,
                        "mode": "kb",
                        "reply": kb_answer["text"],
                        "sources": kb_answer["sources"],
                        "warning": "LLM ishlamadi, KB fallback ishlatildi.",
                    },
                )
                return
            net_answer = try_internet_reply(prompt)
            if net_answer:
                self.send_json(
                    200,
                    {
                        "ok": True,
                        "mode": "internet",
                        "reply": net_answer["text"],
                        "sources": net_answer["sources"],
                        "warning": "LLM ishlamadi. Javob internet qidiruvi asosida tuzildi.",
                    },
                )
                return
            self.send_json(500, {"ok": False, "code": code, "error": output})
            return

        self.send_json(200, {"ok": True, "mode": "llm", "reply": output})

    def handle_image(self) -> None:
        payload = self.read_json()
        prompt = str(payload.get("prompt", "")).strip()
        if not prompt:
            self.send_json(400, {"ok": False, "error": "prompt kerak"})
            return

        cfg = load_config()
        model = normalize_model_value(str(payload.get("model", "")).strip())
        if not model:
            model = normalize_model_value(os.environ.get("WEBAPP_IMAGE_MODEL") or str(cfg.get("image_model", "")).strip())
        image_candidates = discover_candidate_models("image")
        if not model and image_candidates:
            model = image_candidates[0]
        if not model:
            width = int(payload.get("width", 1024) or 1024)
            height = int(payload.get("height", 768) or 768)
            image_path, image_url = create_mock_image(prompt, width=width, height=height)
            self.send_json(
                200,
                {
                    "ok": True,
                    "mode": "mock_image",
                    "warning": "Image model topilmadi. Fallback SVG yaratildi.",
                    "image_path": image_path,
                    "image_url": image_url,
                    "candidates": image_candidates,
                },
            )
            return

        model_path = Path(model)
        if not model_path.is_absolute():
            model_path = (ROOT / model_path).resolve()
        if not model_path.exists():
            width = int(payload.get("width", 1024) or 1024)
            height = int(payload.get("height", 768) or 768)
            image_path, image_url = create_mock_image(prompt, width=width, height=height)
            self.send_json(
                200,
                {
                    "ok": True,
                    "mode": "mock_image",
                    "warning": f"Image model topilmadi: {model_path}. Fallback SVG yaratildi.",
                    "image_path": image_path,
                    "image_url": image_url,
                    "candidates": image_candidates,
                },
            )
            return

        model = str(model_path)
        args = ["image", "--model", model, "--prompt", prompt]

        output_path = str(payload.get("output", "")).strip()
        if output_path:
            args.extend(["--output", output_path])

        negative_prompt = str(payload.get("negative_prompt", "")).strip()
        if negative_prompt:
            args.extend(["--negative-prompt", negative_prompt])

        for key, flag in (
            ("width", "--width"),
            ("height", "--height"),
            ("steps", "--steps"),
            ("cfg_scale", "--cfg-scale"),
            ("seed", "--seed"),
            ("threads", "--threads"),
        ):
            value = payload.get(key, None)
            if value is not None and str(value) != "":
                args.extend([flag, str(value)])

        code, output = run_runner_command(args, timeout_sec=7200)
        if code != 0:
            width = int(payload.get("width", 1024) or 1024)
            height = int(payload.get("height", 768) or 768)
            image_path, image_url = create_mock_image(prompt, width=width, height=height)
            self.send_json(
                200,
                {
                    "ok": True,
                    "mode": "mock_image",
                    "warning": "Image model ishlamadi. Fallback SVG yaratildi.",
                    "error": output,
                    "image_path": image_path,
                    "image_url": image_url,
                },
            )
            return

        match = re.search(r"\[ok\]\s+image tayyor:\s+(.+)$", output, re.MULTILINE)
        image_path = match.group(1).strip() if match else None
        image_url = output_file_to_url(image_path) if image_path else None

        self.send_json(
            200,
            {
                "ok": True,
                "mode": "image_model",
                "log": output,
                "image_path": image_path,
                "image_url": image_url,
            },
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Local web UI server for mening_modelim")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    args = parser.parse_args()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    if not STATIC_DIR.exists():
        raise SystemExit(f"webapp papkasi topilmadi: {STATIC_DIR}")
    if not RUNNER_PATH.exists():
        raise SystemExit(f"runner topilmadi: {RUNNER_PATH}")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[ok] ui_beta Web UI: http://{args.host}:{args.port}")
    print("[info] Ma'lumot manbai: lokal model fayllar + lokal binarylar.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[info] Server to'xtatildi.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
