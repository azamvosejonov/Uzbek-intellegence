#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path


USER_AGENT = "ui_beta_kb_ingest/1.0 (+local)"
TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".rst",
    ".json",
    ".yaml",
    ".yml",
    ".xml",
    ".csv",
    ".tsv",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
    ".java",
    ".go",
    ".rs",
    ".sh",
    ".toml",
}
SKIP_PATH_PARTS = {
    "/.git/",
    "/node_modules/",
    "/dist/",
    "/build/",
    "/target/",
    "/vendor/",
}


def http_get(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "*/*",
            "Accept-Language": "en-US,en;q=0.8,uz;q=0.6",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return res.read()


def sanitize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def html_to_text(raw_html: str) -> str:
    x = re.sub(r"(?is)<script.*?>.*?</script>", " ", raw_html)
    x = re.sub(r"(?is)<style.*?>.*?</style>", " ", x)
    x = re.sub(r"(?is)<[^>]+>", " ", x)
    x = html.unescape(x)
    return sanitize_text(x)


class CorpusWriter:
    def __init__(self, out_dir: Path, target_bytes: int) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.target_bytes = max(1, int(target_bytes))
        self.current_bytes = self._scan_existing_bytes()
        self.files_written = 0

    def _scan_existing_bytes(self) -> int:
        total = 0
        for p in self.out_dir.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    @property
    def remaining(self) -> int:
        return max(0, self.target_bytes - self.current_bytes)

    @property
    def done(self) -> bool:
        return self.remaining <= 0

    def write(self, source_id: str, text: str, meta: dict | None = None) -> bool:
        if self.done:
            return False
        clean = sanitize_text(text)
        if len(clean) < 60:
            return False
        payload = clean
        if meta:
            payload = (
                "META:\n"
                + json.dumps(meta, ensure_ascii=True, indent=2)
                + "\n\nCONTENT:\n"
                + payload
            )
        data = payload.encode("utf-8", errors="ignore")
        if not data:
            return False
        if len(data) > self.remaining:
            data = data[: self.remaining]
        safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", source_id)[:110]
        stamp = int(time.time() * 1000)
        path = self.out_dir / f"{stamp}_{self.files_written:06d}_{safe}.txt"
        path.write_bytes(data)
        self.files_written += 1
        self.current_bytes += len(data)
        return True


def ingest_wikipedia(
    writer: CorpusWriter,
    queries: list[str],
    langs: list[str],
    pages_per_query: int,
    deadline: float,
) -> int:
    saved = 0
    for lang in langs:
        for query in queries:
            if time.time() >= deadline or writer.done:
                return saved
            limit = max(1, min(50, pages_per_query))
            search_url = (
                f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search"
                f"&utf8=1&format=json&srlimit={limit}&srsearch={urllib.parse.quote(query)}"
            )
            try:
                raw = http_get(search_url)
                data = json.loads(raw.decode("utf-8", errors="ignore"))
            except Exception:
                continue
            for hit in data.get("query", {}).get("search", []):
                if time.time() >= deadline or writer.done:
                    return saved
                title = str(hit.get("title", "")).strip()
                if not title:
                    continue
                t = urllib.parse.quote(title)
                page_url = (
                    f"https://{lang}.wikipedia.org/w/api.php?action=query&prop=extracts"
                    f"&explaintext=1&format=json&redirects=1&titles={t}"
                )
                try:
                    p_raw = http_get(page_url)
                    p_data = json.loads(p_raw.decode("utf-8", errors="ignore"))
                    pages = p_data.get("query", {}).get("pages", {})
                    text = ""
                    for page in pages.values():
                        text = str(page.get("extract", "")).strip()
                        if text:
                            break
                    if not text:
                        continue
                    if writer.write(
                        f"wikipedia_{lang}_{title}",
                        text,
                        meta={
                            "source": "wikipedia",
                            "lang": lang,
                            "title": title,
                            "query": query,
                            "url": f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                        },
                    ):
                        saved += 1
                except Exception:
                    continue
    return saved


def ingest_reddit(writer: CorpusWriter, subreddits: list[str], posts_per_sub: int, deadline: float) -> int:
    saved = 0
    for sub in subreddits:
        if time.time() >= deadline or writer.done:
            return saved
        per_call = min(100, max(10, posts_per_sub))
        after = None
        fetched = 0
        while fetched < posts_per_sub and time.time() < deadline and not writer.done:
            url = f"https://www.reddit.com/r/{sub}/hot.json?raw_json=1&limit={per_call}"
            if after:
                url += f"&after={urllib.parse.quote(after)}"
            try:
                raw = http_get(url)
                data = json.loads(raw.decode("utf-8", errors="ignore"))
            except Exception:
                break
            children = data.get("data", {}).get("children", [])
            if not children:
                break
            for item in children:
                post = item.get("data", {})
                title = str(post.get("title", "")).strip()
                body = str(post.get("selftext", "")).strip()
                if not title and not body:
                    continue
                text = f"Title: {title}\n\nBody:\n{body}".strip()
                if writer.write(
                    f"reddit_{sub}_{post.get('id', 'post')}",
                    text,
                    meta={
                        "source": "reddit",
                        "subreddit": sub,
                        "score": int(post.get("score", 0) or 0),
                        "permalink": "https://www.reddit.com" + str(post.get("permalink", "")),
                        "url": str(post.get("url", "")),
                    },
                ):
                    saved += 1
                fetched += 1
                if fetched >= posts_per_sub or time.time() >= deadline or writer.done:
                    break
            after = data.get("data", {}).get("after")
            if not after:
                break
    return saved


def ingest_github_repos(
    writer: CorpusWriter,
    repos: list[str],
    max_files_per_repo: int,
    max_file_bytes: int,
    deadline: float,
) -> int:
    saved = 0
    for repo in repos:
        if time.time() >= deadline or writer.done:
            return saved
        repo = repo.strip().strip("/")
        if "/" not in repo:
            continue
        try:
            meta_raw = http_get(f"https://api.github.com/repos/{repo}")
            meta = json.loads(meta_raw.decode("utf-8", errors="ignore"))
            branch = str(meta.get("default_branch", "main") or "main")
            tree_raw = http_get(f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1")
            tree_data = json.loads(tree_raw.decode("utf-8", errors="ignore"))
        except Exception:
            continue

        count = 0
        for node in tree_data.get("tree", []):
            if time.time() >= deadline or writer.done:
                return saved
            if count >= max_files_per_repo:
                break
            if node.get("type") != "blob":
                continue
            path = "/" + str(node.get("path", ""))
            lp = path.lower()
            if any(part in lp for part in SKIP_PATH_PARTS):
                continue
            suffix = Path(lp).suffix
            if suffix and suffix not in TEXT_EXTENSIONS:
                continue
            size = int(node.get("size", 0) or 0)
            if size <= 0 or size > max_file_bytes:
                continue
            raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}{path}"
            try:
                raw = http_get(raw_url)
            except urllib.error.HTTPError:
                continue
            except Exception:
                continue
            text = raw.decode("utf-8", errors="ignore")
            if not text.strip():
                continue
            if writer.write(
                f"github_{repo.replace('/', '_')}_{Path(path).name}",
                text,
                meta={
                    "source": "github",
                    "repo": repo,
                    "branch": branch,
                    "path": path,
                    "raw_url": raw_url,
                },
            ):
                saved += 1
            count += 1
    return saved


def ingest_youtube_channels(writer: CorpusWriter, channel_ids: list[str], items_per_channel: int, deadline: float) -> int:
    saved = 0
    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "media": "http://search.yahoo.com/mrss/",
        "yt": "http://www.youtube.com/xml/schemas/2015",
    }
    for channel_id in channel_ids:
        if time.time() >= deadline or writer.done:
            return saved
        url = f"https://www.youtube.com/feeds/videos.xml?channel_id={urllib.parse.quote(channel_id)}"
        try:
            raw = http_get(url)
            root = ET.fromstring(raw.decode("utf-8", errors="ignore"))
        except Exception:
            continue
        entries = root.findall("atom:entry", ns)[: max(1, items_per_channel)]
        for entry in entries:
            if time.time() >= deadline or writer.done:
                return saved
            title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
            video_id = (entry.findtext("yt:videoId", default="", namespaces=ns) or "").strip()
            published = (entry.findtext("atom:published", default="", namespaces=ns) or "").strip()
            description = ""
            media_group = entry.find("media:group", ns)
            if media_group is not None:
                desc = media_group.find("media:description", ns)
                if desc is not None and desc.text:
                    description = desc.text.strip()
            text = f"Title: {title}\nPublished: {published}\n\nDescription:\n{description}".strip()
            if not text:
                continue
            if writer.write(
                f"youtube_{channel_id}_{video_id or 'video'}",
                text,
                meta={
                    "source": "youtube",
                    "channel_id": channel_id,
                    "video_id": video_id,
                    "url": f"https://www.youtube.com/watch?v={video_id}" if video_id else "",
                },
            ):
                saved += 1
    return saved


def ingest_urls(writer: CorpusWriter, urls: list[str], deadline: float) -> int:
    saved = 0
    for url in urls:
        if time.time() >= deadline or writer.done:
            return saved
        try:
            raw = http_get(url)
        except Exception:
            continue
        text = html_to_text(raw.decode("utf-8", errors="ignore"))
        if writer.write(f"url_{url}", text, meta={"source": "url", "url": url}):
            saved += 1
    return saved


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Online corpus ingester for ui_beta KB")
    p.add_argument("--out", default="kb_data/online", help="Output directory for fetched text files")
    p.add_argument("--target-bytes", type=int, default=5 * 1024 * 1024 * 1024)
    p.add_argument("--max-runtime-min", type=int, default=120)

    p.add_argument("--wiki-lang", action="append", default=["uz", "en"])
    p.add_argument("--wiki-query", action="append", default=[])
    p.add_argument("--wiki-pages-per-query", type=int, default=50)

    p.add_argument("--github-repo", action="append", default=[])
    p.add_argument("--github-max-files", type=int, default=1500)
    p.add_argument("--github-max-file-bytes", type=int, default=300_000)

    p.add_argument("--reddit", action="append", default=["programming", "MachineLearning", "technology"])
    p.add_argument("--reddit-posts-per-sub", type=int, default=400)

    p.add_argument("--youtube-channel", action="append", default=[])
    p.add_argument("--youtube-items", type=int, default=80)

    p.add_argument("--url", action="append", default=[])
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out).expanduser().resolve()
    writer = CorpusWriter(out_dir=out_dir, target_bytes=int(args.target_bytes))
    deadline = time.time() + max(1, int(args.max_runtime_min)) * 60

    wiki_queries = [q for q in args.wiki_query if q.strip()]
    if not wiki_queries:
        wiki_queries = [
            "sun'iy intellekt",
            "machine learning",
            "natural language processing",
            "computer vision",
            "software engineering",
            "history of technology",
        ]
    github_repos = [r.strip() for r in args.github_repo if r.strip()]
    if not github_repos:
        github_repos = [
            "ggml-org/llama.cpp",
            "ggml-org/whisper.cpp",
            "pytorch/pytorch",
            "tensorflow/tensorflow",
        ]

    summary = {
        "start_bytes": writer.current_bytes,
        "target_bytes": writer.target_bytes,
        "out_dir": str(out_dir),
        "saved": {},
    }

    summary["saved"]["wikipedia"] = ingest_wikipedia(
        writer=writer,
        queries=wiki_queries,
        langs=[l.strip() for l in args.wiki_lang if l.strip()],
        pages_per_query=int(args.wiki_pages_per_query),
        deadline=deadline,
    )
    if not writer.done and time.time() < deadline:
        summary["saved"]["github"] = ingest_github_repos(
            writer=writer,
            repos=github_repos,
            max_files_per_repo=int(args.github_max_files),
            max_file_bytes=int(args.github_max_file_bytes),
            deadline=deadline,
        )
    if not writer.done and time.time() < deadline:
        summary["saved"]["reddit"] = ingest_reddit(
            writer=writer,
            subreddits=[s.strip() for s in args.reddit if s.strip()],
            posts_per_sub=int(args.reddit_posts_per_sub),
            deadline=deadline,
        )
    if not writer.done and time.time() < deadline and args.youtube_channel:
        summary["saved"]["youtube"] = ingest_youtube_channels(
            writer=writer,
            channel_ids=[c.strip() for c in args.youtube_channel if c.strip()],
            items_per_channel=int(args.youtube_items),
            deadline=deadline,
        )
    if not writer.done and time.time() < deadline and args.url:
        summary["saved"]["url"] = ingest_urls(
            writer=writer,
            urls=[u.strip() for u in args.url if u.strip()],
            deadline=deadline,
        )

    summary["files_written"] = writer.files_written
    summary["end_bytes"] = writer.current_bytes
    summary["remaining_bytes"] = writer.remaining
    summary["done"] = writer.done
    print(json.dumps(summary, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
