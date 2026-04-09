#!/usr/bin/env python3
from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET


UA = "ui_beta_internet_fallback/1.0"
QUERY_STOPWORDS = {
    "bu",
    "nima",
    "qanday",
    "qayerda",
    "nega",
    "uchun",
    "va",
    "ham",
    "the",
    "what",
    "why",
    "how",
    "is",
    "are",
    "an",
    "a",
    "of",
}
GITHUB_QUERY_STOPWORDS = {
    "nima",
    "qanday",
    "qayerda",
    "uchun",
    "nega",
    "haqida",
    "kerak",
    "bo",
    "boladi",
    "bo'ladi",
    "ishlatiladi",
}


def _http_get(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": UA,
            "Accept": "*/*",
            "Accept-Language": "uz,en;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return res.read()


def _clean_text(text: str, max_len: int = 420) -> str:
    value = html.unescape(text or "")
    value = re.sub(r"\s+", " ", value).strip()
    value = value.strip(" -,.")
    if len(value) > max_len:
        short = value[:max_len].rsplit(" ", 1)[0].strip()
        value = (short or value[:max_len]).rstrip(" -,.") + "..."
    return value


def _latin_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    latin = sum(1 for ch in letters if "a" <= ch.lower() <= "z")
    return latin / len(letters)


def _is_noise_token(token: str) -> bool:
    if len(token) >= 4 and len(set(token)) <= 2:
        return True
    return False


def _query_tokens(question: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9_'-]{2,}", question.lower())
    return [t for t in tokens if t not in QUERY_STOPWORDS and not _is_noise_token(t)]


def _is_noise_question(question: str) -> bool:
    raw_tokens = re.findall(r"[A-Za-z0-9_'-]{2,}", question.lower())
    if not raw_tokens:
        return True
    meaningful = _query_tokens(question)
    noise_count = sum(1 for t in raw_tokens if _is_noise_token(t))
    if len(meaningful) == 0:
        return True
    if len(meaningful) <= 1 and noise_count >= 2 and len(raw_tokens) >= 3:
        return True
    return False


def _expand_query(question: str) -> str:
    q = question.strip()
    lower = q.lower()
    if "open source" in lower and ("ai" in lower or "model" in lower):
        return q + " open source ai model llm"
    if "llama.cpp" in lower or ("llama" in lower and "cpp" in lower):
        return q + " llama.cpp github documentation"
    return q


def _overlap_score(text: str, tokens: list[str]) -> int:
    lower = text.lower()
    score = 0
    for token in tokens:
        if len(token) <= 3:
            pattern = rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])"
            if re.search(pattern, lower):
                score += 1
        elif token in lower:
            score += 1
    return score


def search_bing_rss(question: str, limit: int = 6) -> list[dict]:
    q = urllib.parse.quote_plus(_expand_query(question))
    url = f"https://www.bing.com/search?q={q}&format=rss&setlang=en-US&cc=US&mkt=en-US"
    raw = _http_get(url, timeout=20)
    root = ET.fromstring(raw)
    items = []
    for item in root.findall("./channel/item"):
        title = _clean_text(item.findtext("title", default=""))
        link = _clean_text(item.findtext("link", default=""), max_len=600)
        desc = _clean_text(item.findtext("description", default=""))
        if not title or not link:
            continue
        if re.search(r"[\u4e00-\u9fff]", title + " " + desc):
            continue
        if _latin_ratio(title + " " + desc) < 0.45:
            continue
        if desc:
            snippet = desc
        else:
            snippet = title
        items.append(
            {
                "source": "bing",
                "title": title,
                "snippet": snippet,
                "url": link,
            }
        )
        if len(items) >= max(1, limit):
            break
    return items


def search_github_repositories(question: str, limit: int = 5) -> list[dict]:
    lower_q = question.lower()
    tokens = _query_tokens(question)
    if "llama.cpp" in lower_q or ("llama" in lower_q and "cpp" in lower_q):
        query_terms = ["llama.cpp", "ggml", "llm"]
    else:
        query_terms = [t for t in tokens if re.search(r"[a-z]", t) and t not in GITHUB_QUERY_STOPWORDS]
    if not query_terms:
        query_terms = ["open", "source", "ai", "model"]
    query = " ".join(query_terms[:6]) + " stars:>100"
    q = urllib.parse.quote_plus(query)
    url = f"https://api.github.com/search/repositories?q={q}&sort=stars&order=desc&per_page={max(1, limit)}"
    raw = _http_get(url, timeout=20)
    data = json.loads(raw.decode("utf-8", errors="ignore"))
    results = []
    for repo in data.get("items", []):
        name = _clean_text(str(repo.get("full_name", "")))
        desc = _clean_text(str(repo.get("description", "")))
        link = _clean_text(str(repo.get("html_url", "")), max_len=600)
        if not name or not link:
            continue
        if not desc:
            desc = "Open-source repository"
        results.append(
            {
                "source": "github",
                "title": name,
                "snippet": desc,
                "url": link,
            }
        )
        if len(results) >= max(1, limit):
            break
    return results


def search_wikipedia(question: str, lang: str = "uz", limit: int = 3) -> list[dict]:
    q = urllib.parse.quote_plus(question)
    search_url = (
        f"https://{lang}.wikipedia.org/w/api.php"
        f"?action=query&list=search&format=json&utf8=1&srlimit={max(1, limit)}&srsearch={q}"
    )
    raw = _http_get(search_url, timeout=20)
    data = json.loads(raw.decode("utf-8", errors="ignore"))
    results = []
    for item in data.get("query", {}).get("search", []):
        title = _clean_text(str(item.get("title", "")))
        snippet_raw = str(item.get("snippet", ""))
        snippet_raw = re.sub(r"(?is)<[^>]+>", " ", snippet_raw)
        snippet = _clean_text(snippet_raw)
        if not title:
            continue
        url = f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
        results.append(
            {
                "source": f"wikipedia_{lang}",
                "title": title,
                "snippet": snippet or title,
                "url": url,
            }
        )
        if len(results) >= max(1, limit):
            break
    return results


def internet_answer(question: str, limit: int = 6) -> dict | None:
    if _is_noise_question(question):
        return None
    tokens = _query_tokens(question)
    if not tokens:
        return None

    items: list[dict] = []
    try:
        items.extend(search_wikipedia(question, lang="uz", limit=3))
    except Exception:
        pass
    try:
        items.extend(search_wikipedia(question, lang="en", limit=2))
    except Exception:
        pass
    try:
        items.extend(search_github_repositories(question, limit=4))
    except Exception:
        pass
    try:
        items.extend(search_bing_rss(question, limit=max(2, limit)))
    except Exception:
        pass

    dedup = []
    seen = set()
    for item in items:
        haystack = " ".join((item.get("title", ""), item.get("snippet", ""), item.get("url", "")))
        overlap = _overlap_score(haystack, tokens)
        min_overlap = 3 if len(tokens) >= 4 else (2 if len(tokens) >= 3 else 1)
        if overlap < min_overlap:
            continue
        key = (item.get("url", ""), item.get("title", ""))
        if key in seen:
            continue
        seen.add(key)
        item["overlap"] = overlap
        dedup.append(item)
        if len(dedup) >= max(1, limit):
            break

    if not dedup:
        # Relax filtering once before giving up.
        for item in items:
            haystack = " ".join((item.get("title", ""), item.get("snippet", ""), item.get("url", "")))
            overlap = _overlap_score(haystack, tokens)
            if overlap < 1:
                continue
            key = (item.get("url", ""), item.get("title", ""))
            if key in seen:
                continue
            seen.add(key)
            item["overlap"] = overlap
            dedup.append(item)
            if len(dedup) >= max(1, limit):
                break

    if not dedup:
        return None

    dedup.sort(key=lambda x: int(x.get("overlap", 0)), reverse=True)

    lines = ["Internet bo'yicha topilgan ma'lumotlar:"]
    for idx, item in enumerate(dedup, start=1):
        lines.append(f"{idx}. {item['title']}: {item['snippet']}")
    lines.append("")
    lines.append("Manbalar:")
    for item in dedup:
        lines.append(f"- {item['url']}")

    return {
        "text": "\n".join(lines),
        "sources": [item["url"] for item in dedup],
        "items": dedup,
    }
