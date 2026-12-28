from __future__ import annotations

import hashlib
import re
from typing import Iterable

import jieba

# Suppress noisy jieba loading logs where possible
jieba.setLogLevel(20)

_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_+#.:/-]+|[\u4e00-\u9fff]+")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")

STOPWORDS: set[str] = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "not", "but", "all", "can", "use", "using", "into", "about",
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个",
    "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好",
    "那", "个", "页", "张", "份", "篇", "关于", "一下", "什么", "怎么", "哪些",
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def split_code_identifier(ident: str) -> list[str]:
    """Split camelCase and snake_case identifiers while preserving the original."""
    parts: list[str] = [ident]
    for snake_part in ident.split("_"):
        if not snake_part:
            continue
        sub = _CAMEL_RE.split(snake_part)
        for s in sub:
            if s:
                parts.append(s)
    return parts


def tokenize_for_fts(text: str) -> str:
    """Produce FTS5-friendly space-separated tokens for mixed CJK + English + code."""
    if not text:
        return ""
    out: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        seg = match.group(0)
        if _CJK_RE.fullmatch(seg):
            # jieba search-mode yields both full phrases and shorter sub-terms
            for w in jieba.cut_for_search(seg):
                w = w.strip()
                if w:
                    out.append(w)
            # Add character bigrams for short/rare technical CJK terms
            if len(seg) >= 2:
                for i in range(len(seg) - 1):
                    out.append(seg[i : i + 2])
        else:
            low = seg.lower()
            out.append(low)
            # Keep C++ / C# normalized tokens
            if "c++" in low:
                out.extend(["cpp", "c++"])
            # Split namespace/path separators and camel/snake identifiers
            for sub in re.split(r"[:./\\-]+", seg):
                if not sub:
                    continue
                if _IDENT_RE.fullmatch(sub):
                    for part in split_code_identifier(sub):
                        p_low = part.lower()
                        if p_low and p_low != low:
                            out.append(p_low)
                elif sub.lower() != low:
                    out.append(sub.lower())
    return " ".join(out)


def extract_query_terms(query: str) -> list[str]:
    """Extract clean, deduplicated search terms for FTS5 and app-layer highlighting."""
    terms: list[str] = []
    seen: set[str] = set()

    def add(t: str) -> None:
        t_clean = t.strip()
        low = t_clean.lower()
        if not t_clean or low in seen or low in STOPWORDS:
            return
        if len(t_clean) == 1 and not _CJK_RE.fullmatch(t_clean):
            return
        seen.add(low)
        terms.append(t_clean)

    for match in _TOKEN_RE.finditer(query):
        seg = match.group(0)
        if _CJK_RE.fullmatch(seg):
            for w in jieba.cut_for_search(seg):
                w = w.strip()
                if len(w) >= 2:
                    add(w)
            if len(seg) <= 6:
                add(seg)
        else:
            add(seg)
            if seg.lower() == "c++":
                add("cpp")
            for sub in re.split(r"[:./\\-]+", seg):
                if _IDENT_RE.fullmatch(sub):
                    for part in split_code_identifier(sub):
                        if len(part) >= 2:
                            add(part)
    return terms


def compute_highlight_spans(
    raw_text: str, terms: Iterable[str], max_spans: int = 30
) -> list[tuple[int, int]]:
    """Find and merge case-insensitive highlight spans [start, end) directly on raw_text."""
    if not raw_text:
        return []
    lower_text = raw_text.lower()
    raw_spans: list[tuple[int, int]] = []
    # Match longer terms first so phrases stay intact
    sorted_terms = sorted(
        {t.strip() for t in terms if t and len(t.strip()) >= 2},
        key=len,
        reverse=True,
    )
    for term in sorted_terms:
        needle = term.lower()
        start = 0
        hits_for_term = 0
        while hits_for_term < 8:
            idx = lower_text.find(needle, start)
            if idx == -1:
                break
            raw_spans.append((idx, idx + len(needle)))
            start = idx + len(needle)
            hits_for_term += 1

    if not raw_spans:
        return []

    raw_spans.sort()
    merged: list[tuple[int, int]] = [raw_spans[0]]
    for s, e in raw_spans[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
            if len(merged) >= max_spans:
                break
    return merged


def build_snippet(
    raw_text: str, terms: Iterable[str], max_len: int = 260
) -> tuple[str, list[tuple[int, int]]]:
    """Return a focused snippet around the first match plus relative highlight spans."""
    text = raw_text.strip()
    if not text:
        return "", []
    spans = compute_highlight_spans(text, terms)
    if len(text) <= max_len:
        return text, spans

    if spans:
        first_s = spans[0][0]
        win_start = max(0, first_s - 70)
        win_end = min(len(text), win_start + max_len)
        snippet = text[win_start:win_end]
        prefix = "..." if win_start > 0 else ""
        suffix = "..." if win_end < len(text) else ""
        offset = len(prefix) - win_start
        rel_spans = [
            (max(len(prefix), s + offset), min(len(prefix) + len(snippet), e + offset))
            for s, e in spans
            if e > win_start and s < win_end
        ]
        return f"{prefix}{snippet}{suffix}", rel_spans

    # Pure semantic recall without literal match: return clean opening excerpt
    return text[:max_len].rstrip() + "...", []
