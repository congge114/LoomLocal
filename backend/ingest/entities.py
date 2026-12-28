from __future__ import annotations

import re
from pathlib import Path

# Generic/noisy identifiers excluded from cross-file bare-symbol linking
SYMBOL_STOPWORDS: set[str] = {
    "main", "init", "__init__", "test", "tests", "setup", "teardown", "run",
    "start", "stop", "close", "open", "read", "write", "load", "save", "get",
    "set", "add", "remove", "delete", "update", "create", "build", "parse",
    "format", "render", "index", "search", "query", "value", "values", "data",
    "item", "items", "result", "results", "error", "errors", "string", "vector",
    "list", "dict", "size", "length", "count", "name", "path", "file", "line",
    "node", "edge", "graph", "text", "type", "class", "func", "function",
    "return", "true", "false", "none", "null", "self", "this", "const", "void",
    "auto", "static", "public", "private", "import", "from", "include", "std",
    "namespace", "struct", "int", "float", "double", "bool", "char", "size_t",
    "print", "printf", "cout", "cerr", "endl", "throw", "catch", "except",
    "frame", "process", "exit", "code", "running", "terminal",
}

_FILE_REF_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z0-9_./-]+\.(?:py|cpp|cc|cxx|hpp|h|c|ts|tsx|js|jsx|rs|go|java|md|pdf|png|jpg|jpeg|webp))(?::(\d+))?"
)
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
_WIKI_LINK_RE = re.compile(r"\[\[([^\]|#]+)")
_ERROR_SIG_RE = re.compile(
    r"\b("
    r"std::[a-z_]+(?:error|out_of_range|invalid_argument|bad_alloc)|"
    r"SIG(?:ABRT|SEGV|BUS|ILL|FPE)|"
    r"EXC_BAD_ACCESS|"
    r"Segmentation\s+fault|"
    r"AssertionError|IndexError|KeyError|TypeError|ValueError|RuntimeError|"
    r"NullPointerException|ReferenceError|SyntaxError|ModuleNotFoundError|"
    r"undefined\s+reference\s+to\s+`?([A-Za-z_][A-Za-z0-9_:]*)`?"
    r")\b",
    re.IGNORECASE,
)
_CODE_CALL_OR_IDENT_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*)\b"
)


def is_meaningful_symbol(name: str) -> bool:
    base = name.split("::")[-1].split(".")[-1]
    if len(base) < 4:
        return False
    low = base.lower()
    if low in SYMBOL_STOPWORDS:
        return False
    # Prefer snake_case, camelCase, or longer domain identifiers (>=6 chars)
    has_snake = "_" in base
    has_camel = any(c.isupper() for c in base[1:]) and any(c.islower() for c in base)
    return has_snake or has_camel or len(base) >= 7


def extract_text_entities(
    text: str, *, root_id: int, include_md_links: bool = False
) -> list[tuple[str, str, str, float, int]]:
    """Extract deterministic entities from text/OCR/Markdown.

    Returns tuples of: (entity_type, canonical_name, display_name, weight, scope_root_id)
    """
    found: dict[tuple[str, str, int], tuple[str, str, str, float, int]] = {}

    def put(etype: str, cname: str, dname: str, weight: float, scope: int) -> None:
        key = (etype, cname, scope)
        prev = found.get(key)
        if prev is None or weight > prev[3]:
            found[key] = (etype, cname, dname, weight, scope)

    # 1. File references (e.g., src/kmp_matcher.cpp:42, linear_algebra_lecture.pdf)
    for m in _FILE_REF_RE.finditer(text):
        raw_ref = m.group(1).strip()
        fname = Path(raw_ref).name.lower()
        if fname:
            put("file_ref", fname, Path(raw_ref).name, 1.0, root_id)

    # 2. Markdown links & wiki links
    if include_md_links:
        for m in _MD_LINK_RE.finditer(text):
            target = m.group(1).split("#")[0].strip()
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            fname = Path(target).name.lower()
            if fname:
                put("md_link", fname, Path(target).name, 1.2, root_id)
        for m in _WIKI_LINK_RE.finditer(text):
            target = m.group(1).strip()
            if target:
                put("md_link", target.lower(), target, 1.1, root_id)

    # 3. Error signatures (global scope = 0 so screenshots & notes match reliably)
    for m in _ERROR_SIG_RE.finditer(text):
        sig = re.sub(r"\s+", " ", m.group(1).strip())
        put("error_sig", sig.lower(), sig, 1.0, 0)

    # 4. High-signal symbol mentions (e.g., kmp_string_match, gram_schmidt_orthogonalize)
    for m in _CODE_CALL_OR_IDENT_RE.finditer(text):
        ident = m.group(1)
        if not is_meaningful_symbol(ident):
            continue
        base = ident.split("::")[-1]
        put("symbol_ref", base.lower(), base, 0.85, root_id)
        if "::" in ident:
            put("symbol_ref", ident.lower(), ident, 0.95, root_id)

    return list(found.values())
