from __future__ import annotations

import re
from pathlib import Path

import tree_sitter
from tree_sitter_language_pack import get_language

_PARSER_CACHE: dict[str, tree_sitter.Parser] = {}


def _get_ts_parser(lang_name: str) -> tree_sitter.Parser:
    cached = _PARSER_CACHE.get(lang_name)
    if cached is not None:
        return cached
    parser = tree_sitter.Parser(get_language(lang_name))  # type: ignore[arg-type]
    _PARSER_CACHE[lang_name] = parser
    return parser

from backend.ingest.entities import extract_text_entities, is_meaningful_symbol
from backend.storage import ChunkRecord
from backend.tokenizer import sha256_text, tokenize_for_fts

# Tree-sitter node types that represent logical top-level/class/function units
SYMBOL_NODE_TYPES: set[str] = {
    "function_definition",
    "function_declaration",
    "function_item",
    "method_definition",
    "method_declaration",
    "class_definition",
    "class_declaration",
    "class_specifier",
    "struct_specifier",
    "struct_item",
    "impl_item",
    "interface_declaration",
    "arrow_function",
}

IMPORT_NODE_TYPES: set[str] = {
    "import_statement",
    "import_from_statement",
    "preproc_include",
    "use_declaration",
}

LANG_ALIAS: dict[str, str] = {
    "python": "python",
    "cpp": "cpp",
    "c": "c",
    "typescript": "typescript",
    "tsx": "tsx",
    "javascript": "javascript",
    "rust": "rust",
    "go": "go",
    "java": "java",
    "c_sharp": "c_sharp",
    "bash": "bash",
}

_INCLUDE_RE = re.compile(r'["<]([^">]+)[">]')
_PY_IMPORT_RE = re.compile(r"(?:from|import)\s+([A-Za-z0-9_.]+)")


def _extract_node_name(node, source_bytes: bytes) -> str | None:
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return source_bytes[name_node.start_byte : name_node.end_byte].decode(
            "utf-8", errors="ignore"
        )
    # C/C++ function_definition stores identifier inside declarator chain
    decl = node.child_by_field_name("declarator")
    depth = 0
    while decl is not None and depth < 6:
        if decl.type in {"identifier", "field_identifier", "qualified_identifier", "type_identifier"}:
            return source_bytes[decl.start_byte : decl.end_byte].decode(
                "utf-8", errors="ignore"
            )
        next_decl = decl.child_by_field_name("declarator")
        if next_decl is None:
            for ch in decl.children:
                if ch.type in {"identifier", "field_identifier", "qualified_identifier"}:
                    return source_bytes[ch.start_byte : ch.end_byte].decode(
                        "utf-8", errors="ignore"
                    )
            break
        decl = next_decl
        depth += 1
    return None


def _collect_ast_units(
    root, source_bytes: bytes
) -> tuple[list[tuple[int, int, str, str]], list[str]]:
    """Return ([(start_line, end_line, symbol_name, text)], imports)."""
    units: list[tuple[int, int, str, str]] = []
    imports: list[str] = []

    def walk(node, scope_prefix: list[str]) -> None:
        if node.type in IMPORT_NODE_TYPES:
            imp_text = source_bytes[node.start_byte : node.end_byte].decode(
                "utf-8", errors="ignore"
            )
            for m in _INCLUDE_RE.finditer(imp_text):
                imports.append(Path(m.group(1)).name)
            for m in _PY_IMPORT_RE.finditer(imp_text):
                imports.append(m.group(1).split(".")[-1])
            return

        if node.type == "namespace_definition":
            ns_name = _extract_node_name(node, source_bytes)
            next_prefix = scope_prefix + ([ns_name] if ns_name else [])
            for ch in node.children:
                walk(ch, next_prefix)
            return

        if node.type in SYMBOL_NODE_TYPES:
            name = _extract_node_name(node, source_bytes)
            qualified = "::".join(scope_prefix + ([name] if name else [])) or None
            start_line = node.start_point[0] + 1
            end_line = node.end_point[0] + 1
            # Include up to 2 preceding comment lines if directly attached
            text = source_bytes[node.start_byte : node.end_byte].decode(
                "utf-8", errors="ignore"
            )
            if qualified and (end_line - start_line + 1) <= 180:
                units.append((start_line, end_line, qualified, text))
            elif qualified:
                # Large class/struct: record methods individually
                for ch in node.children:
                    walk(ch, scope_prefix + [name or ""])
                return
            # Also descend into classes to capture member methods
            if node.type in {"class_definition", "class_declaration", "class_specifier", "struct_specifier"} and name:
                for ch in node.children:
                    walk(ch, scope_prefix + [name])
            return

        for ch in node.children:
            walk(ch, scope_prefix)

    walk(root, [])
    return units, imports


def _window_chunks(
    lines: list[str], rel_path: str, root_id: int, window: int = 60, overlap: int = 12
) -> list[ChunkRecord]:
    records: list[ChunkRecord] = []
    if not lines:
        return records
    idx = 0
    chunk_idx = 0
    while idx < len(lines):
        end = min(len(lines), idx + window)
        text = "\n".join(lines[idx:end]).strip()
        if text:
            ents = extract_text_entities(text, root_id=root_id)
            records.append(
                ChunkRecord(
                    chunk_index=chunk_idx,
                    chunk_type="code_block",
                    symbol_name=f"{rel_path}:{idx + 1}-{end}",
                    raw_text=text,
                    tokenized_text=tokenize_for_fts(text),
                    chunk_hash=sha256_text(f"code:{text}"),
                    start_line=idx + 1,
                    end_line=end,
                    token_count=len(text.split()),
                    entities=ents,
                )
            )
            chunk_idx += 1
        if end >= len(lines):
            break
        idx = max(idx + 1, end - overlap)
    return records


def parse_code_file(
    path: Path, rel_path: str, language: str | None, root_id: int
) -> tuple[str, list[ChunkRecord]]:
    """Parse a source file into AST-aware chunks with exact 1-based line numbers."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    lines = raw.splitlines()
    title = path.name

    ts_lang = LANG_ALIAS.get(language or "")
    if ts_lang and raw.strip():
        try:
            parser = _get_ts_parser(ts_lang)
            source_bytes = raw.encode("utf-8")
            tree = parser.parse(source_bytes)
            units, imports = _collect_ast_units(tree.root_node, source_bytes)
            if units:
                records: list[ChunkRecord] = []
                import_entities = [
                    ("import_ref", imp.lower(), imp, 0.9, root_id)
                    for imp in set(imports)
                    if len(imp) >= 3
                ]
                for i, (start_line, end_line, sym, _body) in enumerate(units):
                    # Attach up to 2 comment lines directly above the symbol
                    adj_start = start_line
                    while adj_start > 1 and (start_line - adj_start) < 2:
                        prev = lines[adj_start - 2].strip()
                        if prev.startswith(("//", "#", "/*", "*", '"""', "'''")):
                            adj_start -= 1
                        else:
                            break
                    chunk_text = "\n".join(lines[adj_start - 1 : end_line]).strip()
                    if not chunk_text:
                        continue
                    ents = extract_text_entities(chunk_text, root_id=root_id)
                    # Add deterministic defined symbol entities (both qualified & base)
                    base_sym = sym.split("::")[-1]
                    if is_meaningful_symbol(sym):
                        ents.append(
                            (
                                "symbol_def",
                                f"{rel_path}::{sym}".lower(),
                                sym,
                                1.2,
                                root_id,
                            )
                        )
                        ents.append(("symbol_name", base_sym.lower(), base_sym, 1.1, root_id))
                    if i == 0 and import_entities:
                        ents.extend(import_entities)

                    records.append(
                        ChunkRecord(
                            chunk_index=len(records),
                            chunk_type="code_symbol",
                            symbol_name=sym,
                            raw_text=chunk_text,
                            tokenized_text=tokenize_for_fts(f"{sym}\n{chunk_text}"),
                            chunk_hash=sha256_text(f"code:{sym}:{chunk_text}"),
                            start_line=adj_start,
                            end_line=end_line,
                            token_count=len(chunk_text.split()),
                            entities=ents,
                        )
                    )
                if records:
                    return title, records
        except Exception:
            pass

    return title, _window_chunks(lines, rel_path, root_id)
