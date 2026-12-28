from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

import pymupdf

from backend.ingest.entities import extract_text_entities
from backend.storage import ChunkRecord
from backend.tokenizer import sha256_text, tokenize_for_fts

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


def parse_markdown_file(
    path: Path, rel_path: str, root_id: int
) -> tuple[str, list[ChunkRecord]]:
    """Slice Markdown by headings while tracking breadcrumbs and exact 1-based line ranges."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    lines = raw.splitlines()
    if not lines:
        return path.name, []

    doc_title = path.stem
    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str, int, int, list[str]]] = []

    cur_title = path.stem
    cur_start = 1
    cur_lines: list[str] = []
    in_fence = False

    def flush(end_line: int) -> None:
        if any(l.strip() for l in cur_lines):
            sections.append((cur_title, cur_start, end_line, list(cur_lines)))

    for lineno, line in enumerate(lines, start=1):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            cur_lines.append(line)
            continue

        m = _HEADING_RE.match(line) if not in_fence else None
        if m:
            flush(lineno - 1)
            level = len(m.group(1))
            htext = m.group(2).strip()
            if level == 1 and doc_title == path.stem:
                doc_title = htext
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, htext))
            cur_title = " > ".join(h for _, h in heading_stack)
            cur_start = lineno
            cur_lines = [line]
        else:
            cur_lines.append(line)

    flush(len(lines))

    records: list[ChunkRecord] = []
    for title_crumb, s_line, e_line, sec_lines in sections:
        # Sub-split very long sections (>90 lines) cleanly while keeping accurate line numbers
        step = 75
        overlap = 10
        offset = 0
        while offset < len(sec_lines):
            sub_end = min(len(sec_lines), offset + step)
            text = "\n".join(sec_lines[offset:sub_end]).strip()
            if text:
                ents = extract_text_entities(
                    text, root_id=root_id, include_md_links=True
                )
                records.append(
                    ChunkRecord(
                        chunk_index=len(records),
                        chunk_type="md_section",
                        symbol_name=title_crumb,
                        raw_text=text,
                        tokenized_text=tokenize_for_fts(f"{title_crumb}\n{text}"),
                        chunk_hash=sha256_text(f"md:{title_crumb}:{text}"),
                        start_line=s_line + offset,
                        end_line=s_line + sub_end - 1,
                        token_count=len(text.split()),
                        entities=ents,
                    )
                )
            if sub_end >= len(sec_lines):
                break
            offset = max(offset + 1, sub_end - overlap)

    return doc_title, records


def _page_image_coverage(page: pymupdf.Page) -> float:
    page_area = float(page.rect.width * page.rect.height)
    if page_area <= 0:
        return 0.0
    img_area = 0.0
    for info in page.get_image_info(xrefs=False):
        bbox = info.get("bbox")
        if bbox and len(bbox) == 4:
            w = max(0.0, float(bbox[2]) - float(bbox[0]))
            h = max(0.0, float(bbox[3]) - float(bbox[1]))
            img_area += w * h
    return min(1.0, img_area / page_area)


def parse_pdf_file(
    path: Path,
    root_id: int,
    *,
    thumbs_dir: Path,
    content_hash: str,
    ocr_fn: Callable[[bytes], tuple[str, list[dict]]] | None = None,
) -> tuple[str, str | None, list[ChunkRecord]]:
    """Parse PDF page-by-page with exact 1-based page numbers.

    Pages with low text (<30 non-whitespace chars) AND significant image coverage (>0.35)
    automatically fall back to local RapidOCR.
    """
    doc = pymupdf.open(str(path))
    try:
        meta_title = (doc.metadata or {}).get("title") or ""
        title = meta_title.strip() or path.stem
        thumb_path: str | None = None
        records: list[ChunkRecord] = []

        # Render page 1 thumbnail for UI preview list
        if len(doc) > 0:
            try:
                pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(0.5, 0.5), alpha=False)
                out_thumb = thumbs_dir / f"{content_hash[:24]}_pdf.png"
                if not out_thumb.exists():
                    pix.save(str(out_thumb))
                thumb_path = str(out_thumb)
            except Exception:
                thumb_path = None

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_num = page_idx + 1
            text = (page.get_text("text") or "").strip()
            valid_chars = len(re.sub(r"\s+", "", text))
            used_ocr = False
            bbox_json: str | None = None

            if valid_chars < 30 and ocr_fn is not None:
                coverage = _page_image_coverage(page)
                if coverage > 0.35 or len(page.get_images()) > 0:
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(2.0, 2.0), alpha=False)
                    ocr_text, _boxes = ocr_fn(pix.tobytes("png"))
                    if ocr_text.strip():
                        text = ocr_text.strip()
                        used_ocr = True

            if not text:
                continue

            label = f"第 {page_num} 页" + (" (OCR)" if used_ocr else "")
            ents = extract_text_entities(text, root_id=root_id)
            records.append(
                ChunkRecord(
                    chunk_index=len(records),
                    chunk_type="pdf_page_ocr" if used_ocr else "pdf_page",
                    symbol_name=label,
                    raw_text=text,
                    tokenized_text=tokenize_for_fts(text),
                    chunk_hash=sha256_text(f"pdf:{page_num}:{text}"),
                    page_num=page_num,
                    bbox_json=bbox_json,
                    token_count=len(text.split()),
                    entities=ents,
                )
            )
        return title, thumb_path, records
    finally:
        doc.close()
