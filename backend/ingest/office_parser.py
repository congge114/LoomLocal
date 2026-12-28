from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from pptx import Presentation

from backend.ingest.entities import extract_text_entities
from backend.storage import ChunkRecord
from backend.tokenizer import sha256_text, tokenize_for_fts


def parse_pptx_file(path: Path, root_id: int) -> tuple[str, list[ChunkRecord]]:
    """Parse PowerPoint (.pptx) slide-by-slide with 1-based slide numbers & speaker notes."""
    prs = Presentation(str(path))
    doc_title = path.stem
    records: list[ChunkRecord] = []

    for idx, slide in enumerate(prs.slides, start=1):
        slide_title = ""
        body_lines: list[str] = []

        if slide.shapes.title and slide.shapes.title.text:
            slide_title = slide.shapes.title.text.strip()
            if idx == 1 and slide_title:
                doc_title = slide_title

        for shape in slide.shapes:
            if shape == slide.shapes.title:
                continue
            if getattr(shape, "has_text_frame", False):
                for para in shape.text_frame.paragraphs:
                    txt = para.text.strip()
                    if txt:
                        body_lines.append(txt)
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        body_lines.append(" | ".join(cells))

        notes_text = ""
        try:
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                notes_text = slide.notes_slide.notes_text_frame.text.strip()
        except Exception:
            notes_text = ""

        parts: list[str] = []
        if slide_title:
            parts.append(slide_title)
        if body_lines:
            parts.append("\n".join(body_lines))
        if notes_text:
            parts.append(f"[演讲者备注]\n{notes_text}")

        raw_text = "\n\n".join(parts).strip()
        if not raw_text:
            continue

        symbol = f"第 {idx} 页 · {slide_title}" if slide_title else f"第 {idx} 页幻灯片"
        meta_json = json.dumps(
            {
                "kind": "pptx_slide",
                "slide_num": idx,
                "slide_title": slide_title,
                "body": "\n".join(body_lines),
                "notes": notes_text,
            },
            ensure_ascii=False,
        )
        ents = extract_text_entities(raw_text, root_id=root_id)
        records.append(
            ChunkRecord(
                chunk_index=len(records),
                chunk_type="pptx_slide",
                symbol_name=symbol,
                raw_text=raw_text,
                tokenized_text=tokenize_for_fts(f"{symbol}\n{raw_text}"),
                chunk_hash=sha256_text(f"pptx:{idx}:{raw_text}"),
                page_num=idx,
                bbox_json=meta_json,
                token_count=len(raw_text.split()),
                entities=ents,
            )
        )

    return doc_title, records


def parse_docx_file(path: Path, root_id: int) -> tuple[str, list[ChunkRecord]]:
    """Parse Word (.docx) grouped by heading hierarchy with paragraph-index ranges."""
    doc = DocxDocument(str(path))
    doc_title = path.stem
    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str, int, int, list[str]]] = []

    cur_title = path.stem
    cur_start = 1
    cur_lines: list[str] = []
    para_no = 0

    def flush(end_no: int) -> None:
        if any(line.strip() for line in cur_lines):
            sections.append((cur_title, cur_start, max(cur_start, end_no), list(cur_lines)))

    for p in doc.paragraphs:
        text = p.text.strip()
        if not text:
            continue
        para_no += 1
        style_name = (p.style.name if p.style else "") or ""
        low_style = style_name.lower()

        if low_style == "title":
            doc_title = text
            cur_lines.append(text)
            continue

        if low_style.startswith("heading"):
            flush(para_no - 1)
            digits = "".join(ch for ch in low_style if ch.isdigit())
            level = int(digits) if digits else 1
            if level == 1 and doc_title == path.stem:
                doc_title = text
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, text))
            cur_title = " > ".join(h for _, h in heading_stack)
            cur_start = para_no
            cur_lines = [text]
        else:
            cur_lines.append(text)

    # Append table content if present
    for tbl in doc.tables:
        tbl_lines: list[str] = []
        for row in tbl.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                tbl_lines.append(" | ".join(cells))
        if tbl_lines:
            para_no += 1
            cur_lines.extend(tbl_lines)

    flush(para_no)

    records: list[ChunkRecord] = []
    for title_crumb, s_idx, e_idx, lines in sections:
        text = "\n".join(lines).strip()
        if not text:
            continue
        ents = extract_text_entities(text, root_id=root_id)
        records.append(
            ChunkRecord(
                chunk_index=len(records),
                chunk_type="docx_section",
                symbol_name=title_crumb,
                raw_text=text,
                tokenized_text=tokenize_for_fts(f"{title_crumb}\n{text}"),
                chunk_hash=sha256_text(f"docx:{title_crumb}:{text}"),
                start_line=s_idx,
                end_line=e_idx,
                token_count=len(text.split()),
                entities=ents,
            )
        )
    return doc_title, records


def parse_ipynb_file(path: Path, root_id: int) -> tuple[str, list[ChunkRecord]]:
    """Parse Jupyter Notebook (.ipynb) cell-by-cell preserving Markdown/Code cell numbers."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    nb: dict[str, Any] = json.loads(raw)
    cells = nb.get("cells") or []
    doc_title = path.stem
    records: list[ChunkRecord] = []

    for cell_num, cell in enumerate(cells, start=1):
        ctype = str(cell.get("cell_type") or "code")
        src = cell.get("source") or ""
        if isinstance(src, list):
            text = "".join(str(x) for x in src).strip()
        else:
            text = str(src).strip()
        if not text:
            continue

        if ctype == "markdown" and doc_title == path.stem:
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("# "):
                    doc_title = stripped[2:].strip()
                    break

        # Also extract lightweight text outputs from code cells (useful for tracebacks/metrics)
        out_snippets: list[str] = []
        if ctype == "code":
            for out in (cell.get("outputs") or [])[:4]:
                if out.get("output_type") == "stream":
                    t = out.get("text") or ""
                    val = "".join(t) if isinstance(t, list) else str(t)
                    if val.strip():
                        out_snippets.append(val.strip()[:300])
                elif out.get("output_type") == "error":
                    ename = str(out.get("ename") or "")
                    evalue = str(out.get("evalue") or "")
                    if ename or evalue:
                        out_snippets.append(f"{ename}: {evalue}")

        combined = text
        if out_snippets:
            combined = f"{text}\n\n# Output\n" + "\n".join(out_snippets)

        label = f"Cell {cell_num} · {'Markdown' if ctype == 'markdown' else 'Code'}"
        meta_json = json.dumps(
            {
                "kind": "notebook_cell",
                "cell_num": cell_num,
                "cell_type": ctype,
                "source": text,
                "output": "\n".join(out_snippets),
            },
            ensure_ascii=False,
        )
        ents = extract_text_entities(
            combined, root_id=root_id, include_md_links=(ctype == "markdown")
        )
        records.append(
            ChunkRecord(
                chunk_index=len(records),
                chunk_type="notebook_cell",
                symbol_name=label,
                raw_text=combined,
                tokenized_text=tokenize_for_fts(f"{label}\n{combined}"),
                chunk_hash=sha256_text(f"ipynb:{cell_num}:{combined}"),
                start_line=cell_num,
                end_line=cell_num,
                bbox_json=meta_json,
                token_count=len(combined.split()),
                entities=ents,
            )
        )

    return doc_title, records
