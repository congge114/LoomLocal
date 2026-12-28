from __future__ import annotations

import json
import re
import threading
import time
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from backend.config import AppConfig
from backend.ingest.entities import extract_text_entities
from backend.ingest.vision import LocalVisionDescriber
from backend.storage import ChunkRecord, Storage
from backend.tokenizer import sha256_text, tokenize_for_fts


class LocalOCREngine:
    """Lazy-loaded RapidOCR (ONNX) engine with automatic idle unloading."""

    def __init__(self, idle_timeout_sec: int = 300) -> None:
        self._idle_timeout = idle_timeout_sec
        self._lock = threading.Lock()
        self._engine: Any = None
        self._last_used: float = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None

    def _ensure_loaded(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        self._last_used = time.monotonic()
        return self._engine

    def unload_if_idle(self) -> bool:
        with self._lock:
            if (
                self._engine is not None
                and self._idle_timeout > 0
                and (time.monotonic() - self._last_used) >= self._idle_timeout
            ):
                self._engine = None
                return True
            return False

    def unload(self) -> None:
        with self._lock:
            self._engine = None

    def run_ocr(self, img_input: str | bytes) -> tuple[str, list[dict[str, Any]]]:
        """Run OCR and return (joined_text, boxes) with normalized box metadata."""
        with self._lock:
            engine = self._ensure_loaded()
            result, _elapse = engine(img_input)
            self._last_used = time.monotonic()

        if not result:
            return "", []

        lines: list[str] = []
        boxes: list[dict[str, Any]] = []
        for entry in result:
            if not entry or len(entry) < 2:
                continue
            pts, text = entry[0], str(entry[1]).strip()
            score = float(entry[2]) if len(entry) >= 3 and entry[2] is not None else 1.0
            if not text or score < 0.35:
                continue
            lines.append(text)
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            boxes.append(
                {
                    "text": text,
                    "score": round(score, 3),
                    "x": round(min(xs), 1),
                    "y": round(min(ys), 1),
                    "w": round(max(xs) - min(xs), 1),
                    "h": round(max(ys) - min(ys), 1),
                }
            )
        return "\n".join(lines), boxes


def generate_image_thumbnail(path: Path, thumbs_dir: Path, content_hash: str) -> tuple[str | None, int, int]:
    """Generate a lightweight WebP thumbnail and return (thumb_path, orig_w, orig_h)."""
    out_path = thumbs_dir / f"{content_hash[:24]}.webp"
    with Image.open(path) as img:
        orig_w, orig_h = img.size
        if not out_path.exists():
            rgb = img.convert("RGB")
            rgb.thumbnail((480, 480))
            rgb.save(out_path, format="WEBP", quality=82)
    return str(out_path), orig_w, orig_h


def parse_image_file(
    path: Path,
    *,
    root_id: int,
    content_hash: str,
    config: AppConfig,
    storage: Storage,
    ocr_engine: LocalOCREngine,
    vision_describer: LocalVisionDescriber | None = None,
) -> tuple[str, str | None, list[ChunkRecord], bool]:
    """Parse an image/screenshot using versioned OCR cache + RapidOCR + optional low-text visual enrichment.

    Returns (title, thumb_path, chunks, cache_hit).
    """
    thumb_path, img_w, img_h = generate_image_thumbnail(
        path, config.thumbs_dir, content_hash
    )
    cached = storage.get_ocr_cache(content_hash)
    cache_hit = False
    if cached is not None:
        ocr_text = str(cached.get("text", ""))
        boxes = list(cached.get("boxes", []))
        cache_hit = True
    else:
        ocr_text, boxes = ocr_engine.run_ocr(str(path))
        storage.put_ocr_cache(
            content_hash,
            {"text": ocr_text, "boxes": boxes, "width": img_w, "height": img_h},
        )

    title = path.name
    bbox_payload = json.dumps(
        {"width": img_w, "height": img_h, "boxes": boxes}, ensure_ascii=False
    )

    valid_ocr_chars = len(re.sub(r"\s+", "", ocr_text))
    visual_desc = ""
    visual_source = ""
    if valid_ocr_chars < config.vision_ocr_char_threshold and vision_describer is not None:
        visual_desc, visual_source = vision_describer.describe_low_text_image(
            path, content_hash=content_hash
        )

    if ocr_text.strip() and visual_desc:
        display_text = f"{ocr_text.strip()}\n\n[视觉信息]\n{visual_desc}"
    elif visual_desc:
        display_text = visual_desc
    else:
        display_text = ocr_text.strip() or f"[图片文件: {path.name} ({img_w}x{img_h})]"

    searchable_text = f"{path.stem}\n{display_text}"
    ents = extract_text_entities(searchable_text, root_id=root_id)

    chunk_type = "image_vlm" if (visual_source == "vlm" and not boxes) else "image_ocr"
    sym_label = (
        f"截图文字 ({len(boxes)} 处)"
        if boxes
        else ("视觉理解 (VLM)" if visual_source == "vlm" else "图片视觉特征")
    )

    rec = ChunkRecord(
        chunk_index=0,
        chunk_type=chunk_type,
        symbol_name=sym_label,
        raw_text=display_text,
        tokenized_text=tokenize_for_fts(searchable_text),
        chunk_hash=sha256_text(f"img:{config.ocr_version}:{visual_source}:{display_text}"),
        bbox_json=bbox_payload,
        token_count=len(display_text.split()),
        entities=ents,
    )
    return title, thumb_path, [rec], cache_hit
