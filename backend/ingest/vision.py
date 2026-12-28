from __future__ import annotations

import base64
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ExifTags

from backend.config import AppConfig
from backend.storage import Storage

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

# Bilingual filename hints so low-text diagrams/photos remain immediately searchable offline
_FILENAME_HINTS: list[tuple[str, str]] = [
    ("arch", "系统架构图 architecture diagram"),
    ("flow", "流程图 flowchart"),
    ("uml", "UML 结构图"),
    ("er", "ER 数据模型图"),
    ("ui", "界面设计图 UI mockup"),
    ("wireframe", "原型线框图 wireframe"),
    ("whiteboard", "白板草图 whiteboard"),
    ("chart", "数据图表 chart"),
    ("graph", "关系图谱 graph"),
    ("error", "报错截图 error screenshot"),
    ("bug", "问题排查截图 bug"),
    ("photo", "实拍照片 photo"),
]


def _is_loopback_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
        return parsed.scheme in {"http", "https"} and (parsed.hostname or "") in _LOOPBACK_HOSTS
    except Exception:
        return False


def detect_local_ollama_models(base_url: str = "http://127.0.0.1:11434") -> dict[str, Any]:
    """Probe local loopback Ollama instance for installed vision-capable models."""
    if not _is_loopback_url(base_url):
        return {"reachable": False, "models": [], "error": "仅允许本机回环地址"}
    tags_url = base_url.rstrip("/") + "/api/tags"
    req = urllib.request.Request(tags_url, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=1.5) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
        names = [str(m.get("name", "")) for m in (payload.get("models") or []) if m.get("name")]
        vision_keywords = ("vl", "vision", "llava", "minicpm", "gemma3", "moondream", "bakllava")
        vision_models = [n for n in names if any(k in n.lower() for k in vision_keywords)]
        return {
            "reachable": True,
            "models": vision_models or names,
            "all_models": names,
            "error": None,
        }
    except Exception as exc:
        return {"reachable": False, "models": [], "all_models": [], "error": str(exc)}


def extract_visual_metadata_summary(path: Path) -> str:
    """Zero-dependency local visual metadata + scene tone + filename semantic cues."""
    cues: list[str] = []
    stem_low = path.stem.lower()
    clean_stem = re.sub(r"[_-]+", " ", path.stem).strip()
    if clean_stem:
        cues.append(f"文件名：{clean_stem}")

    for key, label in _FILENAME_HINTS:
        if key in stem_low:
            cues.append(label)

    try:
        with Image.open(path) as img:
            w, h = img.size
            orient = "横屏图" if w > h * 1.15 else ("竖屏图" if h > w * 1.15 else "方形图")
            small = img.convert("RGB").resize((32, 32))
            rgb_bytes = small.tobytes()
            n_px = max(1, len(rgb_bytes) // 3)
            avg_lum = (
                sum(
                    0.299 * rgb_bytes[i] + 0.587 * rgb_bytes[i + 1] + 0.114 * rgb_bytes[i + 2]
                    for i in range(0, n_px * 3, 3)
                )
                / n_px
            )
            tone = "深色界面/暗色调图片" if avg_lum < 85 else ("浅色背景/白底图片" if avg_lum > 185 else "中性色调图片")
            cues.append(f"{orient}（{w}x{h}，{tone}）")

            exif = img.getexif()
            if exif:
                tag_map = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
                dt_str = tag_map.get("DateTimeOriginal") or tag_map.get("DateTime")
                if dt_str:
                    cues.append(f"拍摄时间：{dt_str}")
    except Exception:
        pass

    return "；".join(dict.fromkeys(cues))


class LocalVisionDescriber:
    """100% local visual semantic enricher for low-text images (metadata + optional local Ollama VLM)."""

    def __init__(self, config: AppConfig, storage: Storage) -> None:
        self.config = config
        self.storage = storage

    def describe_low_text_image(
        self, path: Path, *, content_hash: str
    ) -> tuple[str, str]:
        """Return (description_text, source_tag) where source_tag is 'vlm' or 'visual_meta'."""
        meta_summary = extract_visual_metadata_summary(path)

        if not self.config.vision_enabled or not _is_loopback_url(self.config.vision_ollama_url):
            return meta_summary, "visual_meta"

        model = self.config.vision_model
        cached = self.storage.get_vision_cache(content_hash, model)
        if cached:
            return f"{cached}\n{meta_summary}", "vlm"

        vlm_text = self._call_local_ollama_vlm(path, model)
        if vlm_text:
            self.storage.put_vision_cache(content_hash, model, vlm_text)
            return f"{vlm_text}\n{meta_summary}", "vlm"

        return meta_summary, "visual_meta"

    def _call_local_ollama_vlm(self, path: Path, model: str) -> str | None:
        try:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                rgb.thumbnail((1024, 1024))
                import io

                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=85)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")

            payload = json.dumps(
                {
                    "model": model,
                    "prompt": "请用两句简洁中文描述这张本地图片的核心内容（如架构图模块、界面元素、图表主题或场景），用于本地搜索。",
                    "images": [b64],
                    "stream": False,
                }
            ).encode("utf-8")
            url = self.config.vision_ollama_url.rstrip("/") + "/api/generate"
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=25.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            text = str(data.get("response") or "").strip()
            return text or None
        except Exception:
            return None
