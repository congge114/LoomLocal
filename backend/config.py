from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_IGNORE_PATTERNS: tuple[str, ...] = (
    ".git",
    ".svn",
    ".hg",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    "dist",
    "build",
    "target",
    ".next",
    ".cache",
    "*.pyc",
    "*.pyo",
    "*.o",
    "*.obj",
    "*.so",
    "*.dylib",
    "*.dll",
    "*.exe",
    "*.lock",
)

CODE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".h": "cpp",
    ".c": "c",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "javascript",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".cs": "c_sharp",
    ".sh": "bash",
    ".sql": "sql",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".ipynb": "jupyter",
}

MARKDOWN_EXTENSIONS: set[str] = {".md", ".markdown", ".mdx", ".txt"}
PDF_EXTENSIONS: set[str] = {".pdf"}
OFFICE_EXTENSIONS: dict[str, str] = {".pptx": "pptx", ".docx": "docx"}
IMAGE_EXTENSIONS: set[str] = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}

MODEL_REGISTRY: dict[str, dict[str, object]] = {
    "BAAI/bge-m3": {
        "dim": 1024,
        "onnx_repo": "onnx-community/bge-m3-ONNX",
        "modelscope_repo": "BAAI/bge-m3",
        "onnx_files": [
            "onnx/model_quantized.onnx",
            "onnx/model_int8.onnx",
            "onnx/model.onnx",
        ],
        "max_length": 512,
        "pooling": "cls",
        "query_prefix": "",
        "passage_prefix": "",
    },
    "intfloat/multilingual-e5-small": {
        "dim": 384,
        "onnx_repo": "Xenova/multilingual-e5-small",
        "modelscope_repo": "AI-ModelScope/multilingual-e5-small",
        "onnx_files": [
            "onnx/model_quantized.onnx",
            "onnx/model.onnx",
        ],
        "max_length": 512,
        "pooling": "mean",
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
    },
    "hash-fallback": {
        "dim": 256,
        "max_length": 512,
        "pooling": "hash",
        "query_prefix": "",
        "passage_prefix": "",
    },
}


@dataclass
class AppConfig:
    data_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("LOCAL_KG_DATA_DIR", str(PROJECT_ROOT / "data"))
        ).resolve()
    )
    embedding_model: str = field(
        default_factory=lambda: os.environ.get(
            "LOCAL_KG_EMBEDDING_MODEL", "BAAI/bge-m3"
        )
    )
    embedding_local_dir: str = field(
        default_factory=lambda: os.environ.get("LOCAL_KG_EMBEDDING_DIR", "")
    )
    embedding_idle_timeout_sec: int = field(
        default_factory=lambda: int(
            os.environ.get("LOCAL_KG_EMBEDDING_IDLE_SEC", "600")
        )
    )
    ocr_idle_timeout_sec: int = field(
        default_factory=lambda: int(os.environ.get("LOCAL_KG_OCR_IDLE_SEC", "300"))
    )
    ocr_version: str = "rapidocr-v1"
    chunker_version: str = "v2"
    vision_enabled: bool = field(
        default_factory=lambda: os.environ.get("LOCAL_KG_VISION_ENABLED", "0") == "1"
    )
    vision_ollama_url: str = field(
        default_factory=lambda: os.environ.get(
            "LOCAL_KG_OLLAMA_URL", "http://127.0.0.1:11434"
        )
    )
    vision_model: str = field(
        default_factory=lambda: os.environ.get(
            "LOCAL_KG_VISION_MODEL", "qwen2.5vl:3b"
        )
    )
    vision_ocr_char_threshold: int = 15
    max_file_size_bytes: int = 100 * 1024 * 1024
    watch_debounce_sec: float = 1.5
    stability_wait_sec: float = 0.25
    api_token: str = field(
        default_factory=lambda: os.environ.get("LOCAL_KG_API_TOKEN", "")
    )
    default_ignore_patterns: tuple[str, ...] = DEFAULT_IGNORE_PATTERNS

    @property
    def db_path(self) -> Path:
        return self.data_dir / "index.db"

    @property
    def thumbs_dir(self) -> Path:
        return self.data_dir / "thumbs"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def embedding_dim(self) -> int:
        spec = MODEL_REGISTRY.get(self.embedding_model)
        if spec:
            return int(spec["dim"])  # type: ignore[arg-type]
        return 1024

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)


def classify_modality(path: Path) -> tuple[str | None, str | None]:
    """Return (modality, language_or_none) for supported file paths."""
    ext = path.suffix.lower()
    if ext in CODE_EXTENSIONS:
        return "code", CODE_EXTENSIONS[ext]
    if ext in MARKDOWN_EXTENSIONS:
        return "markdown", "markdown"
    if ext in PDF_EXTENSIONS:
        return "pdf", "pdf"
    if ext in OFFICE_EXTENSIONS:
        return "office", OFFICE_EXTENSIONS[ext]
    if ext in IMAGE_EXTENSIONS:
        return "image", None
    return None, None
