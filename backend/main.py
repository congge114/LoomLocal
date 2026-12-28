from __future__ import annotations

import asyncio
import base64
import json
import os
import platform
import queue
import shutil
import subprocess
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
import threading
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import pymupdf
from pydantic import BaseModel, Field

from backend.analytics import KnowledgeAnalytics
from backend.ask import CrossModalAskEngine
from backend.config import AppConfig, MODEL_REGISTRY
from backend.embedding import LocalEmbeddingEngine
from backend.graph import LightweightGraphBuilder
from backend.ingest.image_parser import LocalOCREngine
from backend.ingest.pipeline import EventBroadcaster, IngestionPipeline
from backend.ingest.vision import detect_local_ollama_models
from backend.ingest.watcher import DirectoryWatcher
from backend.search import HybridSearchEngine
from backend.storage import Storage
from backend.tokenizer import compute_highlight_spans, extract_query_terms


class RootCreateRequest(BaseModel):
    abs_path: str
    ignore_patterns: list[str] | None = None
    scan_immediately: bool = True


class IndexTriggerRequest(BaseModel):
    root_id: int | None = None
    force: bool = False


class StarRequest(BaseModel):
    starred: bool


class TagsRequest(BaseModel):
    tags: list[str]


class ManualEdgeRequest(BaseModel):
    src_doc_id: int
    dst_doc_id: int
    note: str = ""


class SearchRequest(BaseModel):
    tag: str | None = None
    starred_only: bool = False
    query: str = Field(..., min_length=1)
    modalities: list[str] | None = None
    time_from: int | None = None
    time_to: int | None = None
    apply_inferred_filters: bool = True
    limit: int = Field(default=20, ge=1, le=50)


class AskRequest(BaseModel):
    question: str
    modalities: list[str] | None = None
    tag: str | None = None
    starred_only: bool = False
    mode: str = "auto"
    ollama_model: str | None = None
    max_citations: int = 8
    save_history: bool = True


class SearchByFileRequest(BaseModel):
    filename: str | None = None
    content_base64: str | None = None
    abs_path: str | None = None
    limit: int = 15


class CollectionCreateRequest(BaseModel):
    name: str
    description: str = ""
    color: str = "#6366f1"
    smart_query: str | None = None


class CollectionItemRequest(BaseModel):
    doc_id: int


class OpenFileRequest(BaseModel):
    abs_path: str
    line: int | None = None
    page: int | None = None
    prefer_editor: bool = True


class ModelSwitchRequest(BaseModel):
    model_id: str
    reindex_now: bool = True


class VisionSettingsRequest(BaseModel):
    enabled: bool
    ollama_url: str = "http://127.0.0.1:11434"
    vision_model: str = "qwen2.5vl:3b"
    reindex_images: bool = False


class _PageRenderCache:
    """Bounded in-memory LRU cache for rendered PDF page PNGs."""

    def __init__(self, max_items: int = 48) -> None:
        self._max = max_items
        self._lock = threading.Lock()
        self._store: OrderedDict[tuple[int, str, int, float], bytes] = OrderedDict()

    def get(self, key: tuple[int, str, int, float]) -> bytes | None:
        with self._lock:
            val = self._store.get(key)
            if val is not None:
                self._store.move_to_end(key)
            return val

    def put(self, key: tuple[int, str, int, float], val: bytes) -> None:
        with self._lock:
            self._store[key] = val
            self._store.move_to_end(key)
            while len(self._store) > self._max:
                self._store.popitem(last=False)


class EngineContext:
    def __init__(self, config: AppConfig, enable_watcher: bool = True) -> None:
        self.config = config
        self.enable_watcher = enable_watcher
        self.storage = Storage(config)
        self.embedding = LocalEmbeddingEngine(config)
        self.ocr = LocalOCREngine(idle_timeout_sec=config.ocr_idle_timeout_sec)
        self.graph = LightweightGraphBuilder(self.storage)
        self.events = EventBroadcaster()
        self.pipeline = IngestionPipeline(
            config=config,
            storage=self.storage,
            embedding_engine=self.embedding,
            ocr_engine=self.ocr,
            graph_builder=self.graph,
            events=self.events,
        )
        self.watcher = DirectoryWatcher(config, self.storage, self.pipeline)
        self.search = HybridSearchEngine(self.storage, self.embedding, self.graph)
        self.ask_engine = CrossModalAskEngine(self.storage, self.search, self.graph, config)
        self.analytics = KnowledgeAnalytics(
            self.storage, self.embedding, self.graph, self.search, self.ocr
        )
        self.page_cache = _PageRenderCache(max_items=48)

    def switch_embedding_model(self, model_id: str, reindex_now: bool = True) -> dict[str, Any]:
        if model_id not in MODEL_REGISTRY:
            raise ValueError(f"Unsupported embedding model: {model_id}")
        self.embedding.unload()
        self.storage.reconfigure_embedding_model(model_id)
        new_engine = LocalEmbeddingEngine(self.config)
        self.embedding = new_engine
        self.pipeline.embedding = new_engine
        self.search.embedding = new_engine
        self.analytics.embedding = new_engine
        job_ids: list[str] = []
        if reindex_now:
            for r in self.storage.list_roots():
                if r["enabled"]:
                    job_ids.append(self.pipeline.enqueue_root_scan(int(r["id"]), force=True))
        return {"model_id": model_id, "dim": self.config.embedding_dim, "job_ids": job_ids}

    def start(self) -> None:
        self.pipeline.start_worker()
        if self.enable_watcher:
            self.watcher.start(catch_up_scan=True)

    def shutdown(self) -> None:
        if self.enable_watcher:
            self.watcher.stop()
        self.pipeline.stop_worker()
        self.embedding.unload()
        self.ocr.unload()
        self.storage.close()


def _open_local_target(req: OpenFileRequest) -> dict[str, Any]:
    target = Path(req.abs_path).expanduser().resolve()
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {target}")

    sys_name = platform.system()
    # Prefer VS Code when jumping to a specific code/markdown line
    if req.prefer_editor and req.line is not None:
        code_bin = shutil.which("code")
        if code_bin:
            subprocess.Popen([code_bin, "-g", f"{target}:{req.line}"])
            return {"opened": True, "handler": "vscode", "target": f"{target}:{req.line}"}

    if sys_name == "Darwin":
        subprocess.Popen(["open", str(target)])
        return {"opened": True, "handler": "macos-open", "target": str(target)}
    if sys_name == "Windows":
        os.startfile(str(target))  # type: ignore[attr-defined]
        return {"opened": True, "handler": "windows-startfile", "target": str(target)}
    opener = shutil.which("xdg-open")
    if opener:
        subprocess.Popen([opener, str(target)])
        return {"opened": True, "handler": "xdg-open", "target": str(target)}
    raise HTTPException(status_code=501, detail="No platform file opener available")


def create_app(
    config: AppConfig | None = None, *, enable_watcher: bool = True
) -> FastAPI:
    cfg = config or AppConfig()
    ctx = EngineContext(cfg, enable_watcher=enable_watcher)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ctx.start()
        try:
            yield
        finally:
            ctx.shutdown()

    app = FastAPI(
        title="Local Cross-Modal Search & KG Engine",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.ctx = ctx

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:1420",
            "tauri://localhost",
            "http://tauri.localhost",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def verify_token(authorization: str | None = Header(default=None)) -> None:
        expected = cfg.api_token
        if not expected:
            return
        if not authorization or authorization != f"Bearer {expected}":
            raise HTTPException(status_code=401, detail="Invalid or missing API token")

    @app.get("/api/health", dependencies=[Depends(verify_token)])
    @app.get("/health", dependencies=[Depends(verify_token)])
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "1.0.0",
            "db_path": str(cfg.db_path),
            "vec_metadata_filter_supported": ctx.storage.vec_metadata_filter_supported,
            "embedding": ctx.embedding.status(),
            "ocr": {"version": cfg.ocr_version, "loaded": ctx.ocr.is_loaded},
            "stats": ctx.storage.get_stats(),
            "roots_count": len(ctx.storage.list_roots()),
        }

    @app.get("/api/roots", dependencies=[Depends(verify_token)])
    def list_roots() -> dict[str, Any]:
        return {"roots": ctx.storage.list_roots()}

    @app.post("/api/roots", dependencies=[Depends(verify_token)])
    def add_root(req: RootCreateRequest) -> dict[str, Any]:
        p = Path(req.abs_path).expanduser().resolve()
        if not p.exists() or not p.is_dir():
            raise HTTPException(status_code=400, detail=f"Directory does not exist: {p}")
        root = ctx.storage.upsert_root(str(p), req.ignore_patterns)
        if ctx.enable_watcher:
            ctx.watcher.sync_roots(trigger_scan=False)
        job_id = None
        if req.scan_immediately:
            job_id = ctx.pipeline.enqueue_root_scan(int(root["id"]))
        return {"root": root, "job_id": job_id}

    @app.delete("/api/roots/{root_id}", dependencies=[Depends(verify_token)])
    def remove_root(root_id: int) -> dict[str, Any]:
        deleted = ctx.storage.delete_root(root_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Watched root not found")
        if ctx.enable_watcher:
            ctx.watcher.sync_roots(trigger_scan=False)
        return {"deleted": True, "root_id": root_id}

    @app.post("/api/index", dependencies=[Depends(verify_token)])
    @app.post("/index", dependencies=[Depends(verify_token)])
    def trigger_index(req: IndexTriggerRequest) -> dict[str, Any]:
        job_ids: list[str] = []
        if req.root_id is not None:
            root = ctx.storage.get_root(req.root_id)
            if not root:
                raise HTTPException(status_code=404, detail="Watched root not found")
            job_ids.append(ctx.pipeline.enqueue_root_scan(req.root_id, force=req.force))
        else:
            for r in ctx.storage.list_roots():
                if r["enabled"]:
                    job_ids.append(ctx.pipeline.enqueue_root_scan(int(r["id"]), force=req.force))
        return {"job_ids": job_ids, "job_id": job_ids[0] if job_ids else None}

    @app.get("/api/jobs/{job_id}", dependencies=[Depends(verify_token)])
    @app.get("/jobs/{job_id}", dependencies=[Depends(verify_token)])
    def get_job(job_id: str) -> dict[str, Any]:
        job = ctx.storage.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.post("/api/search", dependencies=[Depends(verify_token)])
    @app.post("/search", dependencies=[Depends(verify_token)])
    def search(req: SearchRequest) -> dict[str, Any]:
        return ctx.search.search(
            req.query,
            modalities=req.modalities, tag=req.tag, starred_only=req.starred_only,
            time_from=req.time_from,
            time_to=req.time_to,
            apply_inferred_filters=req.apply_inferred_filters,
            limit=req.limit,
        )

    def require_document(doc_id: int):
        if not ctx.storage.get_document_by_id(doc_id):
            raise HTTPException(404, "Document not found")

    @app.post("/api/ask", dependencies=[Depends(verify_token)])
    def ask(req: AskRequest):
        try:
            return ctx.ask_engine.ask(**req.model_dump())
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/ask/stream", dependencies=[Depends(verify_token)])
    def ask_stream(req: AskRequest):
        try:
            events = iter(ctx.ask_engine.ask_stream(**req.model_dump()))
            first = next(events, None)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

        def stream():
            if first is not None:
                yield f"data: {json.dumps(first, ensure_ascii=False)}\n\n"
            for event in events:
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/api/ask/history", dependencies=[Depends(verify_token)])
    def ask_history(limit: int = 30):
        return {"history": ctx.storage.list_ask_history(limit)}

    @app.delete("/api/ask/history/{history_id}", dependencies=[Depends(verify_token)])
    def delete_ask_history(history_id: int):
        return {"deleted": ctx.storage.delete_ask_history(history_id)}

    @app.get("/api/graph/path", dependencies=[Depends(verify_token)])
    def graph_path(src_doc_id: int, dst_doc_id: int, max_hops: int = 5):
        require_document(src_doc_id)
        require_document(dst_doc_id)
        return ctx.graph.find_shortest_path(src_doc_id, dst_doc_id, max_hops=max_hops)

    @app.get("/api/documents/{doc_id}/similar", dependencies=[Depends(verify_token)])
    def similar_documents(doc_id: int, limit: int = 10):
        require_document(doc_id)
        return ctx.analytics.find_similar_documents(doc_id, limit=limit)

    @app.post("/api/search/by-file", dependencies=[Depends(verify_token)])
    def search_by_file(req: SearchByFileRequest):
        try:
            if req.filename and req.content_base64 is not None:
                filename = req.filename
                raw = base64.b64decode(req.content_base64, validate=True)
            elif req.abs_path:
                p = Path(req.abs_path).expanduser().resolve()
                if not any(p.is_relative_to(r["abs_path"]) for r in ctx.storage.list_roots()):
                    raise HTTPException(403, "Path outside watched roots")
                if not p.is_file():
                    raise HTTPException(404, "File not found")
                if p.stat().st_size > 25 * 1024 * 1024:
                    raise HTTPException(400, "File exceeds 25 MB")
                filename, raw = p.name, p.read_bytes()
            else:
                raise HTTPException(400, "Provide filename and content_base64 or abs_path")
            return ctx.analytics.search_by_file(filename, raw, limit=req.limit)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/analytics/insights", dependencies=[Depends(verify_token)])
    def insights():
        return ctx.analytics.get_insights()

    @app.get("/api/analytics/clusters", dependencies=[Depends(verify_token)])
    def clusters(k: int | None = Query(default=None, ge=1, le=20)):
        return ctx.analytics.compute_clusters(k=k)

    @app.get("/api/analytics/timeline", dependencies=[Depends(verify_token)])
    def timeline(granularity: str = "day", modality: str | None = None, limit: int = 200):
        try:
            return ctx.analytics.get_timeline(granularity=granularity, modality=modality, limit=limit)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/collections", dependencies=[Depends(verify_token)])
    def list_collections():
        return {"collections": ctx.storage.list_collections()}

    @app.post("/api/collections", dependencies=[Depends(verify_token)])
    def create_collection(req: CollectionCreateRequest):
        try:
            return {"collection": ctx.storage.create_collection(**req.model_dump())}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/collections/{collection_id}", dependencies=[Depends(verify_token)])
    def get_collection(collection_id: int):
        detail = ctx.storage.get_collection_detail(collection_id)
        if detail is None:
            raise HTTPException(404, "Collection not found")
        return detail

    @app.delete("/api/collections/{collection_id}", dependencies=[Depends(verify_token)])
    def delete_collection(collection_id: int):
        return {"deleted": ctx.storage.delete_collection(collection_id)}

    @app.post("/api/collections/{collection_id}/items", dependencies=[Depends(verify_token)])
    def add_collection_item(collection_id: int, req: CollectionItemRequest):
        require_document(req.doc_id)
        get_collection(collection_id)
        added = ctx.storage.add_collection_item(collection_id, req.doc_id)
        return {"added": added, "collection": get_collection(collection_id)}

    @app.delete("/api/collections/{collection_id}/items/{doc_id}", dependencies=[Depends(verify_token)])
    def remove_collection_item(collection_id: int, doc_id: int):
        return {"removed": ctx.storage.remove_collection_item(collection_id, doc_id)}

    @app.get("/api/collections/{collection_id}/export", dependencies=[Depends(verify_token)])
    def export_collection(collection_id: int):
        get_collection(collection_id)
        md = ctx.storage.export_collection_markdown(collection_id)
        return {"collection_id": collection_id, "markdown": md}

    @app.post("/api/documents/{doc_id}/star", dependencies=[Depends(verify_token)])
    def star_document(doc_id: int, req: StarRequest):
        require_document(doc_id)
        return {"doc_id": doc_id, "starred": ctx.storage.set_document_star(doc_id, req.starred)}

    @app.put("/api/documents/{doc_id}/tags", dependencies=[Depends(verify_token)])
    def tag_document(doc_id: int, req: TagsRequest):
        require_document(doc_id)
        return {"doc_id": doc_id, "tags": ctx.storage.set_document_tags(doc_id, req.tags)}

    @app.get("/api/tags", dependencies=[Depends(verify_token)])
    def list_tags():
        return {"tags": ctx.storage.list_all_tags()}

    @app.get("/api/documents", dependencies=[Depends(verify_token)])
    def list_documents():
        return {"documents": ctx.storage.list_all_ready_documents()}

    @app.post("/api/graph/manual", dependencies=[Depends(verify_token)])
    def pin_edge(req: ManualEdgeRequest):
        if req.src_doc_id == req.dst_doc_id:
            raise HTTPException(400, "Cannot link a document to itself")
        require_document(req.src_doc_id)
        require_document(req.dst_doc_id)
        return {"edge": ctx.storage.add_manual_edge(req.src_doc_id, req.dst_doc_id, req.note)}

    @app.delete("/api/graph/manual", dependencies=[Depends(verify_token)])
    def unpin_edge(src_doc_id: int, dst_doc_id: int):
        return {"deleted": ctx.storage.delete_manual_edge(src_doc_id, dst_doc_id)}

    @app.get("/api/graph", dependencies=[Depends(verify_token)])
    def global_graph(modality: str | None = None, tag: str | None = None,
                     starred_only: bool = False, min_weight: float = 0.55, limit_nodes: int = 120):
        return ctx.graph.get_global_graph(modality, tag, starred_only, min_weight, limit_nodes)

    @app.get("/api/chunks/{chunk_id}", dependencies=[Depends(verify_token)])
    @app.get("/chunks/{chunk_id}", dependencies=[Depends(verify_token)])
    def get_chunk(chunk_id: int, query: str = Query(default="")) -> dict[str, Any]:
        row = ctx.storage.read_conn().execute(
            """
            SELECT c.*, d.file_name, d.rel_path, d.abs_path, d.modality, d.language,
                   d.title, d.modified_at, d.thumb_path
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id
            WHERE c.id = ?
            """,
            (chunk_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Chunk not found")
        d = dict(row)
        terms = extract_query_terms(query) if query else []
        d["highlight_spans"] = compute_highlight_spans(d["raw_text"], terms)
        d["bbox_data"] = json.loads(d["bbox_json"]) if d.get("bbox_json") else None
        d["file_url"] = f"/api/documents/{d['doc_id']}/file"
        d["thumb_url"] = (
            f"/api/documents/{d['doc_id']}/thumbnail" if d.get("thumb_path") else None
        )
        return d

    @app.get("/api/documents/{doc_id}", dependencies=[Depends(verify_token)])
    def get_document(
        doc_id: int,
        query: str = Query(default=""),
        page: int | None = Query(default=None, ge=1),
    ) -> dict[str, Any]:
        doc = ctx.storage.get_document_by_id(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

        # For long PDFs, lazily load only the requested page chunk when `page` is provided
        if doc["modality"] == "pdf" and page is not None:
            chunks_rows = ctx.storage.read_conn().execute(
                "SELECT * FROM chunks WHERE doc_id = ? AND page_num = ? ORDER BY chunk_index ASC",
                (doc_id, page),
            ).fetchall()
        else:
            chunks_rows = ctx.storage.read_conn().execute(
                "SELECT * FROM chunks WHERE doc_id = ? ORDER BY chunk_index ASC", (doc_id,)
            ).fetchall()

        terms = extract_query_terms(query) if query else []
        chunks = []
        for r in chunks_rows:
            item = dict(r)
            item["highlight_spans"] = compute_highlight_spans(item["raw_text"], terms)
            item["bbox_data"] = (
                json.loads(item["bbox_json"]) if item.get("bbox_json") else None
            )
            chunks.append(item)

        full_text: str | None = None
        page_count: int | None = None
        p = Path(doc["abs_path"])
        if doc["modality"] in {"code", "markdown"} and doc["language"] != "jupyter":
            if p.exists() and p.stat().st_size <= 2 * 1024 * 1024:
                full_text = p.read_text(encoding="utf-8", errors="ignore")
        elif doc["modality"] == "pdf" and p.exists():
            try:
                with pymupdf.open(str(p)) as pdf_doc:
                    page_count = len(pdf_doc)
            except Exception:
                page_count = None
        elif doc["modality"] == "office" and doc["language"] == "pptx":
            page_count = max((int(c["page_num"] or 0) for c in chunks), default=len(chunks))

        return {
            "document": {
                **doc,
                "starred": doc_id in ctx.storage.get_starred_doc_ids(),
                "tags": ctx.storage.get_document_tags(doc_id),
                "page_count": page_count,
                "file_url": f"/api/documents/{doc_id}/file",
                "thumb_url": (
                    f"/api/documents/{doc_id}/thumbnail" if doc.get("thumb_path") else None
                ),
            },
            "full_text": full_text,
            "chunks": chunks,
            "terms": terms,
        }

    @app.get("/api/documents/{doc_id}/pages/{page_num}/text", dependencies=[Depends(verify_token)])
    def get_pdf_page_text(
        doc_id: int, page_num: int, query: str = Query(default="")
    ) -> dict[str, Any]:
        doc = ctx.storage.get_document_by_id(doc_id)
        if not doc or doc["modality"] != "pdf":
            raise HTTPException(status_code=404, detail="PDF document not found")
        row = ctx.storage.read_conn().execute(
            "SELECT * FROM chunks WHERE doc_id = ? AND page_num = ? ORDER BY chunk_index ASC LIMIT 1",
            (doc_id, page_num),
        ).fetchone()
        terms = extract_query_terms(query) if query else []
        if not row:
            return {"chunk": None, "terms": terms}
        item = dict(row)
        item["highlight_spans"] = compute_highlight_spans(item["raw_text"], terms)
        item["bbox_data"] = None
        return {"chunk": item, "terms": terms}

    @app.get("/api/documents/{doc_id}/pages/{page_num}")
    def render_pdf_page(
        doc_id: int,
        page_num: int,
        scale: float = Query(default=1.8, ge=0.5, le=3.0),
        token: str | None = Query(default=None),
    ):
        if cfg.api_token and token != cfg.api_token:
            raise HTTPException(status_code=401, detail="Invalid token")
        doc = ctx.storage.get_document_by_id(doc_id)
        if not doc or doc["modality"] != "pdf":
            raise HTTPException(status_code=404, detail="PDF document not found")
        p = Path(doc["abs_path"])
        if not p.exists():
            raise HTTPException(status_code=404, detail="Source PDF missing on disk")

        cache_key = (doc_id, str(doc["content_hash"]), page_num, round(scale, 2))
        cached_png = ctx.page_cache.get(cache_key)
        if cached_png is not None:
            return Response(
                content=cached_png,
                media_type="image/png",
                headers={"Cache-Control": "private, max-age=300", "X-Page-Cache": "HIT"},
            )

        with pymupdf.open(str(p)) as pdf_doc:
            if page_num < 1 or page_num > len(pdf_doc):
                raise HTTPException(status_code=404, detail="Page out of range")
            page = pdf_doc[page_num - 1]
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            png_bytes = pix.tobytes("png")
        ctx.page_cache.put(cache_key, png_bytes)
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Cache-Control": "private, max-age=300", "X-Page-Cache": "MISS"},
        )

    @app.get("/api/diagnostics", dependencies=[Depends(verify_token)])
    def get_diagnostics() -> dict[str, Any]:
        models = [
            {
                "id": mid,
                "dim": int(spec["dim"]),  # type: ignore[arg-type]
                "label": (
                    "轻量多语言 ONNX（384 维 · 极速低内存）"
                    if mid == "intfloat/multilingual-e5-small"
                    else (
                        "BGE-M3 ONNX INT8（1024 维 · 高精度中英代码）"
                        if mid == "BAAI/bge-m3"
                        else "离线哈希模式（256 维 · 零下载调试用）"
                    )
                ),
                "active": mid == cfg.embedding_model,
            }
            for mid, spec in MODEL_REGISTRY.items()
        ]
        return {
            "active_model": cfg.embedding_model,
            "embedding": ctx.embedding.status(),
            "failed_documents": ctx.storage.list_failed_documents(limit=50),
            "available_models": models,
            "vision": {
                "enabled": cfg.vision_enabled,
                "ollama_url": cfg.vision_ollama_url,
                "vision_model": cfg.vision_model,
                "ollama_probe": detect_local_ollama_models(cfg.vision_ollama_url),
            },
        }

    @app.post("/api/settings/vision", dependencies=[Depends(verify_token)])
    def update_vision_settings(req: VisionSettingsRequest) -> dict[str, Any]:
        cfg.vision_enabled = req.enabled
        cfg.vision_ollama_url = req.ollama_url.strip() or "http://127.0.0.1:11434"
        cfg.vision_model = req.vision_model.strip() or "qwen2.5vl:3b"
        ctx.storage.set_meta("vision_enabled", "1" if cfg.vision_enabled else "0")
        ctx.storage.set_meta("vision_model", cfg.vision_model)
        job_ids: list[str] = []
        if req.reindex_images:
            for r in ctx.storage.list_roots():
                if r["enabled"]:
                    job_ids.append(ctx.pipeline.enqueue_root_scan(int(r["id"]), force=True))
        return {
            "enabled": cfg.vision_enabled,
            "ollama_url": cfg.vision_ollama_url,
            "vision_model": cfg.vision_model,
            "job_ids": job_ids,
        }

    @app.post("/api/documents/{doc_id}/retry", dependencies=[Depends(verify_token)])
    def retry_document(doc_id: int) -> dict[str, Any]:
        doc = ctx.storage.get_document_by_id(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
        root = ctx.storage.get_root(int(doc["root_id"]))
        if not root:
            raise HTTPException(status_code=404, detail="Parent root not found")
        res = ctx.pipeline.ingest_file_sync(
            root_id=int(root["id"]),
            root_path=Path(root["abs_path"]),
            file_path=Path(doc["abs_path"]),
            force=True,
            check_stability=False,
            rebuild_graph=True,
        )
        return {"doc_id": doc_id, "result": res}

    @app.post("/api/settings/model", dependencies=[Depends(verify_token)])
    def switch_model(req: ModelSwitchRequest) -> dict[str, Any]:
        if req.model_id not in MODEL_REGISTRY:
            raise HTTPException(status_code=400, detail=f"Unsupported model: {req.model_id}")
        return ctx.switch_embedding_model(req.model_id, reindex_now=req.reindex_now)

    @app.get("/api/documents/{doc_id}/file")
    def stream_document_file(doc_id: int, token: str | None = Query(default=None)):
        if cfg.api_token and token != cfg.api_token:
            raise HTTPException(status_code=401, detail="Invalid token")
        doc = ctx.storage.get_document_by_id(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
        p = Path(doc["abs_path"])
        if not p.exists():
            raise HTTPException(status_code=404, detail="Source file missing on disk")
        return FileResponse(str(p), filename=doc["file_name"])

    @app.get("/api/documents/{doc_id}/thumbnail")
    def stream_document_thumbnail(doc_id: int, token: str | None = Query(default=None)):
        if cfg.api_token and token != cfg.api_token:
            raise HTTPException(status_code=401, detail="Invalid token")
        doc = ctx.storage.get_document_by_id(doc_id)
        if not doc or not doc.get("thumb_path"):
            raise HTTPException(status_code=404, detail="Thumbnail not found")
        p = Path(doc["thumb_path"])
        if not p.exists():
            raise HTTPException(status_code=404, detail="Thumbnail file missing")
        return FileResponse(str(p))

    @app.get("/api/graph/{doc_id}", dependencies=[Depends(verify_token)])
    @app.get("/graph/{doc_id}", dependencies=[Depends(verify_token)])
    def get_graph(doc_id: int, limit: int = Query(default=10, ge=1, le=20)) -> dict[str, Any]:
        data = ctx.graph.get_neighbors(doc_id, limit=limit)
        if data["center"] is None:
            raise HTTPException(status_code=404, detail="Document not found")
        return data

    @app.post("/api/open", dependencies=[Depends(verify_token)])
    def open_file(req: OpenFileRequest) -> dict[str, Any]:
        # Restrict opening to files inside registered watched roots
        target = str(Path(req.abs_path).expanduser().resolve())
        roots = [r["abs_path"] for r in ctx.storage.list_roots()]
        if not any(target == r or target.startswith(r + os.sep) for r in roots):
            raise HTTPException(status_code=403, detail="Path outside watched roots")
        return _open_local_target(req)

    @app.get("/api/events")
    async def sse_events(token: str | None = Query(default=None)):
        if cfg.api_token and token != cfg.api_token:
            raise HTTPException(status_code=401, detail="Invalid token")
        sub = ctx.events.subscribe()

        async def event_stream():
            try:
                yield f"data: {json.dumps({'type': 'connected', 'stats': ctx.storage.get_stats()}, ensure_ascii=False)}\n\n"
                while True:
                    try:
                        evt = await asyncio.to_thread(sub.get, True, 15.0)
                        yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
                    except queue.Empty:
                        yield ": keepalive\n\n"
            finally:
                ctx.events.unsubscribe(sub)

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    # Serve compiled React/Vite SPA when present (for packaged desktop .app mode)
    frontend_dist_env = os.environ.get("LOCAL_KG_FRONTEND_DIR", "").strip()
    frontend_dist = (
        Path(frontend_dist_env).expanduser().resolve()
        if frontend_dist_env
        else (Path(__file__).resolve().parent.parent / "frontend" / "dist")
    )
    if frontend_dist.is_dir() and (frontend_dist / "index.html").is_file():
        assets_dir = frontend_dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/")
        def serve_spa_index():
            return FileResponse(str(frontend_dist / "index.html"))

    return app


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Run Local Cross-Modal Search Engine")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    uvicorn.run(
        "backend.main:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=False,
    )
