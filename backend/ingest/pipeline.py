from __future__ import annotations

import fnmatch
import hashlib
import os
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np

from backend.config import AppConfig, classify_modality
from backend.embedding import LocalEmbeddingEngine
from backend.graph import LightweightGraphBuilder
from backend.ingest.code_parser import parse_code_file
from backend.ingest.doc_parser import parse_markdown_file, parse_pdf_file
from backend.ingest.image_parser import LocalOCREngine, parse_image_file
from backend.ingest.office_parser import parse_docx_file, parse_ipynb_file, parse_pptx_file
from backend.ingest.vision import LocalVisionDescriber
from backend.storage import ChunkRecord, Storage


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(1024 * 256)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def is_ignored_path(rel_path: str, patterns: list[str]) -> bool:
    parts = Path(rel_path).parts
    fname = parts[-1] if parts else rel_path
    for pat in patterns:
        if fnmatch.fnmatch(fname, pat) or fnmatch.fnmatch(rel_path, pat):
            return True
        if any(fnmatch.fnmatch(part, pat) for part in parts):
            return True
    return False


def wait_for_file_stability(
    path: Path, wait_sec: float = 0.25, retries: int = 3
) -> tuple[int, int] | None:
    """Confirm (size, mtime_ns) stays stable across a short window to avoid half-written files."""
    if wait_sec <= 0:
        try:
            st = path.stat()
            return st.st_size, st.st_mtime_ns
        except OSError:
            return None

    for _ in range(retries):
        try:
            st1 = path.stat()
        except OSError:
            return None
        time.sleep(wait_sec)
        try:
            st2 = path.stat()
        except OSError:
            return None
        if st1.st_size == st2.st_size and st1.st_mtime_ns == st2.st_mtime_ns:
            return st2.st_size, st2.st_mtime_ns
    return None


class EventBroadcaster:
    """Thread-safe pub/sub queue broadcaster for SSE progress notifications."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: list[queue.Queue[dict[str, Any]]] = []

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=200)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def publish(self, event: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(event)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(event)
                except queue.Empty:
                    pass


class IngestionPipeline:
    """Single-writer incremental indexing pipeline with state machine & versioned caches."""

    def __init__(
        self,
        config: AppConfig,
        storage: Storage,
        embedding_engine: LocalEmbeddingEngine,
        ocr_engine: LocalOCREngine,
        graph_builder: LightweightGraphBuilder,
        events: EventBroadcaster | None = None,
    ) -> None:
        self.config = config
        self.storage = storage
        self.embedding = embedding_engine
        self.ocr = ocr_engine
        self.vision = LocalVisionDescriber(config, storage)
        self.graph = graph_builder
        self.events = events or EventBroadcaster()
        self._task_queue: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

    def start_worker(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._worker_loop, name="ingest-worker", daemon=True
        )
        self._worker_thread.start()

    def stop_worker(self) -> None:
        self._stop_event.set()
        self._task_queue.put(("stop", {}))
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                kind, payload = self._task_queue.get(timeout=1.0)
            except queue.Empty:
                # Periodically check idle model unloading
                self.embedding.unload_if_idle()
                self.ocr.unload_if_idle()
                continue
            try:
                if kind == "stop":
                    break
                elif kind == "scan_root":
                    self.scan_root_sync(
                        root_id=int(payload["root_id"]),
                        job_id=payload.get("job_id"),
                        force=bool(payload.get("force", False)),
                    )
                elif kind == "ingest_file":
                    self.ingest_file_sync(
                        root_id=int(payload["root_id"]),
                        root_path=Path(payload["root_path"]),
                        file_path=Path(payload["file_path"]),
                        check_stability=bool(payload.get("check_stability", True)),
                        rebuild_graph=True,
                    )
                elif kind == "delete_file":
                    doc_id = self.storage.delete_document_by_path(str(payload["abs_path"]))
                    if doc_id is not None:
                        self.events.publish(
                            {"type": "file_deleted", "abs_path": payload["abs_path"], "doc_id": doc_id}
                        )
            except Exception as exc:
                self.events.publish({"type": "worker_error", "error": str(exc)})
            finally:
                self._task_queue.task_done()

    def enqueue_root_scan(self, root_id: int, force: bool = False) -> str:
        job_id = uuid.uuid4().hex[:12]
        self.storage.create_job(job_id, root_id, total_files=0)
        self._task_queue.put(
            ("scan_root", {"root_id": root_id, "job_id": job_id, "force": force})
        )
        return job_id

    def enqueue_file_upsert(self, root_id: int, root_path: str, file_path: str) -> None:
        self._task_queue.put(
            (
                "ingest_file",
                {
                    "root_id": root_id,
                    "root_path": root_path,
                    "file_path": file_path,
                    "check_stability": True,
                },
            )
        )

    def enqueue_file_delete(self, abs_path: str) -> None:
        self._task_queue.put(("delete_file", {"abs_path": abs_path}))

    def _embed_with_cache(self, chunks: list[ChunkRecord]) -> list[np.ndarray]:
        hashes = [c.chunk_hash for c in chunks]
        cached = self.storage.get_embedding_cache_batch(hashes)
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        for idx, c in enumerate(chunks):
            if c.chunk_hash not in cached:
                missing_indices.append(idx)
                text_for_embed = f"{c.symbol_name}\n{c.raw_text}" if c.symbol_name else c.raw_text
                missing_texts.append(text_for_embed[:2500])

        if missing_texts:
            new_vecs = self.embedding.embed_passages(missing_texts)
            to_cache: list[tuple[str, np.ndarray]] = []
            for idx, vec in zip(missing_indices, new_vecs):
                h = chunks[idx].chunk_hash
                cached[h] = vec
                to_cache.append((h, vec))
            self.storage.put_embedding_cache_batch(to_cache)

        return [cached[c.chunk_hash] for c in chunks]

    def ingest_file_sync(
        self,
        *,
        root_id: int,
        root_path: Path,
        file_path: Path,
        force: bool = False,
        check_stability: bool = False,
        rebuild_graph: bool = True,
    ) -> dict[str, Any]:
        """Run incremental state machine for one file: pending -> extracting -> chunking -> embedding -> ready."""
        resolved = file_path.resolve()
        abs_str = str(resolved)
        modality, language = classify_modality(resolved)
        if modality is None or not resolved.is_file():
            return {"status": "skipped", "reason": "unsupported_or_missing"}

        if check_stability:
            stable = wait_for_file_stability(resolved, wait_sec=self.config.stability_wait_sec)
            if stable is None:
                return {"status": "skipped", "reason": "unstable_or_vanished"}
            file_size, mtime_ns = stable
        else:
            try:
                st = resolved.stat()
                file_size, mtime_ns = st.st_size, st.st_mtime_ns
            except OSError:
                return {"status": "skipped", "reason": "missing"}

        if file_size == 0 or file_size > self.config.max_file_size_bytes:
            return {"status": "skipped", "reason": "empty_or_too_large"}

        existing = self.storage.get_document_by_path(abs_str)
        if (
            not force
            and not self.storage.embedding_reindex_required
            and existing
            and existing["index_status"] == "ready"
            and int(existing["file_size"]) == file_size
            and int(existing["mtime_ns"]) == mtime_ns
        ):
            return {"status": "unchanged", "doc_id": existing["id"]}

        content_hash = sha256_file(resolved)
        if (
            not force
            and not self.storage.embedding_reindex_required
            and existing
            and existing["index_status"] == "ready"
            and existing["content_hash"] == content_hash
        ):
            # Only mtime touched; update metadata without recomputing OCR/embeddings
            rel_path = os.path.relpath(resolved, root_path)
            st = resolved.stat()
            self.storage.upsert_document_state(
                root_id=root_id,
                abs_path=abs_str,
                rel_path=rel_path,
                file_name=resolved.name,
                modality=modality,
                ext=resolved.suffix.lower(),
                language=language,
                file_size=file_size,
                mtime_ns=mtime_ns,
                content_hash=content_hash,
                title=existing["title"] or resolved.name,
                created_at=int(getattr(st, "st_birthtime", st.st_ctime)),
                modified_at=int(st.st_mtime),
                index_status="ready",
            )
            return {"status": "unchanged", "doc_id": existing["id"]}

        rel_path = os.path.relpath(resolved, root_path)
        st = resolved.stat()
        created_at = int(getattr(st, "st_birthtime", st.st_ctime))
        modified_at = int(st.st_mtime)

        # Keep existing ready chunks searchable while extracting/embedding new version!
        doc_id = self.storage.upsert_document_state(
            root_id=root_id,
            abs_path=abs_str,
            rel_path=rel_path,
            file_name=resolved.name,
            modality=modality,
            ext=resolved.suffix.lower(),
            language=language,
            file_size=file_size,
            mtime_ns=mtime_ns,
            content_hash=content_hash,
            title=resolved.name,
            created_at=created_at,
            modified_at=modified_at,
            index_status="extracting" if not existing else existing["index_status"],
        )

        try:
            thumb_path: str | None = None
            chunks: list[ChunkRecord] = []
            title = resolved.name

            if modality == "code":
                if language == "jupyter":
                    title, chunks = parse_ipynb_file(resolved, root_id)
                else:
                    title, chunks = parse_code_file(resolved, rel_path, language, root_id)
            elif modality == "markdown":
                title, chunks = parse_markdown_file(resolved, rel_path, root_id)
            elif modality == "office":
                if language == "pptx":
                    title, chunks = parse_pptx_file(resolved, root_id)
                else:
                    title, chunks = parse_docx_file(resolved, root_id)
            elif modality == "pdf":
                title, thumb_path, chunks = parse_pdf_file(
                    resolved,
                    root_id,
                    thumbs_dir=self.config.thumbs_dir,
                    content_hash=content_hash,
                    ocr_fn=self.ocr.run_ocr,
                )
            elif modality == "image":
                title, thumb_path, chunks, _hit = parse_image_file(
                    resolved,
                    root_id=root_id,
                    content_hash=content_hash,
                    config=self.config,
                    storage=self.storage,
                    ocr_engine=self.ocr,
                    vision_describer=self.vision,
                )

            if not chunks:
                self.storage.update_document_status(doc_id, "ready", None)
                return {"status": "indexed", "doc_id": doc_id, "chunks": 0}

            # Embedding stage (uses versioned embedding_cache automatically)
            embeddings = self._embed_with_cache(chunks)

            # Single atomic transaction swaps old chunks -> new chunks & sets status='ready'
            self.storage.commit_document_chunks(
                doc_id=doc_id,
                modality=modality,
                modified_at=modified_at,
                file_name=resolved.name,
                title=title,
                thumb_path=thumb_path,
                chunks=chunks,
                embeddings=embeddings,
            )

            if rebuild_graph:
                self.graph.rebuild_edges_for_document(doc_id)

            self.events.publish(
                {
                    "type": "file_indexed",
                    "doc_id": doc_id,
                    "rel_path": rel_path,
                    "modality": modality,
                    "chunks": len(chunks),
                }
            )
            return {"status": "indexed", "doc_id": doc_id, "chunks": len(chunks)}
        except Exception as exc:
            self.storage.update_document_status(doc_id, "failed", str(exc))
            self.events.publish(
                {
                    "type": "file_failed",
                    "doc_id": doc_id,
                    "rel_path": rel_path,
                    "error": str(exc),
                }
            )
            return {"status": "failed", "doc_id": doc_id, "error": str(exc)}

    def scan_root_sync(
        self, root_id: int, job_id: str | None = None, force: bool = False
    ) -> dict[str, Any]:
        root = self.storage.get_root(root_id)
        if not root:
            if job_id:
                self.storage.update_job(job_id, status="failed", finished=True)
            return {"status": "missing_root"}

        root_path = Path(root["abs_path"]).resolve()
        ignore_patterns: list[str] = root["ignore_patterns"]
        if not root_path.exists():
            if job_id:
                self.storage.update_job(
                    job_id,
                    status="failed",
                    errors=[{"file": str(root_path), "error": "Directory not found"}],
                    finished=True,
                )
            return {"status": "not_found"}

        discovered: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root_path):
            rel_dir = os.path.relpath(dirpath, root_path)
            # Prune ignored directories in-place
            dirnames[:] = [
                d
                for d in dirnames
                if not is_ignored_path(
                    d if rel_dir == "." else os.path.join(rel_dir, d), ignore_patterns
                )
            ]
            for fn in filenames:
                rel_file = fn if rel_dir == "." else os.path.join(rel_dir, fn)
                if is_ignored_path(rel_file, ignore_patterns):
                    continue
                full = Path(dirpath) / fn
                mod, _ = classify_modality(full)
                if mod is not None:
                    discovered.append(full.resolve())

        if job_id:
            self.storage.update_job(job_id, total_files=len(discovered))
        self.events.publish(
            {"type": "scan_started", "root_id": root_id, "job_id": job_id, "total_files": len(discovered)}
        )

        # Prune files that no longer exist on disk
        existing_docs = self.storage.list_documents_for_root(root_id)
        seen_paths = {str(p) for p in discovered}
        deleted = 0
        for d in existing_docs:
            if d["abs_path"] not in seen_paths:
                self.storage.delete_document_by_path(d["abs_path"])
                deleted += 1

        processed = 0
        indexed = 0
        unchanged = 0
        failed = 0
        errors: list[dict[str, str]] = []
        changed_doc_ids: list[int] = []

        for file_path in discovered:
            rel_file = os.path.relpath(file_path, root_path)
            if job_id:
                self.storage.update_job(
                    job_id, processed_files=processed, current_file=rel_file
                )
            res = self.ingest_file_sync(
                root_id=root_id,
                root_path=root_path,
                file_path=file_path,
                force=force,
                check_stability=False,
                rebuild_graph=False,
            )
            processed += 1
            st = res.get("status")
            if st == "indexed":
                indexed += 1
                if res.get("doc_id"):
                    changed_doc_ids.append(int(res["doc_id"]))
            elif st == "unchanged":
                unchanged += 1
            elif st == "failed":
                failed += 1
                errors.append({"file": rel_file, "error": str(res.get("error", ""))})

            if job_id:
                self.storage.update_job(
                    job_id,
                    processed_files=processed,
                    failed_files=failed,
                    current_file=rel_file,
                    errors=errors,
                )
            self.events.publish(
                {
                    "type": "scan_progress",
                    "root_id": root_id,
                    "job_id": job_id,
                    "processed": processed,
                    "total": len(discovered),
                    "current_file": rel_file,
                }
            )

        # Incrementally rebuild graph edges only for changed docs (or full rebuild on force/deletes)
        if force or deleted > 0 or len(changed_doc_ids) >= max(20, len(discovered) // 2):
            if changed_doc_ids or deleted > 0:
                self.graph.rebuild_all_edges()
        elif changed_doc_ids:
            self.graph.rebuild_edges_incremental(changed_doc_ids)

        self.storage.embedding_reindex_required = False
        self.storage.update_root_scan_time(root_id)

        summary = {
            "status": "completed",
            "root_id": root_id,
            "total": len(discovered),
            "indexed": indexed,
            "unchanged": unchanged,
            "deleted": deleted,
            "failed": failed,
        }
        if job_id:
            self.storage.update_job(
                job_id,
                status="completed",
                processed_files=processed,
                failed_files=failed,
                current_file="",
                errors=errors,
                finished=True,
            )
        self.events.publish({"type": "scan_completed", "job_id": job_id, **summary})
        return summary
