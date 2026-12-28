from __future__ import annotations

import os
import threading
from pathlib import Path

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from backend.config import AppConfig, classify_modality
from backend.ingest.pipeline import IngestionPipeline, is_ignored_path
from backend.storage import Storage


class _DebouncedRootHandler(FileSystemEventHandler):
    def __init__(
        self,
        *,
        root_id: int,
        root_path: Path,
        ignore_patterns: list[str],
        debounce_sec: float,
        pipeline: IngestionPipeline,
    ) -> None:
        super().__init__()
        self.root_id = root_id
        self.root_path = root_path
        self.ignore_patterns = ignore_patterns
        self.debounce_sec = debounce_sec
        self.pipeline = pipeline
        self._lock = threading.Lock()
        self._timers: dict[str, threading.Timer] = {}

    def _schedule(self, abs_path: str, is_delete: bool) -> None:
        p = Path(abs_path)
        try:
            rel = os.path.relpath(p, self.root_path)
        except ValueError:
            return
        if rel.startswith("..") or is_ignored_path(rel, self.ignore_patterns):
            return
        mod, _ = classify_modality(p)
        if mod is None:
            return

        def fire() -> None:
            with self._lock:
                self._timers.pop(abs_path, None)
            if is_delete or not p.exists():
                self.pipeline.enqueue_file_delete(str(p.resolve()))
            else:
                self.pipeline.enqueue_file_upsert(
                    self.root_id, str(self.root_path), str(p.resolve())
                )

        with self._lock:
            prev = self._timers.get(abs_path)
            if prev is not None:
                prev.cancel()
            t = threading.Timer(self.debounce_sec, fire)
            t.daemon = True
            self._timers[abs_path] = t
            t.start()

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._schedule(str(event.src_path), is_delete=False)

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._schedule(str(event.src_path), is_delete=False)

    def on_deleted(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._schedule(str(event.src_path), is_delete=True)

    def on_moved(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._schedule(str(event.src_path), is_delete=True)
            if getattr(event, "dest_path", None):
                self._schedule(str(event.dest_path), is_delete=False)

    def cancel_all(self) -> None:
        with self._lock:
            for t in self._timers.values():
                t.cancel()
            self._timers.clear()


class DirectoryWatcher:
    """Lightweight debounced watchdog manager shared with the single-writer queue."""

    def __init__(
        self, config: AppConfig, storage: Storage, pipeline: IngestionPipeline
    ) -> None:
        self.config = config
        self.storage = storage
        self.pipeline = pipeline
        self._lock = threading.Lock()
        self._observer: Observer | None = None
        self._handlers: dict[int, tuple[_DebouncedRootHandler, object]] = {}

    def start(self, catch_up_scan: bool = True) -> None:
        with self._lock:
            if self._observer is not None:
                return
            self._observer = Observer()
            self._observer.start()
        self.sync_roots(trigger_scan=catch_up_scan)

    def sync_roots(self, trigger_scan: bool = False) -> None:
        roots = [r for r in self.storage.list_roots() if r["enabled"]]
        active_ids = {int(r["id"]) for r in roots}

        with self._lock:
            if self._observer is None:
                return
            # Unschedule removed roots
            for rid in list(self._handlers.keys()):
                if rid not in active_ids:
                    handler, watch = self._handlers.pop(rid)
                    handler.cancel_all()
                    try:
                        self._observer.unschedule(watch)
                    except Exception:
                        pass

            # Schedule newly added roots
            for r in roots:
                rid = int(r["id"])
                rpath = Path(r["abs_path"])
                if rid in self._handlers or not rpath.exists():
                    continue
                handler = _DebouncedRootHandler(
                    root_id=rid,
                    root_path=rpath,
                    ignore_patterns=r["ignore_patterns"],
                    debounce_sec=self.config.watch_debounce_sec,
                    pipeline=self.pipeline,
                )
                watch = self._observer.schedule(handler, str(rpath), recursive=True)
                self._handlers[rid] = (handler, watch)
                if trigger_scan:
                    self.pipeline.enqueue_root_scan(rid)

    def stop(self) -> None:
        with self._lock:
            for handler, _watch in self._handlers.values():
                handler.cancel_all()
            self._handlers.clear()
            if self._observer is not None:
                self._observer.stop()
                self._observer.join(timeout=3.0)
                self._observer = None
