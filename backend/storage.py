from __future__ import annotations

import json
import sqlite3
import struct
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import sqlite_vec

from backend.config import AppConfig


def serialize_f32(vec: np.ndarray | list[float]) -> bytes:
    arr = np.asarray(vec, dtype=np.float32)
    return arr.tobytes()


def deserialize_f32(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


@dataclass
class ChunkRecord:
    chunk_index: int
    chunk_type: str
    symbol_name: str | None
    raw_text: str
    tokenized_text: str
    chunk_hash: str
    start_line: int | None = None
    end_line: int | None = None
    page_num: int | None = None
    bbox_json: str | None = None
    token_count: int = 0
    entities: list[tuple[str, str, str, float, int]] | None = None
    # entity tuple: (entity_type, canonical_name, display_name, weight, scope_root_id)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS collections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
    color TEXT NOT NULL DEFAULT '#6366f1', smart_query TEXT,
    created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS collection_items (
    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    added_at INTEGER NOT NULL, PRIMARY KEY(collection_id, doc_id)
);
CREATE TABLE IF NOT EXISTS ask_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL, answer_md TEXT NOT NULL, citations_json TEXT NOT NULL,
    mode TEXT NOT NULL, model TEXT, created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS document_stars (
    doc_id INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    starred_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS document_tags (
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    tag TEXT NOT NULL, created_at INTEGER NOT NULL, PRIMARY KEY(doc_id, tag)
);
CREATE INDEX IF NOT EXISTS idx_doc_tags_tag ON document_tags(tag);
CREATE TABLE IF NOT EXISTS manual_edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    src_doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    dst_doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    note TEXT NOT NULL DEFAULT '', created_at INTEGER NOT NULL,
    UNIQUE(src_doc_id, dst_doc_id)
);

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS watched_roots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    abs_path TEXT NOT NULL UNIQUE,
    ignore_patterns TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    last_scan_at INTEGER
);

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    root_id INTEGER NOT NULL REFERENCES watched_roots(id) ON DELETE CASCADE,
    abs_path TEXT NOT NULL UNIQUE,
    rel_path TEXT NOT NULL,
    file_name TEXT NOT NULL,
    modality TEXT NOT NULL CHECK (modality IN ('code', 'markdown', 'pdf', 'image', 'office')),
    ext TEXT NOT NULL,
    language TEXT,
    file_size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    title TEXT,
    thumb_path TEXT,
    index_status TEXT NOT NULL DEFAULT 'pending',
    error_msg TEXT,
    created_at INTEGER,
    modified_at INTEGER NOT NULL,
    indexed_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_docs_modality_time ON documents(modality, modified_at DESC);
CREATE INDEX IF NOT EXISTS idx_docs_hash ON documents(content_hash);
CREATE INDEX IF NOT EXISTS idx_docs_root ON documents(root_id);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    chunk_type TEXT NOT NULL,
    symbol_name TEXT,
    raw_text TEXT NOT NULL,
    chunk_hash TEXT NOT NULL,
    start_line INTEGER,
    end_line INTEGER,
    page_num INTEGER,
    bbox_json TEXT,
    token_count INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id, chunk_index);
CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks(chunk_hash);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    doc_id UNINDEXED,
    modality UNINDEXED,
    modified_at UNINDEXED,
    file_name,
    symbol_name,
    tokenized_text,
    tokenize = 'unicode61'
);

CREATE TABLE IF NOT EXISTS ocr_cache (
    content_hash TEXT NOT NULL,
    ocr_version TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (content_hash, ocr_version)
);

CREATE TABLE IF NOT EXISTS embedding_cache (
    chunk_hash TEXT NOT NULL,
    model_id TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector_blob BLOB NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (chunk_hash, model_id, dim)
);

CREATE TABLE IF NOT EXISTS vision_cache (
    content_hash TEXT NOT NULL,
    vision_model TEXT NOT NULL,
    description TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (content_hash, vision_model)
);

CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    root_id INTEGER NOT NULL DEFAULT 0,
    entity_type TEXT NOT NULL,
    canonical_name TEXT NOT NULL,
    display_name TEXT NOT NULL,
    UNIQUE(root_id, entity_type, canonical_name)
);
CREATE INDEX IF NOT EXISTS idx_entities_lookup ON entities(entity_type, canonical_name);

CREATE TABLE IF NOT EXISTS chunk_entities (
    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    entity_id INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    weight REAL NOT NULL DEFAULT 1.0,
    PRIMARY KEY (chunk_id, entity_id)
);
CREATE INDEX IF NOT EXISTS idx_chunk_entities_ent ON chunk_entities(entity_id);

CREATE TABLE IF NOT EXISTS edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    src_doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    dst_doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    relation TEXT NOT NULL,
    weight REAL NOT NULL,
    evidence TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    UNIQUE(src_doc_id, dst_doc_id, relation)
);
CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_doc_id, weight DESC);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_doc_id, weight DESC);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    root_id INTEGER,
    status TEXT NOT NULL,
    total_files INTEGER NOT NULL DEFAULT 0,
    processed_files INTEGER NOT NULL DEFAULT 0,
    failed_files INTEGER NOT NULL DEFAULT 0,
    current_file TEXT,
    error_log_json TEXT NOT NULL DEFAULT '[]',
    started_at INTEGER NOT NULL,
    finished_at INTEGER
);
"""


class Storage:
    """Single-file SQLite storage (WAL + FTS5 + sqlite-vec + versioned caches + graph)."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.config.ensure_dirs()
        self._write_lock = threading.RLock()
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._conn_list_lock = threading.Lock()
        self.vec_metadata_filter_supported = False
        self.embedding_reindex_required = False
        self._init_db()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.config.db_path),
            timeout=30.0,
            check_same_thread=False,
            isolation_level=None,  # explicit transaction control
        )
        conn.row_factory = sqlite3.Row
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        with self._conn_list_lock:
            self._connections.append(conn)
        return conn

    def read_conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._open_connection()
            self._local.conn = conn
        return conn

    @contextmanager
    def write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self.read_conn()
            conn.execute("BEGIN IMMEDIATE;")
            try:
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise

    def close(self) -> None:
        with self._conn_list_lock:
            for conn in self._connections:
                try:
                    conn.close()
                except Exception:
                    pass
            self._connections.clear()
        self._local = threading.local()

    def _init_db(self) -> None:
        with self._write_lock:
            conn = self.read_conn()
            conn.executescript(SCHEMA_SQL)
            self._migrate_documents_modality_check(conn)
        with self.write_tx() as conn:
            self._ensure_vec_table(conn)
            self._sync_meta(conn)
        self.vec_metadata_filter_supported = self._probe_vec_metadata_filtering()

    def _migrate_documents_modality_check(self, conn: sqlite3.Connection) -> None:
        """Idempotently migrate v1 documents CHECK constraint to allow 'office' modality."""
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'documents'"
        ).fetchone()
        if not row or "'office'" in str(row["sql"]):
            return
        conn.execute("PRAGMA foreign_keys=OFF;")
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                CREATE TABLE documents_v2 (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    root_id INTEGER NOT NULL REFERENCES watched_roots(id) ON DELETE CASCADE,
                    abs_path TEXT NOT NULL UNIQUE,
                    rel_path TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    modality TEXT NOT NULL CHECK (modality IN ('code', 'markdown', 'pdf', 'image', 'office')),
                    ext TEXT NOT NULL,
                    language TEXT,
                    file_size INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    title TEXT,
                    thumb_path TEXT,
                    index_status TEXT NOT NULL DEFAULT 'pending',
                    error_msg TEXT,
                    created_at INTEGER,
                    modified_at INTEGER NOT NULL,
                    indexed_at INTEGER NOT NULL
                )
                """
            )
            conn.execute("INSERT INTO documents_v2 SELECT * FROM documents;")
            conn.execute("DROP TABLE documents;")
            conn.execute("ALTER TABLE documents_v2 RENAME TO documents;")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_docs_modality_time ON documents(modality, modified_at DESC);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_docs_hash ON documents(content_hash);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_docs_root ON documents(root_id);"
            )
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.execute("PRAGMA foreign_keys=ON;")

    def _ensure_vec_table(self, conn: sqlite3.Connection) -> None:
        dim = self.config.embedding_dim
        existing_dim_row = conn.execute(
            "SELECT value FROM meta WHERE key = 'embedding_dim'"
        ).fetchone()
        existing_model_row = conn.execute(
            "SELECT value FROM meta WHERE key = 'embedding_model'"
        ).fetchone()

        existing_chunker_row = conn.execute(
            "SELECT value FROM meta WHERE key = 'chunker_version'"
        ).fetchone()

        dim_changed = existing_dim_row is not None and int(existing_dim_row["value"]) != dim
        model_changed = (
            existing_model_row is not None
            and existing_model_row["value"] != self.config.embedding_model
        )
        chunker_changed = (
            existing_chunker_row is not None
            and existing_chunker_row["value"] != self.config.chunker_version
        )

        if dim_changed or model_changed:
            conn.execute("DROP TABLE IF EXISTS chunks_vec;")
            self.embedding_reindex_required = True
        elif chunker_changed:
            self.embedding_reindex_required = True

        conn.execute(
            f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
                chunk_id INTEGER PRIMARY KEY,
                modality TEXT,
                modified_at INTEGER,
                embedding float[{dim}] distance_metric=cosine
            );
            """
        )

    def _sync_meta(self, conn: sqlite3.Connection) -> None:
        pairs = {
            "embedding_model": self.config.embedding_model,
            "embedding_dim": str(self.config.embedding_dim),
            "ocr_version": self.config.ocr_version,
            "chunker_version": self.config.chunker_version,
            "schema_version": "4",
        }
        for k, v in pairs.items():
            conn.execute(
                "INSERT INTO meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (k, v),
            )

    def _probe_vec_metadata_filtering(self) -> bool:
        """Probe sqlite-vec support for metadata column filtering inside KNN queries."""
        try:
            probe = sqlite3.connect(":memory:")
            probe.enable_load_extension(True)
            sqlite_vec.load(probe)
            probe.enable_load_extension(False)
            probe.execute(
                "CREATE VIRTUAL TABLE _probe_vec USING vec0("
                "chunk_id INTEGER PRIMARY KEY, modality TEXT, modified_at INTEGER, "
                "embedding float[4] distance_metric=cosine)"
            )
            vec = serialize_f32([1.0, 0.0, 0.0, 0.0])
            probe.execute(
                "INSERT INTO _probe_vec(chunk_id, modality, modified_at, embedding) "
                "VALUES (1, 'image', 1000, ?)",
                (vec,),
            )
            rows = probe.execute(
                "SELECT chunk_id, distance FROM _probe_vec "
                "WHERE embedding MATCH ? AND k = 3 AND modality = 'image' AND modified_at >= 500",
                (vec,),
            ).fetchall()
            probe.close()
            return len(rows) == 1 and rows[0][0] == 1
        except Exception:
            return False

    # ── Watched Roots ────────────────────────────────────────────────────────

    def upsert_root(
        self, abs_path: str, ignore_patterns: list[str] | None = None
    ) -> dict[str, Any]:
        resolved = str(Path(abs_path).expanduser().resolve())
        patterns = ignore_patterns if ignore_patterns is not None else list(self.config.default_ignore_patterns)
        with self.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO watched_roots(abs_path, ignore_patterns, enabled)
                VALUES (?, ?, 1)
                ON CONFLICT(abs_path) DO UPDATE SET
                    ignore_patterns = excluded.ignore_patterns,
                    enabled = 1
                """,
                (resolved, json.dumps(patterns, ensure_ascii=False)),
            )
            row = conn.execute(
                "SELECT * FROM watched_roots WHERE abs_path = ?", (resolved,)
            ).fetchone()
        return self._row_to_root(row)

    def list_roots(self) -> list[dict[str, Any]]:
        rows = self.read_conn().execute(
            "SELECT * FROM watched_roots ORDER BY id ASC"
        ).fetchall()
        return [self._row_to_root(r) for r in rows]

    def get_root(self, root_id: int) -> dict[str, Any] | None:
        row = self.read_conn().execute(
            "SELECT * FROM watched_roots WHERE id = ?", (root_id,)
        ).fetchone()
        return self._row_to_root(row) if row else None

    def delete_root(self, root_id: int) -> bool:
        with self.write_tx() as conn:
            doc_ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM documents WHERE root_id = ?", (root_id,)
                ).fetchall()
            ]
            for did in doc_ids:
                self._delete_doc_virtual_rows(conn, did)
            cur = conn.execute("DELETE FROM watched_roots WHERE id = ?", (root_id,))
            return cur.rowcount > 0

    def update_root_scan_time(self, root_id: int) -> None:
        with self.write_tx() as conn:
            conn.execute(
                "UPDATE watched_roots SET last_scan_at = ? WHERE id = ?",
                (int(time.time()), root_id),
            )

    @staticmethod
    def _row_to_root(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "abs_path": row["abs_path"],
            "ignore_patterns": json.loads(row["ignore_patterns"]),
            "enabled": bool(row["enabled"]),
            "last_scan_at": row["last_scan_at"],
        }

    # ── Versioned Caches (OCR & Embedding) ───────────────────────────────────

    def get_ocr_cache(self, content_hash: str) -> dict[str, Any] | None:
        row = self.read_conn().execute(
            "SELECT payload_json FROM ocr_cache WHERE content_hash = ? AND ocr_version = ?",
            (content_hash, self.config.ocr_version),
        ).fetchone()
        if not row:
            return None
        return json.loads(row["payload_json"])

    def put_ocr_cache(self, content_hash: str, payload: dict[str, Any]) -> None:
        with self.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO ocr_cache(content_hash, ocr_version, payload_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(content_hash, ocr_version) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    content_hash,
                    self.config.ocr_version,
                    json.dumps(payload, ensure_ascii=False),
                    int(time.time()),
                ),
            )

    def get_vision_cache(self, content_hash: str, vision_model: str) -> str | None:
        row = self.read_conn().execute(
            "SELECT description FROM vision_cache WHERE content_hash = ? AND vision_model = ?",
            (content_hash, vision_model),
        ).fetchone()
        return str(row["description"]) if row else None

    def put_vision_cache(self, content_hash: str, vision_model: str, description: str) -> None:
        with self.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO vision_cache(content_hash, vision_model, description, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(content_hash, vision_model) DO UPDATE SET
                    description = excluded.description,
                    updated_at = excluded.updated_at
                """,
                (content_hash, vision_model, description, int(time.time())),
            )

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self.read_conn().execute(
            "SELECT value FROM meta WHERE key = ?", (key,)
        ).fetchone()
        return str(row["value"]) if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self.write_tx() as conn:
            conn.execute(
                "INSERT INTO meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def get_embedding_cache_batch(
        self, chunk_hashes: list[str]
    ) -> dict[str, np.ndarray]:
        if not chunk_hashes:
            return {}
        unique = list(dict.fromkeys(chunk_hashes))
        placeholders = ",".join("?" for _ in unique)
        rows = self.read_conn().execute(
            f"""
            SELECT chunk_hash, vector_blob FROM embedding_cache
            WHERE model_id = ? AND dim = ? AND chunk_hash IN ({placeholders})
            """,
            [self.config.embedding_model, self.config.embedding_dim, *unique],
        ).fetchall()
        return {r["chunk_hash"]: deserialize_f32(r["vector_blob"]) for r in rows}

    def put_embedding_cache_batch(
        self, items: list[tuple[str, np.ndarray]]
    ) -> None:
        if not items:
            return
        now = int(time.time())
        with self.write_tx() as conn:
            conn.executemany(
                """
                INSERT INTO embedding_cache(chunk_hash, model_id, dim, vector_blob, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(chunk_hash, model_id, dim) DO UPDATE SET
                    vector_blob = excluded.vector_blob,
                    updated_at = excluded.updated_at
                """,
                [
                    (
                        h,
                        self.config.embedding_model,
                        self.config.embedding_dim,
                        serialize_f32(vec),
                        now,
                    )
                    for h, vec in items
                ],
            )

    # ── Document Lifecycle & Atomic Commit ───────────────────────────────────

    def get_document_by_path(self, abs_path: str) -> dict[str, Any] | None:
        row = self.read_conn().execute(
            "SELECT * FROM documents WHERE abs_path = ?", (abs_path,)
        ).fetchone()
        return dict(row) if row else None

    def get_document_by_id(self, doc_id: int) -> dict[str, Any] | None:
        row = self.read_conn().execute(
            "SELECT * FROM documents WHERE id = ?", (doc_id,)
        ).fetchone()
        return dict(row) if row else None

    def list_documents_for_root(self, root_id: int) -> list[dict[str, Any]]:
        rows = self.read_conn().execute(
            "SELECT * FROM documents WHERE root_id = ?", (root_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def upsert_document_state(
        self,
        *,
        root_id: int,
        abs_path: str,
        rel_path: str,
        file_name: str,
        modality: str,
        ext: str,
        language: str | None,
        file_size: int,
        mtime_ns: int,
        content_hash: str,
        title: str,
        created_at: int | None,
        modified_at: int,
        index_status: str,
        thumb_path: str | None = None,
        error_msg: str | None = None,
    ) -> int:
        now = int(time.time())
        with self.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO documents(
                    root_id, abs_path, rel_path, file_name, modality, ext, language,
                    file_size, mtime_ns, content_hash, title, thumb_path,
                    index_status, error_msg, created_at, modified_at, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(abs_path) DO UPDATE SET
                    root_id = excluded.root_id,
                    rel_path = excluded.rel_path,
                    file_name = excluded.file_name,
                    modality = excluded.modality,
                    ext = excluded.ext,
                    language = excluded.language,
                    file_size = excluded.file_size,
                    mtime_ns = excluded.mtime_ns,
                    content_hash = excluded.content_hash,
                    title = excluded.title,
                    thumb_path = COALESCE(excluded.thumb_path, documents.thumb_path),
                    index_status = excluded.index_status,
                    error_msg = excluded.error_msg,
                    created_at = excluded.created_at,
                    modified_at = excluded.modified_at,
                    indexed_at = excluded.indexed_at
                """,
                (
                    root_id,
                    abs_path,
                    rel_path,
                    file_name,
                    modality,
                    ext,
                    language,
                    file_size,
                    mtime_ns,
                    content_hash,
                    title,
                    thumb_path,
                    index_status,
                    error_msg,
                    created_at,
                    modified_at,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT id FROM documents WHERE abs_path = ?", (abs_path,)
            ).fetchone()
            return int(row["id"])

    def update_document_status(
        self, doc_id: int, status: str, error_msg: str | None = None
    ) -> None:
        with self.write_tx() as conn:
            conn.execute(
                "UPDATE documents SET index_status = ?, error_msg = ?, indexed_at = ? WHERE id = ?",
                (status, error_msg, int(time.time()), doc_id),
            )

    def commit_document_chunks(
        self,
        *,
        doc_id: int,
        modality: str,
        modified_at: int,
        file_name: str,
        title: str | None,
        thumb_path: str | None,
        chunks: list[ChunkRecord],
        embeddings: list[np.ndarray],
    ) -> list[int]:
        """Atomically swap a document's chunks, FTS, vectors, and entities.

        Old indexed rows stay searchable until this single transaction commits.
        """
        assert len(chunks) == len(embeddings)
        now = int(time.time())
        chunk_ids: list[int] = []
        with self.write_tx() as conn:
            self._delete_doc_virtual_rows(conn, doc_id)
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))

            for rec, vec in zip(chunks, embeddings):
                cur = conn.execute(
                    """
                    INSERT INTO chunks(
                        doc_id, chunk_index, chunk_type, symbol_name, raw_text,
                        chunk_hash, start_line, end_line, page_num, bbox_json, token_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        rec.chunk_index,
                        rec.chunk_type,
                        rec.symbol_name,
                        rec.raw_text,
                        rec.chunk_hash,
                        rec.start_line,
                        rec.end_line,
                        rec.page_num,
                        rec.bbox_json,
                        rec.token_count,
                    ),
                )
                cid = int(cur.lastrowid)
                chunk_ids.append(cid)

                conn.execute(
                    """
                    INSERT INTO chunks_fts(
                        chunk_id, doc_id, modality, modified_at,
                        file_name, symbol_name, tokenized_text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        doc_id,
                        modality,
                        modified_at,
                        file_name,
                        rec.symbol_name or "",
                        rec.tokenized_text,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO chunks_vec(chunk_id, modality, modified_at, embedding)
                    VALUES (?, ?, ?, ?)
                    """,
                    (cid, modality, modified_at, serialize_f32(vec)),
                )

                if rec.entities:
                    for etype, cname, dname, weight, scope_root in rec.entities:
                        conn.execute(
                            """
                            INSERT INTO entities(root_id, entity_type, canonical_name, display_name)
                            VALUES (?, ?, ?, ?)
                            ON CONFLICT(root_id, entity_type, canonical_name) DO UPDATE SET
                                display_name = excluded.display_name
                            """,
                            (scope_root, etype, cname, dname),
                        )
                        erow = conn.execute(
                            "SELECT id FROM entities WHERE root_id = ? AND entity_type = ? AND canonical_name = ?",
                            (scope_root, etype, cname),
                        ).fetchone()
                        conn.execute(
                            """
                            INSERT INTO chunk_entities(chunk_id, entity_id, weight)
                            VALUES (?, ?, ?)
                            ON CONFLICT(chunk_id, entity_id) DO UPDATE SET
                                weight = MAX(chunk_entities.weight, excluded.weight)
                            """,
                            (cid, int(erow["id"]), weight),
                        )

            conn.execute(
                """
                UPDATE documents
                SET title = COALESCE(?, title),
                    thumb_path = COALESCE(?, thumb_path),
                    index_status = 'ready',
                    error_msg = NULL,
                    indexed_at = ?
                WHERE id = ?
                """,
                (title, thumb_path, now, doc_id),
            )
        return chunk_ids

    def delete_document_by_path(self, abs_path: str) -> int | None:
        with self.write_tx() as conn:
            row = conn.execute(
                "SELECT id FROM documents WHERE abs_path = ?", (abs_path,)
            ).fetchone()
            if not row:
                return None
            doc_id = int(row["id"])
            self._delete_doc_virtual_rows(conn, doc_id)
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            return doc_id

    @staticmethod
    def _delete_doc_virtual_rows(conn: sqlite3.Connection, doc_id: int) -> None:
        cids = [
            int(r["id"])
            for r in conn.execute(
                "SELECT id FROM chunks WHERE doc_id = ?", (doc_id,)
            ).fetchall()
        ]
        conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
        if cids:
            placeholders = ",".join("?" for _ in cids)
            conn.execute(
                f"DELETE FROM chunks_vec WHERE chunk_id IN ({placeholders})", cids
            )

    # ── Jobs ─────────────────────────────────────────────────────────────────

    def create_job(self, job_id: str, root_id: int | None, total_files: int = 0) -> None:
        with self.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO jobs(id, root_id, status, total_files, started_at)
                VALUES (?, ?, 'running', ?, ?)
                """,
                (job_id, root_id, total_files, int(time.time())),
            )

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        total_files: int | None = None,
        processed_files: int | None = None,
        failed_files: int | None = None,
        current_file: str | None = None,
        errors: list[dict[str, str]] | None = None,
        finished: bool = False,
    ) -> None:
        sets: list[str] = []
        vals: list[Any] = []
        if status is not None:
            sets.append("status = ?")
            vals.append(status)
        if total_files is not None:
            sets.append("total_files = ?")
            vals.append(total_files)
        if processed_files is not None:
            sets.append("processed_files = ?")
            vals.append(processed_files)
        if failed_files is not None:
            sets.append("failed_files = ?")
            vals.append(failed_files)
        if current_file is not None:
            sets.append("current_file = ?")
            vals.append(current_file)
        if errors is not None:
            sets.append("error_log_json = ?")
            vals.append(json.dumps(errors, ensure_ascii=False))
        if finished:
            sets.append("finished_at = ?")
            vals.append(int(time.time()))
        if not sets:
            return
        vals.append(job_id)
        with self.write_tx() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", vals)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        row = self.read_conn().execute(
            "SELECT * FROM jobs WHERE id = ?", (job_id,)
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["errors"] = json.loads(d.pop("error_log_json"))
        return d

    def get_stats(self) -> dict[str, Any]:
        conn = self.read_conn()
        by_mod = {
            r["modality"]: r["cnt"]
            for r in conn.execute(
                "SELECT modality, COUNT(*) AS cnt FROM documents WHERE index_status = 'ready' GROUP BY modality"
            ).fetchall()
        }
        total_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        total_edges = conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        failed_docs = conn.execute(
            "SELECT COUNT(*) FROM documents WHERE index_status = 'failed'"
        ).fetchone()[0]
        return {
            "documents_by_modality": by_mod,
            "total_documents": sum(by_mod.values()),
            "total_chunks": int(total_chunks),
            "total_edges": int(total_edges),
            "failed_documents": int(failed_docs),
        }

    def list_failed_documents(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.read_conn().execute(
            """
            SELECT id, root_id, file_name, rel_path, abs_path, modality, error_msg, modified_at, indexed_at
            FROM documents
            WHERE index_status = 'failed'
            ORDER BY indexed_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def reconfigure_embedding_model(self, model_id: str) -> bool:
        """Switch active embedding model, recreate chunks_vec if dim/model changed, and mark reindex."""
        changed = self.config.embedding_model != model_id
        self.config.embedding_model = model_id
        with self.write_tx() as conn:
            self._ensure_vec_table(conn)
            self._sync_meta(conn)
        return changed or self.embedding_reindex_required

    def set_document_star(self, doc_id: int, starred: bool) -> bool:
        with self.write_tx() as conn:
            if starred:
                conn.execute("INSERT OR IGNORE INTO document_stars VALUES (?, ?)",
                             (doc_id, int(time.time())))
            else:
                conn.execute("DELETE FROM document_stars WHERE doc_id=?", (doc_id,))
        return starred

    def get_starred_doc_ids(self) -> set[int]:
        return {r[0] for r in self.read_conn().execute("SELECT doc_id FROM document_stars")}

    def get_document_tags(self, doc_id: int) -> list[str]:
        return self.get_tags_batch([doc_id])[doc_id]

    def get_tags_batch(self, doc_ids: list[int]) -> dict[int, list[str]]:
        tags = {did: [] for did in doc_ids}
        if tags:
            marks = ",".join("?" for _ in tags)
            for did, tag in self.read_conn().execute(
                f"SELECT doc_id, tag FROM document_tags WHERE doc_id IN ({marks}) ORDER BY rowid",
                list(tags),
            ):
                tags[did].append(tag)
        return tags

    def set_document_tags(self, doc_id: int, tags: list[str]) -> list[str]:
        cleaned = [t.strip().lstrip("#").strip() for t in tags]
        unique = list(dict.fromkeys(filter(None, cleaned)))[:16]
        now = int(time.time())
        with self.write_tx() as conn:
            conn.execute("DELETE FROM document_tags WHERE doc_id=?", (doc_id,))
            conn.executemany("INSERT INTO document_tags VALUES (?, ?, ?)",
                             [(doc_id, tag, now) for tag in unique])
        return unique

    def list_all_tags(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.read_conn().execute(
            "SELECT tag, COUNT(*) AS count FROM document_tags GROUP BY tag ORDER BY count DESC, tag"
        )]

    def add_manual_edge(self, doc_a: int, doc_b: int, note: str = "") -> dict[str, Any]:
        if doc_a == doc_b:
            raise ValueError("Cannot link a document to itself")
        pair = sorted((doc_a, doc_b))
        with self.write_tx() as conn:
            conn.execute(
                "INSERT INTO manual_edges(src_doc_id,dst_doc_id,note,created_at) VALUES (?,?,?,?) "
                "ON CONFLICT(src_doc_id,dst_doc_id) DO UPDATE SET note=excluded.note",
                (*pair, note, int(time.time())),
            )
            return dict(conn.execute(
                "SELECT * FROM manual_edges WHERE src_doc_id=? AND dst_doc_id=?", pair
            ).fetchone())

    def delete_manual_edge(self, doc_a: int, doc_b: int) -> bool:
        with self.write_tx() as conn:
            return conn.execute(
                "DELETE FROM manual_edges WHERE src_doc_id=? AND dst_doc_id=?", sorted((doc_a, doc_b))
            ).rowcount > 0

    def list_manual_edges(self, doc_id: int | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM manual_edges"
        if doc_id is not None:
            sql += " WHERE src_doc_id=? OR dst_doc_id=?"
        return [dict(r) for r in self.read_conn().execute(
            sql, () if doc_id is None else (doc_id, doc_id)
        )]

    def list_all_ready_documents(self, limit: int = 300) -> list[dict[str, Any]]:
        return self.filtered_documents(limit)

    def filtered_documents(self, limit, modality=None, tag=None, starred_only=False):
        conditions = ["index_status='ready'"]
        args = []
        if modality:
            conditions.append("modality=?")
            args.append(modality)
        if tag is not None:
            conditions.append("id IN (SELECT doc_id FROM document_tags WHERE tag=?)")
            args.append(tag.strip().lstrip("#").strip())
        if starred_only:
            conditions.append("id IN (SELECT doc_id FROM document_stars)")
        docs = [dict(r) for r in self.read_conn().execute(
            "SELECT id,file_name,rel_path,abs_path,modality,language,title,modified_at "
            "FROM documents WHERE " + " AND ".join(conditions) +
            " ORDER BY modified_at DESC,id LIMIT ?", [*args, max(0, limit)]
        )]
        stars = self.get_starred_doc_ids()
        tags = self.get_tags_batch([d["id"] for d in docs])
        for d in docs:
            d.update(starred=d["id"] in stars, tags=tags[d["id"]])
        return docs

    def list_collections(self) -> list[dict[str, Any]]:
        rows = self.read_conn().execute("""
            SELECT c.*, i.doc_id FROM collections c
            LEFT JOIN collection_items i ON i.collection_id=c.id
            ORDER BY c.updated_at DESC,c.id DESC,i.added_at,i.rowid
        """)
        groups = {}
        for row in rows:
            data = dict(row)
            did = data.pop("doc_id")
            group = groups.setdefault(data["id"], dict(data, doc_ids=[], item_count=0))
            if did is not None:
                group["doc_ids"].append(did)
                group["item_count"] += 1
        return list(groups.values())

    def create_collection(self, name: str, description: str = "", color: str = "#6366f1",
                          smart_query: str | None = None) -> dict[str, Any]:
        if not name.strip():
            raise ValueError("合集名称不能为空")
        now = int(time.time())
        with self.write_tx() as conn:
            cid = conn.execute(
                "INSERT INTO collections(name,description,color,smart_query,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?)", (name.strip(), description, color, smart_query, now, now)
            ).lastrowid
            row = conn.execute("SELECT * FROM collections WHERE id=?", (cid,)).fetchone()
            return dict(row, item_count=0, doc_ids=[])

    def delete_collection(self, collection_id: int) -> bool:
        with self.write_tx() as conn:
            return conn.execute("DELETE FROM collections WHERE id=?", (collection_id,)).rowcount > 0

    def _change_item(self, collection_id: int, doc_id: int, add: bool) -> bool:
        now = int(time.time())
        with self.write_tx() as conn:
            if add:
                cursor = conn.execute(
                    "INSERT OR IGNORE INTO collection_items(collection_id,doc_id,added_at) "
                    "SELECT c.id,d.id,? FROM collections c,documents d WHERE c.id=? AND d.id=?",
                    (now, collection_id, doc_id))
            else:
                cursor = conn.execute(
                    "DELETE FROM collection_items WHERE collection_id=? AND doc_id=?",
                    (collection_id, doc_id))
            if not cursor.rowcount:
                return False
            conn.execute("UPDATE collections SET updated_at=? WHERE id=?", (now, collection_id))
            return True

    def add_collection_item(self, collection_id: int, doc_id: int) -> bool:
        return self._change_item(collection_id, doc_id, True)

    def remove_collection_item(self, collection_id: int, doc_id: int) -> bool:
        return self._change_item(collection_id, doc_id, False)

    def get_collection_detail(self, collection_id: int) -> dict[str, Any] | None:
        conn = self.read_conn()
        row = conn.execute("SELECT * FROM collections WHERE id=?", (collection_id,)).fetchone()
        if not row:
            return None
        docs = [dict(r) for r in conn.execute(
            "SELECT d.*,i.added_at FROM collection_items i JOIN documents d ON d.id=i.doc_id "
            "WHERE i.collection_id=? ORDER BY i.added_at,i.rowid", (collection_id,))]
        ids = [d["id"] for d in docs]
        tags = self.get_tags_batch(ids)
        stars = self.get_starred_doc_ids()
        for doc in docs:
            doc.update(tags=tags[doc["id"]], starred=doc["id"] in stars)
        return dict(row, documents=docs, doc_ids=ids, item_count=len(ids))

    def export_collection_markdown(self, collection_id: int) -> str | None:
        from backend.graph import LightweightGraphBuilder

        group = self.get_collection_detail(collection_id)
        if not group:
            return None
        lines = [f"# {group['name']}", ""]
        if group["description"]:
            lines.extend([group["description"], ""])
        docs = group["documents"]
        links = LightweightGraphBuilder(self).get_neighbors_batch(group["doc_ids"], limit_per_doc=10)
        lines.extend(["## 目录", ""])
        for n, d in enumerate(docs, 1):
            lines.append(f"{n}. [{d['title'] or d['file_name']}](#doc-{d['id']})")
        for d in docs:
            did = d["id"]
            lines.extend(["", f'<a id="doc-{did}"></a>', f"## {d['title'] or d['file_name']}", "",
                          f"- 路径：`{d['rel_path']}`", f"- 标签：{'、'.join(d['tags']) or '无'}", ""])
            for (excerpt,) in self.read_conn().execute(
                "SELECT substr(raw_text,1,360) FROM chunks WHERE doc_id=? AND trim(raw_text)!='' "
                "ORDER BY chunk_index LIMIT 3", (did,)):
                lines.extend(["> " + excerpt.strip().replace("\n", "\n> "), ""])
            if links.get(did):
                lines.extend(["### 相关文档", ""])
                for edge in links[did]:
                    lines.append(f"- {edge['file_name']}（{edge['relation']}） {edge['evidence'] or ''}")
        return "\n".join(lines).rstrip() + "\n"

    def save_ask_history(self, question: str, answer_md: str, citations: list[dict[str, Any]],
                         mode: str, model: str | None = None) -> dict[str, Any]:
        now = int(time.time())
        with self.write_tx() as conn:
            hid = conn.execute(
                "INSERT INTO ask_history(question,answer_md,citations_json,mode,model,created_at) "
                "VALUES(?,?,?,?,?,?)",
                (question, answer_md, json.dumps(citations, ensure_ascii=False), mode, model, now)
            ).lastrowid
        return dict(id=hid, question=question, answer_md=answer_md, citations=citations,
                    mode=mode, model=model, created_at=now)

    def list_ask_history(self, limit: int = 30) -> list[dict[str, Any]]:
        history = [dict(r) for r in self.read_conn().execute(
            "SELECT * FROM ask_history ORDER BY created_at DESC,id DESC LIMIT ?", (max(0, limit),))]
        for entry in history:
            entry["citations"] = json.loads(entry.pop("citations_json"))
        return history

    def delete_ask_history(self, history_id: int) -> bool:
        with self.write_tx() as conn:
            return conn.execute("DELETE FROM ask_history WHERE id=?", (history_id,)).rowcount > 0
