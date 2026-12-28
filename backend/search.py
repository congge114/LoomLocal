from __future__ import annotations

import calendar
import json
import datetime as dt
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.embedding import LocalEmbeddingEngine
from backend.graph import LightweightGraphBuilder
from backend.storage import Storage, deserialize_f32, serialize_f32
from backend.tokenizer import build_snippet, compute_highlight_spans, extract_query_terms

RRF_K = 60


@dataclass
class ParsedIntent:
    clean_query: str
    inferred_modalities: list[str]
    time_from: int | None
    time_to: int | None
    time_label: str | None


def _month_bounds(year: int, month: int) -> tuple[int, int]:
    start = dt.datetime(year, month, 1, 0, 0, 0)
    last_day = calendar.monthrange(year, month)[1]
    end = dt.datetime(year, month, last_day, 23, 59, 59)
    return int(start.timestamp()), int(end.timestamp())


def parse_query_intent(query: str, now: dt.datetime | None = None) -> ParsedIntent:
    """Zero-latency rule-based intent parser for time & modality hints."""
    ref = now or dt.datetime.now()
    q = query.strip()
    time_from: int | None = None
    time_to: int | None = None
    time_label: str | None = None
    modalities: list[str] = []

    # 1. Time expressions
    if any(k in q for k in ("上个月", "上月", "last month")):
        y, m = (ref.year - 1, 12) if ref.month == 1 else (ref.year, ref.month - 1)
        # Widen slightly (+/- 4 days) so ~30-day rolling queries don't miss boundary files
        s, e = _month_bounds(y, m)
        time_from = min(s, int((ref - dt.timedelta(days=45)).timestamp()))
        time_to = max(e, int((ref - dt.timedelta(days=15)).timestamp()))
        time_label = "上个月"
    elif any(k in q for k in ("这个月", "本月", "this month")):
        time_from, time_to = _month_bounds(ref.year, ref.month)
        time_label = "本月"
    elif any(k in q for k in ("上周", "上星期", "last week")):
        time_from = int((ref - dt.timedelta(days=14)).timestamp())
        time_to = int((ref - dt.timedelta(days=5)).timestamp())
        time_label = "上周"
    elif any(k in q for k in ("最近一周", "这周", "本周", "最近7天", "past week")):
        time_from = int((ref - dt.timedelta(days=7)).timestamp())
        time_to = int(ref.timestamp()) + 3600
        time_label = "最近7天"
    elif any(k in q for k in ("今天", "today")):
        start = dt.datetime(ref.year, ref.month, ref.day, 0, 0, 0)
        time_from = int(start.timestamp())
        time_to = int(ref.timestamp()) + 3600
        time_label = "今天"
    else:
        m_days = re.search(r"最近\s*(\d+)\s*天", q)
        if m_days:
            days = max(1, min(365, int(m_days.group(1))))
            time_from = int((ref - dt.timedelta(days=days)).timestamp())
            time_to = int(ref.timestamp()) + 3600
            time_label = f"最近{days}天"
        else:
            m_ym = re.search(r"(20\d{2})\s*[年/-]\s*(\d{1,2})\s*月?", q)
            if m_ym:
                y, m = int(m_ym.group(1)), int(m_ym.group(2))
                if 1 <= m <= 12:
                    time_from, time_to = _month_bounds(y, m)
                    time_label = f"{y}年{m}月"

    # 2. Modality hints (keep order of specificity: explicit screenshot > office > pdf > markdown > code)
    low = q.lower()
    if any(k in low for k in ("截图", "截屏", "图片", "照片", "白板", "架构图", "流程图", "screenshot", "image")):
        modalities.append("image")
    if any(k in low for k in ("ppt", "pptx", "幻灯片", "课件", "word", "docx")):
        modalities.append("office")
    if any(k in low for k in ("pdf", "讲义", "论文", "教材", "那页", "第几页")):
        if "ppt" not in low and "幻灯片" not in low and "课件" not in low:
            modalities.append("pdf")
    if any(k in low for k in ("笔记", "markdown", "文档", "记录", "note")):
        modalities.append("markdown")
        if "页" in q and "pdf" not in modalities and "office" not in modalities:
            modalities.append("pdf")
    if not modalities and any(k in low for k in ("源码", "代码", "函数", "实现", "code", "notebook", "ipynb", "jupyter")):
        modalities.append("code")

    # Strip pure filler time/modality framing words from FTS terms only
    clean = re.sub(
        r"(上个月|上月|这个月|本月|上周|本周|今天|最近\d+天|last month|last week|那页|那张|一下)",
        " ",
        q,
        flags=re.IGNORECASE,
    )
    clean = re.sub(r"\s+", " ", clean).strip() or q
    return ParsedIntent(
        clean_query=clean,
        inferred_modalities=modalities,
        time_from=time_from,
        time_to=time_to,
        time_label=time_label,
    )


class HybridSearchEngine:
    """FTS5 (BM25) + sqlite-vec (filtered KNN / safe fallback) + RRF + 1-hop graph context."""

    def __init__(
        self,
        storage: Storage,
        embedding_engine: LocalEmbeddingEngine,
        graph_builder: LightweightGraphBuilder,
    ) -> None:
        self.storage = storage
        self.embedding = embedding_engine
        self.graph = graph_builder

    def _fts_search(
        self,
        terms: list[str],
        *,
        modalities: list[str] | None,
        time_from: int | None,
        time_to: int | None,
        allowed: str | None = None,
        limit: int = 50,
    ) -> list[tuple[int, float]]:
        if not terms:
            return []
        safe_terms = []
        for t in terms[:14]:
            cleaned = re.sub(r'["\'*^()\[\]{}:]', "", t).strip()
            if cleaned:
                safe_terms.append(f'"{cleaned}"')
        if not safe_terms:
            return []
        fts_expr = " OR ".join(safe_terms)

        where = ["chunks_fts MATCH ?"]
        params: list[Any] = [fts_expr]
        if allowed is not None:
            where.append("d.id IN (SELECT value FROM json_each(?))")
            params.append(allowed)
        if modalities:
            placeholders = ",".join("?" for _ in modalities)
            where.append(f"d.modality IN ({placeholders})")
            params.extend(modalities)
        if time_from is not None:
            where.append("d.modified_at >= ?")
            params.append(time_from)
        if time_to is not None:
            where.append("d.modified_at <= ?")
            params.append(time_to)
        params.append(limit)

        sql = f"""
            SELECT chunks_fts.chunk_id, bm25(chunks_fts, 0.0, 0.0, 0.0, 0.0, 3.0, 2.5, 1.0) AS score
            FROM chunks_fts
            JOIN documents d ON d.id = chunks_fts.doc_id
            WHERE {' AND '.join(where)} AND d.index_status = 'ready'
            ORDER BY score ASC
            LIMIT ?
        """
        try:
            rows = self.storage.read_conn().execute(sql, params).fetchall()
            return [(int(r["chunk_id"]), float(-r["score"])) for r in rows]
        except Exception:
            return []

    def _vec_search(
        self,
        query_vec: np.ndarray,
        *,
        modalities: list[str] | None,
        time_from: int | None,
        time_to: int | None,
        allowed: str | None = None,
        limit: int = 50,
    ) -> tuple[list[tuple[int, float]], str]:
        conn = self.storage.read_conn()
        q_blob = serialize_f32(query_vec)

        # Primary path: sqlite-vec native metadata filtering inside KNN.
        # For multi-modality filters (2..4 items), fan out one native filtered KNN per modality
        # and merge top-K instead of loading the entire vector table into NumPy RAM!
        if allowed is None and self.storage.vec_metadata_filter_supported:
            mod_branches: list[str | None] = (
                list(dict.fromkeys(modalities)) if modalities else [None]
            )
            try:
                merged: dict[int, float] = {}
                per_branch_k = limit if len(mod_branches) == 1 else max(20, limit)
                for mod in mod_branches:
                    where = ["embedding MATCH ?", "k = ?"]
                    params: list[Any] = [q_blob, per_branch_k]
                    if mod is not None:
                        where.append("modality = ?")
                        params.append(mod)
                    if time_from is not None:
                        where.append("modified_at >= ?")
                        params.append(time_from)
                    if time_to is not None:
                        where.append("modified_at <= ?")
                        params.append(time_to)
                    rows = conn.execute(
                        f"SELECT chunk_id, distance FROM chunks_vec WHERE {' AND '.join(where)}",
                        params,
                    ).fetchall()
                    for r in rows:
                        cid = int(r["chunk_id"])
                        sim = max(0.0, 1.0 - float(r["distance"]))
                        if cid not in merged or sim > merged[cid]:
                            merged[cid] = sim
                ranked = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)[:limit]
                mode_label = (
                    "sqlite-vec-filtered"
                    if len(mod_branches) == 1
                    else "sqlite-vec-multi-filtered"
                )
                return ranked, mode_label
            except Exception:
                pass

        # Fallback path: SQL candidate pre-filter + contiguous numpy cosine matrix
        where_doc = ["d.index_status = 'ready'"]
        params_doc: list[Any] = []
        if allowed is not None:
            where_doc.append("d.id IN (SELECT value FROM json_each(?))")
            params_doc.append(allowed)
        if modalities:
            placeholders = ",".join("?" for _ in modalities)
            where_doc.append(f"d.modality IN ({placeholders})")
            params_doc.extend(modalities)
        if time_from is not None:
            where_doc.append("d.modified_at >= ?")
            params_doc.append(time_from)
        if time_to is not None:
            where_doc.append("d.modified_at <= ?")
            params_doc.append(time_to)

        rows = conn.execute(
            f"""
            SELECT v.chunk_id, v.embedding
            FROM chunks_vec v
            JOIN chunks c ON c.id = v.chunk_id
            JOIN documents d ON d.id = c.doc_id
            WHERE {' AND '.join(where_doc)}
            """,
            params_doc,
        ).fetchall()
        if not rows:
            return [], "numpy-fallback"

        cids = [int(r["chunk_id"]) for r in rows]
        mat = np.stack([deserialize_f32(r["embedding"]) for r in rows], axis=0)
        sims = mat @ query_vec.astype(np.float32)
        top_n = min(limit, len(cids))
        if top_n < len(cids):
            idx = np.argpartition(sims, -top_n)[-top_n:]
            idx = idx[np.argsort(sims[idx])[::-1]]
        else:
            idx = np.argsort(sims)[::-1]
        return [(cids[int(i)], float(sims[int(i)])) for i in idx], "numpy-fallback"

    def search(
        self,
        query: str,
        *,
        modalities: list[str] | None = None,
        time_from: int | None = None,
        time_to: int | None = None,
        apply_inferred_filters: bool = True,
        tag: str | None = None,
        starred_only: bool = False,
        limit: int = 20,
    ) -> dict[str, Any]:
        intent = parse_query_intent(query)

        # Explicit filters override inferred ones
        eff_modalities = (
            modalities
            if modalities is not None
            else (intent.inferred_modalities if apply_inferred_filters and intent.inferred_modalities else None)
        )
        eff_time_from = (
            time_from
            if time_from is not None
            else (intent.time_from if apply_inferred_filters else None)
        )
        eff_time_to = (
            time_to
            if time_to is not None
            else (intent.time_to if apply_inferred_filters else None)
        )

        terms = extract_query_terms(intent.clean_query)
        query_vec = self.embedding.embed_query(query)

        stars = self.storage.get_starred_doc_ids()
        ids = stars if starred_only else None
        if tag is not None:
            tagged = {r[0] for r in self.storage.read_conn().execute(
                "SELECT doc_id FROM document_tags WHERE tag=?", (tag.strip().lstrip("#").strip(),)
            )}
            ids = tagged if ids is None else ids & tagged
        allowed = json.dumps(list(ids)) if ids is not None else None
        relaxed_soft_filter = False
        fts_hits = self._fts_search(
            terms,
            modalities=eff_modalities,
            time_from=eff_time_from,
            time_to=eff_time_to,
            allowed=allowed, limit=max(40, limit * 3),
        )
        vec_hits, vec_mode = self._vec_search(
            query_vec,
            modalities=eff_modalities,
            time_from=eff_time_from,
            time_to=eff_time_to,
            allowed=allowed, limit=max(40, limit * 3),
        )

        # If soft inferred filters returned empty, automatically relax so user never hits a dead end
        if (
            not fts_hits
            and not vec_hits
            and modalities is None
            and time_from is None
            and time_to is None
            and (eff_modalities or eff_time_from or eff_time_to)
        ):
            relaxed_soft_filter = True
            fts_hits = self._fts_search(terms, modalities=None, time_from=None, time_to=None, allowed=allowed, limit=max(40, limit * 3))
            vec_hits, vec_mode = self._vec_search(query_vec, modalities=None, time_from=None, time_to=None, allowed=allowed, limit=max(40, limit * 3))

        # RRF Fusion
        scores: dict[int, float] = {}
        fts_map: dict[int, float] = {}
        vec_map: dict[int, float] = {}

        for rank, (cid, raw_bm25) in enumerate(fts_hits, start=1):
            fts_map[cid] = raw_bm25
            scores[cid] = scores.get(cid, 0.0) + 1.15 / (RRF_K + rank)

        for rank, (cid, cos_sim) in enumerate(vec_hits, start=1):
            vec_map[cid] = cos_sim
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)

        if not scores:
            return {
                "query": query,
                "terms": terms,
                "vec_mode": vec_mode,
                "parsed_intent": {
                    "modalities": intent.inferred_modalities,
                    "time_from": intent.time_from,
                    "time_to": intent.time_to,
                    "time_label": intent.time_label,
                    "relaxed": relaxed_soft_filter,
                },
                "results": [],
            }

        top_cids = [
            cid for cid, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[: limit * 3]
        ]
        placeholders = ",".join("?" for _ in top_cids)
        rows = self.storage.read_conn().execute(
            f"""
            SELECT
                c.id AS chunk_id, c.doc_id, c.chunk_index, c.chunk_type, c.symbol_name,
                c.raw_text, c.start_line, c.end_line, c.page_num, c.bbox_json,
                d.file_name, d.rel_path, d.abs_path, d.modality, d.language,
                d.title, d.modified_at, d.thumb_path
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id
            WHERE c.id IN ({placeholders})
            """,
            top_cids,
        ).fetchall()
        row_map = {int(r["chunk_id"]): dict(r) for r in rows}

        # Apply subtle modality affinity bonus when query hinted modality without strict exclusion
        scored_items: list[tuple[float, dict[str, Any]]] = []
        for cid in top_cids:
            row = row_map.get(cid)
            if not row:
                continue
            final_score = scores[cid]
            if intent.inferred_modalities and row["modality"] in intent.inferred_modalities:
                final_score *= 1.15
            # Exact filename / symbol match boost
            fname_low = row["file_name"].lower()
            sym_low = (row["symbol_name"] or "").lower()
            for t in terms:
                tl = t.lower()
                if len(tl) >= 3 and (tl in fname_low or tl in sym_low):
                    final_score += 0.004
            scored_items.append((final_score, row))

        scored_items.sort(key=lambda x: x[0], reverse=True)

        # Deduplicate by document while collecting up to 12 matched locations per document
        results: list[dict[str, Any]] = []
        seen_docs: dict[int, int] = {}
        for score, row in scored_items:
            did = int(row["doc_id"])
            cid = int(row["chunk_id"])
            snippet, hl_spans = build_snippet(row["raw_text"], terms, max_len=280)
            loc_entry = {
                "chunk_id": cid,
                "symbol_name": row["symbol_name"],
                "start_line": row["start_line"],
                "end_line": row["end_line"],
                "page_num": row["page_num"],
                "snippet": snippet,
                "highlight_spans": hl_spans,
            }

            if did in seen_docs:
                hit_obj = results[seen_docs[did]]
                hit_obj["matched_chunks"] += 1
                if len(hit_obj["matched_locations"]) < 12:
                    hit_obj["matched_locations"].append(loc_entry)
                continue
            if len(results) >= limit:
                break

            full_spans = compute_highlight_spans(row["raw_text"], terms)
            seen_docs[did] = len(results)
            results.append(
                {
                    "chunk_id": cid,
                    "doc_id": did,
                    "score": round(score, 5),
                    "fts_score": round(fts_map[cid], 3) if cid in fts_map else None,
                    "vec_score": round(vec_map[cid], 3) if cid in vec_map else None,
                    "modality": row["modality"],
                    "language": row["language"],
                    "file_name": row["file_name"],
                    "rel_path": row["rel_path"],
                    "abs_path": row["abs_path"],
                    "title": row["title"] or row["file_name"],
                    "symbol_name": row["symbol_name"],
                    "chunk_type": row["chunk_type"],
                    "start_line": row["start_line"],
                    "end_line": row["end_line"],
                    "page_num": row["page_num"],
                    "modified_at": row["modified_at"],
                    "thumb_url": f"/api/documents/{did}/thumbnail" if row["thumb_path"] else None,
                    "snippet": snippet,
                    "highlight_spans": hl_spans,
                    "full_highlight_count": len(full_spans),
                    "matched_chunks": 1,
                    "matched_locations": [loc_entry],
                    "related_preview": [],
                }
            )

        # Single batch query for all 1-hop related previews (eliminates N+1 queries)
        neighbor_map = self.graph.get_neighbors_batch(
            [r["doc_id"] for r in results], limit_per_doc=3
        )
        tags = self.storage.get_tags_batch(list(seen_docs))
        for item in results:
            item.update(starred=item["doc_id"] in stars, tags=tags[item["doc_id"]])
            item["related_preview"] = neighbor_map.get(item["doc_id"], [])

        return {
            "query": query,
            "terms": terms,
            "vec_mode": vec_mode,
            "parsed_intent": {
                "modalities": intent.inferred_modalities,
                "time_from": intent.time_from,
                "time_to": intent.time_to,
                "time_label": intent.time_label,
                "relaxed": relaxed_soft_filter,
            },
            "results": results,
        }
