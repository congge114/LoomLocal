from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from backend.storage import Storage, deserialize_f32, serialize_f32

GRAPH_EDGES = """
    SELECT id, src_doc_id, dst_doc_id, relation, weight, evidence, 0 AS manual FROM edges
    UNION ALL
    SELECT id, src_doc_id, dst_doc_id, 'user_pin', 1.0,
           COALESCE(NULLIF(note, ''), '手动固定关联'), 1 FROM manual_edges
"""

MAX_EDGES_PER_DOC = 10
TEMPORAL_WINDOW_SEC = 45 * 60  # 45 minutes


class LightweightGraphBuilder:
    """Deterministic + temporal-semantic 1-hop knowledge graph with anti-hairball pruning."""

    def __init__(self, storage: Storage) -> None:
        self.storage = storage

    def rebuild_edges_for_document(
        self,
        doc_id: int,
        *,
        centroid_cache: dict[int, np.ndarray | None] | None = None,
    ) -> int:
        """Recompute high-signal edges incident to `doc_id` (capped at Top-10 per doc)."""
        conn = self.storage.read_conn()
        doc_row = conn.execute(
            "SELECT * FROM documents WHERE id = ? AND index_status = 'ready'", (doc_id,)
        ).fetchone()
        if not doc_row:
            return 0
        doc = dict(doc_row)
        root_id = int(doc["root_id"])

        total_docs = int(
            conn.execute(
                "SELECT COUNT(*) FROM documents WHERE index_status = 'ready'"
            ).fetchone()[0]
        )
        max_df = max(4, min(12, int(total_docs * 0.45))) if total_docs >= 10 else max(3, total_docs)

        # Map all ready documents in same root (and global error matches)
        all_docs = {
            int(r["id"]): dict(r)
            for r in conn.execute(
                "SELECT id, root_id, file_name, rel_path, modality, title, modified_at, thumb_path "
                "FROM documents WHERE index_status = 'ready'"
            ).fetchall()
        }
        if len(all_docs) <= 1:
            return 0

        # Filename & stem index within same root for deterministic mentions_file / md_link
        by_fname: dict[str, list[int]] = defaultdict(list)
        by_stem: dict[str, list[int]] = defaultdict(list)
        for did, d in all_docs.items():
            if did == doc_id or d["root_id"] != root_id:
                continue
            by_fname[d["file_name"].lower()].append(did)
            by_stem[Path(d["file_name"]).stem.lower()].append(did)

        # Entities belonging to this document
        doc_entities = conn.execute(
            """
            SELECT DISTINCT e.id, e.entity_type, e.canonical_name, e.display_name, e.root_id
            FROM chunk_entities ce
            JOIN chunks c ON c.id = ce.chunk_id
            JOIN entities e ON e.id = ce.entity_id
            WHERE c.doc_id = ?
            """,
            (doc_id,),
        ).fetchall()

        # Candidate edges: (other_doc_id, relation) -> (weight, evidence)
        candidates: dict[tuple[int, str], tuple[float, str]] = {}

        def add_cand(other_id: int, relation: str, weight: float, evidence: str) -> None:
            if other_id == doc_id or other_id not in all_docs:
                return
            key = (other_id, relation)
            prev = candidates.get(key)
            if prev is None or weight > prev[0]:
                candidates[key] = (round(weight, 3), evidence)

        # 1. Explicit markdown links & file references (outgoing)
        for ent in doc_entities:
            etype = ent["entity_type"]
            cname = ent["canonical_name"]
            dname = ent["display_name"]
            if etype == "md_link":
                targets = by_fname.get(cname, []) or by_stem.get(cname, [])
                for tid in targets:
                    add_cand(tid, "md_link", 0.96, f"笔记显式链接到 {dname}")
            elif etype == "file_ref":
                for tid in by_fname.get(cname, []):
                    add_cand(tid, "mentions_file", 0.93, f"内容提及文件 {dname}")

        # 2. Incoming explicit references (other docs mentioning this doc's filename)
        this_fname = doc["file_name"].lower()
        this_stem = Path(doc["file_name"]).stem.lower()
        incoming_ref_rows = conn.execute(
            """
            SELECT DISTINCT c.doc_id, e.entity_type, e.display_name
            FROM chunk_entities ce
            JOIN chunks c ON c.id = ce.chunk_id
            JOIN entities e ON e.id = ce.entity_id
            WHERE c.doc_id != ?
              AND e.root_id = ?
              AND (
                  (e.entity_type IN ('file_ref', 'md_link') AND e.canonical_name = ?)
                  OR (e.entity_type = 'md_link' AND e.canonical_name = ?)
              )
            """,
            (doc_id, root_id, this_fname, this_stem),
        ).fetchall()
        for r in incoming_ref_rows:
            rel = "md_link" if r["entity_type"] == "md_link" else "mentions_file"
            w = 0.95 if rel == "md_link" else 0.92
            other = all_docs.get(int(r["doc_id"]))
            if other:
                add_cand(
                    int(r["doc_id"]),
                    rel,
                    w,
                    f"{other['file_name']} 引用了 {doc['file_name']}",
                )

        # 3. Shared high-signal symbols & error signatures (with DF anti-hairball cap)
        symbol_cnames: list[tuple[str, str]] = []
        error_cnames: list[tuple[str, str]] = []
        for ent in doc_entities:
            if ent["entity_type"] in {"symbol_name", "symbol_ref"}:
                symbol_cnames.append((ent["canonical_name"], ent["display_name"]))
            elif ent["entity_type"] == "error_sig":
                error_cnames.append((ent["canonical_name"], ent["display_name"]))

        seen_syms: set[str] = set()
        for cname, dname in symbol_cnames:
            if cname in seen_syms:
                continue
            seen_syms.add(cname)
            matched_docs = [
                int(r["doc_id"])
                for r in conn.execute(
                    """
                    SELECT DISTINCT c.doc_id
                    FROM chunk_entities ce
                    JOIN chunks c ON c.id = ce.chunk_id
                    JOIN entities e ON e.id = ce.entity_id
                    WHERE e.root_id = ?
                      AND e.entity_type IN ('symbol_name', 'symbol_ref')
                      AND e.canonical_name = ?
                    """,
                    (root_id, cname),
                ).fetchall()
            ]
            # Anti-hairball DF filter: skip overly common symbols
            if len(matched_docs) <= 1 or len(matched_docs) > max_df:
                continue
            idf_bonus = max(0.0, (max_df - len(matched_docs)) / max(1, max_df)) * 0.1
            for other_id in matched_docs:
                if other_id == doc_id:
                    continue
                other = all_docs.get(other_id)
                if not other:
                    continue
                cross_bonus = 0.05 if other["modality"] != doc["modality"] else 0.0
                add_cand(
                    other_id,
                    "shared_symbol",
                    min(0.94, 0.80 + idf_bonus + cross_bonus),
                    f"共现代码符号 `{dname}`",
                )

        seen_errs: set[str] = set()
        for cname, dname in error_cnames:
            if cname in seen_errs:
                continue
            seen_errs.add(cname)
            matched_docs = [
                int(r["doc_id"])
                for r in conn.execute(
                    """
                    SELECT DISTINCT c.doc_id
                    FROM chunk_entities ce
                    JOIN chunks c ON c.id = ce.chunk_id
                    JOIN entities e ON e.id = ce.entity_id
                    WHERE e.entity_type = 'error_sig' AND e.canonical_name = ?
                    """,
                    (cname,),
                ).fetchall()
            ]
            if len(matched_docs) <= 1 or len(matched_docs) > max_df:
                continue
            for other_id in matched_docs:
                if other_id == doc_id:
                    continue
                add_cand(other_id, "error_match", 0.89, f"命中相同报错签名 `{dname}`")

        # 4. Cross-modal temporal + semantic resonance (avoid O(N^2) DB centroid scans)
        def get_centroid(target_id: int) -> np.ndarray | None:
            if centroid_cache is not None and target_id in centroid_cache:
                return centroid_cache[target_id]
            v = self._doc_centroid(conn, target_id)
            if centroid_cache is not None:
                centroid_cache[target_id] = v
            return v

        doc_vec = get_centroid(doc_id)
        if doc_vec is not None:
            # 4a. Check temporal window FIRST (cheap integer comparison) before loading vectors
            doc_mtime = int(doc["modified_at"])
            for other_id, other in all_docs.items():
                if other_id == doc_id or other["root_id"] != root_id:
                    continue
                if other["modality"] == doc["modality"]:
                    continue
                dt = abs(doc_mtime - int(other["modified_at"]))
                if dt > TEMPORAL_WINDOW_SEC:
                    continue
                other_vec = get_centroid(other_id)
                if other_vec is None:
                    continue
                sim = float(np.dot(doc_vec, other_vec))
                if sim >= 0.42:
                    mins = max(1, dt // 60)
                    add_cand(
                        other_id,
                        "co_session_semantic",
                        min(0.84, 0.55 + sim * 0.3),
                        f"同时段跨模态关联（修改相隔约 {mins} 分钟，语义相似度 {sim:.2f}）",
                    )

            # 4b. Pure cross-modal semantic neighbors via fast sqlite-vec KNN (O(K), not O(N))
            try:
                knn_rows = conn.execute(
                    """
                    SELECT c.doc_id, MIN(v.distance) AS min_dist
                    FROM (
                        SELECT chunk_id, distance
                        FROM chunks_vec
                        WHERE embedding MATCH ? AND k = 24
                    ) v
                    JOIN chunks c ON c.id = v.chunk_id
                    GROUP BY c.doc_id
                    """,
                    (serialize_f32(doc_vec),),
                ).fetchall()
                for kr in knn_rows:
                    other_id = int(kr["doc_id"])
                    other = all_docs.get(other_id)
                    if not other or other_id == doc_id or other["root_id"] != root_id:
                        continue
                    if other["modality"] == doc["modality"]:
                        continue
                    sim = max(0.0, 1.0 - float(kr["min_dist"]))
                    if sim >= 0.68:
                        add_cand(
                            other_id,
                            "semantic_neighbor",
                            min(0.82, sim),
                            f"跨模态语义高度相近（相似度 {sim:.2f}）",
                        )
            except Exception:
                pass

        # Keep at most Top-10 edges for this document (highest weight first)
        ranked = sorted(
            candidates.items(), key=lambda kv: kv[1][0], reverse=True
        )[:MAX_EDGES_PER_DOC]

        now = int(time.time())
        with self.storage.write_tx() as wconn:
            wconn.execute(
                "DELETE FROM edges WHERE src_doc_id = ? OR dst_doc_id = ?",
                (doc_id, doc_id),
            )
            for (other_id, rel), (weight, evidence) in ranked:
                src, dst = (doc_id, other_id) if doc_id < other_id else (other_id, doc_id)
                wconn.execute(
                    """
                    INSERT INTO edges(src_doc_id, dst_doc_id, relation, weight, evidence, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(src_doc_id, dst_doc_id, relation) DO UPDATE SET
                        weight = MAX(edges.weight, excluded.weight),
                        evidence = excluded.evidence,
                        updated_at = excluded.updated_at
                    """,
                    (src, dst, rel, weight, evidence, now),
                )
        return len(ranked)

    def rebuild_edges_incremental(self, changed_doc_ids: list[int]) -> int:
        """Incrementally rebuild edges for changed documents + their immediate neighbors."""
        if not changed_doc_ids:
            return 0
        conn = self.storage.read_conn()
        unique_changed = list(dict.fromkeys(changed_doc_ids))
        placeholders = ",".join("?" for _ in unique_changed)
        neighbor_rows = conn.execute(
            f"""
            SELECT src_doc_id, dst_doc_id FROM edges
            WHERE src_doc_id IN ({placeholders}) OR dst_doc_id IN ({placeholders})
            """,
            [*unique_changed, *unique_changed],
        ).fetchall()
        impacted = set(unique_changed)
        for r in neighbor_rows:
            impacted.add(int(r["src_doc_id"]))
            impacted.add(int(r["dst_doc_id"]))

        centroid_cache: dict[int, np.ndarray | None] = {}
        total = 0
        for did in sorted(impacted):
            total += self.rebuild_edges_for_document(did, centroid_cache=centroid_cache)
        return total

    def rebuild_all_edges(self) -> int:
        rows = self.storage.read_conn().execute(
            "SELECT id FROM documents WHERE index_status = 'ready' ORDER BY id ASC"
        ).fetchall()
        centroid_cache: dict[int, np.ndarray | None] = {}
        total = 0
        for r in rows:
            total += self.rebuild_edges_for_document(
                int(r["id"]), centroid_cache=centroid_cache
            )
        return total

    @staticmethod
    def _doc_centroid(conn, doc_id: int) -> np.ndarray | None:
        rows = conn.execute(
            """
            SELECT v.embedding
            FROM chunks c
            JOIN chunks_vec v ON v.chunk_id = c.id
            WHERE c.doc_id = ?
            LIMIT 8
            """,
            (doc_id,),
        ).fetchall()
        if not rows:
            return None
        vecs = [deserialize_f32(r["embedding"]) for r in rows]
        mean = np.mean(np.stack(vecs, axis=0), axis=0)
        norm = float(np.linalg.norm(mean))
        return (mean / norm) if norm > 1e-12 else None

    def get_neighbors(self, doc_id: int, limit: int = 10) -> dict[str, Any]:
        conn = self.storage.read_conn()
        center_row = conn.execute(
            "SELECT id, file_name, rel_path, abs_path, modality, title, modified_at, thumb_path "
            "FROM documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
        if not center_row:
            return {"center": None, "neighbors": []}

        edge_rows = conn.execute(
            f"""
            SELECT
                e.manual, e.id, e.src_doc_id, e.dst_doc_id, e.relation, e.weight, e.evidence,
                d.id AS peer_id, d.file_name, d.rel_path, d.abs_path, d.modality,
                d.title, d.modified_at, d.thumb_path
            FROM ({GRAPH_EDGES}) e
            JOIN documents d ON d.id = CASE
                WHEN e.src_doc_id = ? THEN e.dst_doc_id
                ELSE e.src_doc_id
            END
            WHERE e.src_doc_id = ? OR e.dst_doc_id = ?
            ORDER BY e.manual DESC, e.weight DESC
            LIMIT ?
            """,
            (doc_id, doc_id, doc_id, max(40, limit * 5)),
        ).fetchall()

        # Deduplicate peer documents keeping strongest relation + collecting extra evidences
        peers: dict[int, dict[str, Any]] = {}
        for r in edge_rows:
            pid = int(r["peer_id"])
            if pid not in peers:
                peers[pid] = {
                    "doc_id": pid,
                    "file_name": r["file_name"],
                    "rel_path": r["rel_path"],
                    "abs_path": r["abs_path"],
                    "modality": r["modality"],
                    "title": r["title"],
                    "modified_at": r["modified_at"],
                    "thumb_url": f"/api/documents/{pid}/thumbnail" if r["thumb_path"] else None,
                    "relation": r["relation"],
                    "manual": bool(r["manual"]),
                    "weight": round(float(r["weight"]), 3),
                    "evidence": r["evidence"],
                    "all_evidences": [r["evidence"]],
                }
            elif r["evidence"] not in peers[pid]["all_evidences"]:
                peers[pid]["all_evidences"].append(r["evidence"])

        sorted_peers = sorted(
            peers.values(), key=lambda x: x["weight"], reverse=True
        )[:limit]
        c = dict(center_row)
        c["thumb_url"] = f"/api/documents/{doc_id}/thumbnail" if c.get("thumb_path") else None
        return {"center": c, "neighbors": sorted_peers}

    def get_neighbors_batch(
        self, doc_ids: list[int], limit_per_doc: int = 3
    ) -> dict[int, list[dict[str, Any]]]:
        """Fetch top-K 1-hop neighbors for a batch of documents in one SQL query (no N+1)."""
        if not doc_ids:
            return {}
        unique_ids = list(dict.fromkeys(doc_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        conn = self.storage.read_conn()
        edge_rows = conn.execute(
            f"""
            SELECT src_doc_id, dst_doc_id, relation, weight, evidence, manual
            FROM ({GRAPH_EDGES})
            WHERE src_doc_id IN ({placeholders}) OR dst_doc_id IN ({placeholders})
            ORDER BY manual DESC, weight DESC
            """,
            [*unique_ids, *unique_ids],
        ).fetchall()

        peer_ids: set[int] = set()
        id_set = set(unique_ids)
        grouped: dict[int, dict[int, dict[str, Any]]] = {did: {} for did in unique_ids}

        for r in edge_rows:
            s = int(r["src_doc_id"])
            d = int(r["dst_doc_id"])
            for owner, peer in ((s, d), (d, s)):
                if owner not in id_set:
                    continue
                if peer in grouped[owner]:
                    continue
                if len(grouped[owner]) >= limit_per_doc:
                    continue
                grouped[owner][peer] = {
                    "doc_id": peer,
                    "relation": r["relation"],
                    "manual": bool(r["manual"]),
                    "weight": round(float(r["weight"]), 3),
                    "evidence": r["evidence"],
                    "all_evidences": [r["evidence"]],
                }
                peer_ids.add(peer)

        if not peer_ids:
            return {did: [] for did in unique_ids}

        p_placeholders = ",".join("?" for _ in peer_ids)
        doc_rows = conn.execute(
            f"""
            SELECT id, file_name, rel_path, abs_path, modality, title, modified_at, thumb_path
            FROM documents
            WHERE id IN ({p_placeholders})
            """,
            list(peer_ids),
        ).fetchall()
        doc_map = {int(r["id"]): dict(r) for r in doc_rows}

        out: dict[int, list[dict[str, Any]]] = {}
        for did in unique_ids:
            items: list[dict[str, Any]] = []
            for peer_id, edge_meta in grouped[did].items():
                pdoc = doc_map.get(peer_id)
                if not pdoc:
                    continue
                items.append(
                    {
                        **edge_meta,
                        "file_name": pdoc["file_name"],
                        "rel_path": pdoc["rel_path"],
                        "abs_path": pdoc["abs_path"],
                        "modality": pdoc["modality"],
                        "title": pdoc["title"],
                        "modified_at": pdoc["modified_at"],
                        "thumb_url": (
                            f"/api/documents/{peer_id}/thumbnail"
                            if pdoc.get("thumb_path")
                            else None
                        ),
                    }
                )
            items.sort(key=lambda x: x["weight"], reverse=True)
            out[did] = items[:limit_per_doc]
        return out

    def get_global_graph(
        self, modality: str | None = None, tag: str | None = None,
        starred_only: bool = False, min_weight: float = 0.55, limit_nodes: int = 120,
    ) -> dict[str, Any]:
        docs = self.storage.filtered_documents(limit_nodes, modality, tag, starred_only)
        nodes = {}
        for doc in docs:
            doc.pop("abs_path")
            doc.pop("language")
            doc["degree"] = 0
            nodes[doc["id"]] = doc
        edges = {}
        for row in self.storage.read_conn().execute(
            f"SELECT * FROM ({GRAPH_EDGES}) WHERE manual=1 OR weight>=?", (min_weight,)
        ):
            src, dst = sorted((row["src_doc_id"], row["dst_doc_id"]))
            if src not in nodes or dst not in nodes:
                continue
            prev = edges.get((src, dst))
            if prev and (prev["manual"] or (not row["manual"] and prev["weight"] >= row["weight"])):
                continue
            if not prev:
                nodes[src]["degree"] += 1
                nodes[dst]["degree"] += 1
            edges[src, dst] = dict(src=src, dst=dst, relation=row["relation"],
                                   weight=row["weight"], evidence=row["evidence"],
                                   manual=bool(row["manual"]))
        return {
            "nodes": list(nodes.values()), "edges": list(edges.values()),
            "stats": {"node_count": len(nodes), "edge_count": len(edges),
                      "isolated_count": sum(not n["degree"] for n in nodes.values())},
        }

    def find_shortest_path(self, src_doc_id: int, dst_doc_id: int, max_hops: int = 5) -> dict[str, Any]:
        import heapq

        result = dict(found=False, src_doc_id=src_doc_id, dst_doc_id=dst_doc_id,
                      hops=0, nodes=[], edges=[])
        source = self.storage.get_document_by_id(src_doc_id)
        if not source:
            return result
        if src_doc_id == dst_doc_id:
            return dict(result, found=True, nodes=[source])
        adjacency = defaultdict(list)
        for edge in self.storage.read_conn().execute(f"SELECT * FROM ({GRAPH_EDGES}) ORDER BY manual DESC"):
            a, b = edge["src_doc_id"], edge["dst_doc_id"]
            adjacency[a].append((b, edge))
            adjacency[b].append((a, edge))

        # Keep distinct hop counts so a cheaper detour cannot exhaust a shorter path's budget.
        queue = [(0.0, 0, src_doc_id)]
        best = {(src_doc_id, 0): 0.0}
        previous = {}
        while queue:
            cost, hops, node = heapq.heappop(queue)
            if cost > best[node, hops]:
                continue
            if node == dst_doc_id:
                path = []
                while hops:
                    edge = previous[node, hops]
                    path.append(edge)
                    node, hops = edge["src"], hops - 1
                path.reverse()
                nodes = [source] + [self.storage.get_document_by_id(e["dst"]) for e in path]
                return dict(result, found=True, nodes=nodes, edges=path, hops=len(path))
            if hops >= min(max_hops, len(adjacency) - 1):
                continue
            for peer, row in adjacency[node]:
                value = cost + max(0.02, 1.02 - float(row["weight"]))
                state = (peer, hops + 1)
                if value < best.get(state, float("inf")):
                    best[state] = value
                    previous[state] = dict(src=node, dst=peer, relation=row["relation"],
                                           weight=row["weight"], evidence=row["evidence"],
                                           manual=bool(row["manual"]))
                    heapq.heappush(queue, (value, hops + 1, peer))
        return result
