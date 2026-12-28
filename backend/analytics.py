from __future__ import annotations

import math
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from backend.config import classify_modality
from backend.embedding import LocalEmbeddingEngine
from backend.graph import GRAPH_EDGES, LightweightGraphBuilder
from backend.ingest.code_parser import parse_code_file
from backend.ingest.doc_parser import parse_markdown_file, parse_pdf_file
from backend.ingest.image_parser import LocalOCREngine
from backend.ingest.office_parser import parse_docx_file, parse_ipynb_file, parse_pptx_file
from backend.ingest.vision import extract_visual_metadata_summary
from backend.storage import Storage, deserialize_f32
from backend.tokenizer import tokenize_for_fts

if TYPE_CHECKING:
    from backend.search import HybridSearchEngine


def _normalize(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def _spherical_kmeans(matrix, k):
    rng = np.random.default_rng(42)
    chosen = [int(rng.integers(len(matrix)))]
    distances = np.full(len(matrix), np.inf)
    while len(chosen) < k:
        # Squared Euclidean distance on the unit sphere is twice cosine distance.
        distances = np.minimum(distances, np.maximum(0, 1 - matrix @ matrix[chosen[-1]]))
        distances[chosen] = 0
        total = distances.sum()
        if total:
            chosen.append(int(rng.choice(len(matrix), p=distances / total)))
        else:
            chosen.append(next(i for i in range(len(matrix)) if i not in chosen))
    centers = matrix[chosen]
    labels = None
    for _ in range(20):
        scores = matrix @ centers.T
        new = scores.argmax(axis=1)
        counts = np.bincount(new, minlength=k)
        for empty in np.flatnonzero(counts == 0):
            eligible = np.flatnonzero(counts[new] > 1)
            idx = eligible[scores.max(axis=1)[eligible].argmin()]
            counts[new[idx]] -= 1
            new[idx] = empty
            counts[empty] += 1
        if np.array_equal(labels, new):
            break
        labels = new
        centers = _normalize(np.stack([matrix[labels == j].mean(axis=0) for j in range(k)]))
    return labels


class KnowledgeAnalytics:
    def __init__(self, storage: Storage, embedding: LocalEmbeddingEngine, graph: LightweightGraphBuilder,
                 search: HybridSearchEngine, ocr: LocalOCREngine):
        self.storage = storage
        self.embedding = embedding
        self.graph = graph
        self.search = search
        self.ocr = ocr

    def _load_doc_centroids(self) -> tuple[list[dict[str, Any]], np.ndarray]:
        conn = self.storage.read_conn()
        docs = [dict(row) for row in conn.execute("""
            SELECT id,id AS doc_id,file_name,rel_path,modality,title,modified_at,thumb_path,
                   content_hash,file_size FROM documents WHERE index_status='ready'
            ORDER BY modified_at DESC,id
        """)]
        index = {d["id"]: i for i, d in enumerate(docs)}
        matrix = np.zeros((len(docs), self.storage.config.embedding_dim), dtype=np.float32)
        if not docs:
            return docs, matrix
        for did, blob in conn.execute("SELECT c.doc_id,v.embedding FROM chunks_vec v JOIN chunks c ON c.id=v.chunk_id"):
            if did in index:
                matrix[index[did]] += deserialize_f32(blob)
        stars = self.storage.get_starred_doc_ids()
        tags = self.storage.get_tags_batch(list(index))
        for d in docs:
            did = d["id"]
            d.update(starred=did in stars, tags=tags[did],
                     thumb_url=f"/api/documents/{did}/thumbnail" if d.pop("thumb_path") else None)
        return docs, _normalize(matrix)

    def compute_clusters(self, k: int | None = None) -> dict[str, Any]:
        return self._clusters(*self._load_doc_centroids(), k)

    def _clusters(self, docs, matrix, k=None):
        n = len(docs)
        if not n:
            return dict(k=0, clusters=[], total_docs=0)
        if k is None:
            k = 1 if n <= 2 else min(8, max(2, round(n ** 0.5)))
        k = max(1, min(n, k))
        labels = _spherical_kmeans(matrix, k)
        groups = [[] for _ in range(k)]
        terms = [Counter() for _ in range(k)]
        assignment = {}
        for d, label in zip(docs, labels.tolist()):
            groups[label].append(d)
            assignment[d["id"]] = label
            terms[label].update(tokenize_for_fts(d["title"] or Path(d["file_name"]).stem).lower().split() * 3)
        conn = self.storage.read_conn()
        for did, text in conn.execute("SELECT doc_id,tokenized_text FROM chunks_fts"):
            if int(did) in assignment:
                terms[assignment[int(did)]].update((text or "").lower().split())
        for did, name in conn.execute("""
            SELECT DISTINCT c.doc_id,e.display_name FROM chunk_entities ce
            JOIN entities e ON e.id=ce.entity_id JOIN chunks c ON c.id=ce.chunk_id
        """):
            if did in assignment:
                terms[assignment[did]].update([name.lower()] * 3)
        stop = {"the", "and", "for", "def", "return", "import", "from", "self", "this", "class",
                "with", "一个", "可以", "使用", "文件"}
        totals = Counter()
        for counter in terms:
            totals.update(counter)
        average = sum(totals.values()) / k
        clusters = []
        for j, group in enumerate(groups):
            counter = terms[j]
            length = max(1, sum(counter.values()))
            weights = {word: count / length * math.log1p(average / totals[word])
                       for word, count in counter.items()
                       if 2 <= len(word) <= 32 and word not in stop and not word.isnumeric()}
            keywords = sorted(weights, key=lambda w: (-weights[w], w))[:8]
            label = " · ".join(keywords[:3]) or Path(group[0]["file_name"]).stem
            clusters.append(dict(id=j, cluster_id=j, label=label, keywords=keywords, color_index=j % 8,
                                 doc_ids=[d["id"] for d in group], documents=group, count=len(group)))
        return dict(k=k, clusters=clusters, total_docs=n)

    def _degrees(self):
        peers = defaultdict(set)
        for src, dst in self.storage.read_conn().execute(f"SELECT src_doc_id,dst_doc_id FROM ({GRAPH_EDGES})"):
            peers[src].add(dst)
            peers[dst].add(src)
        return Counter({did: len(ids) for did, ids in peers.items()})

    def get_insights(self) -> dict[str, Any]:
        docs, matrix = self._load_doc_centroids()
        clusters = self._clusters(docs, matrix)["clusters"]
        degrees = self._degrees()
        conn = self.storage.read_conn()
        stats = self.storage.get_stats()
        summary = dict(total_docs=len(docs), total_chunks=stats["total_chunks"],
                       total_bytes=sum(d["file_size"] for d in docs), auto_edges=stats["total_edges"],
                       manual_edges=conn.execute("SELECT count(*) FROM manual_edges").fetchone()[0],
                       starred_count=sum(d["starred"] for d in docs), tag_count=len(self.storage.list_all_tags()),
                       cluster_count=len(clusters), documents_by_modality=stats["documents_by_modality"])
        hashes = defaultdict(list)
        for d in docs:
            if d["content_hash"]:
                hashes[d["content_hash"]].append(d)
        duplicates = [dict(type="exact", content_hash=h, similarity=1.0, documents=group,
                           doc_ids=[d["id"] for d in group]) for h, group in hashes.items() if len(group) > 1]
        pairs = []
        for start in range(0, len(docs), 128):
            block = matrix[start:start + 128] @ matrix.T
            for offset, row in enumerate(block):
                i = start + offset
                for j in np.flatnonzero(row[i + 1:] >= 0.88) + i + 1:
                    if docs[i]["content_hash"] and docs[i]["content_hash"] == docs[j]["content_hash"]:
                        continue
                    pairs.append((min(float(row[j]), 1.0), i, int(j)))
                pairs = sorted(pairs, reverse=True)[:15]
        for score, i, j in pairs:
            duplicates.append(dict(type="semantic", similarity=score, documents=[docs[i], docs[j]],
                                   doc_ids=[docs[i]["id"], docs[j]["id"]]))
        entities = [dict(r) for r in conn.execute("""
            SELECT e.display_name AS name,e.entity_type,count(DISTINCT c.doc_id) AS doc_count
            FROM entities e JOIN chunk_entities ce ON ce.entity_id=e.id
            JOIN chunks c ON c.id=ce.chunk_id JOIN documents d ON d.id=c.doc_id
            WHERE d.index_status='ready' GROUP BY e.entity_type,e.canonical_name
            ORDER BY doc_count DESC,name LIMIT 15
        """)]
        return dict(summary=summary, clusters=clusters, duplicates=duplicates,
                    islands=[d for d in docs if not degrees[d["id"]]][:30], top_entities=entities)

    def get_timeline(self, *, granularity: str = "day", modality: str | None = None,
                     limit: int = 200) -> dict[str, Any]:
        if granularity not in ("day", "month"):
            raise ValueError("时间粒度须为 day 或 month")
        docs, matrix = self._load_doc_centroids()
        topics = {did: c for c in self._clusters(docs, matrix)["clusters"] for did in c["doc_ids"]}
        degrees = self._degrees()
        buckets = {}
        items = []
        for d in docs:
            if modality and d["modality"] != modality:
                continue
            key = datetime.fromtimestamp(d["modified_at"]).strftime("%Y-%m" if granularity == "month" else "%Y-%m-%d")
            bucket = buckets.setdefault(key, dict(key=key, count=0, by_modality=Counter()))
            bucket["count"] += 1
            bucket["by_modality"][d["modality"]] += 1
            if len(items) < limit:
                topic = topics[d["id"]]
                items.append(dict(d, cluster_id=topic["id"], cluster_label=topic["label"],
                                  edge_count=degrees[d["id"]]))
        return dict(granularity=granularity, buckets=list(buckets.values()), items=items)

    def find_similar_documents(self, doc_id: int, limit: int = 10) -> dict[str, Any]:
        docs, matrix = self._load_doc_centroids()
        index = next((i for i, d in enumerate(docs) if d["id"] == doc_id), None)
        if index is None:
            return dict(source=None, similar=[])
        source = matrix[index]
        scores = np.clip(matrix @ source, -1, 1)
        peers = self.graph.get_neighbors_batch([doc_id], limit_per_doc=len(docs))
        hints = {p["doc_id"]: p["relation"] for p in peers.get(doc_id, [])}
        similar = []
        for i in np.argsort(-scores, kind="stable"):
            if len(similar) >= limit:
                break
            if i == index:
                continue
            d = docs[i]
            rows = self.storage.read_conn().execute("""
                SELECT c.id,c.start_line,c.page_num,substr(c.raw_text,1,300) AS snippet,v.embedding
                FROM chunks c JOIN chunks_vec v ON v.chunk_id=c.id WHERE c.doc_id=? ORDER BY c.chunk_index
            """, (d["id"],))
            def relevance(row):
                vec = deserialize_f32(row["embedding"])
                return float(vec @ source) / max(float(np.linalg.norm(vec)), 1e-12)

            best = max(rows, key=relevance, default=None)
            similar.append(dict(d, similarity=float(scores[i]), best_chunk_id=best["id"] if best else None,
                                start_line=best["start_line"] if best else None,
                                page_num=best["page_num"] if best else None,
                                snippet=best["snippet"] if best else "",
                                relation_hint=hints.get(d["id"], "语义相似")))
        return dict(source=docs[index], similar=similar)

    def search_by_file(self, filename: str, content_bytes: bytes, *, limit: int = 15) -> dict[str, Any]:
        if not content_bytes or len(content_bytes) > 25 * 1024 * 1024:
            raise ValueError("文件不能为空且不能超过 25 MB")
        name = Path(filename).name
        if not name or name == "..":
            raise ValueError("文件名无效")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_bytes(content_bytes)
            ext = path.suffix.lower()
            modality, language = classify_modality(path)
            office = {".pptx": parse_pptx_file, ".docx": parse_docx_file, ".ipynb": parse_ipynb_file}
            title, chunks = "", []
            if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
                modality = "image"
                extract = getattr(self.ocr, "extract", None)
                result = extract(path) if extract else self.ocr.run_ocr(str(path))
                text = result[0] if isinstance(result, tuple) else result
                if isinstance(text, dict):
                    text = text.get("text", "")
                title = f"{extract_visual_metadata_summary(path)}\n{text}"
            elif ext in office:
                modality = modality or "office"
                title, chunks = office[ext](path, 0)
            elif ext == ".pdf":
                modality = "pdf"
                title, _, chunks = parse_pdf_file(path, 0, thumbs_dir=Path(tmp), content_hash="upload",
                                                  ocr_fn=getattr(self.ocr, "run_ocr", None))
            elif modality == "markdown" or ext in {".md", ".markdown"}:
                modality = "markdown"
                title, chunks = parse_markdown_file(path, name, 0)
            elif modality == "code":
                title, chunks = parse_code_file(path, name, language, 0)
            else:
                modality = modality or "text"
                title = content_bytes.decode("utf-8", errors="ignore")
            query = (title or "").strip()
            for chunk in chunks:
                if len(query) >= 1500:
                    break
                query += "\n" + chunk.raw_text
            query = query.strip()[:1500] or path.stem[:1500]
        response = self.search.search(query, apply_inferred_filters=False, limit=limit)
        terms = response.get("terms") or list(dict.fromkeys(tokenize_for_fts(query).split()))[:30]
        return dict(source_file=filename, detected_modality=modality, extracted_preview=query[:500],
                    terms=terms, results=response["results"])
