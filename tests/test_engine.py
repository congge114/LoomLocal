from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.config import AppConfig
from backend.embedding import LocalEmbeddingEngine
from backend.graph import LightweightGraphBuilder
from backend.ingest.image_parser import LocalOCREngine
from backend.ingest.pipeline import IngestionPipeline
from backend.main import create_app
from backend.search import HybridSearchEngine
from backend.storage import Storage

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = PROJECT_ROOT / "fixtures"


@pytest.fixture(scope="module")
def indexed_env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("local_kg_test")
    work_fixtures = tmp / "fixtures_copy"
    shutil.copytree(FIXTURES_DIR, work_fixtures)

    cfg = AppConfig(
        data_dir=tmp / "data",
        embedding_model="hash-fallback",
        stability_wait_sec=0.0,
    )
    storage = Storage(cfg)
    emb = LocalEmbeddingEngine(cfg)
    ocr = LocalOCREngine()
    graph = LightweightGraphBuilder(storage)
    pipeline = IngestionPipeline(cfg, storage, emb, ocr, graph)
    search = HybridSearchEngine(storage, emb, graph)

    root = storage.upsert_root(str(work_fixtures))
    summary = pipeline.scan_root_sync(int(root["id"]))
    assert summary["status"] == "completed"
    assert summary["failed"] == 0
    assert summary["indexed"] >= 6

    yield {
        "tmp": tmp,
        "fixtures": work_fixtures,
        "cfg": cfg,
        "storage": storage,
        "emb": emb,
        "ocr": ocr,
        "graph": graph,
        "pipeline": pipeline,
        "search": search,
        "root": root,
    }
    storage.close()


def test_sqlite_vec_metadata_filtering_probe(indexed_env):
    storage: Storage = indexed_env["storage"]
    assert storage.vec_metadata_filter_supported is True
    stats = storage.get_stats()
    assert stats["documents_by_modality"]["code"] >= 2
    assert stats["documents_by_modality"]["markdown"] >= 2
    assert stats["documents_by_modality"]["pdf"] >= 1
    assert stats["documents_by_modality"]["image"] >= 2
    assert stats["total_edges"] >= 3


def test_query_last_month_cpp_error_screenshot_and_graph(indexed_env):
    search: HybridSearchEngine = indexed_env["search"]
    graph: LightweightGraphBuilder = indexed_env["graph"]

    res = search.search("上个月 C++ 字符串匹配的报错截图")
    assert res["parsed_intent"]["time_label"] == "上个月"
    assert "image" in res["parsed_intent"]["modalities"]
    assert len(res["results"]) >= 1

    top = res["results"][0]
    assert top["modality"] == "image"
    assert top["file_name"] == "cpp_kmp_segfault_error.png"
    assert top["thumb_url"] is not None
    assert len(top["highlight_spans"]) >= 1

    # Verify 1-hop knowledge graph links the screenshot to C++ code & debug note
    g = graph.get_neighbors(top["doc_id"])
    neighbor_names = {n["file_name"] for n in g["neighbors"]}
    assert "kmp_matcher.cpp" in neighbor_names
    assert "cpp_kmp_debug_note.md" in neighbor_names
    for n in g["neighbors"]:
        assert n["evidence"]


def test_query_eigenvalue_orthogonalization_pdf_page_and_scanned_ocr(indexed_env):
    search: HybridSearchEngine = indexed_env["search"]

    res = search.search("讲特征值正交化的那页笔记")
    hits = {r["file_name"]: r for r in res["results"]}
    assert "linear_algebra_lecture.pdf" in hits
    assert hits["linear_algebra_lecture.pdf"]["page_num"] == 3
    assert "linear_algebra_notes.md" in hits
    assert hits["linear_algebra_notes.md"]["start_line"] is not None

    # Verify scanned PDF page 4 (image-only page) was OCR'd and indexed at page 4
    scan_res = search.search("正交投影 最小二乘法 正规方程", modalities=["pdf"])
    assert len(scan_res["results"]) >= 1
    assert scan_res["results"][0]["file_name"] == "linear_algebra_lecture.pdf"
    assert scan_res["results"][0]["page_num"] == 4


def test_code_ast_line_number_locating(indexed_env):
    search: HybridSearchEngine = indexed_env["search"]
    res = search.search("kmp_string_match lps 回退越界", modalities=["code"])
    assert len(res["results"]) >= 1
    top = res["results"][0]
    assert top["file_name"] == "kmp_matcher.cpp"
    assert top["start_line"] is not None and top["start_line"] >= 20
    assert top["end_line"] is not None and top["end_line"] >= top["start_line"]


def test_rename_move_reuses_ocr_and_embedding_caches(indexed_env):
    fixtures: Path = indexed_env["fixtures"]
    storage: Storage = indexed_env["storage"]
    pipeline: IngestionPipeline = indexed_env["pipeline"]
    root = indexed_env["root"]

    src_shot = fixtures / "screenshots" / "eigen_orthogonal_whiteboard.png"
    moved_shot = fixtures / "screenshots" / "eigen_orthogonal_moved.png"
    shutil.copy2(src_shot, moved_shot)

    # Confirm OCR cache already has this hash; ingesting the copied/moved image reuses cache
    before_ocr_calls = 0
    orig_run_ocr = pipeline.ocr.run_ocr

    def counted_ocr(*args, **kwargs):
        nonlocal before_ocr_calls
        before_ocr_calls += 1
        return orig_run_ocr(*args, **kwargs)

    pipeline.ocr.run_ocr = counted_ocr  # type: ignore[method-assign]
    try:
        res = pipeline.ingest_file_sync(
            root_id=int(root["id"]),
            root_path=fixtures,
            file_path=moved_shot,
        )
        assert res["status"] == "indexed"
        assert before_ocr_calls == 0  # 100% OCR cache hit on moved/copied screenshot!
    finally:
        pipeline.ocr.run_ocr = orig_run_ocr  # type: ignore[method-assign]
        moved_shot.unlink(missing_ok=True)
        storage.delete_document_by_path(str(moved_shot.resolve()))


def test_fastapi_endpoints_end_to_end(tmp_path):
    cfg = AppConfig(
        data_dir=tmp_path / "api_data",
        embedding_model="hash-fallback",
        stability_wait_sec=0.0,
    )
    app = create_app(cfg, enable_watcher=False)
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_root = client.post(
            "/api/roots",
            json={"abs_path": str(FIXTURES_DIR), "scan_immediately": False},
        )
        assert r_root.status_code == 200
        root_id = r_root.json()["root"]["id"]

        # Run sync scan directly via app context for deterministic test timing
        summary = app.state.ctx.pipeline.scan_root_sync(root_id)
        assert summary["indexed"] >= 6

        r_search = client.post(
            "/api/search",
            json={"query": "上个月 C++ 字符串匹配的报错截图"},
        )
        assert r_search.status_code == 200
        results = r_search.json()["results"]
        assert results[0]["file_name"] == "cpp_kmp_segfault_error.png"

        doc_id = results[0]["doc_id"]
        r_doc = client.get(f"/api/documents/{doc_id}?query=C++%20字符串匹配")
        assert r_doc.status_code == 200
        assert len(r_doc.json()["chunks"]) == 1

        r_graph = client.get(f"/api/graph/{doc_id}")
        assert r_graph.status_code == 200
        assert len(r_graph.json()["neighbors"]) >= 2

        r_thumb = client.get(f"/api/documents/{doc_id}/thumbnail")
        assert r_thumb.status_code == 200


def test_watchdog_debounced_incremental_index(tmp_path):
    import time

    watch_dir = tmp_path / "live_notes"
    watch_dir.mkdir()
    cfg = AppConfig(
        data_dir=tmp_path / "watch_data",
        embedding_model="hash-fallback",
        watch_debounce_sec=0.2,
        stability_wait_sec=0.05,
    )
    app = create_app(cfg, enable_watcher=True)
    with TestClient(app) as client:
        r = client.post(
            "/api/roots",
            json={"abs_path": str(watch_dir), "scan_immediately": False},
        )
        assert r.status_code == 200

        # Drop a brand-new Markdown file into the watched folder
        new_note = watch_dir / "realtime_demo.md"
        new_note.write_text(
            "# 实时监听测试\n\n## 动态增量索引\n这是一个自动触发 watchdog 增量索引的本地笔记。\n",
            encoding="utf-8",
        )

        # Wait up to 4s for debounced watchdog + worker to commit
        found = False
        for _ in range(20):
            res = client.post("/api/search", json={"query": "动态增量索引 watchdog"})
            if res.status_code == 200 and any(
                h["file_name"] == "realtime_demo.md" for h in res.json()["results"]
            ):
                found = True
                break
            time.sleep(0.2)
        assert found is True


def test_multimodality_native_knn_and_multi_match_locations(indexed_env):
    search: HybridSearchEngine = indexed_env["search"]
    graph: LightweightGraphBuilder = indexed_env["graph"]

    res = search.search(
        "特征值 正交 投影 矩阵",
        modalities=["pdf", "markdown"],
        apply_inferred_filters=False,
    )
    assert res["vec_mode"] == "sqlite-vec-multi-filtered"
    by_name = {r["file_name"]: r for r in res["results"]}
    assert "linear_algebra_lecture.pdf" in by_name
    pdf_hit = by_name["linear_algebra_lecture.pdf"]
    assert len(pdf_hit["matched_locations"]) >= 2

    # Verify batch neighbor lookup matches single lookup
    doc_ids = [r["doc_id"] for r in res["results"]]
    batch_map = graph.get_neighbors_batch(doc_ids, limit_per_doc=3)
    for did in doc_ids:
        single = [n["doc_id"] for n in graph.get_neighbors(did, limit=3)["neighbors"]]
        batched = [n["doc_id"] for n in batch_map[did]]
        assert batched == single


def test_pdf_lazy_page_cache_and_diagnostics_endpoints(tmp_path):
    cfg = AppConfig(
        data_dir=tmp_path / "diag_data",
        embedding_model="hash-fallback",
        stability_wait_sec=0.0,
    )
    app = create_app(cfg, enable_watcher=False)
    with TestClient(app) as client:
        r_root = client.post(
            "/api/roots",
            json={"abs_path": str(FIXTURES_DIR), "scan_immediately": False},
        )
        root_id = r_root.json()["root"]["id"]
        app.state.ctx.pipeline.scan_root_sync(root_id)

        s = client.post("/api/search", json={"query": "特征值正交化", "modalities": ["pdf"]})
        assert s.status_code == 200
        pdf_doc_id = s.json()["results"][0]["doc_id"]

        # Lazy single-page document load
        d_lazy = client.get(f"/api/documents/{pdf_doc_id}?page=3&query=正交")
        assert d_lazy.status_code == 200
        assert d_lazy.json()["document"]["page_count"] == 4
        assert len(d_lazy.json()["chunks"]) == 1
        assert d_lazy.json()["chunks"][0]["page_num"] == 3

        # Lazy text fetch for page 4 (scanned OCR page)
        p4_txt = client.get(f"/api/documents/{pdf_doc_id}/pages/4/text?query=正交投影")
        assert p4_txt.status_code == 200
        assert p4_txt.json()["chunk"]["page_num"] == 4

        # PDF PNG render LRU cache MISS -> HIT
        r1 = client.get(f"/api/documents/{pdf_doc_id}/pages/3?scale=1.5")
        assert r1.status_code == 200
        assert r1.headers.get("X-Page-Cache") == "MISS"
        r2 = client.get(f"/api/documents/{pdf_doc_id}/pages/3?scale=1.5")
        assert r2.status_code == 200
        assert r2.headers.get("X-Page-Cache") == "HIT"

        # Diagnostics & model list
        diag = client.get("/api/diagnostics")
        assert diag.status_code == 200
        payload = diag.json()
        assert payload["active_model"] == "hash-fallback"
        assert len(payload["available_models"]) >= 3
        assert payload["failed_documents"] == []
        assert "vision" in payload


def test_v03_pptx_docx_ipynb_and_low_text_image_search(indexed_env):
    search: HybridSearchEngine = indexed_env["search"]
    graph: LightweightGraphBuilder = indexed_env["graph"]
    storage: Storage = indexed_env["storage"]

    stats = storage.get_stats()
    assert stats["documents_by_modality"]["office"] >= 2

    # 1. PPTX slide 2 locating (Transformer positional encoding + speaker notes)
    r_ppt = search.search("Transformer 位置编码 PPT 课件")
    assert "office" in r_ppt["parsed_intent"]["modalities"]
    assert len(r_ppt["results"]) >= 1
    assert r_ppt["results"][0]["file_name"] == "transformer_lecture.pptx"
    assert r_ppt["results"][0]["page_num"] == 2
    # Speaker notes reference linear_algebra_lecture.pdf -> 1-hop graph links them!
    ppt_neighbors = {n["file_name"] for n in graph.get_neighbors(r_ppt["results"][0]["doc_id"])["neighbors"]}
    assert "linear_algebra_lecture.pdf" in ppt_neighbors

    # 2. Word (.docx) search
    r_doc = search.search("混合检索 RRF 融合排序", modalities=["office"])
    assert any(h["file_name"] == "project_design_spec.docx" for h in r_doc["results"])

    # 3. Jupyter Notebook (.ipynb) search & cell locating
    r_nb = search.search("eigen_experiment is_orthogonal 施密特正交化", modalities=["code"])
    nb_hits = [h for h in r_nb["results"] if h["file_name"] == "eigen_experiment.ipynb"]
    assert len(nb_hits) == 1
    assert nb_hits[0]["language"] == "jupyter"
    assert nb_hits[0]["start_line"] in (1, 2)

    # 4. Low-text pure visual diagram searchability via visual metadata enricher
    r_img = search.search("系统架构图 流程图", modalities=["image"])
    assert any(h["file_name"] == "system_architecture_flowchart.png" for h in r_img["results"])
