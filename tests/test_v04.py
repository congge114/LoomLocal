import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import AppConfig
from backend.embedding import LocalEmbeddingEngine
from backend.main import create_app
from backend.mcp_server import LoomMCPServer
from backend.storage import ChunkRecord


@pytest.fixture
def library(tmp_path, monkeypatch):
    defaults = AppConfig()

    class TestConfig:
        db_path = tmp_path / "test.db"
        api_token = ""

        def ensure_dirs(self):
            pass

        def __getattr__(self, key):
            return getattr(defaults, key)

    cfg = TestConfig()
    vec = np.zeros(cfg.embedding_dim, dtype=np.float32)
    vec[0] = 1
    monkeypatch.setattr(LocalEmbeddingEngine, "embed_query", lambda self, query: vec)
    app = create_app(cfg, enable_watcher=False)
    ctx = app.state.ctx
    db = ctx.storage
    root = db.upsert_root(str(tmp_path))
    for i in range(1, 4):
        name = f"{i}.md"
        did = db.upsert_document_state(
            root_id=root["id"], abs_path=str(tmp_path / name), rel_path=name, file_name=name,
            modality="markdown", ext=".md", language="markdown", file_size=10, mtime_ns=i,
            content_hash=str(i), title=name, created_at=i, modified_at=i, index_status="ready",
        )
        db.commit_document_chunks(
            doc_id=did, modality="markdown", modified_at=i, file_name=name, title=name,
            thumb_path=None, chunks=[ChunkRecord(0, "text", None, "loom", "loom", str(i))],
            embeddings=[vec],
        )
    db.set_document_tags(1, ["test"])
    db.set_document_tags(2, ["test"])
    db.set_document_star(2, True)
    db.set_document_star(3, True)
    with TestClient(app) as client:
        yield client, ctx, cfg


def test_annotations(library):
    client, ctx, _ = library
    path = "/api/documents/1"
    assert client.post(path + "/star", json={"starred": True}).json()["starred"]
    tags = [" #test ", "", "#", "test", "#new"]
    assert client.put(path + "/tags", json={"tags": tags}).json()["tags"] == ["test", "new"]
    assert client.get("/api/tags").json()["tags"][0] == {"tag": "test", "count": 2}
    assert client.get(path).json()["document"]["starred"]
    assert len(ctx.storage.set_document_tags(1, list(map(str, range(20))))) == 16
    assert client.put(path + "/tags", json={"tags": []}).json()["tags"] == []
    assert not client.post(path + "/star", json={"starred": False}).json()["starred"]
    assert len(client.get("/api/documents").json()["documents"]) == 3


def test_manual_graph(library):
    client, ctx, _ = library
    path = "/api/graph/manual"
    pair = {"src_doc_id": 2, "dst_doc_id": 1}
    assert client.post(path, json=pair).json()["edge"]["src_doc_id"] == 1
    ctx.storage.add_manual_edge(1, 2, "link")
    ctx.graph.rebuild_all_edges()
    assert ctx.graph.get_neighbors(1)["neighbors"][0]["manual"]
    assert ctx.graph.get_neighbors_batch([2])[2][0]["relation"] == "user_pin"
    graph = client.get("/api/graph?tag=test&min_weight=2").json()
    assert graph["stats"] == {"node_count": 2, "edge_count": 1, "isolated_count": 0}
    assert graph["edges"][0]["evidence"] == "link"
    nodes = client.get("/api/graph?tag=test&starred_only=true").json()["nodes"]
    assert [n["id"] for n in nodes] == [2]
    assert client.delete(path, params=pair).json()["deleted"]


def test_filtered_search(library):
    client, _, _ = library
    for filters, expected in [
        ({"tag": "test"}, {1, 2}), ({"starred_only": True}, {2, 3}),
        ({"starred_only": True, "tag": "#test"}, {2}), ({"tag": "absent"}, set()),
    ]:
        hits = client.post("/api/search", json={"query": "loom", **filters}).json()["results"]
        assert {h["doc_id"] for h in hits} == expected
        assert all("tags" in h and "starred" in h for h in hits)


def test_mcp(library):
    _, ctx, cfg = library
    ctx.storage.add_manual_edge(1, 2)
    server = LoomMCPServer(cfg)

    def request(method, **params):
        return server.handle_message({"jsonrpc": "2.0", "id": 1, "method": method,
                                      "params": params})["result"]

    def call(name, **args):
        return json.loads(request("tools/call", name=name, arguments=args)["content"][0]["text"])

    try:
        assert request("initialize")["protocolVersion"] == "2024-11-05"
        assert len(request("tools/list")["tools"]) >= 4
        assert call("loom_search", query="loom")["results"]
        assert call("loom_get_related", doc_id=1)["neighbors"][0]["manual"]
        assert call("loom_get_document", doc_id=1)["chunks"]
        assert call("loom_list_tags")["tags"]
    finally:
        server.storage.close()
