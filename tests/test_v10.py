import base64
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.config import AppConfig
from backend.main import create_app
from backend.mcp_server import LoomMCPServer


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("loom")
    root = tmp_path / "docs"
    root.mkdir()
    (root / "router.cpp").write_text("int routePacket(int port) { return port + 1; }\n")
    (root / "orchid.py").write_text("def water_orchid():\n    return 'rainwater'\n")
    notes = "# AuroraIndex\nAuroraIndex stores document vectors for semantic retrieval. " \
            "AuroraIndex ranks documents with cosine similarity and returns citations.\n"
    (root / "guide.md").write_text(notes * 4)
    (root / "revision.md").write_text(notes * 4 + "Revised.\n")
    picture = Image.new("RGB", (480, 100), "white")
    ImageDraw.Draw(picture).text((20, 25), "Mountain sunset", fill="black")
    picture.save(root / "sunset.png")
    cfg = AppConfig(data_dir=tmp_path / "data", embedding_model="hash-fallback")
    with TestClient(create_app(cfg, enable_watcher=False)) as client:
        if cfg.api_token:
            client.headers.update(Authorization=f"Bearer {cfg.api_token}")
        assert client.get("/api/health").json()["version"] == "1.0.0"
        client.post("/api/roots", json={"abs_path": str(root)}).raise_for_status()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            docs = client.get("/api/documents").json()["documents"]
            if len(docs) == 5:
                break
            time.sleep(0.1)
        assert len(docs) == 5, docs
        ids = {Path(d["abs_path"]).name: d["id"] for d in docs}
        yield client, ids, root, cfg


def test_ask_extractive_citations_stream_and_history(library):
    client, _, _, _ = library
    req = {"question": "AuroraIndex", "mode": "extractive"}
    answer = client.post("/api/ask", json=req).json()
    assert answer["citations"] and "AuroraIndex" in answer["answer_md"]
    response = client.post("/api/ask/stream", json={**req, "save_history": False})
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    types = [event.get("type", event.get("event")) for event in events]
    assert "citations" in types and "delta" in types and types[-1] == "done"
    history = client.get("/api/ask/history").json()["history"]
    assert len(history) == 1 and history[0]["question"] == req["question"]
    assert client.delete(f"/api/ask/history/{history[0]['id']}").json()["deleted"]
    assert not client.get("/api/ask/history").json()["history"]
    for url in ("/api/ask", "/api/ask/stream"):
        assert client.post(url, json={"question": " "}).status_code == 400


def test_graph_shortest_path(library):
    client, ids, _, _ = library
    src, mid, dst = ids["router.cpp"], ids["guide.md"], ids["revision.md"]

    def path(a, b, hops=5):
        return client.get("/api/graph/path", params={
            "src_doc_id": a, "dst_doc_id": b, "max_hops": hops
        }).raise_for_status().json()

    assert path(src, src)["hops"] == 0
    assert path(mid, dst)["hops"] == 1
    client.post("/api/graph/manual", json={"src_doc_id": src, "dst_doc_id": mid}).raise_for_status()
    assert path(src, dst)["hops"] == 2
    assert not path(src, dst, 1)["found"]
    assert client.get(f"/api/graph/path?src_doc_id={src}&dst_doc_id=9999").status_code == 404


def test_analytics_clusters_insights_timeline_and_similar(library):
    client, ids, _, _ = library
    clusters = client.get("/api/analytics/clusters?k=2").json()
    assert len(clusters["clusters"]) == 2
    insights = client.get("/api/analytics/insights").json()
    assert insights["summary"] and insights["clusters"]
    assert insights["duplicates"]
    timeline = client.get("/api/analytics/timeline").json()
    assert timeline["buckets"]
    assert client.get("/api/analytics/timeline?granularity=bad").status_code == 400
    similar = client.get(f"/api/documents/{ids['guide.md']}/similar").json()
    assert "revision.md" in json.dumps(similar)


def test_search_by_file_code_and_image(library):
    client, _, root, _ = library
    conn = client.app.state.ctx.storage.read_conn()

    def count():
        return conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]

    before = count()
    url = "/api/search/by-file"
    for name in ("router.cpp", "sunset.png"):
        data = base64.b64encode((root / name).read_bytes()).decode()
        result = client.post(url, json={"filename": name, "content_base64": data})
        assert result.raise_for_status().json()["results"]
        assert count() == before
    assert client.post(url, json={"abs_path": str(root / "router.cpp")}).status_code == 200
    assert client.post(url, json={"abs_path": str(root.parent / "outside")}).status_code == 403
    assert client.post(url, json={"abs_path": str(root / "missing")}).status_code == 404
    for value in ("", "%%"):
        assert client.post(url, json={"filename": "a.py", "content_base64": value}).status_code == 400
    assert count() == before


def test_collections_crud_and_markdown_export(library):
    client, ids, root, _ = library
    url = "/api/collections"
    collection = client.post(url, json={"name": "Reading"}).json()["collection"]
    detail = f"{url}/{collection['id']}"
    assert client.get(url).json()["collections"][0]["name"] == "Reading"
    for name in ("guide.md", "router.cpp"):
        assert client.post(detail + "/items", json={"doc_id": ids[name]}).json()["added"]
    assert len(client.get(detail).json()["documents"]) == 2
    md = client.get(detail + "/export").json()["markdown"]
    assert "# Reading" in md and ("目录" in md or "Contents" in md)
    assert "guide.md" in md and "router.cpp" in md
    assert "AuroraIndex" in md and "routePacket" in md
    assert client.delete(f"{detail}/items/{ids['guide.md']}").json()["removed"]
    assert client.delete(detail).json()["deleted"]
    assert client.get(detail).status_code == 404
    assert client.get(detail + "/export").status_code == 404


def test_mcp_server_v10_tools(library):
    client, ids, _, cfg = library
    server = LoomMCPServer(cfg)

    def rpc(method, **params):
        reply = server.handle_message({"jsonrpc": "2.0", "method": method, "params": params, "id": 1})
        assert "result" in reply, reply
        return reply["result"]

    def call(name, **args):
        return json.loads(rpc("tools/call", name=name, arguments=args)["content"][0]["text"])

    try:
        assert rpc("initialize")["serverInfo"]["version"] == "1.0.0"
        assert {t["name"] for t in rpc("tools/list")["tools"]} == {
            "loom_search", "loom_get_document", "loom_get_related", "loom_list_tags",
            "loom_ask", "loom_find_path", "loom_find_similar", "loom_get_insights",
        }
        before = client.get("/api/ask/history").json()["history"]
        assert call("loom_ask", question="AuroraIndex")["citations"]
        assert client.get("/api/ask/history").json()["history"] == before
        assert call("loom_find_path", src_doc_id=ids["guide.md"], dst_doc_id=ids["revision.md"])["hops"] == 1
        assert call("loom_find_similar", doc_id=ids["guide.md"])
        assert call("loom_get_insights")["summary"]
    finally:
        server.storage.close()
