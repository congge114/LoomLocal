from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.analytics import KnowledgeAnalytics
from backend.ask import CrossModalAskEngine
from backend.ingest.image_parser import LocalOCREngine
from backend.config import AppConfig
from backend.embedding import LocalEmbeddingEngine
from backend.graph import LightweightGraphBuilder
from backend.search import HybridSearchEngine
from backend.storage import Storage
from backend.tokenizer import compute_highlight_spans, extract_query_terms


def tool(name, description, required, **properties):
    return {"name": name, "description": description,
            "inputSchema": {"type": "object", "properties": properties,
                            "required": required, "additionalProperties": False}}


INTEGER = {"type": "integer", "minimum": 1}
STRING = {"type": "string"}
TOOLS = [
    tool("loom_search", "Search indexed local documents", ["query"], query=STRING,
         modalities={"type": "array", "items": STRING}, tag=STRING,
         starred_only={"type": "boolean"}, limit=INTEGER),
    tool("loom_get_document", "Read indexed chunks and query highlights", ["doc_id"],
         doc_id=INTEGER, page=INTEGER, query=STRING),
    tool("loom_get_related", "Get linked documents", ["doc_id"], doc_id=INTEGER, limit=INTEGER),
    tool("loom_list_tags", "List tags and counts", []),
    tool("loom_ask", "Answer from indexed documents with citations", ["question"],
         question=STRING, modalities={"type": "array", "items": STRING}, tag=STRING,
         starred_only={"type": "boolean"}, max_citations=INTEGER),
    tool("loom_find_path", "Find the shortest document path", ["src_doc_id", "dst_doc_id"],
         src_doc_id=INTEGER, dst_doc_id=INTEGER, max_hops=INTEGER),
    tool("loom_find_similar", "Find similar documents", ["doc_id"], doc_id=INTEGER, limit=INTEGER),
    tool("loom_get_insights", "Summarize clusters, entities, islands and duplicates", []),
]


class LoomMCPServer:
    def __init__(self, config: AppConfig | None = None):
        cfg = config or AppConfig()
        self.storage = Storage(cfg)
        self.graph = LightweightGraphBuilder(self.storage)
        embedding = LocalEmbeddingEngine(cfg)
        ocr = LocalOCREngine(idle_timeout_sec=cfg.ocr_idle_timeout_sec)
        self.search = HybridSearchEngine(self.storage, embedding, self.graph)
        self.ask_engine = CrossModalAskEngine(self.storage, self.search, self.graph, cfg)
        self.analytics = KnowledgeAnalytics(self.storage, embedding, self.graph, self.search, ocr)

    def _call(self, name, args):
        schema = next((t["inputSchema"] for t in TOOLS if t["name"] == name), None)
        if not schema or not isinstance(args, dict) or set(schema["required"]) - args.keys():
            raise ValueError("Unknown tool or missing arguments")
        for key, value in args.items():
            spec = schema["properties"].get(key)
            if not spec or type(value) != {"integer": int, "string": str, "boolean": bool,
                                           "array": list}[spec["type"]]:
                raise ValueError(f"Invalid argument: {key}")
            if isinstance(value, list) and not all(isinstance(v, str) for v in value):
                raise ValueError("Expected modality strings")
            if type(value) is int and value < 1:
                raise ValueError(f"Expected positive {key}")
        if name == "loom_search":
            return self.search.search(**args)
        if name == "loom_list_tags":
            return {"tags": self.storage.list_all_tags()}
        if name == "loom_get_related":
            return self.graph.get_neighbors(**args)
        if name == "loom_ask":
            return self.ask_engine.ask(**args, mode="extractive", save_history=False)
        if name == "loom_find_path":
            return self.graph.find_shortest_path(**args)
        if name == "loom_find_similar":
            return self.analytics.find_similar_documents(**args)
        if name == "loom_get_insights":
            return self.analytics.get_insights()
        did = args["doc_id"]
        doc = self.storage.get_document_by_id(did)
        if not doc:
            raise ValueError("Document not found")
        doc.update(starred=did in self.storage.get_starred_doc_ids(),
                   tags=self.storage.get_document_tags(did))
        terms = extract_query_terms(args.get("query", ""))
        page = args.get("page")
        rows = self.storage.read_conn().execute(
            "SELECT * FROM chunks WHERE doc_id=? AND (? IS NULL OR page_num=?) ORDER BY chunk_index",
            (did, page, page),
        )
        return {"document": doc, "terms": terms, "chunks": [
            dict(r, highlight_spans=compute_highlight_spans(r["raw_text"], terms)) for r in rows
        ]}

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        reply = {"jsonrpc": "2.0", "id": msg.get("id") if isinstance(msg, dict) else None}
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            return {**reply, "error": {"code": -32600, "message": "Invalid Request"}}
        if "id" not in msg:
            return None
        method = msg["method"]
        try:
            if method == "initialize":
                result = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                          "serverInfo": {"name": "LoomLocal", "version": "1.0.0"}}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                params = msg.get("params", {})
                if not isinstance(params, dict):
                    raise ValueError("Expected object params")
                data = self._call(params.get("name"), params.get("arguments", {}))
                result = {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}]}
            else:
                return {**reply, "error": {"code": -32601, "message": "Method not found"}}
            return {**reply, "result": result}
        except ValueError as exc:
            return {**reply, "error": {"code": -32602, "message": str(exc)}}
        except Exception as exc:
            return {**reply, "error": {"code": -32603, "message": str(exc)}}

    def run_stdio(self):
        for line in sys.stdin:
            try:
                with redirect_stdout(sys.stderr):
                    reply = self.handle_message(json.loads(line))
            except json.JSONDecodeError:
                reply = {"jsonrpc": "2.0", "id": None,
                         "error": {"code": -32700, "message": "Parse error"}}
            if reply is not None:
                print(json.dumps(reply, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        server = LoomMCPServer()
    server.run_stdio()
