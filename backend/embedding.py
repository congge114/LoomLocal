from __future__ import annotations

import hashlib
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import AppConfig, MODEL_REGISTRY
from backend.tokenizer import tokenize_for_fts


class LocalEmbeddingEngine:
    """100% local ONNX Runtime CPU embedding engine with lazy-load & idle unload.

    Supports:
    - BAAI/bge-m3 (ONNX INT8, 1024-dim, default)
    - intfloat/multilingual-e5-small (ONNX INT8, 384-dim, low-RAM option)
    - hash-fallback (256-dim deterministic local hashing for fast tests / offline fallback)
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.model_id = config.embedding_model
        self.spec = MODEL_REGISTRY.get(self.model_id, MODEL_REGISTRY["BAAI/bge-m3"])
        self.dim = int(self.spec["dim"])  # type: ignore[arg-type]
        self._lock = threading.Lock()
        self._session: Any = None
        self._tokenizer: Any = None
        self._last_used: float = 0.0
        self._load_error: str | None = None
        self._active_backend: str = "unloaded"

    @property
    def is_loaded(self) -> bool:
        return self._session is not None or self._active_backend == "hash-fallback"

    def status(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "dim": self.dim,
            "loaded": self.is_loaded,
            "backend": self._active_backend,
            "error": self._load_error,
        }

    def unload_if_idle(self) -> bool:
        with self._lock:
            if (
                self._session is not None
                and self.config.embedding_idle_timeout_sec > 0
                and (time.monotonic() - self._last_used)
                >= self.config.embedding_idle_timeout_sec
            ):
                self._session = None
                self._tokenizer = None
                self._active_backend = "unloaded"
                return True
            return False

    def unload(self) -> None:
        with self._lock:
            self._session = None
            self._tokenizer = None
            self._active_backend = "unloaded"

    def _resolve_model_dir(self) -> Path:
        if self.config.embedding_local_dir:
            p = Path(self.config.embedding_local_dir).expanduser().resolve()
            if p.exists():
                return p
        safe_name = self.model_id.replace("/", "__")
        return self.config.models_dir / safe_name

    def _find_onnx_and_tokenizer(self, root: Path) -> tuple[Path | None, Path | None]:
        tok_path = root / "tokenizer.json"
        if not tok_path.exists():
            matches = list(root.rglob("tokenizer.json"))
            tok_path = matches[0] if matches else None
        onnx_path: Path | None = None
        preferred = [
            "onnx/model_quantized.onnx",
            "onnx/model_int8.onnx",
            "model_quantized.onnx",
            "model_int8.onnx",
            "onnx/model.onnx",
            "model.onnx",
        ]
        for rel in preferred:
            cand = root / rel
            if cand.exists():
                onnx_path = cand
                break
        if onnx_path is None and root.exists():
            found = sorted(root.rglob("*.onnx"))
            if found:
                onnx_path = found[0]
        return onnx_path, tok_path

    def _download_onnx_model(self, target_dir: Path) -> tuple[Path, Path]:
        from huggingface_hub import hf_hub_download

        repo_id = str(self.spec.get("onnx_repo", self.model_id))
        onnx_candidates = list(self.spec.get("onnx_files", ["onnx/model_quantized.onnx"]))  # type: ignore[arg-type]
        target_dir.mkdir(parents=True, exist_ok=True)

        endpoints = [
            os.environ.get("HF_ENDPOINT", "").strip(),
            "https://huggingface.co",
            "https://hf-mirror.com",
        ]
        endpoints = [e for i, e in enumerate(endpoints) if e and e not in endpoints[:i]]

        last_err: Exception | None = None
        for endpoint in endpoints:
            try:
                tok_file = hf_hub_download(
                    repo_id=repo_id,
                    filename="tokenizer.json",
                    local_dir=str(target_dir),
                    endpoint=endpoint,
                )
                onnx_file: str | None = None
                for cand in onnx_candidates:
                    try:
                        onnx_file = hf_hub_download(
                            repo_id=repo_id,
                            filename=cand,
                            local_dir=str(target_dir),
                            endpoint=endpoint,
                        )
                        # Some large ONNX models split external weights into *.onnx_data
                        data_cand = f"{cand}_data"
                        try:
                            hf_hub_download(
                                repo_id=repo_id,
                                filename=data_cand,
                                local_dir=str(target_dir),
                                endpoint=endpoint,
                            )
                        except Exception:
                            pass
                        break
                    except Exception:
                        continue
                if onnx_file:
                    return Path(onnx_file), Path(tok_file)
            except Exception as exc:
                last_err = exc
                continue
        raise RuntimeError(f"Failed to download ONNX embedding model {repo_id}: {last_err}")

    def _ensure_loaded(self) -> None:
        if self.model_id == "hash-fallback":
            self._active_backend = "hash-fallback"
            self._last_used = time.monotonic()
            return
        if self._session is not None and self._tokenizer is not None:
            self._last_used = time.monotonic()
            return

        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = self._resolve_model_dir()
        onnx_path, tok_path = self._find_onnx_and_tokenizer(model_dir)
        if onnx_path is None or tok_path is None:
            onnx_path, tok_path = self._download_onnx_model(model_dir)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        tok = Tokenizer.from_file(str(tok_path))
        max_len = int(self.spec.get("max_length", 512))  # type: ignore[arg-type]
        if hasattr(tok, "enable_truncation"):
            tok.enable_truncation(max_length=max_len)
            tok.enable_padding(pad_id=0, pad_token="<pad>")
            compiled_tok = tok
        else:
            # tokenizers >= 1.0 compiles before encoding; truncation & padding handled in numpy
            compiled_tok = tok.compile()

        self._session = session
        self._tokenizer = compiled_tok
        self._active_backend = "onnxruntime-cpu"
        self._load_error = None
        self._last_used = time.monotonic()

    def _hash_embed(self, texts: list[str]) -> list[np.ndarray]:
        """Deterministic lightweight char+token hashing vector (for tests/offline)."""
        results: list[np.ndarray] = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            toks = tokenize_for_fts(text).split()
            if not toks:
                toks = [text.lower()[:32] or "empty"]
            for tok in toks:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                idx = h % self.dim
                sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
                vec[idx] += sign
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec /= norm
            results.append(vec)
        return results

    def _encode_onnx(self, texts: list[str], batch_size: int = 16) -> list[np.ndarray]:
        input_names = {inp.name for inp in self._session.get_inputs()}
        pooling = str(self.spec.get("pooling", "cls"))
        vectors: list[np.ndarray] = []

        max_len = int(self.spec.get("max_length", 512))  # type: ignore[arg-type]
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encodings = self._tokenizer.encode_batch(batch)
            seq_lens = [min(max_len, len(e.ids)) for e in encodings]
            pad_to = max(1, max(seq_lens))
            input_ids = np.zeros((len(encodings), pad_to), dtype=np.int64)
            attention_mask = np.zeros((len(encodings), pad_to), dtype=np.int64)
            for row_i, e in enumerate(encodings):
                n = min(max_len, len(e.ids))
                input_ids[row_i, :n] = e.ids[:n]
                attention_mask[row_i, :n] = e.attention_mask[:n]

            feeds: dict[str, np.ndarray] = {}
            if "input_ids" in input_names:
                feeds["input_ids"] = input_ids
            if "attention_mask" in input_names:
                feeds["attention_mask"] = attention_mask
            if "token_type_ids" in input_names:
                feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

            outputs = self._session.run(None, feeds)
            out0 = np.asarray(outputs[0], dtype=np.float32)

            if out0.ndim == 2:
                pooled = out0
            elif pooling == "mean":
                mask = attention_mask[:, :, None].astype(np.float32)
                pooled = (out0 * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
            else:
                pooled = out0[:, 0, :]

            # Slice/pad only if model dimension differs unexpectedly
            if pooled.shape[1] > self.dim:
                pooled = pooled[:, : self.dim]
            elif pooled.shape[1] < self.dim:
                pad = np.zeros((pooled.shape[0], self.dim - pooled.shape[1]), dtype=np.float32)
                pooled = np.concatenate([pooled, pad], axis=1)

            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            pooled = pooled / np.clip(norms, 1e-12, None)
            for row in pooled:
                vectors.append(row.astype(np.float32, copy=True))
        return vectors

    def embed_passages(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []
        prefix = str(self.spec.get("passage_prefix", ""))
        prefixed = [f"{prefix}{t}" if prefix else t for t in texts]
        with self._lock:
            self._ensure_loaded()
            if self._active_backend == "hash-fallback":
                return self._hash_embed(prefixed)
            vecs = self._encode_onnx(prefixed)
            self._last_used = time.monotonic()
            return vecs

    def embed_query(self, query: str) -> np.ndarray:
        prefix = str(self.spec.get("query_prefix", ""))
        text = f"{prefix}{query}" if prefix else query
        with self._lock:
            self._ensure_loaded()
            if self._active_backend == "hash-fallback":
                return self._hash_embed([text])[0]
            vec = self._encode_onnx([text], batch_size=1)[0]
            self._last_used = time.monotonic()
            return vec
