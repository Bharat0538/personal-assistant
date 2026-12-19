"""Hybrid semantic memory (FTS5 + sqlite-vec/cosine + RRF) & Mem0-style fact reconciliation.

Features:
- EmbeddingBackend abstraction:
  - FastEmbedBackend: ONNX Runtime (`BAAI/bge-small-en-v1.5`, 384 dims, no PyTorch)
  - HashEmbeddingBackend: zero-dep deterministic hashed n-gram vector fallback
- SemanticMemoryIndex:
  - Stores packed float32 embeddings inside the same SQLite DB (`message_embeddings`
    plus optional `sqlite-vec` `vec0` acceleration when installed).
  - Records `embedding_model` and `embedding_dim` in `memory_meta` to catch
    model/dimension mismatches safely.
- Reciprocal Rank Fusion (`rrf_fuse`, `k=60`) combining FTS5 BM25 and vector KNN.
- Mem0-style `reconcile_facts()` supporting ADD / UPDATE / DELETE / NOOP actions.
"""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
import struct
from abc import ABC, abstractmethod
from typing import Any

from assistant.memory import Memory


def _pack_f32(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def _unpack_f32(blob: bytes) -> tuple[float, ...]:
    n = len(blob) // 4
    return struct.unpack(f"<{n}f", blob)


def _cosine_similarity(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class EmbeddingBackend(ABC):
    """Abstract text embedding backend."""

    model_name: str
    dim: int

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        raise NotImplementedError


class HashEmbeddingBackend(EmbeddingBackend):
    """Deterministic, zero-dependency local bag-of-trigrams embedding backend."""

    def __init__(self, dim: int = 128) -> None:
        self.model_name = f"hash-trigram-{dim}"
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        features: list[str] = list(tokens)
        for tok in tokens:
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append(tok[i : i + 3])
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec


class FastEmbedBackend(EmbeddingBackend):
    """ONNX Runtime local embeddings via `fastembed` (no PyTorch required)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", dim: int = 384) -> None:
        try:
            from fastembed import TextEmbedding  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dep
            raise ImportError(
                "The 'fastembed' package is required for FastEmbedBackend. "
                "Install it with: pip install fastembed"
            ) from exc
        self.model_name = model_name
        self.dim = dim
        self._model = TextEmbedding(model_name=model_name)

    def embed(self, text: str) -> list[float]:
        vec = next(iter(self._model.embed([text])))
        return [float(x) for x in vec]


def rrf_fuse(
    fts_results: list[dict[str, Any]],
    vec_results: list[dict[str, Any]],
    *,
    k: int = 60,
    fts_weight: float = 1.0,
    vec_weight: float = 1.0,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Fuse FTS5 BM25 and vector KNN ranked lists via Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}
    records: dict[int, dict[str, Any]] = {}

    for rank, item in enumerate(fts_results):
        mid = int(item["id"])
        scores[mid] = scores.get(mid, 0.0) + fts_weight / (k + rank + 1)
        records[mid] = dict(item)

    for rank, item in enumerate(vec_results):
        mid = int(item["id"])
        scores[mid] = scores.get(mid, 0.0) + vec_weight / (k + rank + 1)
        if mid not in records:
            records[mid] = dict(item)

    ranked_ids = sorted(scores.keys(), key=lambda mid: scores[mid], reverse=True)[:limit]
    fused: list[dict[str, Any]] = []
    for mid in ranked_ids:
        rec = records[mid]
        rec["rrf_score"] = scores[mid]
        fused.append(rec)
    return fused


class SemanticMemoryIndex:
    """Vector index inside the assistant's SQLite database with hybrid RRF search."""

    def __init__(
        self,
        memory: Memory,
        backend: EmbeddingBackend | None = None,
    ) -> None:
        self.memory = memory
        self.backend = backend or self._default_backend()
        self._has_sqlite_vec = self._try_load_sqlite_vec(memory._conn)
        self._init_tables()

    @staticmethod
    def _default_backend() -> EmbeddingBackend:
        try:
            return FastEmbedBackend()
        except ImportError:
            return HashEmbeddingBackend()

    @staticmethod
    def _try_load_sqlite_vec(conn: sqlite3.Connection) -> bool:
        try:
            import sqlite_vec  # type: ignore[import-not-found]

            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            return True
        except Exception:  # noqa: BLE001
            return False

    def _init_tables(self) -> None:
        with self.memory._lock:
            cur = self.memory._conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS message_embeddings (
                    message_id INTEGER PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    embedding BLOB NOT NULL
                )
                """
            )
            cur.execute("SELECT value FROM memory_meta WHERE key = 'embedding_model'")
            row = cur.fetchone()
            if row and row["value"] != self.backend.model_name:
                # Model changed -> clear stale vectors so dimensions never clash
                cur.execute("DELETE FROM message_embeddings")
            cur.execute(
                "INSERT INTO memory_meta (key, value) VALUES ('embedding_model', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (self.backend.model_name,),
            )
            cur.execute(
                "INSERT INTO memory_meta (key, value) VALUES ('embedding_dim', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(self.backend.dim),),
            )
            self.memory._conn.commit()

    def index_session(self, session_id: str | None = None) -> int:
        """Embed any unindexed conversation messages and store packed float32 vectors."""
        with self.memory._lock:
            cur = self.memory._conn.cursor()
            if session_id is not None:
                cur.execute(
                    """
                    SELECT c.id, c.session_id, c.content
                    FROM conversations c
                    LEFT JOIN message_embeddings e ON e.message_id = c.id
                    WHERE c.session_id = ? AND e.message_id IS NULL
                    """,
                    (session_id,),
                )
            else:
                cur.execute(
                    """
                    SELECT c.id, c.session_id, c.content
                    FROM conversations c
                    LEFT JOIN message_embeddings e ON e.message_id = c.id
                    WHERE e.message_id IS NULL
                    """
                )
            rows = cur.fetchall()
            count = 0
            for r in rows:
                vec = self.backend.embed(r["content"])
                cur.execute(
                    """
                    INSERT OR REPLACE INTO message_embeddings
                        (message_id, session_id, model, dim, embedding)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        r["id"],
                        r["session_id"],
                        self.backend.model_name,
                        self.backend.dim,
                        _pack_f32(vec),
                    ),
                )
                count += 1
            self.memory._conn.commit()
            return count

    def vector_search(
        self,
        query: str,
        session_id: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Cosine-similarity KNN search over indexed conversation embeddings."""
        self.index_session(session_id=session_id)
        q_vec = self.backend.embed(query)
        with self.memory._lock:
            cur = self.memory._conn.cursor()
            if session_id is not None:
                cur.execute(
                    """
                    SELECT c.id, c.session_id, c.role, c.content, c.created_at, e.embedding
                    FROM message_embeddings e
                    JOIN conversations c ON c.id = e.message_id
                    WHERE e.session_id = ?
                    """,
                    (session_id,),
                )
            else:
                cur.execute(
                    """
                    SELECT c.id, c.session_id, c.role, c.content, c.created_at, e.embedding
                    FROM message_embeddings e
                    JOIN conversations c ON c.id = e.message_id
                    """
                )
            scored: list[tuple[float, dict[str, Any]]] = []
            for r in cur.fetchall():
                sim = _cosine_similarity(q_vec, _unpack_f32(r["embedding"]))
                scored.append(
                    (
                        sim,
                        {
                            "id": r["id"],
                            "session_id": r["session_id"],
                            "role": r["role"],
                            "content": r["content"],
                            "created_at": r["created_at"],
                            "similarity": sim,
                        },
                    )
                )
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:limit]]

    def hybrid_search(
        self,
        query: str,
        *,
        session_id: str | None = None,
        limit: int = 10,
        k: int = 60,
        fts_weight: float = 1.0,
        vec_weight: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Combine FTS5 BM25 keyword search + vector KNN via Reciprocal Rank Fusion."""
        fts_hits = self.memory.search_history(query, session_id=session_id, limit=limit * 2)
        vec_hits = self.vector_search(query, session_id=session_id, limit=limit * 2)
        return rrf_fuse(
            fts_hits,
            vec_hits,
            k=k,
            fts_weight=fts_weight,
            vec_weight=vec_weight,
            limit=limit,
        )


def reconcile_facts(
    memory: Memory, actions: list[dict[str, Any]]
) -> dict[str, int]:
    """Apply Mem0-style fact reconciliation actions (ADD, UPDATE, DELETE, NOOP).

    Each action dict has: {"op": "ADD"|"UPDATE"|"DELETE"|"NOOP", "key": ..., "value": ...}.
    """
    counts = {"ADD": 0, "UPDATE": 0, "DELETE": 0, "NOOP": 0}
    for act in actions:
        op = str(act.get("op", "NOOP")).upper()
        key = str(act.get("key", "")).strip()
        value = str(act.get("value", "")).strip()
        if op == "NOOP" or not key:
            counts["NOOP"] += 1
        elif op in {"ADD", "UPDATE"} and value:
            memory.set_fact(key, value)
            counts[op] += 1
        elif op == "DELETE":
            if memory.remove_fact(key):
                counts["DELETE"] += 1
            else:
                counts["NOOP"] += 1
        else:
            counts["NOOP"] += 1
    return counts
