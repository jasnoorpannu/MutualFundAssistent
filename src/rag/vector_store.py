"""Vector store with ChromaDB persistence and a numpy fallback."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .embeddings import Embeddings


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    metadata: dict[str, Any]


@dataclass
class SearchResult:
    document: Document
    score: float


class _NumpyStore:
    """Minimal cosine-similarity store used when ChromaDB is unavailable."""

    def __init__(self, path: Path, embeddings: Embeddings):
        self.path = path
        self.embeddings = embeddings
        self.dimension = embeddings.dimension
        self.documents: dict[str, Document] = {}
        self.vectors: np.ndarray = np.empty((0, embeddings.dimension), dtype=np.float32)
        self.path.mkdir(parents=True, exist_ok=True)
        self._load()

    def _load(self) -> None:
        doc_file = self.path / "documents.json"
        vec_file = self.path / "vectors.npy"
        if doc_file.exists() and vec_file.exists():
            payload = json.loads(doc_file.read_text(encoding="utf-8"))
            self.documents = {
                item["id"]: Document(item["id"], item["text"], item["metadata"])
                for item in payload
            }
            self.vectors = np.load(vec_file)

    def _persist(self) -> None:
        payload = [
            {"id": doc.id, "text": doc.text, "metadata": doc.metadata}
            for doc in self.documents.values()
        ]
        (self.path / "documents.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        np.save(self.path / "vectors.npy", self.vectors)

    def add(self, documents: list[Document], vectors: np.ndarray) -> None:
        for doc, vector in zip(documents, vectors):
            self.documents[doc.id] = doc
        if vectors.size:
            self.vectors = np.vstack([self.vectors, vectors]) if self.vectors.size else vectors
        self._persist()

    def reset(self) -> None:
        self.documents = {}
        self.vectors = np.empty((0, self.dimension), dtype=np.float32)
        self._persist()

    def query(
        self, text: str, top_k: int, where: dict[str, str] | None = None
    ) -> list[SearchResult]:
        if not self.documents:
            return []
        query_vector = self.embeddings.embed_one(text)
        scores = self.vectors @ query_vector
        ids = list(self.documents)
        candidates = [
            (doc_id, float(score))
            for doc_id, score in zip(ids, scores)
            if not where or all(self.documents[doc_id].metadata.get(k) == v for k, v in where.items())
        ]
        candidates.sort(key=lambda item: item[1], reverse=True)
        return [
            SearchResult(self.documents[doc_id], score)
            for doc_id, score in candidates[:top_k]
        ]

    def count(self) -> int:
        return len(self.documents)


class VectorStore:
    def __init__(self, persist_dir: Path, embeddings: Embeddings, collection: str = "fund_holdings"):
        self.embeddings = embeddings
        self.persist_dir = persist_dir
        self.collection_name = collection
        self._backend = None
        self._mode = ""
        try:
            import chromadb

            client = chromadb.PersistentClient(path=str(persist_dir))
            self._client = client
            self._collection = client.get_or_create_collection(
                name=collection, metadata={"hnsw:space": "cosine"}
            )
            self._mode = "chromadb"
        except Exception:  # noqa: BLE001 - fallback is intentional
            self._backend = _NumpyStore(persist_dir / "numpy", embeddings)
            self._mode = "numpy"

    @property
    def mode(self) -> str:
        return self._mode

    def reset(self) -> None:
        if self._mode == "chromadb":
            self._client.delete_collection(self.collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name, metadata={"hnsw:space": "cosine"}
            )
        else:
            self._backend.reset()

    def count(self) -> int:
        if self._mode == "chromadb":
            return self._collection.count()
        return self._backend.count()

    def add(self, documents: list[Document]) -> None:
        if not documents:
            return
        vectors = self.embeddings.embed([doc.text for doc in documents])
        if self._mode == "chromadb":
            self._collection.upsert(
                ids=[doc.id for doc in documents],
                documents=[doc.text for doc in documents],
                metadatas=[doc.metadata for doc in documents],
                embeddings=vectors.tolist(),
            )
        else:
            self._backend.add(documents, vectors)

    def query(
        self, text: str, top_k: int = 5, where: dict[str, str] | None = None
    ) -> list[SearchResult]:
        if self._mode == "chromadb":
            kwargs: dict[str, Any] = {
                "query_embeddings": self.embeddings.embed_one(text).tolist(),
                "n_results": min(top_k, max(self.count(), 1)),
                "include": ["documents", "metadatas", "distances"],
            }
            if where:
                kwargs["where"] = where
            if self.count() == 0:
                return []
            result = self._collection.query(**kwargs)
            ids = result["ids"][0]
            docs = result["documents"][0]
            metas = result["metadatas"][0]
            distances = result["distances"][0]
            return [
                SearchResult(Document(doc_id, doc_text, meta), float(1 - distance))
                for doc_id, doc_text, meta, distance in zip(ids, docs, metas, distances)
            ]
        return self._backend.query(text, top_k, where)
