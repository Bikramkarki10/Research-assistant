from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from typing import Protocol

import chromadb
from chromadb.utils import embedding_functions


@dataclass
class DocumentChunk:
    text: str
    metadata: dict[str, str]
    chunk_id: str | None = None


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict[str, str]
    distance: float


class VectorStore(Protocol):
    def add_documents(self, docs: list[DocumentChunk]) -> int:
        ...

    def query(self, query_text: str, top_k: int) -> list[RetrievedChunk]:
        ...


class ChromaVectorStore:
    def __init__(self, persist_dir: str, collection_name: str, embed_model: str) -> None:
        os.makedirs(persist_dir, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_dir)
        embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embed_model)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, docs: list[DocumentChunk]) -> int:
        if not docs:
            return 0
        ids = [doc.chunk_id or str(uuid.uuid4()) for doc in docs]
        self._collection.add(
            ids=ids,
            documents=[doc.text for doc in docs],
            metadatas=[doc.metadata for doc in docs],
        )
        return len(docs)

    def query(self, query_text: str, top_k: int) -> list[RetrievedChunk]:
        if self._collection.count() == 0:
            return []
        results = self._collection.query(query_texts=[query_text], n_results=top_k)
        docs = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for doc_id, text, metadata, distance in zip(ids, docs, metadatas, distances):
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(doc_id),
                    text=text or "",
                    metadata={k: str(v) for k, v in (metadata or {}).items()},
                    distance=float(distance) if distance is not None else 0.0,
                )
            )
        return retrieved
