"""Document store: LangChain text splitting + Qdrant vector search."""
from __future__ import annotations

import hashlib
import math
import os
import re
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

DIM = 384


class HashingEmbedder:
    """Deterministic bag-of-words embedder (offline, no model download)."""

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * DIM
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % DIM] += 1.0 if (h >> 8) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class DocStore:
    def __init__(self, collection: str = "docs", url: str | None = None):
        url = url or os.getenv("QDRANT_URL")
        self.client = QdrantClient(url=url) if url else QdrantClient(":memory:")
        self.collection = collection
        self.embedder = HashingEmbedder()
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=60)
        if not self.client.collection_exists(collection):
            self.client.create_collection(collection, vectors_config=VectorParams(size=DIM, distance=Distance.COSINE))

    def add(self, text: str, source: str) -> int:
        chunks = self.splitter.split_text(text)
        points = [
            PointStruct(id=str(uuid.uuid4()), vector=self.embedder.embed(c), payload={"text": c, "source": source})
            for c in chunks
        ]
        if points:
            self.client.upsert(self.collection, points=points)
        return len(points)

    def search(self, query: str, k: int = 4) -> list[dict]:
        res = self.client.query_points(self.collection, query=self.embedder.embed(query), limit=k)
        return [{"text": p.payload["text"], "source": p.payload["source"], "score": round(p.score, 4)} for p in res.points]
