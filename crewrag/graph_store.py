"""GraphRAG retrieval: an entity co-occurrence graph on top of vector search.

Chunks are linked to the entities they mention. A query starts from the vector
hits, then follows rare shared entities to chunks that vector search alone misses.
"""
from __future__ import annotations

import re

import networkx as nx

from .store import DocStore

ENTITY = re.compile(r"\b[A-Z][A-Za-z0-9]+(?: [A-Z][A-Za-z0-9]+)*")
STOP = {"The", "A", "An", "Which", "What", "Who", "Where", "When", "How", "It", "Its", "This", "That"}
MAX_DEGREE = 5  # entities in more chunks than this are too generic to follow


def entities(text: str) -> set[str]:
    found = set()
    for match in ENTITY.findall(text):
        words = match.split()
        while words and words[0] in STOP:
            words = words[1:]
        if words:
            found.add(" ".join(words))
    return found


class GraphStore(DocStore):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.graph = nx.Graph()
        self.chunks: dict[str, dict] = {}

    def add(self, text: str, source: str) -> int:
        added = super().add(text, source)
        for chunk in self.splitter.split_text(text):
            key = f"{source}:{chunk}"
            self.chunks[key] = {"text": chunk, "source": source}
            self.graph.add_node(("chunk", key))
            for name in entities(chunk):
                self.graph.add_edge(("chunk", key), ("entity", name))
        return added

    def search(self, query: str, k: int = 4) -> list[dict]:
        vector_hits = super().search(query, k)
        asked = entities(query)
        # Seeds: chunks that mention an entity from the question, then the best vector hit.
        seeds = []
        for name in sorted(asked):
            node = ("entity", name)
            if node in self.graph and self.graph.degree(node) <= MAX_DEGREE:
                seeds += [key for _, key in self.graph.neighbors(node)]
        seeds += [f"{h['source']}:{h['text']}" for h in vector_hits[:1]]

        ranked: list[str] = []
        for seed in seeds:
            ranked.append(seed)
            for kind, name in list(self.graph.neighbors(("chunk", seed))):
                node = (kind, name)
                if name not in asked and self.graph.degree(node) <= MAX_DEGREE:
                    ranked += [key for _, key in self.graph.neighbors(node) if key != seed]
        ranked += [f"{h['source']}:{h['text']}" for h in vector_hits]
        top = list(dict.fromkeys(ranked))[:k]
        return [{**self.chunks[key], "score": round(1 / (i + 1), 4)} for i, key in enumerate(top)]
