"""Benchmark vector retrieval against GraphRAG on a synthetic corpus.

Run: python -m bench.run
The corpus is generated, with a fixed seed. Two-hop questions need a fact from
two different chunks. Token counts are estimated as characters / 4.
"""
from __future__ import annotations

import random
import statistics
import time

from crewrag.graph_store import GraphStore
from crewrag.store import DocStore

N, K = 100, 4


def corpus(seed: int = 7):
    rng = random.Random(seed)
    docs, one_hop, two_hop = [], [], []
    for i in range(N):
        person, project = f"Engineer{i}", f"Project{i}"
        lead = f"{person} leads {project} and reports progress every week."
        db = rng.choice(["Postgres", "Redis", "MongoDB", "Cassandra"])
        uses = f"{project} stores its records in {db} and is deployed by release train {rng.randint(1, 9)}."
        docs += [lead, uses]
        one_hop.append((f"Who leads {project}?", [lead]))
        two_hop.append((f"Which database is used by the work that {person} leads?", [lead, uses]))
    rng.shuffle(docs)
    return docs, one_hop, two_hop


def evaluate(store, questions):
    recall, times, tokens = [], [], []
    for question, gold in questions:
        start = time.perf_counter()
        hits = store.search(question, k=K)
        times.append((time.perf_counter() - start) * 1000)
        texts = [h["text"] for h in hits]
        recall.append(sum(g in texts for g in gold) / len(gold))
        tokens.append(sum(len(t) for t in texts) / 4)
    times.sort()
    return (statistics.mean(recall), statistics.median(times),
            times[int(0.95 * len(times)) - 1], statistics.mean(tokens))


def main():
    docs, one_hop, two_hop = corpus()
    print(f"| Retriever | Questions | recall@{K} | p50 ms | p95 ms | context tokens |")
    print("|---|---|---|---|---|---|")
    for name, cls in (("vector", DocStore), ("graph", GraphStore)):
        store = cls(collection=f"bench_{name}")
        for i, doc in enumerate(docs):
            store.add(doc, f"d{i}")
        for label, qs in (("one-hop", one_hop), ("two-hop", two_hop)):
            r, p50, p95, tok = evaluate(store, qs)
            print(f"| {name} | {label} | {r:.3f} | {p50:.2f} | {p95:.2f} | {tok:.0f} |")


if __name__ == "__main__":
    main()
