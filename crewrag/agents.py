"""Supervisor + three worker agents orchestrated as a LangGraph state machine.

supervisor  -> picks the next worker (LLM, JSON output, validated)
retriever   -> pulls chunks from Qdrant
analyst     -> condenses the chunks into notes
writer      -> writes a cited answer
State is checkpointed per thread_id, so follow-up questions see earlier turns.
"""
from __future__ import annotations

import json
import operator
from typing import Annotated, TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from .llm import get_llm
from .store import DocStore

WORKERS = ("retriever", "analyst", "writer")
MAX_STEPS = 8


class CrewState(TypedDict, total=False):
    question: str
    history: Annotated[list[dict], operator.add]  # persists across turns
    context: list[dict]
    analysis: str
    answer: str
    done: list[str]
    next: str
    trace: list[str]
    steps: int


SUPERVISOR = ChatPromptTemplate.from_messages([
    ("system", "ROLE: supervisor. Choose the next worker from {workers} or FINISH. "
               "Reply with JSON {{\"next\": ..., \"reason\": ...}} only."),
    ("human", "QUESTION: {question}\nDONE: {done}\nHAS_ANSWER: {has_answer}"),
])
ANALYST = ChatPromptTemplate.from_messages([
    ("system", "ROLE: analyst. Summarise the facts in CONTEXT that answer the question. Cite as [n]."),
    ("human", "QUESTION: {question}\nCONTEXT:\n{context}"),
])
WRITER = ChatPromptTemplate.from_messages([
    ("system", "ROLE: writer. Answer only from CONTEXT, cite sources as [n]. "
               "If the answer is not there, say so. Earlier turns: {history}"),
    ("human", "QUESTION: {question}\nCONTEXT:\n{context}\nANALYSIS: {analysis}"),
])


def _fmt(ctx: list[dict]) -> str:
    return "\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(ctx))


def build_graph(store: DocStore, provider: str | None = None):
    llm = get_llm(provider)

    def supervisor(state: CrewState) -> dict:
        done = state.get("done", [])
        steps = state.get("steps", 0) + 1
        if steps > MAX_STEPS:
            return {"next": "FINISH", "steps": steps, "trace": state.get("trace", []) + ["supervisor: step limit"]}
        raw = (SUPERVISOR | llm).invoke({
            "workers": list(WORKERS), "question": state["question"],
            "done": json.dumps(done), "has_answer": bool(state.get("answer")),
        }).content
        try:
            nxt = json.loads(raw)["next"]
        except (ValueError, KeyError, TypeError):
            nxt = None
        if nxt not in (*WORKERS, "FINISH"):  # guard against bad routing
            nxt = next((w for w in WORKERS if w not in done), "FINISH")
        if nxt == "FINISH" and not state.get("answer"):
            nxt = "writer"
        return {"next": nxt, "steps": steps, "trace": state.get("trace", []) + [f"supervisor -> {nxt}"]}

    def retriever(state: CrewState) -> dict:
        hits = store.search(state["question"])
        return {"context": hits, "done": state.get("done", []) + ["retriever"], "trace": state.get("trace", []) + [f"retriever: {len(hits)} chunks"]}

    def analyst(state: CrewState) -> dict:
        notes = (ANALYST | llm).invoke({"question": state["question"], "context": _fmt(state.get("context", []))}).content
        return {"analysis": notes, "done": state.get("done", []) + ["analyst"], "trace": state.get("trace", []) + ["analyst: notes ready"]}

    def writer(state: CrewState) -> dict:
        hist = "; ".join(f"Q: {h['q']} A: {h['a']}" for h in state.get("history", [])[-3:]) or "none"
        ans = (WRITER | llm).invoke({
            "question": state["question"], "context": _fmt(state.get("context", [])),
            "analysis": state.get("analysis", ""), "history": hist,
        }).content
        return {"answer": ans, "done": state.get("done", []) + ["writer"],
                "history": [{"q": state["question"], "a": ans}], "trace": state.get("trace", []) + ["writer: answer written"]}

    g = StateGraph(CrewState)
    g.add_node("supervisor", supervisor)
    for name, fn in zip(WORKERS, (retriever, analyst, writer)):
        g.add_node(name, fn)
        g.add_edge(name, "supervisor")
    g.set_entry_point("supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["next"], {**{w: w for w in WORKERS}, "FINISH": END})
    return g.compile(checkpointer=MemorySaver())


def ask(graph, question: str, thread_id: str) -> dict:
    """Run one turn; per-turn fields are reset, history is kept by the checkpointer."""
    out = graph.invoke(
        {"question": question, "done": [], "answer": "", "analysis": "", "context": [], "steps": 0, "trace": []},
        config={"configurable": {"thread_id": thread_id}},
    )
    return {"answer": out["answer"], "sources": out.get("context", []), "trace": out.get("trace", []),
            "turns": len(out.get("history", []))}
