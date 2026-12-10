"""REST API for the crew."""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .agents import ask, build_graph
from .store import DocStore

app = FastAPI(title="crewrag", version="0.1.0")
store = DocStore()
graph = build_graph(store)


class DocIn(BaseModel):
    text: str = Field(min_length=1)
    source: str = "upload"


class ChatIn(BaseModel):
    question: str = Field(min_length=1)
    thread_id: str = "default"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents")
def add_document(doc: DocIn):
    return {"chunks": store.add(doc.text, doc.source)}


@app.post("/chat")
def chat(body: ChatIn):
    return ask(graph, body.question, body.thread_id)
