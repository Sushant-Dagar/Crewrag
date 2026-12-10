"""The same crew built with Google ADK: a coordinator LlmAgent that hands off
to specialist sub-agents. Run with `adk run adk_crew` (needs GOOGLE_API_KEY)."""
from __future__ import annotations

import os

from google.adk.agents import LlmAgent

from crewrag.store import DocStore

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
_store = DocStore(collection="adk_docs")


def search_documents(query: str) -> dict:
    """Search the Qdrant document store and return the top matching chunks."""
    return {"results": _store.search(query)}


def add_document(text: str, source: str = "chat") -> dict:
    """Add a document to the Qdrant store so later questions can use it."""
    return {"chunks": _store.add(text, source)}


researcher = LlmAgent(
    name="researcher",
    model=MODEL,
    description="Finds relevant passages in the document store.",
    instruction="Call search_documents with the user's question and report the passages with their numbers.",
    tools=[search_documents],
    output_key="research",
)

writer = LlmAgent(
    name="writer",
    model=MODEL,
    description="Writes the final cited answer from the research.",
    instruction="Answer using only the research in state ({research?}). Cite passages as [n]. "
                "If the answer is missing, say so.",
)

root_agent = LlmAgent(
    name="coordinator",
    model=MODEL,
    description="Routes each request to the right specialist.",
    instruction="For questions about documents, transfer to researcher, then to writer. "
                "If the user pastes a document, call add_document first.",
    tools=[add_document],
    sub_agents=[researcher, writer],
)
