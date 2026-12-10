"""LLM providers behind one small interface.

Real providers come from LangChain integrations; the "fake" provider is a
deterministic stand-in so the graph, API and tests run with no API key.
"""
from __future__ import annotations

import json
import os
import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class FakeChatModel(BaseChatModel):
    """Rule-based chat model that understands the three prompts in agents.py."""

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kw) -> ChatResult:
        text = "\n".join(str(m.content) for m in messages)
        if "ROLE: supervisor" in text:
            out = self._route(text)
        elif "ROLE: analyst" in text:
            notes = re.findall(r"\[(\d+)\]", text.split("CONTEXT:", 1)[-1])
            out = f"Key points drawn from sources {', '.join(sorted(set(notes))) or 'none'}."
        else:  # writer
            ctx = text.split("CONTEXT:", 1)[-1].split("ANALYSIS:", 1)[0].strip()
            first = next((l for l in ctx.splitlines() if l.startswith("[")), "")
            out = f"{first[4:].strip()[:240]} [1]" if first else "I could not find that in the documents."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=out))])

    @staticmethod
    def _route(text: str) -> str:
        done = re.search(r"DONE: (.*)", text)
        done_set = set(json.loads(done.group(1))) if done else set()
        for step in ("retriever", "analyst", "writer"):
            if step not in done_set:
                return json.dumps({"next": step, "reason": f"{step} has not run yet"})
        return json.dumps({"next": "FINISH", "reason": "answer written"})


def get_llm(provider: str | None = None) -> BaseChatModel:
    provider = (provider or os.getenv("LLM_PROVIDER", "fake")).lower()
    if provider == "fake":
        return FakeChatModel()
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"), temperature=0)
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    raise ValueError(f"unknown provider: {provider}")
