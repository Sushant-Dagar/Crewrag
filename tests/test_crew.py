from fastapi.testclient import TestClient

from crewrag.agents import ask, build_graph
from crewrag.store import DocStore

DOC = (
    "Refund policy: customers can request a full refund within 30 days of purchase.\n\n"
    "Shipping: orders ship from Pune and arrive in 3 to 5 business days.\n\n"
    "Support hours: the help desk is open Monday to Saturday, 9am to 7pm IST."
)


def make():
    store = DocStore(collection="t")
    store.add(DOC, "policy.md")
    return store, build_graph(store, provider="fake")


def test_retrieval_ranks_relevant_chunk_first():
    store, _ = make()
    store.add("Unrelated note about the office plants and coffee machine.", "misc.md")
    top = store.search("how many days for a refund")[0]
    assert "refund" in top["text"].lower()


def test_supervisor_runs_every_worker_in_order():
    _, graph = make()
    out = ask(graph, "What is the refund window?", "t1")
    routes = [t.split("-> ")[1] for t in out["trace"] if t.startswith("supervisor ->")]
    assert routes == ["retriever", "analyst", "writer", "FINISH"]
    assert out["answer"].endswith("[1]")


def test_memory_is_kept_per_thread():
    _, graph = make()
    ask(graph, "What is the refund window?", "a")
    second = ask(graph, "And shipping time?", "a")
    other = ask(graph, "Support hours?", "b")
    assert second["turns"] == 2
    assert other["turns"] == 1
    assert len(second["trace"]) == 7  # trace resets each turn


def test_bad_supervisor_output_falls_back(monkeypatch):
    from crewrag import llm as llm_mod
    monkeypatch.setattr(llm_mod.FakeChatModel, "_route", staticmethod(lambda text: "not json"))
    _, graph = make()
    out = ask(graph, "What is the refund window?", "x")
    assert out["answer"]


def test_api_roundtrip():
    from crewrag.api import app
    c = TestClient(app)
    assert c.get("/health").json() == {"status": "ok"}
    assert c.post("/documents", json={"text": DOC, "source": "policy.md"}).json()["chunks"] >= 1
    r = c.post("/chat", json={"question": "When is support open?", "thread_id": "api"}).json()
    assert r["answer"] and r["sources"]


def test_adk_crew_builds():
    from adk_crew.agent import root_agent
    assert [a.name for a in root_agent.sub_agents] == ["researcher", "writer"]
