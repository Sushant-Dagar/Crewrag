# crewrag

A supervisor-led multi-agent RAG service. A supervisor agent decides which worker runs next; the workers retrieve from Qdrant, analyse the passages and write a cited answer. Conversation memory is kept per `thread_id`, so follow-up questions see earlier turns. The same crew is also built with Google ADK.

## How it works

```
            ┌────────────┐
  question →│ supervisor │──► FINISH → answer
            └─────┬──────┘
        ┌─────────┼──────────┐
        ▼         ▼          ▼
   retriever   analyst     writer
   (Qdrant)   (notes)   (cited answer)
        └─────────┴──────────┘
          each hands back to the supervisor
```

- **Orchestration:** a LangGraph `StateGraph`. The supervisor asks the LLM for the next worker as JSON. If the output is invalid it falls back to the next worker that hasn't run, and a step limit stops loops.
- **Memory:** a LangGraph checkpointer keyed by `thread_id` keeps the conversation history. Per-turn fields (context, trace) reset each question.
- **Retrieval:** a LangChain `RecursiveCharacterTextSplitter` chunks the documents, which are stored in Qdrant (in-memory by default, or a server via `QDRANT_URL`).
- **Prompts:** LangChain `ChatPromptTemplate`s. The model is swappable with `LLM_PROVIDER=fake|gemini|openai`.
- **Google ADK:** `adk_crew/` builds the same crew with ADK, as a coordinator `LlmAgent` that transfers to `researcher` (with a Qdrant search tool) and `writer` sub-agents.

The default `fake` provider is deterministic, so the API and tests run without an API key. The embedder is an offline hashing embedder; swap in a real embedding model for production use.

## Run

```bash
pip install -r requirements-dev.txt
pytest -q                                  # 6 tests, no API key needed
uvicorn crewrag.api:app --reload
```

```bash
curl -X POST localhost:8000/documents -H 'content-type: application/json' \
  -d '{"text": "Refunds are allowed within 30 days of purchase.", "source": "policy.md"}'
curl -X POST localhost:8000/chat -H 'content-type: application/json' \
  -d '{"question": "What is the refund window?", "thread_id": "u1"}'
```

The response includes the answer, its sources and the routing trace (`supervisor -> retriever`, ...).

With Docker (API + Qdrant server):

```bash
docker compose up --build
```

With a real model: `pip install langchain-google-genai`, then set `LLM_PROVIDER=gemini` and `GOOGLE_API_KEY`.

ADK version: `GOOGLE_API_KEY=... adk run adk_crew`

## API

| Method | Path | Body |
| --- | --- | --- |
| GET | `/health` | none |
| POST | `/documents` | `{"text", "source"}` |
| POST | `/chat` | `{"question", "thread_id"}` |

## CI

GitHub Actions runs the tests and builds the Docker image on every push and pull request.

## GraphRAG and benchmark

`crewrag/graph_store.py` adds a knowledge-graph retriever. Chunks are linked to the entities they mention, and a query follows rare shared entities to reach facts that vector search misses. It is a library class (`GraphStore`); the API still uses `DocStore`.

`python -m bench.run` compares the two on 200 generated chunks:

| Retriever | Questions | recall@4 |
|---|---|---|
| vector | one-hop | 0.980 |
| vector | two-hop | 0.460 |
| graph | one-hop | 1.000 |
| graph | two-hop | 1.000 |

The script also reports latency and estimated context tokens per query.

Limits: the corpus is synthetic and built around entity links, entity extraction is a capitalisation heuristic, and the vector baseline uses the offline hashing embedder. These numbers do not predict results on real documents.
