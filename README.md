# RAG + Web Search Agent — Project 04

A conversational AI research assistant that combines a **local RAG knowledge base** with **live web search**. Built with LangGraph, FastAPI, ChromaDB, Groq, and Streamlit — fully containerized with Docker Compose.

---

## What it does

The agent decides at runtime whether to answer from a local ChromaDB knowledge base or fetch live results from the web, then synthesizes a response. It maintains multi-turn conversation history per session.

**Three tools available to the agent:**

| Tool | When used | Backend |
|---|---|---|
| `search_knowledge_base` | AI/ML fundamentals, frameworks, concepts | ChromaDB + Ollama embeddings |
| `web_search` | Current news, recent releases, live data | DuckDuckGo (free, no API key) |
| `get_current_date` | Date/time questions | System clock |

---

## Architecture

```
Browser / API client
        │
        ▼
Streamlit UI (port 8501)
        │  HTTP
        ▼
FastAPI backend (port 8003)
        │
        ▼
LangGraph ReAct Agent  ─── MemorySaver (in-process, per session_id)
        │
   ┌────┴────────────────────────┐
   ▼                             ▼
DuckDuckGo                 ChromaDB (chroma_db/)
web_search                 + Ollama nomic-embed-text
                           (search_knowledge_base)
```

**Stack:**

- **LLM:** Groq `llama-3.1-8b-instant` (generation)
- **Embeddings:** Ollama `nomic-embed-text` (local)
- **Vector store:** ChromaDB (persisted to disk)
- **Agent framework:** LangGraph `create_react_agent`
- **API:** FastAPI + Uvicorn
- **UI:** Streamlit

---

## Project layout

```
rag-websearch-p04/
├── app/
│   ├── agent.py       # LangGraph ReAct agent + MemorySaver
│   ├── api.py         # FastAPI endpoints
│   ├── tools.py       # web_search, search_knowledge_base, get_current_date
│   ├── ingest.py      # document ingestion pipeline
│   └── retriever.py   # ChromaDB retriever helper
├── data/              # Drop .txt or .pdf files here before ingesting
├── chroma_db/         # Persisted vector store (auto-created on ingest)
├── streamlit_app.py   # Streamlit chat UI
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## Quick start (Docker)

### 1. Get a Groq API key

Sign up for free at [console.groq.com](https://console.groq.com) and create an API key.

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and set your GROQ_API_KEY
```

`.env` variables:

```
GROQ_API_KEY=gsk_...          # required
OLLAMA_BASE_URL=http://ollama-p04:11434   # set automatically in Docker
CHROMA_PATH=chroma_db
DATA_PATH=data
API_URL=http://agent-api-p04:8003
```

### 3. Add documents to the knowledge base

Drop `.txt` or `.pdf` files into the `data/` directory. These will be embedded and stored in ChromaDB on first startup.

### 4. Start all services

```bash
docker compose up --build
```

Docker Compose starts three services in order:

1. **ollama** — pulls `nomic-embed-text` on first run (takes a few minutes)
2. **agent-api** — runs ingestion if `chroma_db/` doesn't exist, then starts FastAPI
3. **streamlit** — starts after FastAPI is healthy

### 5. Open the UI

- **Chat UI:** http://localhost:8501
- **API docs:** http://localhost:8003/docs

---

## API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check — returns stack info |
| `POST` | `/chat` | Send a message, get a response |
| `GET` | `/history/{session_id}` | Fetch conversation history |
| `DELETE` | `/history/{session_id}` | Clear conversation memory |

**Example chat request:**

```bash
curl -X POST http://localhost:8003/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is RAG?", "session_id": ""}'
```

Multi-turn conversation: reuse the `session_id` returned in the first response.

---

## Running locally (without Docker)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start Ollama locally and pull the embedding model
ollama serve
ollama pull nomic-embed-text

# 3. Ingest documents
python -m app.ingest

# 4. Start FastAPI
uvicorn app.api:app --host 0.0.0.0 --port 8003 --reload

# 5. Start Streamlit (separate terminal)
streamlit run streamlit_app.py
```

---

## Re-ingesting the knowledge base

To rebuild the vector store with new documents:

```bash
# Add/update files in data/, then:
python -m app.ingest
# Or inside Docker:
docker compose exec agent-api python -m app.ingest
```

The existing `chroma_db/` directory is wiped and rebuilt from scratch.

---

## Dependencies

| Package | Purpose |
|---|---|
| `langgraph` | ReAct agent loop + MemorySaver |
| `langchain-groq` | Groq LLM integration |
| `langchain-ollama` | Ollama embeddings |
| `langchain-chroma` | ChromaDB vector store |
| `ddgs` | DuckDuckGo web search |
| `fastapi` + `uvicorn` | REST API backend |
| `streamlit` | Chat UI |
| `chromadb` | Vector database |
| `pypdf` | PDF loading for ingestion |
