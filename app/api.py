# app/api.py
"""
FastAPI backend for the ReAct web search agent.
Port: 8003 — avoids clash with P01(8000), P02(8001), P03(8002).

Endpoints:
  GET  /health                    — liveness check
  POST /chat                      — run agent for one message
  GET  /history/{session_id}      — get conversation history
  DELETE /history/{session_id}    — clear conversation history
"""

import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import uvicorn

from app.agent import run_agent, clear_session, memory

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Agent and memory are loaded at module import (agent.py).
    No heavy startup work needed here — just confirm everything is ready.
    """
    print("Web Search Agent API ready — LangGraph + Groq + DuckDuckGo + ChromaDB.")
    yield
    print("Shutting down.")


app = FastAPI(
    title="Web Search Agent API — Project 04",
    description=(
        "ReAct agent combining live web search and local RAG knowledge base. "
        "Multi-turn conversation via MemorySaver. "
        "Powered by LangGraph + Groq + DuckDuckGo + ChromaDB."
    ),
    version="4.0.0",
    lifespan=lifespan,
)


# ── Schemas ────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message:    str = Field(..., min_length=2, examples=["What is MCP?"])
    session_id: str = Field(
        default="",
        description="Conversation thread ID. Leave empty to get a new session. "
                    "Reuse the same ID to continue a conversation.",
    )


class ToolCallInfo(BaseModel):
    name:  str
    input: dict


class ChatResponse(BaseModel):
    answer:     str
    tool_calls: list[ToolCallInfo]
    session_id: str   # always returned so client can reuse it next turn


class HistoryMessage(BaseModel):
    role:    str   # "user" or "assistant"
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    messages:   list[HistoryMessage]
    count:      int


# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status":       "ok",
        "llm":          "groq/llama-3.1-8b-instant",
        "embeddings":   "ollama/nomic-embed-text",
        "vector_store": "chromadb",
        "web_search":   "duckduckgo (free)",
        "framework":    "langgraph/create_react_agent",
        "memory":       "MemorySaver (in-process)",
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send one message to the agent and get a response.

    session_id flow:
      - If client sends empty session_id → server generates a new UUID and returns it.
      - Client stores the returned session_id and sends it in the next request.
      - Server uses it to look up conversation history from MemorySaver.

    This enables stateless clients (Streamlit, mobile apps) to have stateful
    conversations — the server holds the state, the client just tracks the ID.
    """
    # Generate a session ID if the client didn't provide one
    session_id = request.session_id or str(uuid.uuid4())

    try:
        result = run_agent(request.message, session_id)

        tool_calls = [
            ToolCallInfo(name=tc["name"], input=tc["input"])
            for tc in result.get("tool_calls", [])
        ]

        return ChatResponse(
            answer=result["answer"],
            tool_calls=tool_calls,
            session_id=session_id,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history/{session_id}", response_model=HistoryResponse)
async def get_history(session_id: str):
    """
    Return the full conversation history for a session.
    Useful for debugging and for restoring chat history after page refresh.
    """
    try:
        # MemorySaver stores state as a checkpoint dict
        # The messages are in state["channel_values"]["messages"]
        checkpoint = memory.get({"configurable": {"thread_id": session_id}})
        if not checkpoint:
            return HistoryResponse(session_id=session_id, messages=[], count=0)

        raw_messages = checkpoint.get("channel_values", {}).get("messages", [])
        messages = []
        for msg in raw_messages:
            msg_type = type(msg).__name__
            if msg_type == "HumanMessage":
                messages.append(HistoryMessage(role="user", content=msg.content))
            elif msg_type == "AIMessage" and msg.content and not getattr(msg, "tool_calls", None):
                messages.append(HistoryMessage(role="assistant", content=msg.content))

        return HistoryResponse(
            session_id=session_id,
            messages=messages,
            count=len(messages),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/history/{session_id}")
async def delete_history(session_id: str):
    """Clear conversation memory for a session — starts fresh next message."""
    success = clear_session(session_id)
    return {"cleared": success, "session_id": session_id}


if __name__ == "__main__":
    uvicorn.run("app.api:app", host="0.0.0.0", port=8003, reload=True)