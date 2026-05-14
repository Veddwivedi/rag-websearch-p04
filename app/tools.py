# app/tools.py
"""
Three tools available to the ReAct agent.
All tools must:
  1. Use @tool decorator — makes them discoverable and callable by the agent
  2. Have type hints — defines the argument schema for the LLM
  3. Return a string — agents read results as text
  4. Never raise — catch all exceptions and return error strings
"""

import os
from datetime import datetime
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

load_dotenv()

CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma_db")


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 1 — Web Search (DuckDuckGo, free, no API key)
# ══════════════════════════════════════════════════════════════════════════════

@tool("web_search")
def web_search(query: str) -> str:
    """Search the internet for real-time, current information about any topic.
    Use this tool when the question requires:
    - Current news, recent events, or information from the last days/weeks
    - Current prices, stock values, or market data
    - Recently released AI models, software versions, or products
    - Today's date, weather, or anything that changes over time
    - Information not available in the local knowledge base
    Do NOT use for fundamental AI/ML concepts — use search_knowledge_base instead.
    Input: a specific search query string (3-10 words works best).
    Returns: top 5 web results with title, URL, and summary for each."""

    # Why the long docstring: the agent reads this to decide WHEN to call this
    # tool. Clear boundaries (use for X, not for Y) lead to reliable tool selection.

    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            # text() returns a generator — list() materialises all results
            results = list(ddgs.text(query, max_results=5))

        if not results:
            return f"No web results found for: '{query}'. Try rephrasing the query."

        formatted = []
        for i, r in enumerate(results, 1):
            formatted.append(
                f"Result {i}:\n"
                f"Title:   {r.get('title', 'No title')}\n"
                f"URL:     {r.get('href', 'No URL')}\n"
                f"Summary: {r.get('body', 'No summary')}"
            )

        return f"Web search results for '{query}':\n\n" + "\n\n---\n\n".join(formatted)

    except ImportError:
        return "ddgs package not installed. Run: pip install ddgs"
    except Exception as e:
        # Never raise — always return a string. A raised exception crashes the
        # agent's ReAct loop and the user gets an uninformative error message.
        return f"Web search failed for '{query}': {str(e)}"


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 2 — RAG Search (ChromaDB + Ollama embeddings)
# ══════════════════════════════════════════════════════════════════════════════

def _load_retriever(k: int = 4):
    """
    Internal helper — loads ChromaDB from disk.
    Prefixed _ to signal it is NOT a tool (agents never call this directly).
    Called by search_knowledge_base() below.

    Why not module-level:
      Loading ChromaDB takes ~1 second. Doing it at import time adds startup
      cost to every test import. Deferring to function call keeps imports fast.
    """
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    return db.as_retriever(search_type="similarity", search_kwargs={"k": k})


@tool("search_knowledge_base")
def search_knowledge_base(query: str) -> str:
    """Search the local AI knowledge base for information about AI agents,
    LangGraph, LangChain, CrewAI, RAG, LLMs, vector databases, MCP,
    Streamlit, and related AI/ML topics.
    Use this tool FIRST for questions about AI fundamentals, ML concepts,
    or topics that don't require up-to-date information.
    Do NOT use for current news, recent events, or time-sensitive information
    — use the web search tool for those.
    Input: a specific search query about an AI/ML topic.
    Returns: relevant passages from the knowledge base with source attribution."""
    try:
        retriever = _load_retriever(k=4)
        docs = retriever.invoke(query)

        if not docs:
            return (
                f"No relevant information found in the knowledge base for: '{query}'. "
                "Consider using the web search tool for this question."
            )

        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "knowledge_base.txt")
            results.append(f"Result {i} (from {source}):\n{doc.page_content}")

        return f"Knowledge base results for '{query}':\n\n" + "\n\n---\n\n".join(results)

    except Exception as e:
        return f"Knowledge base search failed: {str(e)}"


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 3 — Get current date
# ══════════════════════════════════════════════════════════════════════════════

@tool("get_current_date")
def get_current_date(placeholder: str = "now") -> str:
    """Get today's date and the current time.
    Use this tool whenever the user asks about the current date, today's date,
    what day it is, the current time, or when you need to know the date to
    answer a time-relative question (e.g. 'what happened this week').
    Input: any string (e.g. 'now') — the input is not used, just call the tool.
    Returns: the current date and time in a clear human-readable format."""

    # Why a 'placeholder' argument:
    # LangGraph's tool-calling system requires at least one argument in the
    # function signature to generate a valid tool call schema. A 'placeholder'
    # with a default value satisfies this requirement while keeping usage simple.
    # The agent just calls get_current_date(placeholder="now") and gets the date.

    now = datetime.now()
    return (
        f"Current date and time:\n"
        f"Date: {now.strftime('%A, %B %d, %Y')}\n"
        f"Time: {now.strftime('%I:%M %p')}\n"
        f"ISO:  {now.isoformat()}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Tool registry — imported by agent.py
# ══════════════════════════════════════════════════════════════════════════════
ALL_TOOLS = [web_search, search_knowledge_base, get_current_date]