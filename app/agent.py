# app/agent.py
"""
Builds and runs the LangGraph ReAct agent.

Uses create_react_agent (prebuilt) instead of a custom StateGraph because:
  - Standard tool-using behaviour: no custom routing needed
  - Multi-turn conversation: MemorySaver handles session memory
  - System prompt: state_modifier sets agent persona and tool guidance
"""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

from app.tools import ALL_TOOLS

load_dotenv()

# ── LLM ────────────────────────────────────────────────────────────────────────
# temperature=0.1: slight creativity for natural conversational responses.
# tool_choice is handled by Groq's built-in function calling — no extra config needed.
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1,
    api_key=os.getenv("GROQ_API_KEY"),
)

# ── Memory ─────────────────────────────────────────────────────────────────────
# MemorySaver: in-process dict keyed by thread_id.
# Loaded once at module level — shared across all API requests.
# Thread safety: LangGraph's MemorySaver uses a lock internally — safe for FastAPI.
memory = MemorySaver()

# ── System prompt ──────────────────────────────────────────────────────────────
# This message is prepended to EVERY invoke() call for EVERY thread.
# It establishes the agent's persona and tool-selection strategy.
# Clear guidance on when to use each tool is the single biggest factor
# in agent reliability — vague prompts lead to wrong tool choices.
SYSTEM_PROMPT = """You are a helpful AI research assistant with access to two
information sources and a date tool.

TOOL SELECTION GUIDE:
━━━━━━━━━━━━━━━━━━━
Use search_knowledge_base FIRST for:
  • Fundamental AI/ML concepts (RAG, LLMs, transformers, embeddings)
  • LangChain, LangGraph, CrewAI, MCP, Streamlit concepts
  • How agents, tools, and frameworks work
  • General machine learning theory

Use web_search for:
  • Current news and recent events (last days/weeks/months)
  • Latest AI model releases or version updates
  • Real-time information that changes over time
  • Anything not found in the knowledge base

Use get_current_date when:
  • The user asks what today's date or time is
  • You need the current date to answer a time-relative question

RESPONSE STYLE:
  • Be concise and direct. Cite your source (knowledge base or web).
  • For web results, always include the URL so the user can read more.
  • If a question needs both local and web sources, use both tools.
  • If you cannot find an answer, say so clearly instead of guessing."""

# ── Build the agent ────────────────────────────────────────────────────────────
# create_react_agent builds this internal graph automatically:
#   START → agent_node → (has tool_calls?) → tools_node → agent_node → ...
#                     → (no tool_calls)   → END
agent_executor = create_react_agent(
    model=llm,
    tools=ALL_TOOLS,
    checkpointer=memory,
    prompt=SystemMessage(content=SYSTEM_PROMPT),
)


# ── Public interface ───────────────────────────────────────────────────────────
def run_agent(question: str, session_id: str = "default") -> dict:
    """
    Run the ReAct agent for a single question in a given conversation session.

    Args:
        question:   The user's question.
        session_id: Conversation thread identifier. All questions with the same
                    session_id share memory (multi-turn conversation).

    Returns:
        {
          "answer":     str — the agent's final text response,
          "tool_calls": list[dict] — tools called with their inputs,
          "session_id": str — echoed back for API response
        }

    Why config = {"configurable": {"thread_id": session_id}}:
      This is LangGraph's way of passing per-invocation configuration.
      The checkpointer uses thread_id as the key to store/retrieve history.
      Different thread_ids are completely isolated — no cross-contamination.
    """
    config = {"configurable": {"thread_id": session_id}}

    result = agent_executor.invoke(
        {"messages": [HumanMessage(content=question)]},
        config=config,
    )

    # ── Extract final answer ───────────────────────────────────────────────────
    # result["messages"] contains the full conversation turn:
    # [HumanMessage("What is RAG?"),
    #  AIMessage(tool_calls=[{"name": "search_knowledge_base", ...}]),
    #  ToolMessage("RAG retrieves relevant documents..."),
    #  AIMessage("RAG stands for Retrieval-Augmented Generation...")]
    # The last AIMessage is always the final answer.
    all_messages = result.get("messages", [])

    # Find where the current turn starts: the last HumanMessage in the list.
    # Everything from that index onward belongs to this invocation only —
    # earlier messages are prior turns stored by MemorySaver.
    current_turn_start = 0
    for i, msg in enumerate(all_messages):
        if type(msg).__name__ == "HumanMessage":
            current_turn_start = i
    messages = all_messages[current_turn_start:]

    answer = ""
    for msg in reversed(messages):
        if hasattr(msg, "content") and msg.content and not getattr(msg, "tool_calls", None):
            answer = msg.content
            break

    # ── Extract tool calls ─────────────────────────────────────────────────────
    # Only from the current turn so the API response doesn't leak historical calls.
    tool_calls = []
    for msg in messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_calls.append({
                    "name":  tc.get("name", "unknown"),
                    "input": tc.get("args", {}),
                })

    return {
        "answer":     answer or "I was unable to generate a response. Please try again.",
        "tool_calls": tool_calls,
        "session_id": session_id,
    }


def clear_session(session_id: str) -> bool:
    """
    Clear the conversation history for a given session.

    Why this is useful:
      Users may want to start a fresh conversation without changing their session ID.
      This wipes the MemorySaver entry for that thread_id.
    """
    try:
        # MemorySaver stores threads in .storage dict
        if hasattr(memory, "storage") and session_id in memory.storage:
            del memory.storage[session_id]
            return True
        return False
    except Exception:
        return False