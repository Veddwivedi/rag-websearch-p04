# streamlit_app.py
"""
Streamlit chat UI for the Web Search Agent.
Runs separately from FastAPI on port 8501 (Streamlit default).

Run with: streamlit run streamlit_app.py

Calls FastAPI at http://localhost:8003/chat for each message.
Stores chat history and session ID in st.session_state.
"""

import os
import uuid
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────────────────
API_URL = os.getenv("API_URL", "http://localhost:8003")

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── Initialise session state ───────────────────────────────────────────────────
# These run only on first page load — subsequent reruns skip the if-blocks.
if "session_id" not in st.session_state:
    # uuid4() generates a random unique ID — different each browser session
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    # messages is a list of dicts: {role, content, tool_calls}
    st.session_state.messages = []

if "api_error" not in st.session_state:
    st.session_state.api_error = None


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")

    st.caption(f"**Session ID:**\n`{st.session_state.session_id[:16]}...`")

    if st.button("🗑️ Clear conversation", use_container_width=True):
        # Delete history from FastAPI memory
        try:
            requests.delete(f"{API_URL}/history/{st.session_state.session_id}", timeout=5)
        except Exception:
            pass
        # Reset local state
        st.session_state.messages   = []
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.api_error  = None
        st.rerun()

    if st.button("🔄 New session", use_container_width=True):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages   = []
        st.session_state.api_error  = None
        st.rerun()

    st.divider()
    st.caption("**Tools available:**")
    st.markdown("""
    🌐 **Web Search** — DuckDuckGo (free)  
    📚 **Knowledge Base** — Local ChromaDB  
    📅 **Current Date** — System clock  
    """)

    st.divider()
    st.caption("**Stack:**")
    st.markdown("""
    LangGraph + Groq  
    ChromaDB + Ollama  
    FastAPI + Streamlit  
    """)


# ── Main chat area ─────────────────────────────────────────────────────────────
st.title("🤖 AI Research Assistant")
st.caption(
    "Combines live web search with a local AI knowledge base. "
    "Ask about AI concepts, current news, or anything else."
)

# Display API error if one occurred
if st.session_state.api_error:
    st.error(f"⚠️ {st.session_state.api_error}")

# Render all stored messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Show tool usage for assistant messages
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            tool_names = [tc["name"] for tc in msg["tool_calls"]]
            label = f"🔧 Tools used: {', '.join(tool_names)}"

            with st.expander(label, expanded=False):
                for tc in msg["tool_calls"]:
                    st.markdown(f"**Tool:** `{tc['name']}`")
                    if tc.get("input"):
                        for k, v in tc["input"].items():
                            st.markdown(f"**{k}:** {v}")
                    st.divider()

# ── Chat input (always at the bottom) ─────────────────────────────────────────
if prompt := st.chat_input("Ask me anything — I'll search the web or my knowledge base..."):
    # Clear any previous error
    st.session_state.api_error = None

    # Add and display user message immediately
    st.session_state.messages.append({
        "role":       "user",
        "content":    prompt,
        "tool_calls": [],
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    # Call FastAPI and display response
    with st.chat_message("assistant"):
        with st.spinner("Thinking — checking knowledge base and web..."):
            try:
                response = requests.post(
                    f"{API_URL}/chat",
                    json={
                        "message":    prompt,
                        "session_id": st.session_state.session_id,
                    },
                    timeout=90,   # agent may make multiple tool calls — allow 90s
                )
                response.raise_for_status()
                data = response.json()

                answer     = data.get("answer", "No response received.")
                tool_calls = data.get("tool_calls", [])

                # Update session_id in case server generated a new one
                if data.get("session_id"):
                    st.session_state.session_id = data["session_id"]

                # Display the answer
                st.markdown(answer)

                # Show tool calls if any were made
                if tool_calls:
                    tool_names = [tc["name"] for tc in tool_calls]
                    with st.expander(
                        f"🔧 Tools used: {', '.join(tool_names)}",
                        expanded=False,
                    ):
                        for tc in tool_calls:
                            st.markdown(f"**Tool:** `{tc['name']}`")
                            if tc.get("input"):
                                for k, v in tc["input"].items():
                                    st.markdown(f"**{k}:** {v}")
                            st.divider()

            except requests.exceptions.Timeout:
                answer     = "⏱️ The request timed out. The agent may be making multiple tool calls. Please try again."
                tool_calls = []
                st.error(answer)
                st.session_state.api_error = answer
            except requests.exceptions.ConnectionError:
                answer     = "🔌 Cannot connect to the API. Make sure FastAPI is running on port 8003."
                tool_calls = []
                st.error(answer)
                st.session_state.api_error = answer
            except Exception as e:
                answer     = f"❌ Error: {str(e)}"
                tool_calls = []
                st.error(answer)
                st.session_state.api_error = str(e)

    # Store assistant message in history
    st.session_state.messages.append({
        "role":       "assistant",
        "content":    answer,
        "tool_calls": tool_calls,
    })