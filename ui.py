import streamlit as st
import requests

st.set_page_config(page_title="OMS AI Teammate", layout="wide")

API_URL = "http://localhost:8000/query"

st.title("🤖 OMS AI Teammate")
st.write("Ask anything about the OMS codebase. Powered by Local RAG + Ollama.")

# -----------------------------------------------------
# Session chat history
# -----------------------------------------------------
if "chat" not in st.session_state:
    st.session_state.chat = []


# -----------------------------------------------------
# User Input
# -----------------------------------------------------
query = st.text_input("Ask your question:")

if query:
    st.session_state.chat.append(("user", query))

    with st.spinner("Thinking..."):
        try:
            resp = requests.post(API_URL, json={"query": query, "top_k": 10})
            data = resp.json()

            answer = data.get("response", "")
            snippets = data.get("snippets", [])
            sources = data.get("sources", [])
            field_locations = data.get("field_locations", {})
        except Exception as e:
            answer = f"⚠️ Error: {e}"
            snippets, sources, field_locations = [], [], {}

    st.session_state.chat.append(
        ("assistant", (answer, snippets, sources, field_locations))
    )


# -----------------------------------------------------
# Render Chat History
# -----------------------------------------------------
for role, content in st.session_state.chat:
    if role == "user":
        st.markdown(f"**🧑 You:** {content}")
        continue

    answer, snippets, sources, field_locations = content
    st.markdown(f"**🤖 AI:** {answer}")

    # -----------------------------------------------------
    # 1. SHOW RAG SNIPPETS
    # -----------------------------------------------------
    if snippets:
        st.markdown("### 🔍 Relevant Code Snippets")
        for snip in snippets:
            file_path = snip.get("source")
            text = snip.get("text")

            st.markdown(f"**File:** `{file_path}`")
            st.code(text, language="java")

    # -----------------------------------------------------
    # 2. SHOW FIELD LOCATIONS (THE IMPORTANT PART)
    # -----------------------------------------------------
    if field_locations:
        st.markdown("### 📌 Field-Level Matches (Exact Lines Found)")
        for file, hits in field_locations.items():
            st.markdown(f"#### 📁 `{file}`")
            for h in hits:
                line_no = h.get("line_no")
                line = h.get("line")
                context = h.get("context", "")

                st.markdown(f"**Line {line_no}:**")
                st.code(line, language="java")

                # Show context if present
                if context:
                    st.markdown("Context:")
                    st.code(context, language="java")

    # -----------------------------------------------------
    # 3. SHOW SOURCE FILES
    # -----------------------------------------------------
    if sources:
        st.markdown("### 📂 Source Files Used")
        for s in sources:
            st.markdown(f"- `{s}`")

    st.markdown("---")
