import streamlit as st
from agent import run_agent
import json
import os

# ------------------------
# Page Config
# ------------------------

st.set_page_config(
    page_title="Agentic Research Assistant",
    page_icon="🤖",
    layout="wide"
)

# ------------------------
# Tool Icons
# ------------------------

tool_icons = {
    "search": "🔎",
    "rag": "📄",
    "calculator": "🧮",
    "sql": "🗄️",
    "planner": "🧭",
    "none": "💬"
}

# ------------------------
# Session State
# ------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []
if "memories" not in st.session_state:
    st.session_state.memories = []
   
# ------------------------
# Title
# ------------------------

st.title("🤖 Agentic Research Assistant")

st.caption(
    "Multi-tool AI Assistant with Search, RAG, SQL, Planning and Memory"
)
col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Messages",
        len(st.session_state.messages)
    )

with col2:
    memory_count = 0

    if st.session_state.memories:

        if isinstance(
            st.session_state.memories,
            str
        ):
            memory_count = len(
                st.session_state.memories.split("\n")
            )

        else:
            memory_count = len(
                st.session_state.memories
            )

    st.metric(
        "Memories",
        memory_count
    )

with col3:
    st.metric(
        "Tools",
        5
    )
# ------------------------
# Sidebar
# ------------------------

with st.sidebar:

    st.title("🧭 Agent Info")

    st.markdown("### Available Tools")

    st.write("🔎 Search")
    st.write("📄 RAG")
    st.write("🧮 Calculator")
    st.write("🗄️ SQL")
    st.write("🧭 Planner")

    st.markdown("---")

    st.markdown("### 📚 Knowledge Base")
    if os.path.exists("uploaded_docs"):

        pdfs = os.listdir("uploaded_docs")

        if pdfs:

            st.markdown("#### Indexed PDFs")

            for pdf in pdfs:

                st.write(f"📄 {pdf}")
    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"]
    )

    if uploaded_file:

        os.makedirs(
            "uploaded_docs",
            exist_ok=True
        )

        pdf_path = os.path.join(
            "uploaded_docs",
            uploaded_file.name
        )

        with open(pdf_path, "wb") as f:

            f.write(
                uploaded_file.getbuffer()
            )

        st.success(
            f"Loaded: {uploaded_file.name}"
        )

        if st.button("📄 Index PDF"):

            try:

                from rag import (
                    load_pdf,
                    chunk_text,
                    create_embeddings,
                    index
                )

                text = load_pdf(pdf_path)

                chunks = chunk_text(text)

                embeddings = create_embeddings(
                    chunks
                )

                vectors = []

                for i, (
                    chunk,
                    embedding
                ) in enumerate(
                    zip(chunks, embeddings)
                ):

                    vectors.append(
                        {
                            "id": f"{uploaded_file.name}_{i}",
                            "values": embedding.tolist(),
                            "metadata": {
                                "text": chunk,
                                "source": uploaded_file.name,
                                "chunk_id": i
                            }
                        }
                    )

                index.upsert(vectors)

                st.success(
                    "PDF indexed successfully!"
                )

            except Exception as e:

                st.error(
                    f"Indexing failed: {e}"
                )
    # ------------------------
    # Memory Section
    # ------------------------

    st.markdown("---")

    st.markdown("### 🧠 Memory")

    if (
        "memories" in st.session_state
        and st.session_state.memories
    ):

        if isinstance(
            st.session_state.memories,
            str
        ):

            st.text(
                st.session_state.memories
            )

        else:

            for memory in (
                st.session_state.memories
            ):

                st.info(memory)

    else:

        st.caption(
            "No memories retrieved yet."
        )   
    st.markdown("---")

    st.write(
        f"💬 Messages: {len(st.session_state.messages)}"
    )

    if st.button("🗑 Clear Chat"):

        st.session_state.messages = []

        st.rerun()

# ------------------------
# Display Chat History
# ------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if (
            message["role"] == "assistant"
            and "tool" in message
        ):

            st.caption(
                f"{tool_icons.get(message['tool'],'🤖')} "
                f"Tool Used: {message['tool']}"
            )

        st.markdown(
            message["content"]
        )

# ------------------------
# User Input
# ------------------------

query = st.chat_input(
    "Ask a question..."
)

if query:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message("user"):

        st.markdown(query)

    with st.chat_message("assistant"):

        with st.spinner(
            "Agent is reasoning..."
        ):

            result = run_agent(query)

        tool = result["tool"]
        answer = result["answer"]
        plan = result.get("plan")
        rag_chunks = result.get(
          "rag_chunks"
        )
        memories = result.get(
            "memories",
            []
        )
        rewritten_query = result.get(
            "rewritten_query",
            query
        )
        st.session_state.memories = memories
        if rewritten_query != query:

            st.caption(
                f"🔄 Rewritten as: {rewritten_query}"
            )
        st.caption(
            f"{tool_icons.get(tool,'🤖')} "
            f"Tool Used: {tool}"
        )

        # ------------------------
        # Planner View
        # ------------------------

        if plan:

            st.markdown("## 🧭 Plan")

            try:

                if isinstance(
                    plan,
                    str
                ):
                    plan_steps = json.loads(
                        plan
                    )
                else:
                    plan_steps = plan

                for i, step in enumerate(
                    plan_steps,
                    start=1
                ):

                    icon = tool_icons.get(
                        step.get(
                            "tool",
                            ""
                        ),
                        "🔧"
                    )

                    st.markdown(
                        f"""
### {i}. {icon} {step['query']}
"""
                    )

            except Exception:

                st.code(plan)
        # ------------------------
        # RAG Sources
        # ------------------------

        if rag_chunks:

            st.markdown(
                "## 📄 Sources Used"
            )

            for chunk in rag_chunks:

                with st.expander(
                    f"{chunk['source']} | "
                    f"Chunk {chunk['chunk_id']} | "
                    f"Score {chunk['score']}"
                ):

                    st.write(
                        chunk["text"]
                    )
        # ------------------------
        # Final Answer
        # ------------------------

        st.markdown(
            "## 📌 Answer"
        )

        st.markdown(answer)

    st.session_state.messages.append(
    {
        "role": "assistant",
        "content": answer,
        "tool": tool,
        "plan": plan,
        "rag_chunks": rag_chunks
    }
)
    st.rerun()