import os
import sys
from pathlib import Path

import streamlit as st

# Allow importing rag_engine from the same folder
sys.path.insert(0, str(Path(__file__).parent))
from rag_engine import build_index, generate_answer, load_documents, retrieve

# Load .env when running locally (ignored on Streamlit Cloud)
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

# Bundled sample documents ship with the repo
DEFAULT_CORPUS = str(Path(__file__).parent / "documents")

def _get_api_key() -> str:
    """Return API key from st.secrets (Streamlit Cloud) or environment (local)."""
    try:
        return st.secrets.get("WCD_OPENAI_API_KEY", os.getenv("WCD_OPENAI_API_KEY", ""))
    except Exception:
        return os.getenv("WCD_OPENAI_API_KEY", "")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Local RAG", page_icon="📚", layout="wide")
st.title("📚 Local RAG Assistant")
st.caption("Ask questions about your documents — answers are grounded in retrieved text.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    folder_path = st.text_input(
        "Document folder",
        value=DEFAULT_CORPUS,
        help="Path to a folder containing .txt, .md, or .pdf files",
    )

    st.divider()

    chunk_size = st.slider("Chunk size (chars)", 200, 2000, 800, step=100,
                           help="Larger chunks give more context per retrieval; smaller chunks are more precise.")
    overlap = st.slider("Overlap (chars)", 0, 400, 100, step=50,
                        help="Characters repeated between consecutive chunks to avoid boundary splits.")
    top_k = st.slider("Retrieved chunks (top-k)", 1, 8, 3,
                      help="How many chunks to pass to the LLM as context.")

    st.divider()

    api_key = st.text_input(
        "OpenAI API Key",
        value=_get_api_key(),
        type="password",
        help="Required for GPT-4o-mini generation. On Streamlit Cloud, set WCD_OPENAI_API_KEY in App Settings → Secrets.",
    )

    st.divider()

    build_btn = st.button("🔨 Build Index", type="primary", use_container_width=True)

    if build_btn:
        folder = Path(folder_path)
        if not folder.exists():
            st.error(f"Folder not found:\n`{folder_path}`")
        else:
            status = st.empty()

            def _update(msg):
                status.info(msg)

            with st.spinner("Building index…"):
                docs = load_documents(folder_path)
                if not docs:
                    st.error("No .txt, .md, or .pdf files found in that folder.")
                else:
                    index, chunks, sources, embedder = build_index(
                        docs, chunk_size, overlap, progress_callback=_update
                    )
                    st.session_state.index = index
                    st.session_state.chunks = chunks
                    st.session_state.sources = sources
                    st.session_state.embedder = embedder
                    st.session_state.messages = []
                    st.session_state.index_info = {
                        "folder": folder_path,
                        "n_docs": len(docs),
                        "n_chunks": len(chunks),
                        "doc_names": [d["id"] for d in docs],
                    }
            status.empty()
            st.success(f"✅ {len(docs)} docs → {len(chunks)} chunks indexed")

    # Show currently loaded corpus info
    if "index_info" in st.session_state:
        info = st.session_state.index_info
        st.divider()
        st.caption(f"**Loaded:** `{Path(info['folder']).name}`")
        st.caption(f"{info['n_docs']} documents · {info['n_chunks']} chunks")
        with st.expander("Files"):
            for name in info["doc_names"]:
                st.caption(f"• {name}")

# ── Main chat area ────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "index" not in st.session_state:
    st.info("👈 Set a document folder and click **Build Index** to start chatting.")
    st.stop()

# Replay chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "citations" in msg:
            with st.expander("📎 Sources", expanded=False):
                for c in msg["citations"]:
                    st.markdown(
                        f"**{c['doc_id']}** — chunk #{c['chunk_index']} "
                        f"&nbsp;`score: {c['score']:.3f}`"
                    )
                    st.caption(c["text"][:300] + ("…" if len(c["text"]) > 300 else ""))
                    st.divider()

# Chat input
query = st.chat_input("Ask a question about your documents…")
if query:
    if not api_key:
        st.error("Enter your OpenAI API key in the sidebar.")
        st.stop()

    # Show user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Retrieve + generate
    with st.chat_message("assistant"):
        with st.spinner("Retrieving…"):
            results = retrieve(
                query,
                st.session_state.index,
                st.session_state.chunks,
                st.session_state.sources,
                st.session_state.embedder,
                top_k,
            )
        with st.spinner("Generating answer…"):
            answer = generate_answer(query, results, api_key)

        st.markdown(answer)

        with st.expander("📎 Sources", expanded=False):
            for r in results:
                st.markdown(
                    f"**{r['doc_id']}** — chunk #{r['chunk_index']} "
                    f"&nbsp;`score: {r['score']:.3f}`"
                )
                st.caption(r["text"][:300] + ("…" if len(r["text"]) > 300 else ""))
                st.divider()

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "citations": results,
    })
