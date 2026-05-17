from pathlib import Path

import faiss
import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer


# ── Document loading ──────────────────────────────────────────────────────────

def load_documents(folder_path: str) -> list[dict]:
    """Return a list of {"id": filename, "text": content} dicts from a folder.

    Supports .txt, .md, and .pdf files. PDF pages are joined with newlines.
    Files that fail to load are skipped with a printed warning.
    """
    folder = Path(folder_path)
    docs = []
    for path in sorted(folder.iterdir()):
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            try:
                text = path.read_text(encoding="utf-8", errors="ignore").strip()
                if text:
                    docs.append({"id": path.name, "text": text})
            except Exception as exc:
                print(f"Skipping {path.name}: {exc}")
        elif suffix == ".pdf":
            try:
                import pypdf
                reader = pypdf.PdfReader(str(path))
                text = "\n".join(
                    page.extract_text() or "" for page in reader.pages
                ).strip()
                if text:
                    docs.append({"id": path.name, "text": text})
            except Exception as exc:
                print(f"Skipping {path.name}: {exc}")
    return docs


# ── Chunking ─────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Split text into overlapping character-level chunks.

    The last chunk may be shorter than chunk_size.
    Raises ValueError if overlap >= chunk_size.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")
    chunks, position = [], 0
    while position < len(text):
        chunks.append(text[position: position + chunk_size])
        position += chunk_size - overlap
    return chunks


# ── Indexing ──────────────────────────────────────────────────────────────────

def build_index(
    raw_documents: list[dict],
    chunk_size: int = 800,
    overlap: int = 100,
    progress_callback=None,
) -> tuple:
    """Chunk every document, embed the chunks, and build a FAISS IndexFlatIP.

    Returns (index, chunks, chunk_sources, embedder).
    chunk_sources[i] is (doc_id, chunk_index_within_doc) for chunks[i].
    progress_callback(message: str) is called with status updates when provided.
    """
    def _update(msg):
        if progress_callback:
            progress_callback(msg)

    _update("Loading embedding model…")
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    all_chunks: list[str] = []
    all_sources: list[tuple[str, int]] = []

    _update("Chunking documents…")
    for doc in raw_documents:
        doc_chunks = chunk_text(doc["text"], chunk_size, overlap)
        for i, chunk in enumerate(doc_chunks):
            all_chunks.append(chunk)
            all_sources.append((doc["id"], i))

    _update(f"Embedding {len(all_chunks)} chunks…")
    embeddings = embedder.encode(
        all_chunks,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=64,
    ).astype(np.float32)

    _update("Building FAISS index…")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index, all_chunks, all_sources, embedder


# ── Retrieval ─────────────────────────────────────────────────────────────────

def retrieve(
    query: str,
    index,
    chunks: list[str],
    sources: list[tuple],
    embedder,
    top_k: int = 3,
) -> list[dict]:
    """Return the top-k most relevant chunks for a query.

    Each result is a dict with keys: text, doc_id, chunk_index, score.
    """
    q_emb = embedder.encode(query, normalize_embeddings=True).reshape(1, -1).astype(np.float32)
    distances, indices = index.search(q_emb, top_k)
    return [
        {
            "text": chunks[indices[0][rank]],
            "doc_id": sources[indices[0][rank]][0],
            "chunk_index": sources[indices[0][rank]][1],
            "score": float(distances[0][rank]),
        }
        for rank in range(top_k)
    ]


# ── Generation ────────────────────────────────────────────────────────────────

def generate_answer(query: str, results: list[dict], api_key: str) -> str:
    """Generate a grounded answer from retrieved chunks using GPT-4o-mini."""
    context = "\n\n---\n\n".join(
        f"[Source: {r['doc_id']} chunk #{r['chunk_index']}]\n{r['text']}"
        for r in results
    )
    system = (
        "You are a helpful assistant that answers questions using only the provided context. "
        "If the context does not contain enough information to answer, say so clearly. "
        "Always be concise."
    )
    user = f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
        max_tokens=512,
    )
    return response.choices[0].message.content.strip()
