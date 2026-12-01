import json
import os
from pathlib import Path

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

ROOT = Path(__file__).resolve().parent
EMBEDDINGS_PATH = ROOT / "rag" / "embeddings.npy"
EMBED_CONFIG_PATH = ROOT / "rag" / "embedding_config.json"
CHUNKS_PATH = ROOT / "data" / "chunks" / "knowledge_chunks.json"

SAMPLE_QUESTIONS = [
    "How does RoutAura's multi-agent architecture coordinate trip planning?",
    "What databases, APIs, or external services power RoutAura?",
    "How are user preferences and itinerary constraints validated?",
    "What caching or error-handling mechanisms exist in the backend?",
]


def get_api_key() -> str | None:
    env_key = os.getenv("GROQ_API_KEY")
    if env_key:
        return env_key
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return None


@st.cache_resource(show_spinner="Loading retrieval index...")
def load_rag_assets():
    embeddings = np.load(EMBEDDINGS_PATH).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.clip(norms, 1e-12, None)

    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        raw_chunks = json.load(f)

    # Normalize chunk schema in case entries are dicts or plain strings
    chunks = []
    for idx, item in enumerate(raw_chunks):
        if isinstance(item, str):
            chunks.append({"id": idx, "title": f"Chunk {idx + 1}", "text": item})
        else:
            text = (
                item.get("text")
                or item.get("content")
                or item.get("chunk")
                or json.dumps(item)
            )
            title = (
                item.get("section")
                or item.get("heading")
                or item.get("title")
                or f"Chunk {item.get('id', idx + 1)}"
            )
            chunks.append({"id": item.get("id", idx), "title": title, "text": text})

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    if EMBED_CONFIG_PATH.exists():
        with open(EMBED_CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
            model_name = cfg.get("model_name", model_name)

    embedder = SentenceTransformer(model_name)
    return embeddings, chunks, embedder


def retrieve_top_k(query: str, embeddings: np.ndarray, chunks: list[dict], embedder, k: int = 3):
    q_vec = embedder.encode([query], normalize_embeddings=True)[0].astype(np.float32)
    scores = embeddings @ q_vec
    top_indices = np.argsort(scores)[::-1][:k]
    results = []
    for idx in top_indices:
        results.append(
            {
                "rank": len(results) + 1,
                "score": float(scores[idx]),
                "title": chunks[idx]["title"],
                "text": chunks[idx]["text"],
            }
        )
    return results


def build_messages(question: str, retrieved: list[dict], history: list[dict]):
    context_blocks = [
        f"[Source {r['rank']} | {r['title']} | Similarity: {r['score']:.3f}]\n{r['text']}"
        for r in retrieved
    ]
    context_str = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a grounded technical documentation assistant for the RoutAura codebase. "
        "Answer the user's question using ONLY the retrieved documentation chunks provided below. "
        "Cite the relevant source numbers (e.g., [Source 1]) inline. "
        "If the retrieved context does not contain enough information to answer accurately, "
        "explicitly state what is missing rather than guessing or inventing details."
    )

    messages = [{"role": "system", "content": system_prompt}]
    # Include short conversation memory (last 4 turns)
    for turn in history[-4:]:
        messages.append({"role": turn["role"], "content": turn["content"]})

    user_payload = (
        f"### Retrieved Codebase Documentation\n{context_str}\n\n"
        f"### Question\n{question}"
    )
    messages.append({"role": "user", "content": user_payload})
    return messages


# ---------------- UI ----------------
st.set_page_config(
    page_title="Codebase Q&A Assistant | RAG vs. QLoRA",
    page_icon="🔍",
    layout="wide",
)

with st.sidebar:
    st.title("Codebase Q&A Assistant")
    st.caption("Grounded RAG Demo over the **RoutAura** Technical Codebase")

    model_choice = st.selectbox(
        "Generator Model (Groq)",
        options=["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
        index=0,
        help="Synthesizes grounded answers strictly from your top-k retrieved chunks.",
    )
    top_k = st.slider("Retrieved Chunks (top-k)", min_value=1, max_value=6, value=3)

    st.divider()
    st.subheader("Benchmark Highlights")
    col1, col2 = st.columns(2)
    col1.metric("RAG MCQ", "85.0%", "+20.0% vs Base")
    col2.metric("Rubric Score", "91.3%", "73 / 80 pts")
    st.caption(
        "Empirical study comparing 4-bit QLoRA fine-tuning vs. `all-MiniLM-L6-v2` "
        "semantic retrieval across 67 technical documentation chunks."
    )
    st.markdown(
        "[GitHub Repository](https://github.com/MH-Rizvi/codebase-qa-rag-vs-qlora)"
    )

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.header("RoutAura Codebase Q&A (Grounded RAG)")
st.write(
    "Ask architectural, API, or implementation questions about the **RoutAura** codebase. "
    "Every response is grounded in top-$k$ cosine-retrieved chunks with live similarity scores."
)

api_key = get_api_key()
if not api_key:
    st.error(
        "Missing `GROQ_API_KEY`. Add it to a local `.env` file (`GROQ_API_KEY=gsk_...`) "
        "or Streamlit Cloud Secrets."
    )
    st.stop()

embeddings, chunks, embedder = load_rag_assets()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Quick-start sample buttons when chat is empty
if not st.session_state.messages:
    st.markdown("**Try an architectural question:**")
    cols = st.columns(2)
    for i, sample in enumerate(SAMPLE_QUESTIONS):
        if cols[i % 2].button(sample, key=f"sample_{i}", use_container_width=True):
            st.session_state.pending_prompt = sample
            st.rerun()

# Render existing conversation
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"Retrieved Evidence (top-{len(msg['sources'])} chunks)"):
                for src in msg["sources"]:
                    st.markdown(
                        f"**Source {src['rank']}: {src['title']}** — "
                        f"Cosine Similarity: `{src['score']:.3f}`"
                    )
                    st.code(src["text"], language="markdown")

prompt = st.chat_input("Ask a technical question about RoutAura...")
if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)

    retrieved = retrieve_top_k(prompt, embeddings, chunks, embedder, k=top_k)
    llm_messages = build_messages(prompt, retrieved, st.session_state.messages)

    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        client = Groq(api_key=api_key)
        stream = client.chat.completions.create(
            model=model_choice,
            messages=llm_messages,
            temperature=0.2,
            max_tokens=1024,
            stream=True,
        )

        def token_generator():
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta

        full_response = st.write_stream(token_generator())

        with st.expander(f"Retrieved Evidence (top-{len(retrieved)} chunks)"):
            for src in retrieved:
                st.markdown(
                    f"**Source {src['rank']}: {src['title']}** — "
                    f"Cosine Similarity: `{src['score']:.3f}`"
                )
                st.code(src["text"], language="markdown")

    st.session_state.messages.append(
        {"role": "assistant", "content": full_response, "sources": retrieved}
    )