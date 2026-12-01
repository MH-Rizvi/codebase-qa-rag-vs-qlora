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
    page_title="RoutAura Codebase Intelligence | RAG vs. QLoRA",
    page_icon=":material/search:",
    layout="wide",
)

st.html("""
<style>
/* Hide page chrome while preserving the sidebar toggle and sticky chat input. */
#MainMenu, footer { visibility: hidden; }
[data-testid="stToolbar"] { visibility: hidden; height: 0; }
.st-key-routaura_hero { margin: 0 0 1.5rem; }
.st-key-routaura_hero .hero { padding:2rem 2.2rem; border:1px solid #263449; border-radius:20px; background:radial-gradient(ellipse at 85% 0%,#153047 0%,transparent 42%),linear-gradient(135deg,#111827,#0d1523); }
.st-key-routaura_hero h1 { margin:0; color:#f3f4f6; font-size:clamp(2rem,4vw,3rem); letter-spacing:-.04em; }
.st-key-routaura_hero p { color:#aab7c8; margin:.65rem 0 1rem; font-size:1.02rem; }
.st-key-routaura_hero .hero-meta { display:flex; flex-wrap:wrap; gap:.7rem; align-items:center; }
.st-key-routaura_hero .status-pill { border:1px solid #145c4b; background:#0d2b28; color:#86efac; border-radius:999px; padding:.38rem .75rem; font-size:.82rem; }
.st-key-routaura_hero a { color:#7dd3fc; text-decoration:none; font-size:.9rem; }
.st-key-routaura_hero a:hover { text-decoration:underline; }
.st-key-sample_0 button,.st-key-sample_1 button,.st-key-sample_2 button,.st-key-sample_3 button { min-height:92px; text-align:left; white-space:normal; border:1px solid #263449; background:#111827; border-radius:14px; color:#e5edf7; transition:border-color .15s,transform .15s; }
.st-key-sample_0 button:hover,.st-key-sample_1 button:hover,.st-key-sample_2 button:hover,.st-key-sample_3 button:hover { border-color:#38bdf8; color:#f3f4f6; transform:translateY(-1px); }
.evidence-card { margin:.55rem 0; padding:1rem 1.1rem; border:1px solid #263449; border-radius:12px; background:#0e1624; }
.evidence-head { display:flex; flex-wrap:wrap; gap:.6rem; align-items:center; margin-bottom:.65rem; }
.evidence-title { color:#e5edf7; font-weight:650; }
.sim-badge { border-radius:999px; padding:.2rem .55rem; font:600 .76rem ui-monospace,SFMono-Regular,Consolas,monospace; }
.sim-high { color:#86efac; background:#123126; border:1px solid #22543d; }
.sim-mid { color:#67e8f9; background:#103039; border:1px solid #155362; }
.sim-low { color:#cbd5e1; background:#202b3b; border:1px solid #344256; }
.evidence-text { margin:0; color:#bac7d8; font:.82rem/1.6 ui-monospace,SFMono-Regular,Consolas,monospace; white-space:pre-wrap; overflow-wrap:anywhere; }
</style>
""")

with st.container(key="routaura_hero"):
    st.html("""
    <section class="hero">
      <h1>RoutAura Codebase Intelligence</h1>
      <p>Grounded semantic retrieval across 67 RoutAura documentation chunks, with streamed answers and inspectable evidence.</p>
      <div class="hero-meta">
        <span class="status-pill">&#9679; Grounded RAG Active &bull; all-MiniLM-L6-v2</span>
        <a href="https://github.com/MH-Rizvi/codebase-qa-rag-vs-qlora" target="_blank" rel="noreferrer">View project on GitHub &#8599;</a>
      </div>
    </section>
    """)

with st.sidebar:
    st.title("RoutAura Q&A")
    st.caption("Grounded RAG over the RoutAura technical codebase")
    model_choice = st.selectbox(
        "Generator Model (Groq)",
        options=["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
        index=0,
        help="Synthesizes grounded answers strictly from your top-k retrieved chunks.",
    )
    top_k = st.slider("Retrieved Chunks (top-k)", min_value=1, max_value=6, value=3)
    if st.button("Clear Conversation", width="stretch"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_evidence(sources):
    import html

    for src in sources:
        score = src["score"]
        badge = "sim-high" if score >= 0.65 else "sim-mid" if score >= 0.50 else "sim-low"
        st.html(
            f'<article class="evidence-card"><div class="evidence-head">'
            f'<span class="evidence-title">Source {src["rank"]} | {html.escape(str(src["title"]))}</span>'
            f'<span class="sim-badge {badge}">cosine {score:.3f}</span></div>'
            f'<pre class="evidence-text">{html.escape(str(src["text"]))}</pre></article>'
        )


qa_tab, benchmark_tab = st.tabs(["Live Codebase Q&A", "RAG vs. QLoRA Benchmarks"])

with qa_tab:
    st.caption("Ask implementation questions and inspect the documentation passages used to ground each answer.")
    api_key = get_api_key()
    if not api_key:
        st.error(
            "Missing `GROQ_API_KEY`. Add it to a local `.env` file (`GROQ_API_KEY=gsk_...`) "
            "or Streamlit Cloud Secrets."
        )
    else:
        embeddings, chunks, embedder = load_rag_assets()
        if not st.session_state.messages:
            st.markdown("**Start with a question**")
            for row in range(2):
                cols = st.columns(2)
                for col_idx in range(2):
                    i = row * 2 + col_idx
                    if cols[col_idx].button(SAMPLE_QUESTIONS[i], key=f"sample_{i}", width="stretch"):
                        st.session_state.pending_prompt = SAMPLE_QUESTIONS[i]
                        st.rerun()

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander(f"Retrieved evidence | {len(msg['sources'])} chunks"):
                        render_evidence(msg["sources"])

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
                with st.expander(f"Retrieved evidence | {len(retrieved)} chunks"):
                    render_evidence(retrieved)

            st.session_state.messages.append(
                {"role": "assistant", "content": full_response, "sources": retrieved}
            )

with benchmark_tab:
    st.markdown("### Empirical comparison")
    st.caption("Held-out MCQ accuracy, option-rotation diagnostic, and blind qualitative rubric from the project evaluation.")
    st.markdown("""
| Model configuration | Final MCQ (60 Qs) | Rotation diagnostic avg | Qualitative rubric (80 pts) |
|:--|--:|--:|--:|
| **Zero-Shot Baseline** (`Mistral-7B-Instruct-v0.2`) | 65.00% (39/60) | 55.83% | 17.50% (14/80) |
| **QLoRA Run001** (276 Q&A pairs, Epoch 2) | 58.33% (35/60) | 51.25% | 43.75% (35/80) |
| **QLoRA Run002** (1,237 augmented pairs, Epoch 1) | 61.67% (37/60) | **60.00%** | 63.75% (51/80) |
| **Semantic RAG** (Base + `all-MiniLM-L6-v2`, k=3) | **85.00% (51/60)** | &mdash; | **91.25% (73/80)** |
""")
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.image(str(ROOT / "figures" / "04_routaura_system_architecture.png"), caption="RoutAura semantic RAG architecture", width="stretch")
    with chart_right:
        st.image(str(ROOT / "figures" / "01_mcq_benchmark_accuracy.png"), caption="MCQ benchmark accuracy", width="stretch")
    st.markdown("""
**Key takeaways**

- Semantic RAG reached **85.00% MCQ accuracy** and **91.25% rubric score**, leading the tested configurations.
- QLoRA improved qualitative grounding over the zero-shot baseline, while RAG retained stronger granular codebase recall.
- RAG grounds a frozen base model at inference time using top-k passages and requires no weight updates.
""")