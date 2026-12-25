from __future__ import annotations

import hashlib
import os
import tempfile
import time
from datetime import datetime

import streamlit as st

# Load Streamlit Cloud secrets before importing backend
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

    if "GROQ_MODEL" in st.secrets:
        os.environ["GROQ_MODEL"] = st.secrets["GROQ_MODEL"]
except Exception:
    pass

from backend import DocProcessor, get_vector_manager, research_assistant_app, setup_logger

logger = setup_logger(__name__)

st.set_page_config(
    page_title="Nexus AI | Research Workspace",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------
# Premium dark UI styling
# ------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --bg:#090d18; --panel:#111827; --panel2:#151e30; --line:rgba(148,163,184,.16); --muted:#9aa8bd; --text:#edf2ff; --accent:#8b7cff; --accent2:#39c6d8; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 8% 0%, rgba(92,75,190,.18), transparent 34%), radial-gradient(ellipse at 95% 8%, rgba(20,155,177,.12), transparent 28%), var(--bg); color:var(--text); }
.block-container { max-width:1450px; padding-top:1.35rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#10182a 0%,#0c1220 100%); border-right:1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding-top:1.5rem; }
.hero { padding:1.5rem 1.7rem; border:1px solid rgba(139,124,255,.25); border-radius:22px; background:linear-gradient(115deg,rgba(92,75,190,.22),rgba(17,24,39,.92) 55%,rgba(20,155,177,.12)); box-shadow:0 18px 55px rgba(0,0,0,.18); margin-bottom:1.15rem; }
.eyebrow { color:#a99eff; font-size:.76rem; letter-spacing:.16em; text-transform:uppercase; font-weight:700; }
.hero-title { font-family:'Space Grotesk',sans-serif; font-size:2.05rem; font-weight:700; line-height:1.15; margin:.35rem 0 .45rem; color:#f5f7ff; }
.hero-sub { color:#aab7cb; font-size:.96rem; max-width:760px; }
.metric-card { background:linear-gradient(145deg,rgba(25,35,56,.96),rgba(15,23,39,.96)); border:1px solid var(--line); border-radius:16px; padding:15px 17px; min-height:95px; }
.metric-label { color:#9aa8bd; font-size:.78rem; margin-bottom:7px; }
.metric-value { color:#f3f5ff; font-family:'Space Grotesk',sans-serif; font-size:1.42rem; font-weight:700; }
.section-title { font-family:'Space Grotesk',sans-serif; color:#f3f5ff; font-size:1.08rem; font-weight:700; margin:.35rem 0 .65rem; }
.small-muted { color:#94a3b8; font-size:.83rem; }
div[data-testid="stChatMessage"] { background:rgba(17,24,39,.76); border:1px solid var(--line); border-radius:17px; padding:1rem 1.05rem; margin-bottom:.8rem; }
div[data-testid="stChatInput"] textarea { background:#121b2c !important; border:1px solid rgba(139,124,255,.35) !important; border-radius:15px !important; }
.stButton button, .stDownloadButton button { border-radius:11px; border:1px solid rgba(139,124,255,.28); background:linear-gradient(100deg,#6556d9,#397eaf); color:white; font-weight:600; transition:all .18s ease; }
.stButton button:hover, .stDownloadButton button:hover { border-color:#9b8fff; transform:translateY(-1px); box-shadow:0 7px 20px rgba(99,86,217,.22); }
.stTextInput input, .stSelectbox div[data-baseweb="select"] { background:#111a2a; border-radius:10px; }
[data-testid="stFileUploader"] { background:rgba(17,24,39,.55); border:1px dashed rgba(139,124,255,.42); border-radius:15px; padding:.6rem; }
hr { border-color:var(--line); }
[data-testid="stExpander"] { border:1px solid var(--line); border-radius:13px; background:rgba(17,24,39,.55); }
.status-pill { display:inline-block; padding:4px 9px; border-radius:30px; font-size:.72rem; font-weight:700; background:rgba(52,211,153,.12); color:#6ee7b7; border:1px solid rgba(52,211,153,.22); }
.source-chip { display:inline-block; padding:5px 9px; margin:3px 5px 3px 0; border-radius:8px; background:rgba(139,124,255,.12); border:1px solid rgba(139,124,255,.2); color:#c9c2ff; font-size:.78rem; }
footer { visibility:hidden; }
#MainMenu { visibility:hidden; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def init_state() -> None:
    defaults = {
        "messages": [],
        "doc_processor": DocProcessor(),
        "processed_uploads": set(),
        "uploaded_docs": [],
        "chat_count": 0,
        "last_answer_time": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()
vm = get_vector_manager()


def metric_card(label: str, value: str, caption: str = "") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="small-muted">{caption}</div></div>',
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("<div style='font-size:2rem'>🧠</div>", unsafe_allow_html=True)
        st.markdown("## Nexus AI")
        st.caption("RESEARCH INTELLIGENCE WORKSPACE")
        st.markdown('<span class="status-pill">● SYSTEM READY</span>', unsafe_allow_html=True)
        st.divider()
        st.markdown("### 📁 Knowledge library")
        uploads = st.file_uploader(
            "Add research documents",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            help="Upload multiple PDF, TXT or Markdown documents.",
        )
        if uploads:
            process_uploads(uploads)
        st.caption("Supported: PDF · TXT · Markdown")
        st.divider()
        st.markdown("### Workspace")
        if st.button("＋ New conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        if st.button("Clear chat history", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        st.divider()
        st.markdown("### Connected components")
        st.markdown("<span class='source-chip'>LangGraph agents</span><span class='source-chip'>FAISS</span><span class='source-chip'>Groq LLM</span><span class='source-chip'>Hugging Face embeddings</span>", unsafe_allow_html=True)
        st.divider()
        st.caption("Your API keys stay in your local .env file. Never share that file or paste keys into chat.")


def process_uploads(files) -> None:
    for uploaded in files:
        content = uploaded.getvalue()
        digest = hashlib.sha256(content).hexdigest()
        if digest in st.session_state.processed_uploads or vm.is_file_processed(digest):
            continue
        suffix = os.path.splitext(uploaded.name)[1].lower()
        temp_path = None
        try:
            with st.sidebar.status(f"Indexing {uploaded.name}…", expanded=True) as status:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(content)
                    temp_path = tmp.name
                chunks = st.session_state.doc_processor.load_document(temp_path)
                for chunk in chunks:
                    chunk.metadata["source"] = uploaded.name
                    chunk.metadata["file_hash"] = digest
                count = vm.add_documents(chunks, file_hash=digest, file_name=uploaded.name)
                st.session_state.processed_uploads.add(digest)
                st.session_state.uploaded_docs.append({"name": uploaded.name, "chunks": count, "hash": digest})
                status.update(label=f"Indexed {uploaded.name}", state="complete", expanded=False)
            st.sidebar.success(f"{uploaded.name}: {count} searchable chunks")
        except Exception as exc:
            logger.exception("Document upload failed")
            st.sidebar.error(f"Could not process {uploaded.name}: {exc}")
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)


def render_message(message: dict) -> None:
    role = message.get("role", "assistant")
    with st.chat_message(role, avatar="🧑‍💻" if role == "user" else "🧠"):
        st.markdown(message.get("content", ""))
        if role == "assistant" and (message.get("sources") or message.get("confidence") is not None):
            with st.expander("Sources & answer details", expanded=False):
                confidence = message.get("confidence")
                if confidence is not None:
                    st.progress(max(0.0, min(float(confidence), 1.0)), text=f"Retrieval relevance indicator: {float(confidence):.0%}")
                    st.caption("This is an approximate retrieval indicator, not a verified probability of correctness.")
                sources = list(dict.fromkeys(message.get("sources") or []))
                if sources:
                    st.markdown("**Sources used**")
                    for source in sources:
                        st.markdown(f"- `{source}`")
                else:
                    st.caption("No external or document sources were attached to this answer.")


def run_query(prompt: str) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt, "time": datetime.now().strftime("%H:%M")})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(prompt)
    history_for_model = st.session_state.messages[:-1]
    start = time.time()
    with st.chat_message("assistant", avatar="🧠"):
        with st.spinner("Nexus is researching your question…"):
            try:
                initial_state = {
                    "query": prompt,
                    "chat_history": history_for_model,
                    "plan": "",
                    "use_research": False,
                    "use_web": False,
                    "extracted_information": [],
                    "sources": [],
                    "distances": [],
                    "final_answer": "",
                    "confidence_score": 0.0,
                }
                result = research_assistant_app.invoke(initial_state)
                answer = result.get("final_answer") or "I couldn't generate an answer. Please try again."
                sources = result.get("sources", [])
                confidence = result.get("confidence_score", 0.0)
                elapsed = time.time() - start
                st.markdown(answer)
                with st.expander("Sources & answer details", expanded=False):
                    st.progress(max(0.0, min(float(confidence), 1.0)), text=f"Retrieval relevance indicator: {float(confidence):.0%}")
                    st.caption("Approximate retrieval indicator, not a verified probability of correctness.")
                    for source in dict.fromkeys(sources):
                        st.markdown(f"- `{source}`")
                    if not sources:
                        st.caption("No source metadata was returned.")
                st.caption(f"Completed in {elapsed:.1f}s")
                st.session_state.messages.append({
                    "role": "assistant", "content": answer, "sources": sources,
                    "confidence": confidence, "time": datetime.now().strftime("%H:%M"),
                })
                st.session_state.chat_count += 1
                st.session_state.last_answer_time = elapsed
            except Exception as exc:
                logger.exception("Assistant pipeline failed")
                if "GROQ_API_KEY" in str(exc):
                    answer = "Your Groq API key is missing. Add GROQ_API_KEY=your_key to the .env file, save it, and restart Streamlit."
                else:
                    answer = f"I couldn't complete this request. Error: {exc}"
                st.error(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer, "sources": [], "confidence": 0.0})


def main() -> None:
    render_sidebar()

    st.markdown(
        "<div class='hero'><div class='eyebrow'>YOUR AI-POWERED RESEARCH DESK</div>"
        "<div class='hero-title'>Turn documents into<br>clear answers.</div>"
        "<div class='hero-sub'>Search your files, explore the web and ask follow-up questions in one intelligent research workspace.</div></div>",
        unsafe_allow_html=True,
    )

    docs_count = len(st.session_state.uploaded_docs)
    chunks_total = sum(doc["chunks"] for doc in st.session_state.uploaded_docs)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("DOCUMENTS THIS SESSION", str(docs_count), "Files added to this workspace")
    with col2:
        metric_card("SEARCHABLE CHUNKS", str(chunks_total), "Indexed text segments")
    with col3:
        metric_card("QUESTIONS ASKED", str(st.session_state.chat_count), "Current conversation session")
    with col4:
        metric_card("KNOWLEDGE BASE", "Ready" if vm.has_documents else "Empty", "FAISS vector index")

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.55, 1])
    with left:
        st.markdown("<div class='section-title'>💬 Research conversation</div>", unsafe_allow_html=True)
    with right:
        st.markdown("<div style='text-align:right;color:#94a3b8;font-size:.82rem;padding-top:.4rem'>Context-aware · Document + Web search</div>", unsafe_allow_html=True)

    if not st.session_state.messages:
        st.markdown(
            "<div style='padding:1.2rem 1.35rem;border:1px solid rgba(148,163,184,.16);border-radius:17px;background:rgba(17,24,39,.58);margin:.4rem 0 1rem'>"
            "<div style='font-size:1.05rem;font-weight:700;color:#f3f5ff'>Welcome to your research workspace 👋</div>"
            "<div style='color:#9aa8bd;margin:.35rem 0 .9rem'>Upload a document or start with one of these questions.</div></div>",
            unsafe_allow_html=True,
        )
        suggestions = ["Summarize the uploaded document", "What are the key findings?", "Explain this topic in simple words"]
        cols = st.columns(3)
        for index, suggestion in enumerate(suggestions):
            with cols[index]:
                if st.button(suggestion, key=f"suggest_{index}", use_container_width=True):
                    run_query(suggestion)
                    st.rerun()

    for msg in st.session_state.messages:
        render_message(msg)

    prompt = st.chat_input("Ask about your documents or research anything on the web…")
    if prompt:
        run_query(prompt)
        st.rerun()

    st.markdown("<div style='text-align:center;color:#64748b;font-size:.75rem;padding:1.2rem 0 .2rem'>NEXUS AI · RAG + MULTI-AGENT RESEARCH · BUILT WITH LANGCHAIN & LANGGRAPH</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
