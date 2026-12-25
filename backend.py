"""AI Research Assistant backend: conversational RAG + web search + LangGraph."""
from __future__ import annotations

import json
import logging
import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, TypedDict

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, StateGraph

load_dotenv()


def setup_logger(name: str = __name__) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
        logger.addHandler(handler)
    return logger


logger = setup_logger()


class Config:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
    VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", "faiss_index")
    RETRIEVER_K = int(os.getenv("RETRIEVER_K", "5"))


config = Config()


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    """Create one reusable Groq chat client."""
    if not config.GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing. Add your Groq API key to the .env file and restart Streamlit.")
    return ChatGroq(
        model=config.GROQ_MODEL,
        api_key=config.GROQ_API_KEY,
        temperature=0.1,
        max_tokens=1200,
    )


class DocProcessor:
    def __init__(self) -> None:
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def load_document(self, file_path: str) -> list[Document]:
        ext = Path(file_path).suffix.lower()
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext in {".txt", ".md"}:
            loader = TextLoader(file_path, encoding="utf-8")
        else:
            raise ValueError("Unsupported file type. Upload a PDF, TXT or Markdown file.")
        pages = loader.load()
        chunks = self.text_splitter.split_documents(pages)
        if not chunks:
            raise ValueError("No readable text was found in this document. If it is a scanned PDF, OCR is required.")
        return chunks


class VectorManager:
    def __init__(self) -> None:
        self.db_path = Path(config.VECTOR_DB_PATH)
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.db_path / "processed_files.json"
        self.embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)
        self.vector_store: FAISS | None = None
        self.processed_files = self._load_manifest()
        self._load_db()

    def _load_manifest(self) -> dict[str, str]:
        try:
            if self.manifest_path.exists():
                return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not read processed-file manifest: %s", exc)
        return {}

    def _save_manifest(self) -> None:
        self.manifest_path.write_text(json.dumps(self.processed_files, indent=2), encoding="utf-8")

    def _load_db(self) -> None:
        index_file = self.db_path / "index.faiss"
        if index_file.exists():
            try:
                self.vector_store = FAISS.load_local(
                    str(self.db_path), self.embeddings, allow_dangerous_deserialization=True
                )
                logger.info("Loaded existing FAISS index from %s", self.db_path)
            except Exception as exc:
                logger.exception("Could not load FAISS index: %s", exc)
                raise RuntimeError(
                    "The existing FAISS index could not be opened. Back up the faiss_index folder before rebuilding it."
                ) from exc

    @property
    def has_documents(self) -> bool:
        return self.vector_store is not None

    def is_file_processed(self, file_hash: str) -> bool:
        return file_hash in self.processed_files

    def add_documents(self, documents: list[Document], file_hash: str | None = None, file_name: str | None = None) -> int:
        if not documents:
            return 0
        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(documents, self.embeddings)
        else:
            self.vector_store.add_documents(documents)
        self.vector_store.save_local(str(self.db_path))
        if file_hash:
            self.processed_files[file_hash] = file_name or "Uploaded document"
            self._save_manifest()
        return len(documents)

    def search(self, query: str, k: int | None = None) -> list[tuple[Document, float]]:
        if self.vector_store is None:
            return []
        return self.vector_store.similarity_search_with_score(query, k=k or config.RETRIEVER_K)


_vector_manager: VectorManager | None = None


def get_vector_manager() -> VectorManager:
    global _vector_manager
    if _vector_manager is None:
        _vector_manager = VectorManager()
    return _vector_manager


class AssistantState(TypedDict, total=False):
    query: str
    standalone_query: str
    chat_history: list[dict[str, Any]]
    plan: str
    use_research: bool
    use_web: bool
    extracted_information: list[str]
    sources: list[str]
    distances: list[float]
    final_answer: str
    confidence_score: float


def _history_text(history: list[dict[str, Any]], limit: int = 8) -> str:
    lines = []
    for item in history[-limit:]:
        role = item.get("role", "user")
        content = str(item.get("content", ""))[:1200]
        if content:
            lines.append(f"{role.upper()}: {content}")
    return "\n".join(lines) or "No previous conversation."


def _fallback_route(query: str, has_docs: bool) -> tuple[str, bool, bool]:
    q = query.lower()
    web_terms = ("latest", "today", "current", "now", "2026", "2025", "news", "who is", "what is the price", "weather", "search the web", "internet")
    document_terms = ("document", "pdf", "uploaded", "according to", "in the file", "in this policy", "this report", "this paper", "summarize", "from the file", "from pdf")
    use_web = any(term in q for term in web_terms)
    use_research = has_docs and (any(term in q for term in document_terms) or not use_web)
    if not has_docs:
        use_research = False
    if not use_research and not use_web and not has_docs:
        use_web = True
    return "Fallback routing based on query intent.", use_research, use_web


def planner_node(state: AssistantState) -> dict[str, Any]:
    query = state["query"]
    history = _history_text(state.get("chat_history", []))
    has_docs = get_vector_manager().has_documents
    try:
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You route requests for an AI research assistant. Return ONLY valid JSON with keys standalone_query, use_research, use_web, plan. "
             "Rewrite follow-up questions as standalone questions using conversation history. Do not change the user's intent. "
             "Use research for questions about uploaded files or when the available documents are likely relevant. "
             "Use web for current facts, general knowledge, recent information, or explicit web requests. "
             "Use both when the question needs document context and external verification. If no documents exist, use_research must be false. "
             "For greetings or simple conversational messages, both may be false."),
            ("human", "Conversation history:\n{history}\n\nDocuments available: {has_docs}\nCurrent question: {query}"),
        ])
        raw = (prompt | get_llm() | StrOutputParser()).invoke(
            {"history": history, "has_docs": has_docs, "query": query}
        )
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError("Planner did not return JSON")
        data = json.loads(match.group(0))
        use_research = bool(data.get("use_research", False)) and has_docs
        use_web = bool(data.get("use_web", False))
        standalone = str(data.get("standalone_query") or query).strip()
        if not standalone:
            standalone = query
        return {
            "standalone_query": standalone,
            "plan": str(data.get("plan", "Retrieve relevant information and prepare an answer.")),
            "use_research": use_research,
            "use_web": use_web,
        }
    except Exception as exc:
        logger.warning("Planner fallback: %s", exc)
        plan, use_research, use_web = _fallback_route(query, has_docs)
        # Preserve context for obvious short follow-up questions if planner is unavailable.
        standalone = query
        if state.get("chat_history") and len(query.split()) < 8:
            standalone = _history_text(state.get("chat_history", [])[-4:]) + "\nFOLLOW-UP: " + query
        return {"standalone_query": standalone, "plan": plan, "use_research": use_research, "use_web": use_web}


def research_agent(state: AssistantState) -> dict[str, Any]:
    query = state.get("standalone_query") or state["query"]
    results = get_vector_manager().search(query)
    info: list[str] = []
    sources: list[str] = []
    distances: list[float] = []
    for doc, score in results:
        source = str(doc.metadata.get("source", "Uploaded document"))
        page = doc.metadata.get("page")
        page_label = f", page {int(page) + 1}" if isinstance(page, int) else ""
        info.append(f"[DOCUMENT: {source}{page_label}]\n{doc.page_content}")
        sources.append(f"{source}{page_label}")
        distances.append(float(score))
    return {
        "extracted_information": state.get("extracted_information", []) + info,
        "sources": state.get("sources", []) + sources,
        "distances": state.get("distances", []) + distances,
    }


def web_search_agent(state: AssistantState) -> dict[str, Any]:
    query = state.get("standalone_query") or state["query"]
    try:
        results = DuckDuckGoSearchRun().run(query)
        if not results:
            results = "The web search returned no results."
    except Exception as exc:
        logger.warning("Web search failed: %s", exc)
        results = f"Web search is temporarily unavailable: {exc}"
    return {
        "extracted_information": state.get("extracted_information", []) + [f"[WEB SEARCH RESULTS]\n{results}"],
        "sources": state.get("sources", []) + ["Web Search"],
    }


def summarization_agent(state: AssistantState) -> dict[str, Any]:
    query = state["query"]
    standalone = state.get("standalone_query") or query
    contexts = state.get("extracted_information", [])
    history = _history_text(state.get("chat_history", []))
    if not contexts and not state.get("use_research") and not state.get("use_web"):
        return {"final_answer": "Hello! I'm your AI Research Assistant. Upload a PDF or ask me a question about a topic, and I'll help you research it.", "confidence_score": 1.0}
    if not contexts:
        return {"final_answer": "I couldn't retrieve relevant information from your documents or the web for this question. Try rephrasing it or upload a relevant document.", "confidence_score": 0.0}
    context_text = "\n\n---\n\n".join(contexts)[:18000]
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a precise AI research assistant. Answer clearly and directly. "
         "Use the supplied context as the factual basis. Distinguish document evidence from web results. "
         "If evidence is incomplete or conflicting, say so. Never invent citations, page numbers, policies, or facts. "
         "When document excerpts are provided, prioritize them for questions about the uploaded files. "
         "Use concise headings and bullet points when useful."),
        ("human", "Conversation history:\n{history}\n\nCurrent user question: {query}\nStandalone interpretation: {standalone}\n\nRetrieved context:\n{context}\n\nWrite the answer. Mention the source names naturally where useful."),
    ])
    answer = (prompt | get_llm() | StrOutputParser()).invoke(
        {"history": history, "query": query, "standalone": standalone, "context": context_text}
    )
    distances = state.get("distances", [])
    # This is a retrieval relevance indicator, not a calibrated probability of correctness.
    if distances:
        best_distance = max(0.0, min(min(distances), 2.0))
        confidence = max(0.15, min(0.95, 1.0 - best_distance / 2.0))
    elif "Web Search" in state.get("sources", []):
        confidence = 0.65
    else:
        confidence = 0.5
    return {"final_answer": answer, "confidence_score": confidence}


def setup_graph():
    workflow = StateGraph(AssistantState)
    workflow.add_node("planner", planner_node)
    workflow.add_node("research", research_agent)
    workflow.add_node("web_search", web_search_agent)
    workflow.add_node("summarize", summarization_agent)
    workflow.set_entry_point("planner")

    def route_after_plan(state: AssistantState) -> str:
        if state.get("use_research"):
            return "research"
        if state.get("use_web"):
            return "web_search"
        return "summarize"

    def route_after_research(state: AssistantState) -> str:
        return "web_search" if state.get("use_web") else "summarize"

    workflow.add_conditional_edges("planner", route_after_plan, {
        "research": "research", "web_search": "web_search", "summarize": "summarize"
    })
    workflow.add_conditional_edges("research", route_after_research, {
        "web_search": "web_search", "summarize": "summarize"
    })
    workflow.add_edge("web_search", "summarize")
    workflow.add_edge("summarize", END)
    return workflow.compile()


research_assistant_app = setup_graph()


def evaluate_response(query: str, response: str, context_used: str = "") -> str:
    """Optional answer-quality review. Call only when the user requests evaluation."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Evaluate an AI answer for relevance, factual support and clarity. Give a score out of 10 and one-sentence reason."),
        ("human", "Question: {query}\nAnswer: {response}\nContext: {context}"),
    ])
    return (prompt | get_llm() | StrOutputParser()).invoke(
        {"query": query, "response": response, "context": context_used}
    )
