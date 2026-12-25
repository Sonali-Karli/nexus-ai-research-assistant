# AI Research Assistant

A production-ready AI Research Assistant utilizing **Retrieval-Augmented Generation (RAG)** and a **Multi-Agent System** architecture. This application allows users to upload documents (PDFs, text files), semantically searches them, and uses an intelligent routing controller to retrieve information either from local documents or the broader internet to synthesize accurate, context-aware answers.

## Architecture Explanation

This project is built using:
- **LangChain & LangGraph:** Core framework for the multi-agent system and RAG pipelines.
- **HuggingFace Embeddings & FAISS:** Lightweight, fast, and local vector database for retrieving document chunks. `all-MiniLM-L6-v2` is used for embeddings.
- **HuggingFace / OpenAI LLMs:** Drives the agent controller's decision-making and final summarization.
- **DuckDuckGo:** Provides the external web search capabilities.
- **Streamlit:** Powers the responsive, stateful User Interface.

### The Multi-Agent Workflow
1. **Planner Agent (Controller):** Analyzes the user query and decides if the query requires Internal Document Search (RAG), Web Search, or both.
2. **Research Agent:** Interfaces with the Vector Store (FAISS) using Semantic Search to find exact context from uploaded documents.
3. **Web Search Agent:** Re-formats the query and queries the internet for up-to-date or broad external context.
4. **Summarization Agent:** Consolidates contexts gathered from the routing path, computes a confidence score, logs the original sources, and generates the Final Answer.
5. **Evaluator:** Runs in the background to provide a self-assessment on the relevance and accuracy of the answer.

## Setup Instructions

1. **Clone or Download the Repository**

2. **Set up a Virtual Environment (Optional but recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**
   Initialize the `.env` file from the example template:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and add your API tokens.

5. **Run the Application**
   ```bash
   streamlit run frontend.py
   ```
   *Or run `run_app.bat` on Windows.*

6. **Usage**
   - Upload a PDF or Text file via the sidebar.
   - Wait for "Processing Complete!" message.
   - Use the chat input to ask questions about your document or the web.

## Code Layout
- `backend.py`: Core architecture containing LangGraph StateGraph, multi-agent controller, RAG pipeline, FAISS vector indexer, and evaluation chains.
- `frontend.py`: Streamlit-based interactive web interface with chat stream, file upload, and metadata inspector.
- `requirements.txt`: Python package dependencies.
- `run_app.bat`: Quick-start execution script for Windows.
- `PROJECT_OVERVIEW.md`: Detailed architecture and system design specification.
