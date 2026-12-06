# 💬 RAG QA Document Chatbot

An internal enterprise document Question & Answering assistant built on a production-ready **Hybrid RAG (Retrieval-Augmented Generation)** architecture using **LangChain (LCEL)**, **ChromaDB**, **BM25**, **Google Gemini**, and **Streamlit**.

---

## 📌 Project Overview
The system enables users to upload, manage, and query multi-format internal documents (`.pdf`, `.docx`, `.txt`, `.md`) using natural language. By combining dense vector similarity with sparse keyword matching, LLM reranking, and conversational query rewriting, the assistant synthesizes accurate, hallucination-resistant answers with exact document citations and verifiable source excerpts.

---

## 🚀 Key Features
- **Hybrid Search (BM25 + Dense Vector RRF) & LLM Reranking**: Combines keyword-based retrieval (`BM25Retriever`) and semantic vector search (`ChromaDB`) via **Reciprocal Rank Fusion (RRF)**, followed by Gemini-powered relevance reranking and balanced multi-document retrieval for cross-file synthesis.
- **Conversational Memory (History-Aware Retrieval)**: Automatically contextualizes follow-up questions into standalone queries using chat history before retrieval.
- **In-App Document Lifecycle Management**: Upload (`.pdf`, `.docx`, `.txt`, `.md`) and delete documents directly from the Streamlit sidebar with real-time synchronized updates across local storage (`./data/`), ChromaDB, and the BM25 index.
- **Document Scope & Top-k Controls**: Filter search scope across specific files (`multiselect`) and dynamically adjust retrieval depth (`Top-k` slider) directly in the UI.
- **Real-Time Streaming & Source Verification**: Streams responses token-by-token via `st.write_stream`, cites exact filenames and page numbers, and provides a filtered **Source Context Expander** displaying the exact retrieved chunks.
- **Productivity Utilities**: Auto-generated **Suggested Questions** based on active documents, one-click **Clear Chat**, and **Export Chat History** to clean Markdown (`.md`).

---

## 🛠️ Tech Stack
- **Language**: Python 3.10+ (tested on Python 3.14)
- **LLM & Reranker**: Google Gemini (`gemini-3.5-flash`)
- **Embeddings**: Google Gemini Embeddings (`gemini-embedding-2`)
- **Orchestration**: LangChain (LCEL)
- **Retrieval & Vector Store**: ChromaDB (local persistent storage) + `rank_bm25` (RRF Hybrid Fusion)
- **User Interface**: Streamlit
- **Document Loaders**: `pypdf`, `docx2txt`, `TextLoader`, `ReportLab` (sample generator)

---

## 📂 Project Structure
```text
new_chatbot_rag/
├── data/                   # Source directory for documents (.pdf, .docx, .txt, .md)
├── chroma_db/              # Local persistent Chroma vector store (auto-generated)
├── .env                    # Environment variables (GOOGLE_API_KEY)
├── .gitignore              # Excludes secrets, cache, and local vector store files
├── requirements.txt        # Python dependency specifications
├── generate_samples.py     # Script to generate sample internal company policies
├── ingest.py               # Offline batch document loader, chunking, and indexing script
├── app.py                  # Full-featured Streamlit web application
├── SPEC.md                 # System architecture and engineering specification
└── README.md               # Project documentation and user guide


##⚙️ Installation & Quick Start
1. Clone the Repository
git clone https://github.com/trietdoan2103-ship-it/rag-document-chatbot
cd rag-document-chatbot

2. Set Up a Virtual Environment
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate

3. Install Dependencies
pip install -r requirements.txt

4. Configure Environment Variables
Create a .env file in the project root directory:
GOOGLE_API_KEY=your_gemini_api_key_here
Obtain your API key from Google AI Studio

5. Generate Sample Documents (Optional)
If you do not have documents in the ./data folder yet, generate 5 sample internal PDF policies:
python generate_samples.py

6. Ingest & Index Documents
python ingest.py

7. Launch the Application
streamlit run app.py
The application will automatically open in your browser at: http://localhost:8501.

##📖 User Guide
1. Upload Documents: Drag and drop .pdf, .docx, .txt, or .md files into the "Tải lên tài liệu mới" uploader on the left sidebar and click "Xử lý & Cập nhật dữ liệu" to index them immediately.

2. Manage & Filter Scope:

Click the trash icon (🗑️) next to any file in "Các tài liệu hiện có" to remove it from both storage and the vector/BM25 indexes.

Use "🎯 Phạm vi tài liệu tìm kiếm" to restrict queries to specific files, and adjust "🔢 Số đoạn trích xuất tối đa (Top-k)" for broader multi-document summaries.

3. Ask Questions & Follow-Ups: Click one of the auto-generated Suggested Questions or type your query into the chat bar. Follow-up questions automatically inherit context from prior turns.

4. Verify Citations & Export: Expand "🔍 Xem trích đoạn văn bản gốc" beneath any response to inspect the exact source passages, or download the session transcript via "📥 Xuất lịch sử chat (.md)" in the sidebar.