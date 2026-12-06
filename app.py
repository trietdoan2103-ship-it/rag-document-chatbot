import os
import json
import re
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

load_dotenv()

DATA_DIR = "./data"
CHROMA_PATH = "./chroma_db"
SUPPORTED_EXTS = (".pdf", ".docx", ".txt", ".md")


def load_document(file_path: str) -> list[Document]:
    """Chọn loader theo phần mở rộng; chuẩn hóa metadata source (tên file) và page (từ 1)."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        docs = PyPDFLoader(file_path).load()
        for doc in docs:
            doc.metadata["page"] = doc.metadata.get("page", 0) + 1
    elif ext == ".docx":
        docs = Docx2txtLoader(file_path).load()
        for doc in docs:
            doc.metadata["page"] = 1
    elif ext in (".txt", ".md"):
        docs = TextLoader(file_path, encoding="utf-8").load()
        for doc in docs:
            doc.metadata["page"] = 1
    else:
        raise ValueError(f"Định dạng không được hỗ trợ: {ext}")
    for doc in docs:
        doc.metadata["source"] = os.path.basename(file_path)
    return docs


def format_chat_markdown(messages: list[dict]) -> str:
    """Xuất lịch sử hội thoại sang chuỗi Markdown gọn gàng kèm nguồn trích dẫn."""
    now_str = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    lines = [
        "# Biên bản Hội thoại - RAG QA Document Chatbot",
        f"*Thời gian xuất: {now_str}*",
        "",
        "---",
        "",
    ]
    for msg in messages:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if role == "user":
            lines.append("### 🧑 Người dùng:")
            lines.append(content)
            lines.append("")
        else:
            lines.append("### 🤖 Trợ lý AI:")
            lines.append(content)
            contexts = msg.get("contexts") or []
            if contexts:
                sources = []
                for doc in contexts:
                    src = doc.metadata.get("source", "Unknown")
                    page = doc.metadata.get("page", 1)
                    label = f"{src} (Trang {page})"
                    if label not in sources:
                        sources.append(label)
                lines.append("")
                lines.append(f"> **Nguồn trích dẫn:** {', '.join(sources)}")
            lines.append("")
            lines.append("---")
            lines.append("")
    return "\n".join(lines).strip() + "\n"


@st.cache_data(show_spinner=False)
def generate_suggested_questions(
    doc_names: tuple[str, ...],
    sample_snippets: tuple[str, ...],
) -> list[str]:
    """Sinh 3 câu hỏi gợi ý ngắn gọn, thực tế dựa trên tài liệu hiện có."""
    if not doc_names:
        return []

    fallback_questions = [
        f"Tóm tắt các điểm chính trong {doc_names[0]}?",
        "Những quy định quan trọng nhất trong các tài liệu hiện có là gì?",
        "Các điều kiện hoặc quy trình cần lưu ý trong tài liệu này?",
    ]
    try:
        llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0.3)
        files_text = "\n".join(f"- {name}" for name in doc_names)
        snippets_text = "\n\n".join(sample_snippets) if sample_snippets else "(Không có trích đoạn)"
        prompt = (
            "Dựa vào danh sách tài liệu và một số đoạn trích mẫu dưới đây, hãy tạo đúng 3 câu hỏi gợi ý "
            "ngắn gọn (dưới 18 từ mỗi câu), thực tế, đa dạng chủ đề và bám sát nội dung tài liệu "
            "để người dùng có thể bấm hỏi ngay bằng tiếng Việt.\n\n"
            f"Danh sách tài liệu:\n{files_text}\n\n"
            f"Đoạn trích mẫu:\n{snippets_text}\n\n"
            'Chỉ trả về JSON duy nhất dạng {"questions": ["Câu hỏi 1?", "Câu hỏi 2?", "Câu hỏi 3?"]}, '
            "không giải thích thêm."
        )
        text = llm.invoke(prompt).content
        if isinstance(text, list):
            text = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in text)
        match = re.search(r"\{.*\}", text, re.DOTALL)
        questions = json.loads(match.group(0)).get("questions", [])
        cleaned = [str(q).strip() for q in questions if str(q).strip()][:3]
        return cleaned if len(cleaned) == 3 else fallback_questions
    except Exception:
        return fallback_questions


st.set_page_config(page_title="RAG Chatbot - Hỏi đáp tài liệu", layout="wide")

# Khởi tạo session state sớm để Sidebar và khung chat dùng chung
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# Sidebar
with st.sidebar:
    st.title("📚 Dữ liệu tài liệu")
    
    st.subheader("Tải lên tài liệu mới")
    uploaded_files = st.file_uploader(
        "Chọn tài liệu (PDF, DOCX, TXT, MD)",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )
    if st.button("Xử lý & Cập nhật dữ liệu"):
        if uploaded_files:
            with st.spinner("Đang lưu file..."):
                os.makedirs(DATA_DIR, exist_ok=True)
                new_files = []
                for uploaded_file in uploaded_files:
                    file_path = os.path.join(DATA_DIR, uploaded_file.name)
                    if not os.path.exists(file_path):
                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        new_files.append(file_path)
                
            if new_files:
                try:
                    with st.spinner("Đang đọc & phân đoạn..."):
                        all_docs = []
                        for doc_path in new_files:
                            all_docs.extend(load_document(doc_path))
                        
                        text_splitter = RecursiveCharacterTextSplitter(
                            chunk_size=1000,
                            chunk_overlap=200,
                            separators=["\n\n", "\n", " ", ""]
                        )
                        chunks = text_splitter.split_documents(all_docs)
                        
                    with st.spinner("Đang sinh vector embedding..."):
                        embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
                        vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
                        vectorstore.add_documents(chunks)
                    
                    st.success("Đã thêm vào cơ sở dữ liệu!")
                    st.cache_resource.clear()
                    st.cache_data.clear()
                    st.rerun()
                except Exception as e:
                    st.error(f"Lỗi khi xử lý tài liệu: {str(e)}")
            elif uploaded_files:
                st.warning("Các file này đã tồn tại trong hệ thống.")
        else:
            st.warning("Vui lòng chọn ít nhất một file tài liệu.")

    st.markdown("---")
    pdf_files = (
        sorted(f for f in os.listdir(DATA_DIR) if f.lower().endswith(SUPPORTED_EXTS))
        if os.path.exists(DATA_DIR)
        else []
    )
    st.write("Các tài liệu hiện có:")
    if pdf_files:
        for filename in pdf_files:
            col1, col2 = st.columns([0.8, 0.2])
            with col1:
                st.markdown(f"📄 `{filename}`")
            with col2:
                if st.button("🗑️", key=f"del_{filename}", help=f"Xóa {filename}"):
                    try:
                        with st.spinner(f"Đang xóa {filename}..."):
                            # Tầng 1: Xóa vector trong ChromaDB theo metadata source
                            if os.path.exists(CHROMA_PATH):
                                embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
                                vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
                                vectorstore.delete(where={"source": filename})

                            # Tầng 2: Xóa file vật lý trong ./data/
                            file_path = os.path.join(DATA_DIR, filename)
                            if os.path.exists(file_path):
                                os.remove(file_path)

                        # Tầng 3: Làm mới cache & khởi tạo lại Hybrid Index
                        st.cache_resource.clear()
                        st.cache_data.clear()
                        st.rerun()
                    except Exception as e:
                        st.error(f"Lỗi khi xóa tài liệu {filename}: {str(e)}")
    else:
        st.info("Chưa có tài liệu nào. Vui lòng tải lên file tài liệu để bắt đầu")

    st.markdown("---")
    selected_files = st.multiselect(
        "🎯 Phạm vi tài liệu tìm kiếm",
        options=pdf_files,
        default=pdf_files,
        help="Chọn các tài liệu bạn muốn AI tập trung tìm kiếm",
    )
    top_k = st.slider("🔢 Số đoạn trích xuất tối đa (Top-k)", min_value=3, max_value=20, value=6)
    st.markdown("---")
    if st.button("🗑️ Xóa lịch sử chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()
    has_messages = len(st.session_state.messages) > 0
    export_md = format_chat_markdown(st.session_state.messages) if has_messages else ""
    st.download_button(
        label="📥 Xuất lịch sử chat (.md)",
        data=export_md,
        file_name=f"lich_su_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
        mime="text/markdown",
        use_container_width=True,
        disabled=not has_messages,
    )
    st.caption("LLM: gemini-3.5-flash | Embeddings: gemini-embedding-2")

st.title("💬 Chatbot Hỏi Đáp Tài Liệu Nội Bộ")

BROAD_QUERY_KEYWORDS = (
    "tổng hợp", "tất cả", "liệt kê", "tóm tắt", "từ part", "các file", "các tài liệu",
    "toàn bộ", "mọi file", "các part", "các phần", "so sánh", "danh sách",
)
BROAD_RANGE_PATTERN = re.compile(
    r"(part|phần|chương|bài|unit)\s*\d+\s*(đến|tới|-|–|to)\s*(part|phần|chương|bài|unit)?\s*\d+",
    re.IGNORECASE,
)


def is_broad_query(query: str, num_selected_files: int) -> bool:
    """Câu hỏi tổng hợp/liệt kê rộng qua nhiều file -> cần truy xuất cân bằng giữa các file."""
    if num_selected_files <= 1:
        return False
    q = (query or "").lower()
    return any(kw in q for kw in BROAD_QUERY_KEYWORDS) or bool(BROAD_RANGE_PATTERN.search(q))


def doc_sort_key(doc: Document):
    return (str(doc.metadata.get("source", "")), doc.metadata.get("page", 1))


def rrf_merge(*ranked_lists, top_n: int) -> list[Document]:
    """Reciprocal Rank Fusion tự định nghĩa; khóa gộp theo (source, page, nội dung)."""
    scores, doc_map = {}, {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked):
            key = (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content)
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
            doc_map[key] = doc
    ordered = sorted(scores, key=lambda k: scores[k], reverse=True)
    return [doc_map[k] for k in ordered[:top_n]]


# Khởi tạo RAG Chain (cache để không load lại nhiều lần)
@st.cache_resource
def get_rag_components():
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
    vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0.2)
    rerank_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0)

    db_data = vectorstore.get()
    docs = []
    if db_data and "documents" in db_data and db_data["documents"]:
        for content, metadata in zip(db_data['documents'], db_data['metadatas']):
            docs.append(Document(page_content=content, metadata=metadata))
            
    has_indexed_docs = len(docs) > 0

    # Cache BM25 theo tập file được chọn (được làm mới khi st.cache_resource.clear())
    bm25_cache = {}

    def bm25_search(sources: tuple, query: str, k: int) -> list[Document]:
        """BM25 chỉ trên các chunks có metadata["source"] thuộc `sources`."""
        if sources not in bm25_cache:
            subset = [d for d in docs if d.metadata.get("source") in sources]
            bm25_cache[sources] = BM25Retriever.from_documents(subset) if subset else None
        retriever_obj = bm25_cache[sources]
        if retriever_obj is None:
            return []
        retriever_obj.k = k
        return retriever_obj.invoke(query)

    def vector_search(query_vec, sources: tuple, k: int) -> list[Document]:
        """Vector search có filter {"source": {"$in": [...]}} trong ChromaDB."""
        return vectorstore.similarity_search_by_vector(
            query_vec, k=k, filter={"source": {"$in": list(sources)}}
        )

    def llm_rerank(query: str, candidates: list, top_n: int) -> list:
        """Chấm điểm 0-10 bằng LLM, trả về top_n chunks; lỗi (rate limit...) -> fallback top RRF."""
        if len(candidates) <= top_n:
            return candidates
        try:
            numbered = "\n\n".join(
                f"[{i}] {d.page_content[:600]}" for i, d in enumerate(candidates)
            )
            prompt = (
                "Chấm điểm mức độ liên quan (0-10) của từng đoạn văn bản dưới đây đối với câu hỏi.\n"
                f"Câu hỏi: {query}\n\nCác đoạn:\n{numbered}\n\n"
                f"Chỉ trả về JSON duy nhất dạng {{\"scores\": [{{\"index\": 0, \"score\": 7}}, ...]}} "
                "gồm tất cả các đoạn, không giải thích."
            )
            text = rerank_llm.invoke(prompt).content
            if isinstance(text, list):
                text = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in text)
            match = re.search(r"\{.*\}", text, re.DOTALL)
            scores = json.loads(match.group(0))["scores"]
            ranked = sorted(
                (s for s in scores if isinstance(s.get("index"), int) and 0 <= s["index"] < len(candidates)),
                key=lambda s: s.get("score", 0),
                reverse=True,
            )
            picked, seen_idx = [], set()
            for s in ranked:
                if s["index"] not in seen_idx:
                    seen_idx.add(s["index"])
                    picked.append(candidates[s["index"]])
                if len(picked) == top_n:
                    break
            return picked if picked else candidates[:top_n]
        except Exception:
            return candidates[:top_n]

    def retrieve(query: str, selected_files: list, top_k: int) -> list[Document]:
        """Hybrid Search (BM25 + Vector RRF) trong phạm vi selected_files."""
        if not has_indexed_docs or not selected_files:
            return []
        sources = tuple(sorted(selected_files))
        query_vec = embeddings.embed_query(query)

        if is_broad_query(query, len(sources)):
            # Truy xuất cân bằng: mỗi file lấy các chunks điểm cao nhất; tổng >= max(top_k, 2 * số file)
            target_total = max(top_k, len(sources) * 2)
            per_file = max(2, -(-target_total // len(sources)))  # ceil
            balanced = []
            for src in sources:
                one = (src,)
                file_docs = rrf_merge(
                    bm25_search(one, query, per_file),
                    vector_search(query_vec, one, per_file),
                    top_n=per_file,
                )
                balanced.extend(file_docs)
            return sorted(balanced, key=doc_sort_key)

        # Truy xuất thường: lấy rộng ứng viên -> RRF -> LLM Rerank -> top_k
        pool_size = min(max(top_k * 2, 6), 30)
        candidates = rrf_merge(
            bm25_search(sources, query, pool_size),
            vector_search(query_vec, sources, pool_size),
            top_n=pool_size,
        )
        return llm_rerank(query, candidates, top_n=top_k)

    retriever = RunnableLambda(lambda x: retrieve(x["query"], x["selected_files"], x["top_k"]))
    

    # 1. Chain viết lại câu hỏi (Contextualize Question)
    contextualize_q_system_prompt = (
        "Dựa vào lịch sử trò chuyện và câu hỏi mới nhất của người dùng, "
        "có thể câu hỏi này tham chiếu đến ngữ cảnh trong lịch sử trò chuyện, "
        "hãy viết lại thành một câu hỏi độc lập (standalone question) có thể hiểu được "
        "mà không cần lịch sử trò chuyện. "
        "KHÔNG trả lời câu hỏi, chỉ định dạng lại nếu cần thiết, ngược lại thì trả về nguyên bản câu hỏi."
    )
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    contextualize_q_chain = contextualize_q_prompt | llm | StrOutputParser()

    # 2. Chain trả lời chính
    qa_system_prompt = (
        "Bạn là trợ lý AI trả lời câu hỏi dựa trên các tài liệu nội bộ được cung cấp bên dưới.\n"
        "Chỉ trả lời dựa trên ngữ cảnh (context). Nếu thông tin không có trong tài liệu, hãy trả lời trung thực là không tìm thấy thông tin.\n"
        "Bắt buộc: Ở cuối câu trả lời, hãy trích dẫn nguồn tham khảo theo định dạng [Nguồn: tên_file - Trang X] của CHÍNH XÁC tài liệu mà bạn đã dùng để lấy thông tin. Tuyệt đối không liệt kê các tài liệu không liên quan.\n\n"
        "Ngữ cảnh:\n{context}"
    )

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{standalone_query}"),
    ])

    def format_docs(docs):
        return "\n\n".join(
            f"[Nguồn: {doc.metadata.get('source', 'Unknown')} - Trang {doc.metadata.get('page', 1)}]\n{doc.page_content}" 
            for doc in docs
        )

    rag_chain_from_docs = (
        RunnablePassthrough.assign(context=(lambda x: format_docs(x["context"])))
        | qa_prompt
        | llm
        | StrOutputParser()
    )

    # Lấy tối đa 6 đoạn trích mẫu đại diện (ưu tiên mỗi file nguồn 1 đoạn) cho gợi ý câu hỏi
    sample_snippets = []
    seen_sources = set()
    for doc in docs:
        src = doc.metadata.get("source", "Unknown")
        if src not in seen_sources:
            seen_sources.add(src)
            sample_snippets.append(f"[{src}] {doc.page_content[:350]}")
        if len(sample_snippets) >= 6:
            break

    return retriever, contextualize_q_chain, rag_chain_from_docs, has_indexed_docs, tuple(sample_snippets)

# Kiểm tra dữ liệu tài liệu & vector store
chat_disabled = False
retriever = None
contextualize_q_chain = None
rag_chain = None
sample_snippets: tuple[str, ...] = ()

if not pdf_files:
    st.info("Chưa có tài liệu nào. Vui lòng tải lên file tài liệu để bắt đầu")
    chat_disabled = True
elif not os.path.exists(CHROMA_PATH):
    st.error("Chưa có cơ sở dữ liệu ChromaDB. Vui lòng tải lên tài liệu mới ở Sidebar hoặc chạy `python ingest.py`!")
    chat_disabled = True
else:
    retriever, contextualize_q_chain, rag_chain, has_indexed_docs, sample_snippets = get_rag_components()
    if not has_indexed_docs:
        st.info("Chưa có tài liệu nào. Vui lòng tải lên file tài liệu để bắt đầu")
        chat_disabled = True

if pdf_files and not selected_files:
    st.warning("⚠️ Vui lòng chọn ít nhất 1 tài liệu trong mục 'Phạm vi tài liệu tìm kiếm' trên Sidebar.")
    chat_disabled = True

# Hiển thị 3 câu hỏi gợi ý khi chưa có hội thoại
if not chat_disabled and not st.session_state.messages and not st.session_state.pending_prompt:
    suggested_questions = generate_suggested_questions(tuple(pdf_files), sample_snippets)
    if suggested_questions:
        st.caption("💡 Gợi ý câu hỏi nhanh từ tài liệu hiện có:")
        cols = st.columns(3)
        for idx, question in enumerate(suggested_questions):
            with cols[idx]:
                if st.button(question, key=f"suggested_q_{idx}", use_container_width=True):
                    st.session_state.pending_prompt = question
                    st.rerun()

# Hiển thị lịch sử chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "contexts" in message and message["contexts"]:
            with st.expander("🔍 Xem trích đoạn văn bản gốc"):
                for doc in message["contexts"]:
                    source = doc.metadata.get('source', 'Unknown')
                    page = doc.metadata.get('page', 1)
                    st.markdown(f"**📄 File: {source} | Trang: {page}**")
                    st.code(doc.page_content, language="markdown")

def filter_cited_contexts(answer: str, context_docs: list[Document], fallback_all: bool = False) -> list[Document]:
    """Chỉ giữ lại các chunks thuộc file nguồn được LLM trích dẫn; fallback top 2 RRF nếu không khớp."""
    if not context_docs:
        return []

    answer_lower = (answer or "").lower()
    matched_docs = [
        doc
        for doc in context_docs
        if (src := doc.metadata.get("source", "")) and src.lower() in answer_lower
    ]

    if not matched_docs:
        matched_docs = [
            doc
            for doc in context_docs
            if (src := doc.metadata.get("source", ""))
            and (stem := os.path.splitext(src)[0])
            and stem.lower() in answer_lower
        ]

    if matched_docs:
        return sorted(matched_docs, key=doc_sort_key) if fallback_all else matched_docs
    return context_docs if fallback_all else context_docs[:2]


# Xử lý câu hỏi người dùng (từ khung nhập hoặc từ nút câu hỏi gợi ý)
chat_input_text = st.chat_input(
    "Hỏi điều gì đó về nội quy, sổ tay, phúc lợi...",
    disabled=chat_disabled,
)
prompt_text = None
if not chat_disabled:
    if st.session_state.pending_prompt:
        prompt_text = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
    elif chat_input_text:
        prompt_text = chat_input_text

if prompt_text:
    st.session_state.messages.append({"role": "user", "content": prompt_text})
    with st.chat_message("user"):
        st.markdown(prompt_text)

    with st.chat_message("assistant"):
        with st.spinner("Đang tìm kiếm thông tin..."):
            # Lấy tối đa 6 tin nhắn gần nhất (trừ câu hỏi hiện tại)
            chat_history = []
            history_msgs = st.session_state.messages[:-1][-6:]
            for msg in history_msgs:
                if msg["role"] == "user":
                    chat_history.append(HumanMessage(content=msg["content"]))
                else:
                    chat_history.append(AIMessage(content=msg["content"]))
            
            # Viết lại câu hỏi nếu có lịch sử
            if chat_history:
                standalone_query = contextualize_q_chain.invoke({
                    "chat_history": chat_history,
                    "input": prompt_text
                })
            else:
                standalone_query = prompt_text
                
            context_docs = retriever.invoke({
                "query": standalone_query,
                "selected_files": selected_files,
                "top_k": top_k,
            })
            broad_mode = is_broad_query(standalone_query, len(selected_files))
            
        stream_generator = rag_chain.stream({
            "context": context_docs,
            "chat_history": chat_history,
            "standalone_query": standalone_query
        })
        answer = st.write_stream(stream_generator)
        
        displayed_contexts = filter_cited_contexts(answer, context_docs, fallback_all=broad_mode)
        if displayed_contexts:
            with st.expander("🔍 Xem trích đoạn văn bản gốc"):
                for doc in displayed_contexts:
                    source = doc.metadata.get('source', 'Unknown')
                    page = doc.metadata.get('page', 1)
                    st.markdown(f"**📄 File: {source} | Trang: {page}**")
                    st.code(doc.page_content, language="markdown")
                    
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "contexts": displayed_contexts
        })
        st.rerun()