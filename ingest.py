import os
import sys
import glob
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

# Set stdout to utf-8 to avoid UnicodeEncodeError on Windows
if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

# Load API key từ .env
load_dotenv()

DATA_DIR = "./data"
CHROMA_PATH = "./chroma_db"

def load_document(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        docs = PyPDFLoader(file_path).load()
        for doc in docs:
            doc.metadata["page"] = doc.metadata.get("page", 0) + 1  # Trang bắt đầu từ 1
    elif ext == ".docx":
        docs = Docx2txtLoader(file_path).load()
        for doc in docs:
            doc.metadata["page"] = 1
    else:  # .txt, .md
        docs = TextLoader(file_path, encoding="utf-8").load()
        for doc in docs:
            doc.metadata["page"] = 1
    for doc in docs:
        doc.metadata["source"] = os.path.basename(file_path)
    return docs

def run_ingestion():
    print("--- 1. Quét và đọc các file tài liệu (PDF, DOCX, TXT, MD) ---")
    pdf_files = sorted(
        p for ext in ("pdf", "docx", "txt", "md")
        for p in glob.glob(os.path.join(DATA_DIR, f"*.{ext}"))
    )
    if not pdf_files:
        print("Không tìm thấy tài liệu nào trong thư mục ./data!")
        return

    all_docs = []
    for pdf_path in pdf_files:
        print(f"Đang đọc: {os.path.basename(pdf_path)}")
        all_docs.extend(load_document(pdf_path))

    print(f"\nTổng cộng đọc được {len(all_docs)} trang tài liệu.")

    print("\n--- 2. Chia nhỏ văn bản (Chunking) ---")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(all_docs)
    print(f"Tạo thành {len(chunks)} đoạn văn bản (chunks).")

    print("\n--- 3. Khởi tạo Embeddings & Lưu vào ChromaDB ---")
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
    
    # Tạo hoặc cập nhật Chroma vectorstore
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    print(f"Hoàn tất nạp dữ liệu vào Vector Store tại '{CHROMA_PATH}'!")

if __name__ == "__main__":
    run_ingestion()