# pdf_indexer.py
import uuid
import re
from pypdf import PdfReader
from langchain.vectorstores import Chroma
from langchain.docstore.document import Document
from embeddings import embeddings

COLLECTION_NAME = "rag_pdfs"
VECTOR_DB_DIR = "chroma_db"

def extract_text_from_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def chunk_text(text, chunk_size=500):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) > chunk_size:
            chunks.append(current.strip())
            current = sentence + " "
        else:
            current += sentence + " "
    if current.strip():
        chunks.append(current.strip())
    return chunks

def index_pdf(file_path):
    text = extract_text_from_pdf(file_path)
    chunks = chunk_text(text)

    documents = [Document(page_content=chunk) for chunk in chunks]

    db = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embeddings
    )

    db.add_documents(documents)
    db.persist()