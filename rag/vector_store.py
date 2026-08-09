import os
from langchain_community.vectorstores import FAISS
from embedder import get_embedder

def create_and_save_index(chunks, save_path="faiss_index"):
    embedder = get_embedder()
    vector_store = FAISS.from_documents(chunks, embedder)
    
    os.makedirs(save_path, exist_ok=True)
    vector_store.save_local(save_path)
    print(f"FAISS index saved to {save_path}/")
    return vector_store

def load_index(save_path="faiss_index"):
    embedder = get_embedder()
    # FAISS requires explicit permission to deserialize files locally
    vector_store = FAISS.load_local(save_path, embedder, allow_dangerous_deserialization=True)
    return vector_store

if __name__ == "__main__":
    from pdf_loader import load_pdfs
    from chunker import chunk_documents
    
    docs = load_pdfs()
    if docs:
        chunks = chunk_documents(docs)
        create_and_save_index(chunks)
