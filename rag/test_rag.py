from retriever import retrieve_documents
import os
from pdf_loader import load_pdfs
from chunker import chunk_documents
from vector_store import create_and_save_index

def run_tests():
    if not os.path.exists("faiss_index"):
        print("Setting up index first...")
        docs = load_pdfs()
        if not docs:
            print("No documents to index. Put pdfs in ../data/reports/")
            return
        chunks = chunk_documents(docs)
        create_and_save_index(chunks)
        print("\nSetup complete. Running tests...\n")
        
    QUERY_MAP = {
        "IT-Software / Software Services": "IT software industry India software developers AI automation employment",
        "Accounting / Taxation / Finance": "accounting finance taxation accountants AI automation employment",
        "Healthcare": "Healthcare sector in India, medical professionals, AI in healthcare, automation, employment, future jobs, hospitals",
        "Education": "education teaching schools universities AI automation online learning",
        "Semiconductors": "semiconductors microchips hardware manufacturing AI automation",
        "Agriculture": "agriculture farming crops tractors automation AI employment"
    }
    
    for category, expanded_query in QUERY_MAP.items():
        print(f"\n=========================================")
        print(f"Testing Category: {category}")
        print(f"Expanded Query: {expanded_query}")
        print(f"=========================================\n")
        retrieve_documents(expanded_query, k=8)

if __name__ == "__main__":
    run_tests()
