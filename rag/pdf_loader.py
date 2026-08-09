import os
from langchain_community.document_loaders import PyPDFLoader

def load_pdfs(reports_dir="../data/reports"):
    docs = []
    if not os.path.exists(reports_dir):
        print(f"Directory {reports_dir} not found.")
        return docs
        
    for filename in os.listdir(reports_dir):
        if filename.endswith(".pdf"):
            filepath = os.path.join(reports_dir, filename)
            loader = PyPDFLoader(filepath)
            pages = loader.load()
            print(f"Loaded {filename}")
            print(f"Pages : {len(pages)}\n")
            docs.extend(pages)
    return docs

if __name__ == "__main__":
    load_pdfs()
