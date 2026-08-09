from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_documents(docs, chunk_size=1000, chunk_overlap=200):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(docs)
    
    current_source = None
    current_page = None
    chunk_count = 0
    
    for chunk in chunks:
        source = chunk.metadata.get('source', 'Unknown')
        filename = source.split('\\')[-1].split('/')[-1].replace('.pdf', '')
        page = chunk.metadata.get('page', 'Unknown')
        
        if filename != current_source:
            current_source = filename
            print(f"\n{filename}")
            
        if page != current_page:
            current_page = page
            print(f"\nPage {page}")
            chunk_count = 0
            
        chunk_count += 1
        print(f"Chunk {chunk_count}")
        
    return chunks

if __name__ == "__main__":
    from pdf_loader import load_pdfs
    docs = load_pdfs()
    if docs:
        chunk_documents(docs)
