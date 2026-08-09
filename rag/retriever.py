import sys
import json
import os
sys.stdout.reconfigure(encoding='utf-8')
from vector_store import load_index

_vector_store = None

def retrieve_documents(query, k=10, score_threshold=0.75):
    global _vector_store
    if _vector_store is None:
        _vector_store = load_index()
        
    # similarity_search_with_score returns a list of (Document, float) tuples
    results = _vector_store.similarity_search_with_score(query, k=k)
    
    formatted_results = []
    seen = set()
    
    for doc, score in results:
        # FAISS returns L2 distance by default (lower is better)
        if score > score_threshold:
            continue
            
        source = doc.metadata.get('source', 'Unknown')
        # Extract just the filename, handling both / and \ in paths
        filename = os.path.basename(source.replace('\\', '/'))
        page = doc.metadata.get('page', 'Unknown')
        
        key = (filename, page)
        if key in seen:
            continue
        seen.add(key)
        
        result_dict = {
            "document": filename,
            "page": page,
            "score": float(score),
            "content": doc.page_content
        }
        formatted_results.append(result_dict)
        
    # Keep only the top 5 after filtering
    formatted_results = formatted_results[:5]
    
    for res in formatted_results:
        print(json.dumps(res, indent=4))
        
    return formatted_results
