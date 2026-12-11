from .core_2 import add_documents, rag_result

def load_docs(docs):
    return {"status": "documents loaded", "count": len(docs), "chunks": add_documents(docs)}

def ask_question(query, top_k=3):
    return rag_result(query, top_k)
