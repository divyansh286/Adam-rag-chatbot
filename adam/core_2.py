"""In-memory RAG service with lazy models and bounded retrieval."""
from functools import lru_cache
from threading import RLock
import os
import faiss
import numpy as np

lock = RLock()
documents = []
index = None

@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

@lru_cache(maxsize=1)
def get_generator():
    from transformers import pipeline
    return pipeline("text2text-generation", model=os.getenv("ADAM_MODEL", "google/flan-t5-small"))

def chunk_text(text, size=100, overlap=15):
    words = text.split()
    return [" ".join(words[i:i+size]) for i in range(0, len(words), size-overlap)
            if i == 0 or i+overlap < len(words)]

def add_documents(texts):
    global index
    chunks = [chunk for text in texts for chunk in chunk_text(text)]
    if not chunks:
        raise ValueError("Provide at least one non-empty document")
    with lock:
        if len(documents) + len(chunks) > 10000:
            raise ValueError("Index capacity exceeded")
        vectors = np.ascontiguousarray(get_embedder().encode(chunks), dtype=np.float32)
        if index is None:
            index = faiss.IndexFlatL2(vectors.shape[1])
        index.add(vectors)
        documents.extend(chunks)
    return len(chunks)

def retrieve(query, top_k=3):
    with lock:
        if index is None or not documents:
            return []
        vector = np.ascontiguousarray(get_embedder().encode([query]), dtype=np.float32)
        distances, ids = index.search(vector, min(max(1, top_k), len(documents)))
        return [{"chunk_id": int(i), "text": documents[i], "distance": float(d)}
                for d, i in zip(distances[0], ids[0]) if 0 <= i < len(documents)]

def generate_answer(query, context):
    with lock:
        generator = get_generator()
        prompt = f"Answer using the context. If insufficient, say so. Question: {query}\nContext: {context}"
        return generator(prompt, max_new_tokens=128, truncation=True, do_sample=False)[0]["generated_text"]

def rag_result(query, top_k=3):
    hits = retrieve(query, top_k)
    if not hits:
        return {"answer": "No documents indexed. Add documents first.", "sources": []}
    return {"answer": generate_answer(query, "\n".join(h["text"] for h in hits)), "sources": hits}

def rag_pipeline(query):
    return rag_result(query)["answer"]
