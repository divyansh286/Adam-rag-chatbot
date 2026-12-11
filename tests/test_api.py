from fastapi.testclient import TestClient
import api
from adam import core_2

client = TestClient(api.app)

def test_health():
    assert client.get("/health").json() == {"status": "ok"}

def test_empty_index():
    assert core_2.rag_result("question")["sources"] == []

def test_validation():
    assert client.post("/add-docs", json={"docs": []}).status_code == 422
    assert client.post("/ask", json={"query": "x", "top_k": 0}).status_code == 422

def test_chunking():
    assert core_2.chunk_text("a b c") == ["a b c"]
    assert core_2.chunk_text(" ") == []

def test_small_corpus(monkeypatch):
    import numpy as np
    class Embedder:
        def encode(self, texts):
            return np.ones((len(texts), 3), dtype=np.float32)
    monkeypatch.setattr(core_2, "get_embedder", lambda: Embedder())
    monkeypatch.setattr(core_2, "documents", [])
    monkeypatch.setattr(core_2, "index", None)
    assert core_2.add_documents(["sample"]) == 1
    assert len(core_2.retrieve("query", 5)) == 1
