# Adam — Retrieval-Augmented Generation Chatbot

A Python RAG prototype by [Divyansh Dwivedi](https://github.com/divyansh286). Combines MiniLM embeddings, FAISS exact L2 vector search and FLAN-T5 generation with a FastAPI service.

## Architecture
```mermaid
flowchart LR
 D[Documents] --> C[Overlapping chunks]
 C --> E[MiniLM embeddings]
 E --> I[FAISS index]
 Q[Question] --> QE[Query embedding]
 QE --> I
 I --> R[Ranked passages]
 R --> G[FLAN-T5]
 Q --> G
 G --> A[Answer]
 R --> S[Retrieved passages and distances]
```

Models load on first use. Retrieval handles empty indexes and small corpora; the API validates inputs and returns retrieved chunk IDs, text and distances for inspection. Distances are not calibrated confidence scores.

## Run locally
Python 3.10 recommended.
```sh
pip install -r requirements.txt
uvicorn api:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000/docs.

```sh
curl -X POST http://localhost:8000/add-docs -H 'Content-Type: application/json' -d '{"docs":["FAISS provides vector similarity search."]}'
curl -X POST http://localhost:8000/ask -H 'Content-Type: application/json' -d '{"query":"What does FAISS provide?","top_k":3}'
```

## Docker
```sh
docker build -t adam-rag .
docker run --rm -p 127.0.0.1:8000:8000 adam-rag
```

## Tests
```sh
pip install pytest httpx
python -m pytest -q
```
Tests use lightweight stubs to avoid downloading model weights.

## Limitations
Single-process in-memory index; data is lost on restart. No authentication or tenant isolation. FLAN-T5 may truncate long contexts or generate unsupported claims; inspect retrieved passages. Intended for local demonstrations, not public production deployment. Legacy UI examples and notebooks are retained; the REST API is the primary supported interface.
