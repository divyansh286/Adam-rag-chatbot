import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from adam.services import load_docs, ask_question

logger = logging.getLogger(__name__)
app = FastAPI(title="Adam RAG Chatbot", version="1.1")

class DocsRequest(BaseModel):
    docs: list[str] = Field(min_length=1, max_length=100)

class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(3, ge=1, le=5)

@app.post("/add-docs")
def add_docs(req: DocsRequest):
    if sum(map(len, req.docs)) > 200000 or not all(d.strip() for d in req.docs):
        raise HTTPException(422, "Documents must be non-empty and total at most 200,000 characters")
    try:
        return load_docs(req.docs)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except Exception:
        logger.exception("Ingestion failed")
        raise HTTPException(500, "Ingestion failed")

@app.post("/ask")
def ask(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(422, "Query cannot be blank")
    try:
        return ask_question(req.query, req.top_k)
    except Exception:
        logger.exception("Retrieval failed")
        raise HTTPException(500, "Retrieval failed")

@app.get("/health")
def health():
    return {"status": "ok"}
