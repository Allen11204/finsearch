"""FastAPI app: wraps search/ and rag/ and serves the demo page.

Run from the project root:  python -m uvicorn api.main:app
"""
from contextlib import asynccontextmanager
from typing import Literal

import ollama
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from pydantic import BaseModel, Field

from config import ROOT
from models.cross_encoder import score_pairs
from models.embeddings import embed_query
from rag.answer import answer
from search.rerank import search_with_rerank
from search.retrieval import bm25_search, hybrid_search, vector_search

SEARCHERS = {
    "bm25": bm25_search,
    "dense": vector_search,
    "hybrid": hybrid_search,
    "rerank": lambda query, size: search_with_rerank(query, top_k=size),
}

OPENSEARCH_DOWN = "Can't reach OpenSearch. Start it and try again."


@asynccontextmanager
async def lifespan(app):
    # Load both models at startup so the first search of a demo isn't slow
    embed_query("warm up")
    score_pairs([("warm up", "warm up")])
    yield


app = FastAPI(title="FinSearch", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def to_search_result(r, method):
    # "Search result" data contract in README. For rerank, the score shown is the cross-encoder's.
    return {
        "id": r["id"],
        "company": r["company"],
        "year": r["year"],
        "section": r["section"],
        "score": r["rerank_score"] if method == "rerank" else r["score"],
        "text": r["text"],
    }


@app.get("/")
def index():
    return FileResponse(ROOT / "frontend" / "index.html")


@app.get("/search")
def search(
    q: str = Query(min_length=1, max_length=500),
    method: Literal["bm25", "dense", "hybrid", "rerank"] = "hybrid",
    size: int = Query(5, ge=1, le=20),
):
    try:
        results = SEARCHERS[method](q, size=size)
    except OpenSearchConnectionError:
        raise HTTPException(503, OPENSEARCH_DOWN)
    return {"query": q, "method": method, "results": [to_search_result(r, method) for r in results]}


@app.post("/ask")
def ask(request: AskRequest):
    # "RAG answer" data contract in README, plus "n" on each citation and generation_seconds
    try:
        return answer(request.question)
    except OpenSearchConnectionError:
        raise HTTPException(503, OPENSEARCH_DOWN)
    except ConnectionError:
        raise HTTPException(503, "Can't reach Ollama. Start it and try again.")
    except ollama.ResponseError as e:
        raise HTTPException(503, f"The language model failed: {e.error}")
