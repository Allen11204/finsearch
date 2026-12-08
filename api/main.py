"""FastAPI app: wraps search/ and rag/ and serves the demo page.

Run from the project root:  python -m uvicorn api.main:app
"""
import logging
import time
from contextlib import asynccontextmanager
from typing import Literal

import ollama
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from pydantic import BaseModel, Field

from api.cache import fetch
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

log = logging.getLogger("uvicorn.error")


def cached(response, method, query, compute, **params):
    # The cache status goes in a header, so the response bodies keep the README data contracts
    start = time.perf_counter()
    value, status = fetch(method, query, compute, **params)
    response.headers["X-Cache"] = status
    log.info("method=%s cache=%s ms=%.0f", method, status, (time.perf_counter() - start) * 1000)
    return value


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
    response: Response,
    q: str = Query(min_length=1, max_length=500),
    method: Literal["bm25", "dense", "hybrid", "rerank"] = "hybrid",
    size: int = Query(5, ge=1, le=20),
):
    def run():
        return [to_search_result(r, method) for r in SEARCHERS[method](q, size=size)]

    try:
        # Only reranked results are slow enough to be worth caching
        results = cached(response, method, q, run, size=size) if method == "rerank" else run()
    except OpenSearchConnectionError:
        raise HTTPException(503, OPENSEARCH_DOWN)
    return {"query": q, "method": method, "results": results}


@app.post("/ask")
def ask(request: AskRequest, response: Response):
    # "RAG answer" data contract in README, plus "n" on each citation and generation_seconds
    try:
        result = cached(response, "ask", request.question, lambda: answer(request.question))
        # A cache hit may differ in capitalization or spacing: echo what was actually asked
        return {**result, "question": request.question}
    except OpenSearchConnectionError:
        raise HTTPException(503, OPENSEARCH_DOWN)
    except ConnectionError:
        raise HTTPException(503, "Can't reach Ollama. Start it and try again.")
    except ollama.ResponseError as e:
        raise HTTPException(503, f"The language model failed: {e.error}")
