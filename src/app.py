from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.ranker import SearchEngine

BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_PATH = BASE_DIR / "data" / "index.json"
STATIC_DIR = BASE_DIR / "static"

_engine: SearchEngine | None = None


def get_engine() -> SearchEngine:
    global _engine
    if _engine is None:
        _engine = SearchEngine.from_file(INDEX_PATH)
    return _engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_engine()
    yield


app = FastAPI(
    title="Mini Search Engine API",
    description="From-scratch Web Crawler, Inverted Index, Prefix Trie, BM25, and PageRank Search Engine",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health_check() -> dict:
    engine = get_engine()
    return {"status": "ok", "docs_loaded": engine.num_docs}


@app.get("/api/search")
def search_endpoint(
    q: str = Query(..., min_length=1, max_length=200, description="Search query"),
    mode: Literal["hybrid", "bm25", "pagerank"] = Query("hybrid", description="Ranking algorithm"),
    alpha: float = Query(0.75, ge=0.0, le=1.0, description="BM25 weight in hybrid mode"),
    top_k: int = Query(10, ge=1, le=50, description="Maximum results to return"),
) -> dict:
    return get_engine().search(query=q, top_k=top_k, mode=mode, alpha=alpha)


@app.get("/api/autocomplete")
def autocomplete_endpoint(
    prefix: str = Query("", max_length=100, description="Prefix to complete"),
    limit: int = Query(6, ge=1, le=15, description="Max suggestions"),
) -> dict:
    return {"prefix": prefix, "suggestions": get_engine().autocomplete(prefix=prefix, limit=limit)}


@app.get("/api/stats")
def stats_endpoint() -> dict:
    return get_engine().get_stats()


@app.get("/api/pagerank/top")
def top_pagerank_endpoint(
    limit: int = Query(10, ge=1, le=25, description="Number of top authority pages"),
) -> dict:
    return {"pages": get_engine().get_top_pagerank(limit=limit)}