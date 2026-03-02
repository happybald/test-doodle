"""
GET  /solutions/search  — Standalone semantic search for solutions
POST /solutions/rerank  — Re-rank provided candidates with graph context
"""
from __future__ import annotations

from fastapi import APIRouter, Query

from src.api.schemas import RetrievedTicket
from src.api.state import app_state

router = APIRouter(prefix="/solutions", tags=["solutions"])


@router.get("/search", response_model=list[RetrievedTicket])
async def search_solutions(
    query: str = Query(..., description="Search query"),
    category: str = Query(default="", description="Optional category filter"),
    product: str = Query(default="", description="Optional product filter"),
    n: int = Query(default=5, ge=1, le=20),
) -> list[RetrievedTicket]:
    """Hybrid search: vector similarity + BM25 + graph boosting."""
    state = app_state()
    docs = state.retriever.retrieve(
        query=query,
        predicted_category=category or None,
        product=product or None,
        n_results=n,
    )
    return [
        RetrievedTicket(
            ticket_id=d.ticket_id,
            document=d.document[:300],
            category=d.metadata.get("category", ""),
            resolution_code=d.metadata.get("resolution_code", ""),
            satisfaction_score=float(d.metadata.get("satisfaction_score", 0)),
            final_score=round(d.final_score, 4),
        )
        for d in docs
    ]
