"""
FastAPI application entry point.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from src.api.routes import anomalies, solutions, tickets
from src.api.schemas import HealthResponse
from src.api.state import load_state, app_state
from src.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up — loading models …")
    settings.ensure_dirs()
    load_state()
    logger.info("All models loaded. API ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Intelligent Support System",
    description="AI-powered ticket classification, solution retrieval, and anomaly detection.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(tickets.router)
app.include_router(solutions.router)
app.include_router(anomalies.router)


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    try:
        state = app_state()
        from src.rag.vector_store import collection_count
        from src.rag.generator import check_ollama_available
        return HealthResponse(
            status="ok",
            models_loaded=state.best_classifier is not None,
            vector_store_docs=collection_count(),
            graph_nodes=state.graph.G.number_of_nodes() if state.graph else 0,
            ollama_available=check_ollama_available(),
        )
    except RuntimeError:
        return HealthResponse(
            status="not_ready",
            models_loaded=False,
            vector_store_docs=0,
            graph_nodes=0,
            ollama_available=False,
        )


@app.get("/", tags=["system"])
async def root() -> dict:
    return {
        "name": "Intelligent Support System",
        "docs": "/docs",
        "health": "/health",
    }
