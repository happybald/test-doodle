"""
ChromaDB 1.x vector store.

Stores ticket resolutions with their embeddings + metadata for retrieval.
"""
from __future__ import annotations

import chromadb
from chromadb import Collection
from loguru import logger

from src.config import settings
from src.rag.embeddings import embed

COLLECTION_NAME = "ticket_resolutions"

_client: chromadb.PersistentClient | None = None
_collection: Collection | None = None


def get_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return _client


def get_collection() -> Collection:
    global _collection
    if _collection is None:
        _collection = get_client().get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def index_tickets(tickets: list[dict], batch_size: int = 512) -> None:
    """
    Index resolved tickets into ChromaDB.
    Each document = subject + description + resolution.
    """
    col = get_collection()
    logger.info(f"Indexing {len(tickets):,} tickets into ChromaDB …")

    for i in range(0, len(tickets), batch_size):
        batch = tickets[i : i + batch_size]

        ids = [t["ticket_id"] for t in batch]
        docs = [
            f"{t.get('subject', '')} {t.get('description', '')} {t.get('resolution', '')}".strip()
            for t in batch
        ]
        metadatas = [
            {
                "category": str(t.get("category", "")),
                "subcategory": str(t.get("subcategory", "")),
                "product": str(t.get("product", "")),
                "resolution_code": str(t.get("resolution_code", "")),
                "resolution_time_hours": float(t.get("resolution_time_hours", 0) or 0),
                "satisfaction_score": float(t.get("satisfaction_score", 0) or 0),
                "resolution_helpful": bool(t.get("resolution_helpful", False)),
                "priority": str(t.get("priority", "")),
            }
            for t in batch
        ]
        embeddings = embed(docs, batch_size=256).tolist()

        # Upsert to handle reruns
        col.upsert(ids=ids, documents=docs, embeddings=embeddings, metadatas=metadatas)
        logger.debug(f"Indexed batch {i // batch_size + 1} ({len(batch)} docs)")

    logger.info(f"ChromaDB collection '{COLLECTION_NAME}' now has {col.count():,} entries")


def semantic_search(
    query: str,
    n_results: int = 10,
    where: dict | None = None,
) -> list[dict]:
    """Vector similarity search. Returns list of result dicts."""
    col = get_collection()
    query_emb = embed([query])[0].tolist()
    results = col.query(
        query_embeddings=[query_emb],
        n_results=min(n_results, col.count()),
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({
            "document": doc,
            "metadata": meta,
            "score": 1.0 - dist,  # cosine similarity
        })
    return hits


def collection_count() -> int:
    return get_collection().count()
