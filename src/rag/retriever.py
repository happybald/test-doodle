"""
Hybrid retriever: vector search (ChromaDB) + BM25 keyword search + graph boosting.
Re-ranks by resolution success rate and category relevance.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from loguru import logger
from rank_bm25 import BM25Okapi

from src.rag.vector_store import semantic_search
from src.rag.graph import KnowledgeGraph


@dataclass
class RetrievedDoc:
    ticket_id: str
    document: str
    metadata: dict
    vector_score: float = 0.0
    bm25_score: float = 0.0
    graph_boost: float = 0.0
    final_score: float = 0.0


class HybridRetriever:
    def __init__(
        self,
        bm25_corpus: list[dict] | None = None,
        graph: KnowledgeGraph | None = None,
        vector_weight: float = 0.5,
        bm25_weight: float = 0.3,
        graph_weight: float = 0.2,
    ):
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.graph_weight = graph_weight
        self.graph = graph
        self._bm25: BM25Okapi | None = None
        self._bm25_docs: list[dict] = []

        if bm25_corpus:
            self._build_bm25(bm25_corpus)

    def _build_bm25(self, tickets: list[dict]) -> None:
        logger.info(f"Building BM25 index over {len(tickets):,} tickets …")
        self._bm25_docs = tickets
        tokenized = [
            _tokenize(
                f"{t.get('subject','')} {t.get('description','')} {t.get('resolution','')}"
            )
            for t in tickets
        ]
        self._bm25 = BM25Okapi(tokenized)
        logger.info("BM25 index ready")

    def retrieve(
        self,
        query: str,
        predicted_category: str | None = None,
        product: str | None = None,
        n_results: int = 5,
    ) -> list[RetrievedDoc]:
        # 1. Vector search
        where_filter = {"category": predicted_category} if predicted_category else None
        vec_hits = semantic_search(query, n_results=n_results * 2, where=where_filter)

        # Fallback: no category filter if no hits
        if not vec_hits and predicted_category:
            vec_hits = semantic_search(query, n_results=n_results * 2)

        # 2. BM25 search
        bm25_scores: dict[str, float] = {}
        if self._bm25 is not None:
            tokens = _tokenize(query)
            raw_scores = self._bm25.get_scores(tokens)
            top_idx = np.argsort(raw_scores)[::-1][: n_results * 2]
            max_score = raw_scores[top_idx[0]] if len(top_idx) > 0 else 1.0
            for idx in top_idx:
                tid = self._bm25_docs[idx].get("ticket_id", str(idx))
                bm25_scores[tid] = float(raw_scores[idx]) / (max_score + 1e-9)

        # 3. Graph boosting
        graph_boost_map: dict[str, float] = {}
        if self.graph and predicted_category and product:
            related_codes = self.graph.get_related_resolutions(predicted_category, product)
            for hit in vec_hits:
                code = hit["metadata"].get("resolution_code", "")
                if code in related_codes:
                    rank_boost = 1.0 - (related_codes.index(code) / len(related_codes))
                    graph_boost_map[hit["metadata"].get("ticket_id", "")] = rank_boost * 0.3

        # 4. Merge and re-rank
        docs_map: dict[str, RetrievedDoc] = {}
        for hit in vec_hits:
            tid = hit["metadata"].get("ticket_id", hit["document"][:20])
            docs_map[tid] = RetrievedDoc(
                ticket_id=tid,
                document=hit["document"],
                metadata=hit["metadata"],
                vector_score=hit["score"],
                bm25_score=bm25_scores.get(tid, 0.0),
                graph_boost=graph_boost_map.get(tid, 0.0),
            )

        for tid, bm25_s in bm25_scores.items():
            if tid not in docs_map:
                idx = next(
                    (i for i, t in enumerate(self._bm25_docs) if t.get("ticket_id") == tid), None
                )
                if idx is not None:
                    t = self._bm25_docs[idx]
                    docs_map[tid] = RetrievedDoc(
                        ticket_id=tid,
                        document=f"{t.get('subject','')} {t.get('resolution','')}",
                        metadata={k: str(v) for k, v in t.items() if isinstance(v, (str, int, float, bool))},
                        vector_score=0.0,
                        bm25_score=bm25_s,
                    )

        for doc in docs_map.values():
            success_boost = float(doc.metadata.get("satisfaction_score", 3)) / 5.0
            doc.final_score = (
                self.vector_weight * doc.vector_score
                + self.bm25_weight * doc.bm25_score
                + self.graph_weight * (doc.graph_boost + success_boost * 0.1)
            )

        ranked = sorted(docs_map.values(), key=lambda d: d.final_score, reverse=True)
        return ranked[:n_results]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())
