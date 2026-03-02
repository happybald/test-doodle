"""
Graph-RAG using NetworkX.

Nodes: Product, Category, Subcategory, ResolutionCode, KBArticle, ErrorCode
Edges: weighted by co-occurrence / success rate

Used to boost retrieval with relationship-aware context.
"""
from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path

import networkx as nx
from loguru import logger

from src.config import settings

GRAPH_PATH = settings.models_dir / "knowledge_graph.pkl"


class KnowledgeGraph:
    def __init__(self):
        self.G = nx.Graph()

    def build(self, tickets: list[dict]) -> "KnowledgeGraph":
        logger.info(f"Building knowledge graph from {len(tickets):,} tickets …")
        edge_weights: dict[tuple, dict] = defaultdict(lambda: {"count": 0, "success": 0})

        for t in tickets:
            product = t.get("product", "")
            category = t.get("category", "")
            subcategory = t.get("subcategory", "")
            resolution_code = t.get("resolution_code", "")
            kb_helpful = t.get("kb_articles_helpful") or []
            helpful = bool(t.get("resolution_helpful", False))

            nodes = [
                (f"product:{product}", {"type": "product"}),
                (f"category:{category}", {"type": "category"}),
                (f"subcategory:{subcategory}", {"type": "subcategory"}),
            ]
            if resolution_code:
                nodes.append((f"resolution:{resolution_code}", {"type": "resolution_code"}))
            for kb in kb_helpful:
                nodes.append((f"kb:{kb}", {"type": "kb_article"}))
            self.G.add_nodes_from(nodes)

            pairs = [
                (f"product:{product}", f"category:{category}"),
                (f"category:{category}", f"subcategory:{subcategory}"),
            ]
            if resolution_code:
                pairs.append((f"subcategory:{subcategory}", f"resolution:{resolution_code}"))
            for kb in kb_helpful:
                pairs.append((f"category:{category}", f"kb:{kb}"))

            for a, b in pairs:
                key = (min(a, b), max(a, b))
                edge_weights[key]["count"] += 1
                if helpful:
                    edge_weights[key]["success"] += 1

        for (a, b), stats in edge_weights.items():
            success_rate = stats["success"] / stats["count"] if stats["count"] > 0 else 0
            self.G.add_edge(a, b, weight=stats["count"], success_rate=success_rate)

        logger.info(
            f"Graph built: {self.G.number_of_nodes():,} nodes, "
            f"{self.G.number_of_edges():,} edges"
        )
        return self

    def get_related_resolutions(
        self, category: str, product: str, top_k: int = 5
    ) -> list[str]:
        """Resolution codes for this category/product, ranked by success rate."""
        candidates: dict[str, float] = {}
        for node in [f"category:{category}", f"product:{product}"]:
            if node not in self.G:
                continue
            for neighbor in self.G.neighbors(node):
                if neighbor.startswith("resolution:"):
                    rate = self.G[node][neighbor].get("success_rate", 0)
                    candidates[neighbor] = max(candidates.get(neighbor, 0), rate)

        ranked = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
        return [r.replace("resolution:", "") for r, _ in ranked[:top_k]]

    def get_related_kb(self, category: str, top_k: int = 5) -> list[str]:
        cat_node = f"category:{category}"
        if cat_node not in self.G:
            return []
        neighbors = [
            (n, self.G[cat_node][n].get("success_rate", 0))
            for n in self.G.neighbors(cat_node)
            if n.startswith("kb:")
        ]
        neighbors.sort(key=lambda x: x[1], reverse=True)
        return [n.replace("kb:", "") for n, _ in neighbors[:top_k]]

    def get_product_categories(self, product: str) -> list[str]:
        prod_node = f"product:{product}"
        if prod_node not in self.G:
            return []
        return [
            n.replace("category:", "")
            for n in self.G.neighbors(prod_node)
            if n.startswith("category:")
        ]

    def save(self, path: Path | None = None) -> None:
        path = Path(path or GRAPH_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"Knowledge graph saved to {path}")

    @classmethod
    def load(cls, path: Path | None = None) -> "KnowledgeGraph":
        path = Path(path or GRAPH_PATH)
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info(f"Knowledge graph loaded from {path}")
        return obj
