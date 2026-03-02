"""
Step 1: Ingest raw tickets, run quality checks, build feature store,
        index into ChromaDB, build knowledge graph.

Usage:
    python scripts/ingest.py
    python scripts/ingest.py --raw-path ./support_tickets.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from rich.console import Console
from rich.table import Table

from src.config import settings
from src.data.pipeline import run_pipeline, load_splits
from src.data.features import FeatureStore
from src.data.quality import check_splits
from src.rag.vector_store import index_tickets
from src.rag.graph import KnowledgeGraph

console = Console()


def main(raw_path: Path | None = None) -> None:
    settings.ensure_dirs()

    # ── 1. ETL Pipeline ───────────────────────────────────────────────────────
    console.rule("[bold blue]Step 1: Data Pipeline")
    train, val, test = run_pipeline(raw_path)

    # ── 2. Quality Checks ─────────────────────────────────────────────────────
    console.rule("[bold blue]Step 2: Quality Checks")
    reports = check_splits(train, val, test)
    table = Table(title="Quality Report")
    table.add_column("Split")
    table.add_column("Rows")
    table.add_column("Imbalance Ratio")
    table.add_column("Issues")
    for name, report in zip(["train", "val", "test"], reports):
        table.add_row(
            name,
            f"{report.total_rows:,}",
            f"{report.imbalance_ratio:.1f}x",
            str(report.issues or "none"),
        )
    console.print(table)

    # ── 3. Feature Store ──────────────────────────────────────────────────────
    console.rule("[bold blue]Step 3: Feature Engineering")
    fs = FeatureStore()
    fs.fit(train)
    fs.save(settings.features_dir)
    logger.info("Feature store saved")

    # ── 4. ChromaDB Indexing ──────────────────────────────────────────────────
    console.rule("[bold blue]Step 4: Vector Store Indexing")
    # Only index resolved tickets (have a resolution)
    all_tickets = train.to_dicts() + val.to_dicts()
    resolved = [t for t in all_tickets if t.get("resolution")]
    logger.info(f"Indexing {len(resolved):,} resolved tickets …")
    index_tickets(resolved)

    # ── 5. Knowledge Graph ────────────────────────────────────────────────────
    console.rule("[bold blue]Step 5: Knowledge Graph")
    kg = KnowledgeGraph()
    kg.build(all_tickets)
    kg.save()

    # ── 6. Anomaly Detector Baseline ──────────────────────────────────────────
    console.rule("[bold blue]Step 6: Anomaly Detector Baseline")
    import pickle
    from src.anomaly.detector import AnomalyDetector
    detector = AnomalyDetector()
    detector.fit_baseline(train.to_dicts())
    baseline_path = settings.models_dir / "anomaly_detector.pkl"
    with open(baseline_path, "wb") as f:
        pickle.dump(detector, f)
    logger.info(f"Anomaly detector baseline saved to {baseline_path}")

    console.rule("[bold green]Ingestion Complete")
    console.print(f"  Train: {len(train):,} | Val: {len(val):,} | Test: {len(test):,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest and index support tickets")
    parser.add_argument("--raw-path", type=Path, default=None)
    args = parser.parse_args()
    main(args.raw_path)
