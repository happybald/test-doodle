"""
Application state — holds loaded models, retriever, graph, detector.
Loaded once at startup and shared across requests.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from src.anomaly.detector import AnomalyDetector
from src.config import settings
from src.data.features import FeatureStore
from src.models.base import BaseClassifier
from src.rag.graph import KnowledgeGraph
from src.rag.retriever import HybridRetriever


@dataclass
class AppState:
    feature_store: FeatureStore | None = None
    best_classifier: BaseClassifier | None = None   # XGBoost or CatBoost, whichever scored higher
    sub_classifier: BaseClassifier | None = None    # for subcategory
    dl_classifier: Any | None = None               # DeepLearningClassifier
    retriever: HybridRetriever | None = None
    graph: KnowledgeGraph | None = None
    anomaly_detector: AnomalyDetector = field(default_factory=AnomalyDetector)
    feedback_log: list[dict] = field(default_factory=list)
    ready: bool = False


_state: AppState | None = None


def app_state() -> AppState:
    global _state
    if _state is None or not _state.ready:
        raise RuntimeError("App state not initialised — run startup first")
    return _state


def load_state() -> AppState:
    global _state
    _state = AppState()

    # Feature store
    try:
        _state.feature_store = FeatureStore.load()
        logger.info("Feature store loaded")
    except Exception as e:
        logger.error(f"Could not load feature store: {e}")

    # Models
    try:
        from src.models.classical import XGBoostModel, CatBoostModel
        n_classes = len(_state.feature_store.label_enc_cat.classes_) if _state.feature_store else 5

        xgb_path = settings.models_dir / "xgboost"
        cat_path = settings.models_dir / "catboost"

        xgb = XGBoostModel.load(xgb_path) if xgb_path.exists() else None
        cat = CatBoostModel.load(cat_path) if cat_path.exists() else None

        # Pick best based on presence (in production would compare val_f1 from MLflow)
        _state.best_classifier = xgb or cat
        _state.sub_classifier = _state.best_classifier  # use same model type for subcategory
        logger.info(f"Classifier loaded: {_state.best_classifier.name if _state.best_classifier else 'none'}")
    except Exception as e:
        logger.warning(f"Could not load classical classifier: {e}")

    # DL model (optional)
    try:
        from src.models.deep_learning import DeepLearningClassifier
        dl_path = settings.models_dir / "deep_learning"
        if dl_path.exists():
            _state.dl_classifier = DeepLearningClassifier.load(dl_path)
            logger.info("DL classifier loaded")
    except Exception as e:
        logger.debug(f"DL classifier not loaded: {e}")

    # Knowledge graph
    try:
        _state.graph = KnowledgeGraph.load()
        logger.info("Knowledge graph loaded")
    except Exception as e:
        logger.warning(f"Could not load knowledge graph: {e}")
        _state.graph = KnowledgeGraph()

    # Retriever (BM25 corpus loaded from processed data)
    try:
        import polars as pl
        import json

        bm25_corpus = None
        processed = settings.processed_dir / "train.parquet"
        if processed.exists():
            df = pl.read_parquet(processed)
            bm25_corpus = df.select(
                ["ticket_id", "subject", "description", "resolution", "resolution_code"]
            ).fill_null("").to_dicts()

        _state.retriever = HybridRetriever(
            bm25_corpus=bm25_corpus,
            graph=_state.graph,
        )
        logger.info("Retriever initialised")
    except Exception as e:
        logger.warning(f"Retriever init failed: {e}")
        _state.retriever = HybridRetriever(graph=_state.graph)

    # Anomaly detector — load fitted baseline if available
    try:
        import pickle
        baseline_path = settings.models_dir / "anomaly_detector.pkl"
        if baseline_path.exists():
            with open(baseline_path, "rb") as f:
                _state.anomaly_detector = pickle.load(f)
            logger.info("Anomaly detector baseline loaded")
        else:
            logger.warning("No anomaly detector baseline found — running without baseline")
    except Exception as e:
        logger.warning(f"Could not load anomaly detector: {e}")

    _state.ready = True
    return _state
