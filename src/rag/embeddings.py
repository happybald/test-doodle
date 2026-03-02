"""
Embedding engine using sentence-transformers 5.x (runs fully locally).
"""
from __future__ import annotations

import numpy as np
import torch
from loguru import logger
from sentence_transformers import SentenceTransformer

from src.config import settings

_model: SentenceTransformer | None = None

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {settings.embedding_model} (device={_DEVICE})")
        _model = SentenceTransformer(settings.embedding_model, device=_DEVICE)
        logger.info("Embedding model loaded")
    return _model


def embed(texts: list[str], batch_size: int = 256, show_progress: bool = False) -> np.ndarray:
    """Embed a list of texts. Returns float32 ndarray of shape (N, dim)."""
    model = get_model()
    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


def embed_one(text: str) -> np.ndarray:
    return embed([text])[0]
