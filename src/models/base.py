"""
Base classifier interface — all models implement this.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class BaseClassifier(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, X, y: np.ndarray) -> "BaseClassifier": ...

    @abstractmethod
    def predict(self, X) -> np.ndarray: ...

    @abstractmethod
    def predict_proba(self, X) -> np.ndarray: ...

    @abstractmethod
    def save(self, path: Path) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> "BaseClassifier": ...
