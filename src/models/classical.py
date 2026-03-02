"""
Classical ML classifiers: XGBoost and CatBoost.

Both train on the combined sparse feature matrix (TF-IDF + numerical).
MLflow logs params, metrics, and model artifacts.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
from catboost import CatBoostClassifier
from loguru import logger
from scipy.sparse import issparse
from sklearn.metrics import classification_report, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.config import settings
from src.models.base import BaseClassifier

_CUDA_AVAILABLE = torch.cuda.is_available()


class XGBoostModel(BaseClassifier):
    name = "xgboost"

    def __init__(self, n_classes: int, **kwargs):
        self.n_classes = n_classes
        params = {
            "n_estimators": 500,
            "max_depth": 8,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "mlogloss",
            "objective": "multi:softprob",
            "num_class": n_classes,
            "device": "cuda" if _CUDA_AVAILABLE else "cpu",
            "tree_method": "hist",
            "random_state": settings.random_seed,
            "n_jobs": -1,
        }
        params.update(kwargs)
        self.model = XGBClassifier(**params)

    def fit(self, X, y: np.ndarray, X_val=None, y_val=None) -> "XGBoostModel":
        sample_weight = compute_sample_weight("balanced", y)
        eval_set = [(X_val, y_val)] if X_val is not None else None
        self.model.fit(
            X, y,
            sample_weight=sample_weight,
            eval_set=eval_set,
            verbose=100,
        )
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path / "xgboost.json"))
        logger.info(f"XGBoost saved to {path}")

    @classmethod
    def load(cls, path: Path) -> "XGBoostModel":
        path = Path(path)
        obj = cls.__new__(cls)
        obj.model = XGBClassifier()
        obj.model.load_model(str(path / "xgboost.json"))
        return obj


class CatBoostModel(BaseClassifier):
    name = "catboost"

    def __init__(self, n_classes: int, **kwargs):
        self.n_classes = n_classes
        params = {
            "iterations": 500,
            "depth": 8,
            "learning_rate": 0.1,
            "loss_function": "MultiClass",
            "eval_metric": "TotalF1",
            "task_type": "GPU" if _CUDA_AVAILABLE else "CPU",
            "random_seed": settings.random_seed,
            "verbose": 100,
        }
        params.update(kwargs)
        self.model = CatBoostClassifier(**params)

    def fit(self, X, y: np.ndarray, X_val=None, y_val=None) -> "CatBoostModel":
        # CatBoost needs dense arrays
        X_dense = X.toarray() if issparse(X) else X
        X_val_dense = X_val.toarray() if (issparse(X_val) if X_val is not None else False) else X_val

        eval_set = (X_val_dense, y_val) if X_val is not None else None
        self.model.fit(X_dense, y, eval_set=eval_set, use_best_model=eval_set is not None)
        return self

    def predict(self, X) -> np.ndarray:
        X = X.toarray() if issparse(X) else X
        return self.model.predict(X).flatten()

    def predict_proba(self, X) -> np.ndarray:
        X = X.toarray() if issparse(X) else X
        return self.model.predict_proba(X)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path / "catboost.cbm"))
        logger.info(f"CatBoost saved to {path}")

    @classmethod
    def load(cls, path: Path) -> "CatBoostModel":
        path = Path(path)
        obj = cls.__new__(cls)
        obj.model = CatBoostClassifier()
        obj.model.load_model(str(path / "catboost.cbm"))
        return obj


def train_and_evaluate(
    model: BaseClassifier,
    features: dict,
    val_features: dict,
    test_features: dict,
    label_names: list[str],
    target: str = "category",
) -> dict:
    """
    Train a model, evaluate on val+test, log everything to MLflow.
    Returns a dict of metrics.
    """
    y_key = f"y_{target}"
    X_train, y_train = features["X"], features[y_key]
    X_val, y_val = val_features["X"], val_features[y_key]
    X_test, y_test = test_features["X"], test_features[y_key]

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    with mlflow.start_run(run_name=f"{model.name}_{target}"):
        mlflow.log_param("model", model.name)
        mlflow.log_param("target", target)
        mlflow.log_param("n_train", len(y_train))
        mlflow.log_param("n_classes", len(label_names))

        logger.info(f"Training {model.name} on {target} ({len(y_train):,} samples) …")
        t0 = time.perf_counter()

        if hasattr(model, 'fit') and 'X_val' in model.fit.__code__.co_varnames:
            model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        else:
            model.fit(X_train, y_train)

        train_time = time.perf_counter() - t0
        mlflow.log_metric("train_time_s", round(train_time, 2))

        # Validation
        t0 = time.perf_counter()
        val_preds = model.predict(X_val)
        infer_time_ms = (time.perf_counter() - t0) / len(y_val) * 1000
        val_f1 = f1_score(y_val, val_preds, average="weighted")
        mlflow.log_metric("val_f1_weighted", round(val_f1, 4))
        mlflow.log_metric("infer_time_ms_per_sample", round(infer_time_ms, 4))

        # Test
        test_preds = model.predict(X_test)
        test_f1 = f1_score(y_test, test_preds, average="weighted")
        mlflow.log_metric("test_f1_weighted", round(test_f1, 4))

        report = classification_report(y_test, test_preds, target_names=label_names, output_dict=True)
        logger.info(
            f"{model.name} | val_f1={val_f1:.4f} | test_f1={test_f1:.4f} | "
            f"train_time={train_time:.1f}s | infer={infer_time_ms:.3f}ms/sample"
        )

        # Save model artifact
        save_path = settings.models_dir / model.name
        model.save(save_path)
        mlflow.log_artifact(str(save_path))

        return {
            "model": model.name,
            "target": target,
            "val_f1": val_f1,
            "test_f1": test_f1,
            "train_time_s": train_time,
            "infer_time_ms": infer_time_ms,
            "classification_report": report,
        }
