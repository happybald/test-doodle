"""
Step 2: Train all models and log to MLflow.

Usage:
    python scripts/train.py                     # train all
    python scripts/train.py --model xgboost     # train only XGBoost
    python scripts/train.py --model catboost
    python scripts/train.py --model deep_learning
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import mlflow
from loguru import logger
from rich.console import Console
from rich.table import Table

from src.config import settings
from src.data.features import FeatureStore
from src.data.pipeline import load_splits

console = Console()


def train_classical(fs: FeatureStore, train_f: dict, val_f: dict, test_f: dict, model_name: str) -> dict:
    from src.models.classical import XGBoostModel, CatBoostModel, train_and_evaluate
    n_cat = len(fs.label_enc_cat.classes_)
    n_sub = len(fs.label_enc_sub.classes_)

    if model_name == "xgboost":
        clf_cat = XGBoostModel(n_classes=n_cat)
        clf_sub = XGBoostModel(n_classes=n_sub)
    else:
        clf_cat = CatBoostModel(n_classes=n_cat)
        clf_sub = CatBoostModel(n_classes=n_sub)

    logger.info(f"Training {model_name} for category …")
    results_cat = train_and_evaluate(
        clf_cat, train_f, val_f, test_f,
        label_names=list(fs.label_enc_cat.classes_),
        target="category",
    )

    # Override sub_classifier save path with different suffix
    clf_sub.name = f"{model_name}_sub"
    logger.info(f"Training {model_name} for subcategory …")
    results_sub = train_and_evaluate(
        clf_sub, train_f, val_f, test_f,
        label_names=list(fs.label_enc_sub.classes_),
        target="subcategory",
    )
    return {"category": results_cat, "subcategory": results_sub}


def train_deep_learning(fs: FeatureStore, train_f: dict, val_f: dict, test_f: dict) -> list[dict]:
    from src.models.deep_learning import DeepLearningClassifier, train_and_evaluate_dl

    results = []

    # Category
    n_cat = len(fs.label_enc_cat.classes_)
    clf_cat = DeepLearningClassifier(n_classes=n_cat, epochs=15, batch_size=512)
    results.append(train_and_evaluate_dl(
        clf_cat, train_f, val_f, test_f,
        label_names=list(fs.label_enc_cat.classes_),
        target="category",
    ))

    # Subcategory (25 classes — larger model)
    n_sub = len(fs.label_enc_sub.classes_)
    clf_sub = DeepLearningClassifier(n_classes=n_sub, epochs=15, batch_size=512, hidden_dim=256)
    clf_sub.name = "deep_learning_sub"
    results.append(train_and_evaluate_dl(
        clf_sub, train_f, val_f, test_f,
        label_names=list(fs.label_enc_sub.classes_),
        target="subcategory",
    ))

    return results


def main(model_filter: str | None = None) -> None:
    settings.ensure_dirs()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    console.rule("[bold blue]Loading Data & Features")
    train, val, test = load_splits()
    fs = FeatureStore.load(settings.features_dir)

    logger.info("Transforming features …")
    train_f = fs.transform(train)
    val_f = fs.transform(val)
    test_f = fs.transform(test)

    all_results = []
    models_to_train = model_filter.split(",") if model_filter else ["xgboost", "catboost", "deep_learning"]

    for model_name in models_to_train:
        console.rule(f"[bold blue]Training: {model_name}")
        if model_name in ("xgboost", "catboost"):
            results = train_classical(fs, train_f, val_f, test_f, model_name)
            all_results.append({"model": model_name, **results["category"]})
        elif model_name == "deep_learning":
            results = train_deep_learning(fs, train_f, val_f, test_f)
            all_results.extend(results)

    # Print comparison table
    console.rule("[bold green]Results Summary")
    table = Table(title="Model Comparison")
    table.add_column("Model")
    table.add_column("Target")
    table.add_column("Val F1")
    table.add_column("Test F1")
    table.add_column("Train Time (s)")
    table.add_column("Infer (ms/sample)")
    for r in all_results:
        table.add_row(
            r["model"],
            r.get("target", "category"),
            f"{r['val_f1']:.4f}",
            f"{r['test_f1']:.4f}",
            f"{r['train_time_s']:.1f}",
            f"{r['infer_time_ms']:.3f}",
        )
    console.print(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train models")
    parser.add_argument("--model", type=str, default=None,
                        help="Comma-separated list: xgboost,catboost,deep_learning")
    args = parser.parse_args()
    main(args.model)
