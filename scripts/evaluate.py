"""
Step 3: Evaluate trained models, produce classification reports,
        feature importance, and comparison summary.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --output-dir ./reports
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from loguru import logger
from rich.console import Console
from rich.table import Table
from sklearn.metrics import classification_report, confusion_matrix

from src.config import settings
from src.data.features import FeatureStore
from src.data.pipeline import load_splits

console = Console()


def evaluate_model(model, features: dict, label_names: list[str], split_name: str = "test") -> dict:
    X, y = features["X"], features["y_category"]
    preds = model.predict(X)
    report = classification_report(y, preds, target_names=label_names, output_dict=True, zero_division=0)
    logger.info(f"\n{classification_report(y, preds, target_names=label_names, zero_division=0)}")
    return report


def main(output_dir: Path = Path("./reports")) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    settings.ensure_dirs()

    train, val, test = load_splits()
    fs = FeatureStore.load(settings.features_dir)
    test_f = fs.transform(test)
    label_names = list(fs.label_enc_cat.classes_)

    reports = {}

    # XGBoost
    xgb_path = settings.models_dir / "xgboost"
    if xgb_path.exists():
        console.rule("[bold blue]XGBoost Evaluation")
        from src.models.classical import XGBoostModel
        xgb = XGBoostModel.load(xgb_path)
        reports["xgboost"] = evaluate_model(xgb, test_f, label_names)

        # Feature importance (top 20)
        importances = xgb.model.feature_importances_
        top_idx = np.argsort(importances)[::-1][:20]
        feature_names = (
            fs.tfidf.get_feature_names_out().tolist()
            + [f"num_{i}" for i in range(len(importances) - len(fs.tfidf.vocabulary_))]
        )
        table = Table(title="XGBoost Top 20 Feature Importances")
        table.add_column("Feature")
        table.add_column("Importance")
        for idx in top_idx:
            name = feature_names[idx] if idx < len(feature_names) else f"feat_{idx}"
            table.add_row(name, f"{importances[idx]:.4f}")
        console.print(table)

    # CatBoost
    cat_path = settings.models_dir / "catboost"
    if cat_path.exists():
        console.rule("[bold blue]CatBoost Evaluation")
        from src.models.classical import CatBoostModel
        cat = CatBoostModel.load(cat_path)
        reports["catboost"] = evaluate_model(cat, test_f, label_names)

    # Deep Learning
    dl_path = settings.models_dir / "deep_learning"
    if dl_path.exists():
        console.rule("[bold blue]Deep Learning Evaluation")
        from src.models.deep_learning import DeepLearningClassifier
        dl = DeepLearningClassifier.load(dl_path)
        texts = test_f["texts"]
        y = test_f["y_category"]
        preds = dl.predict(texts)
        from sklearn.metrics import f1_score
        dl_f1 = f1_score(y, preds, average="weighted", zero_division=0)
        reports["deep_learning"] = {"weighted avg": {"f1-score": dl_f1}}
        logger.info(f"Deep Learning test F1: {dl_f1:.4f}")

    # Summary comparison
    console.rule("[bold green]Model Comparison")
    table = Table(title="Test Set Weighted F1 Scores")
    table.add_column("Model")
    table.add_column("Weighted F1")
    table.add_column("Accuracy")
    for name, r in reports.items():
        f1 = r.get("weighted avg", {}).get("f1-score", 0)
        acc = r.get("accuracy", 0)
        table.add_row(name, f"{f1:.4f}", f"{acc:.4f}" if acc else "N/A")
    console.print(table)

    # Save reports
    out_path = output_dir / "evaluation_report.json"
    with open(out_path, "w") as f:
        json.dump(reports, f, indent=2)
    logger.info(f"Evaluation report saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("./reports"))
    args = parser.parse_args()
    main(args.output_dir)
