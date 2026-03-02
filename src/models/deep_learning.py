"""
Deep learning text classifier — PyTorch BiLSTM (runs on CUDA).

Architecture:
  Tokenizer → Embedding → Bidirectional LSTM → Dropout → Dense → Softmax

Uses pure PyTorch so CUDA works out of the box (no TF/cuDNN hassle).
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from sklearn.metrics import classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset

from src.config import settings
from src.models.base import BaseClassifier

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"DeepLearning will use device: {DEVICE}")


class SimpleTokenizer:
    PAD, UNK = 0, 1

    def __init__(self, max_vocab: int = 30_000, max_len: int = 256):
        self.max_vocab = max_vocab
        self.max_len = max_len
        self.vocab: dict[str, int] = {}

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    def fit(self, texts: list[str]) -> "SimpleTokenizer":
        counter: Counter = Counter()
        for t in texts:
            counter.update(self._tokenize(t))
        # Reserve 0=PAD, 1=UNK
        self.vocab = {
            word: idx + 2
            for idx, (word, _) in enumerate(counter.most_common(self.max_vocab - 2))
        }
        logger.info(f"Tokenizer vocab size: {len(self.vocab) + 2}")
        return self

    def encode(self, text: str) -> list[int]:
        tokens = self._tokenize(text)[:self.max_len]
        ids = [self.vocab.get(t, self.UNK) for t in tokens]
        # Pad
        ids += [self.PAD] * (self.max_len - len(ids))
        return ids

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        return np.array([self.encode(t) for t in texts], dtype=np.int64)

    def save(self, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"max_vocab": self.max_vocab, "max_len": self.max_len, "vocab": self.vocab}, f)

    @classmethod
    def load(cls, path: Path) -> "SimpleTokenizer":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        obj = cls(max_vocab=data["max_vocab"], max_len=data["max_len"])
        obj.vocab = data["vocab"]
        return obj


class TextDataset(Dataset):
    def __init__(self, token_ids: np.ndarray, labels: np.ndarray):
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.token_ids[idx], self.labels[idx]


class BiLSTMNet(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, n_classes: int, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm1 = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.lstm2 = nn.LSTM(hidden_dim * 2, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, 256)
        self.fc2 = nn.Linear(256, n_classes)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)                        # (B, L, E)
        out, _ = self.lstm1(emb)                       # (B, L, 2H)
        out, _ = self.lstm2(out)                       # (B, L, 2H)
        # Use last non-padding hidden state (mean pooling)
        out = out.mean(dim=1)                          # (B, 2H)
        out = self.dropout(self.relu(self.fc1(out)))   # (B, 256)
        return self.fc2(out)                           # (B, C)


class DeepLearningClassifier(BaseClassifier):
    name = "deep_learning"

    def __init__(
        self,
        n_classes: int,
        max_vocab: int = 30_000,
        max_len: int = 256,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        epochs: int = 15,
        batch_size: int = 512,
        lr: float = 1e-3,
    ):
        self.n_classes = n_classes
        self.max_vocab = max_vocab
        self.max_len = max_len
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.tokenizer: SimpleTokenizer | None = None
        self.net: BiLSTMNet | None = None

    def fit(self, X, y: np.ndarray, X_val=None, y_val=None) -> "DeepLearningClassifier":
        texts = list(X)
        texts_val = list(X_val) if X_val is not None else None

        # Tokenize
        self.tokenizer = SimpleTokenizer(self.max_vocab, self.max_len).fit(texts)
        ids_train = self.tokenizer.encode_batch(texts)
        ids_val = self.tokenizer.encode_batch(texts_val) if texts_val else None

        # Class weights
        classes = np.unique(y)
        weights = compute_class_weight("balanced", classes=classes, y=y)
        weight_tensor = torch.tensor(weights, dtype=torch.float32).to(DEVICE)

        # Datasets & loaders
        train_ds = TextDataset(ids_train, y)
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True,
                                  num_workers=0, pin_memory=(DEVICE.type == "cuda"))

        val_loader = None
        if ids_val is not None and y_val is not None:
            val_ds = TextDataset(ids_val, y_val)
            val_loader = DataLoader(val_ds, batch_size=self.batch_size * 2, shuffle=False,
                                    num_workers=0, pin_memory=(DEVICE.type == "cuda"))

        # Model
        self.net = BiLSTMNet(
            vocab_size=self.max_vocab,
            embed_dim=self.embed_dim,
            hidden_dim=self.hidden_dim,
            n_classes=self.n_classes,
        ).to(DEVICE)

        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)

        best_val_loss = float("inf")
        patience_counter = 0
        patience = 3

        logger.info(f"Training BiLSTM on {DEVICE} for up to {self.epochs} epochs …")

        for epoch in range(1, self.epochs + 1):
            # Train
            self.net.train()
            train_loss = 0.0
            for batch_ids, batch_labels in train_loader:
                batch_ids = batch_ids.to(DEVICE, non_blocking=True)
                batch_labels = batch_labels.to(DEVICE, non_blocking=True)
                optimizer.zero_grad()
                logits = self.net(batch_ids)
                loss = criterion(logits, batch_labels)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item()

            train_loss /= len(train_loader)

            # Validate
            if val_loader:
                val_loss, val_acc = self._eval(val_loader, criterion)
                scheduler.step(val_loss)
                logger.info(
                    f"Epoch {epoch}/{self.epochs} | train_loss={train_loss:.4f} | "
                    f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
                )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    self._best_state = {k: v.cpu().clone() for k, v in self.net.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        logger.info(f"Early stopping at epoch {epoch}")
                        break
            else:
                logger.info(f"Epoch {epoch}/{self.epochs} | train_loss={train_loss:.4f}")

        # Restore best weights
        if hasattr(self, "_best_state"):
            self.net.load_state_dict({k: v.to(DEVICE) for k, v in self._best_state.items()})

        return self

    @torch.no_grad()
    def _eval(self, loader: DataLoader, criterion: nn.Module) -> tuple[float, float]:
        self.net.eval()
        total_loss, correct, total = 0.0, 0, 0
        for batch_ids, batch_labels in loader:
            batch_ids = batch_ids.to(DEVICE, non_blocking=True)
            batch_labels = batch_labels.to(DEVICE, non_blocking=True)
            logits = self.net(batch_ids)
            total_loss += criterion(logits, batch_labels).item()
            preds = logits.argmax(dim=1)
            correct += (preds == batch_labels).sum().item()
            total += len(batch_labels)
        return total_loss / len(loader), correct / total

    @torch.no_grad()
    def predict_proba(self, X) -> np.ndarray:
        texts = list(X)
        ids = self.tokenizer.encode_batch(texts)
        self.net.eval()
        all_probs = []
        for i in range(0, len(ids), self.batch_size * 2):
            batch = torch.tensor(ids[i: i + self.batch_size * 2], dtype=torch.long).to(DEVICE)
            logits = self.net(batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
        return np.vstack(all_probs)

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), path / "bilstm.pt")
        self.tokenizer.save(path / "tokenizer.json")
        with open(path / "config.json", "w") as f:
            json.dump({
                "n_classes": self.n_classes,
                "max_vocab": self.max_vocab,
                "max_len": self.max_len,
                "embed_dim": self.embed_dim,
                "hidden_dim": self.hidden_dim,
            }, f)
        logger.info(f"DeepLearning model saved to {path}")

    @classmethod
    def load(cls, path: Path) -> "DeepLearningClassifier":
        path = Path(path)
        with open(path / "config.json") as f:
            cfg = json.load(f)
        obj = cls(**cfg)
        obj.tokenizer = SimpleTokenizer.load(path / "tokenizer.json")
        obj.net = BiLSTMNet(
            vocab_size=cfg["max_vocab"],
            embed_dim=cfg["embed_dim"],
            hidden_dim=cfg["hidden_dim"],
            n_classes=cfg["n_classes"],
        ).to(DEVICE)
        obj.net.load_state_dict(torch.load(path / "bilstm.pt", map_location=DEVICE, weights_only=True))
        obj.net.eval()
        return obj


def train_and_evaluate_dl(
    clf: DeepLearningClassifier,
    features: dict,
    val_features: dict,
    test_features: dict,
    label_names: list[str],
    target: str = "category",
) -> dict:
    y_key = f"y_{target}"
    texts_train = features["texts"]
    texts_val = val_features["texts"]
    texts_test = test_features["texts"]
    y_train, y_val, y_test = features[y_key], val_features[y_key], test_features[y_key]

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    with mlflow.start_run(run_name=f"deep_learning_{target}"):
        mlflow.log_params({
            "model": "deep_learning_pytorch",
            "target": target,
            "n_train": len(y_train),
            "n_classes": len(label_names),
            "max_vocab": clf.max_vocab,
            "max_len": clf.max_len,
            "embed_dim": clf.embed_dim,
            "hidden_dim": clf.hidden_dim,
            "epochs": clf.epochs,
            "batch_size": clf.batch_size,
            "device": str(DEVICE),
        })

        t0 = time.perf_counter()
        clf.fit(texts_train, y_train, X_val=texts_val, y_val=y_val)
        train_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        val_preds = clf.predict(texts_val)
        infer_time_ms = (time.perf_counter() - t0) / len(y_val) * 1000
        val_f1 = f1_score(y_val, val_preds, average="weighted", zero_division=0)

        test_preds = clf.predict(texts_test)
        test_f1 = f1_score(y_test, test_preds, average="weighted", zero_division=0)
        report = classification_report(y_test, test_preds, target_names=label_names,
                                       output_dict=True, zero_division=0)

        mlflow.log_metrics({
            "val_f1_weighted": round(val_f1, 4),
            "test_f1_weighted": round(test_f1, 4),
            "train_time_s": round(train_time, 2),
            "infer_time_ms_per_sample": round(infer_time_ms, 4),
        })

        logger.info(
            f"DeepLearning (PyTorch) | val_f1={val_f1:.4f} | test_f1={test_f1:.4f} | "
            f"train_time={train_time:.1f}s | infer={infer_time_ms:.3f}ms/sample"
        )

        save_path = settings.models_dir / "deep_learning"
        clf.save(save_path)
        mlflow.log_artifact(str(save_path))

    return {
        "model": "deep_learning",
        "target": target,
        "val_f1": val_f1,
        "test_f1": test_f1,
        "train_time_s": train_time,
        "infer_time_ms": infer_time_ms,
        "classification_report": report,
    }
