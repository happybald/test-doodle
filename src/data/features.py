from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger
from scipy.sparse import hstack
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

from src.config import settings
from src.data.pipeline import NUM_COLS, BOOL_COLS, CAT_COLS, TARGET_CATEGORY, TARGET_SUBCATEGORY

FEATURES_DIR = settings.features_dir


class FeatureStore:
    def __init__(self, max_tfidf_features: int = 20_000):
        self.max_tfidf_features = max_tfidf_features
        self.tfidf: TfidfVectorizer | None = None
        self.cat_encoder: OrdinalEncoder | None = None
        self.label_enc_cat: LabelEncoder | None = None
        self.label_enc_sub: LabelEncoder | None = None
        self._fitted = False

    def fit(self, train: pl.DataFrame) -> "FeatureStore":
        logger.info("Fitting feature store on training data …")

        texts = train["combined_text"].to_list()
        self.tfidf = TfidfVectorizer(
            max_features=self.max_tfidf_features,
            sublinear_tf=True,
            ngram_range=(1, 2),
            min_df=2,
        )
        self.tfidf.fit(texts)

        self.cat_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self.cat_encoder.fit(self._get_cat_array(train))

        self.label_enc_cat = LabelEncoder()
        self.label_enc_cat.fit(train[TARGET_CATEGORY].to_list())

        self.label_enc_sub = LabelEncoder()
        self.label_enc_sub.fit(train[TARGET_SUBCATEGORY].to_list())

        self._fitted = True
        logger.info(
            f"TF-IDF vocab: {len(self.tfidf.vocabulary_):,} | "
            f"categories: {len(self.label_enc_cat.classes_)} | "
            f"subcategories: {len(self.label_enc_sub.classes_)}"
        )
        return self

    def transform(self, df: pl.DataFrame) -> dict:
        assert self._fitted, "Call fit() first"

        texts = df["combined_text"].to_list()
        tfidf_mat = self.tfidf.transform(texts)

        dense = np.hstack([
            self._get_num_array(df),
            self._get_bool_array(df),
            self.cat_encoder.transform(self._get_cat_array(df)),
        ])
        X = hstack([tfidf_mat, csr_matrix(dense)])

        return {
            "X": X,
            "X_dense": dense,
            "X_tfidf": tfidf_mat,
            "texts": texts,
            "y_category": self.label_enc_cat.transform(df[TARGET_CATEGORY].to_list()),
            "y_subcategory": self.label_enc_sub.transform(df[TARGET_SUBCATEGORY].to_list()),
        }

    def transform_single(self, ticket: dict) -> dict:
        """Transform a single ticket dict for inference. Pads missing columns with defaults."""
        assert self._fitted, "Call fit() first"
        from src.data.pipeline import TEXT_COLS

        # Encoders expect the same columns as training — fill anything missing
        defaults = (
            {col: "unknown" for col in CAT_COLS if col not in ticket}
            | {col: 0.0 for col in NUM_COLS if col not in ticket}
            | {col: False for col in BOOL_COLS if col not in ticket}
        )
        if defaults:
            ticket = {**ticket, **defaults}

        df = pl.DataFrame([ticket])
        if "combined_text" not in df.columns:
            df = df.with_columns(
                pl.concat_str(
                    [pl.col(c).fill_null("") for c in TEXT_COLS if c in df.columns],
                    separator=" ",
                ).alias("combined_text")
            )

        texts = df["combined_text"].to_list()
        tfidf_mat = self.tfidf.transform(texts)
        dense = np.hstack([
            self._get_num_array(df),
            self._get_bool_array(df),
            self.cat_encoder.transform(self._get_cat_array(df)),
        ])
        return {"X": hstack([tfidf_mat, csr_matrix(dense)]), "texts": texts}

    def fit_transform_all(
        self, train: pl.DataFrame, val: pl.DataFrame, test: pl.DataFrame,
    ) -> tuple[dict, dict, dict]:
        self.fit(train)
        return self.transform(train), self.transform(val), self.transform(test)

    def _get_num_array(self, df: pl.DataFrame) -> np.ndarray:
        cols = [c for c in NUM_COLS if c in df.columns]
        return df.select(cols).fill_null(0).to_numpy().astype(np.float32)

    def _get_bool_array(self, df: pl.DataFrame) -> np.ndarray:
        cols = [c for c in BOOL_COLS if c in df.columns]
        return df.select(cols).fill_null(False).to_numpy().astype(np.float32)

    def _get_cat_array(self, df: pl.DataFrame) -> np.ndarray:
        cols = [c for c in CAT_COLS if c in df.columns]
        return df.select(cols).fill_null("unknown").to_numpy().astype(str)

    def save(self, path: Path | None = None) -> None:
        path = Path(path or FEATURES_DIR)
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "feature_store.pkl", "wb") as f:
            pickle.dump(self, f)
        logger.info(f"Feature store saved to {path}")

    @classmethod
    def load(cls, path: Path | None = None) -> "FeatureStore":
        fpath = Path(path or FEATURES_DIR) / "feature_store.pkl"
        with open(fpath, "rb") as f:
            obj = pickle.load(f)
        logger.info(f"Feature store loaded from {fpath}")
        return obj
