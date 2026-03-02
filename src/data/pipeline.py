from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger
from sklearn.model_selection import train_test_split

from src.config import settings

TEXT_COLS = ["subject", "description", "error_logs", "stack_trace"]

NUM_COLS = [
    "previous_tickets",
    "resolution_time_hours",
    "resolution_attempts",
    "agent_experience_months",
    "transferred_count",
    "satisfaction_score",
    "account_age_days",
    "account_monthly_value",
    "similar_issues_last_30_days",
    "product_version_age_days",
    "ticket_text_length",
    "response_count",
    "attachments_count",
    "affected_users",
]

BOOL_COLS = [
    "escalated",
    "resolution_helpful",
    "known_issue",
    "bug_report_filed",
    "auto_suggestion_accepted",
    "contains_error_code",
    "contains_stack_trace",
    "weekend_ticket",
    "after_hours",
]

CAT_COLS = [
    "customer_tier",
    "product",
    "product_module",
    "priority",
    "severity",
    "channel",
    "customer_sentiment",
    "agent_specialization",
    "business_impact",
    "environment",
    "region",
    "language",
    "resolution_code",
]

TARGET_CATEGORY = "category"
TARGET_SUBCATEGORY = "subcategory"


def load_raw(path: Path | None = None) -> pl.DataFrame:
    path = path or settings.raw_tickets_path
    logger.info(f"Loading tickets from {path}")
    with open(path, encoding="utf-8") as f:
        records = json.load(f)
    df = pl.DataFrame(records)
    logger.info(f"Loaded {len(df):,} tickets with {df.width} columns")
    return df


def clean(df: pl.DataFrame) -> pl.DataFrame:
    for col in TEXT_COLS:
        if col in df.columns:
            df = df.with_columns(pl.col(col).fill_null("").cast(pl.String))

    for col in NUM_COLS:
        if col in df.columns:
            median_val = df[col].drop_nulls().median() or 0.0
            df = df.with_columns(pl.col(col).fill_null(median_val))

    for col in BOOL_COLS:
        if col in df.columns:
            df = df.with_columns(pl.col(col).fill_null(False))

    for col in CAT_COLS:
        if col in df.columns:
            df = df.with_columns(pl.col(col).fill_null("unknown").cast(pl.String))

    df = df.with_columns(
        pl.concat_str(
            [pl.col(c) for c in TEXT_COLS if c in df.columns],
            separator=" ",
        ).alias("combined_text")
    )

    # Polars 1.38 needs explicit format + Z→+00:00 for timezone-aware ISO timestamps
    for ts_col in ["created_at", "updated_at", "resolved_at"]:
        if ts_col in df.columns:
            df = df.with_columns(
                pl.col(ts_col)
                .str.replace(r"Z$", "+00:00")
                .str.to_datetime(format="%Y-%m-%dT%H:%M:%S%z", strict=False)
                .alias(ts_col)
            )

    logger.info("Cleaning complete")
    return df


def split(
    df: pl.DataFrame,
    train_ratio: float = settings.train_ratio,
    val_ratio: float = settings.val_ratio,
    seed: int = settings.random_seed,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Stratified 70/15/15 split on category."""
    logger.info(f"Splitting: train={train_ratio}, val={val_ratio}, test={1-train_ratio-val_ratio:.2f}")

    indices = np.arange(len(df))
    labels = df[TARGET_CATEGORY].to_numpy()
    test_ratio = 1.0 - train_ratio - val_ratio

    train_idx, temp_idx = train_test_split(
        indices, test_size=(val_ratio + test_ratio), stratify=labels, random_state=seed,
    )
    val_relative = val_ratio / (val_ratio + test_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=(1.0 - val_relative), stratify=labels[temp_idx], random_state=seed,
    )

    train_df = df[train_idx.tolist()]
    val_df = df[val_idx.tolist()]
    test_df = df[test_idx.tolist()]

    logger.info(f"Split sizes — train: {len(train_df):,}, val: {len(val_df):,}, test: {len(test_df):,}")
    _log_class_dist(train_df, "train")
    return train_df, val_df, test_df


def _log_class_dist(df: pl.DataFrame, split_name: str) -> None:
    dist = (
        df.group_by(TARGET_CATEGORY)
        .agg(pl.len().alias("count"))
        .sort("count", descending=True)
    )
    logger.info(f"[{split_name}] category distribution:\n{dist}")


def save_splits(train: pl.DataFrame, val: pl.DataFrame, test: pl.DataFrame) -> None:
    out = settings.processed_dir
    out.mkdir(parents=True, exist_ok=True)
    train.write_parquet(out / "train.parquet")
    val.write_parquet(out / "val.parquet")
    test.write_parquet(out / "test.parquet")
    logger.info(f"Splits saved to {out}")


def load_splits() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    out = settings.processed_dir
    return (
        pl.read_parquet(out / "train.parquet"),
        pl.read_parquet(out / "val.parquet"),
        pl.read_parquet(out / "test.parquet"),
    )


def run_pipeline(raw_path: Path | None = None) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    settings.ensure_dirs()
    df = load_raw(raw_path)
    df = clean(df)
    train, val, test = split(df)
    save_splits(train, val, test)
    return train, val, test
