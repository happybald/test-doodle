"""
Data quality checks and monitoring.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import polars as pl
from loguru import logger

from src.data.pipeline import NUM_COLS, CAT_COLS, TARGET_CATEGORY, TARGET_SUBCATEGORY


@dataclass
class QualityReport:
    total_rows: int = 0
    null_counts: dict[str, int] = field(default_factory=dict)
    duplicate_ids: int = 0
    class_distribution: dict[str, int] = field(default_factory=dict)
    imbalance_ratio: float = 0.0
    issues: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.issues) == 0


def check(df: pl.DataFrame, split_name: str = "dataset") -> QualityReport:
    report = QualityReport(total_rows=len(df))

    # Null checks
    for col in df.columns:
        n_null = df[col].null_count()
        if n_null > 0:
            report.null_counts[col] = n_null

    # Duplicate ticket IDs
    if "ticket_id" in df.columns:
        report.duplicate_ids = len(df) - df["ticket_id"].n_unique()
        if report.duplicate_ids > 0:
            report.issues.append(f"{report.duplicate_ids} duplicate ticket_ids")

    # Class distribution + imbalance
    if TARGET_CATEGORY in df.columns:
        dist = (
            df.group_by(TARGET_CATEGORY)
            .agg(pl.len().alias("n"))
            .sort("n", descending=True)
        )
        report.class_distribution = dict(
            zip(dist[TARGET_CATEGORY].to_list(), dist["n"].to_list())
        )
        counts = list(report.class_distribution.values())
        if counts:
            report.imbalance_ratio = max(counts) / min(counts)
            if report.imbalance_ratio > 10:
                report.issues.append(
                    f"High class imbalance ratio: {report.imbalance_ratio:.1f}x"
                )

    # Numeric range checks
    if "satisfaction_score" in df.columns:
        bad = df.filter(
            (pl.col("satisfaction_score") < 1) | (pl.col("satisfaction_score") > 5)
        )
        if len(bad) > 0:
            report.issues.append(f"{len(bad)} rows with satisfaction_score out of [1,5]")

    if "resolution_time_hours" in df.columns:
        neg = df.filter(pl.col("resolution_time_hours") < 0)
        if len(neg) > 0:
            report.issues.append(f"{len(neg)} rows with negative resolution_time_hours")

    # Log summary
    status = "PASSED" if report.passed else "FAILED"
    logger.info(
        f"[Quality {status}] {split_name}: {report.total_rows:,} rows | "
        f"nulls in {len(report.null_counts)} cols | "
        f"imbalance ratio: {report.imbalance_ratio:.1f}x | "
        f"issues: {report.issues or 'none'}"
    )
    return report


def check_splits(
    train: pl.DataFrame,
    val: pl.DataFrame,
    test: pl.DataFrame,
) -> list[QualityReport]:
    return [check(train, "train"), check(val, "val"), check(test, "test")]
