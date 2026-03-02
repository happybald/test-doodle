"""Basic sanity tests for data pipeline and feature store."""
import pytest
import polars as pl
import numpy as np

from src.data.pipeline import clean, split, TEXT_COLS, TARGET_CATEGORY
from src.data.features import FeatureStore
from src.data.quality import check


SAMPLE_TICKETS = [
    {
        "ticket_id": f"TK-{i:05d}",
        "subject": f"Subject {i}",
        "description": f"Description {i}",
        "error_logs": "",
        "stack_trace": "",
        "category": "Technical Issue" if i % 2 == 0 else "Feature Request",
        "subcategory": "Configuration" if i % 3 == 0 else "Documentation",
        "priority": "high",
        "severity": "P2",
        "customer_tier": "enterprise",
        "product": "TestProd",
        "product_module": "core",
        "channel": "email",
        "customer_sentiment": "neutral",
        "previous_tickets": i % 5,
        "resolution": f"Fixed by doing X {i}",
        "resolution_code": "CONFIG_CHANGE",
        "resolution_time_hours": float(i % 10 + 1),
        "resolution_attempts": 1,
        "agent_experience_months": 12,
        "agent_specialization": "general",
        "transferred_count": 0,
        "satisfaction_score": 4,
        "resolution_helpful": True,
        "escalated": False,
        "account_age_days": 100,
        "account_monthly_value": 500.0,
        "similar_issues_last_30_days": 5,
        "product_version_age_days": 10,
        "ticket_text_length": 100,
        "response_count": 2,
        "attachments_count": 0,
        "affected_users": 1,
        "known_issue": False,
        "bug_report_filed": False,
        "auto_suggestion_accepted": False,
        "contains_error_code": False,
        "contains_stack_trace": False,
        "weekend_ticket": False,
        "after_hours": False,
        "business_impact": "medium",
        "environment": "production",
        "region": "NA",
        "language": "en",
        "resolution_code": "FIX",
    }
    for i in range(100)
]


def test_clean():
    df = pl.DataFrame(SAMPLE_TICKETS)
    cleaned = clean(df)
    assert "combined_text" in cleaned.columns
    assert cleaned["combined_text"].null_count() == 0


def test_split_ratios():
    df = pl.DataFrame(SAMPLE_TICKETS)
    df = clean(df)
    train, val, test = split(df, train_ratio=0.7, val_ratio=0.15, seed=42)
    total = len(train) + len(val) + len(test)
    assert total == len(df)
    assert 65 <= len(train) <= 75


def test_quality_check():
    df = pl.DataFrame(SAMPLE_TICKETS)
    df = clean(df)
    report = check(df)
    assert report.total_rows == 100


def test_feature_store():
    df = pl.DataFrame(SAMPLE_TICKETS)
    df = clean(df)
    train, val, test = split(df, train_ratio=0.7, val_ratio=0.15, seed=42)
    fs = FeatureStore(max_tfidf_features=100)
    train_f, val_f, test_f = fs.fit_transform_all(train, val, test)
    assert "X" in train_f
    assert "y_category" in train_f
    assert train_f["X"].shape[0] == len(train)
    assert len(train_f["y_category"]) == len(train)
