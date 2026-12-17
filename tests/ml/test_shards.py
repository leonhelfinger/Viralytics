"""Unit tests for feature shard operations and quarterly cohort assignment."""

import pandas as pd

from src.ml.models.trainer import _build_cohort_id


def test_quarterly_cohort_builder():
    df = pd.DataFrame(
        {
            "platform": ["IG", "FB", "TT", "YT", "ig"],
            "year": [2024, 2024, 2025, 2023, 2024],
            "published_at": [
                "2024-02-15T12:00:00Z",  # Q1
                "2024-05-10T12:00:00Z",  # Q2
                "2025-08-20T12:00:00Z",  # Q3
                "2023-11-01T12:00:00Z",  # Q4
                "2024-01-01T00:00:00Z",  # Q1
            ],
        }
    )

    cohorts = _build_cohort_id(df, granularity="quarter")
    assert cohorts.tolist() == [
        "IG_2024_Q1",
        "FB_2024_Q2",
        "TT_2025_Q3",
        "YT_2023_Q4",
        "IG_2024_Q1",
    ]


def test_monthly_cohort_builder():
    df = pd.DataFrame(
        {
            "platform": ["IG", "FB"],
            "year": [2024, 2024],
            "published_at": ["2024-03-15T12:00:00Z", "2024-11-10T12:00:00Z"],
        }
    )
    cohorts = _build_cohort_id(df, granularity="month")
    assert cohorts.tolist() == ["IG_2024_03", "FB_2024_11"]
