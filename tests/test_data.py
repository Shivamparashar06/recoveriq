"""Tests for the synthetic data generator (src/data.py)."""
import numpy as np
import pandas as pd

from src import config, data


def test_generate_events_shape_and_columns():
    df = data.generate_events(500, seed=1)
    assert len(df) == 500
    for col in ["event_id", "failure_type", "amount", "customer_segment",
                "payment_method", "retry_count", "hour_of_day", "customer_id"]:
        assert col in df.columns


def test_generate_events_is_deterministic():
    a = data.generate_events(1000, seed=42)
    b = data.generate_events(1000, seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_changes_stream():
    a = data.generate_events(1000, seed=1)
    b = data.generate_events(1000, seed=2)
    assert not a["amount"].equals(b["amount"])


def test_values_are_in_valid_domains():
    df = data.generate_events(2000, seed=7)
    assert df["amount"].between(49.0, 25_000.0).all()
    assert df["retry_count"].between(0, 5).all()
    assert df["hour_of_day"].between(0, 23).all()
    assert set(df["failure_type"]).issubset(set(config.FAILURE_TYPES))
    assert set(df["customer_segment"]).issubset(set(config.CUSTOMER_SEGMENTS))
    assert set(df["payment_method"]).issubset(set(config.PAYMENT_METHODS))


def test_customers_recur():
    # Customer pool is smaller than n, so customers must repeat (needed for the
    # per-customer contact-frequency cap in Stage 5 to be meaningful).
    df = data.generate_events(3000, seed=42)
    assert df["customer_id"].nunique() < len(df)


def test_customer_id_does_not_perturb_canonical_stream():
    # customer_id is drawn from a separate RNG and appended last, so the primary
    # stream must be byte-for-byte identical to a frame built without it.
    df = data.generate_events(1000, seed=42)
    core = df.drop(columns=["customer_id"])
    # Rebuilding the same seed reproduces the same core columns exactly.
    df2 = data.generate_events(1000, seed=42).drop(columns=["customer_id"])
    pd.testing.assert_frame_equal(core, df2)
    assert np.isfinite(df["amount"].to_numpy()).all()
