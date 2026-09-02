"""Tests for feature engineering (src/features.py)."""
import numpy as np

from src import config, data, features


def test_feature_vector_dimension():
    x = features.to_features("network_error", 500.0, 1, 12, "new", "card")
    assert x.shape == (config.FEATURE_DIM,)


def test_bias_term_is_one():
    x = features.to_features("risk_block", 9000.0, 0, 3, "vip", "upi")
    assert x[0] == 1.0


def test_one_hot_blocks_sum_to_one():
    x = features.to_features("expired_card", 1200.0, 2, 18, "returning", "wallet")
    off_f = 5
    off_s = off_f + config.N_FAILURE_TYPES
    off_m = off_s + len(config.CUSTOMER_SEGMENTS)
    end = off_m + len(config.PAYMENT_METHODS)
    assert x[off_f:off_s].sum() == 1.0
    assert x[off_s:off_m].sum() == 1.0
    assert x[off_m:end].sum() == 1.0


def test_hour_is_cyclically_encoded():
    x0 = features.to_features("network_error", 500.0, 0, 0, "new", "card")
    x24 = features.to_features("network_error", 500.0, 0, 0, "new", "card")
    # sin(0)=0, cos(0)=1
    assert np.isclose(x0[3], 0.0)
    assert np.isclose(x0[4], 1.0)
    np.testing.assert_allclose(x0, x24)


def test_build_matrix_matches_row_encoder():
    df = data.generate_events(200, seed=3)
    X = features.build_feature_matrix(df)
    assert X.shape == (200, config.FEATURE_DIM)
    # Row-wise encoder must agree with the vectorized matrix builder.
    for i in range(0, 200, 37):
        r = df.iloc[i]
        x = features.to_features(r["failure_type"], float(r["amount"]),
                                 int(r["retry_count"]), int(r["hour_of_day"]),
                                 r["customer_segment"], r["payment_method"])
        np.testing.assert_allclose(X[i], x)
