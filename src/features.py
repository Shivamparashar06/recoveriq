"""
Feature engineering: turn a raw failed-payment event into the numeric context
vector the contextual bandit consumes.

Layout of the vector (length == config.FEATURE_DIM):
    [0]            bias term (always 1.0)
    [1]            log-amount, roughly standardized
    [2]            retry_count / 5
    [3]            hour-of-day sine    (cyclical encoding)
    [4]            hour-of-day cosine
    [5 : 5+F]      one-hot failure_type      (F = number of failure types)
    [.. : .. +S]   one-hot customer_segment  (S segments)
    [.. : .. +M]   one-hot payment_method    (M methods)

The one-hot failure_type block is what lets each arm's logistic model learn a
different recovery probability per failure reason — the crux of the whole idea.
"""
from __future__ import annotations

import numpy as np

from . import config

# Pre-compute index lookups so encoding is fast and consistent.
_FAILURE_IDX = {name: i for i, name in enumerate(config.FAILURE_TYPES)}
_SEGMENT_IDX = {name: i for i, name in enumerate(config.CUSTOMER_SEGMENTS)}
_METHOD_IDX = {name: i for i, name in enumerate(config.PAYMENT_METHODS)}

_OFF_FAILURE = 5
_OFF_SEGMENT = _OFF_FAILURE + config.N_FAILURE_TYPES
_OFF_METHOD = _OFF_SEGMENT + len(config.CUSTOMER_SEGMENTS)


def to_features(
    failure_type: str,
    amount: float,
    retry_count: int,
    hour_of_day: int,
    customer_segment: str,
    payment_method: str,
) -> np.ndarray:
    """Build a single context vector from raw event fields."""
    x = np.zeros(config.FEATURE_DIM, dtype=float)
    x[0] = 1.0  # bias
    x[1] = (np.log(amount) - 6.3) / 0.7  # standardized log amount
    x[2] = retry_count / 5.0
    x[3] = np.sin(2.0 * np.pi * hour_of_day / 24.0)
    x[4] = np.cos(2.0 * np.pi * hour_of_day / 24.0)
    x[_OFF_FAILURE + _FAILURE_IDX[failure_type]] = 1.0
    x[_OFF_SEGMENT + _SEGMENT_IDX[customer_segment]] = 1.0
    x[_OFF_METHOD + _METHOD_IDX[payment_method]] = 1.0
    return x


def build_feature_matrix(df) -> np.ndarray:
    """Vectorized: build an (n, FEATURE_DIM) matrix for a whole DataFrame."""
    n = len(df)
    X = np.zeros((n, config.FEATURE_DIM), dtype=float)
    X[:, 0] = 1.0
    X[:, 1] = (np.log(df["amount"].to_numpy()) - 6.3) / 0.7
    X[:, 2] = df["retry_count"].to_numpy() / 5.0
    hour = df["hour_of_day"].to_numpy()
    X[:, 3] = np.sin(2.0 * np.pi * hour / 24.0)
    X[:, 4] = np.cos(2.0 * np.pi * hour / 24.0)
    for i, ft in enumerate(df["failure_type"].to_numpy()):
        X[i, _OFF_FAILURE + _FAILURE_IDX[ft]] = 1.0
    for i, sg in enumerate(df["customer_segment"].to_numpy()):
        X[i, _OFF_SEGMENT + _SEGMENT_IDX[sg]] = 1.0
    for i, pm in enumerate(df["payment_method"].to_numpy()):
        X[i, _OFF_METHOD + _METHOD_IDX[pm]] = 1.0
    return X
