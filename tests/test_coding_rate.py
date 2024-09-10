"""Tests for the coding-rate estimators."""

import numpy as np

from speech_infoprobe.estimators.coding_rate import (
    coding_rate,
    coding_rate_difference,
    normalised_coding_rate,
)


def test_rate_monotone_in_variance():
    rng = np.random.default_rng(0)
    base = rng.standard_normal((2000, 8))
    r_small = coding_rate(base, eps=0.5)
    r_large = coding_rate(3.0 * base, eps=0.5)
    # scaling features up increases the rate.
    assert r_large > r_small


def test_rate_decreases_with_eps():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1500, 6))
    assert coding_rate(x, eps=0.2) > coding_rate(x, eps=1.0)


def test_mcr_difference_positive_for_separated_classes():
    rng = np.random.default_rng(2)
    # two well-separated, low-rank clusters -> large delta R.
    a = rng.standard_normal((500, 10)) * 0.1 + np.eye(10)[0] * 5
    b = rng.standard_normal((500, 10)) * 0.1 + np.eye(10)[1] * 5
    z = np.vstack([a, b])
    labels = np.array([0] * 500 + [1] * 500)
    assert coding_rate_difference(z, labels, eps=0.5) > 0.0


def test_normalised_rate_scale():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((1000, 12))
    nr = normalised_coding_rate(x, eps=0.5)
    assert nr > 0.0
