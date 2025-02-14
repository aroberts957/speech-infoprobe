"""Tests for differential-entropy estimators."""

import math

import numpy as np

from speech_infoprobe.estimators.entropy import (
    gaussian_entropy,
    kozachenko_leonenko_entropy,
    unit_ball_volume,
)


def _true_gaussian_entropy(d, sigma):
    return 0.5 * d * math.log(2 * math.pi * math.e * sigma ** 2)


def test_kl_matches_gaussian_1d():
    rng = np.random.default_rng(0)
    sigma = 2.0
    x = rng.normal(0, sigma, size=(8000, 1))
    est = kozachenko_leonenko_entropy(x, k=4)
    true = _true_gaussian_entropy(1, sigma)
    assert abs(est - true) < 0.1, (est, true)


def test_kl_matches_gaussian_3d():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((8000, 3))
    est = kozachenko_leonenko_entropy(x, k=5)
    true = _true_gaussian_entropy(3, 1.0)
    assert abs(est - true) < 0.2, (est, true)


def test_gaussian_entropy_plugin():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((5000, 4))
    est = gaussian_entropy(x)
    true = _true_gaussian_entropy(4, 1.0)
    assert abs(est - true) < 0.1


def test_unit_ball_volume_known_values():
    assert abs(unit_ball_volume(2) - math.pi) < 1e-9
    assert abs(unit_ball_volume(3) - 4.0 / 3.0 * math.pi) < 1e-9


def test_base2_conversion():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((4000, 1))
    nats = kozachenko_leonenko_entropy(x, k=4)
    bits = kozachenko_leonenko_entropy(x, k=4, base=2)
    assert abs(bits - nats / math.log(2)) < 1e-6
