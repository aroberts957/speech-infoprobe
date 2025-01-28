"""Tests for the MI estimators against the bivariate-Gaussian closed form."""

import math

import numpy as np
import pytest

from speech_infoprobe.estimators.mi import ksg_mi, infonce_lower_bound


def _gaussian_mi(rho):
    return -0.5 * math.log(1 - rho ** 2)


def _sample(n, rho, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2))
    x = z[:, [0]]
    y = rho * z[:, 0] + math.sqrt(1 - rho ** 2) * z[:, 1]
    return x, y[:, None]


@pytest.mark.parametrize("rho", [0.3, 0.6, 0.85])
def test_ksg_matches_gaussian(rho):
    x, y = _sample(5000, rho)
    est = ksg_mi(x, y, k=5)
    true = _gaussian_mi(rho)
    # KSG is biased but should land within ~0.1 nats at this sample size.
    assert abs(est - true) < 0.12, (est, true)


def test_ksg_independent_is_near_zero():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((4000, 1))
    y = rng.standard_normal((4000, 1))
    est = ksg_mi(x, y, k=5)
    assert est < 0.05


def test_ksg_non_negative_clip():
    # tiny sample, independent: raw estimate may go negative, must be clipped.
    rng = np.random.default_rng(2)
    x = rng.standard_normal((50, 1))
    y = rng.standard_normal((50, 1))
    assert ksg_mi(x, y, k=3) >= 0.0


def test_infonce_ceiling():
    import torch

    k = 64
    scores = torch.eye(k) * 50.0  # perfectly separable -> hits the ceiling
    bound = infonce_lower_bound(scores)
    assert bound <= math.log(k) + 1e-5
    assert bound > math.log(k) - 1e-2


def test_ksg_symmetry():
    x, y = _sample(3000, 0.7, seed=5)
    a = ksg_mi(x, y, k=4, random_state=0)
    b = ksg_mi(y, x, k=4, random_state=0)
    assert abs(a - b) < 0.05
