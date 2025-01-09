"""Tests for intrinsic-dimension estimators on synthetic manifolds."""

import numpy as np
import pytest

from speech_infoprobe.estimators.intrinsic_dim import (
    mle_id,
    participation_ratio,
    twonn,
)


def _linear_subspace(n, ambient, intrinsic, seed=0):
    """Points on a random ``intrinsic``-dim subspace of ``ambient`` space."""
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((n, intrinsic))
    basis = rng.standard_normal((intrinsic, ambient))
    return latent @ basis


@pytest.mark.parametrize("d", [2, 5, 10])
def test_twonn_recovers_linear_dim(d):
    x = _linear_subspace(4000, ambient=50, intrinsic=d)
    est = twonn(x)
    # tolerate ~15% relative error -- TwoNN is noisy but unbiased-ish.
    assert abs(est - d) / d < 0.2, (est, d)


@pytest.mark.parametrize("d", [3, 8])
def test_mle_recovers_linear_dim(d):
    x = _linear_subspace(4000, ambient=40, intrinsic=d)
    est = mle_id(x, k1=10, k2=20)
    assert abs(est - d) / d < 0.25, (est, d)


def test_participation_ratio_isotropic():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((5000, 16))
    pr = participation_ratio(x)
    # isotropic 16-d -> PR close to 16.
    assert pr > 13.0


def test_participation_ratio_rank_one():
    rng = np.random.default_rng(4)
    v = rng.standard_normal((1, 8))
    x = rng.standard_normal((2000, 1)) @ v
    pr = participation_ratio(x)
    assert pr < 1.5


def test_twonn_r2_reported():
    x = _linear_subspace(2000, ambient=20, intrinsic=4)
    d, r2 = twonn(x, return_r2=True)
    assert 0.0 <= r2 <= 1.0
    assert r2 > 0.9  # the Pareto fit should be good on clean data
