"""Tests for intrinsic-dimension estimators on synthetic manifolds."""

import numpy as np
import pytest

from speech_infoprobe.estimators.intrinsic_dim import (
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
    assert abs(est - d) / d < 0.2, (est, d)


def test_participation_ratio_isotropic():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((5000, 16))
    pr = participation_ratio(x)
    assert pr > 13.0


def test_participation_ratio_rank_one():
    rng = np.random.default_rng(4)
    v = rng.standard_normal((1, 8))
    x = rng.standard_normal((2000, 1)) @ v
    pr = participation_ratio(x)
    assert pr < 1.5
