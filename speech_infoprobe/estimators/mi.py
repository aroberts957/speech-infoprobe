"""Mutual information estimators.

Two families so far: the Kraskov-Stoegbauer-Grassberger (KSG) k-NN estimator
and the InfoNCE lower bound. MINE is coming.

All estimators return *nats* unless ``base`` is given.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.special import digamma
from sklearn.neighbors import NearestNeighbors

import torch
import torch.nn.functional as F


def _as_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    return x


def ksg_mi(
    x: np.ndarray,
    y: np.ndarray,
    k: int = 3,
    base: Optional[float] = None,
    add_noise: bool = True,
    random_state: Optional[int] = None,
) -> float:
    r"""Estimate I(X; Y) with the KSG (algorithm 1) k-NN estimator.

    .. math::

        \hat I(X;Y) = \psi(k) + \psi(N)
            - \langle \psi(n_x + 1) + \psi(n_y + 1) \rangle.
    """
    x = _as_2d(x)
    y = _as_2d(y)
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same number of samples")
    n = x.shape[0]
    if k >= n:
        raise ValueError("k must be smaller than the number of samples")

    rng = np.random.default_rng(random_state)
    if add_noise:
        x = x + 1e-10 * np.std(x, axis=0, keepdims=True) * rng.standard_normal(x.shape)
        y = y + 1e-10 * np.std(y, axis=0, keepdims=True) * rng.standard_normal(y.shape)

    xy = np.hstack([x, y])
    nn_joint = NearestNeighbors(metric="chebyshev", n_neighbors=k + 1)
    nn_joint.fit(xy)
    radius, _ = nn_joint.kneighbors(xy)
    eps = radius[:, k]

    nx = _count_within(x, eps)
    ny = _count_within(y, eps)

    mi = (
        digamma(k)
        + digamma(n)
        - np.mean(digamma(nx + 1.0) + digamma(ny + 1.0))
    )
    mi = max(mi, 0.0)
    if base is not None:
        mi /= math.log(base)
    return float(mi)


def _count_within(z: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Count neighbours strictly within ``eps`` (Chebyshev), excluding self."""
    nn = NearestNeighbors(metric="chebyshev")
    nn.fit(z)
    counts = np.empty(z.shape[0], dtype=np.float64)
    for i in range(z.shape[0]):
        idx = nn.radius_neighbors(z[i : i + 1], radius=eps[i] - 1e-15,
                                  return_distance=False)[0]
        counts[i] = len(idx) - 1
    return counts


def infonce_lower_bound(scores: torch.Tensor) -> torch.Tensor:
    r"""InfoNCE lower bound on MI from a critic score matrix.

    .. math::

        I(X;Y) \ge \log K
            + \frac1K \sum_i \log \frac{e^{f(x_i,y_i)}}{\sum_j e^{f(x_i,y_j)}}.

    Note the :math:`\log K` ceiling.
    """
    k = scores.shape[0]
    nll = F.cross_entropy(scores, torch.arange(k, device=scores.device))
    return math.log(k) - nll
