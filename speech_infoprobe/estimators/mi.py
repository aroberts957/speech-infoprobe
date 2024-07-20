"""Mutual information estimators.

For now just the Kraskov-Stoegbauer-Grassberger (KSG) k-nearest neighbour
estimator. Non-parametric, low bias on smooth densities, but the varaince
blows up in high dimension. Good for d <= ~20.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.special import digamma
from sklearn.neighbors import NearestNeighbors


def _as_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    return x


def ksg_mi(x, y, k: int = 3, base: Optional[float] = None,
           add_noise: bool = True, random_state: Optional[int] = None) -> float:
    """Estimate I(X; Y) with the KSG (algorithm 1) k-NN estimator.

    I(X;Y) = psi(k) + psi(N) - <psi(n_x + 1) + psi(n_y + 1)>
    """
    x = _as_2d(x)
    y = _as_2d(y)
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same number of samples")
    n = x.shape[0]

    rng = np.random.default_rng(random_state)
    if add_noise:
        x = x + 1e-10 * rng.standard_normal(x.shape)
        y = y + 1e-10 * rng.standard_normal(y.shape)

    xy = np.hstack([x, y])
    nn_joint = NearestNeighbors(metric="chebyshev", n_neighbors=k + 1).fit(xy)
    radius, _ = nn_joint.kneighbors(xy)
    eps = radius[:, k]

    nx = _count_within(x, eps)
    ny = _count_within(y, eps)

    mi = digamma(k) + digamma(n) - np.mean(digamma(nx + 1.0) + digamma(ny + 1.0))
    mi = max(mi, 0.0)
    if base is not None:
        mi /= math.log(base)
    return float(mi)


def _count_within(z: np.ndarray, eps: np.ndarray) -> np.ndarray:
    # count neighbours strictly within eps (chebyshev), excluding the point itself
    nn = NearestNeighbors(metric="chebyshev").fit(z)
    counts = np.empty(z.shape[0])
    for i in range(z.shape[0]):
        idx = nn.radius_neighbors(z[i:i + 1], radius=eps[i] - 1e-15,
                                  return_distance=False)[0]
        counts[i] = len(idx) - 1
    return counts
