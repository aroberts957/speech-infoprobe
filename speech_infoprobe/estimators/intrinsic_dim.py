r"""Intrinsic dimensionality estimators.

Three classics:

* :func:`twonn` -- the TwoNN estimator of Facco et al. (2017). Uses only the
  ratio of the two nearest-neighbour distances, which is distributed as a
  Pareto whose tail index is the intrinsic dimension.
* :func:`mle_id` -- the Levina-Bickel maximum-likelihood estimator (2004),
  averaged over a range of ``k`` as recommended by MacKay & Ghahramani.
* :func:`participation_ratio` -- the linear (PCA) participation ratio, a soft
  count of "active" eigen-directions.

The first two estimate a *nonlinear* manifold dimension; the last is a linear
spread statistic. Comparing them is itself informative (a big gap => strongly
curved manifold).
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def twonn(x: np.ndarray, discard_fraction: float = 0.1,
          return_r2: bool = False):
    r"""TwoNN intrinsic dimension estimate.

    For each point let :math:`r_1, r_2` be the distances to its first and
    second neighbours and :math:`\mu = r_2 / r_1`. Then :math:`\mu` follows a
    Pareto(d) and

    .. math:: \log(1 - F(\mu)) = -d \log \mu,

    so ``d`` is the slope of a line through the empirical CDF in log-log space.
    We discard the top ``discard_fraction`` of ``mu`` values (outliers /
    density jumps) before the fit, as in the reference implementation.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    nn = NearestNeighbors(n_neighbors=3).fit(x)
    dist, _ = nn.kneighbors(x)
    r1 = dist[:, 1]
    r2 = dist[:, 2]

    # drop degenerate points where r1 == 0 (duplicates).
    good = r1 > 0
    mu = r2[good] / r1[good]
    mu = np.sort(mu)

    m = mu.shape[0]
    keep = int(m * (1.0 - discard_fraction))
    mu = mu[:keep]

    # empirical CDF F_i = i / m ; build the linearised system.
    f_emp = np.arange(1, keep + 1) / m
    y = -np.log(1.0 - f_emp)
    lx = np.log(mu)

    # least-squares slope through the origin: d = (x.y) / (x.x).
    d = float(np.dot(lx, y) / np.dot(lx, lx))
    if return_r2:
        pred = d * lx
        ss_res = np.sum((y - pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1.0 - ss_res / ss_tot
        return d, r2
    return d


def mle_id(x: np.ndarray, k1: int = 10, k2: int = 20) -> float:
    r"""Levina-Bickel MLE of intrinsic dimension, averaged over k.

    For a single ``k`` the local estimate at point ``i`` is

    .. math::

        \hat m_k(i) = \Big[\frac1{k-1}\sum_{j=1}^{k-1}
            \log \frac{T_k(i)}{T_j(i)}\Big]^{-1},

    where :math:`T_j(i)` is the distance to the j-th neighbour. We average the
    *inverse* estimates over ``k`` in ``[k1, k2]`` (Bickel's bias-reduced
    variant) and invert once at the end.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    nn = NearestNeighbors(n_neighbors=k2 + 1).fit(x)
    dist, _ = nn.kneighbors(x)
    dist = dist[:, 1:]  # drop self-distance

    inv_estimates = []
    for k in range(k1, k2 + 1):
        tk = dist[:, k - 1][:, None]
        tj = dist[:, : k - 1]
        # average log-ratio per point -> reciprocal local dim.
        logs = np.log(tk / np.maximum(tj, 1e-12)).mean(axis=1)
        inv_estimates.append(logs)  # this is 1 / m_k(i)
    inv_mean = np.mean(inv_estimates)
    return float(1.0 / inv_mean)


def participation_ratio(x: np.ndarray, center: bool = True) -> float:
    r"""PCA participation ratio (a.k.a. effective dimension).

    .. math:: D_{pr} = \frac{(\sum_i \lambda_i)^2}{\sum_i \lambda_i^2},

    with :math:`\lambda_i` the eigenvalues of the covariance. Ranges from 1
    (all variance in one direction) to ``d`` (isotropic).
    """
    x = np.asarray(x, dtype=np.float64)
    if center:
        x = x - x.mean(axis=0, keepdims=True)
    # eigenvalues of covariance via SVD of the data (more stable).
    s = np.linalg.svd(x, compute_uv=False)
    lam = (s ** 2) / (x.shape[0] - 1)
    return float((lam.sum() ** 2) / np.sum(lam ** 2))
