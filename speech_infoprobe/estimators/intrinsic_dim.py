r"""Intrinsic dimensionality estimators.

* :func:`twonn` -- the TwoNN estimator of Facco et al. (2017).
* :func:`participation_ratio` -- the linear (PCA) participation ratio.

The first estimates a *nonlinear* manifold dimension; the second is a linear
spread statistic. A big gap between them => strongly curved manifold.
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def twonn(x: np.ndarray, discard_fraction: float = 0.1,
          return_r2: bool = False):
    r"""TwoNN intrinsic dimension estimate.

    :math:`\mu = r_2 / r_1 \sim \mathrm{Pareto}(d)`, so
    :math:`\log(1 - F(\mu)) = -d \log \mu` and ``d`` is a slope.
    """
    x = np.asarray(x, dtype=np.float64)
    nn = NearestNeighbors(n_neighbors=3).fit(x)
    dist, _ = nn.kneighbors(x)
    r1 = dist[:, 1]
    r2 = dist[:, 2]

    mu = np.sort(r2 / r1)
    m = mu.shape[0]
    keep = int(m * (1.0 - discard_fraction))
    mu = mu[:keep]

    f_emp = np.arange(1, keep + 1) / m
    y = -np.log(1.0 - f_emp)
    lx = np.log(mu)

    d = float(np.dot(lx, y) / np.dot(lx, lx))
    if return_r2:
        pred = d * lx
        ss_res = np.sum((y - pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return d, 1.0 - ss_res / ss_tot
    return d


def participation_ratio(x: np.ndarray, center: bool = True) -> float:
    r"""PCA participation ratio (a.k.a. effective dimension).

    .. math:: D_{pr} = \frac{(\sum_i \lambda_i)^2}{\sum_i \lambda_i^2},

    with :math:`\lambda_i` the covariance eigenvalues. Ranges from 1 (rank one)
    to ``d`` (isotropic).
    """
    x = np.asarray(x, dtype=np.float64)
    if center:
        x = x - x.mean(axis=0, keepdims=True)
    s = np.linalg.svd(x, compute_uv=False)
    lam = (s ** 2) / (x.shape[0] - 1)
    return float((lam.sum() ** 2) / np.sum(lam ** 2))
