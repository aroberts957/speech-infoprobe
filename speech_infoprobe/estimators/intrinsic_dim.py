r"""Intrinsic dimensionality estimators.

Starting with the TwoNN estimator of Facco et al. (2017): it uses only the
ratio of the two nearest-neighbour distances, which is distributed as a Pareto
whose tail index is the intrinsic dimension.
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def twonn(x: np.ndarray, discard_fraction: float = 0.1,
          return_r2: bool = False):
    r"""TwoNN intrinsic dimension estimate.

    For each point let :math:`r_1, r_2` be the distances to its first and
    second neighbours and :math:`\mu = r_2 / r_1 \sim \mathrm{Pareto}(d)`, so

    .. math:: \log(1 - F(\mu)) = -d \log \mu,

    and ``d`` is the slope of a line through the empirical CDF in log-log space.
    """
    x = np.asarray(x, dtype=np.float64)
    nn = NearestNeighbors(n_neighbors=3).fit(x)
    dist, _ = nn.kneighbors(x)
    r1 = dist[:, 1]
    r2 = dist[:, 2]

    # discard the top fraction of mu (density jumps) before the fit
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
