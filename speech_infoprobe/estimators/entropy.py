"""Differential entropy estimators.

We provide a Gaussian (plug-in) baseline and the Kozachenko-Leonenko k-NN
estimator. The KL estimator is the marginal-entropy analogue of the KSG MI
estimator and shares its strengths / weaknesses.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.special import gamma, digamma
from sklearn.neighbors import NearestNeighbors


def gaussian_entropy(x: np.ndarray, base: Optional[float] = None) -> float:
    r"""Differential entropy of the maximum-likelihood Gaussian fit.

    .. math:: h(X) = \tfrac12 \log\big((2\pi e)^d \det \Sigma\big).

    Useful as an *upper bound* reference: for fixed covariance the Gaussian
    maximises differential entropy, so the gap to a k-NN estimate is a crude
    non-Gaussianity signal.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    d = x.shape[1]
    cov = np.cov(x, rowvar=False)
    cov = np.atleast_2d(cov)
    # logdet via slogdet for numerical stability.
    sign, logdet = np.linalg.slogdet(cov + 1e-12 * np.eye(d))
    h = 0.5 * (d * math.log(2 * math.pi * math.e) + logdet)
    if base is not None:
        h /= math.log(base)
    return float(h)


def kozachenko_leonenko_entropy(
    x: np.ndarray,
    k: int = 3,
    base: Optional[float] = None,
    eps_correction: bool = True,
) -> float:
    r"""Kozachenko-Leonenko k-NN differential entropy estimator.

    .. math::

        \hat h(X) = \psi(N) - \psi(k) + \log c_d
            + \frac{d}{N} \sum_{i} \log \varepsilon_i,

    with :math:`\varepsilon_i` the distance to the k-th neighbour (Euclidean),
    :math:`c_d` the volume of the unit d-ball and :math:`\psi` digamma.

    The ``eps_correction`` flag adds the standard ``+ d * log 2`` term that
    appears when one uses *twice* the radius (diameter) convention; we keep the
    radius convention so it defaults to a no-op but is exposed for parity with
    other libraries.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n, d = x.shape
    if k >= n:
        raise ValueError("k must be smaller than the number of samples")

    nn = NearestNeighbors(metric="euclidean", n_neighbors=k + 1)
    nn.fit(x)
    dist, _ = nn.kneighbors(x)
    eps = dist[:, k]
    # Guard against coincident points producing log(0).
    eps = np.maximum(eps, np.finfo(np.float64).tiny)

    log_unit_ball = (d / 2.0) * math.log(math.pi) - math.lgamma(d / 2.0 + 1.0)

    h = (
        digamma(n)
        - digamma(k)
        + log_unit_ball
        + (d / n) * np.sum(np.log(eps))
    )
    if eps_correction:
        # no-op under the radius convention; kept for cross-library checks.
        h += 0.0
    if base is not None:
        h /= math.log(base)
    return float(h)


def unit_ball_volume(d: int) -> float:
    """Lebesgue volume of the d-dimensional unit Euclidean ball."""
    return math.pi ** (d / 2.0) / gamma(d / 2.0 + 1.0)
