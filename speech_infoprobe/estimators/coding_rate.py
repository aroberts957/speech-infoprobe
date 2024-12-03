r"""Coding rate (MCR2-style log-det rate distortion).

The (lossy) coding rate of a set of features :math:`Z \in \mathbb{R}^{N\times d}`
at distortion :math:`\epsilon` is

.. math::

    R(Z, \epsilon) = \tfrac12 \log\det\!\Big(I + \frac{d}{N\epsilon^2} Z^\top Z\Big).

It is (up to constants) the average number of nats needed to encode the
features up to squared error :math:`\epsilon^2`, and equals the differential
entropy of a Gaussian with the same covariance plus a quantisation term. The
MCR2 objective of Yu et al. (2020) maximises the *difference* between the rate
of the whole set and the mean rate of the class-conditional subsets, which is
what :func:`coding_rate_difference` returns.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def _logdet_rate(z: np.ndarray, eps: float) -> float:
    n, d = z.shape
    alpha = d / (n * eps ** 2)
    gram = z.T @ z  # d x d
    mat = np.eye(d) + alpha * gram
    sign, logdet = np.linalg.slogdet(mat)
    return 0.5 * logdet


def coding_rate(z: np.ndarray, eps: float = 0.5) -> float:
    r"""Coding rate :math:`R(Z, \epsilon)` in nats.

    Parameters
    ----------
    z : array, shape (N, d)
        Feature matrix. Rows are samples. Not centred internally -- centre
        beforehand if you want the rate of the *centred* distribution.
    eps : float
        Distortion. Smaller ``eps`` -> higher rate.
    """
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError("z must be a 2-D (N, d) matrix")
    return float(_logdet_rate(z, eps))


def coding_rate_difference(
    z: np.ndarray,
    labels: np.ndarray,
    eps: float = 0.5,
) -> float:
    r"""MCR2 objective :math:`\Delta R = R(Z) - R^c(Z)`.

    :math:`R^c` is the membership-weighted sum of class-conditional rates,

    .. math:: R^c = \sum_j \frac{N_j}{N}\, R(Z_j, \epsilon).

    A large :math:`\Delta R` means the classes occupy nearly orthogonal
    subspaces while each class stays compact -- the "linear discriminative"
    structure MCR2 encourages.
    """
    z = np.asarray(z, dtype=np.float64)
    labels = np.asarray(labels)
    n = z.shape[0]
    r_all = _logdet_rate(z, eps)

    r_class = 0.0
    for c in np.unique(labels):
        zc = z[labels == c]
        if zc.shape[0] < 2:
            continue
        r_class += (zc.shape[0] / n) * _logdet_rate(zc, eps)
    return float(r_all - r_class)


def normalised_coding_rate(z: np.ndarray, eps: float = 0.5,
                           center: bool = True) -> float:
    """Coding rate divided by the ambient dimension -- a per-dim rate.

    Handy when comparing layers of different width (e.g. a 768-d transformer
    block vs a 512-d conv feature) on the same axis.
    """
    z = np.asarray(z, dtype=np.float64)
    if center:
        z = z - z.mean(axis=0, keepdims=True)
    return coding_rate(z, eps) / z.shape[1]
