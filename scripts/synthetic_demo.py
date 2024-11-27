#!/usr/bin/env python
"""Sanity demo on synthetic Gaussians with *known* ground truth.

For a correlated bivariate Gaussian with correlation rho, the true MI is
-0.5 * log(1 - rho^2). This script checks the KSG and MINE estimators against
that closed form -- handy as a smoke test and as the calibration figure in the
README.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from speech_infoprobe.estimators.mi import MINE, ksg_mi
from speech_infoprobe.utils.seed import seed_everything


def gaussian_mi(rho: float) -> float:
    return -0.5 * math.log(1 - rho ** 2)


def sample_correlated(n: int, rho: float, rng) -> tuple:
    z = rng.standard_normal((n, 2))
    x = z[:, [0]]
    y = rho * z[:, [0]] + math.sqrt(1 - rho ** 2) * z[:, [1]]
    return x, y[:, None] if y.ndim == 1 else y


def main() -> None:
    seed_everything(0)
    rng = np.random.default_rng(0)
    print(f"{'rho':>5} {'true':>8} {'KSG':>8} {'MINE':>8}")
    for rho in [0.2, 0.5, 0.8, 0.9]:
        x, y = sample_correlated(4000, rho, rng)
        true = gaussian_mi(rho)
        ksg = ksg_mi(x, y, k=5)

        mine = MINE(x_dim=1, y_dim=1, hidden=128, lr=2e-4)
        xt = torch.tensor(x, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        mine_val = mine.fit(xt, yt, steps=1500, batch_size=256)
        print(f"{rho:5.2f} {true:8.3f} {ksg:8.3f} {mine_val:8.3f}")


if __name__ == "__main__":
    main()
