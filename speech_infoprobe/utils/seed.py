"""Reproducibility helpers."""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int = 0, deterministic_torch: bool = True) -> int:
    """Seed python / numpy / torch RNGs.

    Returns the seed so it can be logged. ``deterministic_torch`` also flips the
    cuDNN flags, which slows training but is what you want for an estimator
    benchmark where run-to-run variance is the thing under study.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:  # pragma: no cover
        pass
    return seed
