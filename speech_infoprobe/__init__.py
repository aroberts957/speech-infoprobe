"""SpeechInfoProbe: information-theoretic probing of SSL speech representations.

The package collects estimators for a handful of information-theoretic
quantities (mutual information, differential entropy, coding rate, intrinsic
dimension) together with light tooling to run them layer-by-layer over
self-supervised speech encoders such as wav2vec 2.0 and HuBERT.

The design goal is *measurement*, not training: everything here takes a matrix
of features ``X`` (and optionally labels / a second view ``Y``) and returns a
scalar estimate with, where possible, a documented estimator and its known
biases. See the README for the math.
"""

from .estimators.mi import ksg_mi, infonce_lower_bound, MINE
from .estimators.entropy import kozachenko_leonenko_entropy, gaussian_entropy
from .estimators.coding_rate import coding_rate, coding_rate_difference
from .estimators.intrinsic_dim import twonn, mle_id, participation_ratio
from .utils.seed import seed_everything

__version__ = "0.4.1"

__all__ = [
    "ksg_mi",
    "infonce_lower_bound",
    "MINE",
    "kozachenko_leonenko_entropy",
    "gaussian_entropy",
    "coding_rate",
    "coding_rate_difference",
    "twonn",
    "mle_id",
    "participation_ratio",
    "seed_everything",
    "__version__",
]
