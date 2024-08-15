"""Command-line entry point.

Examples
--------
    python -m speech_infoprobe.cli mi --x feats_a.npy --y feats_b.npy --k 5
    python -m speech_infoprobe.cli entropy --x feats.npy --k 3
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .estimators.entropy import kozachenko_leonenko_entropy
from .estimators.mi import ksg_mi
from .utils.seed import seed_everything


def _load(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        return np.load(path)
    if path.endswith(".npz"):
        return np.load(path)["arr_0"]
    return np.loadtxt(path)


def _cmd_mi(args) -> None:
    x = _load(args.x)
    y = _load(args.y)
    mi = ksg_mi(x, y, k=args.k, base=args.base)
    unit = "bits" if args.base == 2 else "nats"
    print(f"I(X;Y) = {mi:.4f} {unit}  (KSG, k={args.k})")


def _cmd_entropy(args) -> None:
    x = _load(args.x)
    h = kozachenko_leonenko_entropy(x, k=args.k, base=args.base)
    unit = "bits" if args.base == 2 else "nats"
    print(f"h(X) = {h:.4f} {unit}  (Kozachenko-Leonenko, k={args.k})")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="speech-infoprobe",
        description="information-theoretic probing of SSL speech features",
    )
    p.add_argument("--seed", type=int, default=0)
    sub = p.add_subparsers(dest="command", required=True)

    m = sub.add_parser("mi", help="KSG mutual information")
    m.add_argument("--x", required=True)
    m.add_argument("--y", required=True)
    m.add_argument("--k", type=int, default=3)
    m.add_argument("--base", type=float, default=None)
    m.set_defaults(func=_cmd_mi)

    e = sub.add_parser("entropy", help="Kozachenko-Leonenko entropy")
    e.add_argument("--x", required=True)
    e.add_argument("--k", type=int, default=3)
    e.add_argument("--base", type=float, default=None)
    e.set_defaults(func=_cmd_entropy)
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    seed_everything(args.seed)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
