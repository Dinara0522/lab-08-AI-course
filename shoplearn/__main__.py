"""Command-line interface for `python -m shoplearn`."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from .evaluation import compare, evaluate_checkpoint
from .training import load_checkpoint, train


def _integer(value: str, minimum: int) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if result < minimum:
        raise argparse.ArgumentTypeError(f"must be >= {minimum}")
    return result


def _alpha(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not math.isfinite(result) or not 0.0 < result <= 1.0:
        raise argparse.ArgumentTypeError("must be in (0, 1]")
    return result


def _half_life(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number or inf") from exc
    if math.isnan(result) or result <= 0.0:
        raise argparse.ArgumentTypeError("must be > 0 (or inf)")
    return result


def _epsilon(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise argparse.ArgumentTypeError("must be in [0, 1]")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m shoplearn",
        description="Train and evaluate a resumable inventory-shop learner.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    training = commands.add_parser("train", help="train or resume a checkpoint")
    training.add_argument("--fee", required=True, type=lambda x: _integer(x, 0))
    training.add_argument("--days", required=True, type=lambda x: _integer(x, 1))
    training.add_argument("--seed", required=True, type=lambda x: _integer(x, 0))
    training.add_argument("--out", required=True, type=Path)
    training.add_argument("--resume", type=Path)
    training.add_argument("--alpha", type=_alpha)
    training.add_argument("--half-life", type=_half_life)
    training.add_argument("--epsilon", type=_epsilon)

    evaluation = commands.add_parser("evaluate", help="evaluate a saved checkpoint")
    evaluation.add_argument("file", type=Path)

    comparison = commands.add_parser("compare", help="compare the three Lab 07 routes")
    comparison.add_argument("--fee", required=True, type=lambda x: _integer(x, 0))
    comparison.add_argument("--days", required=True, type=lambda x: _integer(x, 1))
    comparison.add_argument("--n-seeds", required=True, type=lambda x: _integer(x, 2))
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            train(args.fee, args.days, args.seed, args.out, args.alpha, args.half_life,
                  args.epsilon, resume=args.resume)
            print(f"trained {args.days} additional days; checkpoint saved to {args.out}")
        elif args.command == "evaluate":
            checkpoint = load_checkpoint(args.file)
            print(json.dumps(evaluate_checkpoint(checkpoint), sort_keys=True, allow_nan=False))
        elif args.command == "compare":
            print(json.dumps(compare(args.fee, args.days, args.n_seeds),
                             sort_keys=True, allow_nan=False))
        return 0
    except (ValueError, OSError, RuntimeError, ArithmeticError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
