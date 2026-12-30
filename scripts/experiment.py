"""CLI for smoke checks, protocol locking, training, and fixed-checkpoint evaluation."""

import argparse

from src.training.protocol import lock
from src.training.run import smoke, train


def main() -> None:
    """Dispatch an explicitly named experiment stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("smoke")
    subs.add_parser("lock")
    subs.add_parser("train").add_argument("source", choices=["ism", "pvf", "ism_ft"])
    subs.add_parser("evaluate").add_argument(
        "runs", nargs="+", choices=["A", "B", "C", "D", "FT_A", "FT_B"]
    )
    args = parser.parse_args()
    if args.command == "smoke":
        smoke()
    elif args.command == "lock":
        lock()
    elif args.command == "train":
        train(args.source)
    else:
        from src.evaluation.run import evaluate

        for run in args.runs:
            evaluate(run)


if __name__ == "__main__":
    main()
