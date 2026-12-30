"""Train, smoke-test or evaluate DINOv2 using frozen thermal crop splits."""

import argparse
import json
from pathlib import Path

from src.common import ROOT, read_json
from src.evaluation.dino import summarize_repeats
from src.training.dino import METHODS, evaluate, train
from src.training.dino_data import SOURCES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke", "train"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, default=ROOT / "configs/dinov2/binary.json")
        command.add_argument("--source", choices=SOURCES, required=True)
        command.add_argument("--method", choices=METHODS, required=True)
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--weights", type=Path, required=True)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--colour", choices=("gray3", "rgb"), help="Thermal encoding ablation")
        if name == "smoke":
            command.add_argument("--profile", action="store_true",
                                 help="Use the configured batch size and that many crops per domain and class")
    commands.add_parser("evaluate").add_argument("--run-dir", type=Path, required=True)
    commands.add_parser("summarize").add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "summarize":
        print(json.dumps(summarize_repeats(args.runs), indent=2, allow_nan=False))
        return
    if args.command == "evaluate":
        evaluate(args.run_dir)
    else:
        cfg = read_json(args.config)
        if args.colour:
            cfg["preprocess"]["colour"] = args.colour
        train(cfg, args.source, args.method, args.seed, args.weights, args.run_dir,
              smoke=args.command == "smoke", profile=getattr(args, "profile", False))
    print(args.run_dir.resolve())


if __name__ == "__main__":
    main()
