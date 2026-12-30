"""Rehearse or execute one independent DINO manifest row per Slurm rank."""

import argparse
import csv
import ctypes
import hashlib
import os
import subprocess
import sys
from pathlib import Path


def read_manifest(path, digest):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Run manifest hash mismatch")
    reader = csv.DictReader(payload.decode("utf-8-sig").splitlines())
    if reader.fieldnames != ["source", "method", "seed", "colour"]:
        raise ValueError("Expected source,method,seed,colour")
    rows = []
    for row in reader:
        source, method, seed, colour = (row[k] for k in reader.fieldnames)
        if (None in row or source not in ("ism", "pvf", "combined") or
                method not in ("probe", "finetune", "supcon") or colour not in ("gray3", "rgb")
                or not seed or not seed.isascii() or not seed.isdecimal() or not 0 <= int(seed) < 2**32):
            raise ValueError(f"Invalid manifest entry on line {reader.line_num}")
        rows.append((source, method, str(int(seed)), colour))
    if not rows or len(set(rows)) != len(rows):
        raise ValueError("Empty manifest or duplicate run")
    return rows


def rank_command(rows, offset, rank, root, config, weights, action):
    if offset < 0 or rank < 0:
        raise ValueError("Rank and offset must be nonnegative")
    if offset + rank >= len(rows):
        return None
    source, method, seed, colour = rows[offset + rank]
    directory = root / f"{source}-{method}-{seed}-{colour}"
    cmd = [sys.executable, "-m", "scripts.dinov2", action, "--run-dir", str(directory)]
    if action == "train":
        cmd += ["--config", str(config), "--weights", str(weights), "--seed", seed,
                "--source", source, "--method", method, "--colour", colour]
    return cmd


def binding():
    import torch

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("Each task must see exactly one ROCm GPU")
    # Exercise GEMM and backward with the installed wheel and the live driver.
    x = torch.ones((16, 16), device="cuda:0", requires_grad=True)
    (x @ x).sum().backward()
    if not torch.all(x.grad == 32).item():
        raise RuntimeError("ROCm matrix multiplication or backward failed")
    bus_id = ctypes.create_string_buffer(64)
    hip = ctypes.CDLL("libamdhip64.so")
    if hip.hipDeviceGetPCIBusId(bus_id, len(bus_id), 0) != 0 or not bus_id.value:
        raise RuntimeError("Could not identify the bound GPU's PCI bus")
    print(bus_id.value.decode("ascii"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("binding")
    run = commands.add_parser("run")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--manifest-sha256", required=True)
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--config-sha256", required=True)
    run.add_argument("--weights", type=Path, required=True)
    run.add_argument("--output-root", type=Path, required=True)
    run.add_argument("--action", choices=("train", "evaluate"), default="train")
    run.add_argument("--offset", type=int, default=0)
    run.add_argument("--rank", type=int, default=int(os.environ.get("SLURM_PROCID", 0)))
    run.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.command == "binding":
        binding()
        return
    rows = read_manifest(args.manifest, args.manifest_sha256)
    if hashlib.sha256(args.config.read_bytes()).hexdigest() != args.config_sha256:
        raise ValueError("Experiment config hash mismatch")
    campaign = args.output_root / args.config_sha256
    cmd = rank_command(rows, args.offset, args.rank, campaign, args.config, args.weights, args.action)
    if cmd is None:
        print(f"Rank {args.rank} unused")
        return
    print(subprocess.list2cmdline(cmd), flush=True)
    if not args.dry_run:
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
