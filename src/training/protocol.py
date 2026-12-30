"""Fixed settings and data fingerprints for source-only model selection."""

import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from src.common import LOCK, PROCESSED, ROOT, read_json, save_json, sha


def setup(config: dict) -> torch.device:
    """Set seeds and deterministic kernels, then select a supported backend."""
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(
        1 if torch.cuda.is_available() else min(6, os.cpu_count() or 1)
    )
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def lock() -> None:
    """Record the pre-test protocol. An existing incompatible lock stops the run."""
    config = read_json(ROOT / "configs/experiments.json")
    dev = setup(config)
    files = sorted((ROOT / "configs").glob("*.json")) + sorted(PROCESSED.glob("*.csv"))
    files += [
        ROOT / name
        for name in (
            "src/models/resnet.py",
            "src/datasets/loader.py",
            "src/evaluation/metrics.py",
            "src/training/run.py",
            "src/evaluation/run.py",
            "src/training/protocol.py",
        )
    ]
    hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in files}
    if LOCK.exists():
        if read_json(LOCK)["hashes"] != hashes:
            raise ValueError(
                "Configuration or splits differ from the existing protocol lock."
            )
        return
    installed = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True
    )
    save_json(
        LOCK,
        dict(
            created=datetime.now(timezone.utc).isoformat(),
            hashes=hashes,
            device=str(dev),
            python=sys.version,
            os=platform.platform(),
            gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            software=installed.splitlines(),
            configuration=config,
        ),
    )
    (LOCK.parent / "environment.txt").write_text(installed, encoding="utf-8")


def config_for(paths: list) -> dict:
    """Check only the files needed by this stage, allowing isolation of targets."""
    record = read_json(LOCK)
    for path in [
        ROOT / "configs/experiments.json",
        *paths,
        *(ROOT / p for p in record["hashes"] if p.endswith(".py")),
    ]:
        if sha(path) != record["hashes"][path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Locked file changed: {path}")
    return record["configuration"]
