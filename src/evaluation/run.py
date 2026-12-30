"""Evaluate a fixed checkpoint and preserve sample-level predictions and provenance."""

import time

import numpy as np
import pandas as pd
import torch

from src.common import LOCK, PROCESSED, RESULTS, ROOT, read_json, save_json, sha
from src.datasets.loader import loader
from src.evaluation.metrics import metrics
from src.models.resnet import build
from src.training.protocol import config_for, setup


def evaluate(run: str) -> None:
    """Reconstruct a locked model and score the predetermined test cohort once."""
    cfg = config_for([])
    source, target = cfg["experiments"][run]
    test = PROCESSED / f"{target}_test.csv"
    config_for([test])
    device = setup(cfg)
    path = ROOT / f"checkpoints/{source}.pth"
    training = read_json(RESULTS / f"{source}_training.json")
    ckhash = sha(path)
    assert training["checkpoint"] == ckhash and training["lock"] == sha(LOCK)
    state = torch.load(path, map_location=device, weights_only=True)
    assert state["source"] == source and state["lock"] == sha(LOCK)
    model = build(pretrained=False).to(device)
    model.load_state_dict(state["model"])
    rows = pd.read_csv(test)
    assert set(rows.split) == {"test"} and set(rows.dataset) == {target}
    scores, predictions = [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for x, _ in loader(rows, cfg):
            z = model(x.to(device))
            scores.extend(z.softmax(1)[:, 1].cpu().tolist())
            predictions.extend(z.argmax(1).cpu().tolist())
    elapsed = time.perf_counter() - start
    rows["prediction"] = predictions
    rows["anomaly_probability"] = scores
    rows.to_csv(RESULTS / f"{run}_predictions.csv", index=False)
    values = metrics(rows.label.to_numpy(), np.array(scores), np.array(predictions))
    background = np.full(len(rows), training["majority"])
    majority = metrics(rows.label.to_numpy(), background, background)
    save_json(
        RESULTS / f"{run}_evaluation.json",
        dict(
            experiment=run,
            source=source,
            target=target,
            checkpoint=ckhash,
            lock=sha(LOCK),
            test_hash=sha(test),
            seconds=elapsed,
            training_seconds=training["seconds"],
            epoch=state["epoch"],
            model=values,
            majority=majority,
        ),
    )
    print(f"{run} completed, {len(rows)} test predictions saved.", flush=True)
