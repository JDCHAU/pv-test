"""Independently verify selected checkpoints, splits and exported evaluation results."""

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from src.common import LOCK, PROCESSED, RESULTS, ROOT, STATS, read_json, save_json, sha
from src.datasets.loader import loader
from src.models.resnet import build
from src.training.protocol import config_for, setup


def verify() -> None:
    """Check all completed experiments against their source history and predictions."""
    frozen = read_json(LOCK)
    for relative, expected in frozen["hashes"].items():
        assert sha(ROOT / relative) == expected, relative
    cfg = config_for([])
    device = setup(cfg)
    manifest = pd.read_csv(PROCESSED / "manifest.csv")
    active = manifest[manifest.split != "excluded"]
    assert active.path.is_unique
    for k in ("group", "frame", "pixel_sha"):
        assert active.dropna(subset=k).groupby(k).split.nunique().max() == 1
    pv = active[active.dataset == "pvf"]
    original = manifest[(manifest.dataset == "pvf") & (manifest.official == "test")]
    assert set(original.path) == set(pv.loc[pv.split == "test", "path"])
    assert set(original.frame).isdisjoint(pv.loc[pv.split != "test", "frame"])
    frame = pd.read_csv(STATS / "pvf_frame_evidence.csv")
    removed = manifest[manifest.reason == "corroborated source frame in official test"]
    assert set(removed.frame) == set(frame.loc[frame.confirmed, "frame"])
    report = {}
    for name, (source, target) in cfg["experiments"].items():
        record = RESULTS / f"{name}_evaluation.json"
        if not record.exists():
            continue
        result = read_json(record)
        state = torch.load(
            ROOT / f"checkpoints/{source}.pth", map_location="cpu", weights_only=True
        )
        assert state["source"] == source and state["lock"] == result["lock"] == sha(
            LOCK
        )
        assert result["checkpoint"] == sha(ROOT / f"checkpoints/{source}.pth")
        source_name = "ism" if source == "ism_ft" else source
        training = read_json(RESULTS / f"{source}_training.json")
        assert training["input_manifests"] == [
            f"{source_name}_train.csv",
            f"{source_name}_val.csv",
        ]
        history = pd.read_csv(RESULTS / f"{source}_history.csv")
        assert state["epoch"] == history.loc[history.val_macro_f1.idxmax(), "epoch"]
        rows = pd.read_csv(RESULTS / f"{name}_predictions.csv")
        test = pd.read_csv(PROCESSED / f"{target}_test.csv")
        assert rows.path.equals(test.path) and rows.label.equals(test.label)
        reference = build(pretrained=True)
        if source == "ism_ft":
            reference.load_state_dict(
                torch.load(
                    ROOT / "checkpoints/ism.pth", map_location="cpu", weights_only=True
                )["model"]
            )
        changed = [
            k
            for k, v in reference.state_dict().items()
            if not torch.equal(v, state["model"][k])
        ]
        assert {"fc.weight", "fc.bias"}.issubset(changed)
        assert all(
            k.startswith("fc.") or (source == "ism_ft" and k.startswith("layer4."))
            for k in changed
        )
        assert not any("running_" in k or "num_batches_tracked" in k for k in changed)
        reference.load_state_dict(state["model"])
        reference.to(device).eval()
        x, _ = next(iter(loader(test.head(cfg["batch"]), cfg)))
        with torch.no_grad():
            logits = reference(x.to(device))
        expected = rows.head(len(x))
        assert np.array_equal(logits.argmax(1).cpu().numpy(), expected.prediction)
        np.testing.assert_allclose(
            logits.softmax(1)[:, 1].cpu().numpy(),
            expected.anomaly_probability,
            rtol=1e-5,
            atol=1e-6,
        )
        check = {}
        for method in ("model", "majority"):
            score = (
                rows.anomaly_probability.to_numpy()
                if method == "model"
                else np.full(len(rows), training["majority"])
            )
            pred = rows.prediction.to_numpy() if method == "model" else score
            y = test.label.to_numpy()
            tn, fp, fn, tp = np.bincount((2 * y + pred).astype(int), minlength=4)

            def div(a: float, b: float) -> float:
                return a / b if b else 0.0

            neg, pos = sum(y == 0), sum(y == 1)
            auroc = (rankdata(score)[y == 1].sum() - pos * (pos + 1) / 2) / (neg * pos)
            numeric = dict(
                accuracy=(tn + tp) / len(y),
                balanced_accuracy=(tn / neg + tp / pos) / 2,
                precision=div(tp, tp + fp),
                recall=tp / pos,
                macro_f1=(div(2 * tn, 2 * tn + fp + fn) + div(2 * tp, 2 * tp + fp + fn))
                / 2,
                auroc=auroc,
                tn=tn,
                fp=fp,
                fn=fn,
                tp=tp,
                n=len(y),
            )
            for k, v in numeric.items():
                np.testing.assert_allclose(v, result[method][k], rtol=1e-10, atol=1e-12)
            check[method] = True
        report[name] = dict(
            checkpoint=result["checkpoint"],
            reload_predictions=len(x),
            source_selection_verified=True,
            frozen_parameters_verified=True,
            metrics_recomputed=check,
        )
    for a, b in (("A", "B"), ("C", "D"), ("FT_A", "FT_B")):
        if a in report and b in report:
            assert report[a]["checkpoint"] == report[b]["checkpoint"]
    save_json(
        RESULTS / "verification.json",
        dict(
            protocol_sha256=sha(LOCK),
            splits_disjoint=True,
            pvf_official_test_preserved=True,
            runs=report,
        ),
    )
    print("Verified", ", ".join(report), flush=True)


if __name__ == "__main__":
    verify()
