import builtins
import hashlib
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from scripts.dino_dispatch import rank_command, read_manifest
from src.common import ROOT, read_json, save_json, sha
from src.datasets import PreprocessConfig, read_split
from src.datasets import pv_dataset
from src.evaluation.dino import predict, summarize, summarize_repeats
from src.models import dinov2
from src.training import dino
from src.training.dino_data import FrozenCrops


class TinyBackbone(nn.Sequential):
    num_features = 6

    def __init__(self):
        super().__init__(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 6), nn.Dropout(0.25))


@pytest.mark.parametrize("classes", [2, 5])
@pytest.mark.parametrize("frozen", [False, True])
def test_classifier_updates(classes, frozen):
    model = dinov2.DinoClassifier(TinyBackbone(), classes, frozen)
    old_head = model.head.weight.detach().clone()
    old_backbone = model.backbone[2].weight.detach().clone()
    model.eval().train()
    logits = model(torch.randn(4, 3, 14, 14))
    assert logits.shape == (4, classes) and logits.isfinite().all()
    assert model.backbone.training == (not frozen)
    logits.square().mean().backward()
    assert (model.backbone[2].weight.grad is None) == frozen
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    assert not torch.equal(model.head.weight, old_head)
    assert torch.equal(model.backbone[2].weight, old_backbone) == frozen


def test_timm_cls_and_position_grid():
    torch.set_num_threads(2)
    model = dinov2.architecture(224).eval()
    assert model.pos_embed.shape == (1, 257, 384)
    with torch.no_grad():
        features = model(torch.zeros(1, 3, 224, 224))
    assert features.shape == (1, 384) and features.isfinite().all()


def test_actual_vit_supcon_backward():
    from src.training.supcon import projection_head, supervised_contrastive_loss

    torch.manual_seed(42)
    torch.set_num_threads(2)
    backbone = dinov2.architecture(28)
    head = projection_head(backbone.num_features, 16)
    # Three crops, two synthetic views per crop, four spatial patches per view.
    embeddings = head(backbone(torch.rand(6, 3, 28, 28))).reshape(3, 2, 16)
    loss = supervised_contrastive_loss(embeddings, torch.tensor([0, 0, 1]), 0.1)
    loss.backward()
    for grad in (backbone.patch_embed.proj.weight.grad, head[-1].weight.grad):
        assert grad is not None and grad.isfinite().all() and grad.abs().sum() > 0


def test_refuse_incorrect_weights(tmp_path):
    weights = tmp_path / "fake"
    weights.write_bytes(b"incorrect")
    with pytest.raises(ValueError, match="SHA-256"):
        dinov2.load_backbone(weights, 224)


def test_synthetic_position_resize_strict_loading(monkeypatch, tmp_path):
    # Exercise the real 518-to-224 loading path without a weight download.
    # Keep one original state in memory so an omitted tensor is detectable.
    path = tmp_path / "synthetic"
    path.write_bytes(b"synthetic position resize fixture")
    reference = dinov2.architecture(518).state_dict()
    monkeypatch.setattr(dinov2, "WEIGHTS_SHA256", sha(path))
    monkeypatch.setattr(dinov2, "load_file", lambda *a, **k: dict(reference))
    resized = dinov2.load_backbone(path, 224)
    assert torch.equal(reference["pos_embed"][:, :1], resized.pos_embed[:, :1])
    assert resized.pos_embed.shape == (1, 257, 384)
    assert torch.equal(reference["blocks.0.attn.qkv.weight"], resized.blocks[0].attn.qkv.weight)
    reference.pop("blocks.0.attn.qkv.weight")
    with pytest.raises(RuntimeError, match="Missing key"):
        dinov2.load_backbone(path, 224)


def test_pretrained_integration():
    path = os.environ.get("PV_WEIGHTS")
    if not path:
        pytest.skip("set PV_WEIGHTS to the official local checkpoint")
    from safetensors.torch import load_file

    weights = Path(path)
    original = load_file(str(weights))
    model = dinov2.load_backbone(weights, 224).eval()
    for name, value in model.state_dict().items():
        if name != "pos_embed":
            assert torch.equal(value, original[name]), name
    assert torch.equal(original["pos_embed"][:, :1], model.pos_embed[:, :1])
    assert model.pos_embed.shape == (1, 257, 384)
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 224, 224)).isfinite().all()


def test_combined_metadata_and_masks():
    prep = PreprocessConfig()
    for split, expected in (("train", 18538), ("val", 2305), ("test", 2556)):
        rows = FrozenCrops("combined", split, prep, "binary").rows
        assert len(rows) == expected and rows.sample_id.is_unique
        reference = pd.concat([read_split(d, split) for d in ("ism", "pvf")], ignore_index=True)
        pd.testing.assert_frame_equal(rows, reference)
    coarse = FrozenCrops("combined", "train", prep, "coarse").rows
    assert set(coarse.coarse) == set(range(5))
    with pytest.raises(ValueError):
        FrozenCrops("combined", "train", prep, "native_idx")


def test_dispatch_uniqueness_and_final_ranks(tmp_path):
    manifest = ROOT / "configs/dinov2/draft-runs.csv"
    rows = read_manifest(manifest, sha(manifest))
    commands = [rank_command(rows, off, rank, tmp_path, "config", "weights", "train")
                for off in (0, 8, 16, 24) for rank in range(8)]
    assert len({cmd[5] for cmd in commands if cmd}) == 27
    assert commands[-5:] == [None] * 5
    dup = tmp_path / "duplicate.csv"
    dup.write_text(manifest.read_text() + "\nism,probe,42,gray3\n")
    with pytest.raises(ValueError, match="duplicate"):
        read_manifest(dup, sha(dup))
    with pytest.raises(ValueError, match="hash"):
        read_manifest(manifest, "0" * 64)


def forbid_test_reads(original):
    def checked(path, *args, **kwargs):
        if isinstance(path, (str, Path)):
            name = Path(path).name
            assert name != "manifest.csv" and not name.endswith("_test.csv"), name
        return original(path, *args, **kwargs)
    return checked


@pytest.fixture
def mini_experiment(monkeypatch):
    # Keep real metadata, shared preprocessing, optimizer, loss, I/O and selection.
    # Only the decoded pixels, backbone and per-class study size are synthetic.
    monkeypatch.setattr(dinov2, "architecture", lambda size: TinyBackbone())
    monkeypatch.setattr(dinov2, "load_backbone", lambda path, size: TinyBackbone())
    def pixels(path, cfg):
        seed = int.from_bytes(hashlib.sha256(str(path).encode()).digest()[:8], "big")
        return np.random.default_rng(seed).integers(256, size=(3, cfg.size, cfg.size), dtype=np.uint8)
    monkeypatch.setattr(pv_dataset, "load_image", pixels)
    monkeypatch.setattr(dino, "FrozenCrops", lambda source, split, prep, label, limit=None:
                        FrozenCrops(source, split, prep, label, 2))
    settings = read_json(ROOT / "configs/dinov2/draft.json")
    settings.update(epochs=1, head_epochs=1, batch_size=4)
    settings["preprocess"]["size"] = 28
    return settings


@pytest.mark.parametrize("method,source", [("probe", "ism"), ("finetune", "pvf"), ("supcon", "combined")])
def test_training_isolation_reload_and_cells(tmp_path, monkeypatch, mini_experiment, method, source):
    output = tmp_path / "run"
    if source == "combined":
        mini_experiment["sampling"] = "balanced"
    with monkeypatch.context() as guards:
        guards.setattr(builtins, "open", forbid_test_reads(builtins.open))
        guards.setattr(io, "open", forbid_test_reads(io.open))
        dino.train(mini_experiment, source, method, 42, Path("synthetic"), output)
    model, cfg, record = dino.reload_run(output, torch.device("cpu"))
    assert all(not name.endswith("_test.csv") for name in record["files"])
    prep = PreprocessConfig.from_dict(cfg["preprocess"])
    val = FrozenCrops(source, "val", prep, "binary", 2)
    first = predict(model, val, prep, 4, 0, torch.device("cpu"))
    pd.testing.assert_frame_equal(first, predict(model, val, prep, 4, 0, torch.device("cpu")))
    stored = pd.read_csv(output / "validation.csv")
    assert stored.sampling.unique().tolist() == [cfg["sampling"]]
    assert stored.checkpoint_sha256.unique().tolist() == [record["checkpoint_sha256"]]
    assert stored.config_sha256.unique().tolist() == [record["config_sha256"]]
    assert first.sample_id.tolist() == stored.sample_id.tolist()
    np.testing.assert_allclose(first.prob_1, stored.prob_1, rtol=1e-6)
    if method == "supcon":
        history = read_json(output / "history.json")
        assert [x["stage"] for x in history] == ["representation", "classification"]
        assert [x["views"] for x in history] == [2 * len(val), len(val)]
    dino.evaluate(output)
    directory = output / "evaluation"
    report = read_json(directory / "metrics.json")
    assert set(report["cells"]) == set({"ism": "AB", "pvf": "CD", "combined": "EFG"}[source])
    for cell in report["cells"]:
        exported = pd.read_csv(directory / f"{cell}_predictions.csv")
        assert exported.method.unique().tolist() == [method]
        assert exported.training_source.unique().tolist() == [source]
        assert exported.config_sha256.unique().tolist() == [record["config_sha256"]]
        assert exported.checkpoint_sha256.unique().tolist() == [record["checkpoint_sha256"]]
    if source == "combined":
        pooled = pd.concat([pd.read_csv(directory / f"{c}_predictions.csv") for c in "EF"], ignore_index=True)
        pd.testing.assert_frame_equal(pooled, pd.read_csv(directory / "G_predictions.csv"))
        assert pooled.sample_id.is_unique and summarize(pooled, record["classes"]) == report["cells"]["G"]
    with pytest.raises(FileExistsError):
        dino.evaluate(output)
    with (output / "best.pt").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="fingerprint"):
        dino.reload_run(output, torch.device("cpu"))


def test_smoke_is_bounded_and_excludes_test(tmp_path, mini_experiment):
    output = tmp_path / "smoke"
    dino.train(mini_experiment, "combined", "probe", 43, Path("synthetic"), output, smoke=True)
    record = read_json(output / "run.json")
    assert record["train_count"] == record["validation_count"] == 8
    assert record["smoke_validation_replay"] is True
    with pytest.raises(ValueError, match="Smoke"):
        dino.evaluate(output)


def test_batch_profile_uses_configured_batch(tmp_path, monkeypatch, mini_experiment):
    monkeypatch.setattr(dino, "FrozenCrops", FrozenCrops)
    mini_experiment["batch_size"] = 6
    output = tmp_path / "profile"
    dino.train(mini_experiment, "combined", "supcon", 42, Path("synthetic"), output,
               smoke=True, profile=True)
    assert read_json(output / "config.json")["batch_size"] == 6
    assert read_json(output / "run.json")["train_count"] == 24
    rep, head = read_json(output / "history.json")
    assert rep["views"] == 48 and head["views"] == 24
    assert rep["training_seconds"] > 0 and rep["crops_per_second"] > 0
    with pytest.raises(ValueError, match="Smoke"):
        dino.evaluate(output)


def test_multiclass_absent_classes_and_selection_tie(tmp_path, monkeypatch, mini_experiment):
    from src.datasets.labels import COARSE_NAMES

    table = pd.DataFrame(dict(y_true=[0, 1], y_pred=[0, 1]))
    for i in range(5):
        table[f"prob_{i}"] = (table.y_true == i).astype(float)
    report = summarize(table, COARSE_NAMES)
    assert report["auroc"] is None and report["auroc_ovr"]["damage"] is None
    assert report["balanced_accuracy"] == 1 and report["macro_f1"] == pytest.approx(0.4)
    settings = dict(mini_experiment, label="coarse", epochs=2, optimizer="sgd", scheduler="cosine")
    monkeypatch.setattr(dino, "summarize", lambda *args: {"macro_f1": 0.5})
    dino.train(settings, "ism", "finetune", 42, Path("synthetic"), tmp_path / "five")
    record = read_json(tmp_path / "five/run.json")
    assert record["best_epoch"] == 1 and record["classes"] == list(COARSE_NAMES)


@pytest.mark.parametrize("label", ["binary", "coarse"])
def test_paired_seed_summary(tmp_path, mini_experiment, label):
    runs = [tmp_path / str(seed) for seed in (42, 43)]
    for seed, run in zip((42, 43), runs):
        dino.train(dict(mini_experiment, label=label), "ism", "probe", seed, Path("synthetic"), run)
        dino.evaluate(run)
    result = summarize_repeats(runs)
    gaps = [s["A/macro_f1"] - s["B/macro_f1"] for s in result["per_seed"].values()]
    summary = result["summary"]["within_minus_cross_macro_f1"]
    assert summary["n"] == 2 and summary["sd"] == pytest.approx(np.std(gaps, ddof=1))
    if label == "coarse":
        for metric, field in (("cell_recall", "recall_by_class"), ("cell_auroc_ovr", "auroc_ovr")):
            values = [read_json(p / "evaluation/metrics.json")["cells"]["B"][field]["cell"] for p in runs]
            combined = result["summary"][f"B/{metric}"]
            assert combined["mean"] == pytest.approx(np.mean(values))
            assert combined["sd"] == pytest.approx(np.std(values, ddof=1))
    with pytest.raises(ValueError, match="distinct seeds"):
        summarize_repeats([runs[0], runs[0]])
    path = runs[1] / "evaluation/metrics.json"
    receipt = read_json(path)
    receipt["environment"]["source_sha256"]["src/evaluation/dino.py"] = "0" * 64
    save_json(path, receipt)
    with pytest.raises(ValueError, match="source code"):
        summarize_repeats(runs)


def test_campaign_report_checks_predictions_before_publication(tmp_path, monkeypatch, mini_experiment):
    from scripts import dino_report

    config = tmp_path / "settings.json"
    save_json(config, mini_experiment)
    manifest = tmp_path / "rows.csv"
    manifest.write_text("source,method,seed,colour\n" + "".join(
        f"combined,probe,{seed},gray3\n" for seed in (42, 43, 44)), encoding="utf-8")
    monkeypatch.setattr(dino_report, "read_source", lambda target, split:
                        FrozenCrops(target, split, PreprocessConfig(), "binary", 2).rows)
    for seed in (42, 43, 44):
        run = tmp_path / sha(config) / f"combined-probe-{seed}-gray3"
        dino.train(mini_experiment, "combined", "probe", seed, Path("synthetic"), run)
        dino.evaluate(run)
    destination = tmp_path / "report"
    dino_report.report(manifest, config, tmp_path, destination)
    receipt = read_json(destination / "report.json")
    assert receipt["runs"] == 3 and receipt["cells"] == 9
    record = read_json(run / "run.json")
    assert receipt["provenance"]["pretrained_sha256"] == record["pretrained_sha256"]
    assert receipt["provenance"]["training_environment"] == record["environment"]
    assert receipt["split_sha256"] == {**record["files"], **read_json(run / "evaluation/metrics.json")["files"]}
    assert (destination / "macro_f1.png").stat().st_size > 1000
    assert pd.read_csv(destination / "summary.csv").n.eq(3).all()
    assert len(pd.read_csv(destination / "prediction_index.csv")) == 9
    predictions = destination / "predictions.csv.gz"
    assert sha(predictions) == receipt["predictions_sha256"]
    table = pd.read_csv(predictions)
    assert len(table) == 48 and set(table.cell) == {"E", "F", "G"}
    assert not table.duplicated(["seed", "cell", "sample_id"]).any()
    assert len(pd.read_csv(destination / "runs.csv")) == 3
    counts = pd.read_csv(destination / "confusion.csv")
    assert counts.filter(like="pred_").to_numpy().sum() == len(table)
    save_json(run / "run.json", {**record, "pretrained_sha256": "incorrect"})
    with pytest.raises(ValueError, match="campaign provenance"):
        dino_report.report(manifest, config, tmp_path, tmp_path / "mixed")
    save_json(run / "run.json", record)
    file = run / "evaluation/E_predictions.csv"
    rows = pd.read_csv(file, dtype={"frame": str}, keep_default_na=False)
    rows.loc[0, "sample_id"] = "wrong"
    rows.to_csv(file, index=False)
    with pytest.raises(ValueError, match="sample_id"):
        dino_report.report(manifest, config, tmp_path, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_source_validation_export_isolated_and_complete(tmp_path, monkeypatch, mini_experiment):
    from scripts import dino_validation

    run = tmp_path / "validation"
    monkeypatch.setattr(dino_validation, "read_source", lambda target, split:
                        FrozenCrops(target, split, PreprocessConfig(), "binary", 2).rows)
    monkeypatch.setattr(builtins, "open", forbid_test_reads(builtins.open))
    monkeypatch.setattr(io, "open", forbid_test_reads(io.open))
    dino.train(mini_experiment, "combined", "finetune", 42, Path("synthetic"), run)
    curve, domains, best = dino_validation.validation_tables(run)
    assert len(curve) == best == 1
    assert dict(zip(domains.domain, domains.n)) == {"ism": 4, "pvf": 4}
    save_json(run / "history.json", [])
    with pytest.raises(ValueError, match="Incomplete classifier"):
        dino_validation.validation_tables(run)
