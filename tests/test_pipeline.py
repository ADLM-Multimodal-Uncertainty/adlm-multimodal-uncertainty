"""`python -m src.train experiment=...` end to end on synthetic data, as scripts/local/run.sh."""

import json
import subprocess
import sys

import pandas as pd
import pytest
from omegaconf import OmegaConf

from src import CLASSES
from src.data.dataset import _resolve_runtime_data_paths

from .conftest import REPO


@pytest.mark.parametrize("experiment", ["baseline_multimodal", "baseline_image_only"])
def test_experiment_trains_and_evaluates(experiment, synthetic_root, tmp_path):
    epochs = 2
    result = subprocess.run(
        [
            sys.executable, "-m", "src.train",
            f"experiment={experiment}",
            f"data.root={synthetic_root}",
            f"output_root={tmp_path / 'outputs'}",
            "data.image_size=32",
            f"train.epochs={epochs}",
            "train.batch_size=16",
            "model.image_encoder.pretrained=false",
            "model.image_encoder.freeze=false",
            "~ensemble",
            "device=cpu",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    run_dir = tmp_path / "outputs" / "runs" / experiment / "fold_0"
    cfg = OmegaConf.load(run_dir / "config.yaml")
    assert (cfg.model.get("tabular_encoder") is None) == (experiment == "baseline_image_only")
    assert (run_dir / "best.pt").exists()
    assert (run_dir / "curves.png").stat().st_size > 0
    assert (run_dir / "confusion_matrix.png").stat().st_size > 0
    history = pd.read_csv(run_dir / "history.csv")
    assert len(history) == epochs
    expected = ("train_loss", "val_loss", "val_nll", "val_brier", "train_macro_f1", "val_macro_f1")
    for column in expected:
        assert history[column].notna().all(), column
    assert (run_dir / "val_predictions.csv").exists()
    assert (run_dir / "val_metrics.json").exists()

    metrics = json.loads((run_dir / "test_metrics.json").read_text())
    predictions = pd.read_csv(run_dir / "test_predictions.csv")
    assert len(predictions) == metrics["n_images"] > 0
    probs = predictions[[f"p_{c}" for c in CLASSES]].to_numpy()
    assert abs(probs.sum(axis=1) - 1).max() < 1e-4
    assert 0.0 <= metrics["macro_f1"] <= 1.0


@pytest.mark.parametrize("mode", ["multimodal", "image_only"])
@pytest.mark.parametrize("n_folds", [2, 5])
def test_five_fold_multirun(mode, n_folds, synthetic_root, tmp_path):
    df = pd.read_csv(synthetic_root / "metadata.csv")
    # Patient suffix indexes are balanced within each synthetic diagnosis.
    assignment = df[["img_id", "patient_id"]].copy()
    assignment["fold"] = assignment["patient_id"].str[-2:].astype(int) % 5
    csv_path = tmp_path / "folds.csv"
    assignment.to_csv(csv_path, index=False)
    experiment = "baseline_multimodal" if mode == "multimodal" else "baseline_image_only"
    result = subprocess.run(
        [
            sys.executable, "-m", "src.train", "-m",
            f"experiment={experiment}",
            "tag=_pipeline",
            "~ensemble",
            "train.weighted_loss=false",
            f"split.n_folds={n_folds}",
            *([f"split.csv={csv_path}"] if n_folds == 5 else []),
            f"data.root={synthetic_root}", f"output_root={tmp_path / 'outputs'}",
            "data.image_size=32", "data.subset=6", "train.epochs=1",
            "train.batch_size=6", "model.image_encoder.pretrained=false",
            "model.image_encoder.freeze=false", "device=cpu",
        ],
        cwd=REPO, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    tested = []
    for fold in range(n_folds):
        run_dir = tmp_path / "outputs" / "runs" / f"{experiment}_pipeline" / f"fold_{fold}"
        cfg = OmegaConf.load(run_dir / "config.yaml")
        assert cfg.fold == fold
        assert cfg.split.n_folds == n_folds
        assert (cfg.model.get("tabular_encoder") is None) == (mode == "image_only")
        assert (run_dir / "best.pt").exists()
        predictions = pd.read_csv(run_dir / "test_predictions.csv")
        tested.append(set(predictions["patient_id"]))
    for i, patients in enumerate(tested):
        assert all(not patients.intersection(other) for other in tested[i + 1:])


def test_staged_data_root_is_used_and_a_broken_stage_is_an_error(tmp_path, monkeypatch):
    canonical = tmp_path / "canonical"
    (canonical / "images").mkdir(parents=True)
    (canonical / "metadata.csv").write_text("img_id\n")
    cfg = OmegaConf.create(
        {
            "metadata_csv": str(canonical / "metadata.csv"),
            "image_dir": str(canonical / "images"),
        }
    )

    monkeypatch.delenv("ADLM_LOCAL_DATA_ROOT", raising=False)
    assert _resolve_runtime_data_paths(cfg) == (canonical / "metadata.csv", canonical / "images")

    staged = tmp_path / "staged"
    (staged / "images").mkdir(parents=True)
    (staged / "metadata.csv").write_text("img_id\n")
    monkeypatch.setenv("ADLM_LOCAL_DATA_ROOT", str(staged))
    assert _resolve_runtime_data_paths(cfg) == (staged / "metadata.csv", staged / "images")

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "metadata.csv").symlink_to("../missing.csv")
    (broken / "images").symlink_to("../missing-images")
    monkeypatch.setenv("ADLM_LOCAL_DATA_ROOT", str(broken))
    with pytest.raises(FileNotFoundError, match="ADLM_LOCAL_DATA_ROOT"):
        _resolve_runtime_data_paths(cfg)
