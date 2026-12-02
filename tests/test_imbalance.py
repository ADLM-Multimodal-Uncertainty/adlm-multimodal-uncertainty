"""Imbalance handling beyond class weights: focal loss and the class-balanced sampler."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from torch import nn

from src.losses import FocalLoss
from src.train import balanced_sampler

from .conftest import REPO

PRESETS = ["focal_multimodal", "focal_image_only", "sampler_multimodal", "sampler_image_only"]


def _compose(overrides):
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", overrides=overrides, return_hydra_config=True)
    HydraConfig.instance().set_config(cfg)
    return OmegaConf.masked_copy(cfg, [key for key in cfg if key != "hydra"])


@pytest.mark.parametrize("weighted", [False, True])
def test_focal_loss_with_gamma_zero_is_cross_entropy(weighted):
    torch.manual_seed(0)
    logits, target = torch.randn(32, 6), torch.randint(0, 6, (32,))
    weight = torch.rand(6) + 0.1 if weighted else None
    expected = nn.CrossEntropyLoss(weight=weight)(logits, target)
    assert FocalLoss(gamma=0, weight=weight)(logits, target) == pytest.approx(expected.item())


def test_focal_loss_down_weights_easy_examples():
    target = torch.tensor([0])
    easy, hard = torch.tensor([[5.0, 0, 0, 0, 0, 0]]), torch.tensor([[0.5, 0, 0, 0, 0, 0]])
    ce, focal = nn.CrossEntropyLoss(), FocalLoss(gamma=2)
    assert focal(easy, target) / ce(easy, target) < focal(hard, target) / ce(hard, target) < 1


def test_focal_loss_rejects_invalid_settings():
    with pytest.raises(ValueError):
        FocalLoss(gamma=-1)
    with pytest.raises(ValueError):
        FocalLoss(label_smoothing=0.1)


def test_balanced_sampler_draws_classes_equally_often():
    labels = np.array([0] * 900 + [1] * 90 + [2] * 9 + [3, 4, 5])
    drawn = labels[list(balanced_sampler(labels, seed=0))]
    assert len(drawn) == len(labels)
    np.testing.assert_allclose(np.bincount(drawn, minlength=6) / len(drawn), 1 / 6, atol=0.04)
    assert list(balanced_sampler(labels, seed=0)) == list(balanced_sampler(labels, seed=0))
    assert list(balanced_sampler(labels, seed=0)) != list(balanced_sampler(labels, seed=1))
    with pytest.raises(ValueError, match="MEL"):
        balanced_sampler(np.array([0, 1, 3, 4, 5]), seed=0)


@pytest.mark.parametrize("preset", PRESETS)
def test_presets_change_only_the_imbalance_handling(preset):
    cfg = _compose([f"experiment={preset}"])
    base = _compose([f"experiment=baseline_{preset.split('_', 1)[1]}"])
    assert cfg.name == preset
    assert cfg.train.class_weight_power == 0.0
    if preset.startswith("focal"):
        assert cfg.train.loss._target_ == "src.losses.FocalLoss"
        assert cfg.train.loss.gamma == 2.0
        assert cfg.train.balanced_sampler is False
    else:
        assert cfg.train.loss._target_ == "torch.nn.CrossEntropyLoss"
        assert cfg.train.balanced_sampler is True
    # Everything else stays at the baseline recipe.
    for key in ("epochs", "batch_size", "monitor", "early_stopping_patience", "optimizer"):
        assert cfg.train[key] == base.train[key], key
    assert cfg.model == base.model and cfg.split == base.split and cfg.data == base.data
    assert cfg.ensemble == base.ensemble


def test_baseline_keeps_plain_shuffling():
    assert _compose(["experiment=baseline_multimodal"]).train.balanced_sampler is False


@pytest.mark.parametrize("preset", ["focal_multimodal", "sampler_image_only"])
def test_imbalance_presets_train_and_evaluate(preset, synthetic_root, tmp_path):
    result = subprocess.run(
        [
            sys.executable, "-m", "src.train",
            f"experiment={preset}",
            f"data.root={synthetic_root}",
            f"output_root={tmp_path / 'outputs'}",
            "data.image_size=32",
            "train.epochs=1",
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
    run_dir = tmp_path / "outputs" / "runs" / preset / "fold_0"
    saved = OmegaConf.load(run_dir / "config.yaml")
    assert saved.train.class_weight_power == 0.0
    history = pd.read_csv(run_dir / "history.csv")
    assert len(history) == 1 and np.isfinite(history.train_loss).all()
    assert (run_dir / "val_predictions.csv").exists()
    assert (run_dir / "test_predictions.csv").exists()
