"""Grid size, cluster submission policy, and tuning tables."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from src import CLASSES
from src.tuning.analyze import analyze_study
from src.tuning.collect import collect_runs
from src.tuning.effects import factor_effect_lines, is_full_factorial
from src.tuning.figures import Metric, plot_interaction_heatmaps
from src.tuning.grid import expand_grid, load_sweep, submission_order, write_plan
from src.tuning.remaining import remaining_pairs
from src.tuning.schema import augmentation_name, scheduler_name
from src.tuning.selection import apply_selection
from src.tuning.submit import classify_job, parse_jobs, poll
from tests.conftest import REPO

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
NOW = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)
SWEEP = load_sweep(REPO / "configs" / "sweep" / "hyperparameter_tuning.yaml")


def _trials():
    return submission_order(expand_grid(SWEEP))


def _stamp(minutes_ago: int = 0) -> str:
    return (NOW - timedelta(minutes=minutes_ago)).isoformat()


def _jobs(*rows: tuple[str, str, str]) -> str:
    return "".join(f"{group}\t{job_id}\t{name}\t{_stamp()}\n" for group, job_id, name in rows)


def test_grid_is_108_combinations_on_one_member_and_one_fold():
    trials = expand_grid(SWEEP)
    combinations = {trial.trial_id for trial in trials}
    assert len(combinations) == 108
    assert len(trials) == 216
    assert {trial.branch for trial in trials} == {"image_only", "multimodal"}
    image = {trial.trial_id: trial for trial in trials if trial.branch == "image_only"}
    multi = {trial.trial_id: trial for trial in trials if trial.branch == "multimodal"}
    for trial_id, image_trial in image.items():
        prefixes = ("experiment=", "name=")
        shared = [item for item in image_trial.overrides if not item.startswith(prefixes)]
        other = [item for item in multi[trial_id].overrides if not item.startswith(prefixes)]
        assert shared == other
        assert all(not item.startswith("fold=") for item in image_trial.overrides)
    assert len({trial.run_group for trial in trials}) == 216


def test_submission_starts_at_the_baseline_then_one_factor_slices():
    ordered = _trials()
    assert ordered[0].trial_id == "hp62_lr1e-4_p1_s0_b32_wd0.01"
    assert ordered[0].branch == "image_only"
    assert ordered[1].branch == "multimodal"
    assert ordered[0].distance_from_baseline == 0
    assert [trial.distance_from_baseline for trial in ordered[2:18]] == [1] * 16
    assert ordered[2].trial_id == "hp26_lr3e-5_p1_s0_b32_wd0.01"
    text = ordered[0].override_text
    assert "experiment=baseline_image_only" in text
    assert "train.optimizer.lr=0.0001" in text
    assert "train.class_weight_power=1" in text
    assert "train.loss.label_smoothing=0" in text
    assert "train.batch_size=32" in text
    assert "train.optimizer.weight_decay=0.01" in text
    assert "~ensemble" in text
    assert "split.n_folds=2" in text
    assert "data/augmentation=baseline" in text


def test_plan_round_trip_keeps_the_baseline_pair_first(tmp_path):
    path = write_plan(SWEEP, tmp_path)
    saved = pd.read_csv(path)
    assert saved.iloc[0]["run_group"] == "hp62_lr1e-4_p1_s0_b32_wd0.01_image_only"
    assert len(saved) == 216
    assert (tmp_path / "array_spec.txt").read_text().strip() == "0"
    assert (tmp_path / "run_groups.txt").read_text().splitlines()[0] == saved.iloc[0]["run_group"]


def _compose(overrides: list[str]):
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", overrides=overrides, return_hydra_config=True)
    HydraConfig.instance().set_config(cfg)
    return OmegaConf.masked_copy(cfg, [key for key in cfg if key != "hydra"])


@pytest.mark.parametrize("trial", _trials(), ids=lambda trial: trial.run_group)
def test_every_grid_command_composes(trial):
    cfg = _compose(list(trial.overrides))
    values = dict(item.split("=", 1) for item in trial.overrides if "=" in item)
    assert "~ensemble" in trial.overrides
    assert cfg.name == trial.run_group
    assert cfg.train.optimizer.lr == pytest.approx(float(values["train.optimizer.lr"]))
    assert cfg.train.class_weight_power == pytest.approx(float(values["train.class_weight_power"]))
    smoothing = float(values["train.loss.label_smoothing"])
    assert cfg.train.loss.label_smoothing == pytest.approx(smoothing)
    assert cfg.train.batch_size == int(values["train.batch_size"])
    decay = float(values["train.optimizer.weight_decay"])
    assert cfg.train.optimizer.weight_decay == pytest.approx(decay)
    assert cfg.split.n_folds == 2
    assert cfg.get("ensemble") is None
    assert cfg.data.augmentation.rotation_degrees == 15
    assert cfg.train.scheduler._target_.endswith("ReduceLROnPlateau")
    tabular = cfg.model.get("tabular_encoder")
    assert (tabular is None) is (trial.branch == "image_only")


@pytest.mark.parametrize(
    "name", ["none", "flips", "baseline", "crop_zoom", "mild_color", "combined"]
)
def test_augmentation_preset_round_trip(name):
    cfg = OmegaConf.load(REPO / "configs" / "data" / "augmentation" / f"{name}.yaml")
    assert augmentation_name(cfg) == name


@pytest.mark.parametrize(
    ("filename", "expected"),
    [("plateau", "plateau"), ("cosine", "cosine"), ("step", "step"), ("none", "none")],
)
def test_scheduler_target_round_trip(filename, expected):
    cfg = OmegaConf.load(REPO / "configs" / "train" / "scheduler" / f"{filename}.yaml")
    assert scheduler_name(cfg._target_) == expected


def test_idle_queue_submits_one_pair_and_a_full_queue_submits_nothing():
    trials = _trials()
    lines, result = poll(trials, "", "", "", NOW)
    submits = [line for line in lines if line.startswith("submit\t")]
    assert result == "submit"
    assert len(submits) == 2
    assert "hp62i" in submits[0] and "hp62m" in submits[1]
    busy = "10|RUNNING|master-queuesave\n11|PENDING|master-queuesave\n"
    lines, result = poll(trials, "", busy, "", NOW)
    assert result == "wait"
    assert not any(line.startswith("submit\t") for line in lines)
    one_slot = "10|RUNNING|master-queuesave\n"
    lines, result = poll(trials, "", one_slot, "", NOW)
    assert result == "wait"
    ignored = "10|RUNNING|master\n11|RUNNING|master\n"
    lines, result = poll(trials, "", ignored, "", NOW)
    assert result == "submit"


def test_a_failed_job_stops_the_queue_and_a_finished_pair_advances():
    trials = _trials()
    image, multi = _trials()[0], _trials()[1]
    failed = _jobs((image.run_group, "200", image.job_name))
    sacct = "200_0|FAILED\n200_1|CANCELLED by 100\n"
    lines, result = poll(trials, failed, "", sacct, NOW)
    assert result == "failed"
    assert any("failed" in line for line in lines)
    assert not any(line.startswith("submit\t") for line in lines)

    done_jobs = _jobs(
        (image.run_group, "200", image.job_name),
        (multi.run_group, "201", multi.job_name),
    )
    done_sacct = "200_0|COMPLETED\n200_1|COMPLETED\n201_0|COMPLETED\n201_1|COMPLETED\n"
    lines, result = poll(trials, done_jobs, "", done_sacct, NOW)
    submits = [line for line in lines if line.startswith("submit\t")]
    assert result == "submit"
    assert len(submits) == 2
    assert "hp26i" in submits[0]


def test_a_recent_job_is_kept_and_an_old_missing_job_stops_the_queue():
    image = _trials()[0]
    recent = f"{image.run_group}\t200\t{image.job_name}\t{_stamp(1)}\n"
    lines, result = poll(_trials(), recent, "", "", NOW)
    submits = [line for line in lines if line.startswith("submit\t")]
    assert result == "submit"
    assert submits
    assert all(image.run_group not in line for line in submits)
    assert not any("\tmissing\t" in line for line in lines)
    stale = f"{image.run_group}\t200\t{image.job_name}\t{_stamp(11)}\n"
    lines, result = poll(_trials(), stale, "", "", NOW)
    assert result == "failed"
    assert any(line.startswith("problem\t") and "\tmissing\t" in line for line in lines)
    job = parse_jobs(stale)[0]
    assert classify_job(job, {0: "CANCELLED by 100"}, None, NOW) == "failed"


def _write_run(root: Path, name: str, branch: str, lr: float, power: float, correct: bool) -> None:
    for fold in (0, 1):
        fold_dir = root / name / f"fold_{fold}"
        member = fold_dir / "members" / "seed_0"
        member.mkdir(parents=True)
        tabular = {"_target_": "mlp"} if branch == "multimodal" else None
        cfg = OmegaConf.create(
            {
                "data": {
                    "augmentation": {
                        "horizontal_flip": 0.5,
                        "vertical_flip": 0.5,
                        "rotation_degrees": 15,
                        "crop_scale": None,
                        "brightness": 0.0,
                        "contrast": 0.0,
                        "saturation": 0.0,
                        "hue": 0.0,
                    }
                },
                "model": {"tabular_encoder": tabular},
                "train": {
                    "batch_size": 32,
                    "class_weight_power": power,
                    "optimizer": {"lr": lr, "weight_decay": 0.01},
                    "loss": {"label_smoothing": 0.0},
                    "scheduler": {"_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau"},
                },
            }
        )
        OmegaConf.save(cfg, fold_dir / "config.yaml")
        label = 1
        probability = 1.0 if correct else 0.5
        probs = np.zeros(len(CLASSES))
        probs[label] = probability
        probs[0] = 1.0 - probability
        frame = pd.DataFrame(
            [
                {
                    "patient_id": f"{name}-{fold}",
                    "img_id": f"{name}-{fold}",
                    "diagnostic": CLASSES[label],
                    "predicted": CLASSES[label if correct else 0],
                    "total_uncertainty": 0.4,
                    "aleatoric_uncertainty": 0.25,
                    "epistemic_uncertainty": 0.15,
                    **{
                        f"p_{class_name}": float(probs[index])
                        for index, class_name in enumerate(CLASSES)
                    },
                }
            ]
        )
        frame.to_csv(fold_dir / "val_predictions.csv", index=False)
        (fold_dir / "val_metrics.json").write_text(
            '{"member_seeds": [0], "member_best_epochs": [2]}'
        )
        pd.DataFrame(
            [
                {
                    "epoch": 1,
                    "val_loss": 1.0,
                    "val_nll": 1.0,
                    "train_accuracy": 0.4,
                    "val_accuracy": 0.2,
                },
                {
                    "epoch": 2,
                    "val_loss": 0.4,
                    "val_nll": 0.3,
                    "train_accuracy": 0.9,
                    "val_accuracy": 0.6,
                },
            ]
        ).to_csv(member / "history.csv", index=False)


def test_collection_recomputes_pooled_metrics_and_the_selected_checkpoint(tmp_path):
    _write_run(tmp_path, "baseline_image_only", "image_only", 1e-4, 1.0, True)
    _write_run(tmp_path, "baseline_multimodal", "multimodal", 1e-4, 1.0, True)
    pooled, folds, per_class = collect_runs(tmp_path, "val")
    row = pooled.loc[pooled["run_group"] == "baseline_image_only"].iloc[0]
    assert row["label"] == "baseline"
    assert row["n_images"] == 2
    assert row["n_patients"] == 2
    assert row["accuracy_pct"] == pytest.approx(100.0)
    assert row["macro_f1_pct"] == pytest.approx(100.0)
    assert row["nll_nats"] == pytest.approx(0.0)
    assert row["mean_total_uncertainty_nats"] == pytest.approx(0.4)
    assert row["mean_aleatoric_uncertainty_nats"] == pytest.approx(0.25)
    assert row["mean_epistemic_uncertainty_nats"] == pytest.approx(0.15)
    assert row["selection_val_loss"] == pytest.approx(0.4)
    assert row["fit_gap_pp"] == pytest.approx(30.0)
    assert len(folds) == 4
    assert per_class.loc[per_class["diagnosis"] == "BCC", "f1_pct"].iloc[0] == pytest.approx(100.0)


def test_conditional_effects_do_not_average_unrelated_changes():
    rows = []
    for branch in ("image_only", "multimodal"):
        for label, lr, power, score in (
            ("baseline", 1e-4, 1.0, 100.0),
            ("lr=3e-5", 3e-5, 1.0, 40.0),
            ("power=0.5", 1e-4, 0.5, 70.0),
        ):
            rows.append(
                {
                    "branch": branch,
                    "label": label,
                    "run_group": f"{label}_{branch}",
                    "lr": lr,
                    "class_weight_power": power,
                    "label_smoothing": 0.0,
                    "weight_decay": 0.01,
                    "batch_size": 32,
                    "scheduler": "plateau",
                    "augmentation": "baseline",
                    "macro_f1_pct": score,
                }
            )
    frame = pd.DataFrame(rows)
    lines, factorial = factor_effect_lines(frame, ["macro_f1_pct"])
    assert not factorial
    learning_rate = lines.loc[
        (lines["factor"] == "lr") & (lines["branch"] == "image_only")
    ].set_index("level")["value"]
    assert learning_rate["1e-4"] == pytest.approx(100.0)
    assert learning_rate["3e-5"] == pytest.approx(40.0)
    power = lines.loc[
        (lines["factor"] == "class_weight_power") & (lines["branch"] == "multimodal")
    ].set_index("level")["value"]
    assert power["1"] == pytest.approx(100.0)
    assert power["0.5"] == pytest.approx(70.0)


def test_factorial_marginal_mean_averages_the_other_factor():
    rows = []
    for branch in ("image_only", "multimodal"):
        for lr, power in ((1e-4, 1.0), (1e-4, 0.5), (3e-4, 1.0), (3e-4, 0.5)):
            rows.append(
                {
                    "branch": branch,
                    "label": f"{lr}-{power}",
                    "run_group": f"{branch}-{lr}-{power}",
                    "lr": lr,
                    "class_weight_power": power,
                    "label_smoothing": 0.0,
                    "weight_decay": 0.01,
                    "batch_size": 32,
                    "scheduler": "plateau",
                    "augmentation": "baseline",
                    "macro_f1_pct": 100.0
                    + (10.0 if lr == 3e-4 else 0.0)
                    + (5.0 if power == 0.5 else 0.0),
                }
            )
    frame = pd.DataFrame(rows)
    assert is_full_factorial(frame, ["lr", "class_weight_power"])
    lines, factorial = factor_effect_lines(frame, ["macro_f1_pct"])
    assert factorial
    means = lines.loc[(lines["factor"] == "lr") & (lines["branch"] == "image_only")].set_index(
        "level"
    )["value"]
    assert means["1e-4"] == pytest.approx(102.5)
    assert means["3e-4"] == pytest.approx(112.5)


def test_analyze_writes_the_one_factor_figures_and_skips_empty_interactions(tmp_path):
    runs = tmp_path / "runs"
    _write_run(runs, "baseline_image_only", "image_only", 1e-4, 1.0, True)
    _write_run(runs, "baseline_multimodal", "multimodal", 1e-4, 1.0, True)
    _write_run(runs, "lr_3e-5_image_only", "image_only", 3e-5, 1.0, False)
    _write_run(runs, "lr_3e-5_multimodal", "multimodal", 3e-5, 1.0, False)
    study = analyze_study(runs, tmp_path / "study", "val")
    for name in (
        "factor_effects_classification.png",
        "factor_effects_uncertainty.png",
        "delta_classification.png",
        "modality_shift.png",
        "per_class_f1.png",
        "per_class_f1_change.png",
        "fit_gap.png",
        "uncertainty_breakdown.png",
        "tradeoffs.png",
    ):
        assert (study / "figures" / name).read_bytes().startswith(PNG_MAGIC)
    assert not (study / "figures" / "interaction_macro_f1_pct.png").exists()
    text = (study / "summary.txt").read_text()
    assert "not a full factorial" in text
    deltas = pd.read_csv(study / "tables" / "delta_from_baseline.csv")
    change = deltas.loc[
        (deltas["label"] == "lr=3e-5")
        & (deltas["branch"] == "image_only")
        & (deltas["metric"] == "macro_f1_pct"),
        "delta",
    ].iloc[0]
    assert change == pytest.approx(-100.0)


def _recipe(**overrides):
    row = {
        "label": "baseline",
        "lr": 1e-4,
        "class_weight_power": 1.0,
        "label_smoothing": 0.0,
        "weight_decay": 0.01,
        "batch_size": 32,
        "scheduler": "plateau",
        "augmentation": "baseline",
        "macro_f1_image_pct": 60.0,
        "macro_f1_multimodal_pct": 62.0,
        "nll_image_nats": 1.0,
        "nll_multimodal_nats": 0.9,
        "accuracy_image_pct": 70.0,
        "accuracy_multimodal_pct": 71.0,
    }
    row.update(overrides)
    row["score_pct"] = min(row["macro_f1_image_pct"], row["macro_f1_multimodal_pct"])
    row["mean_nll_nats"] = (row["nll_image_nats"] + row["nll_multimodal_nats"]) / 2.0
    return row


def test_selection_requires_both_branches_and_can_keep_smoother_nll():
    scores = pd.DataFrame(
        [
            _recipe(),
            _recipe(
                label="one branch only",
                lr=3e-4,
                macro_f1_image_pct=70.0,
                macro_f1_multimodal_pct=63.0,
            ),
            _recipe(
                label="both branches",
                class_weight_power=0.5,
                macro_f1_image_pct=63.0,
                macro_f1_multimodal_pct=65.0,
                nll_image_nats=0.8,
                nll_multimodal_nats=0.7,
            ),
            _recipe(
                label="smooth=0.1",
                label_smoothing=0.1,
                weight_decay=0.1,
                macro_f1_image_pct=62.5,
                macro_f1_multimodal_pct=64.5,
                nll_image_nats=0.5,
                nll_multimodal_nats=0.4,
            ),
        ]
    )
    chosen = apply_selection(scores)
    assert not bool(chosen.loc[chosen["label"] == "one branch only", "passes_margin"].iloc[0])
    assert chosen.loc[chosen["selected"], "label"].iloc[0] == "smooth=0.1"
    assert set(chosen.loc[chosen["shortlist"], "label"]) >= {
        "baseline",
        "both branches",
        "smooth=0.1",
    }


def test_remaining_pairs_drop_a_trial_when_either_branch_was_submitted():
    trials = expand_grid(SWEEP)
    baseline = "hp62_lr1e-4_p1_s0_b32_wd0.01_image_only"
    pairs = remaining_pairs(trials, {baseline})
    assert len(pairs) == 107
    assert all(image.trial_id != "hp62_lr1e-4_p1_s0_b32_wd0.01" for image, _ in pairs)


def test_heatmap_is_written_when_the_cross_is_incomplete(tmp_path):
    rows = []
    for branch in ("image_only", "multimodal"):
        for lr, power in ((1e-4, 1.0), (3e-4, 1.0), (1e-4, 0.5)):
            rows.append(
                {
                    "branch": branch,
                    "label": f"{lr}-{power}",
                    "lr": lr,
                    "class_weight_power": power,
                    "label_smoothing": 0.0,
                    "weight_decay": 0.01,
                    "batch_size": 32,
                    "scheduler": "plateau",
                    "augmentation": "baseline",
                    "macro_f1_pct": 60.0,
                }
            )
    paths = plot_interaction_heatmaps(
        pd.DataFrame(rows), Metric("macro_f1_pct", "Macro-F1 (%)"), tmp_path
    )
    assert len(paths) == 1
    assert paths[0].name == "heatmap_macro_f1_pct_lr_by_class_weight_power.png"
    assert paths[0].read_bytes().startswith(PNG_MAGIC)


def test_finished_baseline_matches_the_validation_report():
    runs = REPO / "outputs" / "runs"
    predictions = runs / "baseline_image_only" / "fold_0" / "val_predictions.csv"
    if not predictions.exists():
        pytest.skip("finished cluster runs are not in this checkout")
    pooled, _, _ = collect_runs(runs, "val")
    image = pooled.loc[pooled["run_group"] == "baseline_image_only"].iloc[0]
    multimodal = pooled.loc[pooled["run_group"] == "baseline_multimodal"].iloc[0]
    assert image["label"] == "baseline"
    assert image["n_images"] == 463
    assert image["macro_f1_pct"] == pytest.approx(65.4076409831592)
    assert image["mean_epistemic_uncertainty_nats"] == pytest.approx(0.10572790682684828)
    assert multimodal["macro_f1_pct"] == pytest.approx(67.0794584907488)
    assert multimodal["mean_epistemic_uncertainty_nats"] == pytest.approx(0.08729020475349454)
    assert set(pooled["label"]) == {
        "baseline",
        "power=0.5",
        "lr=3e-5",
        "cosine",
        "crop_zoom",
        "mild_color",
        "flips",
    }
