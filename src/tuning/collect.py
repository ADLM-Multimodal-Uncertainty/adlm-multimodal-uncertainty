"""Read finished folds into one metrics table.

Pooled classification metrics are recomputed on the concatenated fold
predictions. Macro-F1 is not the mean of the fold scores. Selection loss and
the train/validation gap come from each member's history at the epoch that
early stopping kept.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src import CLASSES
from src.analysis.effects import class_scores, performance_row
from src.tuning.schema import (
    FACTOR_COLUMNS,
    augmentation_name,
    branch_name,
    display_label,
    same_level,
    scheduler_name,
)


def _factor_values(cfg) -> dict:
    augmentation = cfg.data.augmentation
    return {
        "lr": float(cfg.train.optimizer.lr),
        "class_weight_power": float(cfg.train.class_weight_power),
        "label_smoothing": float(cfg.train.loss.label_smoothing),
        "weight_decay": float(cfg.train.optimizer.weight_decay),
        "batch_size": int(cfg.train.batch_size),
        "scheduler": scheduler_name(str(cfg.train.scheduler._target_)),
        "augmentation": augmentation_name(augmentation),
    }


def _member_epochs(fold: Path, split: str) -> list[tuple[int, int]] | None:
    for name in (f"{split}_metrics.json", "val_metrics.json", "test_metrics.json"):
        path = fold / name
        if not path.exists():
            continue
        payload = json.loads(path.read_text())
        if "member_seeds" in payload and "member_best_epochs" in payload:
            return list(
                zip(payload["member_seeds"], payload["member_best_epochs"], strict=True)
            )
    return None


def _selection_stats(fold: Path, split: str) -> dict[str, float]:
    epochs = _member_epochs(fold, split)
    if not epochs:
        history_path = fold / "history.csv"
        metrics_path = fold / f"{split}_metrics.json"
        if not history_path.is_file() or not metrics_path.is_file():
            return {}
        payload = json.loads(metrics_path.read_text())
        if "best_epoch" not in payload:
            return {}
        epochs = [(0, int(payload["best_epoch"]))]
        histories = [history_path]
    else:
        histories = [fold / "members" / f"seed_{seed}" / "history.csv" for seed, _ in epochs]
    rows = []
    for (_, epoch), history_path in zip(epochs, histories, strict=True):
        history = pd.read_csv(history_path)
        matched = history.loc[history["epoch"] == int(epoch)]
        if matched.empty:
            raise ValueError(f"{history_path} has no row for epoch {epoch}")
        rows.append(matched.iloc[0])
    frame = pd.DataFrame(rows)
    return {
        "selection_val_loss": float(frame["val_loss"].mean()),
        "selection_val_nll": float(frame["val_nll"].mean()),
        "train_accuracy_at_selection_pct": float(frame["train_accuracy"].mean() * 100.0),
        "val_accuracy_at_selection_pct": float(frame["val_accuracy"].mean() * 100.0),
        "best_epoch_mean": float(frame["epoch"].mean()),
    }


def _uncertainty_column(frame: pd.DataFrame, name: str) -> np.ndarray:
    if name in frame.columns:
        return frame[name].to_numpy(dtype=np.float64)
    return np.full(len(frame), np.nan)


def _prediction_metrics(frames: list[pd.DataFrame]) -> tuple[dict, pd.DataFrame]:
    frame = pd.concat(frames, ignore_index=True)
    unknown = set(frame["diagnostic"].unique()) - set(CLASSES)
    if unknown:
        raise ValueError(f"predictions contain unknown diagnoses: {sorted(unknown)}")
    labels = frame["diagnostic"].map({name: index for index, name in enumerate(CLASSES)}).to_numpy()
    probabilities = frame[[f"p_{name}" for name in CLASSES]].to_numpy(dtype=np.float64)
    metrics = performance_row(
        labels,
        probabilities,
        _uncertainty_column(frame, "total_uncertainty"),
        _uncertainty_column(frame, "aleatoric_uncertainty"),
        _uncertainty_column(frame, "epistemic_uncertainty"),
    )
    metrics["n_patients"] = int(frame["patient_id"].nunique())
    per_class = class_scores(labels, probabilities.argmax(axis=1), CLASSES)
    return metrics, per_class


def _complete_folds(group: Path, split: str, n_folds: int) -> list[Path] | None:
    folds = []
    for fold_id in range(n_folds):
        fold = group / f"fold_{fold_id}"
        predictions = fold / f"{split}_predictions.csv"
        if not (fold / "config.yaml").is_file() or not predictions.is_file():
            return None
        folds.append(fold)
    return folds


def collect_runs(
    runs_root: Path, eval_split: str, n_folds: int = 2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return pooled metrics, fold metrics, and per-class F1 for complete run groups."""
    if eval_split not in {"val", "test"}:
        raise ValueError("eval_split must be 'val' or 'test'")
    pooled_rows = []
    fold_rows = []
    class_rows = []
    incomplete = []
    if not runs_root.is_dir():
        raise FileNotFoundError(f"runs directory not found: {runs_root}")
    for group in sorted(path for path in runs_root.iterdir() if path.is_dir()):
        folds = _complete_folds(group, eval_split, n_folds)
        if folds is None:
            incomplete.append(
                {"run_group": group.name, "reason": f"missing {eval_split} predictions"}
            )
            continue
        configs = [OmegaConf.load(fold / "config.yaml") for fold in folds]
        factors = [_factor_values(cfg) for cfg in configs]
        if any(factors[0] != item for item in factors[1:]):
            raise ValueError(f"{group.name} folds do not share the same factors")
        branch = branch_name(configs[0], group.name)
        shared = {
            "run_group": group.name,
            "branch": branch,
            "label": display_label(factors[0], group.name),
            "eval_split": eval_split,
            **factors[0],
        }
        frames = []
        selection = []
        for fold_id, fold in enumerate(folds):
            frame = pd.read_csv(fold / f"{eval_split}_predictions.csv")
            frames.append(frame)
            fold_metrics, _ = _prediction_metrics([frame])
            chosen = _selection_stats(fold, eval_split)
            selection.append(chosen)
            fold_rows.append({**shared, "fold": fold_id, **fold_metrics, **chosen})
        metrics, per_class = _prediction_metrics(frames)
        if selection and all(selection):
            averaged = {
                key: float(np.mean([item[key] for item in selection])) for key in selection[0]
            }
            averaged["fit_gap_pp"] = (
                averaged["train_accuracy_at_selection_pct"]
                - averaged["val_accuracy_at_selection_pct"]
            )
        else:
            averaged = {
                "selection_val_loss": np.nan,
                "selection_val_nll": np.nan,
                "train_accuracy_at_selection_pct": np.nan,
                "val_accuracy_at_selection_pct": np.nan,
                "best_epoch_mean": np.nan,
                "fit_gap_pp": np.nan,
            }
        pooled_rows.append({**shared, "fold": "pooled", **metrics, **averaged})
        for _, row in per_class.iterrows():
            class_rows.append(
                {
                    "run_group": group.name,
                    "branch": branch,
                    "label": shared["label"],
                    "diagnosis": row["diagnosis"],
                    "support": int(row["support"]),
                    "f1_pct": float(row["f1_pct"]),
                    "recall_pct": float(row["recall_pct"]),
                    "precision_pct": float(row["precision_pct"]),
                }
            )
    if not pooled_rows:
        detail = ", ".join(item["run_group"] for item in incomplete) or "no run directories"
        raise ValueError(f"no complete {eval_split} runs under {runs_root} ({detail})")
    pooled = pd.DataFrame(pooled_rows)
    keys = ["branch", *FACTOR_COLUMNS]
    if pooled.duplicated(keys).any():
        duplicates = pooled.loc[pooled.duplicated(keys, keep=False), "run_group"].tolist()
        raise ValueError(f"more than one run group for the same branch and factors: {duplicates}")
    return pooled, pd.DataFrame(fold_rows), pd.DataFrame(class_rows)


def baseline_mask(frame: pd.DataFrame) -> pd.Series:
    from src.tuning.schema import BASELINE_LEVELS

    mask = pd.Series(True, index=frame.index)
    for factor, level in BASELINE_LEVELS.items():
        mask &= frame[factor].map(
            lambda value, factor=factor, level=level: same_level(factor, value, level)
        )
    return mask
