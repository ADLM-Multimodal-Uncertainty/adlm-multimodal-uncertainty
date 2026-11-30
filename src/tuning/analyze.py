"""Build the tuning tables, figures, and a short written summary."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.tuning.collect import collect_runs
from src.tuning.effects import (
    delta_from_baseline,
    factor_effect_lines,
    modality_shift,
    varying_factors,
)
from src.tuning.figures import (
    CLASSIFICATION_METRICS,
    INTERACTION_METRICS,
    PLOT_METRICS,
    UNCERTAINTY_METRICS,
    plot_deltas,
    plot_factor_effects,
    plot_fit_gap,
    plot_interactions,
    plot_modality_shift,
    plot_per_class_change,
    plot_per_class_f1,
    plot_tradeoffs,
    plot_uncertainty_breakdown,
)
from src.tuning.schema import BRANCH_LABELS, BRANCH_ORDER

SUMMARY_METRICS = (
    ("macro_f1_pct", "macro-F1", "{:.2f}%"),
    ("balanced_accuracy_pct", "balanced accuracy", "{:.2f}%"),
    ("accuracy_pct", "accuracy", "{:.2f}%"),
    ("nll_nats", "NLL", "{:.3f}"),
    ("selection_val_loss", "selection val_loss", "{:.3f}"),
    ("mean_total_uncertainty_nats", "TU", "{:.3f}"),
    ("mean_aleatoric_uncertainty_nats", "AU", "{:.3f}"),
    ("mean_epistemic_uncertainty_nats", "EU", "{:.3f}"),
    ("fit_gap_pp", "train−val accuracy", "{:.1f} pp"),
)


def _clear(directory: Path) -> None:
    if not directory.exists():
        return
    for path in directory.iterdir():
        if path.is_file():
            path.unlink()


def _summary(
    pooled: pd.DataFrame,
    deltas: pd.DataFrame,
    shift: pd.DataFrame,
    factorial: bool,
    factors: list[str],
) -> str:
    images = ", ".join(str(int(value)) for value in sorted(pooled["n_images"].unique()))
    lines = [
        f"Evaluation split: {pooled['eval_split'].iloc[0]}.",
        f"Branch-recipes: {len(pooled)}. Pooled images: {images}.",
        (
            "The runs fill a factorial grid. Lines average the other factors, and "
            "interaction heatmaps keep each branch separate."
            if factorial
            else "The runs are not a full factorial. Lines keep every other changing "
            "factor at the accepted baseline, so each point is one change."
        ),
        "Changing factors: " + (", ".join(factors) if factors else "none") + ".",
        "Negative log-likelihood is the loss that stays comparable across label smoothing.",
        "Selection val_loss is the early-stopping objective. Class weights are rescaled "
        "to mean 1. Label smoothing changes the targets.",
        "A smaller epistemic uncertainty is not by itself a better fit. Read it beside "
        "NLL and the train/validation gap.",
        "",
    ]
    for branch in BRANCH_ORDER:
        subset = pooled.loc[pooled["branch"] == branch]
        if subset.empty:
            continue
        best = subset.loc[subset["macro_f1_pct"].idxmax()]
        lines.append(
            f"{BRANCH_LABELS[branch]} highest macro-F1: {best['label']} "
            f"({best['macro_f1_pct']:.2f}%, accuracy {best['accuracy_pct']:.2f}%, "
            f"balanced accuracy {best['balanced_accuracy_pct']:.2f}%, "
            f"NLL {best['nll_nats']:.3f}, EU {best['mean_epistemic_uncertainty_nats']:.3f})."
        )
    if not deltas.empty:
        lines.extend(["", "Change from the baseline recipe (candidate minus baseline):"])
        labels = list(dict.fromkeys(deltas["label"]))
        for label in labels:
            for branch in BRANCH_ORDER:
                chunk = deltas.loc[(deltas["label"] == label) & (deltas["branch"] == branch)]
                if chunk.empty:
                    continue
                parts = []
                for column, name, template in SUMMARY_METRICS:
                    match = chunk.loc[chunk["metric"] == column, "delta"]
                    if match.empty or not pd.notna(match.iloc[0]):
                        continue
                    parts.append(f"{name} {template.format(float(match.iloc[0]))}")
                lines.append(f"- {BRANCH_LABELS[branch]}, {label}: " + ", ".join(parts))
    if not shift.empty:
        lines.extend(
            [
                "",
                "Metadata minus image-only. EU reduction is image-only minus metadata.",
            ]
        )
        for _, row in shift.iterrows():
            lines.append(
                f"- {row['label']}: macro-F1 {row['delta_macro_f1_pp']:+.2f} pp, "
                f"balanced accuracy {row['delta_balanced_accuracy_pp']:+.2f} pp, "
                f"accuracy {row['delta_accuracy_pp']:+.2f} pp, "
                f"EU reduction {row['deu_nats']:+.3f} nats, "
                f"NLL reduction {row['nll_reduction_nats']:+.3f} nats."
            )
    lines.append("")
    return "\n".join(lines)


def analyze_study(runs_root: Path, study_dir: Path, eval_split: str, n_folds: int = 2) -> Path:
    pooled, folds, per_class = collect_runs(runs_root, eval_split, n_folds)
    study_dir.mkdir(parents=True, exist_ok=True)
    tables = study_dir / "tables"
    figures = study_dir / "figures"
    tables.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    _clear(tables)
    _clear(figures)
    pooled.to_csv(tables / "trial_metrics.csv", index=False)
    folds.to_csv(tables / "fold_metrics.csv", index=False)
    per_class.to_csv(tables / "per_class_f1.csv", index=False)
    columns = [metric.column for metric in PLOT_METRICS]
    effects, factorial = factor_effect_lines(pooled, columns)
    effects.to_csv(tables / "factor_effects.csv", index=False)
    deltas = delta_from_baseline(pooled, columns)
    deltas.to_csv(tables / "delta_from_baseline.csv", index=False)
    shift = modality_shift(pooled)
    shift.to_csv(tables / "modality_shift.csv", index=False)
    factors = varying_factors(pooled)
    plot_factor_effects(
        pooled,
        effects.loc[effects["metric"].isin([metric.column for metric in CLASSIFICATION_METRICS])],
        CLASSIFICATION_METRICS,
        figures / "factor_effects_classification.png",
        "Classification and the train/validation gap",
    )
    plot_factor_effects(
        pooled,
        effects.loc[effects["metric"].isin([metric.column for metric in UNCERTAINTY_METRICS])],
        UNCERTAINTY_METRICS,
        figures / "factor_effects_uncertainty.png",
        "Loss and uncertainty",
    )
    plot_deltas(
        deltas.loc[deltas["metric"].isin([metric.column for metric in CLASSIFICATION_METRICS])],
        CLASSIFICATION_METRICS,
        figures / "delta_classification.png",
        "What each change did to classification, relative to the baseline recipe",
    )
    plot_deltas(
        deltas.loc[deltas["metric"].isin([metric.column for metric in UNCERTAINTY_METRICS])],
        UNCERTAINTY_METRICS,
        figures / "delta_uncertainty.png",
        "What each change did to loss and uncertainty, relative to the baseline recipe",
    )
    plot_uncertainty_breakdown(pooled, figures / "uncertainty_breakdown.png")
    plot_tradeoffs(pooled, figures / "tradeoffs.png")
    plot_modality_shift(shift, figures / "modality_shift.png")
    plot_fit_gap(pooled, figures / "fit_gap.png")
    plot_per_class_f1(per_class, figures / "per_class_f1.png")
    plot_per_class_change(per_class, figures / "per_class_f1_change.png")
    for metric in INTERACTION_METRICS:
        plot_interactions(pooled, metric, figures / f"interaction_{metric.column}.png")
    text = _summary(pooled, deltas, shift, factorial, factors)
    (study_dir / "summary.txt").write_text(text)
    return study_dir
