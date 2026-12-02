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
    plot_interaction_heatmaps,
    plot_modality_shift,
    plot_per_class_change,
    plot_per_class_f1,
    plot_selection,
    plot_tradeoffs,
    plot_uncertainty_breakdown,
)
from src.tuning.schema import BASELINE_LEVELS, BRANCH_LABELS, BRANCH_ORDER, same_level
from src.tuning.selection import apply_selection, recipe_scores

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


def _labels(frame: pd.DataFrame) -> list[str]:
    if "label" not in frame.columns:
        return []
    return list(dict.fromkeys(frame["label"].tolist()))


def _one_change(frame: pd.DataFrame) -> pd.DataFrame:
    """Baseline recipe and the recipes that change exactly one factor."""

    def distance(row: pd.Series) -> int:
        return sum(
            not same_level(factor, row[factor], BASELINE_LEVELS[factor])
            for factor in BASELINE_LEVELS
            if factor in row.index
        )

    return frame.loc[frame.apply(distance, axis=1) <= 1]


def _summary(
    pooled: pd.DataFrame,
    deltas: pd.DataFrame,
    shift: pd.DataFrame,
    factorial: bool,
    factors: list[str],
    selection: pd.DataFrame,
) -> str:
    images = ", ".join(str(int(value)) for value in sorted(pooled["n_images"].unique()))
    lines = [
        f"Evaluation split: {pooled['eval_split'].iloc[0]}.",
        f"Branch-recipes: {len(pooled)}. Pooled images: {images}.",
        (
            "The runs fill a factorial grid. Lines average the other factors, and "
            "interaction heatmaps keep each branch separate."
            if factorial
            else "The runs are not a full factorial. Lines and heatmaps hold every other "
            "factor at the baseline."
        ),
        "Changing factors: " + (", ".join(factors) if factors else "none") + ".",
        "Negative log-likelihood is the loss that stays comparable across label smoothing.",
        "Selection val_loss is the early-stopping objective. Class weights are rescaled "
        "to mean 1. Label smoothing changes the targets.",
        "A smaller epistemic uncertainty is not by itself a better fit. Read it beside "
        "NLL and the train/validation gap.",
        (
            "These runs are one model, so epistemic uncertainty is not available."
            if not pooled["mean_epistemic_uncertainty_nats"].notna().any()
            else "Epistemic uncertainty is available because these runs are ensembles."
        ),
        "The selected recipe is the lower of the two branches. It replaces the baseline "
        "only when both branches gain more than 2 macro-F1 points. Label smoothing 0.1 "
        "replaces that winner when it is within 2 points and has a lower mean validation NLL.",
        "",
    ]
    chosen = selection.loc[selection["selected"]].iloc[0]
    lines.append(
        f"Selected recipe: {chosen['label']} "
        f"(image-only macro-F1 {chosen['macro_f1_image_pct']:.2f}%, "
        f"image + metadata {chosen['macro_f1_multimodal_pct']:.2f}%, "
        f"lower branch {chosen['score_pct']:.2f}%, "
        f"mean NLL {chosen['mean_nll_nats']:.3f})."
    )
    passed = int(selection["passes_margin"].sum())
    lines.append(f"Recipes above the 2-point margin on both branches: {passed}.")
    shortlist = selection.loc[selection["shortlist"], "label"].tolist()
    lines.append("Ensemble shortlist: " + " | ".join(shortlist) + ".")
    if not deltas.empty:
        lines.extend(["", "One-factor change from the baseline recipe (candidate minus baseline):"])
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
        higher_f1 = int((shift["delta_macro_f1_pp"] > 0).sum())
        lines.extend(
            [
                "",
                f"Metadata macro-F1 is higher for {higher_f1} of {len(shift)} paired recipes. "
                "The paired values are in tables/modality_shift.csv.",
            ]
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
    selection = apply_selection(recipe_scores(pooled))
    selection.to_csv(tables / "selection.csv", index=False)
    factors = varying_factors(pooled)
    focus_labels = set(_one_change(pooled)["label"])
    class_labels = focus_labels | set(selection.loc[selection["shortlist"], "label"])
    focus_deltas = deltas.loc[deltas["label"].isin(focus_labels)]
    focus_class = per_class.loc[per_class["label"].isin(class_labels)]
    shown_deltas = focus_deltas if len(_labels(deltas)) > 12 else deltas
    shown_class = focus_class if len(_labels(per_class)) > 20 else per_class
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
        shown_deltas.loc[
            shown_deltas["metric"].isin([metric.column for metric in CLASSIFICATION_METRICS])
        ],
        CLASSIFICATION_METRICS,
        figures / "delta_classification.png",
        "One-factor changes in classification, relative to the baseline recipe",
    )
    plot_deltas(
        shown_deltas.loc[
            shown_deltas["metric"].isin([metric.column for metric in UNCERTAINTY_METRICS])
        ],
        UNCERTAINTY_METRICS,
        figures / "delta_uncertainty.png",
        "One-factor changes in loss and uncertainty, relative to the baseline recipe",
    )
    plot_uncertainty_breakdown(
        pooled if shown_class is per_class else _one_change(pooled),
        figures / "uncertainty_breakdown.png",
    )
    plot_tradeoffs(pooled, figures / "tradeoffs.png")
    plot_modality_shift(shift, figures / "modality_shift.png")
    plot_fit_gap(pooled, figures / "fit_gap.png")
    plot_per_class_f1(shown_class, figures / "per_class_f1.png")
    plot_per_class_change(shown_class, figures / "per_class_f1_change.png")
    plot_selection(selection, figures / "selection_macro_f1.png")
    for metric in INTERACTION_METRICS:
        plot_interaction_heatmaps(pooled, metric, figures)
    prose_deltas = focus_deltas if len(_labels(deltas)) > 12 else deltas
    text = _summary(pooled, prose_deltas, shift, factorial, factors, selection)
    (study_dir / "summary.txt").write_text(text)
    return study_dir
