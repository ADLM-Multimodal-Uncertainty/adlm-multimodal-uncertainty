"""Figures for one tuning table.

Factor lines show how each setting moves a metric on each branch. Interaction
heatmaps are written only for a complete factorial. A lower epistemic
uncertainty is not treated as a better model; the fit figures sit beside it.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from src import CLASSES
from src.tuning.effects import canonical_level, is_full_factorial, varying_factors
from src.tuning.schema import (
    BRANCH_LABELS,
    BRANCH_ORDER,
    FACTOR_LABELS,
    LEVEL_ORDER,
    format_level,
    level_sort_key,
)

BRANCH_COLOR = {"image_only": "C0", "multimodal": "C1"}
BRANCH_MARKER = {"image_only": "o", "multimodal": "s"}


@dataclass(frozen=True)
class Metric:
    column: str
    title: str
    note: str = ""


CLASSIFICATION_METRICS = (
    Metric("macro_f1_pct", "Macro-F1 (%)"),
    Metric("balanced_accuracy_pct", "Balanced accuracy (%)"),
    Metric("accuracy_pct", "Accuracy (%)"),
    Metric("fit_gap_pp", "Train − val accuracy (pp)"),
)
UNCERTAINTY_METRICS = (
    Metric("nll_nats", "NLL (nats)"),
    Metric(
        "selection_val_loss",
        "Selection val_loss",
        "Rank label smoothing by NLL. This objective changes with the smoothed targets.",
    ),
    Metric("mean_total_uncertainty_nats", "Total uncertainty (nats)"),
    Metric("mean_aleatoric_uncertainty_nats", "Aleatoric uncertainty (nats)"),
    Metric("mean_epistemic_uncertainty_nats", "Epistemic uncertainty (nats)"),
)
PLOT_METRICS = CLASSIFICATION_METRICS + UNCERTAINTY_METRICS
INTERACTION_METRICS = (
    Metric("macro_f1_pct", "Macro-F1 (%)"),
    Metric("nll_nats", "NLL (nats)"),
    Metric("mean_epistemic_uncertainty_nats", "Epistemic uncertainty (nats)"),
)


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


def _display_sort(factor: str, text: str) -> tuple:
    preferred = LEVEL_ORDER.get(factor, [])
    if text in preferred:
        return (0, preferred.index(text), text)
    try:
        return (0, float(text), text)
    except ValueError:
        return (1, text)


def _cell_mask(frame: pd.DataFrame, x_factor: str, x_value, y_factor: str, y_value) -> pd.Series:
    def matches(factor: str, expected):
        return frame[factor].map(
            lambda value, name=factor, target=expected: canonical_level(name, value) == target
        )

    return matches(x_factor, x_value) & matches(y_factor, y_value)


def ordered_labels(frame: pd.DataFrame) -> list[str]:
    labels = list(dict.fromkeys(frame["label"].tolist()))
    if "baseline" in labels:
        labels.remove("baseline")
        labels.insert(0, "baseline")
    return labels


def plot_factor_effects(
    pooled: pd.DataFrame,
    lines: pd.DataFrame,
    metrics: tuple[Metric, ...],
    path: Path,
    title: str,
) -> Path | None:
    if lines.empty:
        return None
    factors = list(dict.fromkeys(lines["factor"]))
    kind = str(lines["kind"].iloc[0])
    fig = Figure(figsize=(4.2 * len(factors), 2.7 * len(metrics)), layout="constrained")
    axes = fig.subplots(len(metrics), len(factors), squeeze=False)
    for row, metric in enumerate(metrics):
        for column, factor in enumerate(factors):
            ax = axes[row][column]
            subset = lines[(lines["factor"] == factor) & (lines["metric"] == metric.column)]
            levels = sorted(set(subset["level"]), key=lambda text: _display_sort(factor, text))
            positions = {level: index for index, level in enumerate(levels)}
            if kind == "marginal":
                for branch in BRANCH_ORDER:
                    xs, ys = [], []
                    for _, point in pooled.loc[pooled["branch"] == branch].iterrows():
                        level = format_level(factor, point[factor])
                        if level not in positions or not np.isfinite(point[metric.column]):
                            continue
                        xs.append(positions[level])
                        ys.append(point[metric.column])
                    ax.scatter(
                        xs, ys, s=16, alpha=0.28, color=BRANCH_COLOR[branch], linewidths=0
                    )
            for branch in BRANCH_ORDER:
                branch_rows = subset.loc[subset["branch"] == branch]
                if branch_rows.empty:
                    continue
                ordered = [level for level in levels if level in set(branch_rows["level"])]
                values = [
                    float(branch_rows.loc[branch_rows["level"] == level, "value"].iloc[0])
                    for level in ordered
                ]
                style = {"marker": BRANCH_MARKER[branch], "color": BRANCH_COLOR[branch]}
                if factor in {"scheduler", "augmentation"}:
                    ax.plot(
                        [positions[level] for level in ordered],
                        values,
                        linestyle="none",
                        label=BRANCH_LABELS[branch],
                        **style,
                    )
                else:
                    ax.plot(
                        [positions[level] for level in ordered],
                        values,
                        label=BRANCH_LABELS[branch],
                        **style,
                    )
            ax.set_xticks(range(len(levels)), levels, rotation=30, ha="right")
            if row == 0:
                ax.set_title(FACTOR_LABELS[factor])
            if column == 0:
                ax.set_ylabel(metric.title)
            if metric.note:
                ax.set_xlabel(metric.note, fontsize=6.5)
            ax.grid(alpha=0.3)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    caption = (
        "Faint points are combinations. The line is the mean over the other factors."
        if kind == "marginal"
        else "Each point keeps the other changing factors at the accepted baseline."
    )
    fig.suptitle(f"{title}\n{caption}")
    return _save(fig, path)


def plot_deltas(
    deltas: pd.DataFrame, metrics: tuple[Metric, ...], path: Path, title: str
) -> Path | None:
    if deltas.empty:
        return None
    labels = ordered_labels(deltas)
    if len(labels) > 12:
        return None
    fig = Figure(figsize=(8.4, 2.5 * len(metrics)), layout="constrained")
    axes = fig.subplots(len(metrics), 1, squeeze=False)
    positions = np.arange(len(labels))
    for row, metric in enumerate(metrics):
        ax = axes[row][0]
        subset = deltas.loc[deltas["metric"] == metric.column]
        for offset, branch in ((-0.18, "image_only"), (0.18, "multimodal")):
            values = []
            for label in labels:
                chosen = (subset["label"] == label) & (subset["branch"] == branch)
                match = subset.loc[chosen, "delta"]
                values.append(float(match.iloc[0]) if not match.empty else np.nan)
            ax.barh(
                positions + offset,
                values,
                height=0.36,
                color=BRANCH_COLOR[branch],
                label=BRANCH_LABELS[branch],
            )
        ax.axvline(0, color="black", linewidth=1)
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set_xlabel(f"Change from baseline, {metric.title}")
        ax.grid(axis="x", alpha=0.3)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(title)
    return _save(fig, path)


def plot_uncertainty_breakdown(pooled: pd.DataFrame, path: Path) -> Path | None:
    labels = ordered_labels(pooled)
    if len(labels) > 16:
        return None
    fig = Figure(figsize=(11.5, max(3.8, 0.38 * len(labels) + 1.6)), layout="constrained")
    axes = fig.subplots(1, 2, sharex=True)
    for ax, branch in zip(axes, BRANCH_ORDER, strict=True):
        subset = pooled.loc[pooled["branch"] == branch].drop_duplicates("label").set_index("label")
        subset = subset.reindex(labels)
        y = np.arange(len(labels))
        aleatoric = subset["mean_aleatoric_uncertainty_nats"].to_numpy(dtype=float)
        epistemic = subset["mean_epistemic_uncertainty_nats"].to_numpy(dtype=float)
        ax.barh(y, aleatoric, color="C0", label="Aleatoric")
        ax.barh(y, epistemic, left=aleatoric, color="C3", label="Epistemic")
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_title(BRANCH_LABELS[branch])
        ax.set_xlabel("Uncertainty (nats)")
        ax.grid(axis="x", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Total uncertainty, split into aleatoric and epistemic")
    return _save(fig, path)


def _recipe_handles(labels: list[str], colors: dict[str, str]) -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color=colors[label],
            label=label,
            markersize=6,
        )
        for label in labels
    ]


def plot_tradeoffs(pooled: pd.DataFrame, path: Path) -> Path:
    labels = ordered_labels(pooled)
    identify = len(labels) <= 12
    fig = Figure(figsize=(11.2, 5.2), layout="constrained")
    panels = (
        (
            "macro_f1_pct",
            "mean_epistemic_uncertainty_nats",
            "Macro-F1 (%)",
            "Epistemic uncertainty (nats)",
        ),
        ("accuracy_pct", "nll_nats", "Accuracy (%)", "NLL (nats)"),
    )
    axes = fig.subplots(1, 2)
    colors = {label: f"C{index % 10}" for index, label in enumerate(labels)}
    for ax, (x_column, y_column, xlabel, ylabel) in zip(axes, panels, strict=True):
        for branch in BRANCH_ORDER:
            subset = pooled.loc[pooled["branch"] == branch]
            point_colors = (
                [colors[label] for label in subset["label"]]
                if identify
                else BRANCH_COLOR[branch]
            )
            ax.scatter(
                subset[x_column],
                subset[y_column],
                c=point_colors,
                marker=BRANCH_MARKER[branch],
                s=42,
                label=BRANCH_LABELS[branch],
            )
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=0.3)
    if identify:
        fig.legend(
            _recipe_handles(labels, colors),
            labels,
            loc="outside lower center",
            ncol=4,
            frameon=False,
            fontsize=8,
        )
    else:
        axes[0].legend(fontsize=8)
    fig.suptitle("Circles are image-only and squares are image + metadata.")
    return _save(fig, path)


def plot_modality_shift(shift: pd.DataFrame, path: Path) -> Path | None:
    if shift.empty:
        return None
    labels = ordered_labels(shift)
    fig = Figure(figsize=(11.0, 5.0), layout="constrained")
    panels = (
        ("delta_macro_f1_pp", "Metadata − image-only macro-F1 (pp)"),
        ("delta_balanced_accuracy_pp", "Metadata − image-only balanced accuracy (pp)"),
    )
    axes = fig.subplots(1, 2, sharey=True)
    colors = {label: f"C{index % 10}" for index, label in enumerate(labels)}
    identify = len(labels) <= 12
    for ax, (column, xlabel) in zip(axes, panels, strict=True):
        ax.axvline(0, color="black", linewidth=1)
        ax.axhline(0, color="black", linewidth=1)
        point_colors = [colors[label] for label in shift["label"]] if identify else "C0"
        ax.scatter(shift[column], shift["deu_nats"], s=40, c=point_colors)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Image-only EU − metadata EU (nats)")
    if identify:
        fig.legend(
            _recipe_handles(labels, colors),
            labels,
            loc="outside lower center",
            ncol=4,
            frameon=False,
            fontsize=8,
        )
    fig.suptitle("Upper right: metadata raises the score and lowers epistemic uncertainty.")
    return _save(fig, path)


def plot_fit_gap(pooled: pd.DataFrame, path: Path) -> Path | None:
    usable = pooled.dropna(
        subset=["train_accuracy_at_selection_pct", "val_accuracy_at_selection_pct"]
    )
    if usable.empty:
        return None
    fig = Figure(figsize=(7.2, 5.4), layout="constrained")
    ax = fig.subplots()
    labels = ordered_labels(usable)
    colors = {label: f"C{index % 10}" for index, label in enumerate(labels)}
    identify = len(labels) <= 12
    x_values = usable["val_accuracy_at_selection_pct"]
    y_values = usable["train_accuracy_at_selection_pct"]
    for branch in BRANCH_ORDER:
        subset = usable.loc[usable["branch"] == branch]
        point_colors = (
            [colors[label] for label in subset["label"]] if identify else BRANCH_COLOR[branch]
        )
        ax.scatter(
            subset["val_accuracy_at_selection_pct"],
            subset["train_accuracy_at_selection_pct"],
            c=point_colors,
            marker=BRANCH_MARKER[branch],
            s=40,
            label=BRANCH_LABELS[branch],
        )
    low = float(min(x_values.min(), y_values.min())) - 2
    high = float(max(x_values.max(), y_values.max())) + 2
    ax.plot([low, high], [low, high], color="black", linewidth=1)
    if identify and "fit_gap_pp" in usable:
        named = pd.concat(
            [
                subset.loc[[subset["fit_gap_pp"].idxmin(), subset["fit_gap_pp"].idxmax()]]
                for _, subset in usable.groupby("branch")
            ]
        ).drop_duplicates("run_group")
        for _, row in named.iterrows():
            ax.annotate(
                f"{row['label']}, {BRANCH_LABELS[row['branch']]}",
                (row["val_accuracy_at_selection_pct"], row["train_accuracy_at_selection_pct"]),
                textcoords="offset points",
                xytext=(4, 3),
                fontsize=7,
            )
    ax.set(
        xlabel="Validation accuracy at the selected epoch (%)",
        ylabel="Training accuracy at the selected epoch (%)",
        xlim=(low, high),
        ylim=(low, high),
    )
    if identify:
        fig.legend(
            _recipe_handles(labels, colors),
            labels,
            loc="outside lower center",
            ncol=4,
            frameon=False,
            fontsize=8,
        )
    else:
        ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.suptitle("Above the diagonal, training accuracy exceeds validation accuracy")
    return _save(fig, path)


def plot_per_class_f1(per_class: pd.DataFrame, path: Path) -> Path | None:
    if per_class.empty:
        return None
    labels = ordered_labels(per_class)
    if len(labels) > 20:
        return None
    diagnoses = list(CLASSES)
    fig = Figure(figsize=(9.2, max(3.8, 0.46 * len(labels) + 1.6)), layout="constrained")
    axes = fig.subplots(1, 2)
    image = None
    for ax, branch in zip(axes, BRANCH_ORDER, strict=True):
        subset = per_class.loc[per_class["branch"] == branch]
        matrix = np.full((len(labels), len(diagnoses)), np.nan)
        for row_index, label in enumerate(labels):
            for column, diagnosis in enumerate(diagnoses):
                cell = subset.loc[
                    (subset["label"] == label) & (subset["diagnosis"] == diagnosis), "f1_pct"
                ]
                if not cell.empty:
                    matrix[row_index, column] = float(cell.iloc[0])
        image = ax.imshow(matrix, vmin=0, vmax=100, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(diagnoses)), diagnoses, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_title(BRANCH_LABELS[branch])
        for row_index in range(len(labels)):
            for column in range(len(diagnoses)):
                value = matrix[row_index, column]
                if not np.isfinite(value):
                    continue
                ax.text(
                    column,
                    row_index,
                    f"{value:.0f}",
                    ha="center",
                    va="center",
                    color="white" if value >= 55 else "black",
                    fontsize=7,
                )
    fig.colorbar(image, ax=axes, label="F1 (%)", shrink=0.85)
    fig.suptitle("Per-class F1 on the pooled evaluation images")
    return _save(fig, path)


def plot_per_class_change(per_class: pd.DataFrame, path: Path) -> Path | None:
    """F1 minus the baseline recipe, so a rare-class drop is not hidden by common-class F1."""
    if per_class.empty or "baseline" not in set(per_class["label"]):
        return None
    labels = [label for label in ordered_labels(per_class) if label != "baseline"]
    if not labels:
        return None
    diagnoses = list(CLASSES)
    matrices = []
    for branch in BRANCH_ORDER:
        subset = per_class.loc[per_class["branch"] == branch]
        matrix = np.full((len(labels), len(diagnoses)), np.nan)
        for column, diagnosis in enumerate(diagnoses):
            base = subset.loc[
                (subset["label"] == "baseline") & (subset["diagnosis"] == diagnosis), "f1_pct"
            ]
            if base.empty:
                continue
            baseline_f1 = float(base.iloc[0])
            for row_index, label in enumerate(labels):
                cell = subset.loc[
                    (subset["label"] == label) & (subset["diagnosis"] == diagnosis), "f1_pct"
                ]
                if not cell.empty:
                    matrix[row_index, column] = float(cell.iloc[0]) - baseline_f1
        matrices.append(matrix)
    finite = np.concatenate([matrix[np.isfinite(matrix)] for matrix in matrices])
    limit = float(np.max(np.abs(finite))) if len(finite) else 1.0
    limit = max(limit, 1.0)
    fig = Figure(figsize=(9.2, max(3.6, 0.46 * len(labels) + 1.6)), layout="constrained")
    axes = fig.subplots(1, 2)
    image = None
    for ax, branch, matrix in zip(axes, BRANCH_ORDER, matrices, strict=True):
        image = ax.imshow(matrix, vmin=-limit, vmax=limit, cmap="RdBu", aspect="auto")
        ax.set_xticks(range(len(diagnoses)), diagnoses, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_title(BRANCH_LABELS[branch])
        for row_index in range(len(labels)):
            for column in range(len(diagnoses)):
                value = matrix[row_index, column]
                if not np.isfinite(value):
                    continue
                ax.text(
                    column,
                    row_index,
                    f"{value:+.0f}",
                    ha="center",
                    va="center",
                    color="white" if abs(value) >= 0.55 * limit else "black",
                    fontsize=7,
                )
    fig.colorbar(image, ax=axes, label="F1 change from baseline (pp)", shrink=0.85)
    fig.suptitle("Blue is a higher F1 than the baseline recipe. Red is a lower F1.")
    return _save(fig, path)


def plot_interactions(pooled: pd.DataFrame, metric: Metric, path: Path) -> Path | None:
    factors = varying_factors(pooled)
    if not is_full_factorial(pooled, factors):
        return None
    pairs = list(combinations(factors, 2))
    fig = Figure(figsize=(8.8, 3.5 * len(pairs)), layout="constrained")
    axes = fig.subplots(len(pairs), 2, squeeze=False)
    for row, (x_factor, y_factor) in enumerate(pairs):
        for column, branch in enumerate(BRANCH_ORDER):
            ax = axes[row][column]
            subset = pooled.loc[pooled["branch"] == branch]
            x_levels = sorted(
                {canonical_level(x_factor, value) for value in subset[x_factor]},
                key=lambda value: level_sort_key(x_factor, value),
            )
            y_levels = sorted(
                {canonical_level(y_factor, value) for value in subset[y_factor]},
                key=lambda value: level_sort_key(y_factor, value),
            )
            matrix = np.full((len(y_levels), len(x_levels)), np.nan)
            for y_index, y_value in enumerate(y_levels):
                for x_index, x_value in enumerate(x_levels):
                    cell = subset.loc[_cell_mask(subset, x_factor, x_value, y_factor, y_value)]
                    if not cell.empty:
                        matrix[y_index, x_index] = float(cell[metric.column].mean())
            heatmap = ax.imshow(matrix, aspect="auto", cmap="viridis")
            ax.set_xticks(
                range(len(x_levels)),
                [format_level(x_factor, value) for value in x_levels],
                rotation=30,
                ha="right",
            )
            ax.set_yticks(
                range(len(y_levels)),
                [format_level(y_factor, value) for value in y_levels],
            )
            ax.set_xlabel(FACTOR_LABELS[x_factor])
            ax.set_ylabel(FACTOR_LABELS[y_factor])
            if row == 0:
                ax.set_title(BRANCH_LABELS[branch])
            for y_index in range(len(y_levels)):
                for x_index in range(len(x_levels)):
                    value = matrix[y_index, x_index]
                    if np.isfinite(value):
                        ax.text(
                            x_index,
                            y_index,
                            f"{value:.2f}",
                            ha="center",
                            va="center",
                            fontsize=7,
                        )
            fig.colorbar(heatmap, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(
        f"{metric.title}\nEach cell averages the factor that is not on the axes. "
        "Read the two branches separately."
    )
    return _save(fig, path)
