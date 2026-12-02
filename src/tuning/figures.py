"""Figures for one tuning table.

Factor lines show how each setting moves a metric on each branch. Interaction
heatmaps hold the other factors at the baseline recipe and leave an untrained
cell gray. A lower epistemic uncertainty is not treated as a better model.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src import CLASSES
from src.tuning.effects import _at_baseline, canonical_level, varying_factors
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
    metrics = tuple(
        metric
        for metric in metrics
        if lines.loc[lines["metric"] == metric.column, "value"].map(np.isfinite).any()
    )
    if lines.empty or not metrics:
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
                    ax.scatter(xs, ys, s=16, alpha=0.28, color=BRANCH_COLOR[branch], linewidths=0)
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
            if metric.note and factor == "label_smoothing":
                ax.set_xlabel(metric.note, fontsize=7)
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
    metrics = tuple(
        metric
        for metric in metrics
        if deltas.loc[deltas["metric"] == metric.column, "delta"].map(np.isfinite).any()
    )
    if deltas.empty or not metrics:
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
    finite = pooled["mean_aleatoric_uncertainty_nats"].map(np.isfinite) | pooled[
        "mean_epistemic_uncertainty_nats"
    ].map(np.isfinite)
    if len(labels) > 16 or not finite.any():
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
    has_epistemic = pooled["mean_epistemic_uncertainty_nats"].map(np.isfinite).any()
    panels = (
        (
            (
                "macro_f1_pct",
                "mean_epistemic_uncertainty_nats",
                "Macro-F1 (%)",
                "Epistemic uncertainty (nats)",
            ),
            ("accuracy_pct", "nll_nats", "Accuracy (%)", "NLL (nats)"),
        )
        if has_epistemic
        else (
            ("macro_f1_pct", "nll_nats", "Macro-F1 (%)", "NLL (nats)"),
            ("accuracy_pct", "nll_nats", "Accuracy (%)", "NLL (nats)"),
        )
    )
    caption = (
        "Circles are image-only and squares are image + metadata."
        if has_epistemic
        else "Circles are image-only and squares are image + metadata. "
        "These runs are one model, so epistemic uncertainty is not available."
    )
    axes = fig.subplots(1, 2)
    colors = {label: f"C{index % 10}" for index, label in enumerate(labels)}
    for ax, (x_column, y_column, xlabel, ylabel) in zip(axes, panels, strict=True):
        for branch in BRANCH_ORDER:
            subset = pooled.loc[pooled["branch"] == branch]
            point_colors = (
                [colors[label] for label in subset["label"]] if identify else BRANCH_COLOR[branch]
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
    fig.suptitle(caption)
    return _save(fig, path)


def plot_modality_shift(shift: pd.DataFrame, path: Path) -> Path | None:
    if shift.empty:
        return None
    labels = ordered_labels(shift)
    fig = Figure(figsize=(11.0, 5.0), layout="constrained")
    has_epistemic = shift["deu_nats"].map(np.isfinite).any()
    y_column = "deu_nats" if has_epistemic else "nll_reduction_nats"
    y_label = (
        "Image-only EU − metadata EU (nats)"
        if has_epistemic
        else "Image-only NLL − metadata NLL (nats)"
    )
    title = (
        "Upper right: metadata raises the score and lowers epistemic uncertainty."
        if has_epistemic
        else "Right of zero: metadata has the higher score. Above zero: metadata has the lower NLL."
    )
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
        ax.scatter(shift[column], shift[y_column], s=40, c=point_colors)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(y_label)
    if identify:
        fig.legend(
            _recipe_handles(labels, colors),
            labels,
            loc="outside lower center",
            ncol=4,
            frameon=False,
            fontsize=8,
        )
    fig.suptitle(title)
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


def plot_interaction_heatmaps(pooled: pd.DataFrame, metric: Metric, directory: Path) -> list[Path]:
    """One heatmap per factor pair, with every other factor held at baseline.

    A gray cell is a combination that was not trained. The two branches share
    one color scale and are not averaged together.
    """
    if not pooled[metric.column].map(np.isfinite).any():
        return []
    factors = varying_factors(pooled)
    written = []
    lower_is_better = "nll" in metric.column or "loss" in metric.column
    for x_factor, y_factor in combinations(factors, 2):
        others = [factor for factor in factors if factor not in {x_factor, y_factor}]
        held = _at_baseline(pooled, others)
        x_levels = sorted(
            {canonical_level(x_factor, value) for value in pooled[x_factor]},
            key=lambda value: level_sort_key(x_factor, value),
        )
        y_levels = sorted(
            {canonical_level(y_factor, value) for value in pooled[y_factor]},
            key=lambda value: level_sort_key(y_factor, value),
        )
        matrices = []
        for branch in BRANCH_ORDER:
            subset = held.loc[held["branch"] == branch]
            matrix = np.full((len(y_levels), len(x_levels)), np.nan)
            for y_index, y_value in enumerate(y_levels):
                for x_index, x_value in enumerate(x_levels):
                    cell = subset.loc[_cell_mask(subset, x_factor, x_value, y_factor, y_value)]
                    finite = cell[metric.column].map(np.isfinite)
                    if finite.any():
                        matrix[y_index, x_index] = float(cell.loc[finite, metric.column].mean())
            matrices.append(matrix)
        finite = np.concatenate([matrix[np.isfinite(matrix)] for matrix in matrices])
        if len(finite) == 0:
            continue
        vmin = float(finite.min())
        vmax = float(finite.max())
        if vmin == vmax:
            vmin -= 1.0
            vmax += 1.0
        cmap = colormaps["viridis"].with_extremes(bad="#d9d9d9")
        fig = Figure(figsize=(9.2, 4.4), layout="constrained")
        axes = fig.subplots(1, 2)
        image = None
        for ax, branch, matrix in zip(axes, BRANCH_ORDER, matrices, strict=True):
            image = ax.imshow(
                np.ma.masked_invalid(matrix), vmin=vmin, vmax=vmax, cmap=cmap, aspect="auto"
            )
            ax.set_xticks(
                range(len(x_levels)),
                [format_level(x_factor, value) for value in x_levels],
                rotation=30,
                ha="right",
            )
            ax.set_yticks(
                range(len(y_levels)), [format_level(y_factor, value) for value in y_levels]
            )
            ax.set_xlabel(FACTOR_LABELS[x_factor])
            ax.set_ylabel(FACTOR_LABELS[y_factor])
            ax.set_title(BRANCH_LABELS[branch])
            for y_index in range(len(y_levels)):
                for x_index in range(len(x_levels)):
                    value = matrix[y_index, x_index]
                    if not np.isfinite(value):
                        continue
                    position = (value - vmin) / (vmax - vmin)
                    ax.text(
                        x_index,
                        y_index,
                        f"{value:.1f}" if abs(value) >= 10 else f"{value:.2f}",
                        ha="center",
                        va="center",
                        color="white" if position < 0.45 else "black",
                        fontsize=8,
                    )
        direction = "lower is better" if lower_is_better else "higher is better"
        fig.colorbar(image, ax=axes, label=f"{metric.title}, {direction}", shrink=0.85)
        missing = any(not np.isfinite(matrix).all() for matrix in matrices)
        title = (
            f"{metric.title}. Other factors stay at the baseline recipe. {direction.capitalize()}."
        )
        if missing:
            fig.legend(
                [Patch(facecolor="#d9d9d9", edgecolor="none", label="Not trained")],
                ["Not trained"],
                loc="outside lower center",
                frameon=False,
            )
            title += " Gray cells were not trained."
        fig.suptitle(title)
        filename = f"heatmap_{metric.column}_{x_factor}_by_{y_factor}.png"
        written.append(_save(fig, directory / filename))
    return written


def plot_selection(scores: pd.DataFrame, path: Path) -> Path | None:
    """Both branches of the leading recipes, with the two-point lines drawn."""
    if scores.empty or "selected" not in scores:
        return None
    show = scores.head(12)
    extra = scores.loc[scores["selected"] | (scores["label"] == "baseline")]
    show = pd.concat([show, extra]).drop_duplicates(subset=["label"])
    show = show.sort_values("score_pct", ascending=True)
    baseline = scores.loc[scores["label"] == "baseline"].iloc[0]
    fig = Figure(figsize=(10.5, max(4.2, 0.42 * len(show) + 1.8)), layout="constrained")
    ax = fig.subplots()
    positions = np.arange(len(show))
    ax.scatter(
        show["macro_f1_image_pct"],
        positions,
        marker="o",
        s=36,
        color=BRANCH_COLOR["image_only"],
        label=BRANCH_LABELS["image_only"],
        zorder=3,
    )
    ax.scatter(
        show["macro_f1_multimodal_pct"],
        positions,
        marker="s",
        s=36,
        color=BRANCH_COLOR["multimodal"],
        label=BRANCH_LABELS["multimodal"],
        zorder=3,
    )
    image_line = float(baseline["macro_f1_image_pct"]) + 2.0
    multimodal_line = float(baseline["macro_f1_multimodal_pct"]) + 2.0
    ax.axvline(
        image_line,
        color=BRANCH_COLOR["image_only"],
        linestyle="--",
        linewidth=1,
        label="Image-only baseline + 2 points",
    )
    ax.axvline(
        multimodal_line,
        color=BRANCH_COLOR["multimodal"],
        linestyle="--",
        linewidth=1,
        label="Image + metadata baseline + 2 points",
    )
    labels = [
        f"{row.label}{' *' if bool(row.selected) else ''}" for row in show.itertuples(index=False)
    ]
    ax.set_yticks(positions, labels)
    ax.set_xlabel("Validation macro-F1 (%)")
    ax.grid(axis="x", alpha=0.3)
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, legend_labels, loc="outside lower center", ncol=2, fontsize=8, frameon=False
    )
    selected = scores.loc[scores["selected"]].iloc[0]
    fig.suptitle(
        "Each marker must pass its own dashed line. "
        f"* is the selected recipe ({selected['label']}): "
        "both markers pass, and its lower marker is the furthest right."
    )
    return _save(fig, path)
