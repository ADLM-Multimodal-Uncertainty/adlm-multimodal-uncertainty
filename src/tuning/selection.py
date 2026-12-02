"""Choose one shared recipe from paired validation macro-F1.

The score of a recipe is the lower of the two branches. It replaces the
baseline only when both branches gain more than two points. A label-smoothing
0.1 recipe within two points of that winner replaces it when its mean
validation NLL is lower. Accuracy and NLL are recorded and do not rank the grid.
"""

from __future__ import annotations

import pandas as pd

from src.tuning.schema import BASELINE_LEVELS, FACTOR_COLUMNS, same_level

SELECTION_MARGIN_PP = 2.0


def recipe_scores(pooled: pd.DataFrame) -> pd.DataFrame:
    """One row per recipe that has both an image-only and a multimodal run."""
    keys = list(FACTOR_COLUMNS)
    image = pooled.loc[pooled["branch"] == "image_only"].set_index(keys)
    multimodal = pooled.loc[pooled["branch"] == "multimodal"].set_index(keys)
    rows = []
    for key in image.index.intersection(multimodal.index):
        left = _one_row(image.loc[key])
        right = _one_row(multimodal.loc[key])
        image_f1 = float(left["macro_f1_pct"])
        multimodal_f1 = float(right["macro_f1_pct"])
        image_nll = float(left["nll_nats"])
        multimodal_nll = float(right["nll_nats"])
        key_values = key if isinstance(key, tuple) else (key,)
        rows.append(
            {
                "label": left["label"],
                **dict(zip(keys, key_values, strict=True)),
                "run_group_image": left["run_group"],
                "run_group_multimodal": right["run_group"],
                "macro_f1_image_pct": image_f1,
                "macro_f1_multimodal_pct": multimodal_f1,
                "score_pct": min(image_f1, multimodal_f1),
                "nll_image_nats": image_nll,
                "nll_multimodal_nats": multimodal_nll,
                "mean_nll_nats": (image_nll + multimodal_nll) / 2.0,
                "accuracy_image_pct": float(left["accuracy_pct"]),
                "accuracy_multimodal_pct": float(right["accuracy_pct"]),
            }
        )
    if not rows:
        raise ValueError("no recipe has both branches")
    return pd.DataFrame(rows)


def apply_selection(scores: pd.DataFrame) -> pd.DataFrame:
    """Mark the selected recipe and the ensemble shortlist.

    The shortlist is the baseline, the selected recipe, and the two highest
    scores other than the baseline. Ensemble training uses that shortlist later.
    """
    frame = scores.copy()
    baseline_index = _baseline_index(frame)
    baseline = frame.loc[baseline_index]
    frame["passes_margin"] = (
        frame["macro_f1_image_pct"] > float(baseline["macro_f1_image_pct"]) + SELECTION_MARGIN_PP
    ) & (
        frame["macro_f1_multimodal_pct"]
        > float(baseline["macro_f1_multimodal_pct"]) + SELECTION_MARGIN_PP
    )
    challengers = frame.loc[frame["passes_margin"]].sort_values(
        ["score_pct", "mean_nll_nats"], ascending=[False, True]
    )
    selected_index = baseline_index
    if not challengers.empty:
        winner = challengers.iloc[0]
        selected_index = winner.name
        if not same_level("label_smoothing", winner["label_smoothing"], 0.1):
            smoothed = frame.loc[
                frame["label_smoothing"].map(
                    lambda value: same_level("label_smoothing", value, 0.1)
                )
                & (frame["score_pct"] >= float(winner["score_pct"]) - SELECTION_MARGIN_PP)
                & (frame["mean_nll_nats"] < float(winner["mean_nll_nats"]))
            ].sort_values(["mean_nll_nats", "score_pct"], ascending=[True, False])
            if not smoothed.empty:
                selected_index = smoothed.index[0]
    order = frame.sort_values(["score_pct", "mean_nll_nats"], ascending=[False, True]).index
    challenger_indexes = [index for index in order if index != baseline_index][:2]
    frame["selected"] = frame.index == selected_index
    frame["shortlist"] = frame.index.isin([baseline_index, selected_index, *challenger_indexes])
    return frame.loc[order]


def _one_row(value: pd.Series | pd.DataFrame) -> pd.Series:
    if isinstance(value, pd.DataFrame):
        if len(value) != 1:
            raise ValueError("more than one run for the same branch and factors")
        return value.iloc[0]
    return value


def _baseline_index(frame: pd.DataFrame):
    mask = pd.Series(True, index=frame.index)
    for factor, level in BASELINE_LEVELS.items():
        mask &= frame[factor].map(
            lambda value, factor=factor, level=level: same_level(factor, value, level)
        )
    matched = frame.index[mask]
    if len(matched) != 1:
        raise ValueError(f"expected one baseline recipe, found {len(matched)}")
    return matched[0]
