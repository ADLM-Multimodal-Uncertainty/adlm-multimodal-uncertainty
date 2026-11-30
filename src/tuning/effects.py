"""Tables behind the tuning figures.

A full factorial reports the mean over the other factors. Anything else reports
the slice that keeps every other varying factor at the accepted baseline, so a
one-factor trial is not averaged with an unrelated change.
"""

from __future__ import annotations

from itertools import product

import pandas as pd

from src.tuning.collect import baseline_mask
from src.tuning.schema import (
    BASELINE_LEVELS,
    FACTOR_COLUMNS,
    format_level,
    same_level,
)


def canonical_level(factor: str, value):
    if factor in {"scheduler", "augmentation"}:
        return str(value)
    if factor == "batch_size":
        return int(value)
    return float(f"{float(value):.8g}")


def varying_factors(frame: pd.DataFrame) -> list[str]:
    varying = []
    for factor in FACTOR_COLUMNS:
        levels = {canonical_level(factor, value) for value in frame[factor]}
        if len(levels) >= 2:
            varying.append(factor)
    return varying


def is_full_factorial(frame: pd.DataFrame, factors: list[str]) -> bool:
    """True when every branch contains every combination of the observed levels."""
    if len(factors) < 2:
        return False
    for _, subset in frame.groupby("branch", sort=False):
        level_sets = [
            sorted({canonical_level(factor, value) for value in subset[factor]}, key=str)
            for factor in factors
        ]
        expected = set(product(*level_sets))
        observed = {
            tuple(canonical_level(factor, row[factor]) for factor in factors)
            for _, row in subset.iterrows()
        }
        if observed != expected or len(observed) != len(subset):
            return False
    return True


def _at_baseline(frame: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    subset = frame
    for factor in factors:
        subset = subset[
            subset[factor].map(
                lambda value, factor=factor: same_level(factor, value, BASELINE_LEVELS[factor])
            )
        ]
    return subset


def factor_effect_lines(frame: pd.DataFrame, metrics: list[str]) -> tuple[pd.DataFrame, bool]:
    factors = varying_factors(frame)
    factorial = is_full_factorial(frame, factors)
    rows = []
    kind = "marginal" if factorial else "conditional"
    for factor in factors:
        others = [item for item in factors if item != factor]
        subset = frame if factorial else _at_baseline(frame, others)
        if subset.empty:
            continue
        for branch, branch_rows in subset.groupby("branch", sort=False):
            grouped: dict[object, list[pd.Series]] = {}
            for _, row in branch_rows.iterrows():
                grouped.setdefault(canonical_level(factor, row[factor]), []).append(row)
            for level, level_rows in grouped.items():
                block = pd.DataFrame(level_rows)
                for metric in metrics:
                    rows.append(
                        {
                            "factor": factor,
                            "level": format_level(factor, level),
                            "branch": branch,
                            "metric": metric,
                            "value": float(block[metric].mean()),
                            "n": int(len(block)),
                            "kind": kind,
                        }
                    )
    return pd.DataFrame(rows), factorial


def delta_from_baseline(frame: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows = []
    for branch, subset in frame.groupby("branch", sort=False):
        candidates = subset.loc[baseline_mask(subset)]
        if candidates.empty:
            continue
        preferred = candidates.loc[candidates["run_group"] == f"baseline_{branch}"]
        baseline = (preferred if len(preferred) else candidates).iloc[0]
        for _, row in subset.iterrows():
            if row["run_group"] == baseline["run_group"]:
                continue
            for metric in metrics:
                rows.append(
                    {
                        "branch": branch,
                        "label": row["label"],
                        "run_group": row["run_group"],
                        "metric": metric,
                        "value": float(row[metric]),
                        "baseline": float(baseline[metric]),
                        "delta": float(row[metric] - baseline[metric]),
                    }
                )
    return pd.DataFrame(rows)


def modality_shift(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per shared recipe. Positive values mean metadata scores higher or is more certain."""
    keys = list(FACTOR_COLUMNS)
    image = frame.loc[frame["branch"] == "image_only"].set_index(keys)
    multimodal = frame.loc[frame["branch"] == "multimodal"].set_index(keys)
    rows = []
    for key in image.index.intersection(multimodal.index):
        left = image.loc[key]
        right = multimodal.loc[key]
        rows.append(
            {
                "label": left["label"],
                "macro_f1_image_pct": float(left["macro_f1_pct"]),
                "macro_f1_multimodal_pct": float(right["macro_f1_pct"]),
                "delta_macro_f1_pp": float(right["macro_f1_pct"] - left["macro_f1_pct"]),
                "delta_balanced_accuracy_pp": float(
                    right["balanced_accuracy_pct"] - left["balanced_accuracy_pct"]
                ),
                "delta_accuracy_pp": float(right["accuracy_pct"] - left["accuracy_pct"]),
                "deu_nats": float(
                    left["mean_epistemic_uncertainty_nats"]
                    - right["mean_epistemic_uncertainty_nats"]
                ),
                "nll_reduction_nats": float(left["nll_nats"] - right["nll_nats"]),
            }
        )
    return pd.DataFrame(rows)
