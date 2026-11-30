"""Expand the factorial grid into one training command per branch.

The fold array is fixed at two tasks. `fold` is not an override: the SLURM
script sets it after the array id, and a later `fold=` would train both tasks
on the same fold.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from omegaconf import OmegaConf

from src.tuning.schema import BRANCH_ORDER

REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class FactorLevel:
    value: object
    label: str
    baseline: bool


@dataclass(frozen=True)
class Factor:
    name: str
    token: str
    override: str
    levels: tuple[FactorLevel, ...]


@dataclass(frozen=True)
class Branch:
    name: str
    experiment: str
    job_suffix: str


@dataclass(frozen=True)
class GridTrial:
    index: int
    trial_id: str
    branch: str
    run_group: str
    job_name: str
    experiment: str
    distance_from_baseline: int
    labels: dict[str, str]
    overrides: tuple[str, ...]

    @property
    def override_text(self) -> str:
        return " ".join(self.overrides)


def load_sweep(path: str | Path) -> dict:
    candidate = Path(path)
    if not candidate.is_file():
        candidate = REPO / "configs" / path
    if not candidate.is_file():
        raise FileNotFoundError(f"sweep config not found: {path}")
    loaded = OmegaConf.to_container(OmegaConf.load(candidate), resolve=True)
    if not isinstance(loaded, dict):
        raise ValueError(f"{candidate} must be a mapping")
    return loaded


def _levels(raw_levels: Iterable[Mapping]) -> tuple[FactorLevel, ...]:
    levels = tuple(
        FactorLevel(
            value=item["value"],
            label=str(item["label"]),
            baseline=bool(item.get("baseline", False)),
        )
        for item in raw_levels
    )
    if len(levels) < 2:
        raise ValueError("each swept factor needs at least two levels")
    if sum(level.baseline for level in levels) != 1:
        raise ValueError("each swept factor needs exactly one baseline level")
    labels = [level.label for level in levels]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate level labels: {labels}")
    if any("_" in label or " " in label for label in labels):
        raise ValueError("level labels cannot contain spaces or underscores")
    return levels


def parse_sweep(spec: Mapping) -> tuple[list[Factor], list[Branch], list[str], int]:
    factors = []
    for raw in spec["factors"]:
        factor = Factor(
            name=str(raw["name"]),
            token=str(raw["token"]),
            override=str(raw["override"]),
            levels=_levels(raw["levels"]),
        )
        if "_" in factor.token or not factor.token:
            raise ValueError(f"token for {factor.name} cannot contain underscores")
        factors.append(factor)
    names = [factor.name for factor in factors]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate factor names: {names}")
    branches = [
        Branch(
            name=str(raw["name"]),
            experiment=str(raw["experiment"]),
            job_suffix=str(raw["job_suffix"]),
        )
        for raw in spec["branches"]
    ]
    if [branch.name for branch in branches] != list(BRANCH_ORDER):
        raise ValueError("branches must be image_only then multimodal")
    if any(len(branch.job_suffix) != 1 for branch in branches):
        raise ValueError("job_suffix must be a single character")
    n_folds = int(spec["n_folds"])
    if n_folds not in {1, 2}:
        raise ValueError("n_folds must be 1 or 2")
    held_fixed = [str(item) for item in spec["held_fixed"]]
    if any(item.startswith("fold=") or item.startswith("name=") for item in held_fixed):
        raise ValueError("held_fixed cannot set fold or name")
    return factors, branches, held_fixed, int(spec["max_combinations"])


def format_override_value(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return format(value, ".8g")
    raise TypeError(f"cannot format override value {value!r}")


def expand_grid(spec: Mapping) -> list[GridTrial]:
    """One row per combination and branch. Submission order is not applied yet."""
    factors, branches, held_fixed, cap = parse_sweep(spec)
    count = 1
    for factor in factors:
        count *= len(factor.levels)
    if count > cap:
        raise ValueError(f"{count} combinations exceeds the cap of {cap}")
    trials: list[GridTrial] = []
    level_lists = [factor.levels for factor in factors]
    for index, chosen in enumerate(product(*level_lists)):
        labels = {factor.name: level.label for factor, level in zip(factors, chosen, strict=True)}
        distance = sum(0 if level.baseline else 1 for level in chosen)
        token = "_".join(
            f"{factor.token}{level.label}" for factor, level in zip(factors, chosen, strict=True)
        )
        trial_id = f"hp{index:02d}_{token}"
        factor_overrides = tuple(
            f"{factor.override}={format_override_value(level.value)}"
            for factor, level in zip(factors, chosen, strict=True)
        )
        for branch in branches:
            run_group = f"{trial_id}_{branch.name}"
            overrides = (
                f"experiment={branch.experiment}",
                f"name={run_group}",
                *held_fixed,
                *factor_overrides,
            )
            if any(item.startswith("fold=") for item in overrides):
                raise ValueError("grid overrides must leave fold to the array task")
            trials.append(
                GridTrial(
                    index=index,
                    trial_id=trial_id,
                    branch=branch.name,
                    run_group=run_group,
                    job_name=f"hp{index:02d}{branch.job_suffix}",
                    experiment=branch.experiment,
                    distance_from_baseline=distance,
                    labels=labels,
                    overrides=overrides,
                )
            )
    run_groups = [trial.run_group for trial in trials]
    if len(set(run_groups)) != len(run_groups):
        raise ValueError("run group names are not unique")
    return trials


def submission_order(trials: list[GridTrial]) -> list[GridTrial]:
    """Baseline pair, then one-factor pairs, then interactions.

    The first pairs reproduce the accepted recipe and the slices that change
    one factor. Later pairs are the combinations those slices cannot show.
    """
    branch_rank = {name: rank for rank, name in enumerate(BRANCH_ORDER)}
    return sorted(
        trials,
        key=lambda trial: (trial.distance_from_baseline, trial.index, branch_rank[trial.branch]),
    )


def fold_array(n_folds: int) -> str:
    """SLURM array for the folds this search trains.

    One fold is task 0 of the existing two-fold split. Both folds keep the
    throttle at one task so a paired submission stays inside two queuesave jobs.
    """
    if n_folds == 1:
        return "0"
    if n_folds == 2:
        return "0-1%1"
    raise ValueError("n_folds must be 1 or 2")


def write_plan(spec: Mapping, study_dir: Path) -> Path:
    study_dir.mkdir(parents=True, exist_ok=True)
    ordered = submission_order(expand_grid(spec))
    path = study_dir / "trials.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "submit_order",
                "index",
                "trial_id",
                "branch",
                "run_group",
                "job_name",
                "experiment",
                "distance_from_baseline",
                "overrides",
            ]
        )
        for order, trial in enumerate(ordered):
            writer.writerow(
                [
                    order,
                    trial.index,
                    trial.trial_id,
                    trial.branch,
                    trial.run_group,
                    trial.job_name,
                    trial.experiment,
                    trial.distance_from_baseline,
                    trial.override_text,
                ]
            )
    (study_dir / "array_spec.txt").write_text(fold_array(int(spec["n_folds"])) + "\n")
    groups = study_dir / "run_groups.txt"
    seen: list[str] = []
    for trial in ordered:
        if trial.run_group not in seen:
            seen.append(trial.run_group)
    groups.write_text("\n".join(seen) + "\n")
    return path


def load_plan(path: Path) -> list[GridTrial]:
    """Read the rows written by :func:`write_plan`."""
    trials = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            labels: dict[str, str] = {}
            trials.append(
                GridTrial(
                    index=int(row["index"]),
                    trial_id=row["trial_id"],
                    branch=row["branch"],
                    run_group=row["run_group"],
                    job_name=row["job_name"],
                    experiment=row["experiment"],
                    distance_from_baseline=int(row["distance_from_baseline"]),
                    labels=labels,
                    overrides=tuple(row["overrides"].split(" ")),
                )
            )
    return trials
