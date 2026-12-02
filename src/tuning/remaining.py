"""The grid pairs that were not submitted.

A pair is remaining only when neither branch has been submitted. A pair that
already has one finished branch, or that is waiting in the queue, stays out of
this list.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from omegaconf import OmegaConf

from src.tuning.grid import GridTrial


def remaining_pairs(
    trials: list[GridTrial],
    submitted_run_groups: set[str],
) -> list[tuple[GridTrial, GridTrial]]:
    grouped: dict[str, dict[str, GridTrial]] = defaultdict(dict)
    for trial in trials:
        grouped[trial.trial_id][trial.branch] = trial
    remaining = []
    for trial_id in sorted(grouped, key=lambda item: grouped[item]["image_only"].index):
        image = grouped[trial_id]["image_only"]
        multimodal = grouped[trial_id]["multimodal"]
        if {image.run_group, multimodal.run_group} & submitted_run_groups:
            continue
        remaining.append((image, multimodal))
    return remaining


def write_remaining_manifest(
    path: Path,
    trials: list[GridTrial],
    finished_run_groups: set[str],
    queued_run_groups: set[str],
) -> Path:
    """Write the pairs that still have to be trained."""
    submitted = finished_run_groups | queued_run_groups
    pairs = remaining_pairs(trials, submitted)
    queued_ids = sorted(
        {
            trial.trial_id
            for trial in trials
            if trial.run_group in queued_run_groups and trial.run_group not in finished_run_groups
        }
    )
    payload = {
        "status": "not_trained",
        "finished_pairs": len(finished_run_groups) // 2,
        "queued_trial_ids": queued_ids,
        "remaining_pairs": len(pairs),
        "trials": [
            {
                "trial_id": image.trial_id,
                "image_only_run": image.run_group,
                "multimodal_run": multimodal.run_group,
                "image_only_overrides": list(image.overrides),
                "multimodal_overrides": list(multimodal.overrides),
            }
            for image, multimodal in pairs
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(payload), path)
    return path
