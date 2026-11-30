"""Factor names shared by the grid, the finished runs, and the figures.

Validation loss is the early-stopping objective. Class weights are rescaled to
mean 1, so its scale stays comparable across class-weight power. Label
smoothing changes the targets, so runs with different smoothing are ranked by
negative log-likelihood, which is computed from the probabilities.
"""

from __future__ import annotations

from collections.abc import Mapping

FACTOR_COLUMNS = (
    "lr",
    "class_weight_power",
    "label_smoothing",
    "weight_decay",
    "batch_size",
    "scheduler",
    "augmentation",
)

BASELINE_LEVELS = {
    "lr": 1e-4,
    "class_weight_power": 1.0,
    "label_smoothing": 0.0,
    "weight_decay": 0.01,
    "batch_size": 32,
    "scheduler": "plateau",
    "augmentation": "baseline",
}

FACTOR_LABELS = {
    "lr": "Learning rate",
    "class_weight_power": "Class-weight power",
    "label_smoothing": "Label smoothing",
    "weight_decay": "Weight decay",
    "batch_size": "Batch size",
    "scheduler": "Scheduler",
    "augmentation": "Augmentation",
}

SHORT_LABELS = {
    "lr": "lr",
    "class_weight_power": "power",
    "label_smoothing": "smooth",
    "weight_decay": "wd",
    "batch_size": "batch",
    "scheduler": "sched",
    "augmentation": "aug",
}

LEVEL_ORDER = {
    "augmentation": ["none", "flips", "baseline", "crop_zoom", "mild_color", "combined"],
    "scheduler": ["none", "step", "cosine", "plateau"],
}

SCHEDULER_NAMES = {
    "torch.optim.lr_scheduler.ReduceLROnPlateau": "plateau",
    "torch.optim.lr_scheduler.CosineAnnealingLR": "cosine",
    "torch.optim.lr_scheduler.StepLR": "step",
    "src.train.NoLearningRateScheduler": "none",
}

BRANCH_ORDER = ("image_only", "multimodal")
BRANCH_LABELS = {"image_only": "Image-only", "multimodal": "Image + metadata"}


def same_level(factor: str, value, reference) -> bool:
    if factor in {"scheduler", "augmentation"}:
        return str(value) == str(reference)
    if factor == "batch_size":
        return int(value) == int(reference)
    return abs(float(value) - float(reference)) <= 1e-8 * max(1.0, abs(float(reference)))


def format_level(factor: str, value) -> str:
    if factor in {"scheduler", "augmentation"}:
        return str(value)
    if factor == "batch_size":
        return str(int(value))
    number = float(value)
    if factor == "lr":
        return f"{number:.0e}".replace("e-0", "e-").replace("e+0", "e+")
    return f"{number:g}"


def level_sort_key(factor: str, value) -> tuple:
    text = format_level(factor, value)
    preferred = LEVEL_ORDER.get(factor)
    if preferred is not None and text in preferred:
        return (0, preferred.index(text), text)
    if factor in {"scheduler", "augmentation"}:
        return (1, text)
    return (0, float(value))


def display_label(factors: Mapping, run_group: str) -> str:
    """Short name of what differs from the accepted baseline recipe."""
    changed = []
    for factor in FACTOR_COLUMNS:
        if factor not in factors:
            continue
        if same_level(factor, factors[factor], BASELINE_LEVELS[factor]):
            continue
        level = format_level(factor, factors[factor])
        if factor in {"scheduler", "augmentation"}:
            changed.append(level)
        else:
            changed.append(f"{SHORT_LABELS[factor]}={level}")
    if not changed:
        return "baseline"
    return ", ".join(changed)


def scheduler_name(target: str) -> str:
    try:
        return SCHEDULER_NAMES[target]
    except KeyError as exc:
        raise ValueError(f"unknown scheduler target {target}") from exc


def augmentation_name(augmentation) -> str:
    """Map a resolved augmentation block back to the config-group preset name."""
    crop = augmentation.crop_scale is not None
    color = any(
        float(getattr(augmentation, name)) > 0
        for name in ("brightness", "contrast", "saturation", "hue")
    )
    rotation = float(augmentation.rotation_degrees) > 0
    flips = float(augmentation.horizontal_flip) > 0 or float(augmentation.vertical_flip) > 0
    if crop and color:
        return "combined"
    if crop:
        return "crop_zoom"
    if color:
        return "mild_color"
    if rotation and flips:
        return "baseline"
    if flips and not rotation:
        return "flips"
    if not flips and not rotation and not crop and not color:
        return "none"
    return "custom"


def branch_name(cfg, run_group: str) -> str:
    tabular = cfg.model.get("tabular_encoder") if cfg.get("model") is not None else None
    if tabular is None or "image_only" in run_group:
        return "image_only"
    if "multimodal" in run_group:
        return "multimodal"
    raise ValueError(f"{run_group} has a metadata encoder but no branch name")
