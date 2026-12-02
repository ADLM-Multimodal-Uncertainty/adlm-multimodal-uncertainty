"""Training losses selectable through `train.loss._target_`.

Contract, the same as `torch.nn.CrossEntropyLoss` as `src.train` builds it:
`__init__` accepts `weight` (per-class tensor or None, from `train.class_weight_power`)
and `label_smoothing`; `forward(logits, target)` returns the scalar mean loss.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al. 2017): -w_y (1 - p_y)^gamma log p_y.

    Averaged like `nn.CrossEntropyLoss`: a plain mean without `weight`, otherwise divided
    by the summed weights of the batch. `gamma=0` reproduces cross-entropy exactly.
    `label_smoothing` is accepted so the preset can inherit the baseline loss block; only
    0.0 is supported.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError("gamma must be non-negative")
        if label_smoothing != 0:
            raise ValueError("FocalLoss does not support label_smoothing; set it to 0.0")
        self.gamma = float(gamma)
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits.float(), dim=1).gather(1, target[:, None]).squeeze(1)
        loss = -((1 - log_p.exp()).clamp(min=0) ** self.gamma) * log_p
        if self.weight is None:
            return loss.mean()
        w = self.weight[target]
        return (w * loss).sum() / w.sum()
