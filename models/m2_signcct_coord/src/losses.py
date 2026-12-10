"""Logit-Adjusted Cross-Entropy Loss with Label Smoothing (supports hard & Mixup/CutMix soft targets)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LogitAdjustedSmoothLoss(nn.Module):
    """Logit Adjustment Cross-Entropy (Menon et al., ICLR 2021) + Label Smoothing.

    Adjusts raw logits during training by adding `tau_la * log(pi_y)` so rare tail
    classes (e.g., W.246c with 4 samples) obtain wider classification margins without
    distorting soft-target gradients from Mixup/CutMix.
    """

    def __init__(
        self,
        priors: np.ndarray | torch.Tensor,
        tau_la: float = 1.0,
        label_smoothing: float = 0.05,
    ) -> None:
        super().__init__()
        if isinstance(priors, np.ndarray):
            priors_t = torch.from_numpy(priors).float()
        else:
            priors_t = priors.detach().clone().float()

        priors_t = priors_t / priors_t.sum().clamp_min(1e-12)
        logit_adj = float(tau_la) * torch.log(priors_t.clamp_min(1e-8))
        self.register_buffer("logit_adj", logit_adj.unsqueeze(0))  # [1, C]
        self.tau_la = float(tau_la)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute Logit-Adjusted Cross-Entropy Loss.

        Args:
            logits: Raw model logits of shape [B, C].
            targets: Either integer class indices [B] or soft target probabilities [B, C].
        """
        num_classes = logits.size(-1)
        adj_logits = logits + self.logit_adj.to(device=logits.device, dtype=logits.dtype)
        log_probs = F.log_softmax(adj_logits, dim=-1)

        eps = self.label_smoothing
        if targets.ndim == 1:
            one_hot = F.one_hot(targets.long(), num_classes=num_classes).to(dtype=logits.dtype)
            smooth_targets = (1.0 - eps) * one_hot + (eps / num_classes)
        elif targets.ndim == 2:
            soft = targets.to(device=logits.device, dtype=logits.dtype)
            smooth_targets = (1.0 - eps) * soft + (eps / num_classes)
        else:
            raise ValueError(f"Expected targets of rank 1 or 2, got shape {tuple(targets.shape)}")

        loss = -(smooth_targets * log_probs).sum(dim=-1).mean()
        return loss
