"""Factorized dual objective: state-free intrinsic CE + switch-weighted policy CE."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def factorized_observer_loss(
    u_logits: torch.Tensor,    # (B, T, 10) intrinsic watchability logits
    s_logits: torch.Tensor,    # (B, T, 10) full state-conditioned policy logits
    y: torch.Tensor,           # (B, T) int64 targets (0..9 or -1)
    is_alive: torch.Tensor,    # (B, T, 10) bool
    loss_mask: torch.Tensor,   # (B, T) bool (in_eye & alive target & non-pad)
    is_switch: torch.Tensor,   # (B, T) bool (human switch frame)
    *,
    intrinsic_weight: float = 0.5,
    switch_weight: float = 8.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute AMP-safe float32 dual loss preventing teacher-forcing `y_{t-1}` collapse."""
    valid = loss_mask & (y >= 0) & (y < 10)
    if not valid.any():
        zero = (u_logits.sum() + s_logits.sum()) * 0.0
        return zero, {"loss_total": 0.0, "loss_intrinsic": 0.0, "loss_policy": 0.0}

    u_f = u_logits.float().masked_fill(~is_alive, -1e4)
    s_f = s_logits.float().masked_fill(~is_alive, -1e4)

    u_flat = u_f[valid]           # (M, 10)
    s_flat = s_f[valid]           # (M, 10)
    y_flat = y[valid]             # (M,)
    sw_flat = is_switch[valid]    # (M,)

    loss_intr = F.cross_entropy(u_flat, y_flat)

    per_step_pol = F.cross_entropy(s_flat, y_flat, reduction="none")
    weights = torch.where(
        sw_flat,
        torch.full_like(per_step_pol, float(switch_weight)),
        torch.ones_like(per_step_pol),
    )
    loss_pol = (per_step_pol * weights).sum() / weights.sum().clamp(min=1.0)

    total = float(intrinsic_weight) * loss_intr + loss_pol
    return total, {
        "loss_total": float(total.detach().item()),
        "loss_intrinsic": float(loss_intr.detach().item()),
        "loss_policy": float(loss_pol.detach().item()),
    }
