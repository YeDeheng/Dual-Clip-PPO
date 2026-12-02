"""Reference PyTorch implementation of Dual-Clip PPO (Ye et al., AAAI 2020).

Paper:
    Mastering Complex Control in MOBA Games with Deep Reinforcement Learning
    https://arxiv.org/abs/1912.09729
"""

from typing import Dict, Optional, Tuple

import torch


def _masked_mean(values: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Compute mean over all elements, or masked mean when a response mask is given."""
    if mask is None:
        return values.mean()
    mask_f = mask.to(dtype=values.dtype)
    return (values * mask_f).sum() / mask_f.sum().clamp(min=1.0)


def dual_clip_ppo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: Optional[torch.Tensor] = None,
    clip_ratio_low: float = 0.2,
    clip_ratio_high: float = 0.2,
    clip_ratio_c: float = 3.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute the Dual-Clip PPO policy gradient loss (minimization objective).

    For negative advantages (A < 0) and large importance ratios (r >> 1), standard
    PPO-Clip is unbounded below in the surrogate objective. Dual-Clip PPO enforces
    a lower bound ``clip_ratio_c * A`` (with ``clip_ratio_c > 1``), bounding the
    per-token loss above by ``-clip_ratio_c * A``.

    Args:
        log_probs: Policy log-probabilities under the current policy, any shape
            (e.g. ``[batch]`` or ``[batch, seq_len]`` for token-level LLM RL).
        old_log_probs: Policy log-probabilities under the behavior policy, same
            shape as ``log_probs``.
        advantages: Advantage estimates, same shape as ``log_probs``.
        response_mask: Optional binary/float mask (1 for valid response tokens,
            0 for padding/prompt tokens), same shape as ``log_probs``.
        clip_ratio_low: Lower clipping epsilon (default ``0.2``).
        clip_ratio_high: Upper clipping epsilon (default ``0.2``); supports
            asymmetric clipping (e.g., Clip-Higher in DAPO/GRPO).
        clip_ratio_c: Dual-clip lower bound constant ``c > 1`` (default ``3.0``).

    Returns:
        A tuple ``(loss, metrics)`` where:
            - ``loss`` is a scalar tensor to minimize.
            - ``metrics`` contains ``clip_frac`` (standard PPO clip fraction) and
              ``dual_clip_frac`` (fraction of elements clamped by ``clip_ratio_c``).
    """
    if clip_ratio_c <= 1.0:
        raise ValueError(f"clip_ratio_c must be > 1.0, got {clip_ratio_c}")
    if clip_ratio_low < 0.0 or clip_ratio_high < 0.0:
        raise ValueError(
            f"clip_ratio_low and clip_ratio_high must be >= 0.0, "
            f"got ({clip_ratio_low}, {clip_ratio_high})"
        )

    ratio = torch.exp(log_probs - old_log_probs)

    pg_losses1 = -advantages * ratio
    pg_losses2 = -advantages * torch.clamp(
        ratio, 1.0 - clip_ratio_low, 1.0 + clip_ratio_high
    )
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)

    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.minimum(pg_losses3, clip_pg_losses1)

    pg_losses = torch.where(advantages < 0.0, clip_pg_losses2, clip_pg_losses1)
    loss = _masked_mean(pg_losses, response_mask)

    with torch.no_grad():
        is_clipped = (pg_losses2 > pg_losses1).to(dtype=pg_losses.dtype)
        is_dual_clipped = (
            (advantages < 0.0) & (pg_losses3 < clip_pg_losses1)
        ).to(dtype=pg_losses.dtype)
        metrics = {
            "clip_frac": float(_masked_mean(is_clipped, response_mask).item()),
            "dual_clip_frac": float(_masked_mean(is_dual_clipped, response_mask).item()),
        }

    return loss, metrics
