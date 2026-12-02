"""Unit tests for Dual-Clip PPO reference implementation."""

import math
import unittest

try:
    import torch
    from dual_clip_ppo import dual_clip_ppo_loss

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _dual_clip_surrogate_scalar(
    ratio: float,
    advantage: float,
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    clip_c: float = 3.0,
) -> float:
    """Pure-Python scalar Dual-Clip PPO surrogate objective (to maximize)."""
    clipped_ratio = min(max(ratio, 1.0 - clip_low), 1.0 + clip_high)
    std_ppo = min(ratio * advantage, clipped_ratio * advantage)
    if advantage < 0.0:
        return max(std_ppo, clip_c * advantage)
    return std_ppo


class TestDualClipFormulaPurePython(unittest.TestCase):
    """Lightweight pure-Python numerical verification of the dual-clip formula."""

    def test_negative_advantage_large_ratio_is_bounded(self) -> None:
        # A = -2.0, r = 5.0, c = 3.0 => std PPO = -10.0, dual-clip = -6.0
        val = _dual_clip_surrogate_scalar(ratio=5.0, advantage=-2.0, clip_c=3.0)
        self.assertAlmostEqual(val, -6.0, places=7)

    def test_negative_advantage_small_ratio_matches_std_ppo(self) -> None:
        # A = -2.0, r = 0.5, eps = 0.2 => clipped = 0.8 * (-2.0) = -1.6
        val = _dual_clip_surrogate_scalar(ratio=0.5, advantage=-2.0, clip_c=3.0)
        self.assertAlmostEqual(val, -1.6, places=7)

    def test_positive_advantage_matches_std_ppo(self) -> None:
        # A = +2.0, r = 5.0, eps_high = 0.28 => clipped = 1.28 * 2.0 = 2.56
        val = _dual_clip_surrogate_scalar(
            ratio=5.0, advantage=2.0, clip_low=0.2, clip_high=0.28, clip_c=3.0
        )
        self.assertAlmostEqual(val, 2.56, places=7)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class TestDualClipPPOTorch(unittest.TestCase):
    """Full PyTorch test suite for dual_clip_ppo_loss."""

    def test_matches_scalar_formula_across_regimes(self) -> None:
        ratios = torch.tensor([0.5, 1.0, 1.5, 5.0, 0.5, 1.0, 1.5, 5.0])
        advantages = torch.tensor([2.0, 2.0, 2.0, 2.0, -2.0, -2.0, -2.0, -2.0])
        old_log_probs = torch.zeros_like(ratios)
        log_probs = torch.log(ratios)

        loss, metrics = dual_clip_ppo_loss(
            log_probs=log_probs,
            old_log_probs=old_log_probs,
            advantages=advantages,
            clip_ratio_low=0.2,
            clip_ratio_high=0.28,
            clip_ratio_c=3.0,
        )

        expected_terms = [
            -_dual_clip_surrogate_scalar(
                float(r), float(a), clip_low=0.2, clip_high=0.28, clip_c=3.0
            )
            for r, a in zip(ratios.tolist(), advantages.tolist())
        ]
        expected_loss = sum(expected_terms) / len(expected_terms)

        self.assertAlmostEqual(loss.item(), expected_loss, places=6)
        # Only (r=5.0, A=-2.0) triggers dual-clip => 1/8
        self.assertAlmostEqual(metrics["dual_clip_frac"], 1.0 / 8.0, places=6)
        # Standard clip triggers on (r=1.5, A=2), (r=5.0, A=2), (r=0.5, A=-2) => 3/8
        self.assertAlmostEqual(metrics["clip_frac"], 3.0 / 8.0, places=6)

    def test_response_mask_excludes_padding(self) -> None:
        old_log_probs = torch.zeros(2, 3)
        # Put an extreme ratio in masked-out positions (col 2)
        ratios = torch.tensor([[1.0, 5.0, 100.0], [0.5, 1.0, 100.0]])
        log_probs = torch.log(ratios)
        advantages = torch.tensor([[1.0, -2.0, -10.0], [-1.0, 1.0, -10.0]])
        mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])

        loss_masked, metrics_masked = dual_clip_ppo_loss(
            log_probs, old_log_probs, advantages, response_mask=mask, clip_ratio_c=3.0
        )
        loss_unmasked, metrics_unmasked = dual_clip_ppo_loss(
            log_probs[:, :2], old_log_probs[:, :2], advantages[:, :2], clip_ratio_c=3.0
        )

        self.assertAlmostEqual(loss_masked.item(), loss_unmasked.item(), places=6)
        self.assertAlmostEqual(
            metrics_masked["dual_clip_frac"], metrics_unmasked["dual_clip_frac"], places=6
        )
        self.assertAlmostEqual(
            metrics_masked["clip_frac"], metrics_unmasked["clip_frac"], places=6
        )

    def test_zero_gradient_in_dual_clipped_region(self) -> None:
        old_log_probs = torch.tensor([0.0])
        log_probs = torch.tensor([math.log(5.0)], requires_grad=True)
        advantages = torch.tensor([-2.0])

        loss, metrics = dual_clip_ppo_loss(
            log_probs, old_log_probs, advantages, clip_ratio_c=3.0
        )
        loss.backward()

        self.assertAlmostEqual(loss.item(), 6.0, places=6)
        self.assertAlmostEqual(metrics["dual_clip_frac"], 1.0, places=6)
        self.assertAlmostEqual(log_probs.grad.item(), 0.0, places=6)

    def test_invalid_hyperparameters_raise(self) -> None:
        x = torch.zeros(2)
        with self.assertRaises(ValueError):
            dual_clip_ppo_loss(x, x, x, clip_ratio_c=1.0)
        with self.assertRaises(ValueError):
            dual_clip_ppo_loss(x, x, x, clip_ratio_low=-0.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
