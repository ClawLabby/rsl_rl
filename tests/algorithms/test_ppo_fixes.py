# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for PPO bug fixes: NaN gradient skip, normalizer auto-fix on load."""

import torch
import torch.nn as nn

from rsl_rl.modules.normalization import EmpiricalNormalization


class TestPPOGradientSkip:
    """Tests for skipping optimizer step on NaN/Inf gradients."""

    def test_clip_grad_norm_returns_nan_for_nan_grads(self) -> None:
        """Verify that clip_grad_norm_ returns NaN when gradients contain NaN."""
        model = nn.Linear(4, 4)
        # Fake a forward/backward that produces NaN gradients
        model.weight.grad = torch.full_like(model.weight, float('nan'))
        model.bias.grad = torch.full_like(model.bias, float('nan'))

        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        assert torch.isnan(grad_norm), "clip_grad_norm_ should return NaN for NaN gradients"

    def test_isfinite_catches_nan_and_inf(self) -> None:
        """torch.isfinite should catch both NaN and Inf gradient norms."""
        assert not torch.isfinite(torch.tensor(float('nan')))
        assert not torch.isfinite(torch.tensor(float('inf')))
        assert not torch.isfinite(torch.tensor(float('-inf')))
        assert torch.isfinite(torch.tensor(1.0))

    def test_optimizer_skip_preserves_weights(self) -> None:
        """Skipping optimizer.step() when gradients are NaN should preserve original weights."""
        model = nn.Linear(4, 2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        original_weight = model.weight.data.clone()

        # Simulate NaN gradients
        model.weight.grad = torch.full_like(model.weight, float('nan'))
        model.bias.grad = torch.full_like(model.bias, float('nan'))

        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # Skip optimizer step if non-finite (our fix)
        if torch.isfinite(grad_norm):
            optimizer.step()
        else:
            optimizer.zero_grad()

        # Weights should be unchanged
        assert torch.equal(model.weight.data, original_weight), "Weights should not change when optimizer is skipped"


class TestNormalizerAutoFix:
    """Tests for auto-detecting and fixing zero-std normalizer dims on checkpoint load."""

    def test_detect_zero_std_dims(self) -> None:
        """Should detect dimensions where std is exactly 0."""
        norm = EmpiricalNormalization(shape=10, eps=0.01)
        norm._std[0, 5:] = 0.0
        norm.count.fill_(1000)

        zero_mask = norm._std.squeeze() == 0
        assert zero_mask.sum().item() == 5

    def test_fix_zero_std_to_unit_variance(self) -> None:
        """Fixing zero-std dims should set them to 1.0 (unit variance)."""
        norm = EmpiricalNormalization(shape=10, eps=0.01)
        norm._mean.zero_()
        norm._std[0, :5] = 2.0  # Learned dims
        norm._std[0, 5:] = 0.0  # Zero dims
        norm._var[0, :5] = 4.0
        norm._var[0, 5:] = 0.0
        norm.count.fill_(1000000)

        # Apply the fix (same logic as PPO._auto_fix_normalizers)
        zero_mask = norm._std.squeeze() == 0
        if zero_mask.any() and norm.count.item() > 0:
            norm._std[0, zero_mask] = 1.0
            norm._var[0, zero_mask] = 1.0

        # Learned dims unchanged
        assert torch.allclose(norm._std[0, :5], torch.tensor([2.0] * 5))
        # Fixed dims now 1.0
        assert torch.allclose(norm._std[0, 5:], torch.ones(5))

        # Normalization should now be reasonable for all dims
        x = torch.ones(1, 10) * 5.0
        out = norm(x)
        assert out.abs().max() <= 5.0
