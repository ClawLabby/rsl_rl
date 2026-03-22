# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for normalization bug fixes: zero-std clamping, output clipping."""

import torch

from rsl_rl.modules.normalization import EmpiricalNormalization


class TestEmpiricalNormalizationFixes:
    """Tests for normalizer robustness fixes."""

    def test_zero_std_dims_dont_amplify(self) -> None:
        """Dimensions with std=0 should not amplify observations by 1/eps."""
        norm = EmpiricalNormalization(shape=10, eps=0.01)

        # Simulate a trained normalizer with some zero-std dims
        norm._mean.zero_()
        norm._std[0, :5] = 1.0   # Normal dims
        norm._std[0, 5:] = 0.0   # Zero-std dims (e.g., contact forces before grasp)
        norm._var[0, :5] = 1.0
        norm._var[0, 5:] = 0.0
        norm.count.fill_(1000000)

        # Feed an observation with non-zero values in zero-std dims
        x = torch.ones(1, 10) * 5.0
        out = norm(x)

        # Without fix: zero-std dims would produce 5.0 / 0.01 = 500.0
        # With fix: should be bounded
        assert out.abs().max() <= 5.0, f"Normalized output too large: {out.abs().max()}"

    def test_output_clipped_to_bounds(self) -> None:
        """Normalized output should be clipped to [-5, 5]."""
        norm = EmpiricalNormalization(shape=4, eps=0.01)
        norm._mean.zero_()
        norm._std.fill_(0.001)  # Very small std
        norm.count.fill_(1000)

        # Large observation relative to std
        x = torch.ones(1, 4) * 100.0
        out = norm(x)

        assert out.max() <= 5.0, f"Output exceeds upper clip bound: {out.max()}"
        assert out.min() >= -5.0, f"Output exceeds lower clip bound: {out.min()}"

    def test_normal_operation_unaffected(self) -> None:
        """Normal normalization (std >> eps) should work as before."""
        norm = EmpiricalNormalization(shape=4, eps=0.01)

        # Train the normalizer
        for _ in range(100):
            x = torch.randn(32, 4) * 2.0 + 1.0  # mean=1, std=2
            norm.update(x)

        # Normalize
        x = torch.randn(8, 4) * 2.0 + 1.0
        out = norm(x)

        # Should be roughly standardized (mean≈0, std≈1)
        assert out.abs().mean() < 3.0, "Normal operation should produce reasonable values"

    def test_reset_clears_statistics(self) -> None:
        """reset() should return normalizer to initial state."""
        norm = EmpiricalNormalization(shape=4, eps=0.01)

        # Train it
        for _ in range(100):
            norm.update(torch.randn(32, 4) * 5.0 + 3.0)

        assert norm.count.item() > 0
        assert not torch.allclose(norm._mean, torch.zeros_like(norm._mean))

        # Reset
        norm.reset()

        assert norm.count.item() == 0
        assert torch.allclose(norm._mean, torch.zeros_like(norm._mean))
        assert torch.allclose(norm._std, torch.ones_like(norm._std))
        assert torch.allclose(norm._var, torch.ones_like(norm._var))

    def test_no_nan_from_negative_variance(self) -> None:
        """Welford update can produce negative variance with extreme values. Std should not be NaN."""
        norm = EmpiricalNormalization(shape=2, eps=0.01)

        # Train normally first
        for _ in range(10):
            norm.update(torch.randn(32, 2))

        # Force negative variance (can happen in edge cases)
        norm._var[0, 0] = -0.1
        norm._std[0, 0] = 0.0  # sqrt(-0.1) would be NaN

        x = torch.randn(4, 2)
        out = norm(x)

        # Should not produce NaN
        assert not out.isnan().any(), f"Output contains NaN: {out}"
