# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for distribution bug fixes: softplus std, NaN resilience."""

import torch

from rsl_rl.modules.distribution import GaussianDistribution


class TestGaussianDistributionSoftplusFix:
    """Tests for the softplus + clamp fix on scalar std_type."""

    def test_scalar_std_always_positive(self) -> None:
        """Scalar std should never produce negative or zero values, even with extreme std_param."""
        dist = GaussianDistribution(output_dim=4, init_std=1.0, std_type="scalar")
        mean = torch.zeros(1, 4)

        # Force std_param to extreme negative values (simulating optimizer corruption)
        dist.std_param.data.fill_(-1000.0)
        dist.update(mean)

        # std should still be positive
        assert (dist.std > 0).all(), f"std has non-positive values: {dist.std}"

    def test_scalar_std_positive_after_nan_param(self) -> None:
        """If std_param becomes NaN (from gradient explosion), softplus(NaN) = NaN.
        The clamp should handle this - but NaN > min is False, so clamp alone won't fix NaN.
        This test documents the behavior."""
        dist = GaussianDistribution(output_dim=4, init_std=1.0, std_type="scalar")
        mean = torch.zeros(1, 4)

        dist.std_param.data.fill_(float('nan'))
        dist.update(mean)

        # softplus(NaN) = NaN, clamp(NaN, min=1e-6) = NaN
        # This is expected - NaN params need to be caught earlier (optimizer skip)
        assert dist.std.isnan().all(), "softplus(NaN) should produce NaN (caught by optimizer skip)"

    def test_scalar_std_underflow_protection(self) -> None:
        """softplus(-500) underflows to 0.0 in float32. The clamp should prevent this."""
        dist = GaussianDistribution(output_dim=4, init_std=1.0, std_type="scalar")
        mean = torch.zeros(1, 4)

        dist.std_param.data.fill_(-500.0)
        dist.update(mean)

        assert (dist.std > 0).all(), f"std should be clamped above zero, got {dist.std.min()}"
        assert (dist.std >= 1e-6).all(), f"std should be >= 1e-6, got {dist.std.min()}"

    def test_sample_with_negative_std_param(self) -> None:
        """Sampling should succeed even when std_param is very negative."""
        dist = GaussianDistribution(output_dim=4, init_std=1.0, std_type="scalar")
        mean = torch.randn(8, 4)

        dist.std_param.data.fill_(-100.0)
        dist.update(mean)

        # Should not raise RuntimeError: normal expects all elements of std >= 0.0
        sample = dist.sample()
        assert sample.shape == (8, 4)
        assert not sample.isnan().any(), "Sample should not contain NaN"

    def test_checkpoint_resume_different_scale(self) -> None:
        """Simulate resume: load a checkpoint std_param, verify it works with softplus."""
        dist = GaussianDistribution(output_dim=23, init_std=1.0, std_type="scalar")

        # Simulate loaded checkpoint values (typical range 1.0-1.6)
        checkpoint_std = torch.tensor([1.18, 1.25, 1.56, 1.10, 1.33] + [1.2] * 18)
        dist.std_param.data.copy_(checkpoint_std)

        mean = torch.randn(32, 23)
        dist.update(mean)

        # softplus shifts the effective std, but it should be positive and reasonable
        assert (dist.std > 0).all()
        assert (dist.std < 10).all(), f"std unreasonably large: {dist.std.max()}"

        # Should be able to sample and compute log_prob
        sample = dist.sample()
        log_prob = dist.log_prob(sample)
        assert not sample.isnan().any()
        assert not log_prob.isnan().any()
