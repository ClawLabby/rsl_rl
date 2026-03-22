# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for checkpoint compatibility with softplus std initialization.

Verifies that checkpoints saved with the old code (std_param = init_std)
work correctly with the new code (std_param = inverse_softplus(init_std),
effective std = softplus(std_param)).
"""

import torch

from rsl_rl.modules.distribution import GaussianDistribution


class TestCheckpointCompatibility:
    """Tests for loading old checkpoints into new softplus-based distribution."""

    def test_old_checkpoint_std_values(self) -> None:
        """Old checkpoint has std_param in [1.0, 1.6] range. New code applies
        softplus, so effective std will be softplus(1.18) ≈ 1.45, not 1.18.
        This is expected and should not crash."""
        dist = GaussianDistribution(output_dim=23, init_std=1.0, std_type="scalar")

        # Simulate loading an old checkpoint
        old_checkpoint_std = torch.tensor(
            [1.18, 1.25, 1.56, 1.10, 1.33, 1.44, 1.20, 1.15, 1.38, 1.29,
             1.22, 1.31, 1.17, 1.42, 1.35, 1.28, 1.19, 1.40, 1.23, 1.36,
             1.14, 1.27, 1.55]
        )
        dist.std_param.data.copy_(old_checkpoint_std)

        mean = torch.randn(32, 23)
        dist.update(mean)

        # Effective std should be softplus(old_values) — slightly higher than original
        effective_std = dist.std[0]
        assert (effective_std > old_checkpoint_std).all(), (
            "softplus should increase the effective std vs raw param values"
        )
        assert (effective_std < 2.0).all(), "Effective std should be reasonable"

        # Training should work — sample and compute loss
        sample = dist.sample()
        log_prob = dist.log_prob(sample)
        assert not sample.isnan().any()
        assert not log_prob.isnan().any()

    def test_new_init_produces_exact_requested_std(self) -> None:
        """New code initializes with inverse_softplus so softplus(param) = init_std."""
        for target_std in [0.5, 1.0, 1.5, 2.0, 3.0]:
            dist = GaussianDistribution(output_dim=4, init_std=target_std, std_type="scalar")
            mean = torch.zeros(1, 4)
            dist.update(mean)

            assert torch.allclose(dist.std, torch.full((1, 4), target_std), atol=1e-5), (
                f"init_std={target_std}, got effective std={dist.std[0, 0].item():.6f}"
            )

    def test_log_std_type_unchanged(self) -> None:
        """Log std_type should be completely unaffected by the softplus change."""
        for target_std in [0.5, 1.0, 2.0]:
            dist = GaussianDistribution(output_dim=4, init_std=target_std, std_type="log")
            mean = torch.zeros(1, 4)
            dist.update(mean)

            assert torch.allclose(dist.std, torch.full((1, 4), target_std), atol=1e-5), (
                f"Log std_type should produce exact init_std={target_std}"
            )

    def test_mixed_checkpoint_and_new_init(self) -> None:
        """Simulate: create new model, load old actor weights, train continues."""
        # New model (with inverse_softplus init)
        dist_new = GaussianDistribution(output_dim=10, init_std=1.0, std_type="scalar")

        # Old checkpoint values (raw, not inverse_softplus'd)
        old_state = {"std_param": torch.full((10,), 1.3)}
        dist_new.load_state_dict(old_state, strict=False)

        mean = torch.randn(16, 10)
        dist_new.update(mean)

        # Should work, just with different effective std
        sample = dist_new.sample()
        assert not sample.isnan().any()

        # Effective std = softplus(1.3) ≈ 1.62
        assert (dist_new.std > 1.5).all()
        assert (dist_new.std < 1.8).all()
