# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Multi-GPU smoke tests for DDP resume stability.

These tests verify that the fixes work under simulated DDP conditions
without requiring actual multi-GPU hardware. They test the code paths
that DDP exercises (gradient averaging, parameter broadcast, etc.)

For actual multi-GPU tests, use:
    NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 python -m torch.distributed.run \
        --nproc_per_node=4 -m pytest tests/regression/test_multigpu_ddp.py
"""

import torch
import torch.nn as nn

from rsl_rl.modules.distribution import GaussianDistribution
from rsl_rl.modules.normalization import EmpiricalNormalization


class TestSimulatedDDPResume:
    """Simulate the DDP conditions that cause gradient explosion on resume."""

    def test_divergent_rank_outputs_bounded(self) -> None:
        """Simulate 4 ranks with different observation distributions.
        
        Without normalizer fix: ranks see outputs diverging by 30x.
        With fix: all ranks bounded to [-5, 5].
        """
        norm = EmpiricalNormalization(shape=20, eps=0.01)
        norm._mean.zero_()
        norm._std[0, :10] = 1.0   # Normal dims
        norm._std[0, 10:] = 0.0   # Zero-std (contact) dims
        norm.count.fill_(1_000_000)

        # Simulate 4 ranks with different observations
        rank_outputs = []
        for rank in range(4):
            obs = torch.randn(64, 20)
            # Rank 0: no contact, ranks 1-3: varying contact forces
            if rank > 0:
                obs[:, 10:] = torch.randn(64, 10) * (rank * 2.0)
            rank_outputs.append(norm(obs))

        # Max output across all ranks should be bounded
        max_vals = [out.abs().max().item() for out in rank_outputs]
        for rank, mv in enumerate(max_vals):
            assert mv <= 5.0, f"Rank {rank} output too large: {mv:.1f}"

        # Cross-rank divergence should be small
        divergence = max(max_vals) - min(max_vals)
        assert divergence < 5.0, f"Cross-rank divergence too large: {divergence:.1f}"

    def test_gradient_averaging_with_extreme_ranks(self) -> None:
        """Simulate DDP gradient averaging where some ranks have much larger gradients.
        
        This is the core mechanism: rank 0 produces small gradients (obs near mean),
        ranks 1-3 produce large gradients (obs far from mean). Averaging should
        not produce NaN.
        """
        model = nn.Linear(20, 10)
        
        # Simulate gradients from different ranks
        rank_grads = {}
        for rank in range(4):
            x = torch.randn(64, 20)
            if rank > 0:
                x = x * (rank * 3.0)  # Increasingly extreme inputs
            
            out = model(x)
            loss = out.sum()
            loss.backward()
            
            rank_grads[rank] = {
                name: param.grad.clone()
                for name, param in model.named_parameters()
            }
            model.zero_grad()

        # Average gradients (simulating DDP all_reduce)
        avg_grads = {}
        for name in rank_grads[0]:
            stacked = torch.stack([rank_grads[r][name] for r in range(4)])
            avg_grads[name] = stacked.mean(dim=0)

        # Averaged gradients should be finite
        for name, grad in avg_grads.items():
            assert torch.isfinite(grad).all(), f"Averaged gradient for {name} has non-finite values"

    def test_optimizer_skip_prevents_cascade(self) -> None:
        """Full pipeline: NaN in one rank's gradient -> skip -> weights safe -> next iter OK."""
        model = nn.Sequential(nn.Linear(10, 8), nn.ReLU(), nn.Linear(8, 4))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # Iter 1: Normal update
        loss = model(torch.randn(16, 10)).sum()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        assert torch.isfinite(grad_norm)
        optimizer.step()
        optimizer.zero_grad()

        # Iter 2: One rank has NaN (simulated by corrupting grad)
        loss = model(torch.randn(16, 10)).sum()
        loss.backward()
        list(model.parameters())[0].grad[0, 0] = float('nan')

        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(grad_norm):
            optimizer.step()
        else:
            optimizer.zero_grad()

        # Iter 3: Should still work (weights not corrupted)
        loss = model(torch.randn(16, 10)).sum()
        assert torch.isfinite(loss), "Loss should be finite after skipped iter"
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        assert torch.isfinite(grad_norm), "Gradients should be finite after skipped iter"

    def test_distribution_survives_extreme_mean(self) -> None:
        """When the actor produces extreme outputs (±9), the distribution
        should still produce valid samples and log_probs."""
        dist = GaussianDistribution(output_dim=23, init_std=1.0, std_type="scalar")

        # Extreme actor outputs (as seen on ranks 1-3)
        extreme_mean = torch.randn(32, 23) * 9.0
        dist.update(extreme_mean)

        sample = dist.sample()
        log_prob = dist.log_prob(sample)

        assert not sample.isnan().any(), "Sample should not be NaN with extreme mean"
        assert not log_prob.isnan().any(), "Log prob should not be NaN with extreme mean"
        assert torch.isfinite(log_prob).all(), "Log prob should be finite"
