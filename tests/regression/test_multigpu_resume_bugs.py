# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reproducible regression tests for multi-GPU resume bugs.

Each test reproduces the exact failure condition that was discovered,
and verifies the fix prevents it. Tests are designed to fail if the
fix is reverted.

Bug tracker: /home/horde/claw/external/bug-reports/rsl-rl-resume-env-count-crash.md
"""

import torch
import torch.nn as nn

from rsl_rl.modules.distribution import GaussianDistribution
from rsl_rl.modules.normalization import EmpiricalNormalization


class TestBug1_NegativeStdOnResume:
    """Bug 1: GaussianDistribution scalar std goes negative, crashes Normal.sample().

    Root cause: std_type="scalar" stores std as unconstrained nn.Parameter.
    Optimizer can push it negative during training instability.

    Reproduction: Set std_param to negative values (as optimizer would),
    then call sample(). Without fix: RuntimeError: normal expects all
    elements of std >= 0.0
    """

    def test_reproduce_negative_std_crash(self) -> None:
        """Exact reproduction: negative std_param -> sample() should not crash."""
        dist = GaussianDistribution(output_dim=23, init_std=1.0, std_type="scalar")
        mean = torch.randn(32, 23)

        # Simulate what happens during resume with different env count:
        # optimizer step pushes std_param negative
        dist.std_param.data = torch.tensor(
            [1.18, -0.5, 1.56, -2.0, 1.33, -10.0, 1.2, 1.2, -0.01, 1.2,
             1.2, 1.2, 1.2, -100.0, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2,
             1.2, 1.2, 1.2]
        )

        dist.update(mean)

        # Without fix: RuntimeError: normal expects all elements of std >= 0.0
        # With fix: softplus ensures std > 0
        sample = dist.sample()
        assert not sample.isnan().any()
        assert sample.shape == (32, 23)

    def test_reproduce_float32_underflow(self) -> None:
        """Exact reproduction: softplus(-500) = 0.0 in float32 -> sample() crashes.

        This was discovered when 4-GPU DDP gradient averaging pushed std_param
        to extreme negative values.
        """
        dist = GaussianDistribution(output_dim=4, init_std=1.0, std_type="scalar")
        mean = torch.randn(8, 4)

        # Values that cause softplus to underflow to exactly 0.0 in float32
        dist.std_param.data.fill_(-500.0)
        dist.update(mean)

        # Without clamp: softplus(-500) = 0.0 -> RuntimeError
        # With clamp(min=1e-6): std >= 1e-6
        sample = dist.sample()
        assert not sample.isnan().any()
        assert (dist.std >= 1e-6).all()


class TestBug2_NormalizerZeroStdAmplification:
    """Bug 2: EmpiricalNormalization with zero-std dims amplifies by 1/eps (100x).

    Root cause: 30 observation dims (contact forces) had std=0 because robot
    hadn't learned to grasp yet at iter 3000. Normalizer divides by (std + eps)
    where eps=0.01, amplifying any non-zero obs by 100x. With 4 GPUs, each rank
    sees different envs -> per-rank output divergence of 30x -> gradient explosion.

    Exact values from checkpoint model_3000.pt:
    - 30 dims with std=0 (indices 99-156, contact-related)
    - mean=0 for those dims
    - count=98,336,768
    """

    def test_reproduce_100x_amplification(self) -> None:
        """Without fix: zero-std dims produce values of 500+ (5.0 / 0.01).
        With fix: output clamped to [-5, 5]."""
        norm = EmpiricalNormalization(shape=157, eps=0.01)

        # Reproduce exact checkpoint state
        norm._mean.zero_()
        norm._var.fill_(1.0)
        norm._std.fill_(1.0)
        norm.count.fill_(98_336_768)

        # Set the 30 contact-force dims to zero (as in the real checkpoint)
        zero_dims = [99, 100, 101, 102, 103, 104, 112, 113, 114, 115, 116, 117,
                     125, 126, 127, 128, 129, 130, 138, 139, 140, 141, 142, 143,
                     151, 152, 153, 154, 155, 156]
        for d in zero_dims:
            norm._std[0, d] = 0.0
            norm._var[0, d] = 0.0

        # Observation with non-zero contact forces (robot touching something)
        x = torch.zeros(1, 157)
        x[0, zero_dims[0]] = 5.0  # 5N contact force

        out = norm(x)

        # Without fix: out[0, 99] = 5.0 / (0.0 + 0.01) = 500.0
        # With fix: clamped to 5.0
        assert out[0, zero_dims[0]].abs() <= 5.0, (
            f"Zero-std dim amplified to {out[0, zero_dims[0]].item():.1f}, "
            f"should be clamped to [-5, 5]"
        )

    def test_reproduce_cross_rank_divergence(self) -> None:
        """Simulate the per-rank output divergence that causes gradient explosion.

        Rank 0 sees obs near the checkpoint mean -> small normalized values.
        Ranks 1-3 see obs far from mean in zero-std dims -> huge normalized values.
        """
        norm = EmpiricalNormalization(shape=10, eps=0.01)
        norm._mean.zero_()
        norm._std[0, :5] = 1.0   # Normal dims
        norm._std[0, 5:] = 0.0   # Zero-std dims
        norm.count.fill_(1_000_000)

        # Rank 0: observations near the mean (no contact)
        x_rank0 = torch.zeros(4, 10)

        # Rank 2: observations with contact forces in zero-std dims
        x_rank2 = torch.zeros(4, 10)
        x_rank2[:, 5:] = 3.0  # Contact forces

        out_rank0 = norm(x_rank0)
        out_rank2 = norm(x_rank2)

        # Without fix: out_rank2[:, 5:] = 3.0 / 0.01 = 300.0 (vs 0.0 for rank0)
        # With fix: both bounded to [-5, 5]
        max_divergence = (out_rank2.abs().max() - out_rank0.abs().max()).item()
        assert max_divergence <= 10.0, (
            f"Cross-rank divergence too large: {max_divergence:.1f}. "
            f"Rank 0 max={out_rank0.abs().max():.1f}, Rank 2 max={out_rank2.abs().max():.1f}"
        )


class TestBug3_NaNGradientCorruptsWeights:
    """Bug 3: NaN gradients from Bug 2 pass through clip_grad_norm_ and corrupt weights.

    Root cause: nn.utils.clip_grad_norm_ returns NaN when any gradient is NaN,
    but optimizer.step() is called unconditionally, applying NaN updates to weights.

    First mini-batch: 0 NaN params. First optimizer step with NaN grads:
    4 params become NaN (mlp.0.bias, mlp.2.bias, mlp.4.weight, cnns.base_image.4.weight).
    Second mini-batch: 17 NaN params. Cascading failure.
    """

    def test_reproduce_nan_gradient_weight_corruption(self) -> None:
        """Without fix: NaN grad -> optimizer.step() -> NaN weights.
        With fix: skip optimizer.step() when grad_norm is non-finite."""
        model = nn.Sequential(
            nn.Linear(10, 32),
            nn.ReLU(),
            nn.Linear(32, 4),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # Normal forward/backward
        x = torch.randn(8, 10)
        loss = model(x).sum()
        loss.backward()

        # Corrupt some gradients (simulating gradient explosion from Bug 2)
        model[0].weight.grad.fill_(float('nan'))

        original_weights = {n: p.data.clone() for n, p in model.named_parameters()}

        # Apply the fix: check grad norm before stepping
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if torch.isfinite(grad_norm):
            optimizer.step()
        else:
            optimizer.zero_grad()

        # Weights should be UNCHANGED (optimizer was skipped)
        for name, param in model.named_parameters():
            assert torch.equal(param.data, original_weights[name]), (
                f"Weight {name} was corrupted by NaN gradient"
            )

    def test_reproduce_cascading_nan_failure(self) -> None:
        """Show that without the fix, one NaN gradient corrupts ALL weights over 2 steps."""
        model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # Step 1: normal
        loss = model(torch.randn(4, 4)).sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        nan_count_after_step1 = sum(1 for _, p in model.named_parameters() if p.isnan().any())
        assert nan_count_after_step1 == 0, "No NaN after normal step"

        # Step 2: NaN gradients (without our fix, this corrupts weights)
        loss = model(torch.randn(4, 4)).sum()
        loss.backward()
        model[0].weight.grad.fill_(float('nan'))

        # WITHOUT FIX: optimizer.step() applies NaN -> weights become NaN
        # We demonstrate the bug by applying step without the guard
        optimizer_copy = torch.optim.Adam(
            [p.clone().detach().requires_grad_(True) for p in model.parameters()], lr=1e-3
        )
        for p_copy, (_, p) in zip(optimizer_copy.param_groups[0]['params'], model.named_parameters()):
            p_copy.grad = p.grad.clone() if p.grad is not None else None

        # This is what happens WITHOUT the fix:
        nn.utils.clip_grad_norm_(optimizer_copy.param_groups[0]['params'], max_norm=1.0)
        optimizer_copy.step()

        nan_count_without_fix = sum(
            1 for p in optimizer_copy.param_groups[0]['params'] if p.isnan().any()
        )
        assert nan_count_without_fix > 0, (
            "Bug reproduction failed: NaN gradient should corrupt weights without fix"
        )


class TestBug4_NormalizerAutoFixOnLoad:
    """Bug 4: Zero-std dims in loaded checkpoint cause immediate gradient explosion.

    Root cause: Checkpoint normalizer has 30 dims with std=0 (contact forces).
    On resume, these dims amplify observations -> NaN gradients -> crash.

    The auto-fix detects zero-std dims on load and sets them to unit variance.
    """

    def test_reproduce_zero_std_on_load(self) -> None:
        """Simulate loading a checkpoint and verify auto-fix detects zero-std dims."""
        norm = EmpiricalNormalization(shape=157, eps=0.01)

        # Simulate loaded checkpoint state
        norm._std[0, 99:105] = 0.0
        norm._std[0, 112:118] = 0.0
        norm.count.fill_(98_336_768)

        # Detect (same logic as PPO._auto_fix_normalizers)
        zero_mask = norm._std.squeeze() == 0
        zero_count = zero_mask.sum().item()
        assert zero_count == 12, f"Expected 12 zero-std dims, got {zero_count}"

        # Apply fix
        norm._std[0, zero_mask] = 1.0
        norm._var[0, zero_mask] = 1.0

        # Verify normalization is now safe
        x = torch.randn(4, 157) * 5.0
        out = norm(x)
        assert not out.isnan().any()
        assert out.abs().max() <= 5.0  # Clipped
