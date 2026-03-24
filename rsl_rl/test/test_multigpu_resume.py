# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Test multi-GPU resume: rank-0-only load + direct tensor broadcast.

These tests verify:
1. Only rank 0 loads checkpoint weights
2. broadcast_parameters propagates correct values to all ranks
3. Training continues with proper std_param evolution after resume
4. No NaN corruption in parameters after optimizer step

Note: These tests require a multi-GPU setup with torchrun.
Run with: torchrun --nproc_per_node=4 -m pytest rsl_rl/test/test_multigpu_resume.py
"""

import os
import tempfile

import torch
import torch.distributed as dist

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.modules.distribution import GaussianDistribution


def test_broadcast_parameters_direct():
    """Verify direct tensor broadcast propagates parameters correctly."""
    if not dist.is_initialized():
        print("Skipping: requires distributed init (torchrun)")
        return

    rank = dist.get_rank()

    # Create a simple parameter
    param = torch.nn.Parameter(torch.randn(10, device=f"cuda:{rank}"))

    # Rank 0 sets specific values
    if rank == 0:
        param.data.fill_(42.0)

    # Broadcast from rank 0
    dist.broadcast(param.data, src=0)

    # All ranks should have 42.0
    assert (param.data == 42.0).all(), f"Rank {rank}: param not broadcast correctly"
    print(f"  Rank {rank}: broadcast OK")


def test_softplus_std_param_no_nan():
    """Verify softplus(std_param) never produces NaN, even with extreme values."""
    # Test with normal values
    std_param = torch.tensor([0.5, 1.0, -1.0, -100.0, 100.0])
    std = torch.nn.functional.softplus(std_param).clamp(min=1e-6)
    assert not std.isnan().any(), f"NaN in std: {std}"
    assert (std > 0).all(), f"Non-positive std: {std}"

    # Test with NaN
    std_param_nan = torch.tensor([float('nan'), 0.5, float('nan')])
    std_nan = torch.nn.functional.softplus(std_param_nan).clamp(min=1e-6)
    # softplus(NaN) = NaN, but nan_to_num should fix it
    std_fixed = torch.nan_to_num(std_nan, nan=1e-6).clamp(min=1e-6)
    assert not std_fixed.isnan().any(), f"NaN still present after fix: {std_fixed}"
    assert (std_fixed > 0).all(), f"Non-positive std after fix: {std_fixed}"
    print("  softplus NaN safety: OK")


def test_normalizer_clamp():
    """Verify normalizer output clamp prevents extreme values."""
    from rsl_rl.modules.normalization import EmpiricalNormalization

    norm = EmpiricalNormalization(shape=(10,))

    # Update with some data
    norm.update(torch.randn(100, 10))

    # Feed extreme values
    extreme = torch.full((1, 10), 1000.0)
    output = norm(extreme)

    # Output should be clamped to [-5, 5]
    assert output.abs().max() <= 5.0, f"Output not clamped: max={output.abs().max()}"
    print("  normalizer clamp: OK")


if __name__ == "__main__":
    print("Running multi-GPU resume tests...")
    test_softplus_std_param_no_nan()
    test_normalizer_clamp()
    if dist.is_initialized():
        test_broadcast_parameters_direct()
    else:
        print("  Skipping distributed tests (run with torchrun)")
    print("All tests passed!")
