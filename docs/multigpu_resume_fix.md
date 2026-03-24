# Multi-GPU Resume Fix

## Problem

When resuming training from a checkpoint in multi-GPU (torchrun) mode,
`load_state_dict` silently fails on some GPU ranks. All model parameters
(weights, biases, normalizer stats, distribution std_param) stay at their
initialization values instead of being loaded from the checkpoint.

Additionally, `broadcast_object_list` (which uses Python pickling) also
fails to propagate parameters to the affected ranks.

This consistently affects rank 2 (cuda:2) in our 4-GPU setup but may
affect different ranks on other hardware.

## Root Cause

Unknown PyTorch/torchrun issue with how processes are forked and CUDA
contexts are initialized. The `load_state_dict` call completes without
error (even with `strict=True`) but the underlying tensor data is not
updated on the affected rank.

## Fix

Three changes in `on_policy_runner.py` and `ppo.py`:

1. **Rank-0-only checkpoint load**: Only rank 0 loads model weights from
   the checkpoint file. Other ranks skip `load_state_dict` entirely.

2. **Direct tensor broadcast**: `broadcast_parameters()` now uses
   `torch.distributed.broadcast()` per-tensor instead of
   `broadcast_object_list()`. This reliably propagates parameters to
   all ranks.

3. **Skip optimizer state on multi-GPU resume**: Adam optimizer momentum
   buffers are NOT restored. The optimizer re-learns momentum from
   scratch, avoiding stale state mismatches between ranks.

## Impact

- Resume from checkpoint works correctly on all ranks
- No NaN parameter corruption after first optimizer step
- `std_param` (action distribution) properly evolves during training
- Slight performance cost from relearning optimizer momentum (~10-20 iters)

## Testing

```bash
# Run multi-GPU resume regression test
python -m pytest rsl_rl/test/test_multigpu_resume.py -v
```
