# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Unit and Blackhole autograd tests for token-level ``RolloutBatch.loss_mask``."""

from __future__ import annotations

import numpy as np
import pytest
import ttml
import ttnn
from ttml.trainers.grpo_trainer import grpo_trainer, rollout_batch_source


@pytest.mark.requires_device
def test_rollout_batch_loss_mask_layout_validation_and_device_gradients(expect_error):
    prompts = [[10, 11, 12], [20, 21]]
    completions = [[101, 102, 900, 901, 103], [201, 202, 203]]
    token_lps = [[-0.2, -0.3, 0.0, 0.0, -0.4], [-0.1, -0.2, -0.3]]
    token_masks = [[1.0, 1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]

    padded_lps = rollout_batch_source.pad_logprobs(completions, token_lps, width=6)
    padded_mask = rollout_batch_source.pad_loss_mask(completions, token_masks, width=6)
    rb = grpo_trainer.RolloutBatch(
        weight_version=1,
        prompts=prompts,
        completions=completions,
        logprobs=padded_lps,
        loss_mask=padded_mask,
    )
    rollout_batch_source.validate_rollout_batch(rb, num_prompts=2, num_generations=1, max_completion_length=6)

    inputs, targets, mask_np, Tp = grpo_trainer.layout_microbatch(
        prompts, completions, pad_token=0, loss_mask_rows=rb.loss_mask
    )
    assert mask_np[0, :8].tolist() == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    assert targets[0, 2:7].tolist() == [101, 102, 900, 901, 103]
    assert inputs[0, 4:7].tolist() == [102, 900, 901]
    assert mask_np[1, :5].tolist() == [0.0, 1.0, 1.0, 1.0, 0.0]

    old_np = grpo_trainer.place_old_nlog_probs(prompts, completions, rb.logprobs, Tp)
    new_np = old_np.copy()
    new_np[0, 4] = 99.0
    new_np[0, 5] = 99.0
    adv_np = np.array([1.0, -1.0], dtype=np.float32)
    mismatch, clipped = grpo_trainer.clipping_stats(old_np, new_np, mask_np, adv_np, eps=0.2)
    assert mismatch.size == 6
    assert float(mismatch.max()) == pytest.approx(0.0)
    assert float(clipped.mean()) == pytest.approx(0.0)

    # Real Blackhole autograd check: masked-out observation tokens (cols 4, 5 on row 0) must get
    # exact 0.0 gradient even with large log-prob perturbation, while assistant tokens get non-zero grad.
    nlog_old = ttml.autograd.Tensor.from_numpy(old_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    nlog_old.set_requires_grad(False)
    nlog_new = ttml.autograd.Tensor.from_numpy(new_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    nlog_new.set_requires_grad(True)
    mask_t = ttml.autograd.Tensor.from_numpy(mask_np, ttnn.Layout.ROW_MAJOR, ttnn.DataType.BFLOAT16)
    mask_t.set_requires_grad(False)
    adv_val = grpo_trainer.upload_micro_advantages(adv_np, None, 1)
    adv_t = ttml.autograd.create_tensor(adv_val, requires_grad=False)

    loss = grpo_trainer.GRPOTrainer._compute_grpo_loss(
        None, nlog_old, nlog_new, mask_t, adv_t, 2, 0.2, ddp_world_size=1
    )
    loss.backward(retain_graph=False)
    grad = ttnn.to_torch(nlog_new.get_grad()).float().numpy()
    ttml.autograd.AutoContext.get_instance().reset_graph()

    assert float(grad[0, 4]) == 0.0
    assert float(grad[0, 5]) == 0.0
    assert float(grad[0, 0]) == 0.0
    assert float(grad[0, 1]) == 0.0
    assert np.all(np.abs(grad[0, [2, 3, 6]]) > 0.0)
    assert np.all(np.abs(grad[1, [1, 2, 3]]) > 0.0)

    bad_mask = padded_mask.copy()
    bad_mask[0, 0] = 0.5
    bad_rb = grpo_trainer.RolloutBatch(
        weight_version=1, prompts=prompts, completions=completions, logprobs=padded_lps, loss_mask=bad_mask
    )
    with expect_error(RuntimeError, "loss_mask values must be binary"):
        rollout_batch_source.validate_rollout_batch(bad_rb, num_prompts=2, num_generations=1, max_completion_length=6)

    # Sentinel NaN/-inf log-probs on masked-out observation tokens validate cleanly and do not poison clipping_stats.
    sentinel_lps = rollout_batch_source.pad_logprobs(
        completions, [[-0.2, -0.3, float("nan"), float("-inf"), -0.4], [-0.1, -0.2, -0.3]], width=6
    )
    sentinel_rb = grpo_trainer.RolloutBatch(
        weight_version=1, prompts=prompts, completions=completions, logprobs=sentinel_lps, loss_mask=padded_mask
    )
    rollout_batch_source.validate_rollout_batch(sentinel_rb, num_prompts=2, num_generations=1, max_completion_length=6)
    sentinel_old = grpo_trainer.place_old_nlog_probs(prompts, completions, sentinel_rb.logprobs, Tp)
    mismatch_s, clipped_s = grpo_trainer.clipping_stats(sentinel_old, new_np, mask_np, adv_np, eps=0.2)
    assert np.all(np.isfinite(mismatch_s))
    assert mismatch_s.size == 6
    assert float(clipped_s.mean()) == pytest.approx(0.0)

    # MPI wire encoder refuses silent loss_mask drops.
    with expect_error(NotImplementedError, "loss_mask"):
        rollout_batch_source.encode_rollout(rb)
