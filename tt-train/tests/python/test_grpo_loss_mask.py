# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Unit and Blackhole autograd tests for token-level ``RolloutBatch.loss_mask``."""

from __future__ import annotations

import types

import numpy as np
import pytest
import ttml
import ttnn
from ttml.trainers.grpo_trainer import grpo_trainer, rollout_batch_source


def _make_minimal_trainer(epsilon: float = 0.2, max_completion_length: int = 6) -> grpo_trainer.GRPOTrainer:
    trainer = grpo_trainer.GRPOTrainer.__new__(grpo_trainer.GRPOTrainer)
    trainer.config = types.SimpleNamespace(
        epsilon=epsilon,
        loss_type="grpo",
        max_completion_length=max_completion_length,
        num_generations=2,
    )
    trainer._batch_layout = types.SimpleNamespace(
        mapper=None,
        num_shards=1,
        grad_sync_world_size=1,
    )
    return trainer


@pytest.mark.requires_device
def test_rollout_batch_loss_mask_layout_validation_and_device_gradients():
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

    # loss_mask=None parity against an all-ones loss_mask in layout_microbatch.
    ones_mask = rollout_batch_source.pad_loss_mask(completions, [[1.0] * len(c) for c in completions], width=6)
    in_none, tgt_none, mask_none, tp_none = grpo_trainer.layout_microbatch(
        prompts, completions, pad_token=0, loss_mask_rows=None
    )
    in_ones, tgt_ones, mask_ones, tp_ones = grpo_trainer.layout_microbatch(
        prompts, completions, pad_token=0, loss_mask_rows=ones_mask
    )
    assert tp_none == tp_ones
    assert np.array_equal(in_none, in_ones)
    assert np.array_equal(tgt_none, tgt_ones)
    assert np.array_equal(mask_none, mask_ones)

    # Real Blackhole autograd check through _compute_loss_and_backward with sentinel
    # NaN, -inf, and -100.0 logprobs on loss_mask == 0 positions for BOTH adv > 0 and adv < 0.
    trainer = _make_minimal_trainer(epsilon=0.2, max_completion_length=6)
    sentinel_lps = rollout_batch_source.pad_logprobs(
        completions,
        [[-0.2, -0.3, float("nan"), float("-inf"), -0.4], [-0.1, -100.0, -0.3]],
        width=6,
    )
    sentinel_mask = rollout_batch_source.pad_loss_mask(
        completions,
        [[1.0, 1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 1.0]],
        width=6,
    )
    sentinel_rb = grpo_trainer.RolloutBatch(
        weight_version=1,
        prompts=prompts,
        completions=completions,
        logprobs=sentinel_lps,
        loss_mask=sentinel_mask,
    )
    rollout_batch_source.validate_rollout_batch(sentinel_rb, num_prompts=2, num_generations=1, max_completion_length=6)
    _, _, smask_np, sTp = grpo_trainer.layout_microbatch(
        prompts, completions, pad_token=0, loss_mask_rows=sentinel_rb.loss_mask
    )
    sentinel_old = grpo_trainer.place_old_nlog_probs(prompts, completions, sentinel_rb.logprobs, sTp)
    new_np = np.where(smask_np > 0, sentinel_old + 0.05, np.float32(0.5)).astype(np.float32)

    # Unmasked tokens: (0, 2) ratio=exp(+0.3)>1.2, (0, 3) ratio=exp(-0.05), (0, 6) ratio=exp(-0.3)<0.8,
    #                  (1, 1) ratio=exp(+0.3)>1.2, (1, 3) ratio=exp(-0.05).
    clip_new_np = new_np.copy()
    clip_new_np[0, 2] = sentinel_old[0, 2] - 0.3
    clip_new_np[0, 6] = sentinel_old[0, 6] + 0.3
    clip_new_np[1, 1] = sentinel_old[1, 1] - 0.3

    # compute_tis_weights must sanitize NaN/-inf sentinels on mask == 0 without FP errors.
    prox_np = np.where(smask_np > 0, sentinel_old - 0.1, np.float32("nan")).astype(np.float32)
    prox_np[0, 5] = np.float32("-inf")
    prox_np[0, 2] = sentinel_old[0, 2] - 1.5  # exp(1.5) > cap=2.0 -> capped at 2.0
    with np.errstate(invalid="raise", over="raise"):
        tis = grpo_trainer.compute_tis_weights(sentinel_old, prox_np, smask_np, cap=2.0)
    assert np.all(np.isfinite(tis))
    assert np.all(tis[smask_np == 0] == 0.0)
    expected_exp = float(np.exp(np.float32(0.1)))
    assert np.allclose(tis[smask_np > 0], [2.0, expected_exp, expected_exp, expected_exp, expected_exp])

    expected_clipped = [
        ([1.0, -1.0], [True, False, False, False, False]),
        ([-1.0, 1.0], [False, False, True, True, False]),
    ]
    for adv_pair, exp_clip in expected_clipped:
        adv_np = np.array(adv_pair, dtype=np.float32)
        with np.errstate(invalid="raise", over="raise"):
            clipped = grpo_trainer.clipping_stats(sentinel_old, clip_new_np, smask_np, adv_np, eps=0.2)
        assert clipped.tolist() == exp_clip

        nlog_new = ttml.autograd.Tensor.from_numpy(new_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        nlog_new.set_requires_grad(True)
        trainer._compute_loss_and_backward(nlog_new, smask_np, sentinel_old, adv_np, global_len=2)
        grad = ttnn.to_torch(nlog_new.get_grad()).float().numpy()
        assert np.all(np.isfinite(grad))
        # Masked-out observation positions and prompt/pad positions must have exact 0.0 grad.
        assert float(grad[0, 4]) == 0.0
        assert float(grad[0, 5]) == 0.0
        assert float(grad[0, 0]) == 0.0
        assert float(grad[0, 1]) == 0.0
        assert float(grad[1, 2]) == 0.0  # -100.0 masked position
        # Unmasked assistant tokens receive non-zero gradients.
        assert np.all(np.abs(grad[0, [2, 3, 6]]) > 0.0)
        assert np.all(np.abs(grad[1, [1, 3]]) > 0.0)

    # All-zero loss_mask row validates cleanly, gives 0 clipped stats and 0 grad on that row.
    zero_row_mask = rollout_batch_source.pad_loss_mask(
        completions,
        [[0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
        width=6,
    )
    zero_rb = grpo_trainer.RolloutBatch(
        weight_version=1,
        prompts=prompts,
        completions=completions,
        logprobs=padded_lps,
        loss_mask=zero_row_mask,
    )
    rollout_batch_source.validate_rollout_batch(zero_rb, num_prompts=2, num_generations=1, max_completion_length=6)
    _, _, zmask_np, zTp = grpo_trainer.layout_microbatch(
        prompts, completions, pad_token=0, loss_mask_rows=zero_rb.loss_mask
    )
    zold_np = grpo_trainer.place_old_nlog_probs(prompts, completions, zero_rb.logprobs, zTp)
    znew_np = (zold_np + 0.05).astype(np.float32)
    zadv_np = np.array([1.0, -1.0], dtype=np.float32)
    assert grpo_trainer.clipping_stats(zold_np, znew_np, zmask_np, zadv_np, eps=0.2).size == 3
    z_all_zero_mask = np.zeros_like(zmask_np)
    assert grpo_trainer.clipping_stats(zold_np, znew_np, z_all_zero_mask, zadv_np, eps=0.2).size == 0

    znlog_new = ttml.autograd.Tensor.from_numpy(znew_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    znlog_new.set_requires_grad(True)
    trainer._compute_loss_and_backward(znlog_new, zmask_np, zold_np, zadv_np, global_len=2)
    zgrad = ttnn.to_torch(znlog_new.get_grad()).float().numpy()
    assert np.all(np.isfinite(zgrad))
    assert np.all(zgrad[0] == 0.0)
    assert np.all(np.abs(zgrad[1, [1, 2, 3]]) > 0.0)

    # encode_rollout preserves unpadded loss_mask alongside completions and logprobs.
    encoded = rollout_batch_source.encode_rollout(rb)
    assert encoded["loss_mask"] == token_masks


def test_loss_mask_validation_pad_errors_and_precomputed_advantages(expect_error):
    prompts = [[10, 11], [20, 21]]
    completions = [[101, 102, 103], [201, 202]]
    padded_lps = rollout_batch_source.pad_logprobs(completions, [[-0.1, -0.2, -0.3], [-0.4, -0.5]], width=4)

    # pad_loss_mask error paths.
    with expect_error(RuntimeError, "loss-mask rows"):
        rollout_batch_source.pad_loss_mask(completions, [[1.0, 1.0, 1.0]], width=4)
    with expect_error(RuntimeError, "mask entries"):
        rollout_batch_source.pad_loss_mask(completions, [[1.0, 1.0], [1.0, 1.0]], width=4)
    with expect_error(RuntimeError, "max_completion_length"):
        rollout_batch_source.pad_loss_mask(completions, [[1.0, 1.0, 1.0], [1.0, 1.0]], width=2)

    # validate_rollout_batch shape, dtype, and binary checks.
    bad_shape = grpo_trainer.RolloutBatch(
        weight_version=1,
        prompts=prompts,
        completions=completions,
        logprobs=padded_lps,
        loss_mask=np.ones((2, 3), dtype=np.float32),
    )
    with expect_error(RuntimeError, "float32 array"):
        rollout_batch_source.validate_rollout_batch(
            bad_shape, num_prompts=2, num_generations=1, max_completion_length=4
        )

    bad_dtype = grpo_trainer.RolloutBatch(
        weight_version=1,
        prompts=prompts,
        completions=completions,
        logprobs=padded_lps,
        loss_mask=np.ones((2, 4), dtype=np.float64),
    )
    with expect_error(RuntimeError, "float32 array"):
        rollout_batch_source.validate_rollout_batch(
            bad_dtype, num_prompts=2, num_generations=1, max_completion_length=4
        )

    bad_val = grpo_trainer.RolloutBatch(
        weight_version=1,
        prompts=prompts,
        completions=completions,
        logprobs=padded_lps,
        loss_mask=np.full((2, 4), 0.5, dtype=np.float32),
    )
    with expect_error(RuntimeError, "loss_mask values must be binary"):
        rollout_batch_source.validate_rollout_batch(bad_val, num_prompts=2, num_generations=1, max_completion_length=4)

    # Unmasked (loss_mask == 1.0) NaN or > 1e-3 logprobs are still rejected when loss_mask is set.
    valid_mask = rollout_batch_source.pad_loss_mask(completions, [[1.0, 0.0, 1.0], [1.0, 1.0]], width=4)
    unmasked_nan_lps = rollout_batch_source.pad_logprobs(
        completions, [[float("nan"), float("-inf"), -0.3], [-0.4, -0.5]], width=4
    )
    bad_unmasked_nan = grpo_trainer.RolloutBatch(
        weight_version=1,
        prompts=prompts,
        completions=completions,
        logprobs=unmasked_nan_lps,
        loss_mask=valid_mask,
    )
    with expect_error(RuntimeError, "invalid behavior log-probs"):
        rollout_batch_source.validate_rollout_batch(
            bad_unmasked_nan, num_prompts=2, num_generations=1, max_completion_length=4
        )

    unmasked_pos_lps = rollout_batch_source.pad_logprobs(completions, [[-0.1, 1.0, -0.3], [0.01, -0.5]], width=4)
    bad_unmasked_pos = grpo_trainer.RolloutBatch(
        weight_version=1,
        prompts=prompts,
        completions=completions,
        logprobs=unmasked_pos_lps,
        loss_mask=valid_mask,
    )
    with expect_error(RuntimeError, "invalid behavior log-probs"):
        rollout_batch_source.validate_rollout_batch(
            bad_unmasked_pos, num_prompts=2, num_generations=1, max_completion_length=4
        )

    # Precomputed advantages branch in GRPOTrainer._resolve_advantages.
    trainer = _make_minimal_trainer()
    rb_ok = grpo_trainer.RolloutBatch(
        weight_version=1,
        prompts=prompts,
        completions=completions,
        logprobs=padded_lps,
    )
    rewards = np.array([1.0, 3.0], dtype=np.float32)

    scored_pre = rollout_batch_source.ScoredRolloutBatch(
        rollout=rb_ok,
        rewards=rewards,
        reward_components={},
        generation_time_s=0.1,
        reward_time_s=0.0,
        advantages=np.array([-0.5, 0.5], dtype=np.float32),
    )
    assert np.allclose(trainer._resolve_advantages(scored_pre), [-0.5, 0.5])

    scored_none = rollout_batch_source.ScoredRolloutBatch(
        rollout=rb_ok,
        rewards=rewards,
        reward_components={},
        generation_time_s=0.1,
        reward_time_s=0.0,
        advantages=None,
    )
    computed = trainer._resolve_advantages(scored_none)
    assert computed.shape == (2,)
    assert np.allclose(computed, [-1.0, 1.0], atol=1e-3)

    scored_bad_shape = rollout_batch_source.ScoredRolloutBatch(
        rollout=rb_ok,
        rewards=rewards,
        reward_components={},
        generation_time_s=0.1,
        reward_time_s=0.0,
        advantages=np.array([1.0, 2.0, 3.0], dtype=np.float32),
    )
    with expect_error(ValueError, "Precomputed advantages shape"):
        trainer._resolve_advantages(scored_bad_shape)

    scored_nan = rollout_batch_source.ScoredRolloutBatch(
        rollout=rb_ok,
        rewards=rewards,
        reward_components={},
        generation_time_s=0.1,
        reward_time_s=0.0,
        advantages=np.array([float("nan"), 0.5], dtype=np.float32),
    )
    with expect_error(ValueError, "must be finite"):
        trainer._resolve_advantages(scored_nan)

    # RolloutQueue._encode / _decode round-trips both loss_mask and precomputed advantages.
    from ttml.trainers.grpo_trainer.remote_rollout import rollout_queue

    rb_masked = grpo_trainer.RolloutBatch(
        weight_version=2,
        prompts=prompts,
        completions=completions,
        logprobs=padded_lps,
        loss_mask=rollout_batch_source.pad_loss_mask(completions, [[1.0, 0.0, 1.0], [1.0, 1.0]], width=4),
    )
    scored_with_adv = rollout_batch_source.ScoredRolloutBatch(
        rollout=rb_masked,
        rewards=rewards,
        reward_components={"r": rewards},
        generation_time_s=0.25,
        reward_time_s=0.05,
        advantages=np.array([-0.75, 0.75], dtype=np.float32),
    )
    decoded_with_adv = rollout_queue._decode(
        rollout_queue._encode(scored_with_adv, num_generations=1), num_generations=1
    )
    assert decoded_with_adv.advantages is not None
    assert decoded_with_adv.advantages.dtype == np.float32
    assert np.allclose(decoded_with_adv.advantages, [-0.75, 0.75])
    assert decoded_with_adv.rollout.loss_mask is not None
    assert np.array_equal(decoded_with_adv.rollout.loss_mask, rb_masked.loss_mask)

    decoded_no_adv = rollout_queue._decode(rollout_queue._encode(scored_none, num_generations=1), num_generations=1)
    assert decoded_no_adv.advantages is None
