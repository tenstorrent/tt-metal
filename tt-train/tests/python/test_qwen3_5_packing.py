# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttml.models.qwen3_5.packing: packed-batch arrays (host) and per-example isolation on device.

A packed example's loss and gradients must equal those of the example run alone: the block-diagonal mask isolates
attention, the decay-gate reset isolates the DeltaNet state, and zeroed filler tokens isolate the causal conv.
"""

from __future__ import annotations

import numpy as np
import pytest

from ttml.models.qwen3_5.packing import GAP, RESET, pack, packed_arrays


def _examples():
    return [([10, 11, 12], [20, 21]), ([30], [40, 41, 42]), ([50, 51], [60])]


def test_pack_fits_examples_and_keeps_all():
    packs = pack(_examples(), seq=16, seed=0)
    assert sorted(ex for p in packs for ex in p) == sorted(_examples())
    for p in packs:
        assert sum(len(a) + len(b) + 1 + GAP for a, b in p) <= 16


def test_packed_arrays_isolate_examples():
    eos, seq, hv = 1, 32, 2
    ids, labels, weight, mask, reset, keep, spans = packed_arrays([_examples()], eos_id=eos, seq=seq, num_v_heads=hv)
    mask, reset, keep = mask[0, 0], reset[0, 0, :, 0], keep[0, 0, :, 0]

    starts, pos = [], 0
    for p, a in _examples():
        n = len(p) + len(a) + 1  # + EOS
        starts.append(pos)
        np.testing.assert_array_equal(ids[0, pos : pos + n], p + a + [eos])
        np.testing.assert_array_equal(keep[pos : pos + n], 1.0)  # real tokens feed the conv
        np.testing.assert_array_equal(keep[pos + n : pos + n + GAP], 0.0)  # filler tokens do not
        assert reset[pos + n] == RESET  # the filler gap starts a new segment
        # loss on the answer and EOS only, in label space (position t predicts t + 1)
        np.testing.assert_array_equal(weight[0, pos : pos + n], [0] * (len(p) - 1) + [1] * (len(a) + 1) + [0])
        pos += n + GAP
    for s in starts[1:]:
        assert reset[s] == RESET  # every example after the first resets the DeltaNet state
    assert reset[0] == 0.0
    np.testing.assert_array_equal(labels[0, :-1], ids[0, 1:])

    # attention: causal within an example, never across examples
    for i, si in enumerate(starts):
        for j, sj in enumerate(starts):
            assert mask[si + 1, sj] == (1.0 if (i == j) else 0.0)
    assert np.all(np.triu(mask, 1) == 0)
    assert [hi - lo for lo, hi in spans[0]] == [len(a) + 1 for _, a in _examples()]


def test_pack_truncates_long_prompts_and_rejects_oversized_answers(expect_error):
    seq = 16
    (packed,) = pack([(list(range(100, 120)), [1, 2, 3])], seq=seq)
    (p, a) = packed[0]
    assert a == [1, 2, 3] and p == list(range(120 - (seq - 3 - 1 - GAP), 120))  # keeps the end of the prompt
    with expect_error(ValueError, "no room for a prompt"):
        pack([([5, 6], list(range(seq - GAP - 1)))], seq=seq)


def test_empty_prompt_puts_no_loss_on_the_previous_gap():
    eos, seq = 1, 32
    examples = [([10, 11], [20]), ([], [30, 31])]
    _, _, weight, _, _, _, spans = packed_arrays([examples], eos_id=eos, seq=seq, num_v_heads=2)
    start = 2 + 2 + GAP  # second example: after [10, 11, 20, EOS] and the gap
    assert weight[0, start - 1] == 0.0  # the gap token does not predict the next example
    assert spans[0][1] == (start, start + 2)  # 31 and EOS, predicted from 30 and 31


@pytest.mark.requires_device
def test_packed_sft_trainer_matches_with_the_memory_efficient_runner(tmp_path):
    """PackedSFTTrainer's loss and gradients are the same when backward recomputes each block (MemoryEfficient)."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from dataclasses import replace
    from types import SimpleNamespace

    import qwen3_5_tiny as tiny
    import ttml
    from ttml.models import RunnerType
    from ttml.models.qwen3_5.packing import PackedSFTTrainer, packed_collate

    path, _, cfg = tiny.make_tiny_checkpoint(tmp_path)
    rng = np.random.default_rng(2)
    examples = [
        (rng.integers(2, cfg.vocab_size, n_p).tolist(), rng.integers(2, cfg.vocab_size, n_a).tolist())
        for n_p, n_a in ((30, 20), (20, 30), (25, 15))
    ]
    results = []
    for runner in (RunnerType.Default, RunnerType.MemoryEfficient):
        model = tiny.ttml_model(path, replace(cfg, runner_type=runner))
        batch = packed_collate([examples], eos_id=1, seq=192, num_v_heads=cfg.linear_num_value_heads, mapper=None)
        loss = PackedSFTTrainer._compute_loss(SimpleNamespace(model=model), batch)
        deltanets = [b.linear_attn for b in model.blocks if b.layer_type == "linear_attention"]
        assert all(d.sequence_reset is not None for d in deltanets)  # still set for the backward recompute
        value = float(loss.to_numpy(tiny.FP32).reshape(-1)[0])
        loss.backward(False)
        ttml.autograd.AutoContext.get_instance().reset_graph()
        grads = {n: tiny.grad(model, n) for n in ("blocks/0/linear_attn/conv_tap0", "blocks/1/linear_attn/A_log")}
        results.append((value, grads))
    (loss_d, grads_d), (loss_m, grads_m) = results
    assert np.isfinite(loss_d) and abs(loss_m - loss_d) <= 1e-3 * abs(loss_d)
    for name in grads_d:
        assert tiny.pcc(grads_m[name], grads_d[name]) > 0.999, name


@pytest.mark.requires_device
@pytest.mark.timeout(900)  # compiles kernels for five sequence lengths: ~300 s on a cold cache, ~15 s warm
def test_packed_loss_and_gradients_match_separate_runs(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    import qwen3_5_tiny as tiny

    path, _, cfg = tiny.make_tiny_checkpoint(tmp_path)
    rng = np.random.default_rng(1)
    examples = [
        (rng.integers(2, cfg.vocab_size, n_p).tolist(), rng.integers(2, cfg.vocab_size, n_a).tolist())
        for n_p, n_a in ((40, 30), (25, 50), (60, 20), (35, 35))
    ]
    seq = 384
    assert sum(len(p) + len(a) + 1 + GAP for p, a in examples) <= seq <= cfg.max_position_embeddings

    packed_model, separate_model = tiny.ttml_model(path, cfg), tiny.ttml_model(path, cfg)
    packed = tiny.run_packed(packed_model, [examples], seq, use_isolation=True)
    separate = []
    for ex in examples:
        n = (len(ex[0]) + len(ex[1]) + 1 + GAP + 63) // 64 * 64  # chunk_gated_delta_rule: T % 64 == 0
        separate += tiny.run_packed(separate_model, [[ex]], n, use_isolation=False)

    np.testing.assert_allclose(packed, separate, rtol=0.02)
    for name in (
        "blocks/0/linear_attn/in_proj_qkv/weight",
        "blocks/0/linear_attn/A_log",
        "blocks/0/linear_attn/conv_tap0",
        "blocks/3/self_attn/q_proj/weight",
        "blocks/2/mlp/down_proj/weight",
    ):
        assert tiny.pcc(tiny.grad(packed_model, name), tiny.grad(separate_model, name)) > 0.99, name
