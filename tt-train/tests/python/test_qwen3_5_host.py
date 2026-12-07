# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-side tests for ttml.models.qwen3_5: HF weight-layout transforms, config parsing and packing arrays.

Pure numpy, so no Tenstorrent device is needed (the file is intentionally NOT marked ``requires_device``).
"""

import pytest

np = pytest.importorskip("numpy")

from ttml.models.qwen3_5 import create_qwen3_5_config_from_hf
from ttml.models.qwen3_5.loader import (
    _deinterleave_rotary_rows,
    _interleave_rotary_rows,
    _regroup_q_gate,
)
from ttml.models.qwen3_5.packing import GAP, RESET, pack, packed_arrays

HEADS, HEAD_DIM, ROTARY, HIDDEN = 3, 16, 8, 5


def test_rotary_interleave_reorders_only_the_rotated_rows():
    rows = np.arange(HEADS * HEAD_DIM, dtype=np.float32)
    out = _interleave_rotary_rows(rows, HEADS, HEAD_DIM, ROTARY).reshape(HEADS, HEAD_DIM)
    half = ROTARY // 2
    for h in range(HEADS):
        base = h * HEAD_DIM
        expected_rot = [base + j for pair in zip(range(half), range(half, ROTARY)) for j in pair]
        np.testing.assert_array_equal(out[h, :ROTARY], expected_rot)  # [0, r/2, 1, r/2+1, ...]
        np.testing.assert_array_equal(out[h, ROTARY:], base + np.arange(ROTARY, HEAD_DIM))  # untouched


@pytest.mark.parametrize("shape", [(HEADS * HEAD_DIM,), (HEADS * HEAD_DIM, HIDDEN)], ids=["norm-1d", "proj-2d"])
def test_rotary_interleave_round_trips(shape):
    w = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    back = _deinterleave_rotary_rows(_interleave_rotary_rows(w, HEADS, HEAD_DIM, ROTARY), HEADS, HEAD_DIM, ROTARY)
    np.testing.assert_array_equal(back, w)


def test_q_gate_regroup_splits_per_head_interleave():
    # HF q_proj rows per head: [query (HEAD_DIM) | gate (HEAD_DIM)]
    q = np.arange(HEADS * 2 * HEAD_DIM, dtype=np.float32)[:, None].repeat(HIDDEN, axis=1)
    out = _regroup_q_gate(q, HEADS, HEAD_DIM)
    queries, gates = out[: HEADS * HEAD_DIM, 0], out[HEADS * HEAD_DIM :, 0]
    for h in range(HEADS):
        np.testing.assert_array_equal(
            queries[h * HEAD_DIM : (h + 1) * HEAD_DIM], 2 * h * HEAD_DIM + np.arange(HEAD_DIM)
        )
        np.testing.assert_array_equal(
            gates[h * HEAD_DIM : (h + 1) * HEAD_DIM], (2 * h + 1) * HEAD_DIM + np.arange(HEAD_DIM)
        )


def test_config_from_hf_text_config():
    hf = {
        "tie_word_embeddings": False,
        "text_config": {
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_hidden_layers": 8,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 4,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25},
        },
    }
    cfg = create_qwen3_5_config_from_hf(hf, max_sequence_length=2048)
    assert cfg.rotary_dim == 64
    assert cfg.layer_types == ("linear_attention",) * 3 + ("full_attention",) + ("linear_attention",) * 3 + (
        "full_attention",
    )
    assert cfg.max_position_embeddings == 2048 and cfg.rope_theta == 1e7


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
