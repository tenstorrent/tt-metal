# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host tests of the GLM-5.4 config, checkpoint layout, memory plan and damp gate: no device, no weights, no ttnn.

With ``GLM54_HF_MODEL`` set to a checkpoint folder, the published ``config.json`` and index are checked as well.
"""

import dataclasses
import json
import os
from pathlib import Path

import pytest
import torch

from models.demos.deepseek_v3_d_p.reference.glm_5_4.ops import damp_gate_reference
from models.demos.glm54.reference.checkpoint_layout import checkpoint_bytes, parameter_counts, text_tensors
from models.demos.glm54.tt.cache_layout import NO_TOKEN, CacheLayout, prefill_picks
from models.demos.glm54.tt.config import GLM54Config
from models.demos.glm54.tt.memory_plan import CHIPS, GIB, MemoryPlan, candidates

# zai-org/GLM-5.4-BF16, read from the safetensors headers on 2027-01-02
INDEX_TOTAL_SIZE = 1_507_971_760_132
INDEX_TENSORS = 59_936
VISION_PARAMETERS, VISION_TENSORS = 655_907_840, 347


@pytest.fixture
def cfg():
    return GLM54Config()


def test_layer_passes(cfg):
    passes = cfg.layer_passes()
    assert [p.index for p in passes] == list(range(106))
    loop = list(range(26, 54))
    assert [p.layer for p in passes] == list(range(26)) + loop + loop + list(range(54, 78))
    assert [p.cycle for p in passes] == [None] * 26 + [0] * 28 + [1] * 28 + [None] * 24
    assert {p.index: p.gate_after for p in passes if p.gate_after is not None} == {53: 0, 81: 1}
    # cycle 1 runs no indexer: each layer reads the top-k that the same layer used in cycle 0
    assert sum(p.runs_indexer for p in passes) == 21
    cycle = {c: [p for p in passes if p.cycle == c] for c in (0, 1)}
    assert [p.topk_from for p in cycle[1]] == [p.topk_from for p in cycle[0]]
    assert not any(p.runs_indexer for p in cycle[1])
    assert all(26 <= p.topk_from <= p.layer for p in cycle[0])
    # a part of the layers keeps the loop and its gates
    part = cfg.layer_passes([0, 1, 2, 3, 26, 27])
    assert [(p.layer, p.cycle) for p in part[4:]] == [(26, 0), (27, 0), (26, 1), (27, 1)]
    assert [p.gate_after for p in part] == [None] * 5 + [0, None, 1]


def test_checkpoint_layout(cfg):
    shapes = dict(text_tensors(cfg))
    assert len(shapes) == INDEX_TENSORS - VISION_TENSORS
    assert checkpoint_bytes(cfg) == INDEX_TOTAL_SIZE - 2 * VISION_PARAMETERS
    assert parameter_counts(cfg) == (76 * 256 * 3 * 2048 * 6144, 18_890_545_154)
    indexers = [i for i in range(79) if f"model.language_model.layers.{i}.self_attn.indexer.wk.weight" in shapes]
    assert indexers == [0, 1, 2, *range(6, 79, 4)]


@pytest.mark.parametrize(
    "change, message",
    [
        ({"loop_coda_layers": 23}, "num_hidden_layers"),
        ({"loop_cycles": 0}, "loop_cycles"),
        ({"indexer_types": ("full",) * 77}, "one 'full' or 'shared' per hidden layer"),
        ({"indexer_types": ("full",) * 26 + ("shared",) * 52}, "layer 26"),
    ],
)
def test_config_refusals(cfg, change, message):
    try:
        dataclasses.replace(cfg, **change)
    except ValueError as error:
        assert message in str(error)
    else:
        raise AssertionError(f"{change} was accepted")


def test_memory_plan(cfg):
    plans = candidates(cfg)
    for plan in plans:
        print(plan.row())
    copied, split = plans[0], plans[3]
    # bfp8 experts: 8 copies of the bf16 dense weights do not fit, one copy over the 32 chips does
    assert (copied.experts, copied.dense, copied.dense_copies) == ("bfp8", "bf16", 8)
    assert copied.headroom_bytes_per_chip < 0 and copied.users(131072) == 0
    assert (split.experts, split.dense, split.dense_copies, split.cache_copies) == ("bfp8", "bf16", 1, 1)
    assert split.users(1048576) >= 1
    # the cache: 79 KVPE rows and 22 index keys per token; cycle 1 adds only its window
    assert split.cache_bytes_per_token == (79 * 576 + 22 * 128) * 1.0625
    assert split.window_bytes_per_user == 28 * 128 * 576 * 1.0625
    used = split.users(1048576) * (1048576 * split.cache_bytes_per_token + split.window_bytes_per_user)
    assert used <= split.headroom_bytes_per_chip * CHIPS
    assert MemoryPlan(cfg, reserve_gib=4.0).headroom_bytes_per_chip == pytest.approx(
        MemoryPlan(cfg, reserve_gib=3.0).headroom_bytes_per_chip - GIB
    )


@pytest.mark.parametrize("chips, block, max_seq", [(1, 32, 192), (32, 32, 3072), (32, 128, 1048576)])
def test_cache_layout(chips, block, max_seq):
    layout = CacheLayout(chips, max_seq, block)
    order = layout.order()
    assert torch.equal(order.sort().values, torch.arange(max_seq))
    for position in (0, 31, 32, block, layout.chunk - 1, layout.chunk % max_seq, max_seq - 1):
        chip, row = layout.place(position)
        assert 0 <= chip < chips and order[chip * layout.rows + row] == position
    # a chunk's equal parts go to the chips in order, each to one place in its cache
    chunk = torch.arange(layout.chunk, 2 * layout.chunk).reshape(chips, block)
    for chip, part in enumerate(chunk):
        assert [layout.place(int(p)) for p in part] == [(chip, block + i) for i in range(block)]
    # the ring holds the chunk of the step and the one before it
    for turn in range(min(4, max_seq // layout.chunk)):
        start, ring = turn * layout.chunk, layout.ring()
        tokens = layout.ring_order(start + layout.chunk // 2)
        assert torch.equal(tokens.sort().values, torch.arange(start - layout.chunk, start + layout.chunk))
        for position in range(max(0, start - layout.chunk), start + layout.chunk, block // 2):
            chip, row = ring.place(position % ring.max_seq)
            assert tokens[chip * ring.rows + row] == position


@pytest.mark.parametrize("chunk", [1024, 8192])
def test_prefill_picks(chunk):
    """The lists of a row: its window in the ring; below the top-k also all causal tokens, without and with that window"""
    layout, window, topk = CacheLayout(32, 32768, chunk // 32), 128, 2048
    used = {1024: [1024, 2048, 4096, 4096, 8192], 8192: [8192, 16384, 32768, 32768]}[chunk]
    assert [layout.used(n * chunk) for n in range(len(used))] == used
    filled = (
        lambda picks, tokens: set(picks[: len(tokens)].tolist()) == tokens and (picks[len(tokens) :] == NO_TOKEN).all()
    )
    for start in (0, chunk, 2 * chunk):
        (windows, early), ring = prefill_picks(layout, start, window, topk), layout.used(start)
        assert (early is None) == (start >= topk)
        for i in (0, 5, 127, 128, 1023, chunk - 1):
            token = start + i
            in_window = {ring + t % (2 * chunk) for t in range(max(0, token - window + 1), token + 1)}
            assert filled(windows[i], in_window)
            if early is not None:
                causal = set(range(token + 1)) if token < topk else set()
                assert filled(early[0][i], causal) and filled(early[1][i], causal and causal | in_window)


def test_damp_gate_is_the_published_one():
    """The published gate has one scalar per token and an RMSNorm without weights, with the epsilon of FP32. The shared
    reference gives the same result with a unit gain and that epsilon."""
    torch.manual_seed(0)
    hidden = 64
    x, out = torch.randn(2, 5, hidden), torch.randn(2, 5, hidden)
    weight, bias = torch.randn(1, hidden), torch.randn(1)
    beta = torch.sigmoid(torch.nn.functional.linear(torch.nn.functional.rms_norm(x, (hidden,)), weight, bias))
    got, got_beta = damp_gate_reference(
        x, out, norm_weight=torch.ones(hidden), proj_weight=weight, proj_bias=bias, eps=torch.finfo(torch.float32).eps
    )
    assert beta.shape == (2, 5, 1)
    torch.testing.assert_close(got_beta, beta)
    torch.testing.assert_close(got, x + beta * (out - x))


@pytest.mark.skipif("GLM54_HF_MODEL" not in os.environ, reason="GLM54_HF_MODEL is not set")
def test_published_checkpoint(cfg):
    path = Path(os.environ["GLM54_HF_MODEL"])
    assert GLM54Config.from_hf(path) == cfg
    index = json.loads((path / "model.safetensors.index.json").read_text())
    assert index["metadata"]["total_size"] == INDEX_TOTAL_SIZE
    assert {k for k in index["weight_map"] if "visual" not in k} == {name for name, _ in text_tensors(cfg)}
