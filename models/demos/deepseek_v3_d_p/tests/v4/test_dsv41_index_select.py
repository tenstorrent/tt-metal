# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_index_select import select_index_keys
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_roles import prefill_roles


def _expected(scores, start):
    # Frozen 554541d6bae ds41_ref.lowest_index_topk, restricted to causal keys.
    result = torch.full((len(scores), 512), -1, dtype=torch.int32)
    for i, row in enumerate(scores):
        row = row[: (start + i + 1) // 2]
        k = min(len(row), 512)
        if k:
            threshold = row.topk(k).values[-1]
            above, tied = row > threshold, row == threshold
            keep = above | (tied & (tied.cumsum(0) <= k - above.sum()))
            result[i, :k] = keep.nonzero().flatten()
    return result


def _select(device, scores, start):
    return select_index_keys(ttnn.from_torch(scores, device=device, layout=ttnn.TILE_LAYOUT), start=start)


def test_short(device):
    scores = torch.ones(5, 32, dtype=torch.bfloat16)
    actual = _select(device, scores, 0)
    assert actual.dtype == ttnn.int32
    assert_equal(_expected(scores, 0), ttnn.to_torch(actual), name="first pairs")


def test_threshold(device):
    start = 1020
    scores = torch.full((33, 544), -2, dtype=torch.bfloat16)
    scores[::2, ::7] = -1
    scores[1::2, 3::4] = -0.0
    scores[1::2, ::4] = 0.0
    for i, row in enumerate(scores):
        row[(start + i + 1) // 2 :] = 100
    expected = _expected(scores, start)
    first = _select(device, scores, start)
    second = _select(device, scores, start)
    assert_equal(expected, ttnn.to_torch(first), name="threshold ties and future poison")
    assert_equal(ttnn.to_torch(first), ttnn.to_torch(second), name="repeat")


def test_frozen_selection(device):
    """Frozen 554541d6bae native L2, s56320_c5120 chunk 10. Replay _indexer with
    attn_norm and q_resid rows [:64], state.index_k[2] from index_k_cache_layer_2
    [:25632] and start 51200. Save the input to lowest_index_topk as scores.
    """
    if not os.getenv("DSV41_INDEX_SCORES"):
        pytest.skip("Set DSV41_INDEX_SCORES, DSV41_GOLDEN_CHUNK and DSV41_HF for native Flash parity")
    with safe_open(os.environ["DSV41_INDEX_SCORES"], framework="pt") as taps:
        scores = taps.get_tensor("scores")
    with safe_open(Path(os.environ["DSV41_GOLDEN_CHUNK"]) / "layer_02.safetensors", framework="pt") as taps:
        expected = taps.get_slice("topk")[:64]
    roles = prefill_roles(json.loads((Path(os.environ["DSV41_HF"]) / "config.json").read_text())["text_config"])
    assert roles[2].runs_indexer and not roles[3].runs_indexer
    selections = {2: _select(device, scores, 51200)}
    for layer in (2, 3):
        assert_equal(expected, ttnn.to_torch(selections[roles[layer].topk_source]), name=f"L{layer} shared keys")


def test_missing_history(expect_error):
    scores = ttnn.from_torch(torch.ones(2, 512), layout=ttnn.TILE_LAYOUT)
    with expect_error(ValueError, "complete compressed history"):
        select_index_keys(scores, start=1024)


def test_long_ties(device):
    scores = torch.ones((2, 65568))
    scores[:, -32:] = 2
    scores[:, 65535] = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))
    start = 131072
    assert_equal(_expected(scores, start), ttnn.to_torch(_select(device, scores, start)), name="wide indices")
