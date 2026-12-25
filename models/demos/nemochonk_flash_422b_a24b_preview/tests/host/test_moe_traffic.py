# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash B1 route words, multicast dispatch and individual combine results."""

import numpy as np
import pytest
import torch

import ttnn
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.mesh_traffic import moe_traffic
from tt_py_test_utils_common import sparse_dispatch_2d_inputs


def _local():
    return np.arange(2560)[:, None] // 160 * 32 + np.arange(10)


def test_route_words_match_the_shared_moe_generator():
    gen = torch.Generator().manual_seed(131)
    words = sparse_dispatch_2d_inputs.route_words(
        4, 4, 160, 512, 10, 2, True, False, ttnn._ttnn.operations.experimental.moe_block.span_entry, gen
    ).reshape(16, 160)
    gen.manual_seed(131)
    picks = torch.cat([torch.rand(160, 512, generator=gen).argsort(dim=1)[:, :10] for _ in range(16)])
    result = moe_traffic(words.numpy(), picks=picks.numpy())
    assert result.pop("route_words_checked")
    expected = moe_traffic(None, picks=picks.numpy())
    assert not expected.pop("route_words_checked")
    assert result == expected
    assert sum(map(sum, np.array(result["rows_by_link"]).reshape(-1, 2))) == result["hops"]
    assert result["destination_rows"] <= result["hops"] <= 15 * 2560
    endpoints = picks.numpy() // 32
    assert result["remote_results"] == int((endpoints != np.arange(2560)[:, None] // 160).sum())
    assert result["combine_bytes"] == result["remote_results"] * 3104
    assert result["link_us"] == pytest.approx(result["peak_rows"] * 1664 / 25000)


def test_remote_token_sent_once_and_combined_once_per_expert():
    picks = _local()
    words = np.zeros((16, 160), dtype=np.uint32)
    local = moe_traffic(words, picks=picks)
    assert local["hops"] == local["remote_results"] == local["combine_bytes"] == 0
    # A single hop across the X wrap, ten different return packets.
    picks[0] = 3 * 32 + np.arange(10)
    words[0, 0] = 1 << 3
    one = moe_traffic(words, picks=picks)
    assert one["source_chip"] == 0 and one["direction"] == "X-" and one["lane"] == 0
    assert one["hops"] == one["destination_rows"] == one["peak_rows"] == 1
    assert one["peak_link_bytes"] == 1664 and one["combine_bytes"] == one["peak_return_bytes"] == 31040
    # Two destinations on Y share the first two hops. No Y wrap.
    picks[0, :5] = 8 * 32 + np.arange(5)
    picks[0, 5:] = 12 * 32 + np.arange(5)
    words[0, 0] = (1 << 8) | (1 << 12)
    tree = moe_traffic(words, picks=picks)
    assert tree["destination_rows"] == 2 and tree["hops"] == 3 and tree["peak_return_bytes"] == 15520
    assert [x[2][0] for x in tree["rows_by_link"]] == [int(i in (0, 4, 8)) for i in range(16)]


def test_plan_words_reject_incorrect_shape_bits_and_experts(expect_error):
    picks = _local()
    words = np.zeros((16, 160), dtype=np.uint32)
    with expect_error(ValueError, "integer route words"):
        moe_traffic(words.T)
    with expect_error(ValueError, "positive link"):
        moe_traffic(words, link_gbs=0)
    with expect_error(ValueError, "dispatch words or top-k"):
        moe_traffic(None)
    words[0, 0] = 1
    with expect_error(ValueError, "exclude its home"):
        moe_traffic(words)
    words[0, 0] = 0xFFFE
    with expect_error(ValueError, "More destinations"):
        moe_traffic(words)
    words[0, 0] = 1 << 2
    with expect_error(ValueError, "top-k expert owners"):
        moe_traffic(words, picks=picks)
    for bit in (16, 17, 18):
        words[0, 0] = 4 | (1 << bit)
        with expect_error(ValueError, "order or link"):
            moe_traffic(words)
    for expert in (-1, 512, 1):
        picks[0, 0] = expert
        with expect_error(ValueError, "distinct"):
            moe_traffic(None, picks=picks)
