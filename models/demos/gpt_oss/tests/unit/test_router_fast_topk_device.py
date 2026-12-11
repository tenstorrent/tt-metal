# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GPT_OSS_DECODE_ROUTER_FAST_TOPK (fused_decode/config.py, on in the gpt-oss-20b release settings): the one-row decode
router's one-pass top-4 + softmax (kernels/router_topk.hpp topk_softmax_fast) must write the same bytes as the default
4-pass argmax (topk_softmax): the same ids (ties to the lower id), the same BF16 weights.

Runs the router LinearStream (out_mode 4, gpt-oss-20b shapes: hidden 2880, 32 experts, top 4) twice on the same inputs,
once per path, and compares the [1, 32] id and score buffers bit for bit. The tie cases set the weights to zero so
that the logits are the (bf8-exact) biases. Blackhole only (the fused decode path).
"""

import pytest
import torch

import ttnn
from models.demos.gpt_oss.tt.fused_decode.stream import (
    LinearStream,
    as_stream_tensor,
    linear_stream_rows,
    stream_linear_layout,
)

from ..test_factory import parametrize_mesh_with_fabric

HIDDEN, EXPERTS, TOP_K = 2880, 32, 4


def _inputs(case):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(HIDDEN, generator=g)
    w = torch.randn(HIDDEN, EXPERTS, generator=g) * 0.02
    bias = torch.randn(EXPERTS, generator=g) * 0.1
    expected = None
    if case == "tie_at_k":  # 5 experts tie for the top: the 4 lowest ids win
        w.zero_()
        bias = torch.full((EXPERTS,), 0.5)
        bias[[3, 7, 9, 20, 25]] = 1.0
        expected = [3, 7, 9, 20]
    elif case == "all_equal":  # every logit equal: ids 0..3, weights 1/4
        w.zero_()
        bias = torch.zeros(EXPERTS)
        expected = [0, 1, 2, 3]
    elif case == "tie_below_top":  # one clear top, then 4 tied for the other 3 places
        w.zero_()
        bias = torch.full((EXPERTS,), -1.0)
        bias[30] = 2.0
        bias[[5, 6, 17, 31]] = 0.5
        expected = [30, 5, 6, 17]
    return x, w, bias, expected


def _route(mesh_device, x, weights, fast):
    router = LinearStream(
        mesh_device,
        HIDDEN // ttnn.TILE_SIZE,
        EXPERTS,
        ttnn.bfloat8_b,
        readers=1,
        x_pages=HIDDEN // ttnn.TILE_SIZE,
        out_mode=4,
        out_page_bytes=64,
        heads=(TOP_K, EXPERTS),
    )
    ids = ttnn.from_torch(
        torch.zeros(1, 32, dtype=torch.int32),
        dtype=ttnn.uint16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    scores = ttnn.from_torch(
        torch.zeros(1, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    router(x, weights, (ids, scores), extra_defines=[("ROUTER_FAST_TOPK", "1")] if fast else None)
    out_ids = ttnn.to_torch(ttnn.get_device_tensors(ids)[0]).reshape(-1)[:TOP_K].to(torch.int64)
    out_scores = ttnn.to_torch(ttnn.get_device_tensors(scores)[0]).reshape(-1)[:TOP_K]
    return out_ids, out_scores


@parametrize_mesh_with_fabric([(1, 1)])
@pytest.mark.parametrize("case", ["random", "tie_at_k", "all_equal", "tie_below_top"])
def test_router_fast_topk_matches_default(mesh_device, device_params, case):
    if not ttnn.device.is_blackhole(mesh_device):
        pytest.skip("the fused decode router stream runs on Blackhole")
    x, w, bias, expected = _inputs(case)
    banks = mesh_device.dram_grid_size().x
    weights = as_stream_tensor(
        mesh_device,
        [stream_linear_layout(w, bias, banks)] * mesh_device.shape[1],
        linear_stream_rows(mesh_device, HIDDEN, EXPERTS),
        ttnn.bfloat8_b,
        None,
    )
    # x_pages = k_tiles: activation tile j is row 0 of tile page j (LinearStream docstring)
    x_tiles = torch.zeros(ttnn.TILE_SIZE, HIDDEN)
    x_tiles[0] = x
    tt_x = ttnn.from_torch(
        x_tiles.unsqueeze(0).unsqueeze(0),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    ids_ref, scores_ref = _route(mesh_device, tt_x, weights, fast=False)
    ids_fast, scores_fast = _route(mesh_device, tt_x, weights, fast=True)

    assert torch.equal(ids_fast, ids_ref), f"ids: fast {ids_fast.tolist()} vs default {ids_ref.tolist()}"
    assert torch.equal(
        scores_fast.view(torch.int16), scores_ref.view(torch.int16)
    ), f"weights: fast {scores_fast.tolist()} vs default {scores_ref.tolist()}"
    if expected is not None:
        assert ids_ref.tolist() == expected
    if case == "all_equal":
        assert torch.equal(scores_ref.float(), torch.full((TOP_K,), 0.25))
    torch.testing.assert_close(scores_ref.float().sum(), torch.tensor(1.0), atol=0.02, rtol=0)
    if case == "random":  # the chosen experts are the reference top 4 (up to bf8 / LoFi rounding)
        logits = x.bfloat16().float() @ w.bfloat16().float() + bias.bfloat16().float()
        chosen = logits[ids_ref].sort(descending=True).values
        torch.testing.assert_close(chosen, logits.topk(TOP_K).values, atol=0.05, rtol=0.02)
