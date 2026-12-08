# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

import torch

import ttnn

from tests.ttnn.utils_for_testing import assert_numeric_metrics


def run_moe_test(N, C, H, W, k, E, e, dtype, device):
    torch.manual_seed(2005)
    shape = [N, C, H, W]
    torch_dtype = torch.bfloat16

    input = torch.randn(shape, dtype=torch_dtype)
    input[:, :, :, E:] = 0  # padded input

    expert_mask = torch.zeros([N, C, 1, W], dtype=torch_dtype)
    expert_mask[:, :, :, E:] = float("-inf")

    topE_mask = torch.zeros([N, C, 1, k], dtype=torch_dtype)
    topE_mask[:, :, :, e:] = float("-inf")

    pyt_topk_values, pyt_topk_indices = torch.topk(input + expert_mask, k, dim=-1)
    torch_weights_1SB1 = torch.sum(
        (torch.softmax(pyt_topk_values + topE_mask, dim=-1) * (pyt_topk_indices == 0))[:, :, :, :e],
        dim=-1,
        keepdim=True,
    )
    ttnn_input = ttnn.from_torch(input, dtype, layout=ttnn.Layout.TILE, device=device)
    ttnn_expert_mask = ttnn.from_torch(expert_mask, dtype, layout=ttnn.Layout.TILE, device=device)
    ttnn_topE_mask = ttnn.from_torch(topE_mask, dtype, layout=ttnn.Layout.TILE, device=device)

    for i in range(3):
        weights_1SB1 = ttnn.moe(ttnn_input, ttnn_expert_mask, ttnn_topE_mask, k)

        assert list(weights_1SB1.padded_shape) == [N, C, H, k]

        ttnn_weights_1SB1 = ttnn.to_torch(weights_1SB1)

        # test for equivalance
        assert_numeric_metrics(
            torch_weights_1SB1,
            ttnn_weights_1SB1,
            pcc_threshold=0.999,
            rtol=0.046,
            atol=0.012,
            frobenius_threshold=0.017,
            check_ulp=True,
            ulp_threshold=8,
        )


@pytest.mark.parametrize(
    "dtype",
    (ttnn.bfloat16,),
    ids=[
        "BFLOAT16_B",
    ],
)
@pytest.mark.parametrize(
    "N, C, H, W, k, E, e",
    [
        (1, 1, 32, 64, 32, 8, 2),  # Mixtral8x7B decode shape (Wt=2)
        (1, 1, 32, 256, 32, 8, 2),  # wider expert dim (Wt=8) — exercises the upfront expert-mask load for Wt>4
    ],
)
def test_moe(N, C, H, W, k, E, e, dtype, device):
    run_moe_test(N, C, H, W, k, E, e, dtype, device)


@pytest.mark.parametrize("bad_tensor", ["input", "expert_mask", "topk_mask"])
def test_moe_rejects_non_bfloat16(bad_tensor, device, expect_error):
    N, C, H, W, k = 1, 1, 32, 64, 32
    shapes = {"input": [N, C, H, W], "expert_mask": [N, C, 1, W], "topk_mask": [N, C, 1, k]}
    tensors = {
        name: ttnn.from_torch(
            torch.zeros(shape),
            ttnn.float32 if name == bad_tensor else ttnn.bfloat16,
            layout=ttnn.Layout.TILE,
            device=device,
        )
        for name, shape in shapes.items()
    }
    with expect_error(RuntimeError, "must be BFLOAT16"):
        ttnn.moe(tensors["input"], tensors["expert_mask"], tensors["topk_mask"], k)


@pytest.mark.parametrize(
    "out_shape, out_dtype, out_layout, msg_pattern",
    [
        ([1, 1, 32, 32], ttnn.bfloat16, ttnn.Layout.TILE, "Preallocated output padded shape must be"),
        ([1, 1, 64, 64], ttnn.bfloat16, ttnn.Layout.TILE, "Preallocated output padded shape must be"),
        ([1, 1, 64, 32], ttnn.float32, ttnn.Layout.TILE, "Preallocated output must be BFLOAT16"),
        ([1, 1, 64, 32], ttnn.bfloat16, ttnn.Layout.ROW_MAJOR, "Preallocated output must be in tiled format"),
    ],
    ids=[
        "wrong_height",
        "wrong_width",
        "wrong_dtype",
        "wrong_layout",
    ],
)
def test_moe_rejects_invalid_preallocated_output(out_shape, out_dtype, out_layout, msg_pattern, device, expect_error):
    N, C, H, W, k = 1, 1, 64, 64, 32
    ttnn_input = ttnn.from_torch(torch.zeros([N, C, H, W]), ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_expert_mask = ttnn.from_torch(torch.zeros([N, C, 1, W]), ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_topk_mask = ttnn.from_torch(torch.zeros([N, C, 1, k]), ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    preallocated_out = ttnn.from_torch(torch.zeros(out_shape), out_dtype, layout=out_layout, device=device)

    with expect_error(RuntimeError, msg_pattern):
        ttnn.moe(ttnn_input, ttnn_expert_mask, ttnn_topk_mask, k, output_tensor=preallocated_out)


@pytest.mark.parametrize("out_shape", [[1, 1, 64, 32], [1, 1, 64, 1]], ids=["tile_width", "reduced_width"])
def test_moe_preallocated_output(out_shape, device):
    torch.manual_seed(2005)
    N, C, H, W, k, E, e = 1, 1, 64, 64, 32, 8, 2

    input_torch = torch.randn([N, C, H, W], dtype=torch.bfloat16)
    input_torch[:, :, :, E:] = 0
    expert_mask_torch = torch.zeros([N, C, 1, W], dtype=torch.bfloat16)
    expert_mask_torch[:, :, :, E:] = float("-inf")
    topk_mask_torch = torch.zeros([N, C, 1, k], dtype=torch.bfloat16)
    topk_mask_torch[:, :, :, e:] = float("-inf")

    ttnn_input = ttnn.from_torch(input_torch, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_expert_mask = ttnn.from_torch(expert_mask_torch, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_topk_mask = ttnn.from_torch(topk_mask_torch, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)

    ref_torch = ttnn.to_torch(ttnn.moe(ttnn_input, ttnn_expert_mask, ttnn_topk_mask, k))

    preallocated_out = ttnn.from_torch(
        torch.full(out_shape, -1.0, dtype=torch.bfloat16), ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device
    )
    res = ttnn.moe(ttnn_input, ttnn_expert_mask, ttnn_topk_mask, k, output_tensor=preallocated_out)

    # Non-preallocated ttnn.moe returns logical shape [N, C, H, 1] (column 0 of each output tile).
    assert torch.equal(ttnn.to_torch(res)[..., :1], ref_torch)
    assert torch.equal(ttnn.to_torch(preallocated_out)[..., :1], ref_torch)
