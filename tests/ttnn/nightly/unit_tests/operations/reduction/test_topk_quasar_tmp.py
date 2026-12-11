# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Temporary local test: ttnn.topk on Quasar with BFLOAT16 / FLOAT32 values and 16-bit / 32-bit indices."""

import pytest
import torch

import ttnn

TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}


def check_topk(torch_input, ttnn_values, ttnn_indices, k, largest):
    ref_values, _ = torch.topk(torch_input, k, dim=-1, largest=largest, sorted=True)
    values = ttnn.to_torch(ttnn_values)
    indices = ttnn.to_torch(ttnn_indices, dtype=torch.int64)
    assert torch.equal(values, ref_values)
    # Equal values can come in any order, so check that each index points at its value.
    assert torch.equal(torch.gather(torch_input, -1, indices), values)


@pytest.mark.parametrize(
    "shape, k",
    [
        ((1, 1, 32, 64), 1),
        ((1, 1, 32, 64), 32),
        ((1, 1, 64, 256), 10),
        ((1, 2, 32, 1024), 64),
        ((1, 1, 32, 256), 96),
    ],
)
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_topk(shape, k, largest, dtype, device):
    torch.manual_seed(0)
    torch_input = torch.randn(shape, dtype=TORCH_DTYPE[dtype])
    ttnn_input = ttnn.from_torch(torch_input, dtype, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=-1, largest=largest, sorted=True)

    assert ttnn_values.dtype == dtype
    assert ttnn_indices.dtype == (ttnn.uint32 if dtype == ttnn.float32 else ttnn.uint16)
    check_topk(torch_input, ttnn_values, ttnn_indices, k, largest)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_topk_several_rows_per_core(dtype, device):
    torch.manual_seed(0)
    k = 8
    torch_input = torch.randn((1, 1, 128, 64), dtype=TORCH_DTYPE[dtype])
    ttnn_input = ttnn.from_torch(torch_input, dtype, layout=ttnn.TILE_LAYOUT, device=device)
    one_core = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})

    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=-1, largest=True, sorted=True, sub_core_grids=one_core)

    check_topk(torch_input, ttnn_values, ttnn_indices, k, largest=True)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("index_dtype", [ttnn.uint32, ttnn.int32])
def test_topk_32bit_indices_tensor(dtype, index_dtype, device):
    # The caller's 32-bit labels are read instead of generated. Labels above 65535 show that all
    # 32 bits pass through the index buffers.
    torch.manual_seed(0)
    k = 32
    shape = (1, 1, 32, 64)
    base = 1_000_000
    torch_input = torch.randn(shape, dtype=TORCH_DTYPE[dtype])
    ttnn_input = ttnn.from_torch(torch_input, dtype, layout=ttnn.TILE_LAYOUT, device=device)
    labels = (base + torch.arange(shape[-1])).expand(shape)
    indices_tensor = ttnn.from_torch(labels.to(torch.int32), index_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn_values, ttnn_labels = ttnn.topk(
        ttnn_input, k, dim=-1, largest=True, sorted=True, indices_tensor=indices_tensor
    )

    ref_values, _ = torch.topk(torch_input, k, dim=-1, largest=True, sorted=True)
    values = ttnn.to_torch(ttnn_values)
    positions = ttnn.to_torch(ttnn_labels, dtype=torch.int64) - base
    assert torch.equal(values, ref_values)
    assert torch.equal(torch.gather(torch_input, -1, positions), values)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("index_dtype", [ttnn.uint32, ttnn.int32])
def test_topk_preallocated_32bit_indices(dtype, index_dtype, device):
    torch.manual_seed(0)
    k = 32
    shape = (1, 1, 32, 128)
    out_shape = (1, 1, 32, k)
    torch_input = torch.randn(shape, dtype=TORCH_DTYPE[dtype])
    ttnn_input = ttnn.from_torch(torch_input, dtype, layout=ttnn.TILE_LAYOUT, device=device)
    out_values = ttnn.zeros(out_shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    out_indices = ttnn.zeros(out_shape, dtype=index_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn.topk(ttnn_input, k, dim=-1, largest=True, sorted=True, output_tensor=(out_values, out_indices))

    check_topk(torch_input, out_values, out_indices, k, largest=True)


def test_topk_wide_dim_needs_32bit_indices(device):
    # A reduced dimension wider than 65536 needs 32-bit indices. The largest values sit past
    # position 65535, so a 16-bit index would wrap.
    torch.manual_seed(0)
    W = 65536 + 64
    k = 32
    torch_input = torch.rand((1, 1, 32, W), dtype=torch.bfloat16) - 0.5
    positions = torch.arange(65536, W, 2)[:k]
    torch_input[..., positions] = torch.arange(1, k + 1, dtype=torch.bfloat16)
    ttnn_input = ttnn.from_torch(torch_input, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=-1, largest=True, sorted=True)

    assert ttnn_indices.dtype == ttnn.uint32
    check_topk(torch_input, ttnn_values, ttnn_indices, k, largest=True)
    indices = ttnn.to_torch(ttnn_indices, dtype=torch.int64)
    assert torch.equal(indices, positions.flip(0).expand(1, 1, 32, k))


def test_topk_rejects_bfloat8_b(device, expect_error):
    torch_input = torch.randn((1, 1, 32, 64), dtype=torch.float32)
    ttnn_input = ttnn.from_torch(torch_input, ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)

    with expect_error(RuntimeError, "Quasar has no BFLOAT8_B data format"):
        ttnn.topk(ttnn_input, 32, dim=-1)
