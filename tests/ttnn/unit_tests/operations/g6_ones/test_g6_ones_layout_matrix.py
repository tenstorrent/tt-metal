# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Layout matrix for g6_ones (Refinement 2): TILE and ROW_MAJOR outputs, aligned and
non-aligned last-two dims, bf16/fp32/uint32. Bit-exact compare against torch.ones.
Non-aligned RM shapes pin that an RM row page shorter than its aligned bank slot is
addressed with the slot stride (writer accessor) and written with the logical length."""

import pytest
import torch

import ttnn
from ttnn.operations.g6_ones import g6_ones

BITS_VIEW = {ttnn.bfloat16: torch.int16, ttnn.float32: torch.int32, ttnn.uint32: torch.int32}
ONE_BITS = {ttnn.bfloat16: 0x3F80, ttnn.float32: 0x3F800000, ttnn.uint32: 0x00000001}


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.uint32], ids=["bf16", "fp32", "u32"])
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((1, 1, 32, 32), id="32x32_aligned_small"),
        pytest.param((1, 1, 32, 64), id="32x64_aligned"),
        pytest.param((1, 1, 64, 128), id="64x128_aligned"),
        pytest.param((1, 1, 256, 512), id="256x512_aligned_large"),
        pytest.param((1, 1, 32, 48), id="32x48_W_non_aligned"),
        pytest.param((1, 1, 48, 32), id="48x32_H_non_aligned"),
        pytest.param((1, 1, 48, 48), id="48x48_both_non_aligned"),
        pytest.param((1, 1, 96, 80), id="96x80_both_non_aligned_large"),
        pytest.param((2, 3, 17, 47), id="2x3x17x47_odd_row"),
        pytest.param((1, 1, 1024), id="rank3_c4_like"),
    ],
)
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
def test_g6_ones_layout_matrix(device, shape, layout, dtype):
    out = g6_ones(list(shape), dtype=dtype, layout=layout, device=device)
    assert out.layout == layout
    host = ttnn.to_torch(out)
    assert list(host.shape) == list(shape)
    bits = host.contiguous().view(BITS_VIEW[dtype])
    wrong = int((bits != ONE_BITS[dtype]).sum().item())
    assert wrong == 0, f"{wrong}/{bits.numel()} elements wrong"
