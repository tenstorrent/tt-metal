# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""NaN payloads (quiet, signaling, negative, all-ones), infinities, -0.0 and subnormals at the edges
of every row segment, on every kernel path: page_copy (whole and trimmed tiles), row_gather (direct
and odd-shift hop), page_copy_row_major, mixed placement.

The reference is torch.cat on the inputs' own dtype, compared by bit pattern. A float32 round trip
(golden helpers.pytorch_g6_concat) is not a valid reference for bfloat16: torch's float32 -> bfloat16
cast canonicalizes every NaN to 0xFFFF. A signaling NaN that came back quiet, or any payload change,
would mean a value went through unpack / math / pack instead of being moved.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_concat import g6_concat, g6_concat_plan

BF16, FP32 = ttnn.bfloat16, ttnn.float32
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
MEMORY_CONFIG = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}

# Bit patterns as signed ints: quiet NaN with payload, signaling NaN, negative quiet NaN with payload,
# all-ones NaN, +inf, -inf, -0.0, smallest +/- subnormal.
SPECIAL_BITS = {
    BF16: (torch.bfloat16, torch.int16, [0x7FC1, 0x7F81, -0x003B, -0x0001, 0x7F80, -0x0080, -0x8000, 0x0001, -0x7FFF]),
    FP32: (
        torch.float32,
        torch.int32,
        [
            0x7FC00001,
            0x7F800001,
            -0x003FFFFB,
            -0x00000001,
            0x7F800000,
            -0x00800000,
            -0x80000000,
            0x00000001,
            -0x7FFFFFFF,
        ],
    ),
}


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(109)


def _bits(t, int_dtype):
    return t.contiguous().view(int_dtype)


def _edge_specials(shape, dtype):
    """Random values, with special bit patterns cycling over column 0 and the last column of every
    row, and over the whole first and last row of every 2D slice."""
    torch_dtype, int_dtype, bits = SPECIAL_BITS[dtype]
    t = torch.randn(shape, dtype=torch.float32).to(torch_dtype)
    b = _bits(t, int_dtype)
    rows = b.view(-1, shape[-1])
    n = len(bits)
    pattern = torch.tensor(bits, dtype=int_dtype)
    row_idx = torch.arange(rows.shape[0])
    rows[:, 0] = pattern[row_idx % n]
    rows[:, -1] = pattern[(row_idx + 1) % n]
    if len(shape) >= 2:
        slices = b.view(-1, shape[-2], shape[-1])
        col_idx = torch.arange(shape[-1])
        slices[:, 0, :] = pattern[(col_idx + 2) % n]
        slices[:, -1, :] = pattern[(col_idx + 3) % n]
    return t


@pytest.mark.parametrize(
    "shapes, dim, dtype, layout, buffers, out_buffer, regime",
    [
        # page_copy, w joins of 31-row and 33-row tensors: short last tile rows are trimmed.
        pytest.param(
            [(1, 6, 31, 64), (1, 6, 31, 192)], -1, BF16, TILE, ["dram"] * 2, "dram", "page_copy", id="qwen109_bf16_w"
        ),
        pytest.param(
            [(1, 1, 33, 64), (1, 1, 33, 192)], -1, BF16, TILE, ["dram"] * 2, "dram", "page_copy", id="qwen112_bf16_w"
        ),
        pytest.param(
            [(1, 6, 31, 64), (1, 6, 31, 192)], -1, FP32, TILE, ["dram"] * 2, "dram", "page_copy", id="fp32_trimmed_w"
        ),
        pytest.param(
            [(1, 6, 31, 64), (1, 6, 31, 192)],
            -1,
            BF16,
            TILE,
            ["dram", "l1"],
            "l1",
            "page_copy",
            id="qwen109_mixed_to_l1",
        ),
        # page_copy, outer join of whole (padded) tiles.
        pytest.param(
            [(2, 3, 31, 64), (1, 3, 31, 64)], 0, BF16, TILE, ["dram"] * 2, "dram", "page_copy", id="bf16_outer"
        ),
        # row_gather: height-1 rows sharing one output tile; odd shifts through the core-local hop.
        pytest.param([(1, 1, 1, 62080)] * 2, 2, BF16, TILE, ["dram"] * 2, "dram", "row_gather", id="qwen89_bf16_h"),
        pytest.param(
            [(1, 2, 31, 64), (1, 2, 33, 64), (1, 2, 7, 64)],
            2,
            BF16,
            TILE,
            ["dram"] * 3,
            "dram",
            "row_gather",
            id="bf16_h_odd_shift",
        ),
        pytest.param(
            [(1, 2, 31, 64), (1, 2, 33, 64), (1, 2, 7, 64)],
            2,
            FP32,
            TILE,
            ["dram"] * 3,
            "dram",
            "row_gather",
            id="fp32_h_odd_shift",
        ),
        # page_copy_row_major: page = stick.
        pytest.param(
            [(16, 2, 2560), (16, 1, 2560)], 1, BF16, RM, ["dram"] * 2, "dram", "page_copy_row_major", id="rm_bf16_h"
        ),
        pytest.param(
            [(3, 5, 96), (2, 5, 96)], 0, FP32, RM, ["dram"] * 2, "dram", "page_copy_row_major", id="rm_fp32_outer"
        ),
    ],
)
def test_g6_concat_nan_payloads_at_segment_edges(shapes, dim, dtype, layout, buffers, out_buffer, regime, device):
    _, int_dtype, _ = SPECIAL_BITS[dtype]
    host = [_edge_specials(s, dtype) for s in shapes]
    tt_inputs = [
        ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=MEMORY_CONFIG[b])
        for t, b in zip(host, buffers)
    ]
    for k, (src, t) in enumerate(zip(host, tt_inputs)):
        if not torch.equal(_bits(ttnn.to_torch(t).to(src.dtype), int_dtype), _bits(src, int_dtype)):
            pytest.skip(f"harness: the torch-to-device path changed special values of input {k}")

    memory_config = None if out_buffer == "dram" else MEMORY_CONFIG[out_buffer]
    assert g6_concat_plan(tt_inputs, dim, memory_config=memory_config)["regime"] == regime
    output = g6_concat(tt_inputs, dim, memory_config=memory_config)
    assert output.memory_config().buffer_type == MEMORY_CONFIG[out_buffer].buffer_type

    expected = torch.cat(host, dim=dim)
    got = ttnn.to_torch(output).to(expected.dtype)
    assert list(got.shape) == list(expected.shape)
    mismatch = _bits(got, int_dtype) != _bits(expected, int_dtype)
    bad = int(mismatch.sum())
    first = [
        (tuple(i), hex(int(_bits(got, int_dtype)[tuple(i)])), hex(int(_bits(expected, int_dtype)[tuple(i)])))
        for i in mismatch.nonzero()[:4].tolist()
    ]
    assert bad == 0, f"{bad} of {expected.numel()} elements differ in bits; first (pos, got, expected): {first}"
