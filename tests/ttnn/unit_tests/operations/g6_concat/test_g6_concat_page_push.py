# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""page_push (every input in L1): bit-exact against torch.cat on every page path of the push kernel.

"default" runs the op's own regime choice. "forced" sets both column-major placement limits to 0, which
removes the small-call carve-out, so shapes too small for page_push by default (one page per input, trimmed
tile rows on few cores) run through the push kernel as well.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_concat import g6_concat, g6_concat_plan
from ttnn.operations.g6_concat import g6_concat_program_descriptor as program_descriptor

BF16, FP32, BF8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
TORCH_DTYPE = {BF16: torch.bfloat16, FP32: torch.float32, BF8: torch.bfloat16}
BITS = {torch.bfloat16: torch.int16, torch.float32: torch.int32}

# id: (shapes, dim, dtype, layout, input placements, output placement)
CASES = {
    "qw157": ([[1, 1, 1, 64], [1, 1, 1, 192]], -1, BF16, TILE, ["l1"] * 2, "dram"),
    "qw158": ([[1, 1, 6, 64], [1, 1, 6, 192]], -1, BF16, TILE, ["l1"] * 2, "dram"),
    "pan32": ([[1, 64, 128, 64], [1, 64, 128, 256]], 3, BF8, TILE, ["l1"] * 2, "l1"),
    "bf16_w_k3_l1out": ([[1, 4, 128, 320], [1, 4, 128, 64], [1, 4, 128, 32]], -1, BF16, TILE, ["l1"] * 3, "l1"),
    "bf16_w_trim17_dram": ([[2, 3, 49, 64], [2, 3, 49, 96]], -1, BF16, TILE, ["l1"] * 2, "dram"),
    "fp32_w_trim5_l1": ([[1, 2, 37, 96], [1, 2, 37, 32]], 3, FP32, TILE, ["l1"] * 2, "l1"),
    "bf16_h_lastpartial": ([[1, 2, 64, 96], [1, 2, 40, 96]], -2, BF16, TILE, ["l1"] * 2, "l1"),
    "fp32_outer_trim1": ([[2, 3, 33, 64], [2, 1, 33, 64]], 1, FP32, TILE, ["l1"] * 2, "dram"),
    "bf16_outer_trim1_wide": ([[4, 6, 33, 256], [4, 2, 33, 256]], 1, BF16, TILE, ["l1"] * 2, "dram"),
    "bf8_outer_dim0": ([[2, 3, 64, 64], [1, 3, 64, 64], [3, 3, 64, 64]], 0, BF8, TILE, ["l1"] * 3, "l1"),
    "rm_outer_l1": ([[1, 2, 2560], [1, 1, 2560]], 1, BF16, RM, ["l1"] * 2, "dram"),
    "rm_h_fp32": ([[2, 7, 64], [2, 300, 64]], 1, FP32, RM, ["l1"] * 2, "l1"),
    "one_page_each": ([[1, 1, 32, 32], [1, 1, 32, 32]], -1, BF16, TILE, ["l1"] * 2, "l1"),
    "big_bf16_w": ([[1, 8, 512, 256], [1, 8, 512, 128]], -1, BF16, TILE, ["l1"] * 2, "dram"),
}


def _mem(name):
    return ttnn.L1_MEMORY_CONFIG if name == "l1" else ttnn.DRAM_MEMORY_CONFIG


@pytest.mark.parametrize("mode", ["default", "forced"])
@pytest.mark.parametrize("case_id", list(CASES))
def test_page_push(case_id, mode, device, monkeypatch):
    shapes, dim, dtype, layout, buffers, out_buffer = CASES[case_id]
    if mode == "forced":
        monkeypatch.setattr(program_descriptor, "COLUMN_MAJOR_MAX_COLUMNS", 0)
        monkeypatch.setattr(program_descriptor, "COLUMN_MAJOR_LIGHT_MAX_COLUMNS", 0)
    torch.manual_seed(sum(map(ord, case_id)))
    host = [torch.randn(s, dtype=torch.float32).to(TORCH_DTYPE[dtype]) for s in shapes]
    tt_inputs = [
        ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=_mem(b))
        for t, b in zip(host, buffers)
    ]
    reference = [ttnn.to_torch(t) for t in tt_inputs] if dtype == BF8 else host
    expected = torch.cat(reference, dim=dim)
    memory_config = _mem(out_buffer) if out_buffer == "l1" else None

    plan = g6_concat_plan(tt_inputs, dim, memory_config=memory_config)
    if mode == "forced":
        assert plan["regime"] == "page_push"
    output = g6_concat(tt_inputs, dim, memory_config=memory_config)
    got = ttnn.to_torch(output)

    assert list(got.shape) == list(expected.shape)
    bits = BITS[got.dtype]
    assert torch.equal(got.view(bits), expected.to(got.dtype).view(bits)), f"{case_id} {mode}: not bit-exact"
