# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""stream_lean_bindings(): the interleaved stream with split readers and one ring counter a writer hart declares its
operand rings the other way round (the compute kernel their producer, each reader their consumer) and drains
cb_out_tiles with the lean writer. The rule's domain, and the result within one bfloat16 ULP with a tt-metal program
before the op and after it, in one device session (the ring protocols' hand-over between programs).
"""

import pytest
import torch
import ttnn

import ttnn.operations.generated.add.add_program_artifacts as art
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import bfloat16_ulps, memory_config_for
from ttnn.operations.generated.add.add import add


def test_rule_domain():
    assert art.stream_lean_bindings((1, 1, 1), True, False, 8)
    assert art.stream_lean_bindings((2, 2, 2), True, False, 8)
    # C != W: slower, and the lean writer cannot be expressed
    assert not art.stream_lean_bindings((2, 4, 2), True, False, 8)
    assert not art.stream_lean_bindings((1, 4, 1), True, False, 8)
    assert not art.stream_lean_bindings((1, 1, 1), False, False, 8)  # one reader kernel
    assert not art.stream_lean_bindings((1, 1, 1), True, True, 8)  # number-operand: reader_b writes the number tile
    assert not art.stream_lean_bindings((1, 1, 1), True, False, 0)  # implicit-sync writer


# (shape, b width-sharded in L1, dtype= passed)
CALLS = {
    "llama_decode_b_width_sharded": ((1, 1, 32, 2048), True, True),
    "llama_decode_dram": ((1, 1, 32, 2048), False, False),
    "multi_tile_dram": ((1, 1, 1024, 2048), False, False),
    "yolo_1600x128_dram": ((1, 1, 1600, 128), False, False),
}


@pytest.mark.parametrize("call", list(CALLS))
def test_between_tt_metal_programs(device, call):
    shape, b_width, with_dtype = CALLS[call]
    torch.manual_seed(0)
    ta = torch.randn(shape, dtype=torch.bfloat16)
    tb = torch.randn(shape, dtype=torch.bfloat16)
    a = ttnn.from_torch(
        ta, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    mem = memory_config_for(device, shape, "width" if b_width else "DRAM")
    b = ttnn.from_torch(tb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)
    assert torch.equal(ttnn.to_torch(ttnn.to_layout(a, ttnn.ROW_MAJOR_LAYOUT)), ta)  # a tt-metal program before
    kw = {"dtype": ttnn.bfloat16} if with_dtype else {}
    for _ in range(2):
        out = add(a, b, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
        res = ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))  # a tt-metal program after (untagged transfers)
        expected = (ta.float() + tb.float()).to(torch.bfloat16)
        assert int(bfloat16_ulps(res, expected).max()) <= 1, call
        assert torch.equal(ttnn.to_torch(out), res)
