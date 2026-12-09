# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""gen_clone with an L1 tensor: bit-exact on the L1 forms and the block rule of the plan.

A core that reads its whole range and then writes it (one block per core) is right where DRAM bandwidth binds and 2.7x behind
ttnn.clone on an L1 bf16 [1,128,256,256]; with an L1 tensor the range is copied in L1_BLOCKS_PER_CORE_KNOB blocks that overlap
reading and writing. DRAM to DRAM keeps one block per core."""
import pytest
import torch

import ttnn
from ttnn.operations.gen_clone import gen_clone, gen_clone_plan
from ttnn.operations.gen_clone import gen_clone_program_descriptor as _pd

_L1, _DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
_DT = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}


def _tensor(device, shape, dtype, memory_config):
    torch.manual_seed(0)
    return ttnn.from_torch(
        torch.randn(shape, dtype=_DT[dtype]), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )


@pytest.mark.parametrize(
    "shape,dtype,mem_in,mem_out",
    [
        ([1, 128, 256, 256], ttnn.bfloat16, _L1, None),
        ([1, 128, 256, 256], ttnn.bfloat16, _DRAM, _L1),
        ([1, 128, 256, 256], ttnn.bfloat16, _L1, _DRAM),
        ([1, 64, 128, 256], ttnn.float32, _L1, None),
        ([1, 32, 64, 256], ttnn.bfloat16, _L1, None),
    ],
    ids=["l1_bf16", "dram_to_l1_bf16", "l1_to_dram_bf16", "l1_fp32", "l1_bf16_small"],
)
def test_clone_l1_forms_bit_exact(device, shape, dtype, mem_in, mem_out):
    x = _tensor(device, shape, dtype, mem_in)
    out = gen_clone(x) if mem_out is None else gen_clone(x, memory_config=mem_out)
    assert out.memory_config().buffer_type == (mem_in if mem_out is None else mem_out).buffer_type
    assert torch.equal(ttnn.to_torch(out), ttnn.to_torch(x))


def test_clone_blocks_by_placement(device):
    l1 = gen_clone_plan(_tensor(device, [1, 128, 256, 256], ttnn.bfloat16, _L1))
    dram = gen_clone_plan(_tensor(device, [16, 12, 128, 128], ttnn.float32, _DRAM))
    assert l1["num_blocks_max"] >= _pd.L1_BLOCKS_PER_CORE_KNOB - 1, l1
    # DRAM to DRAM keeps BLOCKS_PER_CORE_KNOB blocks per core (the staging cap of a 4 KB fp32 page may split it once more)
    assert _pd.BLOCKS_PER_CORE_KNOB == 1 and dram["num_blocks_max"] <= 2 < l1["num_blocks_max"], (dram, l1)
