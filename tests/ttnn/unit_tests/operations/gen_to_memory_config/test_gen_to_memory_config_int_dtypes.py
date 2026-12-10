# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 6: uint32 / int32 tiles move through every regime, bit-equal to native to_memory_config.

The Qwen form that was refused (uint32 TILE [1, 1, 32, 128] DRAM interleaved -> the same placement) is a
zero-program call in native ttnn: it returns the input tensor itself. Ours must do the same.
"""

import pytest
import torch
import ttnn

from ttnn.operations.gen_to_memory_config import gen_to_memory_config, plan_of

from .test_gen_to_memory_config import CASES, SUPPORTED_CELLS, _memory_config, _skip_unless_grid_fits, _check_result

# One case per regime / alignment the program path can take.
REGIME_CASES = {
    "Qwen 2058": CASES["Qwen 2058"],  # pull_shard, H = 1 (valid face rows only)
    "FLUX 313": CASES["FLUX 313"],  # pull_shard, H = 16
    "Qwen 2064": CASES["Qwen 2064"],  # pull_shard from L1 interleaved
    "Qwen 2105": CASES["Qwen 2105"],  # pull_bank, H = 77
    "Qwen 2071": CASES["Qwen 2071"],  # push_shard, uneven last shard
    "Qwen 2062": CASES["Qwen 2062"],  # push_shard, H = 6
    "Qwen 2178": CASES["Qwen 2178"],  # bounce into DRAM width sharded
    "push_bank": SUPPORTED_CELLS["push_bank"],
    "bounce": SUPPORTED_CELLS["bounce"],
}

DTYPES = {ttnn.uint32: torch.int32, ttnn.int32: torch.int32}


def _int_input(device, shape, memory, dtype, seed=7):
    torch.manual_seed(seed)
    lo, hi = (0, 2**31 - 1) if dtype == ttnn.uint32 else (-(2**31), 2**31 - 1)
    torch_input = torch.randint(lo, hi, shape, dtype=torch.int64).to(DTYPES[dtype])
    return ttnn.from_torch(
        torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_memory_config(memory)
    )


def test_qwen_uint32_equal_placement_returns_input(device):
    tt_input = _int_input(device, [1, 1, 32, 128], {"buffer": "dram", "scheme": "interleaved"}, ttnn.uint32)
    entries = device.num_program_cache_entries()
    output = gen_to_memory_config(tt_input, ttnn.DRAM_MEMORY_CONFIG)
    assert output is tt_input
    assert device.num_program_cache_entries() == entries


@pytest.mark.parametrize("dtype", list(DTYPES), ids=["uint32", "int32"])
@pytest.mark.parametrize("case_id", list(REGIME_CASES))
def test_int_dtype_matches_native(device, case_id, dtype):
    shape, in_memory, out_memory = REGIME_CASES[case_id]
    _skip_unless_grid_fits(device, in_memory, out_memory)
    tt_input = _int_input(device, shape, in_memory, dtype)
    out_config = _memory_config(out_memory)
    assert plan_of(tt_input, out_config)["page_size"] == tt_input.buffer_aligned_page_size()

    output = gen_to_memory_config(tt_input, out_config)
    _check_result(output, tt_input, out_config)

    native = ttnn.to_memory_config(tt_input, out_config)
    assert output.dtype == native.dtype
    assert output.layout == native.layout
    assert list(output.shape) == list(native.shape)
    assert list(output.padded_shape) == list(native.padded_shape)
    assert output.memory_config() == native.memory_config()
    assert torch.equal(ttnn.to_torch(output), ttnn.to_torch(native))
