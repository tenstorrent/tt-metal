# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for g6_ones (immutable spec for the implementer).

Cases are exactly the four contracted cases of eval/golden_tests/g6_ones/feature_spec.py
INPUTS (BB-22: no other shape is tested). A case inside the op's SUPPORTED rectangle must
produce ones, compared exactly on bit patterns (helpers.TOLERANCES is ("exact", None) for
every dtype; PCC is meaningless on constant tensors). A case outside SUPPORTED must be
refused with a SupportRefusal, so this file stays valid as refinements grow SUPPORTED.
"""

import pytest
import torch

import ttnn
from ttnn.operations.g6_ones import g6_ones
from ttnn.operations.g6_ones.g6_ones import SUPPORTED
from ttnn.operations._op_contract import SupportRefusal

torch.manual_seed(42)

# (shape, dtype, layout): the golden INPUTS.
CASES = [
    ((1, 1, 32, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT),  # c1: 4 tiles
    ((1, 512, 3072), ttnn.bfloat16, ttnn.TILE_LAYOUT),  # c2: 1536 tiles, largest output
    ((1, 1, 1, 5120), ttnn.float32, ttnn.TILE_LAYOUT),  # c3: height 1, 160 tiles
    ((1, 1, 1024), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),  # c4: one 4096 B RM page
]
CASE_IDS = ["c1_bf16_tile", "c2_bf16_tile", "c3_fp32_tile_h1", "c4_u32_rm"]

ONE_BITS = {ttnn.bfloat16: 0x3F80, ttnn.float32: 0x3F800000, ttnn.uint32: 0x00000001}
BITS_VIEW = {ttnn.bfloat16: torch.int16, ttnn.float32: torch.int32, ttnn.uint32: torch.int32}
TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32, ttnn.uint32: torch.int32}
POISON = {ttnn.bfloat16: 0x7F7F, ttnn.float32: 0x7F7F7F7F, ttnn.uint32: 0x7F7F7F7F}


def torch_reference(shape, dtype):
    return torch.ones(tuple(shape), dtype=TORCH_DTYPE[dtype])


def is_supported(dtype, layout):
    return dtype in SUPPORTED["dtype"] and layout in SUPPORTED["layout"]


def check_ones(out, shape, dtype, layout):
    assert ttnn.is_tensor_storage_on_device(out)
    assert list(out.shape) == list(shape)
    assert out.dtype == dtype
    assert out.layout == layout
    mc = out.memory_config()
    assert mc.buffer_type == ttnn.BufferType.DRAM
    assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    host = ttnn.to_torch(out)
    assert list(host.shape) == list(shape)
    bits = host.contiguous().view(BITS_VIEW[dtype])
    ref = torch_reference(shape, dtype)
    if dtype != ttnn.uint32:
        assert torch.equal(host.to(ref.dtype), ref)
    wrong = int((bits != ONE_BITS[dtype]).sum().item())
    assert wrong == 0, f"{wrong} of {bits.numel()} elements are not the pattern {ONE_BITS[dtype]:#x}"
    return bits


def poisoned_free_range(shape, dtype, layout, device):
    """Allocate a same-size DRAM tensor, fill it with a non-ones pattern, free it."""
    bits = torch.full(tuple(shape), POISON[dtype], dtype=BITS_VIEW[dtype])
    host = bits.view(TORCH_DTYPE[dtype])
    t = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, layout, device, ttnn.DRAM_MEMORY_CONFIG)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(host, dtype=dtype, layout=layout), t)
    addr = t.buffer_address()
    ttnn.deallocate(t)
    return addr


@pytest.mark.parametrize("shape, dtype, layout", CASES, ids=CASE_IDS)
def test_g6_ones(device, expect_error, shape, dtype, layout):
    if not is_supported(dtype, layout):
        with expect_error(SupportRefusal, ""):
            g6_ones(list(shape), dtype=dtype, layout=layout, device=device)
        return
    out = g6_ones(list(shape), dtype=dtype, layout=layout, device=device)
    check_ones(out, shape, dtype, layout)


@pytest.mark.parametrize("shape, dtype, layout", CASES, ids=CASE_IDS)
def test_g6_ones_memory_config_spelled_out(device, shape, dtype, layout):
    if not is_supported(dtype, layout):
        pytest.skip("outside SUPPORTED (refusal covered by test_g6_ones)")
    out = g6_ones(tuple(shape), dtype=dtype, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    check_ones(out, shape, dtype, layout)


@pytest.mark.parametrize("shape, dtype, layout", CASES, ids=CASE_IDS)
def test_g6_ones_dirty_destination_repeatable(device, shape, dtype, layout):
    """Every page is written by the call (no reliance on prior contents) and repeats are bit-identical."""
    if not is_supported(dtype, layout):
        pytest.skip("outside SUPPORTED (refusal covered by test_g6_ones)")
    poisoned_free_range(shape, dtype, layout, device)
    first = g6_ones(list(shape), dtype=dtype, layout=layout, device=device)
    bits_first = check_ones(first, shape, dtype, layout)
    ttnn.deallocate(first)
    poisoned_free_range(shape, dtype, layout, device)
    second = g6_ones(list(shape), dtype=dtype, layout=layout, device=device)
    bits_second = check_ones(second, shape, dtype, layout)
    assert torch.equal(bits_first, bits_second)


def test_g6_ones_new_storage(device):
    shape, dtype, layout = CASES[0]
    if not is_supported(dtype, layout):
        pytest.skip("outside SUPPORTED")
    a = g6_ones(list(shape), dtype=dtype, layout=layout, device=device)
    b = g6_ones(list(shape), dtype=dtype, layout=layout, device=device)
    assert a.buffer_address() != b.buffer_address()
    zeros = ttnn.from_torch(torch.zeros(shape, dtype=TORCH_DTYPE[dtype]), dtype=dtype, layout=layout)
    ttnn.copy_host_to_device_tensor(zeros, a)
    check_ones(b, shape, dtype, layout)


def test_g6_ones_cache_order(device):
    """c1, c2, c1 in one process: an incomplete program-cache key would replay the wrong page count."""
    for shape, dtype, layout in (CASES[0], CASES[1], CASES[0]):
        if not is_supported(dtype, layout):
            pytest.skip("outside SUPPORTED")
        out = g6_ones(list(shape), dtype=dtype, layout=layout, device=device)
        check_ones(out, shape, dtype, layout)
        ttnn.deallocate(out)


# Refinement 5: g6_ones takes every call ttnn.ones takes (any rank, zero volume, L1, sharded, no device)
# and raises what ttnn.ones raises otherwise: TypeError for an argument its binding cannot convert,
# RuntimeError for a spec that cannot be stored. Full replay against ttnn.ones: test_g6_ones_ttnn_calls.py.
@pytest.mark.parametrize(
    "shape",
    [(1, -1, 32), (1, 1.5, 32), "1,1,32,128", None, 32],
    ids=["negative", "float", "string", "none", "int"],
)
def test_g6_ones_rejects_bad_shape(device, expect_error, shape):
    with expect_error(TypeError, ""):
        g6_ones(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)


def test_g6_ones_rejects_bad_dtype_and_layout(device, expect_error):
    with expect_error(TypeError, ""):
        g6_ones([1, 1, 32, 128], dtype=torch.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(TypeError, ""):
        g6_ones([1, 1, 32, 128], dtype=ttnn.bfloat16, layout="TILE", device=device)
    with expect_error(RuntimeError, ""):
        g6_ones([1, 1, 32, 128], dtype=ttnn.bfloat8_b, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)


def test_g6_ones_rejects_bad_memory_config(device, expect_error):
    # L1_HEIGHT_SHARDED_MEMORY_CONFIG carries no shard spec: ttnn.ones raises RuntimeError for it.
    with expect_error(RuntimeError, ""):
        g6_ones(
            [1, 1, 32, 128],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG,
        )
    with expect_error(TypeError, ""):
        g6_ones([1, 1, 32, 128], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config="L1")


def test_g6_ones_without_device_is_host():
    out = g6_ones([1, 1, 32, 128], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=None)
    assert not ttnn.is_tensor_storage_on_device(out)
    assert torch.equal(ttnn.to_torch(out), torch.ones((1, 1, 32, 128), dtype=torch.bfloat16))
