# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for gen_empty_like (immutable spec for the implementer).

Cases are exactly the four contracted cases of eval/golden_tests/gen_empty_like/feature_spec.py
(BB-22) plus the cases the spec's rules require (new storage, placement, no program, validation).
No value of the result is compared: torch.empty_like's values are unspecified, and so are the
op's (helpers.TOLERANCES is ("metadata", None)). The gate is shape, dtype, layout, memory
configuration (shard spec included), device, new storage, zero programs, x unchanged.
"""

import pytest
import torch

import ttnn
from ttnn.operations.gen_empty_like import gen_empty_like
from eval.sharding import auto_shard_config

torch.manual_seed(42)

CASES = [
    ((1, 1, 1, 5120), "DRAM/INTERLEAVED"),  # c1: 160 tiles
    ((1, 8, 1, 1280), "DRAM/INTERLEAVED"),  # c2: 8 x 40 tiles
    ((1, 1, 16, 5120), "DRAM/INTERLEAVED"),  # c3: 160 tiles, height 16
    ((1, 1, 32, 20480), "L1/WIDTH_SHARDED"),  # c4: 640 tiles, L1 width-sharded
]
CASE_IDS = ["c1_dram", "c2_dram", "c3_dram", "c4_l1_width_sharded"]

DTYPE = ttnn.bfloat16
LAYOUT = ttnn.TILE_LAYOUT


def torch_reference(torch_input):
    # Only shape and dtype of the reference are meaningful.
    return torch.empty_like(torch_input)


def memory_config_for(memory, shape, device):
    if memory == "DRAM/INTERLEAVED":
        return ttnn.DRAM_MEMORY_CONFIG
    if memory == "L1/WIDTH_SHARDED":
        return auto_shard_config(shape, ttnn.ShardStrategy.WIDTH, layout=LAYOUT, dtype=DTYPE, device=device)
    raise ValueError(memory)


def make_input(shape, memory, device):
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    x = ttnn.from_torch(
        torch_input, dtype=DTYPE, layout=LAYOUT, device=device, memory_config=memory_config_for(memory, shape, device)
    )
    return torch_input, x


def bits(t):
    return ttnn.to_torch(t).contiguous().view(torch.int16)


def check_like(y, x, torch_input):
    ref = torch_reference(torch_input)
    assert ttnn.is_tensor_storage_on_device(y)
    assert list(y.shape) == list(ref.shape) == list(x.shape)
    assert y.dtype == x.dtype == DTYPE
    assert y.layout == x.layout == LAYOUT
    got, want = y.memory_config(), x.memory_config()
    assert got.buffer_type == want.buffer_type
    assert got.memory_layout == want.memory_layout
    assert str(got.shard_spec) == str(want.shard_spec)
    assert str(got) == str(want)
    assert y.buffer_address() != x.buffer_address(), "result aliases input_tensor"


@pytest.mark.parametrize("shape, memory", CASES, ids=CASE_IDS)
def test_gen_empty_like(device, shape, memory):
    torch_input, x = make_input(shape, memory, device)
    snapshot = bits(x)

    device.enable_program_cache()
    device.clear_program_cache()
    before = device.num_program_cache_entries()
    y = gen_empty_like(x)
    assert device.num_program_cache_entries() - before == 0, "gen_empty_like launched a device program"

    check_like(y, x, torch_input)
    assert torch.equal(bits(x), snapshot), "input_tensor changed"

    # New storage: a write into y lands and leaves x unchanged.
    loud = torch.full(shape, -3.0, dtype=torch.bfloat16)
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(loud, dtype=DTYPE, layout=LAYOUT, memory_config=y.memory_config()), y
    )
    assert torch.equal(bits(y), loud.view(torch.int16))
    assert torch.equal(bits(x), snapshot), "writing the result changed input_tensor"

    ttnn.deallocate(y)
    ttnn.deallocate(x)


def test_gen_empty_like_three_live_outputs(device):
    shape, memory = CASES[0]
    torch_input, x = make_input(shape, memory, device)
    outputs = [gen_empty_like(x) for _ in range(3)]
    for y in outputs:
        check_like(y, x, torch_input)
    addresses = [x.buffer_address()] + [y.buffer_address() for y in outputs]
    assert len(set(addresses)) == len(addresses), f"buffers reused: {[hex(a) for a in addresses]}"
    for y in outputs:
        ttnn.deallocate(y)
    ttnn.deallocate(x)


def test_gen_empty_like_host_tensor_returns_host_tensor():
    """Refinement 3: a host input with no device= returns a host tensor like it (was a refusal
    up to Refinement 2b). Full coverage in test_gen_empty_like_host_tensor.py."""
    x = ttnn.from_torch(torch.randn(1, 1, 1, 5120, dtype=torch.bfloat16), dtype=DTYPE, layout=LAYOUT)
    y = gen_empty_like(x)
    assert y.storage_type() == ttnn.StorageType.HOST
    assert y.spec == x.spec


def test_gen_empty_like_answers_rank_3(device):
    """Refinement 4: a rank-3 input is answered like ttnn.empty_like (was the rank-4 refusal)."""
    x = ttnn.from_torch(
        torch.randn(1, 1, 5120, dtype=torch.bfloat16),
        dtype=DTYPE,
        layout=LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    y = gen_empty_like(x)
    assert y.spec == x.spec
    assert y.storage_type() == ttnn.StorageType.DEVICE
    assert y.buffer_address() != x.buffer_address()
