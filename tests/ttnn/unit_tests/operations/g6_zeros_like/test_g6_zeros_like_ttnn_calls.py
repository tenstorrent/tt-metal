# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 6: g6_zeros_like answers every call ttnn's own unit tests make to ttnn.zeros_like.

One case per call form of ttnn_unit_test_refusals.md (run r19: 65 of 104 calls refused, 21 reasons): the
dtype overrides of test_sort / test_creation / test_cumsum, the tile-unaligned and rank-0/1 TILE inputs of
test_cumsum / test_cumprod / test_sort, integer inputs, plus the other call forms ttnn takes (tensor=
keyword, optional_tensor, layout and memory_config overrides, zero volume). Each output is compared with
ttnn.zeros_like on the same input: shape, padded shape, dtype, layout, memory config, topology, the bytes,
the returned buffer (optional_tensor), and the programs launched: Refinement 7, every form with a nonzero
volume is written by exactly one program of this op (native host-writes most forms; this op never does),
a zero-volume form launches none. Sharded outputs (height / width / block, L1 and DRAM) included.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_zeros_like import g6_zeros_like

T, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG


def _sharded(shape, strategy, y, x, layout=T):
    return ttnn.create_sharded_memory_config(
        shape, core_grid=ttnn.CoreGrid(y=y, x=x), strategy=strategy, use_height_and_width_as_shard_shape=False
    )


def _dram_height_sharded(shard_shape, num_banks=8):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_banks - 1, 0))])
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )


HS, WS, BS = ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH, ttnn.ShardStrategy.BLOCK

# id: (shape, input dtype, input layout, kwargs)
CALLS = {
    # 15x / 1x / 1x: test_sort's index buffers, zeros_like(x, dtype=uint16 / uint32).
    "sort_bf16_to_uint16": ((1, 1, 32, 64), ttnn.bfloat16, T, dict(dtype=ttnn.uint16)),
    "sort_bf16_to_uint16_unaligned": ((1, 1, 20, 16), ttnn.bfloat16, T, dict(dtype=ttnn.uint16)),
    "sort_bf16_to_uint32": ((1, 1, 32, 64), ttnn.bfloat16, T, dict(dtype=ttnn.uint32)),
    "sort_uint16_to_uint32": ((1, 1, 64, 32), ttnn.uint16, T, dict(dtype=ttnn.uint32)),
    "uint16_input": ((1, 1, 64, 32), ttnn.uint16, T, dict()),
    # test_creation::test_zeros_like_dtype_override.
    "uint32_to_bf16": ((32, 32), ttnn.uint32, T, dict(dtype=ttnn.bfloat16)),
    "uint32_to_fp32": ((1, 2, 64, 64), ttnn.uint32, T, dict(dtype=ttnn.float32)),
    "bf16_to_fp32": ((1, 2, 64, 64), ttnn.bfloat16, T, dict(dtype=ttnn.float32)),
    "fp32_to_bf16": ((32, 32), ttnn.float32, T, dict(dtype=ttnn.bfloat16)),
    # test_cumsum / test_cumprod: tile-unaligned, rank 0 and 1, high-rank TILE inputs (device program).
    "rank0_fp32": ((), ttnn.float32, T, dict()),
    "rank1_fp32": ((1,), ttnn.float32, T, dict(dtype=None, layout=T)),
    "rank7_bf16": ((5, 5, 5, 5, 1, 1, 1), ttnn.bfloat16, T, dict()),
    "unaligned_1x1x20x16_bf16": ((1, 1, 20, 16), ttnn.bfloat16, T, dict()),
    "unaligned_2x3_fp32": ((2, 3), ttnn.float32, T, dict(dtype=None, layout=T)),
    "unaligned_2x3_fp32_to_bf16": ((2, 3), ttnn.float32, T, dict(dtype=ttnn.bfloat16, layout=T)),
    "unaligned_33x35x37_fp32": ((33, 35, 37), ttnn.float32, T, dict()),
    "unaligned_7x13x129x33_fp32": ((7, 13, 129, 33), ttnn.float32, T, dict()),
    "unaligned_2x3x5x33x128_fp32": ((2, 3, 5, 33, 128), ttnn.float32, T, dict()),
    "unaligned_5x2x3x5x33x128_bf16": ((5, 2, 3, 5, 33, 128), ttnn.bfloat16, T, dict(dtype=ttnn.bfloat16)),
    "unaligned_1x4736_fp32": ((1, 4736), ttnn.float32, T, dict()),
    "unaligned_1x2048x1x64_bf16": ((1, 2048, 1, 64), ttnn.bfloat16, T, dict()),
    "unaligned_1x55x43_bf16": ((1, 55, 43), ttnn.bfloat16, T, dict()),
    "unaligned_11x29x14x1_bf16": ((11, 29, 14, 1), ttnn.bfloat16, T, dict()),
    # Other forms ttnn.zeros_like takes.
    "bf16_to_bf8b": ((64, 64), ttnn.bfloat16, T, dict(dtype=ttnn.bfloat8_b)),
    "bf16_to_bf4b": ((64, 64), ttnn.bfloat16, T, dict(dtype=ttnn.bfloat4_b)),
    "int32_input": ((7, 13, 129, 33), ttnn.int32, T, dict()),
    "uint8_input": ((64, 64), ttnn.uint8, T, dict()),
    "rm_to_tile": ((2, 3), ttnn.bfloat16, RM, dict(layout=T)),
    "tile_to_rm": ((64, 64), ttnn.bfloat16, T, dict(layout=RM)),
    "rm_bf16_to_fp32": ((64, 64), ttnn.bfloat16, RM, dict(dtype=ttnn.float32)),
    "rm_rank0_fp32": ((), ttnn.float32, RM, dict()),
    "tile_to_l1": ((64, 64), ttnn.bfloat16, T, dict(memory_config=L1)),
    "zero_volume_tile": ((0, 64), ttnn.bfloat16, T, dict()),
    # Refinement 7: sharded outputs (native host-writes them; this op writes each shard on device).
    "height_sharded_l1_bf16": (
        (1, 1, 256, 64),
        ttnn.bfloat16,
        T,
        dict(memory_config=_sharded((1, 1, 256, 64), HS, 1, 8)),
    ),
    "width_sharded_l1_fp32": (
        (1, 1, 64, 256),
        ttnn.float32,
        T,
        dict(memory_config=_sharded((1, 1, 64, 256), WS, 1, 8)),
    ),
    "block_sharded_l1_bf16": (
        (1, 1, 128, 256),
        ttnn.bfloat16,
        T,
        dict(memory_config=_sharded((1, 1, 128, 256), BS, 4, 8)),
    ),
    "block_sharded_l1_bf8b": (
        (1, 1, 128, 256),
        ttnn.bfloat16,
        T,
        dict(dtype=ttnn.bfloat8_b, memory_config=_sharded((1, 1, 128, 256), BS, 4, 8)),
    ),
    "height_sharded_l1_rm_bf16": (
        (1, 1, 64, 64),
        ttnn.bfloat16,
        RM,
        dict(memory_config=_sharded((1, 1, 64, 64), HS, 1, 2)),
    ),
    "height_sharded_dram_bf16": ((1, 1, 256, 64), ttnn.bfloat16, T, dict(memory_config=_dram_height_sharded((32, 64)))),
    "height_sharded_dram_uneven_uint32": (
        (1, 1, 224, 64),
        ttnn.uint32,
        T,
        dict(memory_config=_dram_height_sharded((32, 64))),
    ),
}


def _torch_input(shape, dtype):
    torch.manual_seed(0)
    if dtype in (ttnn.uint8, ttnn.uint16, ttnn.uint32, ttnn.int32):
        return torch.randint(1, 10, shape, dtype=torch.int32)
    return torch.randn(shape, dtype=torch.float32) + 3.0  # no zeros in the input


def _raw(t):
    t = t.contiguous()
    if t.dtype.is_floating_point:
        t = t.to(torch.float32)
        return t.view(torch.int32)
    return t.to(torch.int64)


def _programs_launched(device, fn):
    ttnn.synchronize_device(device)
    device.clear_program_cache()
    out = fn()
    ttnn.synchronize_device(device)
    return out, device.num_program_cache_entries()


@pytest.mark.parametrize("call_form", ["positional", "tensor_keyword", "optional_tensor"])
@pytest.mark.parametrize("case", list(CALLS))
def test_ttnn_call_matches_native(device, case, call_form):
    shape, dtype, layout, kwargs = CALLS[case]
    x = ttnn.from_torch(_torch_input(shape, dtype), dtype=dtype, layout=layout, device=device, memory_config=DRAM)
    out_dtype = kwargs.get("dtype") or dtype
    out_layout = kwargs.get("layout") or layout
    out_memory_config = kwargs.get("memory_config") or DRAM

    def prefilled():
        return ttnn.from_torch(
            torch.full(shape, 7, dtype=torch.float32),
            dtype=out_dtype,
            layout=out_layout,
            device=device,
            memory_config=out_memory_config,
        )

    optional = prefilled() if call_form == "optional_tensor" else None
    if call_form == "positional":
        ours, ours_programs = _programs_launched(device, lambda: g6_zeros_like(x, **kwargs))
    elif call_form == "tensor_keyword":
        ours, ours_programs = _programs_launched(device, lambda: g6_zeros_like(tensor=x, **kwargs))
    else:
        ours, ours_programs = _programs_launched(device, lambda: g6_zeros_like(x, optional_tensor=optional, **kwargs))
        assert ours.buffer_address() == optional.buffer_address(), "optional_tensor's buffer must be the output"

    native_optional = prefilled() if call_form == "optional_tensor" else None
    native_kwargs = dict(kwargs, optional_tensor=native_optional) if native_optional is not None else kwargs
    native, _ = _programs_launched(device, lambda: ttnn.zeros_like(x, **native_kwargs))

    assert ttnn.is_tensor_storage_on_device(ours)
    for attr in ("shape", "padded_shape", "dtype", "layout"):
        assert getattr(ours, attr) == getattr(native, attr), f"{attr}: {getattr(ours, attr)} != {getattr(native, attr)}"
    assert ours.memory_config() == native.memory_config()
    assert str(ours.tensor_topology()) == str(native.tensor_topology())
    want_programs = 0 if ours.logical_volume() == 0 else 1
    assert ours_programs == want_programs, f"programs launched: ours {ours_programs}, want {want_programs}"

    if ours.logical_volume() == 0:
        return
    actual, expected = ttnn.to_torch(ours), ttnn.to_torch(native)
    assert list(actual.shape) == list(shape)
    n_wrong = int((_raw(actual) != 0).sum().item())
    assert n_wrong == 0, f"{n_wrong} of {actual.numel()} elements are not +0"
    assert torch.equal(_raw(actual), _raw(expected))
