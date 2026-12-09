# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Independent reference, inputs and checks of the aten_unary pre-migration suite.

The reference is the golden suite's own (eval/golden_tests/aten_unary/helpers.py): torch's op on the CPU, its per-op
rule (`allowed`: the exact ops and int32 exactly, the others within the op's tolerance of torch's float32 result,
bfloat16 as that value rounded once), its seeded inputs (`make_input`) and its upload, which fills x's tile padding
with a poison (NaN, int32 12345) so an op that reads or writes the padding shows. None of it calls the operation.
"""

from __future__ import annotations

import math

import torch
import ttnn

from eval.golden_tests.aten_unary import helpers as golden

OPS = tuple(golden.OPS)
INT32_OPS = tuple(golden.INT32_OPS)
FLOAT_ONLY_OPS = tuple(op for op in OPS if op not in INT32_OPS)
POISON = golden.POISON
TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32, ttnn.int32: torch.int32}
DTYPE_NAME = {ttnn.bfloat16: "bf16", ttnn.float32: "f32", ttnn.int32: "i32"}
TILE = 32


def make_x(shape, op, dtype, *, seed=0, values="random", position=0):
    """x of `shape` in dtype's torch twin. values: "random" / "rotary" (the golden inputs of `op`), or "coords" (every
    element its own centred index: an exact op's output then shows any element read from the wrong place)."""
    shape = tuple(shape)
    if values == "coords":
        n = math.prod(shape)
        return (torch.arange(n, dtype=torch.int64) - n // 2).to(TORCH_DTYPE[dtype]).reshape(shape)
    return golden.make_input(shape, op, dtype, values=values, position=position, seed=seed)


def upload(x, device, dtype, memory_config=None):
    """x on the device, TILE, interleaved (DRAM unless `memory_config`), its tile padding poisoned."""
    return golden.create_ttnn_input_tensor(
        x, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG
    )


def tiles_of(shape):
    """Tiles of a TILE tensor of logical `shape` with the default padding (rank 0 and 1 are one row of tiles)."""
    shape = list(shape)
    h = shape[-2] if len(shape) >= 2 else 1
    w = shape[-1] if len(shape) >= 1 else 1
    batch = math.prod(shape[:-2]) if len(shape) > 2 else 1
    return batch * math.ceil(h / TILE) * math.ceil(w / TILE)


def check(out, x, *, op, dtype, memory_config=None, x_tt=None):
    """`out` is aten_unary(x, op=op, memory_config=memory_config): the golden check (shape, dtype, TILE, every element
    against torch, zeros in the output's tile padding), then the metadata the op promises: on device, 32x32 tiles, x's
    padded shape, an interleaved buffer in the requested buffer type (DRAM by default), a buffer of its own."""
    assert isinstance(out, ttnn.Tensor), f"aten_unary returns one ttnn.Tensor, got {type(out).__name__}"
    golden.check_unary(out, x, op=op, dtype=dtype, expected_layout=ttnn.TILE_LAYOUT)
    assert ttnn.is_tensor_storage_on_device(out), "the output must be on the device"
    assert list(out.tile.tile_shape) == [TILE, TILE], f"output tile {list(out.tile.tile_shape)} is not 32x32"
    mc = out.memory_config()
    want = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, f"output memory layout {mc.memory_layout}"
    assert mc.buffer_type == want.buffer_type, f"output buffer type {mc.buffer_type}, expected {want.buffer_type}"
    if x_tt is not None:
        assert list(out.padded_shape) == list(x_tt.padded_shape), (
            f"output padded shape {list(out.padded_shape)} differs from x's {list(x_tt.padded_shape)} "
            "(both the default tile padding of the shape)"
        )
        assert out.buffer_address() != x_tt.buffer_address(), "the output must not reuse x's buffer"


def assert_untouched(x_tt, x, dtype):
    """x's device tensor still holds x, and its tile padding still holds the poison: the op only reads its input."""
    back = ttnn.to_torch(x_tt).reshape(x.shape)
    assert torch.equal(back, x), "aten_unary changed its input"
    padding = golden.output_padding(x_tt, list(x.shape))
    if dtype == ttnn.int32:
        assert bool((padding == int(POISON[dtype])).all()), "aten_unary changed its input's tile padding"
    else:
        assert bool(torch.isnan(padding).all()), "aten_unary changed its input's tile padding"


def fresh_program_cache(device):
    """An empty, enabled program cache: the known state a cache sequence starts from."""
    ttnn.synchronize_device(device)
    device.clear_program_cache()
    device.enable_program_cache()
    assert device.num_program_cache_entries() == 0, "clear_program_cache left entries behind"


def call(entry, *args, **kwargs):
    """One call through the suite's entry. The source dispatches exactly one ttnn.generic_op per call (one fused
    program); the native route none (its guard fails any)."""
    out = entry(*args, **kwargs)
    expected = 1 if entry.mode == "source" else 0
    assert entry.last_dispatches == expected, f"{entry.mode} call made {entry.last_dispatches} generic_op dispatches"
    return out


def call_counted(device, entry, *args, **kwargs):
    """`call`, and how many program-cache entries it added (counted around the call only: inputs are uploaded before
    it and nothing is read back inside it)."""
    before = device.num_program_cache_entries()
    out = call(entry, *args, **kwargs)
    return out, device.num_program_cache_entries() - before
