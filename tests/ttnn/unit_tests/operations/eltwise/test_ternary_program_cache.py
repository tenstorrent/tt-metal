# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Program-cache hits of the ternary ops (where, addcmul, lerp).

On a hit, TernaryProgramFactory::override_runtime_arguments rebuilds the per-core runtime args and re-applies them
only when they differ from the ones the cached program holds; otherwise it returns only the tensor arguments.
These tests reuse one cache entry across calls that must change the args (a new scalar, the same volume in another
shape) and calls that must not (in-place vs out-of-place, moved buffers), and compare every call with torch.

Fields excluded from the hash and carried in runtime args:
- scalar_input_a / scalar_input_b: the compute kernel's scalar_arg (where TTS/TST, addcmul value, lerp weight)
- logical height and the outer dims: a non-broadcast H, N and C share a program (only W and H == 1 are keyed)
- buffer addresses: the tensor arguments, applied on every hit
"""

import pytest
import torch

import ttnn


@pytest.fixture
def isolate_program_cache(device):
    """Ensure each test starts with an empty program cache and cleans up after."""
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    yield
    device.disable_and_clear_program_cache()


def _to_tt(device, t, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


def _inputs(op, shape, seed, row_bcast=False):
    """The op's torch inputs. row_bcast makes the second operand (where's predicate, lerp's end) a single row."""
    torch.manual_seed(seed)
    bcast_shape = (*shape[:-2], 1, shape[-1]) if row_bcast else shape
    if op in ("where_tts", "where_tst"):
        return [torch.randint(0, 2, bcast_shape).to(torch.bfloat16), torch.randn(shape, dtype=torch.bfloat16)]
    if op == "addcmul":
        return [torch.randn(shape, dtype=torch.bfloat16) for _ in range(3)]
    return [torch.randn(shape, dtype=torch.bfloat16), torch.randn(bcast_shape, dtype=torch.bfloat16)]


def _run(op, tt_inputs, scalar, output_tensor=None):
    if op == "where_tts":
        return ttnn.where(tt_inputs[0], tt_inputs[1], scalar, output_tensor=output_tensor)
    if op == "where_tst":
        return ttnn.where(tt_inputs[0], scalar, tt_inputs[1], output_tensor=output_tensor)
    if op == "addcmul":
        return ttnn.addcmul(*tt_inputs, value=scalar, output_tensor=output_tensor)
    return ttnn.lerp(*tt_inputs, scalar, output_tensor=output_tensor)


def _check(op, inputs, scalar, out):
    out = ttnn.to_torch(out).float()
    x = [t.float() for t in inputs]
    if op == "where_tts":
        torch.testing.assert_close(out, torch.where(x[0] != 0, x[1], scalar).expand_as(out), rtol=0, atol=0)
    elif op == "where_tst":
        torch.testing.assert_close(out, torch.where(x[0] != 0, scalar, x[1]).expand_as(out), rtol=0, atol=0)
    elif op == "addcmul":
        torch.testing.assert_close(out, x[0] + scalar * x[1] * x[2], rtol=1.6e-2, atol=1e-1)
    else:
        torch.testing.assert_close(out, torch.lerp(x[0], x[1].expand_as(x[0]), scalar), rtol=1.6e-2, atol=1e-1)


def _in_place_target(op, tt_inputs):
    """The input an in-place call writes into: the full-shape tensor operand."""
    return tt_inputs[1] if op.startswith("where") else tt_inputs[0]


OPS = ["where_tts", "where_tst", "addcmul", "lerp"]
# Exact in bfloat16, so where (no arithmetic) compares bit-exact. Repeats exercise the unchanged-args hit, changes
# in both directions the re-apply.
SCALARS = {
    "where_tts": [2.5, -7.0, -7.0, 2.5],
    "where_tst": [-3.0, 0.5, 0.5, -3.0],
    "addcmul": [0.5, -2.0, -2.0, 0.5],
    "lerp": [0.25, 0.75, 0.75, 0.25],
}


@pytest.mark.parametrize("op", OPS)
def test_ternary_cache_hit_new_scalar(device, isolate_program_cache, op):
    """The scalar is out of the hash: four calls share one program, and each must use its own scalar."""
    shape = (1, 1, 64, 128)
    for seed, scalar in enumerate(SCALARS[op]):
        inputs = _inputs(op, shape, seed)
        tt_inputs = [_to_tt(device, t) for t in inputs]
        with device.cache_entries_counter.measure():
            out = _run(op, tt_inputs, scalar)
        _check(op, inputs, scalar, out)
    assert device.cache_entries_counter.total == 1


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("first_inplace", [True, False], ids=["inplace_first", "outofplace_first"])
def test_ternary_cache_hit_inplace_and_outofplace(device, isolate_program_cache, op, first_inplace):
    """In-place and out-of-place calls share one program with equal per-core args: only the output binding moves."""
    shape = (1, 1, 64, 128)
    scalar = SCALARS[op][0]
    for seed, inplace in enumerate([first_inplace, not first_inplace, first_inplace, not first_inplace]):
        inputs = _inputs(op, shape, seed)
        tt_inputs = [_to_tt(device, t) for t in inputs]
        target = _in_place_target(op, tt_inputs) if inplace else None
        with device.cache_entries_counter.measure():
            out = _run(op, tt_inputs, scalar, output_tensor=target)
        if inplace:
            assert out.buffer_address() == target.buffer_address()
        else:
            assert all(out.buffer_address() != t.buffer_address() for t in tt_inputs)
        _check(op, inputs, scalar, out)
    assert device.cache_entries_counter.total == 1


# The same volume and width in other outer dims and heights: one program, different per-core args (#54235). The
# first shape comes back last, after the args changed under it.
SAME_VOLUME_SHAPES = [(1, 1, 256, 128), (2, 1, 128, 128), (1, 2, 128, 128), (2, 2, 64, 128), (1, 1, 256, 128)]


@pytest.mark.parametrize("op, row_bcast", [(op, False) for op in OPS] + [("where_tts", True), ("lerp", True)])
def test_ternary_cache_hit_same_volume_other_shape(device, isolate_program_cache, op, row_bcast):
    scalar = SCALARS[op][0]
    for seed, shape in enumerate(SAME_VOLUME_SHAPES):
        inputs = _inputs(op, shape, seed, row_bcast=row_bcast)
        tt_inputs = [_to_tt(device, t) for t in inputs]
        with device.cache_entries_counter.measure():
            out = _run(op, tt_inputs, scalar)
        assert tuple(out.shape) == shape
        _check(op, inputs, scalar, out)
    assert device.cache_entries_counter.total == 1


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("sharded", [False, True], ids=["dram", "l1_height_sharded"])
def test_ternary_cache_hit_moved_buffers(device, isolate_program_cache, op, sharded):
    """Equal per-core args at new addresses: a hit that skips the args must still re-bind every tensor, and a
    preallocated output too."""
    # A preallocated sharded output takes its own program for where and addcmul: see the test below.
    preallocate = not sharded or op == "lerp"
    shape = (1, 1, 256, 256)
    memory_config = (
        ttnn.create_sharded_memory_config(shape, core_grid=ttnn.CoreGrid(y=4, x=1), strategy=ttnn.ShardStrategy.HEIGHT)
        if sharded
        else ttnn.DRAM_MEMORY_CONFIG
    )
    scalar = SCALARS[op][0]
    keep_alive = []  # each call's tensors stay allocated, so the next call's land at other addresses
    addresses = []
    for seed in range(4):
        inputs = _inputs(op, shape, seed)
        tt_inputs = [_to_tt(device, t, memory_config) for t in inputs]
        output = (
            _to_tt(device, torch.zeros(shape, dtype=torch.bfloat16), memory_config)
            if preallocate and seed % 2
            else None
        )
        with device.cache_entries_counter.measure():
            out = _run(op, tt_inputs, scalar, output_tensor=output)
        if output is not None:
            assert out.buffer_address() == output.buffer_address()
        keep_alive += [*tt_inputs, out]
        addresses.append(tuple(t.buffer_address() for t in [*tt_inputs, out]))
        _check(op, inputs, scalar, out)
    for slot in zip(*addresses):  # every operand and the output: no address reused across calls
        assert len(set(slot)) == len(slot)
    assert device.cache_entries_counter.total == 1


@pytest.mark.parametrize("op", ["where_tts", "where_tst", "addcmul"])
@pytest.mark.xfail(strict=True, reason="pre-existing: the rebuilt sharded memory config hashes apart from the output's")
def test_ternary_cache_hit_sharded_preallocated_output(device, isolate_program_cache, op):
    """Without an output, where and addcmul rebuild the sharded memory config; with a preallocated output they take
    that output's config, which hashes differently, so the second call builds a second program. lerp passes the
    input's config through and shares one."""
    shape = (1, 1, 256, 256)
    memory_config = ttnn.create_sharded_memory_config(
        shape, core_grid=ttnn.CoreGrid(y=4, x=1), strategy=ttnn.ShardStrategy.HEIGHT
    )
    scalar = SCALARS[op][0]
    inputs = _inputs(op, shape, 0)
    tt_inputs = [_to_tt(device, t, memory_config) for t in inputs]
    for output in [None, _to_tt(device, torch.zeros(shape, dtype=torch.bfloat16), memory_config)]:
        with device.cache_entries_counter.measure():
            out = _run(op, tt_inputs, scalar, output_tensor=output)
        _check(op, inputs, scalar, out)
    assert device.cache_entries_counter.total == 1
