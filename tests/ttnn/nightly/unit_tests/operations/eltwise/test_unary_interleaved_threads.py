# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Unary ops on interleaved TILE tensors. On Quasar the unary factory runs the generic SFPU, identity and hardswish kernels
on 4 reader, 4 compute and 2 writer threads per core, each taking every 4th (writers every 2nd) tile of the core's
range; sharded and ROW_MAJOR programs, hardswish on at most 4 tiles per core, and every other arch, run one thread each.
The ops in THREE_PLAN_OPS run one thread at up to 2 tiles per core and 2 / 2 / 2 threads at up to 4.
A thread that skips, repeats or misplaces a tile fails here; on Quasar it hangs, so run with a timeout.

Run on the Quasar simulator:
    TT_METAL_SIMULATOR=<path>/libttsim.so TT_SIMULATOR_LOCALHOST=1 TT_METAL_SLOW_DISPATCH_MODE=1 \
        TT_METAL_DISABLE_SFPLOADMACRO=1 pytest --timeout 240 \
        tests/ttnn/nightly/unit_tests/operations/eltwise/test_unary_interleaved_threads.py
"""

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc

pytestmark = pytest.mark.use_module_device

POSITIVE = (0.01, 10.0)
SIGNED = (-4.0, 4.0)

Op = ttnn.UnaryOpType


def chain(*ops):
    return lambda t: ttnn.unary_chain(t, [ttnn.UnaryWithParam(op, *map(float, params)) for op, *params in ops])


# name: (ttnn op, torch reference, input range)
OPS = {
    "softplus": (ttnn.softplus, torch.nn.functional.softplus, SIGNED),
    "elu": (ttnn.elu, torch.nn.functional.elu, SIGNED),
    "celu": (
        lambda t: ttnn.celu(t, alpha=0.5),
        lambda x: torch.nn.functional.celu(x, alpha=0.5),
        SIGNED,
    ),
    "log": (ttnn.log, torch.log, POSITIVE),
    "log2": (ttnn.log2, torch.log2, POSITIVE),
    "log10": (ttnn.log10, torch.log10, POSITIVE),
    # Its own compute kernel; one thread at up to 4 tiles per core.
    "hardswish": (ttnn.hardswish, torch.nn.functional.hardswish, SIGNED),
    # Two ops in one SFPU_OP_CHAIN_0.
    "add_mul_chain": (
        chain((Op.ADD_UNARY_SFPU, 1.0), (Op.MUL_UNARY_SFPU, 2.0)),
        lambda x: (x + 1.0) * 2.0,
        SIGNED,
    ),
}

# Ops whose Quasar thread count changes above 2 and above 4 tiles per core.
THREE_PLAN_OPS = {
    "sigmoid": (ttnn.sigmoid, torch.sigmoid, SIGNED),
    "silu": (ttnn.silu, torch.nn.functional.silu, SIGNED),
    "tanh": (ttnn.tanh, torch.tanh, SIGNED),
    "hardsigmoid": (ttnn.hardsigmoid, torch.nn.functional.hardsigmoid, SIGNED),
    "hardtanh": (ttnn.hardtanh, torch.nn.functional.hardtanh, SIGNED),
    "relu6": (ttnn.relu6, torch.nn.functional.relu6, SIGNED),
    "leaky_relu": (
        lambda t: ttnn.leaky_relu(t, negative_slope=0.1),
        lambda x: torch.nn.functional.leaky_relu(x, 0.1),
        SIGNED,
    ),
    "reciprocal": (ttnn.reciprocal, torch.reciprocal, (0.5, 10.0)),
    "sqrt": (ttnn.sqrt, torch.sqrt, POSITIVE),
}

DTYPES = {
    ttnn.bfloat16: (torch.bfloat16, 0.9999, 0.03),
    ttnn.float32: (torch.float32, 0.99999, 1e-4),
}

# "one_tile": one tile on one core, so three readers, three NEOs and a writer get no tile.
# "q4" / "q6": cores * q + cores // 2 tiles, so half the cores get q tiles and half q + 1: per-core counts 4/5 and 6/7
# leave every remainder mod 4. "partial": a 50x70 tensor whose last row and column of tiles are padded.
CASES = ["one_tile", "q4", "q6", "partial"]


def shape_for(device, case):
    if case == "one_tile":
        return (1, 1, 32, 32)
    if case == "partial":
        return (1, 1, 50, 70)
    grid = device.compute_with_storage_grid_size()
    cores, q = grid.x * grid.y, int(case[1:])
    return (1, 1, 32, 32 * (cores * q + cores // 2))


def run(op_name, x, dtype, tensor):
    op, reference, _ = (OPS | THREE_PLAN_OPS)[op_name]
    _, pcc, tol = DTYPES[dtype]
    want = reference(x.float())
    for _ in range(2):  # the second call reuses the cached program
        got = ttnn.to_torch(op(tensor)).float()
        assert_with_pcc(want, got, pcc)
        assert torch.allclose(got, want, rtol=tol, atol=tol), f"max abs err {(got - want).abs().max().item()}"


def int_words(shape):
    torch.manual_seed(0)
    return torch.randint(-1000, 1000, shape, dtype=torch.int32)


def float_words(shape):
    torch.manual_seed(0)
    return (torch.rand(shape) * 8.0 - 4.0).view(torch.int32)


# Programs that must match bit for bit: name: (input dtype, int32 input words, ttnn op, torch reference on those words).
# add_int32 takes the INP_INT32 SFPU variant; bitcast's input ring holds the output format (Float32).
EXACT = {
    "add_int32": (
        ttnn.int32,
        int_words,
        chain((Op.ADD_UNARY_SFPU, 77)),
        lambda x: x + 77,
    ),
    "bitcast_int32_fp32": (
        ttnn.int32,
        float_words,
        lambda t: ttnn.bitcast(t, ttnn.float32),
        lambda x: x,
    ),
}


def random_input(op_name, shape, torch_dtype):
    lo, hi = (OPS | THREE_PLAN_OPS)[op_name][2]
    torch.manual_seed(0)
    return (torch.rand(shape) * (hi - lo) + lo).to(torch_dtype)


# celu runs in bf16 only: on Quasar its fp32 Dest kernel does not compile with alpha as a runtime arg ("too few lregs").
OP_DTYPES = [(op, dtype) for op in OPS for dtype in DTYPES if not (op == "celu" and dtype == ttnn.float32)]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize(
    "op_name, dtype", OP_DTYPES, ids=[f"{op}-{'bf16' if d == ttnn.bfloat16 else 'fp32'}" for op, d in OP_DTYPES]
)
def test_unary_interleaved_threads(device, op_name, dtype, case):
    x = random_input(op_name, shape_for(device, case), DTYPES[dtype][0])
    tensor = ttnn.from_torch(
        x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    run(op_name, x, dtype, tensor)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("name", EXACT)
def test_unary_interleaved_threads_exact(device, name, case):
    dtype, make_input, op, reference = EXACT[name]
    x = make_input(shape_for(device, case))
    tensor = ttnn.from_torch(
        x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    want = reference(x)
    for _ in range(2):  # the second call reuses the cached program
        got = ttnn.to_torch(op(tensor)).view(torch.int32)
        assert torch.equal(got, want), f"{int((got != want).sum())} of {want.numel()} words differ"


# Identity runs its own compute kernel, which also splits the core's tiles by thread id; the copy must be bit exact.
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32], ids=["bf16", "fp32", "int32"])
def test_unary_interleaved_threads_identity(device, dtype, memory_config, case):
    shape = shape_for(device, case)
    x = int_words(shape) if dtype == ttnn.int32 else float_words(shape).view(torch.float32).to(DTYPES[dtype][0])
    tensor = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    for _ in range(2):  # the second call reuses the cached program
        got = ttnn.to_torch(ttnn.identity(tensor))
        assert torch.equal(got, x), f"{int((got != x).sum())} of {x.numel()} values differ"


# Quasar hardswish runs one thread at up to 4 tiles per core, so the two sides of that limit need a program each.
@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
def test_unary_interleaved_threads_hardswish_cache(device, dtype, memory_config):
    grid = device.compute_with_storage_grid_size()
    cores = grid.x * grid.y
    device.clear_program_cache()
    entries = []
    for tiles in (4 * cores, 4 * cores + 1, 4 * cores + cores // 2, 4 * cores):
        x = random_input("hardswish", (1, 1, 32, 32 * tiles), DTYPES[dtype][0])
        tensor = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
        run("hardswish", x, dtype, tensor)
        entries.append(device.num_program_cache_entries())
    if device.arch() == ttnn.device.Arch.QUASAR:
        assert entries == [1, 2, 2, 2]


# Hardswish has no 2 / 2 / 2 plan: 2 and 4 tiles per core share the one-thread program. L1, for the same grid at both.
def test_unary_interleaved_threads_hardswish_one_thread(device):
    grid = device.compute_with_storage_grid_size()
    cores = grid.x * grid.y
    device.clear_program_cache()
    for tiles in (2 * cores, 4 * cores):
        x = random_input("hardswish", (1, 1, 32, 32 * tiles), torch.bfloat16)
        tensor = ttnn.from_torch(
            x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        run("hardswish", x, ttnn.bfloat16, tensor)
    assert device.num_program_cache_entries() == 1


# The largest tile count of each thread plan and the one above it, so each plan needs a program of its own. L1, as small
# DRAM tensors run on fewer cores than the grid.
@pytest.mark.parametrize(
    "op_name, dtype",
    [*((op, ttnn.bfloat16) for op in THREE_PLAN_OPS), ("relu6", ttnn.float32)],
    ids=[*(f"{op}-bf16" for op in THREE_PLAN_OPS), "relu6-fp32"],
)
def test_unary_interleaved_threads_plan_cache(device, op_name, dtype):
    grid = device.compute_with_storage_grid_size()
    cores = grid.x * grid.y
    device.clear_program_cache()
    entries = []
    for tiles in (2 * cores, 2 * cores + 1, 4 * cores, 4 * cores + 1, 2 * cores):
        x = random_input(op_name, (1, 1, 32, 32 * tiles), DTYPES[dtype][0])
        tensor = ttnn.from_torch(
            x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        run(op_name, x, dtype, tensor)
        entries.append(device.num_program_cache_entries())
    if device.arch() == ttnn.device.Arch.QUASAR:
        assert entries == [1, 2, 2, 3, 3]


# Sharded and ROW_MAJOR programs keep one thread: their kernel branches walk every page on each thread.
@pytest.mark.parametrize("layout", ["l1_height_sharded", "row_major_dram"])
def test_unary_single_thread_layouts(device, layout):
    x = random_input("softplus", (1, 1, 128, 64), torch.bfloat16)
    if layout == "row_major_dram":
        tensor = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    else:
        mc = ttnn.create_sharded_memory_config((1, 1, 128, 64), ttnn.CoreGrid(y=1, x=2), ttnn.ShardStrategy.HEIGHT)
        tensor = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    run("softplus", x, ttnn.bfloat16, tensor)
