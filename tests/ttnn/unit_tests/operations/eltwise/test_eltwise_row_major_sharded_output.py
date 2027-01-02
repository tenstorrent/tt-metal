# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole

TML = ttnn.TensorMemoryLayout
LAYOUTS = {"HS": TML.HEIGHT_SHARDED, "WS": TML.WIDTH_SHARDED, "BS": TML.BLOCK_SHARDED}


def sharded_config(layout, h, w):
    if layout == TML.BLOCK_SHARDED:
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
        shard = (h // 2, w // 2)
    else:
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))})
        shard = (h, w // 4) if layout == TML.WIDTH_SHARDED else (h // 4, w)
    return ttnn.MemoryConfig(layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard, ttnn.ShardOrientation.ROW_MAJOR))


def output_config(name, h, w):
    if name == "INT":
        return ttnn.L1_MEMORY_CONFIG
    if name.endswith("-specless"):
        return ttnn.MemoryConfig(LAYOUTS[name.split("-")[0]], ttnn.BufferType.L1)
    return sharded_config(LAYOUTS[name.split("-")[0]], h, w)


def assert_close(expected, actual):
    assert torch.allclose(actual.double(), expected.double(), rtol=0.02, atol=1e-3)


WRONG_VALUE_CASES = [
    (op, src, dst)
    for op, src, dsts in [
        ("relu", "INT", ["WS", "BS", "WS-specless", "WS-prealloc"]),
        ("relu", "HS", ["WS", "BS"]),
        ("relu", "WS", ["INT", "HS", "BS"]),
        ("relu", "BS", ["INT", "HS", "WS"]),
        ("add", "INT", ["WS", "BS", "WS-specless"]),
        ("add_scalar", "INT", ["WS", "BS"]),
    ]
    for dst in dsts
]


@pytest.mark.parametrize("op, src, dst", WRONG_VALUE_CASES, ids=["-".join(c) for c in WRONG_VALUE_CASES])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("h, w", [(64, 128)], ids=["64x128"])
def test_row_major_sharded_output_values(device, op, src, dst, dtype, h, w):
    torch.manual_seed(0)
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    shape = (1, 1, h, w)
    a = (torch.randn(shape) * 2).to(torch_dtype)
    b = (torch.randn(shape) * 2).to(torch_dtype)
    in_config = ttnn.DRAM_MEMORY_CONFIG if src == "INT" else sharded_config(LAYOUTS[src], h, w)
    a_t = ttnn.from_torch(a, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=in_config)
    b_t = ttnn.from_torch(b, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=in_config)
    if op == "relu":
        fn, expected = (lambda **kw: ttnn.relu(a_t, **kw)), torch.relu(a.double())
    elif op == "add":
        fn, expected = (lambda **kw: ttnn.add(a_t, b_t, **kw)), a.double() + b.double()
    else:
        fn, expected = (lambda **kw: ttnn.add(a_t, 1.5, **kw)), a.double() + 1.5
    if dst.endswith("-prealloc"):
        out = ttnn.from_torch(
            torch.zeros(shape, dtype=torch_dtype),
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=output_config(dst, h, w),
        )
        fn(output_tensor=out)
    else:
        out = fn(memory_config=output_config(dst, h, w))
    assert_close(expected, ttnn.to_torch(out))


INTERLEAVED_OPERAND_CASES = [
    (buffers, dst, op)
    for buffers, dsts in [
        ("L1+L1", ["HS", "WS", "BS", "WS-specless"]),
        ("L1+DRAM", ["WS", "BS", "WS-specless"]),
    ]
    for dst in dsts
    for op in (["add"] + (["relu"] if not dst.endswith("-specless") and dst != "HS" else []))
]


@pytest.mark.parametrize(
    "buffers, dst, op", INTERLEAVED_OPERAND_CASES, ids=["-".join(c) for c in INTERLEAVED_OPERAND_CASES]
)
def test_row_major_interleaved_operands_sharded_output(device, buffers, dst, op):
    torch.manual_seed(0)
    h, w = 64, 128
    shape = (1, 1, h, w)
    a = torch.randn(shape, dtype=torch.bfloat16)
    b = torch.randn(shape, dtype=torch.bfloat16)
    configs = {"L1": ttnn.L1_MEMORY_CONFIG, "DRAM": ttnn.DRAM_MEMORY_CONFIG}
    a_buf, b_buf = buffers.split("+")
    a_t = ttnn.from_torch(
        a, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=configs[a_buf]
    )
    b_t = ttnn.from_torch(
        b, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=configs[b_buf]
    )
    out_config = output_config(dst, h, w)
    if op == "relu":
        out, expected = ttnn.relu(a_t, memory_config=out_config), torch.relu(a.double())
    else:
        out, expected = ttnn.add(a_t, b_t, memory_config=out_config), a.double() + b.double()
    assert_close(expected, ttnn.to_torch(out))


def nd_dram_config(shard):
    banks = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))})
    return ttnn.MemoryConfig(
        ttnn.BufferType.DRAM,
        ttnn.NdShardSpec(
            ttnn.Shape(shard), banks, ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D
        ),
    )


@pytest.mark.parametrize("op", ["add", "relu"])
def test_row_major_nd_sharded_output(device, op):
    torch.manual_seed(0)
    shape = (1, 1, 128, 64)
    a = torch.randn(shape, dtype=torch.bfloat16)
    b = torch.randn(shape, dtype=torch.bfloat16)
    a_t = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    b_t = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out_config = nd_dram_config([1, 1, 32, 32])
    if op == "add":
        out, expected = ttnn.add(a_t, b_t, memory_config=out_config), a.double() + b.double()
    else:
        out, expected = ttnn.relu(a_t, memory_config=out_config), torch.relu(a.double())
    assert_close(expected, ttnn.to_torch(out))


@pytest.mark.parametrize("dst", ["height_wider", "dram"])
def test_row_major_height_shards_wider_than_row(device, dst):
    # TODO(#69720): a shard wider than the row needs a separate NoC row-alignment fix; on
    # Blackhole the unaligned read is fatal, so only the WH recursion guard and DRAM control run.
    if dst == "height_wider" and is_blackhole():
        pytest.skip("height shard wider than row needs the NoC row-alignment fix (#69720)")
    torch.manual_seed(0)
    shape = (1, 1, 33, 65)
    a = torch.randn(shape, dtype=torch.bfloat16)
    b = torch.randn(shape, dtype=torch.bfloat16)
    a_t = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    b_t = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    if dst == "dram":
        out_config = ttnn.DRAM_MEMORY_CONFIG
    else:
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 0))})
        out_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, (11, 80), ttnn.ShardOrientation.ROW_MAJOR),
        )
    out = ttnn.add(a_t, b_t, memory_config=out_config)
    assert_close(ttnn.to_torch(a_t).double() + ttnn.to_torch(b_t).double(), ttnn.to_torch(out))


def uneven_width_config(h, shard_w, cores):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cores - 1, 0))})
    return ttnn.MemoryConfig(
        TML.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(grid, (h, shard_w), ttnn.ShardOrientation.ROW_MAJOR)
    )


UNEVEN_WIDTH_CASES = [
    # h, w, shard width, cores: the last shard holds fewer columns than its page.
    (8, 96, 64, 2),
    (8, 100, 32, 4),
    (16, 80, 32, 3),
]


# Binary ops tilize a sharded row-major input, which needs tile-sized shards, so only the unary op reads from one.
UNEVEN_WIDTH_OPS = [("neg", "to_sharded"), ("neg", "from_sharded"), ("add", "to_sharded"), ("add_scalar", "to_sharded")]


@pytest.mark.parametrize("h, w, shard_w, cores", UNEVEN_WIDTH_CASES, ids=["96by64", "100by32", "80by32"])
@pytest.mark.parametrize("op, direction", UNEVEN_WIDTH_OPS, ids=["-".join(c) for c in UNEVEN_WIDTH_OPS])
def test_row_major_uneven_width_shards(device, h, w, shard_w, cores, op, direction):
    torch.manual_seed(0)
    shape = (1, 1, h, w)
    a = torch.randn(shape, dtype=torch.bfloat16)
    b = torch.randn(shape, dtype=torch.bfloat16)
    sharded = uneven_width_config(h, shard_w, cores)
    dram = ttnn.DRAM_MEMORY_CONFIG
    out_config = sharded if direction == "to_sharded" else dram
    rm = dict(dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram)
    a_t = ttnn.from_torch(a, **rm)
    b_t = ttnn.from_torch(b, **rm)
    if direction == "from_sharded":
        # Reshard on device: this test is about the eltwise op, not the host write into a partial shard.
        a_t = ttnn.to_memory_config(a_t, sharded)
        b_t = ttnn.to_memory_config(b_t, sharded)
    if op == "neg":
        out, expected = ttnn.neg(a_t, memory_config=out_config), -a.double()
    elif op == "add":
        out, expected = ttnn.add(a_t, b_t, memory_config=out_config), a.double() + b.double()
    else:
        out, expected = ttnn.add(a_t, 1.5, memory_config=out_config), a.double() + 1.5
    assert_close(expected, ttnn.to_torch(out))
