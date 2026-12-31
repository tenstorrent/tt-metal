# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn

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


@pytest.mark.parametrize("op", ["add", "relu"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("dst", ["height_wider", "dram"])
def test_row_major_height_shards_wider_than_row(device, dst, dtype, op):
    torch.manual_seed(0)
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    shape = (1, 1, 33, 65)
    a = torch.randn(shape).to(torch_dtype)
    b = torch.randn(shape).to(torch_dtype)
    a_t = ttnn.from_torch(a, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    b_t = ttnn.from_torch(b, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    if dst == "dram":
        out_config = ttnn.DRAM_MEMORY_CONFIG
    else:
        out_config = _hs_wider_config()
    if op == "add":
        out, expected = ttnn.add(a_t, b_t, memory_config=out_config), a.double() + b.double()
    else:
        out, expected = ttnn.relu(a_t, memory_config=out_config), torch.relu(a.double())
    assert_close(expected, ttnn.to_torch(out))


def _hs_wider_config(h=11, w=80):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 0))})
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (h, w), ttnn.ShardOrientation.ROW_MAJOR),
    )


def test_row_major_height_wider_scalar(device):
    torch.manual_seed(0)
    a = torch.randn((1, 1, 33, 65), dtype=torch.bfloat16)
    a_t = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out = ttnn.add(a_t, 1.5, memory_config=_hs_wider_config())
    assert_close(a.double() + 1.5, ttnn.to_torch(out))


def test_row_major_height_wider_relu_preallocated(device):
    torch.manual_seed(0)
    shape = (1, 1, 33, 65)
    a = torch.randn(shape, dtype=torch.bfloat16)
    a_t = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_hs_wider_config(),
    )
    ttnn.relu(a_t, output_tensor=out)
    assert_close(torch.relu(a.double()), ttnn.to_torch(out))


def test_row_major_height_shard_equals_row_stays_direct(device):
    # shard width == row width (both 64, 64 B-aligned on BH): the > boundary keeps the direct path.
    torch.manual_seed(0)
    shape = (1, 1, 33, 64)
    a = torch.randn(shape, dtype=torch.bfloat16)
    b = torch.randn(shape, dtype=torch.bfloat16)
    a_t = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    b_t = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out = ttnn.add(a_t, b_t, memory_config=_hs_wider_config(h=11, w=64))
    assert_close(a.double() + b.double(), ttnn.to_torch(out))


def test_row_major_height_wider_width_broadcast(device):
    # Output width (65) differs from a's width (1): exercises compute_broadcasted_output(...)[-1].
    torch.manual_seed(0)
    a = torch.randn((1, 1, 33, 1), dtype=torch.bfloat16)
    b = torch.randn((1, 1, 33, 65), dtype=torch.bfloat16)
    a_t = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    b_t = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out = ttnn.add(a_t, b_t, memory_config=_hs_wider_config())
    assert_close(a.double() + b.double(), ttnn.to_torch(out))


@pytest.mark.parametrize("op", ["add", "relu", "add_scalar"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
def test_row_major_height_wider_aligned_pitch(device, op, dtype):
    # shard width 128 is a clean multiple of row 64, so page units look aligned and the
    # detour used to be skipped (#69720 Copilot review); still a wider-than-row write.
    torch.manual_seed(0)
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    shape = (1, 1, 33, 64)
    a = torch.randn(shape).to(torch_dtype)
    b = torch.randn(shape).to(torch_dtype)
    a_t = ttnn.from_torch(a, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    b_t = ttnn.from_torch(b, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out_config = _hs_wider_config(h=11, w=128)
    if op == "add":
        out, expected = ttnn.add(a_t, b_t, memory_config=out_config), a.double() + b.double()
    elif op == "relu":
        out, expected = ttnn.relu(a_t, memory_config=out_config), torch.relu(a.double())
    else:
        out, expected = ttnn.add(a_t, 1.5, memory_config=out_config), a.double() + 1.5
    assert_close(expected, ttnn.to_torch(out))


def _run_prealloc_relu_wider(device, out_mem_config, out_dtype):
    # Only unary supports a preallocated RM output; ttnn.add rejects it (binary.cpp:930).
    torch.manual_seed(0)
    shape = (1, 1, 33, 65)
    a = torch.randn(shape, dtype=torch.bfloat16)
    a_t = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out = ttnn.from_torch(
        torch.zeros(shape), dtype=out_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=out_mem_config
    )
    ttnn.relu(a_t, output_tensor=out)
    assert_close(torch.relu(a.double()), ttnn.to_torch(out))


def test_row_major_height_wider_prealloc_dtype_mismatch(device):
    # bf16 input, fp32 preallocated wider-HS output, no output_dtype: the detour must carry
    # the output dtype into the interleaved intermediate (#69720 Copilot review).
    _run_prealloc_relu_wider(device, _hs_wider_config(), ttnn.float32)


def test_row_major_height_wider_prealloc_unaligned_shard(device):
    # shard width 81 -> 162 B rows are not L1-aligned; the detour must use the general copy
    # fallback that accepts them instead of interleaved_to_sharded (#69720 Copilot review).
    _run_prealloc_relu_wider(device, _hs_wider_config(w=81), ttnn.bfloat16)


@pytest.mark.parametrize("op", ["add", "relu"])
def test_row_major_nd_shard_normalized_to_hs_wider(device, op):
    # ND shard (11,128) on row 64 normalizes to a wider-than-row HEIGHT_SHARDED output_spec; the
    # detour predicate must read the normalized config, not the ND_SHARDED request (#69720 Copilot).
    torch.manual_seed(0)
    shape = (1, 1, 33, 64)
    a = torch.randn(shape, dtype=torch.bfloat16)
    b = torch.randn(shape, dtype=torch.bfloat16)
    a_t = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    b_t = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    banks = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 0))})
    out_config = ttnn.MemoryConfig(
        ttnn.BufferType.L1,
        ttnn.NdShardSpec(
            ttnn.Shape([1, 1, 11, 128]),
            banks,
            ttnn.ShardOrientation.ROW_MAJOR,
            ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
        ),
    )
    if op == "add":
        out, expected = ttnn.add(a_t, b_t, memory_config=out_config), a.double() + b.double()
    else:
        out, expected = ttnn.relu(a_t, memory_config=out_config), torch.relu(a.double())
    assert_close(expected, ttnn.to_torch(out))
