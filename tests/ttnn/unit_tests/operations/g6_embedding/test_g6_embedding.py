# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for g6_embedding (immutable spec for the implementer).

out[i, :] = W[idx[i], :]; result TILE, DRAM interleaved, shape idx.shape + [D].
Graded by bit equality (helpers.TOLERANCES = ("exact", None)): the op copies
values and computes none. Only production cases of the spec are used (BB-22).
"""

import pytest
import torch
import torch.nn.functional as F

import ttnn
from ttnn.operations.g6_embedding import g6_embedding
from ttnn.operations._op_contract import SupportRefusal

QWEN_SMALL = (262144, 64)
QWEN_LARGE = (248320, 1280)
FLUX_LARGE = (131072, 2560)
FLUX_TINY = (32, 5120)
FLUX_RANK3 = (1, 256, 128)

POISON_INDEX = 0x7FFFFF80
SPECIAL_BITS = (0x8000, 0x0001, 0x8008, 0x7F80, 0xFF80, 0x7FC0, 0xFFFF, 0x7F81)


# --- reference + inputs ---------------------------------------------------------


def table_of(weight):
    return weight[0] if weight.dim() == 3 else weight


def reference(torch_index, torch_weight):
    """torch.nn.functional.embedding in the table's own dtype (no float detour)."""
    return F.embedding(torch_index.to(torch.int64), table_of(torch_weight))


_TABLES = {}


def torch_table(weight_shape):
    """One cached random table at a time (production tables are up to 671 MB)."""
    if weight_shape not in _TABLES:
        _TABLES.clear()
        generator = torch.Generator().manual_seed(42)
        _TABLES[weight_shape] = torch.randn(weight_shape, generator=generator, dtype=torch.bfloat16)
    return _TABLES[weight_shape]


_DEVICE_TABLES = {}


def device_table(weight_shape, device):
    if weight_shape not in _DEVICE_TABLES:
        for old in _DEVICE_TABLES.values():
            ttnn.deallocate(old)
        _DEVICE_TABLES.clear()
        _DEVICE_TABLES[weight_shape] = ttnn.from_torch(
            torch_table(weight_shape),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    return _DEVICE_TABLES[weight_shape]


def make_index(index_shape, vocab):
    return torch.randint(0, vocab, index_shape, dtype=torch.int32)


def device_index(torch_index, device, layout=ttnn.ROW_MAJOR_LAYOUT, poison=None):
    if poison is None:
        return ttnn.from_torch(
            torch_index, dtype=ttnn.uint32, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
    host = ttnn.from_torch(torch_index, dtype=ttnn.uint32, layout=layout, pad_value=float(poison))
    return ttnn.to_device(host, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def assert_exact(result, expected):
    assert result.layout == ttnn.TILE_LAYOUT
    assert result.dtype == ttnn.bfloat16
    placement = result.memory_config()
    assert placement.buffer_type == ttnn.BufferType.DRAM
    assert placement.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    actual = ttnn.to_torch(result)
    assert tuple(actual.shape) == tuple(expected.shape)
    got = actual.contiguous().view(torch.int16)
    want = expected.contiguous().view(torch.int16)
    differs = got != want
    assert not bool(differs.any()), f"{int(differs.sum())} of {differs.numel()} values differ bitwise"
    return actual


def call_kwargs(memory_config):
    kwargs = {"layout": ttnn.TILE_LAYOUT}
    if memory_config == "dram":
        kwargs["memory_config"] = ttnn.DRAM_MEMORY_CONFIG
    return kwargs


# --- production cases (row-major index) -------------------------------------------
# Grouped by table so each table is built and uploaded once.
# (index_shape, weight_shape, memory_config): single tile, partial tile rows (h_non_aligned),
# multi-tile, multi-batch, the four perf cases (p1..p4), rank-3 weight.

CASES = [
    ((1, 1), FLUX_TINY, None),  # single token, D = 5120 (width split)
    ((1, 1), FLUX_RANK3, None),  # [1, V, D] weight read as weight[0]
    ((1, 1), QWEN_SMALL, "dram"),
    ((1, 31), QWEN_SMALL, "dram"),  # h_non_aligned
    ((1, 33), QWEN_SMALL, "dram"),  # h_non_aligned, two tile rows
    ((2, 128), QWEN_SMALL, "dram"),  # multi-batch
    ((16, 128), QWEN_SMALL, "dram"),
    ((1, 1), QWEN_LARGE, "dram"),
    ((1, 8), QWEN_LARGE, "dram"),
    ((1, 77), QWEN_LARGE, "dram"),  # h_non_aligned, multi-tile
    ((1, 4096), QWEN_LARGE, "dram"),
    ((1, 3844), QWEN_LARGE, "dram"),  # p4, h_non_aligned
    ((16, 1024), QWEN_LARGE, "dram"),  # p3
    ((8, 4096), QWEN_LARGE, "dram"),  # p2
    ((16, 4096), QWEN_LARGE, "dram"),  # p1, largest call
    ((1, 512), FLUX_LARGE, None),
]


@pytest.mark.parametrize("index_shape, weight_shape, memory_config", CASES, ids=lambda v: str(v))
def test_g6_embedding_exact(device, index_shape, weight_shape, memory_config):
    torch.manual_seed(42)
    vocab = weight_shape[-2]
    torch_index = make_index(index_shape, vocab)
    tt_weight = device_table(weight_shape, device)
    tt_index = device_index(torch_index, device)

    result = g6_embedding(tt_index, tt_weight, **call_kwargs(memory_config))

    assert_exact(result, reference(torch_index, torch_table(weight_shape)))


def test_g6_embedding_runtime_rows_false(device):
    torch.manual_seed(42)
    weight_shape = QWEN_SMALL
    torch_index = make_index((1, 16), weight_shape[0])
    result = g6_embedding(
        device_index(torch_index, device),
        device_table(weight_shape, device),
        layout=ttnn.TILE_LAYOUT,
        runtime_rows=False,
    )
    assert_exact(result, reference(torch_index, torch_table(weight_shape)))


# --- regime pinning (op_design.md: regime-selection function) -----------------------


@pytest.mark.parametrize(
    "index_shape, expect_width_split",
    # Perf 1 chunk rule: [1, 3844] now reads whole rows (R1a); [1, 1000] keeps a width split (w 20).
    [((16, 1024), False), ((1, 1), True), ((1, 3844), False), ((1, 1000), True)],
    ids=["R1a_16x1024", "R1b_1x1", "R1a_1x3844", "R1b_1x1000"],
)
def test_g6_embedding_regime_pinned(device, index_shape, expect_width_split):
    from ttnn.operations.g6_embedding.g6_embedding import plan_for

    torch.manual_seed(42)
    weight_shape = QWEN_LARGE
    torch_index = make_index(index_shape, weight_shape[0])
    tt_index = device_index(torch_index, device)
    tt_weight = device_table(weight_shape, device)

    plan = plan_for(tt_index, tt_weight, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if expect_width_split:
        assert plan["regime"] == "R1b_tile_row_x_width_split"
        assert plan["width_chunks"] > 1
    else:
        assert plan["regime"] == "R1a_tile_row_split"
        assert plan["width_chunks"] == 1
    assert plan["num_cores"] > 1

    result = g6_embedding(tt_index, tt_weight, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert_exact(result, reference(torch_index, torch_table(weight_shape)))


# --- spec rule 2: special bit patterns survive bit for bit -------------------------


@pytest.mark.parametrize("weight_shape", [QWEN_SMALL, QWEN_LARGE], ids=["qwen_small", "qwen_large"])
def test_g6_embedding_special_bits(device, weight_shape):
    torch.manual_seed(42)
    torch_index = make_index((1, 128), weight_shape[0])
    special = torch_table(weight_shape).clone()
    rows = torch.unique(torch_index.to(torch.int64).reshape(-1))
    bits = torch.tensor([b - 0x10000 if b >= 0x8000 else b for b in SPECIAL_BITS], dtype=torch.int16)
    width = special.shape[-1]
    pattern = bits[(torch.arange(width).unsqueeze(0) + rows.unsqueeze(1)) % len(bits)]
    special.view(torch.int16)[rows] = pattern

    tt_weight = ttnn.from_torch(
        special, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    try:
        result = g6_embedding(
            device_index(torch_index, device), tt_weight, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        assert_exact(result, reference(torch_index, special))
    finally:
        ttnn.deallocate(tt_weight)


# --- spec rule 1 / BB-06 / BB-07: indices chosen on device, repeat calls identical ----


def test_g6_embedding_new_indices_and_repeat(device):
    torch.manual_seed(42)
    weight_shape = QWEN_SMALL
    table = torch_table(weight_shape)
    tt_weight = device_table(weight_shape, device)

    first = make_index((1, 4096), weight_shape[0])
    second = make_index((1, 4096), weight_shape[0])
    tt_first = device_index(first, device)

    out_a = assert_exact(g6_embedding(tt_first, tt_weight, layout=ttnn.TILE_LAYOUT), reference(first, table))
    assert_exact(
        g6_embedding(device_index(second, device), tt_weight, layout=ttnn.TILE_LAYOUT), reference(second, table)
    )
    out_c = assert_exact(g6_embedding(tt_first, tt_weight, layout=ttnn.TILE_LAYOUT), reference(first, table))
    assert torch.equal(out_a.view(torch.int16), out_c.view(torch.int16))


# --- spec rule 3: TILE index (refinement); padding positions never address the table ---


@pytest.mark.parametrize("index_shape", [(1, 256), (1,)], ids=["flux42_1x256", "flux45_1"])
def test_g6_embedding_tile_index_poisoned(device, index_shape):
    torch.manual_seed(42)
    weight_shape = FLUX_LARGE
    torch_index = make_index(index_shape, weight_shape[0])
    tt_index = device_index(torch_index, device, layout=ttnn.TILE_LAYOUT, poison=POISON_INDEX)
    tt_weight = device_table(weight_shape, device)
    try:
        result = g6_embedding(tt_index, tt_weight, layout=ttnn.TILE_LAYOUT)
    except SupportRefusal:
        pytest.xfail("TILE index is a refinement (not in Phase 0 SUPPORTED)")
    assert_exact(result, reference(torch_index, torch_table(weight_shape)))


@pytest.mark.parametrize("index_shape", [(40, 77), (17, 64)], ids=["b40_s77", "b17_s64"])
def test_g6_embedding_tile_index_multi_batch(device, index_shape):
    """TILE index with B > 16 / B > 32: rows in the lower faces and a second index tile-row."""
    torch.manual_seed(42)
    weight_shape = QWEN_SMALL
    torch_index = make_index(index_shape, weight_shape[0])
    tt_index = device_index(torch_index, device, layout=ttnn.TILE_LAYOUT, poison=POISON_INDEX)
    tt_weight = device_table(weight_shape, device)
    result = g6_embedding(tt_index, tt_weight, layout=ttnn.TILE_LAYOUT)
    assert_exact(result, reference(torch_index, torch_table(weight_shape)))


# --- support refusals and validation --------------------------------------------------


def _small_weight(device, shape=(32, 64), layout=ttnn.ROW_MAJOR_LAYOUT):
    return ttnn.from_torch(
        torch.randn(shape, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _small_index(device, shape=(1, 8), dtype=ttnn.uint32, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(
        torch.randint(0, 32, shape, dtype=torch.int32),
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=memory_config,
    )


def test_g6_embedding_refuses_unsupported_axis_values(device, expect_error):
    torch.manual_seed(42)
    idx, w = _small_index(device), _small_weight(device)
    with expect_error(SupportRefusal, "."):
        g6_embedding(idx, w, layout=ttnn.TILE_LAYOUT, runtime_rows=True)
    with expect_error(SupportRefusal, "."):
        g6_embedding(idx, w, layout=ttnn.ROW_MAJOR_LAYOUT)


def test_g6_embedding_validation_errors(device, expect_error):
    torch.manual_seed(42)
    w = _small_weight(device)
    idx = _small_index(device)
    with expect_error((ValueError, RuntimeError), "."):  # index rank 3
        g6_embedding(_small_index(device, shape=(1, 1, 8)), w)
    with expect_error((ValueError, RuntimeError), "."):  # index dtype not uint32
        g6_embedding(_small_index(device, dtype=ttnn.int32), w)
    with expect_error((ValueError, RuntimeError), "."):  # rank-3 weight with leading extent != 1
        g6_embedding(idx, _small_weight(device, shape=(2, 32, 64)))
    with expect_error((ValueError, RuntimeError), "."):  # weight not ROW_MAJOR
        g6_embedding(idx, _small_weight(device, layout=ttnn.TILE_LAYOUT))
    with expect_error((ValueError, RuntimeError), "."):  # D not a multiple of 32
        g6_embedding(idx, _small_weight(device, shape=(32, 48)))
    with expect_error((ValueError, RuntimeError), "."):  # result placement not DRAM interleaved
        g6_embedding(idx, w, memory_config=ttnn.L1_MEMORY_CONFIG)
    with expect_error((ValueError, RuntimeError), "."):  # index not DRAM interleaved
        g6_embedding(_small_index(device, memory_config=ttnn.L1_MEMORY_CONFIG), w)
