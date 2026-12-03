# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4: g6_embedding answers every call form of ttnn's own unit tests of ttnn.embedding.

Each case replays one call form of ttnn_unit_test_refusals.md (tests/ttnn/unit_tests/operations/data_movement/
test_embedding.py, test_zero_shard_shape.py, test_comparison_mode_context.py, docs_examples) and compares
g6_embedding with ttnn.embedding run on the same input: values bit for bit, shape, padded shape, dtype,
layout and memory config. Refusals ttnn makes (zero shard, DRAM-sharded ROW_MAJOR result, a one-row BINARY
table) are refused with ttnn's message. Program-cache behaviour of runtime_rows is pinned at the end.
"""

import pytest
import torch

import ttnn
from ttnn.operations.g6_embedding import g6_embedding

GENERIC, PADDED, BINARY = ttnn.EmbeddingsType.GENERIC, ttnn.EmbeddingsType.PADDED, ttnn.EmbeddingsType.BINARY
RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
WS, HS, BS = (
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)


def _shard(memory_layout, nx, ny, shape, buffer_type=ttnn.BufferType.L1):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))])
    return ttnn.MemoryConfig(memory_layout, buffer_type, ttnn.ShardSpec(grid, shape, ttnn.ShardOrientation.ROW_MAJOR))


def _inputs(device, index_shape, V, D, *, index_layout=RM, index_dtype=ttnn.uint32, weight_layout=RM, pad_every=None):
    torch.manual_seed(1234)
    torch_index = torch.randint(0, V, index_shape)
    if pad_every:
        torch_index[..., ::pad_every] = V - 1
    torch_weight = (torch.rand((V, D)) * 0.2 - 0.1).to(torch.bfloat16)
    if index_dtype == ttnn.bfloat16:  # an index bfloat16 rounds up to V is out of the table: draw again from 0
        torch_index = torch_index.to(torch.bfloat16).to(torch.int64)
        torch_index[torch_index >= V] = 0
    host_index = torch_index.to(torch.bfloat16) if index_dtype == ttnn.bfloat16 else torch_index
    index = ttnn.from_torch(host_index, dtype=index_dtype, layout=index_layout, device=device)
    weight = ttnn.from_torch(torch_weight, dtype=ttnn.bfloat16, layout=weight_layout, device=device)
    return index, weight


def _record(run):
    """Run one call, read its result back and free it (a wide L1 result must not stay next to the other)."""
    out = run()
    spec = (tuple(out.shape), tuple(out.padded_shape), out.dtype, out.layout, str(out.memory_config()))
    values = ttnn.to_torch(out)
    ttnn.deallocate(out)
    if values.dtype == torch.bfloat16:
        values = values.contiguous().view(torch.int16)
    return spec, values


def _same(run_ours, run_theirs):
    ours, theirs = _record(run_ours), _record(run_theirs)
    assert ours[0] == theirs[0]
    assert torch.equal(ours[1], theirs[1])


# (id, index_shape, V, D, input kwargs, call kwargs) -- one entry per call form of ttnn's tests.
CASES = [
    ("base_default_layout", (2, 4), 10, 2, {}, {}),
    ("docs_tile_table_default_layout", (2, 4), 10, 4, {"weight_layout": TILE}, {}),
    ("dram_tile", (8, 256), 30522, 768, {}, {"memory_config": ttnn.DRAM_MEMORY_CONFIG, "layout": TILE}),
    ("dram_rm", (9, 512), 2048, 4096, {}, {"memory_config": ttnn.DRAM_MEMORY_CONFIG, "layout": RM}),
    ("unaligned_d1_tile", (55, 10), 768, 1, {}, {"memory_config": ttnn.DRAM_MEMORY_CONFIG, "layout": TILE}),
    ("unaligned_d1_rm", (200, 100), 768, 1, {}, {"memory_config": ttnn.DRAM_MEMORY_CONFIG, "layout": RM}),
    ("unaligned_s1_tile", (100, 1), 768, 128, {}, {"layout": TILE}),
    ("moe_bf16_index_rm", (32, 32), 32000, 4096, {"index_dtype": ttnn.bfloat16}, {"layout": RM}),
    (
        "tiled_index_rm_all_kwargs",
        (9, 512),
        512,
        768,
        {"index_layout": TILE},
        {"embeddings_type": GENERIC, "dtype": ttnn.bfloat16, "queue_id": 0, "layout": RM},
    ),
    ("tiled_index_qwen_tile", (2, 640), 512, 1792, {"index_layout": TILE}, {"dtype": ttnn.bfloat16, "layout": TILE}),
    ("oom_bf16_index_tile", (1, 2048), 32768, 16384, {"index_dtype": ttnn.bfloat16}, {"layout": TILE}),
    ("d8224_two_blocks", (1, 4096), 4, 8224, {}, {"layout": TILE}),
    ("d15488_partial_chunk", (1, 64), 256, 15488, {}, {"layout": TILE}),
    ("oversized_row_rm", (1, 256), 4, 1024 * 1024 // 2 + 64, {}, {"layout": RM}),
    (
        "bf16_index_pad_token",
        (1, 32),
        32,
        64,
        {"index_dtype": ttnn.bfloat16, "pad_every": 4},
        {"padding_idx": 31, "layout": TILE},
    ),
    ("rm_padded_u32", (3, 257), 250, 128, {"pad_every": 5}, {"padding_idx": 249, "embeddings_type": PADDED}),
    ("rm_binary_bf16", (9, 512), 2, 768, {"index_dtype": ttnn.bfloat16}, {"embeddings_type": BINARY, "layout": RM}),
    (
        "rm_height_sharded",
        (2, 128),
        200,
        64,
        {"index_dtype": ttnn.bfloat16},
        {"layout": RM, "memory_config": _shard(HS, 4, 1, (64, 64))},
    ),
    ("tiled_index_bf16_rm", (2, 3520), 250, 128, {"index_layout": TILE, "index_dtype": ttnn.bfloat16}, {"layout": RM}),
    ("tiled_index_binary", (1, 32), 2, 64, {"index_layout": TILE}, {"embeddings_type": BINARY, "layout": RM}),
    ("ws_8x4", (10, 96), 128256, 2048, {}, {"layout": TILE, "memory_config": _shard(WS, 8, 4, (960, 64))}),
    ("hs_6x1", (10, 96), 128256, 2048, {}, {"layout": TILE, "memory_config": _shard(HS, 6, 1, (160, 2048))}),
    ("bs_4x6", (10, 96), 128256, 2048, {}, {"layout": TILE, "memory_config": _shard(BS, 4, 6, (160, 512))}),
    ("hs_wide_shard", (1, 256), 1024, 17408, {}, {"layout": TILE, "memory_config": _shard(HS, 8, 1, (32, 17408))}),
    (
        "ws_column_offset_padded",
        (2, 256),
        4096,
        1024,
        {"pad_every": 5},
        {"padding_idx": 4095, "embeddings_type": PADDED, "layout": TILE, "memory_config": _shard(WS, 8, 4, (512, 32))},
    ),
    (
        "bs_column_offset_binary",
        (2, 256),
        2,
        2048,
        {},
        {"embeddings_type": BINARY, "layout": TILE, "memory_config": _shard(BS, 4, 4, (128, 512))},
    ),
    ("runtime_rows_tile", (2, 4736), 4096, 1344, {}, {"layout": TILE, "runtime_rows": True}),
    ("runtime_rows_tile_table", (1, 4096), 1184, 96, {"weight_layout": TILE}, {"layout": TILE, "runtime_rows": True}),
    (
        "runtime_rows_bf16_index",
        (1, 256),
        512,
        128,
        {"index_dtype": ttnn.bfloat16},
        {"layout": TILE, "runtime_rows": True},
    ),
    ("bfloat8_b_result", (1, 32), 64, 32, {}, {"layout": TILE, "dtype": ttnn.bfloat8_b}),
    ("rank1_index", (256,), 512, 128, {}, {"layout": TILE}),
    ("l1_result", (2, 128), 200, 64, {}, {"layout": TILE, "memory_config": ttnn.L1_MEMORY_CONFIG}),
]


@pytest.mark.parametrize(
    "index_shape, V, D, input_kwargs, call_kwargs", [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_call_form_matches_ttnn(device, index_shape, V, D, input_kwargs, call_kwargs):
    index, weight = _inputs(device, index_shape, V, D, **input_kwargs)
    _same(lambda: g6_embedding(index, weight, **call_kwargs), lambda: ttnn.embedding(index, weight, **call_kwargs))


@pytest.mark.parametrize(
    "index_shape, out_shape, memory_config, runtime_rows",
    [
        ((2, 256), (2, 1, 256, 1024), _shard(WS, 8, 1, (512, 128)), True),
        ((2, 256), (2, 1, 256, 1024), _shard(WS, 8, 1, (512, 128)), False),
        ((256,), (256, 1024), ttnn.DRAM_MEMORY_CONFIG, True),
    ],
    ids=["ws_runtime_rows", "ws", "rank2_dram_runtime_rows"],
)
def test_preallocated_output_matches_ttnn(device, index_shape, out_shape, memory_config, runtime_rows):
    index, weight = _inputs(device, index_shape, 4096, out_shape[-1])

    def prealloc():
        return ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), ttnn.bfloat16, TILE, device, memory_config)

    kwargs = {"layout": TILE, "runtime_rows": runtime_rows}
    _same(
        lambda: g6_embedding(index, weight, output_tensor=prealloc(), **kwargs),
        lambda: ttnn.embedding(index, weight, output_tensor=prealloc(), **kwargs),
    )


def test_refusals_match_ttnn(device, expect_error):
    index, weight = _inputs(device, (1, 32), 64, 64)
    with expect_error(RuntimeError, "Shard shape must be greater than 0 in each sharded dim"):
        g6_embedding(index, weight, layout=TILE, memory_config=_shard(HS, 1, 1, (0, 64)))
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, 64]), ttnn.bfloat16, TILE, device, ttnn.DRAM_MEMORY_CONFIG
    )
    with expect_error(RuntimeError, "Shard shape must be non-zero"):
        g6_embedding(index, weight, layout=TILE, memory_config=_shard(HS, 1, 1, (0, 32)), output_tensor=out)
    with expect_error(RuntimeError, "Embedding sharded Row Major output must be in L1"):
        g6_embedding(index, weight, layout=RM, memory_config=_shard(HS, 1, 1, (32, 64), ttnn.BufferType.DRAM))
    one_row = ttnn.from_torch(torch.zeros(1, 128, dtype=torch.bfloat16), layout=RM, device=device)
    with expect_error(RuntimeError, "must have 2 embeddings for BINARY"):
        g6_embedding(index, one_row, embeddings_type=BINARY, layout=TILE, runtime_rows=True)


def test_runtime_rows_one_program_for_every_length(device):
    """runtime_rows=True: every index length and table row count hits one program; batch, width and index
    dtype miss (ttnn's flat-cache contract). Without the flag, a new length or table misses."""
    D = 1344

    def call(B, S, V=4096, width=D, index_dtype=ttnn.uint32, runtime_rows=True):
        index, weight = _inputs(device, (B, S), V, width, index_dtype=index_dtype)
        _same(
            lambda: g6_embedding(index, weight, layout=TILE, runtime_rows=runtime_rows),
            lambda: ttnn.embedding(index, weight, layout=TILE, runtime_rows=runtime_rows),
        )

    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    call(1, 148 * 32)
    entries = device.num_program_cache_entries()  # ours + ttnn's
    for S in (74 * 32, 287 * 32, 13 * 32):
        call(1, S)
    call(1, 470 * 32, V=512)
    assert device.num_program_cache_entries() == entries
    for variant in (
        {"B": 2, "S": 256},
        {"B": 1, "S": 256, "width": 64},
        {"B": 1, "S": 256, "index_dtype": ttnn.bfloat16},
    ):
        before = device.num_program_cache_entries()
        call(**variant)
        assert device.num_program_cache_entries() > before
    before = device.num_program_cache_entries()
    call(1, 256, V=512, runtime_rows=False)
    call(1, 256, V=4096, runtime_rows=False)  # a new table row count misses without the flag
    assert device.num_program_cache_entries() >= before + 4


@pytest.mark.parametrize("D", [96, 32])
def test_runtime_rows_tile_table_is_one_program(device, D):
    """Refinement 5: the call form of ttnn's test_embedding_fused_dynamic_table_rows_flat_cache[tile_table-*].
    g6 untilizes the TILE table inside its one gather program, so every table row count hits ONE program.
    ttnn's test asserts 2 entries (stock's untilize + embedding); one dispatch per call cannot make 2 (see
    changelog, Refinement 5)."""
    torch.manual_seed(0)
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    for rows in [r * 32 * 8 for r in (148, 74, 287, 427, 470)]:
        torch_weight = torch.rand(rows, D, dtype=torch.bfloat16) * 2 - 1
        torch_index = torch.randint(0, rows, (1, 4096))
        index = ttnn.from_torch(torch_index, dtype=ttnn.uint32, layout=RM, device=device)
        weight = ttnn.from_torch(torch_weight, dtype=ttnn.bfloat16, layout=TILE, device=device)
        out = g6_embedding(index, weight, layout=TILE, runtime_rows=True)
        expected = torch.nn.functional.embedding(torch_index, torch_weight)
        assert torch.equal(ttnn.to_torch(out).reshape(expected.shape), expected)
        assert device.num_program_cache_entries() == 1
