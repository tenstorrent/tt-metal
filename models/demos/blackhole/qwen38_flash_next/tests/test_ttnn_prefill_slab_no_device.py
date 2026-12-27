# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The prefill slab (``--prefill-slab ROWS``) without a device: the row-count contract, the QSA slab constants and
chunk-input emulation, the driver's plan (slabs, then 128-row chunks, then 32-row chunks and the tail) and the
2D-multicast matmul config.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tests.helpers.prefill import prefill_context_after
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_prefill_driver as driver_module
from models.demos.blackhole.qwen38_flash_next.tp import TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn import contracts as contracts_module
from models.demos.blackhole.qwen38_flash_next.ttnn import decode_matmul as decode_matmul_module
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn import gr as gr_module
from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module
from models.demos.blackhole.qwen38_flash_next.ttnn import prefill_dense
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.builder import Qwen38ResidentContext
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    CHUNK_ROW_COUNTS,
    CHUNK_ROWS,
    DEFAULT_SLAB_ROWS,
    MAX_SLAB_ROWS,
    MIN_SLAB_ROWS,
    NARROW_SLAB_ROWS,
    WIDE_SLAB_ROWS,
    is_slab_rows,
)

SLAB = DEFAULT_SLAB_ROWS
BLOCKS = 8192  # the 32k context's compressed blocks


# --------------------------------------------------------------------------- contracts


@pytest.mark.skipif(TP_SIZE != 4, reason="hard-coded TP=4 local shapes")
def test_slab_row_contract(expect_error) -> None:
    assert (MIN_SLAB_ROWS, SLAB, WIDE_SLAB_ROWS, MAX_SLAB_ROWS) == (256, 2048, 8192, 8192)
    assert CHUNK_ROW_COUNTS == (32, 128)  # the chunk forms are untouched
    for rows in (256, 512, 1024, 2048, 2176, 4096, 8192):
        assert is_slab_rows(rows) and contracts_module.chunk_row_tiles(rows) == rows // 32
    for rows in (32, 128, 0, 31, 64, 96, 192, 2000, 8320, 16384, True, 2048.0, "2048"):
        assert not is_slab_rows(rows)
    for rows in (0, 31, 64, 96, 192, 8320, 16384):
        with expect_error(ValueError):  # allow-pytest.raises: pure contract test
            contracts_module.chunk_row_tiles(rows)
    assert gdn_module.rows_tile_count(SLAB) == SLAB and gdn_module.rows_tile_count(128) == 128
    assert gr_module.residual_rows_shape(SLAB) == (1, 4, SLAB, 640)
    assert moe_module.routed_tokens_per_call_for(SLAB) == SLAB and moe_module.routed_tokens_per_call_for(128) == 128
    assert moe_module.routed_tokens_per_call_for(32) == 32 and moe_module.routed_tokens_per_call_for(5) == 5
    contract = moe_module.Qwen38TTNNMoERowContract(SLAB, moe_module.SUPPORTED_ROWS + (SLAB,))
    assert contract.row_tiles == SLAB // 32 and contract.local_combine == (10, SLAB, 2560)
    # 1..32 = decode, the MTP verifier, the chunk and B lanes, 128 = the long chunk; the slab per instance, not globally
    assert moe_module.SUPPORTED_ROWS == (*range(1, 33), 128)
    with expect_error(ValueError):  # allow-pytest.raises: pure contract test
        moe_module.Qwen38TTNNMoERowContract(SLAB)


def test_slab_routes_its_rows_in_one_program_and_takes_multiples_of_512() -> None:
    per_call = (moe_module.routed_tokens_per_call_for(SLAB), moe_module.routed_tokens_per_call_for(256))
    assert per_call == (SLAB, 256), per_call
    assert moe_module.routed_tokens_per_call_for(128) == 128 and moe_module.routed_tokens_per_call_for(32) == 32
    for ring in (7, 8):
        assert moe_module.moe_compute_output_height_shard_dim(SLAB, matmul_ring_size=ring) == 1
    assert SLAB % moe_module.SLAB_ROWS_MULTIPLE == WIDE_SLAB_ROWS % moe_module.SLAB_ROWS_MULTIPLE == 0


class _AliasingTensor:
    """A stand-in device tensor: ttnn.slice over the full extent and ttnn.concat of one tensor return their input."""

    def __init__(self, shape, name, dtype=None, layout=None):
        self.shape, self.name, self.dtype, self.layout = tuple(shape), name, dtype, layout


def test_same_buffer_compares_buffer_addresses_and_every_freeing_module_shares_it() -> None:
    """``ttnn.reshape`` can return a view (new tensor id, same buffer), so freeing its source is decided by
    ``contracts.same_buffer``, never by tensor id."""
    from models.demos.blackhole.qwen38_flash_next.ttnn import contracts, final_mixer, gr, mtp, mtp_v2

    class _Tensor:
        def __init__(self, address: int, tensor_id: int) -> None:
            self._address, self.tensor_id = address, tensor_id

        def buffer_address(self) -> int:
            return self._address

        def device(self):
            return "mesh"

    view, source, copy = _Tensor(0x1000, 7), _Tensor(0x1000, 3), _Tensor(0x2000, 9)
    assert contracts.same_buffer(view, source) and not contracts.same_buffer(copy, source)
    assert contracts._tensor_key(view) != contracts._tensor_key(source)  # a view never shares the tensor id
    host_a, host_b = SimpleNamespace(tensor_id=4), SimpleNamespace(tensor_id=5)  # a host stand-in: no buffer to alias
    assert contracts.same_buffer(host_a, host_a) and not contracts.same_buffer(host_a, host_b)
    for module in (moe_module, final_mixer, gr, mtp, mtp_v2, qsa_module):
        assert module.same_buffer is contracts.same_buffer


def test_prefill_matmul_config_covers_the_rows_and_columns_with_whole_subblocks(expect_error, monkeypatch) -> None:
    captured = {}
    mesh = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    monkeypatch.setattr(
        decode_matmul_module.ttnn,
        "MatmulMultiCoreReuseMultiCastProgramConfig",
        lambda **kwargs: captured.update(kwargs),
    )
    for k, n in (
        (2560, 4160),
        (1536, 2560),
        (2560, 384),
        (384, 2560),
        (2560, 512),
        (2560, 160),
        (160, 2560),
        (2560, 1),
    ):
        captured.clear()
        decode_matmul_module.prefill_matmul_program_config(mesh, SLAB, k, n)
        cols, rows = captured["compute_with_storage_grid_size"]
        n_tiles, k_tiles = math.ceil(n / 32), k // 32
        assert 1 <= cols <= min(11, n_tiles) and rows == 10
        assert captured["per_core_M"] * rows >= SLAB // 32 and captured["per_core_N"] * cols >= n_tiles
        assert captured["out_subblock_h"] == 1 and captured["per_core_N"] % captured["out_subblock_w"] == 0
        assert 1 <= captured["out_subblock_w"] <= 4 and k_tiles % captured["in0_block_w"] == 0
        assert captured["in0_block_w"] <= 8 and captured["transpose_mcast"] is False
    with expect_error(ValueError):  # allow-pytest.raises: pure contract test
        decode_matmul_module.prefill_matmul_program_config(mesh, 2000, 2560, 512)


# --------------------------------------------------------------------------- QSA slab constants and inputs


def test_qsa_slab_constants_pool_every_block_and_carry_no_row_templates() -> None:
    host = qsa_module.qsa_chunk_constant_rows(BLOCKS, SLAB)
    blocks = SLAB // 4
    tiles = -(-blocks // 32)
    assert "row_index_blocks" not in host and "arange_blocks_rows" not in host
    assert tuple(host["row_selects"].shape) == (0, 1, 1, 32, 32)
    assert tuple(host["block_start_lanes"].shape) == (1, 1, tiles, 32)
    assert host["block_start_lanes"].reshape(-1)[:blocks].tolist() == [4 * i for i in range(blocks)]
    pool = host["pool_select"]
    assert tuple(pool.shape) == (1, 1, tiles * 32, SLAB)
    expected = torch.zeros(tiles * 32, SLAB)
    for block in range(blocks):
        expected[block, 4 * block : 4 * block + 4] = 0.25
    assert torch.equal(pool[0, 0], expected)
    assert host["page_offsets"].reshape(-1).tolist() == list(range(tiles))
    assert tuple(host["arange_blocks_row"].shape) == (1, 1, 1, BLOCKS)
    assert host["row_index_col"].reshape(-1).tolist() == list(range(SLAB))
    assert tuple(host["row_keep_bits" if "row_keep_bits" in host else "row_index_slots"].shape) == (1, 1, SLAB, 2080)
    # The chunk forms are unchanged.
    short = qsa_module.qsa_chunk_constant_rows(BLOCKS, CHUNK_ROWS)
    assert tuple(short["row_index_blocks"].shape) == (1, 1, 32, BLOCKS) and len(short["row_selects"]) == 8
    assert tuple(short["block_start_lanes"].shape) == (1, 1, 1, 32)


@pytest.mark.parametrize("position", [0, 2048, 30720])
def test_qsa_slab_emulation_is_the_one_row_rule_per_row(position: int) -> None:
    inputs = qsa_module.emulate_qsa_chunk_inputs(position, allocated_compressed_blocks=BLOCKS, rows=SLAB)
    assert inputs["indexer_neg_mask"] is None and inputs["block_index_i32"] == ()
    tiles = SLAB // 128
    assert inputs["compressed_tile_i32"].tolist() == [[position // 128 + t for t in range(tiles)]]
    complete = inputs["complete_blocks_col"].reshape(-1)
    for row in (0, 1, 3, 4, 127, SLAB - 1):
        one = qsa_module.emulate_qsa_position_inputs(position + row, allocated_compressed_blocks=BLOCKS)
        visible = int((one["indexer_neg_mask"].reshape(-1) == 0).sum())
        assert int(complete[row]) == (position + row + 1) // 4 == visible
        assert torch.equal(inputs["row_keep_bits"][0, 0, row], one["row_keep_bits"].reshape(-1))
        assert torch.equal(inputs["row_fill"][0, 0, row], one["row_fill"].reshape(-1))


def _qsa_fake_ttnn(monkeypatch, blocks: int):
    """A fake ttnn for the QSA slab selection: slice/concat alias like the real ones and ops refuse a freed input."""
    freed, parts = [], []
    u32, rm = "uint32", "row_major"

    def live(*tensors):
        for tensor in tensors:
            if any(tensor is gone for gone in freed):
                raise RuntimeError(f"{tensor.name} is not device resident")

    def made(shape, name, *inputs, dtype=u32, layout=rm):
        live(*inputs)
        return _AliasingTensor(shape, name, dtype, layout)

    def slice_(tensor, start, end, memory_config):
        live(tensor)
        if not any(start) and tuple(end) == tensor.shape:
            return tensor  # the alias the real op returns for a full-extent slice
        shape = tuple(stop - begin for begin, stop in zip(start, end))
        return _AliasingTensor(shape, f"{tensor.name}[{start[2]}]", tensor.dtype, tensor.layout)

    def concat(tensors, dim, memory_config):
        live(*tensors)
        if len(tensors) == 1:
            return tensors[0]  # the alias the real op returns for one tensor
        shape = list(tensors[0].shape)
        shape[dim] = sum(part.shape[dim] for part in tensors)
        return _AliasingTensor(shape, "concat", tensors[0].dtype, tensors[0].layout)

    def topk_large_indices(masked, k):
        parts.append(made((1, 1, masked.shape[2], k), f"block_ids{len(parts)}", masked))
        return parts[-1]

    fake_ttnn = SimpleNamespace(
        DRAM_MEMORY_CONFIG="dram",
        ROW_MAJOR_LAYOUT=rm,
        uint32=u32,
        bfloat16="bfloat16",
        slice=slice_,
        concat=concat,
        all_reduce=lambda tensor, **kwargs: made(tensor.shape, "scores", tensor),
        add=lambda lhs, rhs, **kwargs: made(lhs.shape, "sum", lhs, rhs),
        ge=lambda lhs, rhs, **kwargs: made((1, 1, rhs.shape[2], lhs.shape[3]), "invalid_bits", lhs, rhs),
        typecast=lambda tensor, dtype, **kwargs: made(tensor.shape, "invalid", tensor),
        multiply=lambda tensor, value, **kwargs: made(tensor.shape, "mask_tiled", tensor),
        to_layout=lambda tensor, layout, **kwargs: made(tensor.shape, "mask", tensor),
        bitwise_left_shift=lambda tensor, bits, **kwargs: made(tensor.shape, "starts", tensor),
        repeat_interleave=lambda tensor, repeats, dim, **kwargs: made(
            (*tensor.shape[:3], tensor.shape[3] * repeats), "repeated", tensor
        ),
        bitwise_and=lambda lhs, rhs, **kwargs: made(lhs.shape, "kept", lhs, rhs),
        bitwise_or=lambda lhs, rhs, **kwargs: made(lhs.shape, "sparse_indices", lhs, rhs),
        # The TP >= 8 slab scores: reduce-scatter the masked rows (dim 2 / TP), top-k them, all-gather the ids back.
        TILE_LAYOUT="tile",
        reduce_scatter=lambda tensor, dim, **kwargs: made(
            (*tensor.shape[:dim], tensor.shape[dim] // qsa_module.TP_SIZE, *tensor.shape[dim + 1 :]), "summed", tensor
        ),
        all_gather=lambda tensor, dim, **kwargs: made(
            (*tensor.shape[:dim], tensor.shape[dim] * qsa_module.TP_SIZE, *tensor.shape[dim + 1 :]), "gathered", tensor
        ),
        deallocate=freed.append,
        experimental=SimpleNamespace(
            indexer_score_dsa=lambda query, cache, gate, **kwargs: made(
                (1, 1, CHUNK_ROWS, blocks + CHUNK_ROWS), "local_scores", query, cache
            ),
            topk_large_indices=topk_large_indices,
        ),
    )
    monkeypatch.setattr(qsa_module, "ttnn", fake_ttnn)
    return SimpleNamespace(freed=freed, parts=parts, live=live)


@pytest.mark.parametrize("rows", [512, 1024, 2048])
def test_qsa_slab_selection_never_frees_its_block_ids_before_use(monkeypatch, rows: int) -> None:
    """Each top-k block-id part is freed exactly once, after the expansion reads it; nothing else is freed."""
    blocks, block_rows = 64, qsa_module.SLAB_SCORE_BLOCK_ROWS
    fake = _qsa_fake_ttnn(monkeypatch, blocks)
    owner = SimpleNamespace(
        allocated_compressed_blocks=blocks,
        index_gate="gate",
        indexer_chunk_start=0,
        indexer_compute_config="compute",
        collective_topology="linear",
        _paged_indexer_kwargs=lambda state: {},  # the flat index cache: no page-table keywords
        _paged_selection_rows=lambda sparse_indices, state: sparse_indices,  # flat: the rows as they are
        mesh_contract=SimpleNamespace(
            mark_local_partial=lambda tensor, **kwargs: fake.live(tensor),
            validate_tensor=lambda tensor, **kwargs: fake.live(tensor),
        ),
    )
    capacity, budget = qsa_module.SPARSE_INDEX_CAPACITY, qsa_module.TOKEN_BUDGET
    inputs = {
        "index_query": _AliasingTensor((1, 1, rows, qsa_module.INDEX_HEAD_DIM), "index_query"),
        "cache": _AliasingTensor((1, 1, blocks, qsa_module.INDEX_HEAD_DIM), "cache"),
        "keep": _AliasingTensor((1, 1, rows, capacity), "keep"),
        "fill": _AliasingTensor((1, 1, rows, capacity), "fill"),
        "offsets": _AliasingTensor((1, 1, rows, budget), "offsets"),
        "pad": _AliasingTensor((1, 1, rows, capacity - budget), "pad"),
    }
    masks = tuple(_AliasingTensor((1, 1, block_rows, blocks), f"mask{i}") for i in range(rows // block_rows))
    result = qsa_module.Qwen38TTNNQSA._sparse_indices_slab(
        owner,
        inputs["index_query"],
        SimpleNamespace(compressed_index_cache=inputs["cache"]),
        SimpleNamespace(block_masks=masks, row_keep_bits=inputs["keep"], row_fill=inputs["fill"]),
        SimpleNamespace(rows=rows, block_offsets_rows=inputs["offsets"], sentinel_pad_rows=inputs["pad"]),
    )
    fake.live(result)
    assert result.shape == (1, 1, rows, capacity), result.shape
    assert len(fake.parts) == rows // block_rows, [part.name for part in fake.parts]
    for tensor in (*inputs.values(), *masks):
        assert all(tensor is not gone for gone in fake.freed), tensor.name
    for part in fake.parts:
        times = sum(part is gone for gone in fake.freed)
        assert times == 1, (part.name, times)


@pytest.mark.parametrize("rows", [512, 1024])
def test_slab_block_mask_never_frees_the_complete_block_column(monkeypatch, rows: int) -> None:
    """A one-block slab's mask must not free the complete-block column its full-extent slice returns: the next QSA
    layer reads it again."""
    blocks, block_rows = 64, qsa_module.SLAB_SCORE_BLOCK_ROWS
    fake = _qsa_fake_ttnn(monkeypatch, blocks)
    column = _AliasingTensor((1, 1, rows, 1), "complete_blocks_col")
    arange = _AliasingTensor((1, 1, 1, blocks), "arange_blocks_row")
    masks = [
        qsa_module.slab_block_mask(column, arange, start, qsa_module.INDEXER_MASK_VALUE)
        for start in range(0, rows, block_rows)
    ]
    fake.live(column, arange, *masks)
    assert all(mask.shape == (1, 1, block_rows, blocks) for mask in masks), [mask.shape for mask in masks]
    sliced = [gone.name for gone in fake.freed if gone.name.startswith("complete_blocks_col[")]
    expected = [f"complete_blocks_col[{start}]" for start in range(0, rows, block_rows)]
    assert sliced == ([] if rows == block_rows else expected), sliced


# --------------------------------------------------------------------------- the driver's plan


STATES = {rows: SimpleNamespace(rows=rows) for rows in (32, 128, SLAB)}  # the chunk states by rows


@pytest.mark.parametrize("start", [0, 5, 32])
@pytest.mark.parametrize("count", [100, 2048, 2048 + 128 + 40, 2 * 2048 + 3 * 128 + 32 + 7, 5000])
def test_driver_runs_slabs_then_long_then_short_chunks(prefill_fakes, start: int, count: int) -> None:
    calls = prefill_fakes.log
    tokens = list(range(1000, 1000 + count))
    prefill = driver_module.Qwen38ChunkPrefill(
        prefill_fakes.model,
        "mesh",
        "state",
        STATES[32],
        None,
        forced_step=prefill_fakes.forced_step,
        long_chunk_state=STATES[128],
        slab_state=STATES[SLAB],
        plan="legacy",  # main's pass order (slabs, 128-row chunks, 32-row chunks); the cost plan is pinned below
    )
    result = prefill.run(tokens, start_position=start, ple_context=None)
    aligned = driver_module.alignment_steps(start, count)
    remaining = count - aligned
    slabs = remaining // SLAB
    long = (remaining - slabs * SLAB) // 128
    short = math.ceil((remaining - slabs * SLAB - long * 128) / 32)
    plan = [SLAB] * slabs + [128] * long + [32] * short
    writes = [call for call in calls if call[0] == "prepare"]
    assert [call[1] for call in writes] == plan
    assert [token for call in writes for token in call[2]][:remaining] == tokens[aligned:]
    assert [call[1] for call in calls if call[0] == "upload"] == plan
    assert result.position == start + count
    timing = result.timing
    assert (timing.slabs, timing.slab_rows, timing.long_chunks, timing.chunks) == (slabs, SLAB, long, short)
    assert len(timing.slab_prepare_ms) == len(timing.slab_upload_ms) == len(timing.slab_wait_ms) == slabs
    assert all(ms >= 0.0 for ms in timing.slab_prepare_ms + timing.slab_upload_ms + timing.slab_wait_ms)
    eager = [call for call in calls if call[0] == "eager"]
    assert [rows for _, rows, _, _ in eager] == plan
    assert all(not anchor and mtp is None for _, _, anchor, mtp in eager)
    resets = [call for call in calls if call[0] == "reset"]
    if remaining:
        assert resets[0] == ("reset", "state", 32) and (slabs == 0 or ("reset", "state", SLAB) in resets)
        assert calls[-1] == ("finish", 32, start + count)


@pytest.mark.parametrize(
    ("count", "passes"),
    (
        (100, [(128, 100)]),  # one padded 128-row chunk
        (2048 + 128 + 40, [(SLAB, SLAB), (SLAB, 168)]),  # a padded slab costs less than 128 + 32 + 8 rows
        (
            5000,
            [(SLAB, SLAB), (SLAB, SLAB), (SLAB, 904)],
        ),  # the legacy plan: two slabs, 7 long chunks, one padded 32-row chunk
    ),
)
def test_cost_plan_chooses_slabs_then_pads_the_last_pass(prefill_fakes, count: int, passes) -> None:
    """The cost-based plan (the driver's default): the passes ``plan_cover`` chooses, the last one padded in whichever form is
    cheapest (its pad inputs written, its real rows handed to ``finish_prefill`` as ``tail``)."""

    calls, model = prefill_fakes.log, prefill_fakes.model
    pads, tails = [], []
    model.write_chunk_pad = lambda chunk_state, real_rows: pads.append((chunk_state.rows, real_rows))

    def finish_prefill(state, chunk_state, prefilled, *, rope_shift=0, tail=None):
        calls.append(("finish", chunk_state.rows, prefilled))
        tails.append(tail)

    model.finish_prefill = finish_prefill
    tokens = list(range(1000, 1000 + count))
    prefill = driver_module.Qwen38ChunkPrefill(
        model,
        "mesh",
        "state",
        STATES[32],
        None,
        forced_step=prefill_fakes.forced_step,
        long_chunk_state=STATES[128],
        slab_state=STATES[SLAB],
        plan="cost",
    )
    result = prefill.run(tokens, start_position=0, ple_context=None)
    assert result.position == count and result.timing.plan == "cost"
    chosen = driver_module.plan_cover(
        count, position=0, context=model.allocated_context, slab_rows=SLAB, long_chunks=True
    )
    assert [(spec.rows, spec.real) for spec in chosen] == passes
    pad = driver_module.CHUNK_PAD_TOKEN_ID
    prepared = [call for call in calls if call[0] == "prepare"]
    assert [(call[1], sum(token != pad for token in call[2])) for call in prepared] == passes
    assert [token for call in prepared for token in call[2]][:count] == tokens
    rows, real = passes[-1]
    assert pads == ([(rows, real)] if rows > 32 and real < rows else [])
    assert tails == [(STATES[rows], real) if rows > 32 and real < rows else None]


@pytest.mark.parametrize(
    ("count", "passes"),
    (
        (2048, [(2048, 2048)]),
        (4096, [(2048, 2048), (2048, 2048)]),
        (8192, [(8192, 8192)]),
        (8000, [(8192, 8000)]),  # one padded wide slab, not four slabs
        (10100, [(8192, 8192), (2048, 1908)]),
        (32768, [(8192, 8192)] * 4),
    ),
)
def test_cost_plan_covers_long_prompts_with_wide_slabs(count: int, passes) -> None:
    forms = dict(slab_rows=SLAB, wide_rows=WIDE_SLAB_ROWS, long_chunks=True)
    cover = driver_module.plan_cover(count, position=0, context=65536, **forms)
    assert sum(spec.real for spec in cover) == count and not any(spec.padded for spec in cover[:-1])
    cost = lambda specs: sum(driver_module.PASS_COST_MS[spec.kind] for spec in specs)
    narrow = driver_module.plan_cover(count, position=0, context=65536, slab_rows=SLAB, long_chunks=True)
    assert cost(cover) <= cost(narrow)
    assert [(spec.rows, spec.real) for spec in cover] == passes


@pytest.mark.parametrize(
    ("position", "count", "passes"),
    (
        (0, 18, [(256, 18)]),
        (0, 5, [(32, 5)]),  # fewer real rows than a padded slab takes
        (32768, 100, [(256, 100)]),
        (0, 512, [(256, 256), (256, 256)]),
        (0, 1165, [(2048, 1165)]),
        (0, 32780, [(8192, 8192)] * 4 + [(256, 12)]),
        (65536 - 128, 100, [(128, 100)]),  # no room for a narrow slab before the context's end
    ),
)
def test_cost_plan_covers_short_heads_with_the_narrow_slab(position: int, count: int, passes) -> None:
    forms = dict(slab_rows=SLAB, wide_rows=WIDE_SLAB_ROWS, narrow_rows=NARROW_SLAB_ROWS, long_chunks=True)
    cover = driver_module.plan_cover(count, position=position, context=65536, **forms)
    assert [(spec.rows, spec.real) for spec in cover] == passes


@pytest.mark.parametrize(
    ("start", "count", "boundary", "passes_after"),
    (
        (0, 100, None, 0),
        (0, SLAB + 20, SLAB, 1),
        (0, SLAB + 40, SLAB, 2),
        (0, 2 * SLAB, SLAB, 1),
        (0, SLAB + 128 + 32, SLAB + 128, 1),
        (128, 40, None, 0),
    ),
)
def test_the_boundary_hook_runs_once_before_the_last_pass_that_starts_at_128_rows(
    prefill_fakes, start, count, boundary, passes_after
) -> None:
    """``at_boundary`` gets the position and n-gram context between two passes, with the earlier one queued; never the start."""

    log, model = prefill_fakes.log, prefill_fakes.model
    prefill = driver_module.Qwen38ChunkPrefill(
        model, "mesh", "state", STATES[32], None, forced_step=prefill_fakes.forced_step, long_chunk_state=STATES[128],
        slab_state=STATES[SLAB], plan="legacy",
    )  # fmt: skip
    prefill.run(
        list(range(count)),
        start_position=start,
        ple_context=None,
        at_boundary=lambda position, context: log.append(("boundary", position, context)),
    )
    hooks = [i for i, entry in enumerate(log) if entry[0] == "boundary"]
    if boundary is None:
        assert hooks == []
        return
    ((_, position, context),) = [log[i] for i in hooks]
    assert position == boundary and context is not None
    bodies = [i for i, entry in enumerate(log) if entry[0] == "eager"]
    assert len(bodies) > passes_after and sum(body > hooks[0] for body in bodies) == passes_after


def test_the_first_token_hook_follows_the_last_pass_with_its_last_real_row(prefill_fakes) -> None:
    """``after_last_row`` runs once, behind the last pass's replay and before the hand-off, and that pass was told which row
    to leave in the state."""

    log, model = prefill_fakes.log, prefill_fakes.model
    model.write_chunk_last_row = lambda chunk_state, row: log.append(("last_row", chunk_state.rows, row))
    prefill = driver_module.Qwen38ChunkPrefill(
        model, "mesh", "state", STATES[32], None, forced_step=prefill_fakes.forced_step, long_chunk_state=STATES[128],
        slab_state=STATES[SLAB], plan="legacy",
    )  # fmt: skip
    count = SLAB + 128 + 7
    prefill.run(
        list(range(count)), start_position=0, ple_context=None, after_last_row=lambda: log.append(("first token",))
    )
    names = [entry for entry in log if entry[0] in ("last_row", "eager", "first token", "finish")]
    assert [entry[0] for entry in names] == ["eager", "eager", "last_row", "eager", "first token", "finish"]
    assert names[2] == ("last_row", 32, 6)


def test_the_first_slab_replays_its_head_before_its_ple_rows(prefill_fakes) -> None:
    """A slab captured in two parts: the first pass's head replays behind its token rows, then the PLE rows go up and the tail
    replays; the later passes, prepared under a replay, upload everything and replay both parts."""

    log, model = prefill_fakes.log, prefill_fakes.model
    prepare = model.prepare_chunk_inputs

    def prepare_inputs(chunk_state, token_ids, *, ple_context, ple_later=False, **rows):
        log.append(("ple later", ple_later))
        return prepare(chunk_state, token_ids, ple_context=ple_context, **rows)

    def add_ple_rows(prepared, chunk_state, token_ids, ple_context):
        assert tuple(token_ids) == prepared.tokens and ple_context is None
        log.append(("ple rows",))
        return prepared

    model.prepare_chunk_inputs, model.add_chunk_ple_rows = prepare_inputs, add_ple_rows
    prefill = driver_module.Qwen38ChunkPrefill(
        model, "mesh", "state", STATES[32], 1, forced_step=prefill_fakes.forced_step, verify_allocations=False,
        long_chunk_state=STATES[128], long_chunk_trace_id=2, slab_state=STATES[SLAB], slab_trace_id=(3, 4), plan="legacy",
    )  # fmt: skip
    result = prefill.run(list(range(2 * SLAB)), start_position=0, ple_context=None)
    assert result.ple_context == prefill_context_after(range(2 * SLAB), None)
    names = [entry[:2] if entry[0] in ("replay", "ple later") else entry[0] for entry in log]
    names = [name for name in names if name not in ("synchronize", "reset", "record", "wait", "prepare", "finish")]
    assert names == [
        ("ple later", True), "upload", ("replay", 3), "ple rows", ("replay", 4),
        ("ple later", False), "upload", ("replay", 3), ("replay", 4),
    ]  # fmt: skip


def test_driver_prepares_the_next_slab_while_the_current_one_replays(prefill_fakes) -> None:
    """With slab k queued the host waits for slab k - 1's event, so slab k + 1's inputs are prepared while slab k
    runs; the chunks after keep the every-``event_interval`` sync."""

    log = prefill_fakes.log
    traces = {"slab": 3, "long": 2, "short": 1}
    count = 3 * SLAB + 5 * 128 + 32 + 8
    tokens = list(range(1000, 1000 + count))
    prefill = driver_module.Qwen38ChunkPrefill(
        prefill_fakes.model,
        "mesh",
        "state",
        STATES[32],
        traces["short"],
        forced_step=prefill_fakes.forced_step,
        verify_allocations=False,
        long_chunk_state=STATES[128],
        long_chunk_trace_id=traces["long"],
        slab_state=STATES[SLAB],
        slab_trace_id=traces["slab"],
        plan="legacy",
    )
    result = prefill.run(tokens, start_position=0, ple_context=None)

    plan = [("slab", SLAB)] * 3 + [("long", 128)] * 5 + [("short", 32)] * 2
    prepares, chunks, offset = [], [], 0
    for kind, rows in plan:
        chunk = tokens[offset : offset + rows]
        padded = tuple(chunk + [driver_module.CHUNK_PAD_TOKEN_ID] * (rows - len(chunk)))
        prepares.append(("prepare", rows, padded, prefill_context_after(tokens[:offset], None)))
        chunks.append((kind, rows, padded, len(chunk) - 1 if len(chunk) < rows else None))
        offset += rows
    pending, event = None, 0
    # The host half of chunk i + 1 (its "prepare") is prepared right after chunk i's replay is queued, before the wait
    # for the previous slab's event or the chunk event: the host runs one chunk ahead of the device at every cadence.
    expected = [("synchronize",), *(("reset", "state", rows) for rows in (32, 128, SLAB)), prepares[0]]
    for index, (kind, rows, padded, accepted) in enumerate(chunks):
        if accepted is not None:
            expected.append(("accepted", 32, accepted))
        expected += [("upload", rows, padded), ("replay", traces[kind], False)]
        if index + 1 < len(chunks):
            expected.append(prepares[index + 1])
        if kind == "slab":
            if pending is not None:
                expected.append(("wait", pending))
            expected.append(("record", event))
            pending, event = event, event + 1
        elif (index + 1) % driver_module.CHUNK_EVENT_INTERVAL == 0:
            expected += [("record", event), ("wait", event)]
            event += 1
    expected += [("finish", 32, count)]  # the hand-off is queued behind the last chunk
    assert log == expected
    assert result.position == count and result.timing.slabs == 3 and len(result.timing.slab_wait_ms) == 3
    # The blocking (timed) form keeps every replay blocking and records no event.
    log.clear()
    timed = prefill.run(tokens[: 2 * SLAB], start_position=0, ple_context=None, time_each_chunk=True)
    assert [entry for entry in log if entry[0] in ("replay", "record", "wait")] == [("replay", 3, True)] * 2
    assert len(timed.timing.slab_replay_ms) == 2 and timed.timing.slab_wait_ms == ()


def test_driver_rejects_a_slab_without_the_long_chunks_or_with_mtp(expect_error, prefill_fakes) -> None:
    def chunk_prefill(**kwargs):
        forms = {"long_chunk_state": STATES[128], "slab_state": STATES[SLAB]} | kwargs
        return driver_module.Qwen38ChunkPrefill(
            prefill_fakes.model,
            "mesh",
            "state",
            STATES[32],
            None,
            forced_step=prefill_fakes.forced_step,
            plan="legacy",
            **forms,
        )

    for refused in (
        {"long_chunk_state": None},
        {"slab_state": SimpleNamespace(rows=200)},
        {"mtp": object()},
        # a slab with drafting needs the 128-row twin allocated with the same slab form
        {"mtp": object(), "long_mtp": SimpleNamespace(rows=128, slab_rows=(SLAB + 128,))},
        {
            "mtp": object(),
            "long_mtp": SimpleNamespace(rows=128, slab_rows=(SLAB,)),
            "wide_state": SimpleNamespace(rows=WIDE_SLAB_ROWS),
        },
    ):
        with expect_error(ValueError):  # allow-pytest.raises: pure contract test
            chunk_prefill(**refused)
    admitted = chunk_prefill(mtp=object(), long_mtp=SimpleNamespace(rows=128, slab_rows=(SLAB,)))
    assert admitted._extension("slab") is admitted.long_mtp and admitted._extension("long") is admitted.long_mtp
    assert driver_module.slab_count(5000, slab_rows=SLAB) == 2 and driver_module.slab_count(5000, slab_rows=None) == 0


def test_a_slab_record_replays_only_on_a_server_with_a_prefill_slab() -> None:
    """A server without --prefill-slab skips the slab acceptance record by name; one with a slab replays them all."""

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_server as chat_server

    records = [
        {"prompt": "json", "prompt_token_ids": [1] * 85},
        {"prompt": "document", "prompt_token_ids": [1] * 2160},
        {"prompt": "sky", "prompt_token_ids": [1] * 37},
    ]
    assert chat_server.ACCEPTANCE_SLAB_RECORD_TOKENS == 2048
    assert [record["prompt"] for record in chat_server.slab_records_admitted(records, slab_rows=None)] == [
        "json",
        "sky",
    ]
    assert chat_server.slab_records_admitted(records, slab_rows=2048) == records


def test_the_resident_plan_is_the_fused_siblings_of_the_qsa_and_the_moe(expect_error) -> None:
    """A slab build holds one resident fused sibling per QSA layer ([k | v]) and per MoE layer ([gate | up | scalar gate]), in the
    module's dense weight format; the gated residuals and the GDN hold none."""

    for dtype in prefill_dense.SPEC_DTYPES:
        (kv,) = prefill_dense.resident_plan("qsa", dtype)
        (gate_up,) = prefill_dense.resident_plan("moe", dtype)
        assert (kv.name, kv.k, kv.n, kv.dtype, kv.columns) == ("kv", 2560, 512, dtype, prefill_dense.KV_COLUMNS), kv
        assert (gate_up.name, gate_up.k, gate_up.n, gate_up.dtype, gate_up.columns) == (
            "shared_gate_up_scalar",
            2560,
            352,
            dtype,
            prefill_dense.SHARED_COLUMNS,
        ), gate_up
        for module in ("gr", "gdn"):
            assert prefill_dense.resident_plan(module, dtype) == (), (module, dtype)
    # the bf8 siblings of the 12 QSA and 48 MoE layers
    bf8 = prefill_dense.plan_bytes_per_device({"qsa": "bf8", "moe": "bf8"})
    (kv,), (gate_up,) = prefill_dense.resident_plan("qsa", "bf8"), prefill_dense.resident_plan("moe", "bf8")
    assert bf8 == 12 * kv.bytes + 48 * gate_up.bytes == 62_668_800, f"{bf8} bytes"
    with expect_error(ValueError, match="prefill dense module must be one of"):
        prefill_dense.resident_plan("mlp")
    with expect_error(ValueError, match="dense weight dtype must be one of"):
        prefill_dense.resident_plan("qsa", "fp32")


def test_the_slab_working_set_is_the_measured_band_less_the_32k_state_and_the_margin() -> None:
    """The working-set term: the measured free DRAM after the build at the band's upper end, less the 32k context's
    state the builder derives and the margin; 1,036,507,648 B (988.5 MiB) for every slab."""
    context_state = Qwen38ResidentContext(32768).context_state_bytes_per_device
    assert context_state == prefill_dense.SLAB_BAND_CONTEXT_STATE_BYTES == 436_797_440, context_state
    working_set = prefill_dense.SLAB_WORKING_SET_BYTES
    assert working_set == 2_010_176_000 - 436_797_440 - (512 << 20) == 1_036_507_648, working_set
    assert all(prefill_dense.slab_working_set_bytes(rows) == working_set for rows in (256, 512, 2048)), working_set
