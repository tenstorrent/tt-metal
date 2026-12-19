# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""post_combine_reduce as a ttnn.generic_op op, row-indexed combine only (gpt-oss's routed prefill, prefill_routed.py).

Host-side port of ttnn.experimental.deepseek_prefill.post_combine_reduce (ttnn main + PR #67196: the wrapper
post_combine_reduce.cpp, the device op's validation and output spec, and post_combine_reduce_program_factory.cpp),
running the same device kernels from ./kernels. #67196's change is the c_0 batching of row-indexed combine: the reader
fetches all of a token's expert rows under one NoC barrier, two tokens deep, and zeroes all of c_0 once (c0_pages).

Only the configuration gpt-oss calls is supported, and every other input is rejected with an assertion:
  * combine_row_index given: combine_output is a [rows, emb] bf16 ROW_MAJOR interleaved table, pair (token t, slot j)
    reads row combine_row_index[t, j] (uint32 ROW_MAJOR interleaved [..., tokens, top_k]); skip_row optional;
  * the dispatch-table expert skip: indices (uint16 ROW_MAJOR) and expert_dispatch_table (int32 ROW_MAJOR) given;
  * per-token weights (bf16 ROW_MAJOR interleaved [..., tokens, top_k]: one page per token);
  * emb not a multiple of 1024 (one emb slice: the C++ slices only 1024-aligned rows; gpt-oss's is 2880);
  * an interleaved output memory config (L1 by default, as the C++ wrapper).

The returned tensor is a new [..., tokens, emb] bf16 TILE tensor in output_memory_config, as the C++ op allocates it,
or output_tensor when one is given (a preallocated bf16 TILE (32x32 tiles) interleaved tensor of the same volume on
combine_output's device, e.g. a ttnn.narrow row view of a larger output: DFLASH_PCR_OUT in prefill_routed.py),
written in place.

Caching: the program depends only on the call's shapes, dtypes, memory layouts, expert_dim and skip_row (see _key),
never on buffer addresses, which are per-core runtime args (the kernels read them with get_arg_val). _PROGRAMS maps the
key to the built descriptors and a program hash (ProgramDescriptor.custom_program_hash, so generic_op does not re-walk
the descriptor). generic_op's cache hit copies every runtime arg from the descriptor it is given, so the per-core args
must carry this call's addresses: an entry keeps up to _DESCS_PER_PROGRAM ProgramDescriptors keyed by the six
buffer addresses they were built for, and rebuilds the reader / writer runtime args only for a new address set (the
model's per-layer calls reuse the same allocations). Validation (the C++ validate_on_program_cache_miss) runs on a key miss only.
"""

from pathlib import Path
from types import SimpleNamespace

import ttnn

UINT32_MAX = 0xFFFFFFFF

KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
READER_KERNEL = str(KERNEL_DIR / "deepseek_moe_post_combine_reduce_reader.cpp")
COMPUTE_KERNEL = str(KERNEL_DIR / "deepseek_moe_post_combine_reduce_compute.cpp")
WRITER_KERNEL = str(KERNEL_DIR / "deepseek_moe_post_combine_reduce_writer.cpp")

TILE_ELEMS = 1024  # TILE_SIZE: a 32 x 32 tile's element count (CB pages per emb row = ceil(emb / 1024))
TILE_WIDTH = 32
BF16_BYTES = 2
TILE_BYTES_BF16 = 2048  # tt::tile_size(Float16_b): every CB page here is sized from combine_output's (bf16) format
TOKENS_PER_CHUNK = 32
C0_BATCH_BUDGET_BYTES = 64 * 1024
C1_BATCH_BUDGET_BYTES = 32 * 1024

CB_COMBINE, CB_WEIGHTS, CB_DISPATCH_TABLE, CB_INDICES, CB_WEIGHT_PAGES, CB_ROW_INDEX = 0, 1, 2, 3, 4, 5
CB_OUTPUT, CB_ROWMAJOR = 16, 17

# key (_key) -> SimpleNamespace(kernels, cbs, phash, cores, descs: {the six buffer addresses -> ProgramDescriptor})
_PROGRAMS = {}
# ProgramDescriptors kept per program, one per address set: a layer's combine blocks see a few address sets, which
# repeat from layer to layer (same allocation pattern), so nearly every call reuses a descriptor as is.
_DESCS_PER_PROGRAM = 16


def _accessor(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _layout_key(t):
    mc = t.memory_config()
    return (mc.buffer_type, mc.memory_layout)


def _is_interleaved(t):
    return t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


_KEY_COMBINE_SHAPE, _KEY_ROW_INDEX_SHAPE = 1, 17  # positions in _key's tuple


def _key(device, combine, weights, indices, table, row_index, expert_dim, skip_row, out_mem):
    grid = device.compute_with_storage_grid_size()
    return (
        (device.id(), grid.x, grid.y),
        tuple(combine.padded_shape),
        combine.dtype,
        combine.layout,
        _layout_key(combine),
        tuple(weights.padded_shape),
        weights.dtype,
        weights.layout,
        _layout_key(weights),
        tuple(indices.padded_shape),
        indices.dtype,
        indices.layout,
        _layout_key(indices),
        tuple(table.padded_shape),
        table.dtype,
        table.layout,
        _layout_key(table),
        tuple(row_index.shape),  # logical: the C++ logical_combine_shape takes the index's logical shape
        tuple(row_index.padded_shape),
        row_index.dtype,
        row_index.layout,
        _layout_key(row_index),
        expert_dim,
        skip_row,
        (out_mem.buffer_type, out_mem.memory_layout),
    )


def post_combine_reduce(
    combine_output,
    weights,
    indices=None,
    expert_dispatch_table=None,
    expert_dim=3,
    output_memory_config=None,
    combine_row_index=None,
    skip_row=UINT32_MAX,
    output_tensor=None,
):
    """ttnn.experimental.deepseek_prefill.post_combine_reduce, row-indexed combine with the dispatch-table skip (module
    doc). Returns the [..., tokens, emb] bf16 TILE output: out[t] = sum over the slots j whose expert indices[t, j] is
    local (expert_dispatch_table entry != -1) of weights[t, j] * combine_output[combine_row_index[t, j]]."""
    assert combine_row_index is not None, "combine_row_index is required (only the row-indexed combine is ported)"
    assert (
        indices is not None and expert_dispatch_table is not None
    ), "indices and expert_dispatch_table are required (only the dispatch-table expert skip is ported)"
    if output_tensor is not None:
        output_memory_config = output_tensor.memory_config()
    elif output_memory_config is None:
        output_memory_config = ttnn.L1_MEMORY_CONFIG  # the C++ wrapper's default
    device = combine_output.device()
    key = _key(
        device,
        combine_output,
        weights,
        indices,
        expert_dispatch_table,
        combine_row_index,
        expert_dim,
        skip_row,
        output_memory_config,
    )
    entry = _PROGRAMS.get(key)
    # compute_output_specs: the logical combine shape ([*row index shape, emb]) without its expert dim
    combine_shape = list(key[_KEY_ROW_INDEX_SHAPE]) + [key[_KEY_COMBINE_SHAPE][-1]]
    out_shape = combine_shape[:expert_dim] + combine_shape[expert_dim + 1 :]
    if output_tensor is not None:
        # (the C++ op's output_tensor check: same dtype, TILE, the output's volume and width)
        assert output_tensor.dtype == combine_output.dtype, "output_tensor dtype must match combine_output dtype"
        assert output_tensor.layout == ttnn.TILE_LAYOUT, "output_tensor must be TILE layout"
        # (every call, cache hits included: _build sizes the output pages at 2048 bytes and the writer emits 32-row
        # tiles; generic_op runs on combine_output's device and the writer only gets out's buffer address)
        assert output_tensor.tile.tile_shape == [32, 32], "output_tensor must have 32x32 tiles"
        out_dev = output_tensor.device()
        assert out_dev is not None and out_dev.id() == device.id(), "output_tensor must be on combine_output's device"
        assert output_tensor.shape[-1] == out_shape[-1], f"output_tensor width must be {out_shape[-1]}"
        assert output_tensor.logical_volume() == _volume(out_shape), "output_tensor volume must match the output's"
        # (the writer emits one flat run of 32-row tiles: a tensor that pads rows inside its batch dims, e.g. [2, 16, H]
        # for a [32, H] result, would take the first batch's padding rows; only the last tile may be partial)
        rows = _volume(out_shape[:-1])
        assert _volume(list(output_tensor.padded_shape)[:-1]) == -(-rows // 32) * 32, "output_tensor must not pad rows"
        out = output_tensor
    else:
        out = ttnn.empty.function(
            out_shape,
            dtype=combine_output.dtype,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=output_memory_config,
        )
    if entry is None:
        entry = _build(
            key,
            combine_output,
            weights,
            indices,
            expert_dispatch_table,
            combine_row_index,
            out,
            combine_shape,
            expert_dim,
            skip_row,
            output_memory_config,
        )
        _PROGRAMS[key] = entry

    addrs = (
        combine_output.buffer_address(),
        combine_row_index.buffer_address(),
        weights.buffer_address(),
        out.buffer_address(),
        expert_dispatch_table.buffer_address(),
        indices.buffer_address(),
    )
    desc = entry.descs.get(addrs)
    if desc is None:
        c, ri, w, o, dt, ix = addrs
        reader, _, writer = entry.kernels
        reader.runtime_args = [(core, [c, ts, n, 0, ri]) for core, ts, n in entry.cores]
        writer.runtime_args = [(core, [w, o, dt, ix, ts, n, 0]) for core, ts, n in entry.cores]
        desc = ttnn.ProgramDescriptor(kernels=entry.kernels, semaphores=[], cbs=entry.cbs)
        desc.custom_program_hash = entry.phash
        if len(entry.descs) >= _DESCS_PER_PROGRAM:
            entry.descs.pop(next(iter(entry.descs)))  # the oldest
        entry.descs[addrs] = desc
    ttnn.generic_op.function([combine_output, weights, indices, expert_dispatch_table, combine_row_index, out], desc)
    return out


def _volume(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _validate(combine, weights, indices, table, row_index, combine_shape, expert_dim, out_mem):
    """PostCombineReduceDeviceOperation::validate_on_program_cache_miss (and _hit), for the supported configuration."""
    did = combine.device().id()
    for name, t in (
        ("weights", weights),
        ("indices", indices),
        ("expert_dispatch_table", table),
        ("combine_row_index", row_index),
    ):
        assert t.storage_type() == ttnn.StorageType.DEVICE, f"{name} must be on device"
        assert t.device().id() == did, f"{name} must be on combine_output's device"
    rank = len(combine_shape)
    assert rank >= 2, f"combine_output rank must be at least 2 (expert + embedding dimensions), got {rank}"
    assert expert_dim < rank, f"expert_dim {expert_dim} must be less than combine_output rank {rank}"
    ws = list(weights.padded_shape)
    assert len(ws) + 1 == rank, (
        "only per-token weights ([..., num_experts], one page per token) are supported: "
        f"weights rank {len(ws)}, combine rank {rank}"
    )
    assert expert_dim + 2 == rank, (
        f"per-token weights ([..., num_experts]) need the expert dim next to the embedding dim, got expert_dim "
        f"{expert_dim}"
    )
    for d in range(min(len(ws), rank - 1)):
        assert (
            ws[d] == combine_shape[d]
        ), f"weights padded_shape[{d}] ({ws[d]}) must match combine_output padded_shape[{d}] ({combine_shape[d]})"

    assert combine.layout == ttnn.ROW_MAJOR_LAYOUT, "combine_output must be ROW_MAJOR"
    assert combine.dtype == ttnn.bfloat16, "combine_output must be bfloat16"
    assert weights.layout == ttnn.ROW_MAJOR_LAYOUT, "weights must be ROW_MAJOR"
    assert weights.dtype == ttnn.bfloat16, "weights must be bfloat16"
    assert _is_interleaved(weights), "per-token weights must be interleaved (one page holds one token's weights)"
    assert indices.layout == ttnn.ROW_MAJOR_LAYOUT, "indices must be ROW_MAJOR"
    assert (
        indices.dtype == ttnn.uint16
    ), f"indices must be uint16 (matching moe_grouped_topk output), got {indices.dtype}"
    assert table.layout == ttnn.ROW_MAJOR_LAYOUT, "expert_dispatch_table must be ROW_MAJOR"
    assert table.dtype == ttnn.int32, "expert_dispatch_table must be int32"

    assert row_index.dtype == ttnn.uint32, f"combine_row_index must be uint32, got {row_index.dtype}"
    assert row_index.layout == ttnn.ROW_MAJOR_LAYOUT, "combine_row_index must be ROW_MAJOR"
    assert _is_interleaved(row_index), "combine_row_index must be interleaved"
    assert _is_interleaved(combine), "with combine_row_index, combine_output must be interleaved (one page per row)"
    assert (
        len(combine.padded_shape) == 2
    ), f"with combine_row_index, combine_output must be a [rows, emb_dim] table, got shape {list(combine.padded_shape)}"
    assert expert_dim + 2 == rank, f"with combine_row_index, expert_dim ({expert_dim}) must be its last dim"

    assert (
        out_mem.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    ), f"only an interleaved output is supported, got {out_mem}"


def _build(key, combine, weights, indices, table, row_index, out, combine_shape, expert_dim, skip_row, out_mem):
    """Validate the call and build its descriptors: PostCombineReduceProgramFactory::create_descriptor."""
    _validate(combine, weights, indices, table, row_index, combine_shape, expert_dim, out_mem)
    _, grid_x, grid_y = key[0]

    emb_dim = combine_shape[-1]
    num_experts = combine_shape[expert_dim]
    num_tokens = 1
    for d in combine_shape[:expert_dim]:
        num_tokens *= d

    emb_dim_cb_tiles = (emb_dim + TILE_ELEMS - 1) // TILE_ELEMS
    emb_dim_out_tiles = emb_dim // TILE_WIDTH
    emb_dim_bytes = emb_dim * BF16_BYTES
    assert emb_dim % TILE_WIDTH == 0, (
        f"Embedding dimension {emb_dim} must be divisible by tile width ({TILE_WIDTH}); remainder is "
        f"{emb_dim % TILE_WIDTH}"
    )
    assert (
        emb_dim_cb_tiles <= 8
    ), f"Embedding dimension tiles {emb_dim_cb_tiles} must fit in 8 DST registers for batching"
    assert num_tokens > 0, f"post_combine_reduce: num_tokens must be > 0, got {num_tokens}"
    assert (
        num_tokens % TOKENS_PER_CHUNK == 0
    ), f"Number of tokens {num_tokens} must be divisible by {TOKENS_PER_CHUNK} for hardware tilization"
    # The C++ slices 1024-aligned rows over several cores per chunk (emb_slices > 1); gpt-oss's 2880 never is.
    assert emb_dim % TILE_ELEMS != 0, f"emb_dim {emb_dim}: the emb-sliced reduce (1024-aligned rows) is not ported"

    num_cores_total = grid_x * grid_y
    total_chunks = num_tokens // TOKENS_PER_CHUNK
    # emb_slices == 1: slice_cb_tiles = emb_dim_cb_tiles, slice_bytes = emb_dim_bytes, slice_out_tiles = out tiles
    slice_cb_tiles = emb_dim_cb_tiles
    slice_bytes = emb_dim_bytes
    slice_out_tiles = emb_dim_out_tiles
    cores_per_slice = min(total_chunks, num_cores_total)
    num_cores = cores_per_slice
    base_chunks_per_core = total_chunks // cores_per_slice
    extra_chunks = total_chunks % cores_per_slice

    grid = ttnn.CoreCoord(grid_x, grid_y)
    core_range_set = ttnn.num_cores_to_corerangeset(num_cores, grid, row_wise=True)
    # grid_to_cores(num_cores, x, y, row_wise=true): x fastest
    core_coords = [ttnn.CoreCoord(i % grid_x, i // grid_x) for i in range(num_cores)]

    in_fmt = combine.dtype
    w_fmt = weights.dtype
    out_fmt = out.dtype
    tile_size = TILE_BYTES_BF16  # tt::tile_size(combine_output's format): bf16 (validated)
    weights_aligned_page_size = weights.buffer_aligned_page_size()

    cbs = []

    def cb(index, fmt, total, page):
        cbs.append(
            ttnn.CBDescriptor(
                total_size=total,
                core_ranges=core_range_set,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)],
            )
        )

    # c_0: a token's expert rows, two tokens deep, when that fits (#67196: row-indexed combine batches too)
    token_rows_bytes = num_experts * slice_cb_tiles * tile_size
    batch_experts = 2 * token_rows_bytes <= C0_BATCH_BUDGET_BYTES
    experts_per_batch = num_experts if batch_experts else 1
    combine_cb_size = 2 * token_rows_bytes if batch_experts else slice_cb_tiles * tile_size
    cb(CB_COMBINE, in_fmt, combine_cb_size, tile_size)
    # c_1: the weights, the same rule
    token_weights_bytes = num_experts * tile_size
    batch_weights = 2 * token_weights_bytes <= C1_BATCH_BUDGET_BYTES
    weights_per_batch = num_experts if batch_weights else 1
    cb(CB_WEIGHTS, w_fmt, 2 * token_weights_bytes if batch_weights else tile_size, tile_size)
    # c_2 / c_3: dispatch table (loaded once) and one chunk of indices
    dispatch_table_num_pages = table.buffer_num_pages()
    dispatch_table_page_size = table.buffer_page_size()
    dispatch_table_aligned_page_size = table.buffer_aligned_page_size()
    cb(
        CB_DISPATCH_TABLE,
        table.dtype,
        dispatch_table_num_pages * dispatch_table_aligned_page_size,
        dispatch_table_aligned_page_size,
    )
    indices_page_size = indices.buffer_page_size()
    indices_aligned_page_size = indices.buffer_aligned_page_size()
    cb(CB_INDICES, indices.dtype, TOKENS_PER_CHUNK * indices_aligned_page_size, indices_aligned_page_size)
    # c_4: one chunk of per-token weight pages
    cb(
        CB_WEIGHT_PAGES,
        w_fmt,
        TOKENS_PER_CHUNK * weights_aligned_page_size,
        TOKENS_PER_CHUNK * weights_aligned_page_size,
    )
    # c_5: one chunk of combine_row_index pages
    row_index_aligned_page_size = row_index.buffer_aligned_page_size()
    cb(
        CB_ROW_INDEX,
        ttnn.uint32,
        TOKENS_PER_CHUNK * row_index_aligned_page_size,
        TOKENS_PER_CHUNK * row_index_aligned_page_size,
    )
    # c_16 output, c_17 row-major tilize scratch: one chunk each
    cb(CB_OUTPUT, out_fmt, TOKENS_PER_CHUNK * slice_cb_tiles * tile_size, tile_size)
    cb(CB_ROWMAJOR, out_fmt, TOKENS_PER_CHUNK * slice_cb_tiles * tile_size, tile_size)

    reader_ct = [num_experts, slice_cb_tiles, slice_bytes, experts_per_batch] + _accessor(combine)
    reader_ct += [
        1,  # row_indexed
        skip_row,
        row_index_aligned_page_size,
        list(combine.padded_shape)[0],  # table_rows
        combine_cb_size // tile_size,  # c0_pages (#67196)
    ]
    reader_ct += _accessor(row_index)
    compute_ct = [num_experts, slice_cb_tiles, dispatch_table_num_pages, 1]
    writer_ct = [
        num_experts,
        slice_cb_tiles,
        emb_dim_out_tiles,
        dispatch_table_num_pages,
        dispatch_table_page_size,
        dispatch_table_aligned_page_size,
        indices_page_size,
        indices_aligned_page_size,
    ]
    writer_ct += _accessor(weights) + _accessor(out) + _accessor(table) + _accessor(indices)
    writer_ct += [1, 1, weights_aligned_page_size, weights_per_batch, slice_out_tiles]

    # per core: (core, token_start, chunks); the first extra_chunks cores take one more chunk
    cores = []
    token_start = 0
    for i, core in enumerate(core_coords):
        chunks = base_chunks_per_core + (1 if i < extra_chunks else 0)
        cores.append((core, token_start, chunks))
        token_start += chunks * TOKENS_PER_CHUNK

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=READER_KERNEL,
            core_ranges=core_range_set,
            compile_time_args=reader_ct,
            runtime_args=[(core, [0, ts, n, 0, 0]) for core, ts, n in cores],
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=COMPUTE_KERNEL,
            core_ranges=core_range_set,
            compile_time_args=compute_ct,
            runtime_args=[(core, [ts, n]) for core, ts, n in cores],
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest_acc_en=False,
                dst_full_sync_en=False,
            ),
        ),
        ttnn.KernelDescriptor(
            kernel_source=WRITER_KERNEL,
            core_ranges=core_range_set,
            compile_time_args=writer_ct,
            runtime_args=[(core, [0, 0, 0, 0, ts, n, 0]) for core, ts, n in cores],
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    phash = hash(("models.demos.gpt_oss.combine", repr(key))) & ((1 << 64) - 1)
    return SimpleNamespace(kernels=kernels, cbs=cbs, phash=phash, cores=cores, descs={})
