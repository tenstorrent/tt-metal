# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The hyper-connection write (HyperConnection.forward_post) as one program.

  out [1, 1, N, S*H] = h + y_s * 2 g_s     per stream s (h_s = h[..., s*H:(s+1)*H]), any N (decode and prefill)

h: the residual (bf16 TILE), y [1, 1, N, H] the block output (bf16), g [1, 1, N, 32] the gains forward_pre returns
(sigmoid of the inject logits in columns 0..S-1). The unfused chain is three programs: gains @ E (the per-stream gains
expanded to [N, S*H], doubled), concat of S copies of y, addcmul. This program computes each output tile with the same
SFPU addcmul as ttnn.addcmul in a bf16 dest, the gain doubled by its scalar (exact), so it is bitwise equal to it.

One output tile per unit (tile row, stream, hidden column), N/32 * S*H/32 units (320 per tile row for Flash-Next) split
over the compute grid, consecutive units along a row. The reader fetches BATCH units per NoC barrier (a batch stays in
one tile row) and the gains tile once per row; the writer stores BATCH tiles per barrier. The operands stay where they
are (interleaved, DRAM or L1); nothing is allocated but the output.

A prefill runs untraced, so the host cost of a launch counts: the program descriptor is built once per shape and
memory configs (_PROGRAMS), the kernels have no per-core runtime args (each core finds its units from its position)
and a launch sets only common runtime args: the buffer addresses and the work split.

After upstream's models/demos/blackhole/qwen38_flash_next/ttnn/fused/gr_write (Apache-2.0), which writes a residual
fractured over the TP columns ([1, 4, rows, 640] per chip); ours is replicated, [1, 1, N, 4 * 2560] on every chip.
"""

import ttnn
from models.demos.qwen38_flash_next.tt.fused import program as fp

NAME = "hc_write"
KERNELS = {k: fp.kernel_source(NAME, f"{k}.cpp") for k in ("reader", "compute", "writer")}
CBS = {"cb_res": 0, "cb_block": 1, "cb_gain": 2, "cb_gain_row": 3, "cb_out": 16}
BATCH = 8  # units per NoC barrier (reader and writer)
CB_PAGES = 2 * BATCH  # double-buffered batches: the reader fetches the next batch while compute runs
_PROGRAMS = {}  # (shapes, memory configs, streams) -> the cached kernels and CBs (see _program)


def supports(h, y, gains, streams, block_dtypes=(ttnn.bfloat16,)):
    """Whether hc_write(h, y, gains, streams) takes these operands: interleaved bf16 TILE tensors [1, 1, N, W] (DRAM or
    L1) of the same tile rows, h exactly `streams` streams as wide as y. Otherwise HyperConnection keeps the unfused
    chain. A block output in fp32 (GDN) is rounded to bf16 before, as for the chain. block_dtypes: the dtypes y may have
    (a program that rounds an fp32 y itself, hc_read.WriteStage, takes fp32 as well)."""
    tensors = (h, y, gains)
    rows = {fp.tile_rows(t) for t in tensors}
    return (
        len(rows) == 1
        and None not in rows
        and h.dtype == gains.dtype == ttnn.bfloat16
        and y.dtype in block_dtypes
        and all(t.layout == ttnn.TILE_LAYOUT for t in tensors)
        and all(not t.is_sharded() for t in tensors)
        and h.shape[-2] == y.shape[-2] == gains.shape[-2]
        and h.shape[-1] == streams * y.shape[-1]
        and y.shape[-1] % fp.TILE == 0
        and gains.shape[-1] == fp.TILE
        and streams <= fp.TILE  # one gain per stream, in the gains tile's columns
    )


def _program(h, y, gains, streams):
    """(reader, writer, compute, cbs, split) for these operands' shapes and memory configs, split = (units per core,
    cores with one more). The kernels have no per-core runtime args: each core derives its units from its place in the
    core order (fp.split_work), and a launch sets only common args (the buffer addresses and the split). generic_op
    re-applies every per-core arg on each launch, ~5 us per core (2026-11-25: 0.95 ms on 130 cores, 0.34 on 8)."""
    key = (
        fp.device_key(h),
        tuple(h.padded_shape),
        tuple(y.padded_shape),
        streams,
        *(repr(t.memory_config()) for t in (h, y, gains)),
    )
    cached = _PROGRAMS.get(key)
    if cached is not None:
        return cached
    hidden_tiles = y.shape[-1] // fp.TILE
    grid = h.device().compute_with_storage_grid_size()
    units = fp.tile_rows(h) * streams * hidden_tiles
    work = fp.split_work(units, grid)
    cores = fp.core_ranges(work, grid)
    named = dict(CBS, hidden_tiles=hidden_tiles, streams=streams, batch=BATCH, grid_y=grid.y)
    split = divmod(units, len(work))
    # The output has h's memory config, so its accessor args are h's.
    reader = fp.reader_kernel(
        KERNELS["reader"],
        cores,
        fp.accessor_args(h) + fp.accessor_args(y) + fp.accessor_args(gains),
        [],
        named=named,
        common_runtime_args=[0, 0, 0, *split],
    )
    writer = fp.writer_kernel(
        KERNELS["writer"], cores, fp.accessor_args(h), [], named=named, common_runtime_args=[0, *split]
    )
    compute = fp.compute_kernel(KERNELS["compute"], cores, [], named=named, common_runtime_args=split)
    paged = [index for name, index in CBS.items() if name != "cb_gain_row"]
    cbs = [fp.cb_descriptor(index, ttnn.bfloat16, CB_PAGES, cores) for index in paged]
    cbs.append(fp.cb_descriptor(CBS["cb_gain_row"], ttnn.bfloat16, 1, cores))
    _PROGRAMS[key] = cached = (reader, writer, compute, cbs, split)
    return cached


def hc_write(h, y, gains, streams):
    """h [1, 1, N, streams * H], y [1, 1, N, H], gains [1, 1, N, 32] (see supports) -> new residual like h (same
    memory config)."""
    assert h.shape[-1] == streams * y.shape[-1], f"residual {tuple(h.shape)} is not {streams} streams of {y.shape[-1]}"
    reader, writer, compute, cbs, split = _program(h, y, gains, streams)
    output = ttnn.allocate_tensor_on_device(h.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, h.device(), h.memory_config())
    addresses = [
        (reader, [h.buffer_address(), y.buffer_address(), gains.buffer_address(), *split]),
        (writer, [output.buffer_address(), *split]),
    ]
    fp.run([h, y, gains, output], [reader, writer, compute], cbs, common_args=addresses)
    output.update_tensor_topology(h.tensor_topology())  # generic_op leaves the allocation's default placement
    return output
