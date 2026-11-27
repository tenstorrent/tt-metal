# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The end of the hyper-connection read (HyperConnection._mix) as one program, for any number of tile rows:

  x [1, 1, N, H] = bf16(sum_s bf16(gate_s * xn_s))     gate, xn [1, 1, N, S*H], stream s = columns s*H .. (s+1)*H

with the chain's rounding points: the chain's ttnn.multiply (gated in bf16), S slices, S - 1 fp32 adds (stream 0
first) and the typecast to bf16, 2S + 1 ops for S streams (9 for Flash-Next), become one launch. The products and the
fp32 sum are hc_read's program B steps (kernels/hc_read/gate_compute.cpp), so the result matches the chain's to its
rounding, not necessarily bit for bit.

One output tile per unit (tile row, hidden column), N/32 * H/32 units split over the compute grid; the reader fetches
the S gate and S xn tiles of BATCH units per NoC barrier. Launched like tt/fused/hc_write.py: the descriptors are built
once per shape and memory configs, the kernels have no per-core runtime args (each core finds its units from its
position) and a launch sets only common runtime args, since generic_op re-applies per-core args on every launch.
"""

import ttnn
from models.demos.qwen38_flash_next.tt.fused import program as fp

NAME = "hc_stream_sum"
KERNELS = {k: fp.kernel_source(NAME, f"{k}.cpp") for k in ("reader", "compute", "writer")}
CBS = {"cb_gate": 0, "cb_xn": 1, "cb_gated": 2, "cb_out": 16}
BATCH = 4  # units per NoC barrier: S gate + S xn tiles each
_PROGRAMS = {}


def supports(gate, xn, streams):
    """Whether hc_stream_sum(gate, xn, streams) takes these operands: interleaved bf16 TILE tensors [1, 1, N, S*H] of
    the same shape (DRAM or L1), H a tile multiple."""
    tensors = (gate, xn)
    return (
        fp.tile_rows(gate) is not None
        and tuple(gate.padded_shape) == tuple(xn.padded_shape)
        and tuple(gate.shape) == tuple(xn.shape)
        and all(t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT and not t.is_sharded() for t in tensors)
        and 1 <= streams <= fp.TILE
        and gate.shape[-1] % (streams * fp.TILE) == 0
    )


def _program(gate, xn, output, streams):
    """(reader, writer, compute, cbs, split) for these operands' shapes and memory configs, split = (units per core,
    cores with one more); the buffer addresses are set per launch."""
    key = (
        fp.device_key(gate),
        tuple(gate.padded_shape),
        streams,
        *(repr(t.memory_config()) for t in (gate, xn, output)),
    )
    cached = _PROGRAMS.get(key)
    if cached is not None:
        return cached
    hidden_tiles = gate.shape[-1] // streams // fp.TILE
    grid = gate.device().compute_with_storage_grid_size()
    units = fp.tile_rows(gate) * hidden_tiles
    work = fp.split_work(units, grid)
    cores = fp.core_ranges(work, grid)
    split = divmod(units, len(work))
    named = dict(CBS, hidden_tiles=hidden_tiles, streams=streams, batch=BATCH, grid_y=grid.y)
    reader = fp.reader_kernel(
        KERNELS["reader"],
        cores,
        fp.accessor_args(gate) + fp.accessor_args(xn),
        [],
        named=named,
        common_runtime_args=[0, 0, *split],
    )
    writer = fp.writer_kernel(
        KERNELS["writer"], cores, fp.accessor_args(output), [], named=named, common_runtime_args=[0, *split]
    )
    compute = fp.compute_kernel(KERNELS["compute"], cores, [], named=named, fp32_dest=True, common_runtime_args=split)
    pages = {"cb_gate": 2 * BATCH * streams, "cb_xn": 2 * BATCH * streams, "cb_gated": streams, "cb_out": 2 * BATCH}
    cbs = [fp.cb_descriptor(CBS[name], ttnn.bfloat16, count, cores) for name, count in pages.items()]
    _PROGRAMS[key] = cached = (reader, writer, compute, cbs, split)
    return cached


def hc_stream_sum(gate, xn, streams, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """gate, xn [1, 1, N, streams * H] (see supports) -> x [1, 1, N, H] bf16 TILE in memory_config (interleaved)."""
    shape = (1, 1, gate.shape[-2], gate.shape[-1] // streams)
    output = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, gate.device(), memory_config)
    reader, writer, compute, cbs, split = _program(gate, xn, output, streams)
    addresses = [
        (reader, [gate.buffer_address(), xn.buffer_address(), *split]),
        (writer, [output.buffer_address(), *split]),
    ]
    fp.run([gate, xn, output], [reader, writer, compute], cbs, common_args=addresses)
    output.update_tensor_topology(gate.tensor_topology())  # generic_op leaves the allocation's default placement
    return output
