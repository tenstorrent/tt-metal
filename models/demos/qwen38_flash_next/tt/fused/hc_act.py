# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The hyper-connection read's activations (HyperConnection._mix, forward_pre) as one program, for any number of tile
rows: from di = xn @ W_di [1, 1, N, R (+32)] fp32,

  act   [1, 1, N, R]  = bf16(silu(di[..., :R]))        (the up projection's input)
  gains [1, 1, N, 32] = bf16(sigmoid(di[..., R:]))     (inject only: the inject logits' tile)

with the chain's activations on the exact fp32 di and its rounding to bf16 once (as hc_read's di reducers,
kernels/hc_read/dsum_compute.cpp): the chain's two slices, silu, sigmoid and two typecasts (6 ops with the inject, 3
without) become one launch.

One di tile per unit, N/32 * (R/32 + inject) units split over the compute grid. Launched like tt/fused/hc_write.py:
the descriptors are built once per shape and memory configs, the kernels have no per-core runtime args and a launch
sets only common runtime args.
"""

import ttnn
from models.demos.qwen38_flash_next.tt.fused import program as fp

NAME = "hc_act"
KERNELS = {k: fp.kernel_source(NAME, f"{k}.cpp") for k in ("reader", "compute", "writer")}
CBS = {"cb_di": 0, "cb_act": 16, "cb_gain": 17}
BATCH = 4  # di tiles per NoC barrier
_PROGRAMS = {}


def supports(di, lowrank, inject):
    """Whether hc_act(di, lowrank, inject) takes di: an interleaved fp32 TILE [1, 1, N, lowrank (+ 32 with inject)]
    (DRAM or L1, any number of tile rows), lowrank a tile multiple."""
    return (
        fp.tile_rows(di) is not None
        and di.dtype == ttnn.float32
        and di.layout == ttnn.TILE_LAYOUT
        and not di.is_sharded()
        and lowrank % fp.TILE == 0
        and di.shape[-1] == lowrank + (fp.TILE if inject else 0)
    )


def _program(di, act, gains, lowrank, inject):
    key = (
        fp.device_key(di),
        tuple(di.padded_shape),
        lowrank,
        inject,
        *(repr(t.memory_config()) for t in (di, act, gains)),
    )
    cached = _PROGRAMS.get(key)
    if cached is not None:
        return cached
    lowrank_tiles = lowrank // fp.TILE
    di_tiles = lowrank_tiles + (1 if inject else 0)
    grid = di.device().compute_with_storage_grid_size()
    units = fp.tile_rows(di) * di_tiles
    work = fp.split_work(units, grid)
    cores = fp.core_ranges(work, grid)
    split = divmod(units, len(work))
    named = dict(CBS, di_tiles=di_tiles, lowrank_tiles=lowrank_tiles, batch=BATCH, grid_y=grid.y)
    reader = fp.reader_kernel(
        KERNELS["reader"], cores, fp.accessor_args(di), [], named=named, common_runtime_args=[0, *split]
    )
    writer = fp.writer_kernel(
        KERNELS["writer"],
        cores,
        fp.accessor_args(act) + fp.accessor_args(gains),
        [],
        named=named,
        common_runtime_args=[0, 0, *split],
    )
    compute = fp.compute_kernel(
        KERNELS["compute"],
        cores,
        [],
        named=named,
        fp32_dest=True,
        unpack_to_dest_fp32=[CBS["cb_di"]],
        common_runtime_args=split,
    )
    cbs = [
        fp.cb_descriptor(CBS["cb_di"], ttnn.float32, 2 * BATCH, cores),
        fp.cb_descriptor(CBS["cb_act"], ttnn.bfloat16, 2, cores),
        fp.cb_descriptor(CBS["cb_gain"], ttnn.bfloat16, 2, cores),
    ]
    _PROGRAMS[key] = cached = (reader, writer, compute, cbs, split)
    return cached


def hc_act(di, lowrank, inject, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """di [1, 1, N, lowrank (+ 32)] fp32 (see supports) -> (act [1, 1, N, lowrank], gains [1, 1, N, 32] or None
    without inject), bf16 TILE in memory_config (interleaved)."""
    n = di.shape[-2]
    device = di.device()
    act = ttnn.allocate_tensor_on_device((1, 1, n, lowrank), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, memory_config)
    gains = (
        ttnn.allocate_tensor_on_device((1, 1, n, fp.TILE), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, memory_config)
        if inject
        else act  # the writer never writes it without inject: act's address keeps its accessor args valid
    )
    reader, writer, compute, cbs, split = _program(di, act, gains, lowrank, inject)
    addresses = [
        (reader, [di.buffer_address(), *split]),
        (writer, [act.buffer_address(), gains.buffer_address(), *split]),
    ]
    io = [di, gains, act] if inject else [di, act]  # the output last (fp.run); gains is written as well
    fp.run(io, [reader, writer, compute], cbs, common_args=addresses)
    for t in (act, gains) if inject else (act,):
        t.update_tensor_topology(di.tensor_topology())  # generic_op leaves the allocation's default placement
    return act, (gains if inject else None)
