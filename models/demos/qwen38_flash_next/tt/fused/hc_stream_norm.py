# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The start of the hyper-connection read (HyperConnection._mix) as one program, for any number of tile rows:

  xn [1, 1, N, S*H] = bf16(rms_norm(h_s) * scale_s) per stream s     h [1, 1, N, S*H], scale [1, 1, 1, S*H] fp32

the stream RMSNorms with the chain's statistics in fp32 (1 / sqrt(mean(h_s^2) + eps)) and its rounding to bf16 once:
the chain's S slices, S ttnn.rms_norm and the concat (2S + 1 ops, 9 for Flash-Next) become one launch. The steps are
those of hc_read's decode stream norm (kernels/hc_read/norm_compute.cpp 1-3) on one core per unit; the summation
order differs from ttnn.rms_norm's, so the result matches the chain to its rounding, not bit for bit.

One unit per (stream, tile row), S * N/32 units split over the compute grid, stream-major. A unit's H/32 residual tiles
stay in L1 (the norm reads them twice); the squares are row-summed CHUNK tiles at a time into a running fp32 tile.
Launched like tt/fused/hc_write.py: the descriptors are built once per shape and memory configs, the kernels have no
per-core runtime args and a launch sets only common runtime args.
"""

import struct

import ttnn
from models.demos.qwen38_flash_next.tt.fused import program as fp

NAME = "hc_stream_norm"
KERNELS = {k: fp.kernel_source(NAME, f"{k}.cpp") for k in ("reader", "compute", "writer")}
CBS = {"cb_x": 0, "cb_w": 1, "cb_scaler": 2, "cb_sq": 3, "cb_acc": 4, "cb_r": 5, "cb_t": 6, "cb_out": 16}
MAX_CHUNK = 8
# L1 the circular buffers may take per core. A unit keeps a whole stream's residual in L1 (cb_x), so the CBs grow with
# the hidden size; above this, supports() refuses and the caller runs the unfused chain instead of failing at launch.
# Conservative against Wormhole's and Blackhole's 1.4-1.5 MB per core, which also hold the reserved region and any L1
# tensors; Flash-Next (H 2560) needs 334 KiB.
CB_L1_BUDGET = 512 * 1024
_PROGRAMS = {}


def _f32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _chunk(hidden_tiles):
    """The largest divisor of hidden_tiles up to MAX_CHUNK: every chunk is whole, so no CB push wraps."""
    return max(d for d in range(1, MAX_CHUNK + 1) if hidden_tiles % d == 0)


def _cb_layout(hidden_tiles):
    """name: (dtype, pages) of every circular buffer, per core."""
    chunk = _chunk(hidden_tiles)
    return {
        "cb_x": (ttnn.bfloat16, hidden_tiles),  # the whole unit: read twice
        "cb_w": (ttnn.float32, 2 * chunk),
        "cb_scaler": (ttnn.bfloat16, 1),
        "cb_sq": (ttnn.float32, chunk),
        "cb_acc": (ttnn.float32, 2),
        "cb_r": (ttnn.float32, 1),
        "cb_t": (ttnn.float32, chunk),
        "cb_out": (ttnn.bfloat16, 2 * chunk),
    }


def cb_bytes(hidden_tiles):
    """L1 the circular buffers take per core for a stream of hidden_tiles tiles."""
    return sum(fp.TILE_BYTES[dtype] * pages for dtype, pages in _cb_layout(hidden_tiles).values())


def supports(h, scale, streams):
    """Whether hc_stream_norm(h, scale, streams, eps) takes these operands: h an interleaved bf16 TILE [1, 1, N, S*H]
    (DRAM or L1, any number of tile rows), scale an interleaved fp32 TILE [1, 1, 1, S*H] (row 0 holds the scales), and
    a stream small enough that its circular buffers fit CB_L1_BUDGET."""
    return (
        fp.tile_rows(h) is not None
        and h.dtype == ttnn.bfloat16
        and scale.dtype == ttnn.float32
        and all(t.layout == ttnn.TILE_LAYOUT and not t.is_sharded() for t in (h, scale))
        and tuple(scale.shape)[:3] == (1, 1, 1)
        and scale.shape[-1] == h.shape[-1]
        and 1 <= streams <= fp.TILE
        and h.shape[-1] % (streams * fp.TILE) == 0
        and cb_bytes(h.shape[-1] // streams // fp.TILE) <= CB_L1_BUDGET
    )


def _program(h, scale, output, streams, eps):
    key = (
        fp.device_key(h),
        tuple(h.padded_shape),
        streams,
        eps,
        *(repr(t.memory_config()) for t in (h, scale, output)),
    )
    cached = _PROGRAMS.get(key)
    if cached is not None:
        return cached
    hidden_tiles = h.shape[-1] // streams // fp.TILE
    tile_rows = fp.tile_rows(h)
    chunk = _chunk(hidden_tiles)
    grid = h.device().compute_with_storage_grid_size()
    units = streams * tile_rows
    work = fp.split_work(units, grid)
    cores = fp.core_ranges(work, grid)
    split = divmod(units, len(work))
    named = dict(
        CBS,
        hidden_tiles=hidden_tiles,
        streams=streams,
        tile_rows=tile_rows,
        chunk=chunk,
        grid_y=grid.y,
        inv_h=_f32_bits(1.0 / (hidden_tiles * fp.TILE)),
        eps=_f32_bits(eps),
    )
    reader = fp.reader_kernel(
        KERNELS["reader"],
        cores,
        fp.accessor_args(h) + fp.accessor_args(scale),
        [],
        named=named,
        common_runtime_args=[0, 0, *split],
    )
    writer = fp.writer_kernel(
        KERNELS["writer"], cores, fp.accessor_args(output), [], named=named, common_runtime_args=[0, *split]
    )
    compute = fp.compute_kernel(KERNELS["compute"], cores, [], named=named, fp32_dest=True, common_runtime_args=split)
    cbs = [
        fp.cb_descriptor(CBS[name], dtype, pages, cores) for name, (dtype, pages) in _cb_layout(hidden_tiles).items()
    ]
    _PROGRAMS[key] = cached = (reader, writer, compute, cbs, split)
    return cached


def hc_stream_norm(h, scale, streams, eps, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """h [1, 1, N, streams * H], scale [1, 1, 1, streams * H] (see supports) -> xn like h, bf16 TILE in memory_config
    (interleaved)."""
    output = ttnn.allocate_tensor_on_device(h.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, h.device(), memory_config)
    reader, writer, compute, cbs, split = _program(h, scale, output, streams, eps)
    addresses = [
        (reader, [h.buffer_address(), scale.buffer_address(), *split]),
        (writer, [output.buffer_address(), *split]),
    ]
    fp.run([h, scale, output], [reader, writer, compute], cbs, common_args=addresses)
    output.update_tensor_topology(h.tensor_topology())  # generic_op leaves the allocation's default placement
    return output
